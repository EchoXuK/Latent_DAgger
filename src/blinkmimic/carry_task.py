"""Physical objectives for command control in the existing carry scenes."""

import torch

from .box_carry import STAGES, TABLE_HALF_SIZE
from .cmd_gen import CommandMode
from .mdp import MAX_STEP_REWARD
from .motion import CONTROL_DT
from .rotations import mv3, yaw_mat


def _gaussian(squared_error, width):
    return torch.exp(-squared_error / width**2)


class CarryStudentTask:
    def __init__(self, mdp, joint_names):
        self.mdp = mdp
        kin, motion = mdp.kin, mdp.motion
        bodies = [kin.body_names[index] for index in kin.tracked_idx]
        self.palms = [bodies.index(f"{side}_palm_link") for side in ("left", "right")]
        self.feet = [bodies.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
        self.arms = [i for i, name in enumerate(joint_names)
                     if any(part in name for part in ("shoulder", "elbow", "wrist"))]
        self.stages = torch.tensor([STAGES.index(stage) for stage in motion.stages], device=motion.scenes.device)

    @staticmethod
    def box_bottom(state, scene):
        return state[6][..., 2] - (state[7][..., 2, :].abs() * scene[..., 1:4]).sum(-1)

    @staticmethod
    def upright(state):
        return (state[0][..., 2] >= .60) & (state[1][..., 2, 2] >= .80)

    def failure(self, state, scene, mode, recovery, *, soft=False):
        carry = scene[..., 0].bool() & (mode == CommandMode.CARRY_MOVE)
        box_distance = (state[6][..., :2] - state[0][..., :2]).norm(dim=-1)
        margins = torch.stack(((state[0][..., 2] - .18) / .02,
                               (state[1][..., 2, 2] - .35) / .04,
                               (self.box_bottom(state, scene) - .03) / .02,
                               (.90 - box_distance) / .04), -1)
        active = torch.stack((~recovery, ~recovery, carry, carry), -1)
        if soft:
            height, tilt, box_z, box_xy = torch.where(active, torch.sigmoid(margins), 1.).unbind(-1)
            return 1. - height * tilt * box_z * box_xy
        finite = torch.isfinite(margins).all(-1)
        return ((margins < 0) & active).any(-1) | ~finite

    def track_cap(self, frame):
        return self.mdp.step_reward_limit(frame)

    def reward(self, state, scene, cmd, contacts, terms, contact_weight, blend=None, *, track_cap=None):
        root_pos, root_rot, velocity, angular_velocity, _, joint_velocity = state[:6]
        box_pos, box_rot, box_vel, box_omega = state[6:10]
        present = scene[..., 0].bool()
        mode = cmd[..., 3:7].argmax(-1)
        cfg = self.mdp.cfg
        feet_speed = terms["body_v"][..., self.feet, :2].square().sum(-1)
        anti_slip = contact_weight * (contacts[..., :2] * (_gaussian(feet_speed, .30) - 1.)).mean(-1)
        regularization = (cfg.w_action_rate * terms["action_rate"]
                          + cfg.w_joint_limit * terms["joint_limit"] + anti_slip) * CONTROL_DT
        both_hands = contacts[..., 2] * contacts[..., 3]
        # Recorded box geometry uses local Y as the vertical axis.
        level = _gaussian((1 - box_rot[..., 2, 1].abs()).square(), .20)
        box_delta = mv3(yaw_mat(root_rot).transpose(-1, -2), box_pos - root_pos)
        dx, dy, dz = box_delta.unbind(-1)
        dz_target = cmd[..., 9] if cmd.shape[-1] == 10 else .04
        hold_distance = (dx - .25).square() + dy.square() + (dz - dz_target).square()
        carry_held = (level + _gaussian(hold_distance, .25)) * .5
        style = terms["body_style"]
        absolute = terms["track"] - style + terms["box_track"]
        carrying = present & (mode == CommandMode.CARRY_MOVE)
        stable_box = torch.where(carrying, both_hands * carry_held, 0.) * CONTROL_DT
        reference_reward = style + .4 * absolute + stable_box
        if blend is None:
            return reference_reward + regularization

        local_velocity = mv3(yaw_mat(root_rot).transpose(-1, -2), velocity)
        vel_error = (local_velocity[..., :2] - cmd[..., :2]).square().sum(-1)
        yaw_error = (angular_velocity[..., 2] - cmd[..., 2]).square()
        up = ((root_pos[..., 2] - .18) / .60).clamp(0, 1) * root_rot[..., 2, 2].clamp(0, 1)
        free_base = .9 * up + .1 * _gaussian(joint_velocity[..., self.arms].square().mean(-1), 2.)

        palms = terms["body_p"][..., self.palms, :] - box_pos[..., None, :]
        local_palms = mv3(box_rot.transpose(-1, -2).unsqueeze(-3), palms)
        per_palm_err = (local_palms.abs() - scene[..., None, 1:4]).relu().square().sum(-1)
        palm_error = per_palm_err.mean(-1)
        palm_mid_sq = palms.mean(-2).square().sum(-1)
        reach = (.20 * _gaussian(palm_error, .75) + .80 * _gaussian(palm_error, .18)) * (.8 + .2 * _gaussian(palm_mid_sq, .20))
        analytic_grasp = _gaussian(per_palm_err[..., 0], .05) * _gaussian(per_palm_err[..., 1], .05) * _gaussian(palm_mid_sq, .14)
        grasp_gate = .80 * both_hands + .20 * analytic_grasp
        lift_height = (box_pos[..., 2] - box_pos[..., 2].clamp(.75, .90)).square()
        lift = .32 * reach + .68 * grasp_gate * (.4 + .6 * _gaussian(lift_height, .22) * level)
        carry = both_hands * carry_held + (1. - both_hands) * (.15 * _gaussian(palm_error, .30))

        table = scene[..., 7:10]
        table_delta_xy = box_pos[..., :2] - table[..., :2]
        support_xy = table_delta_xy.square().sum(-1)
        table_top = table[..., 2] + TABLE_HALF_SIZE[2]
        floor_target = table_top <= .04
        support_height = torch.where(floor_target, 0., table_top)
        bottom = self.box_bottom(state, scene)
        support_z = (bottom - support_height).square()
        overhang_sq = (table_delta_xy.abs() - .15).relu().square().sum(-1)
        xy_align = torch.where(floor_target, _gaussian(support_xy, .35),
                               _gaussian(support_xy, .20) * _gaussian(overhang_sq, .06))
        approach_xy = torch.where(floor_target, _gaussian(support_xy, .60), _gaussian(support_xy, .45))
        near_target = _gaussian(support_xy, .45)
        approach_support = (.5 * (approach_xy + near_target * _gaussian(support_z, .50))
                            + .5 * (1. - near_target) * both_hands * carry_held)
        support = (xy_align * _gaussian(support_z, .08)
                   * _gaussian(box_vel.square().sum(-1), .22)
                   * _gaussian(box_omega.square().sum(-1), .50))
        released = (1 - contacts[..., 2]) * (1 - contacts[..., 3])
        detached_palms = terms["body_p"][..., self.palms, :] - box_pos.detach()[..., None, :]
        detached_local_palms = mv3(box_rot.detach().transpose(-1, -2).unsqueeze(-3), detached_palms)
        palm_clear_sq = (detached_local_palms.abs() - scene[..., None, 1:4]).relu().square().sum(-1).mean(-1)
        hand_clear = 1. - _gaussian(palm_clear_sq, .08)
        release_score = released * (.65 + .35 * hand_clear)
        place = .20 * approach_support + .52 * support + .28 * support.detach() * release_score * (.5 + .5 * up)
        free = torch.where(present, free_base * (.30 + .70 * support * released), free_base)

        skills = torch.stack((free, lift * present, carry * present, place * present), -1)
        skill = (skills * cmd[..., 3:7]).sum(-1)
        task = _gaussian(vel_error, .25) + .5 * _gaussian(yaw_error, .4) + skill
        if cmd.shape[-1] == 10:
            pitch = torch.atan2(-root_rot[..., 2, 0], root_rot[..., 2, 2])
            box_z_rel = torch.where(present, box_pos[..., 2] - root_pos[..., 2], 0.)
            posture = (.5 * _gaussian((root_pos[..., 2] - cmd[..., 7]).square(), .12)
                       + .5 * _gaussian((pitch - cmd[..., 8]).square(), .25)
                       + torch.where(present, .5 * _gaussian((box_z_rel - cmd[..., 9]).square(), .12), 0.))
            task = task + posture
            task_cap = 3.5 + .5 * present.to(task.dtype)
        else:
            task_cap = 2.5
        # Match the positive reward cap on both sides of the blend for each command and scene.
        style_cap = 2. * CONTROL_DT
        if track_cap is None:
            box_cap = (cfg.w_box_pos + cfg.w_box_ori + cfg.w_box_linvel + cfg.w_box_angvel) * CONTROL_DT
            foot_cap = cfg.w_foot_pos * CONTROL_DT if len(self.feet) else 0.
            reference_cap = style_cap + .4 * (MAX_STEP_REWARD + foot_cap - style_cap + box_cap * present)
            reference_cap = reference_cap + carrying * CONTROL_DT
        else:
            reference_cap = track_cap
        command_reward = .3 * style + (reference_cap - .3 * style_cap) * (task / task_cap)
        return torch.lerp(reference_reward, command_reward, blend) + regularization

    def physical_success(self, state, scene, contacts, stage, recovery_complete, lifted):
        box_pos, _, box_vel, box_omega = state[6:]
        both = contacts[..., 2:].all(-1)
        table = scene[..., 7:10]
        dx, dy = (box_pos[..., :2] - table[..., :2]).abs().unbind(-1)
        above_table = (dx <= TABLE_HALF_SIZE[0]) & (dy <= TABLE_HALF_SIZE[1])
        bottom = self.box_bottom(state, scene)
        table_top = table[..., 2] + TABLE_HALF_SIZE[2]
        on_table = above_table & ((bottom - table_top).abs() <= .04) & (box_vel.norm(dim=-1) <= .15)
        on_floor = (bottom <= .04) & (box_vel[..., 2].abs() <= .15)
        supported = torch.where(table_top <= .04, on_floor, on_table)
        placed = (scene[..., 0].bool() & supported & (box_omega.norm(dim=-1) <= .50)
                  & ~contacts[..., 2:].any(-1) & (~recovery_complete | self.upright(state)))
        return torch.where(stage == 0, lifted & both, torch.where(stage == 1, both,
                           torch.where(stage == 2, placed, self.upright(state))))


class CarryPhysicalStats:
    """Track physical completion through clip end, including after a strict tracking failure."""

    def __init__(self, task, clips):
        motion = task.mdp.motion
        self.task = task
        self.stages = task.stages[clips]
        self.scenes = motion.scenes[clips]
        self.ends = motion.clip_end[clips]
        self.recovery_complete = motion.recovery_complete[clips]
        self.active = torch.ones_like(self.ends, dtype=torch.bool)
        self.failed = torch.zeros_like(self.active)
        self.completed = torch.zeros_like(self.active)
        self.lifted = torch.zeros_like(self.active)

    def add(self, state, contacts, cmd, frame):
        failed = self.task.failure(state, self.scenes, cmd[..., 3:7].argmax(-1), self.stages == 4)
        end = frame + 1 >= self.ends
        self.lifted |= self.active & (state[6][..., 2] >= .65) & contacts[..., 2:].all(-1)
        success = self.task.physical_success(state, self.scenes, contacts, self.stages, self.recovery_complete, self.lifted)
        self.failed |= self.active & failed
        self.completed |= self.active & ~failed & end & success
        self.active &= ~(failed | end)
