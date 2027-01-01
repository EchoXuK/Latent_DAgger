"""Physical objectives for command control in the existing carry scenes."""

from dataclasses import asdict, dataclass, replace

import torch

from g1_stand import EVAL_HOLD, LIMITS, TAIL, VERSION, measure, summarize

from .box_carry import STAGES, stage_index
from .table_geom import place_geometry, table_sdf, scene_tables
from .cmd_gen import CommandMode, zero_start_frames
from .mdp import MAX_STEP_REWARD, movement_gate
from .motion import CONTROL_DT
from .rotations import causal_safe_yaw_step, init_causal_yaw_u, mv3, rot_angle_sq, safe_yaw_mat, yaw_mat


def heading_yaw_rate(root_rot, angular_velocity):
    """Differentiate the projected heading, using the lateral axis near vertical pitch."""
    def projected_rate(axis):
        xy = axis[..., :2]
        norm_sq = xy.square().sum(-1)
        derivative = torch.cross(angular_velocity, axis, dim=-1)
        rate = (xy[..., 0] * derivative[..., 1] - xy[..., 1] * derivative[..., 0]) / norm_sq.clamp_min(.0625)
        return rate, norm_sq

    forward, f_sq = projected_rate(root_rot[..., :, 0])
    lateral, _ = projected_rate(root_rot[..., :, 1])
    return torch.where(f_sq >= .0625, forward, lateral)


def _gaussian(squared_error, width):
    return torch.exp(-squared_error / width**2)


def _sharp(squared_error, width, eps: float = 5e-4):
    # Work from squared norms so the backward pass is finite even at exactly zero.
    return torch.exp((eps - torch.sqrt(squared_error + eps ** 2)) / width)


def zero_move_command(cmd):
    mode = cmd[..., 3:7].argmax(-1)
    move = (mode == CommandMode.FREE_MOVE) | (mode == CommandMode.CARRY_MOVE)
    return move & (cmd[..., :2].square().sum(-1) < 1e-8) & (cmd[..., 2].abs() < 1e-4)


def stop_stability(speed_sq, yaw_sq, feet_speed, joint_speed_sq, both_feet, carrying,
                   drift_xy_sq=None, drift_yaw_sq=None, empty_pose_score=None, empty_pose_weight: float = 0.,
                   v4_zero_stop: bool = False):
    """Non-positive student cost before the upright mask and time integration."""
    if v4_zero_stop:
        brake_speed = (.50 * _sharp(speed_sq, torch.where(carrying, .60, .45))
                       + .50 * _gaussian(speed_sq, torch.where(carrying, .40, .25)))
        brake_yaw = .50 * _sharp(yaw_sq, .50) + .50 * _gaussian(yaw_sq, .35)
        brake = brake_speed * brake_yaw
    else:
        brake = _gaussian(speed_sq, torch.where(carrying, .40, .25)) * _gaussian(yaw_sq, .35)
    root = _sharp(speed_sq, torch.where(carrying, .015, .020)) * _sharp(yaw_sq, .012)
    if drift_xy_sq is not None and drift_yaw_sq is not None:
        anchor = _sharp(drift_xy_sq, .010, eps=2e-4) * _sharp(drift_yaw_sq, .008, eps=2e-4)
        root = .4 * root + .6 * (root * anchor)
    joint = _gaussian(joint_speed_sq, .40)
    feet_still = _gaussian(feet_speed.mean(-1), .04)
    if v4_zero_stop:
        feet_still = .50 * feet_still + .50 * _sharp(feet_speed.mean(-1), .025)
    hold = .20 * feet_still + torch.where(
        carrying, .30 * both_feet + .40 * root + .10 * joint, .20 * both_feet + .45 * root + .15 * joint)
    onset, width = (.16, .06) if v4_zero_stop else (.10, .02)
    t = ((onset - speed_sq.clamp_min(1e-12).sqrt()) / width).clamp(0., 1.)
    # Gate positive hold credit, so increasing speed cannot erase a penalty.
    smooth = t.square() * (3. - 2. * t)
    legacy = (.35 * brake + .65 * smooth * hold - 1.).clamp_max(0.)
    if empty_pose_score is None or empty_pose_weight <= 0.:
        return legacy
    w_p = min(max(float(empty_pose_weight), 0.), .45)
    empty_cost = ((.35 * (1. - w_p)) * brake + (.65 * (1. - w_p)) * smooth * hold
                  + w_p * empty_pose_score - 1.).clamp_max(0.)
    return torch.where(carrying, legacy, empty_cost)


class CarryStudentTask:
    def __init__(self, mdp, joint_names):
        self.mdp = mdp
        kin, motion = mdp.kin, mdp.motion
        bodies = [kin.body_names[index] for index in kin.tracked_idx]
        self.palms = [bodies.index(f"{side}_palm_link") for side in ("left", "right")]
        self.feet = [bodies.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
        self.arms = [i for i, name in enumerate(joint_names)
                     if any(part in name for part in ("shoulder", "elbow", "wrist"))]
        self.waist = [i for i, name in enumerate(joint_names) if "waist" in name]
        rest = getattr(motion, "empty_arm_rest_q", None)
        # Physical-only evaluation stubs have no joint defaults or posture reward.
        self.arm_rest_q = None
        if hasattr(mdp, "default_q"):
            self.arm_rest_q = (rest.detach().to(mdp.default_q).clone() if rest is not None
                               else mdp.default_q[self.arms].clone())
        self.stages = torch.tensor([stage_index(stage) for stage in motion.stages], device=motion.scenes.device)
        self.recovery_clips = getattr(motion, "is_recovery_stage", self.stages == 4)

    @staticmethod
    def box_bottom(state, scene):
        return state[6][..., 2] - (state[7][..., 2, :].abs() * scene[..., 1:4]).sum(-1)

    @staticmethod
    def upright(state):
        return (state[0][..., 2] >= .60) & (state[1][..., 2, 2] >= .80)

    def failure(self, state, scene, mode, recovery, *, soft=False, stage=None, ref_rzz=None,
                approach_tilt_mode="fixed", approach_tilt_margin=.25,
                place_tilt_mode="fixed", place_tilt_margin=.25):
        carry = scene[..., 0].bool() & (mode == CommandMode.CARRY_MOVE)
        box_distance = (state[6][..., :2] - state[0][..., :2]).norm(dim=-1)
        use_ref = approach_tilt_mode == "ref_margin" and stage is not None and ref_rzz is not None
        tilt_min = .35
        if use_ref:
            relax = (~recovery) & (stage == 0) & (mode == CommandMode.APPROACH_LIFT) & (ref_rzz < (.35 + approach_tilt_margin))
            tilt_min = torch.where(relax, (ref_rzz - approach_tilt_margin).clamp_max(.35), .35)
        directional = place_tilt_mode == "directional" and stage is not None and ref_rzz is not None
        height = (state[0][..., 2] - .18) / .02
        if directional:
            place = (~recovery) & (stage == 2)
            lower = place & (mode == CommandMode.LOWER_PLACE) & (ref_rzz < .35 + place_tilt_margin)
            tilt_min = torch.where(lower, (ref_rzz - place_tilt_margin).clamp(-.45, .35), tilt_min)
            # Some valid placements come within 12 mm of the hard pelvis floor.
            # Narrow the soft transition only on place clips, keeping both hard limits.
            if soft:
                height = torch.where(place, (state[0][..., 2] - .18) / .002, height)
        tilt = state[1][..., 2, 2] - tilt_min
        tilt_score = tilt / .04
        if directional and soft:
            tilt_score = torch.where(lower, tilt / .02, tilt_score)
        margins = (height, tilt_score,
                   (self.box_bottom(state, scene) - .03) / .02,
                   (.90 - box_distance) / .04)
        active = (~recovery, ~recovery, carry, carry)
        if use_ref:
            roll_margin = (.55 - state[1][..., 2, 1].abs()) / .05
            back_margin = (-.20 - state[1][..., 2, 0]) / .06
            margins += (roll_margin, back_margin)
            active += (relax, relax)
        if directional:
            R = state[1]
            roll = (.60 - R[..., 2, 1].abs()) / .02
            back = (-.15 - R[..., 2, 0]) / .03
            # A student already upright during the reference bend is safe.
            if soft:
                upright = (R[..., 2, 2] - .40) / .02
                roll, back = torch.maximum(roll, upright), torch.maximum(back, upright)
            else:
                lower = lower & (R[..., 2, 2] < .35)
            margins += (roll, back)
            active += (lower, lower)
        margins = torch.stack(margins, -1)
        active = torch.stack(active, -1)
        if soft:
            # Keep the original multiplication order on rows outside the deep bend.
            height, tilt, box_z, box_xy, *guards = torch.where(active, torch.sigmoid(margins), 1.).unbind(-1)
            survival = height * tilt * box_z * box_xy
            for guard in guards:
                survival = survival * guard
            return 1. - survival
        finite = torch.isfinite(margins).all(-1)
        return ((margins < 0) & active).any(-1) | ~finite

    def local_termination(self, state, frame, *, soft, causal_heading=None, ref_heading=None):
        """Compare height, tilt and box pose in the two pelvis heading frames."""
        m, c = self.mdp.motion, self.mdp.cfg
        p, R = state[:2]
        rp, rR = m.root_p[frame], m.root_R[frame]
        height = (p[..., 2] - rp[..., 2]).abs()
        tilt = (R[..., 2, 2] - rR[..., 2, 2]).abs()
        h = (safe_yaw_mat(R) if causal_heading is None else causal_heading).transpose(-1, -2)
        rh = (safe_yaw_mat(rR) if ref_heading is None else ref_heading).transpose(-1, -2)
        key_error = torch.zeros_like(height)
        if hasattr(self.mdp, "term_bodies"):
            # Evaluate FK at zero XY to avoid cancellation for large world coordinates.
            origin = torch.cat((torch.zeros_like(p[..., :2]), p[..., 2:]), -1)
            bp = self.mdp.kin.forward(origin, *state[1:6])[0]
            ref, _ = self.mdp._aligned_body_positions(origin, R, rp, rR, frame)
            key_error = self.mdp.key_body_error(ref - bp, frame)
        threshold = getattr(c, "term_body_pos", .5)
        pos = (mv3(h, state[6] - p) - mv3(rh, m.box_pos[frame] - rp)).square().sum(-1)
        ori = rot_angle_sq(h @ state[7], rh @ m.box_rot[frame])
        present = m.scene(frame)[..., 0].bool()
        if soft:
            alive = (1 - torch.sigmoid((height - c.term_height) / .02)) * (1 - torch.sigmoid((tilt - c.term_tilt) / .04))
            if hasattr(self.mdp, "term_bodies"):
                alive = alive * torch.sigmoid((threshold**2 - key_error) / (.04 * threshold))
            box = torch.sigmoid((c.term_box_pos**2 - pos) / (.04 * c.term_box_pos))
            box = box * torch.sigmoid((c.term_box_ori**2 - ori) / (.08 * c.term_box_ori))
            return 1 - alive * torch.where(present, box, 1.)
        return ((key_error > threshold**2) | (height > c.term_height) | (tilt > c.term_tilt)
                | (present & ((pos > c.term_box_pos**2) | (ori > c.term_box_ori**2))))

    def stop_safety(self, state, scene, cmd=None, *, soft=False):
        """A stop follows its own posture and load targets even as the clip advances."""
        p, R = state[:2]
        c = self.mdp.cfg
        carrying = scene[..., 0].bool()
        if cmd is not None:
            carrying = carrying & (cmd[..., 3:7].argmax(-1) == CommandMode.CARRY_MOVE)
        posture = cmd is not None and cmd.shape[-1] == 10
        height_err = (p[..., 2] - (cmd[..., 7] if posture else .76)).abs()
        tilt_err = .55 - R[..., 2, 2]
        bottom = self.box_bottom(state, scene)
        xy = (state[6][..., :2] - p[..., :2]).norm(dim=-1)
        dz_err = (state[6][..., 2] - p[..., 2] - (cmd[..., 9] if posture else .04)).abs()
        if soft:
            alive = (1 - torch.sigmoid((height_err - c.term_height) / .02)) * (1 - torch.sigmoid(tilt_err / .04))
            box_alive = (torch.sigmoid((bottom - .03) / .02) * torch.sigmoid((.75 - xy) / .04)
                         * torch.sigmoid((.35 - dz_err) / .03))
            return 1 - alive * torch.where(carrying, box_alive, 1.)
        return ((height_err > c.term_height) | (tilt_err > 0)
                | (carrying & ((bottom < .03) | (xy > .75) | (dz_err > .35)))
                | ~torch.isfinite(p).all(-1) | ~torch.isfinite(R).all((-2, -1)))

    def student_tracking(self, state, frame, strict, stages, *, soft, stop_active=None, ramp_active=None, vel_active=None,
                         keep_local_safety=False, cmd=None, causal_heading=None, ref_heading=None):
        tracking = strict
        if any(stages) or (keep_local_safety and ramp_active is not None):
            safety = self.local_termination(state, frame, soft=soft, causal_heading=causal_heading,
                                            ref_heading=ref_heading)
        if any(stages):
            stage = self.stages[self.mdp.motion.clip_id[frame]]
            local = torch.zeros_like(stage, dtype=torch.bool)
            for i, enabled in enumerate(stages):
                if enabled:
                    local = local | (stage == i)
            tracking = torch.where(local, safety, strict)
        if ramp_active is not None:
            tracking = torch.where(ramp_active, safety if keep_local_safety else torch.zeros_like(tracking), tracking)
        if stop_active is not None or vel_active is not None:
            stop = (self.stop_safety(state, self.mdp.motion.scene(frame), cmd, soft=soft)
                    if keep_local_safety else torch.zeros_like(tracking))
            if vel_active is not None:
                tracking = torch.where(vel_active, stop, tracking)
            if stop_active is not None:
                tracking = torch.where(stop_active, stop, tracking)
        return tracking

    def track_cap(self, frame):
        return self.mdp.step_reward_limit(frame)

    @staticmethod
    def _table_penalty(body_p, scene, present, table_meta=None):
        meta = scene_tables(scene) if table_meta is None else table_meta
        penetration = -table_sdf(body_p, meta).amin(-1)
        excess = (penetration - CarryPhysicalStats.TABLE_PENETRATION_THRESHOLD_M).clamp_min(0.)
        return torch.where(present, (excess / .05).clamp_max(2.).square(), 0.)

    def reward(self, state, scene, cmd, contacts, terms, contact_weight, blend=None, *, track_cap=None,
               zero_cmd_stab_weight: float = 0., table_pen_weight: float = 0., stage=None, recovery=None,
               loaded05_slip_weight: float = 0., loaded05_detach_weight: float = 0.,
               loaded05_box_still_weight: float = 0., wrist_joint=None,
               zero_cmd_cont_stab_weight: float = 0., stop_active=None, ramp_active=None, vel_active=None,
               pure_cmd_override: bool = False, both_feet_prob=None, causal_heading=None, ramp_aligned=False,
               dwell_drift=None, table_meta=None, cmd_causal_align: bool = False, local_ref_reward: bool = False,
               v4_idle_posture: bool = False, idle_arm_rest_weight: float = .25,
               idle_waist_zero_weight: float = .15, idle_stop_pose_weight: float = .35,
               idle_arm_quad_weight: float = .8, v4_table_clearance: bool = False,
               v4_zero_stop: bool = False, zero_cmd_action_rate_mult: float = 2.5,
               v4_cmd_decouple: bool = False):
        root_pos, root_rot, velocity, angular_velocity, _, joint_velocity = state[:6]
        box_pos, box_rot, box_vel, box_omega = state[6:10]
        present = scene[..., 0].bool()
        mode = cmd[..., 3:7].argmax(-1)
        cfg = self.mdp.cfg
        feet_speed = terms["body_v"][..., self.feet, :2].square().sum(-1)
        if getattr(cfg, "sugar_gait", False) and contact_weight > 0:
            # A supplies both sole-height bounds in gait_clear. Gate them once with B's causal demand.
            move = movement_gate(cmd[..., :2], cmd[..., 2])
            gait = terms["gait_slip"] + terms["gait_phase"] + move * terms["gait_clear"]
        else:
            gait = contact_weight * (contacts[..., :2] * (_gaussian(feet_speed, .30) - 1.)).mean(-1)
        scale_rate = v4_zero_stop and zero_cmd_action_rate_mult != 1.
        if scale_rate or zero_cmd_cont_stab_weight > 0:
            active_zero = zero_move_command(cmd)
            if stop_active is not None:
                active_zero = active_zero | stop_active
        action_rate = terms["action_rate"]
        if scale_rate:
            action_rate = action_rate * torch.where(active_zero, float(zero_cmd_action_rate_mult), 1.)
        regularization = (cfg.w_action_rate * action_rate
                          + cfg.w_joint_limit * terms["joint_limit"] + gait) * CONTROL_DT
        if "self_col_h_cost" in terms:
            # Both student scores are rebuilt from unregularized tracking terms below.
            penalty = (cfg.self_col_weight_h * terms["self_col_h_cost"]
                       + cfg.self_col_weight_r * terms["self_col_r_cost"]
                       + cfg.table_pen_weight * terms["table_pen_cost"])
            regularization = regularization - penalty * CONTROL_DT
        elif table_pen_weight > 0:
            active = ((stage == 0) | (stage == 2) if stage is not None else
                      (mode == CommandMode.APPROACH_LIFT) | (mode == CommandMode.LOWER_PLACE))
            cost = self._table_penalty(terms["body_p"], scene, present, table_meta)
            regularization = regularization - table_pen_weight * torch.where(present & active, cost, 0.) * CONTROL_DT
        both_hands = contacts[..., 2] * contacts[..., 3] if wrist_joint is None else wrist_joint[..., 3]
        # Recorded box geometry uses local Y as the vertical axis.
        level = _gaussian((1 - box_rot[..., 2, 1].abs()).square(), .20)
        override = None
        if pure_cmd_override:
            override = stop_active
            if vel_active is not None:
                override = vel_active if override is None else override | vel_active
            if ramp_active is not None and not ramp_aligned:
                override = ramp_active if override is None else override | ramp_active
        heading = yaw_mat(root_rot)
        if override is not None:
            heading = torch.where(override[..., None, None], safe_yaw_mat(root_rot), heading)
        if causal_heading is not None:
            heading = causal_heading
        both_feet = contacts[..., 0] * contacts[..., 1] if both_feet_prob is None else both_feet_prob
        box_delta = mv3(heading.transpose(-1, -2), box_pos - root_pos)
        dx, dy, dz = box_delta.unbind(-1)
        dz_target = cmd[..., 9] if cmd.shape[-1] == 10 else .04
        if (stage is not None or stop_active is not None) and (loaded05_slip_weight > 0 or loaded05_detach_weight > 0
                                  or loaded05_box_still_weight > 0):
            loaded05 = present & (stage == 4) if stage is not None else torch.zeros_like(present)
            if recovery is not None:
                loaded05 = loaded05 & ~recovery
            if stop_active is not None:
                loaded05 = loaded05 | (stop_active & present & (mode == CommandMode.CARRY_MOVE))
            if loaded05_slip_weight > 0:
                rel_vz = box_vel[..., 2] - velocity[..., 2]
                pen_vz = (torch.relu(-rel_vz - .08) / .25).clamp_max(2.).square()
                cur_dz = box_pos[..., 2] - root_pos[..., 2]
                pen_dz = (torch.relu((dz_target - cur_dz) - .02) / .04).clamp_max(2.).square()
                slip = torch.where(loaded05, .5 * (pen_vz + pen_dz), 0.)
                regularization = regularization - loaded05_slip_weight * slip * CONTROL_DT
            if loaded05_detach_weight > 0:
                neither = ((1. - contacts[..., 2]) * (1. - contacts[..., 3])
                           if wrist_joint is None else wrist_joint[..., 0])
                regularization = regularization - loaded05_detach_weight * torch.where(loaded05, neither, 0.) * CONTROL_DT
            if loaded05_box_still_weight > 0:
                zero_vel = (cmd[..., :2].square().sum(-1) < 1e-8) & (cmd[..., 2].abs() < 1e-4)
                box_still = _gaussian(box_vel.square().sum(-1), .10) * _gaussian(box_omega.square().sum(-1), .25) - 1.
                still = torch.where(loaded05 & zero_vel, box_still, 0.)
                regularization = regularization + loaded05_box_still_weight * still * CONTROL_DT
        hold_distance = (dx - .25).square() + dy.square() + (dz - dz_target).square()
        carry_held = (level + _gaussian(hold_distance, .25)) * .5
        style = terms["body_style"]
        if local_ref_reward and "local_track" in terms:
            local_box = terms["local_box_track"] if "local_box_track" in terms else terms["box_track"]
            absolute = terms["local_track"] - style + local_box
        else:
            absolute = terms["track"] - style + terms["box_track"]
        carrying = present & (mode == CommandMode.CARRY_MOVE)
        stable_box = torch.where(carrying, both_hands * carry_held, 0.) * CONTROL_DT
        reference_reward = style + .4 * absolute + stable_box
        empty_pose_score = None
        if v4_idle_posture:
            torso_R = terms.get("torso_R", root_rot)
            q_cur = state[4]
            torso_up = torso_R[..., 2, 2].clamp(0., 1.)
            arm_rest = self.arm_rest_q.to(device=q_cur.device, dtype=q_cur.dtype)
            arm_mse = (q_cur[..., self.arms] - arm_rest).square().mean(-1)
            r_arm_pose = (.50 * _sharp(arm_mse, .65) + .35 * _gaussian(arm_mse, .35)
                          + .15 * _gaussian(arm_mse, .15))
            r_waist_zero = (_gaussian(q_cur[..., self.waist].square().mean(-1), .12)
                            if self.waist else torch.ones_like(r_arm_pose))
            empty_pose_score = .60 * r_arm_pose + .25 * r_waist_zero + .15 * torso_up.square()
        if zero_cmd_cont_stab_weight > 0:
            speed_sq, yaw_sq = velocity[..., :2].square().sum(-1), angular_velocity[..., 2].square()
            upright_gate = torch.sigmoid((root_rot[..., 2, 2] - .85) / .03)
            drift_xy_sq, drift_yaw_sq = (None, None) if dwell_drift is None else dwell_drift
            stability = stop_stability(speed_sq, yaw_sq, feet_speed, joint_velocity.square().mean(-1),
                                       both_feet, carrying, drift_xy_sq, drift_yaw_sq,
                                       empty_pose_score=empty_pose_score, empty_pose_weight=idle_stop_pose_weight,
                                       v4_zero_stop=v4_zero_stop)
            cost = torch.where(active_zero, upright_gate * stability, 0.)
            regularization = regularization + zero_cmd_cont_stab_weight * cost * CONTROL_DT
            if v4_idle_posture and idle_arm_quad_weight > 0:
                arm_quad_cost = -float(idle_arm_quad_weight) * arm_mse.clamp_max(2.5)
                regularization = regularization + torch.where(active_zero & ~carrying, upright_gate * arm_quad_cost, 0.) * CONTROL_DT
        if blend is None and override is None:
            return reference_reward + regularization

        if blend is not None and zero_cmd_stab_weight > 0:
            zero_mode = (mode == CommandMode.FREE_MOVE) | (mode == CommandMode.CARRY_MOVE)
            zero_vel = (cmd[..., :2].square().sum(-1) < 1e-8) & (cmd[..., 2].abs() < 1e-4)
            speed_sq = velocity[..., :2].square().sum(-1)
            calm = (root_rot[..., 2, 2] > .92) & (speed_sq < .25 ** 2)
            still_feet = _gaussian(feet_speed.mean(-1), .08)
            still_root = _gaussian(speed_sq, .08) * _gaussian(angular_velocity[..., 2].square(), .15)
            still_joints = _gaussian(joint_velocity.square().mean(-1), .80)
            stability = .40 * both_feet + .25 * still_feet + .20 * still_root + .15 * still_joints
            regularization = regularization + zero_cmd_stab_weight * torch.where(
                zero_mode & zero_vel & calm, (stability - 1.).clamp_max(0.), 0.) * CONTROL_DT

        # Preserve the separate legacy gradient paths when the override is disabled.
        if override is None and causal_heading is None:
            heading = yaw_mat(root_rot)
        local_velocity = mv3(heading.transpose(-1, -2), velocity)
        vel_error = (local_velocity[..., :2] - cmd[..., :2]).square().sum(-1)
        yaw_rate = (heading_yaw_rate(root_rot, angular_velocity)
                    if cmd_causal_align and causal_heading is not None else angular_velocity[..., 2])
        yaw_error = (yaw_rate - cmd[..., 2]).square()
        up = ((root_pos[..., 2] - .18) / .60).clamp(0, 1) * root_rot[..., 2, 2].clamp(0, 1)
        if v4_idle_posture:
            up_torso = ((root_pos[..., 2] - .18) / .60).clamp(0, 1) * torch.minimum(
                root_rot[..., 2, 2], torso_R[..., 2, 2]).clamp(0, 1)
            r_arm_still = _gaussian(joint_velocity[..., self.arms].square().mean(-1), 2.)
            w_a, w_w, w_s = float(idle_arm_rest_weight), float(idle_waist_zero_weight), .15
            w_u = max(0., 1. - w_a - w_w - w_s)
            free_base = w_u * up_torso + w_a * r_arm_pose + w_w * r_waist_zero + w_s * r_arm_still
        else:
            free_base = .9 * up + .1 * _gaussian(joint_velocity[..., self.arms].square().mean(-1), 2.)

        palms = terms["body_p"][..., self.palms, :] - box_pos[..., None, :]
        local_palms = mv3(box_rot.transpose(-1, -2).unsqueeze(-3), palms)
        per_palm_err = (local_palms.abs() - scene[..., None, 1:4]).relu().square().sum(-1)
        palm_error = per_palm_err.mean(-1)
        palm_mid_sq = palms.mean(-2).square().sum(-1)
        reach = (.20 * _gaussian(palm_error, .75) + .80 * _gaussian(palm_error, .18)) * (.8 + .2 * _gaussian(palm_mid_sq, .20))
        analytic_grasp = _gaussian(per_palm_err[..., 0], .05) * _gaussian(per_palm_err[..., 1], .05) * _gaussian(palm_mid_sq, .14)
        grasp_gate = .80 * both_hands + .20 * analytic_grasp
        if v4_table_clearance and cmd.shape[-1] == 10:
            target_z = (cmd[..., 7] + cmd[..., 9]).clamp(.68, .92)
            lift_height = (box_pos[..., 2] - box_pos[..., 2].clamp(target_z - .05, target_z + .10)).square()
        else:
            lift_height = (box_pos[..., 2] - box_pos[..., 2].clamp(.75, .90)).square()
        lift = .32 * reach + .68 * grasp_gate * (.4 + .6 * _gaussian(lift_height, .22) * level)
        carry = both_hands * carry_held + (1. - both_hands) * (.15 * _gaussian(palm_error, .30))

        table_delta_xy, half_xy, table_top, floor_target = place_geometry(box_pos, scene, table_meta)
        support_xy = table_delta_xy.square().sum(-1)
        support_height = torch.where(floor_target, 0., table_top)
        bottom = self.box_bottom(state, scene)
        support_z = (bottom - support_height).square()
        overhang_sq = (table_delta_xy.abs() - (half_xy - .05)).relu().square().sum(-1)
        xy_align = torch.where(floor_target, _gaussian(support_xy, .35),
                               _gaussian(support_xy, .20) * _gaussian(overhang_sq, .06))
        approach_xy = torch.where(floor_target, _gaussian(support_xy, .60), _gaussian(support_xy, .45))
        near_target = _gaussian(support_xy, .45)
        approach_support = (.5 * (approach_xy + near_target * _gaussian(support_z, .50))
                            + .5 * (1. - near_target) * both_hands * carry_held)
        support = (xy_align * _gaussian(support_z, .08)
                   * _gaussian(box_vel.square().sum(-1), .22)
                   * _gaussian(box_omega.square().sum(-1), .50))
        released = (1 - contacts[..., 2]) * (1 - contacts[..., 3]) if wrist_joint is None else wrist_joint[..., 0]
        detached_palms = terms["body_p"][..., self.palms, :] - box_pos.detach()[..., None, :]
        detached_local_palms = mv3(box_rot.detach().transpose(-1, -2).unsqueeze(-3), detached_palms)
        palm_clear_sq = (detached_local_palms.abs() - scene[..., None, 1:4]).relu().square().sum(-1).mean(-1)
        hand_clear = 1. - _gaussian(palm_clear_sq, .08)
        release_score = released * (.65 + .35 * hand_clear)
        place = .20 * approach_support + .52 * support + .28 * support.detach() * release_score * (.5 + .5 * up)
        free = torch.where(present, free_base * (.30 + .70 * support * released), free_base)

        skills = torch.stack((free, lift * present, carry * present, place * present), -1)
        skill = (skills * cmd[..., 3:7]).sum(-1)
        if v4_cmd_decouple:
            r_vel = .35 * _gaussian(vel_error, .50) + .40 * _gaussian(vel_error, .20) + .25 * _sharp(vel_error, .10)
            r_yaw = .40 * _gaussian(yaw_error, .60) + .35 * _gaussian(yaw_error, .25) + .25 * _sharp(yaw_error, .12)
            task = r_vel + .5 * r_yaw + skill
        else:
            task = _gaussian(vel_error, .25) + .5 * _gaussian(yaw_error, .4) + skill
        if cmd.shape[-1] == 10:
            pitch = torch.atan2(-root_rot[..., 2, 0], root_rot[..., 2, 2])
            if v4_idle_posture:
                torso_pitch = torch.atan2(-torso_R[..., 2, 0], torso_R[..., 2, 2])
                pitch = torch.where(mode == CommandMode.FREE_MOVE, torso_pitch, pitch)
            box_z_rel = torch.where(present, box_pos[..., 2] - root_pos[..., 2], 0.)
            z_width, pitch_width = (.16, .35) if v4_cmd_decouple else (.12, .25)
            posture = (.5 * _gaussian((root_pos[..., 2] - cmd[..., 7]).square(), z_width)
                       + .5 * _gaussian((pitch - cmd[..., 8]).square(), pitch_width)
                       + torch.where(present, .5 * _gaussian((box_z_rel - cmd[..., 9]).square(), z_width), 0.))
            task = task + posture
            task_cap = 3.5 + .5 * present.to(task.dtype)
        else:
            task_cap = 2.5
        # Match the positive reward cap on both sides of the blend for each command and scene.
        style_cap = 2. * CONTROL_DT
        if track_cap is None:
            box_cap = (cfg.w_box_pos + cfg.w_box_ori + cfg.w_box_linvel + cfg.w_box_angvel) * CONTROL_DT
            foot_cap = cfg.foot_weight(present) * CONTROL_DT if len(self.feet) else 0.
            reference_cap = style_cap + .4 * (MAX_STEP_REWARD + foot_cap - style_cap + box_cap * present)
            reference_cap = reference_cap + carrying * CONTROL_DT
        else:
            reference_cap = track_cap
        command_reward = .3 * style + (reference_cap - .3 * style_cap) * (task / task_cap)
        base = reference_reward if blend is None else torch.lerp(reference_reward, command_reward, blend)
        if override is not None:
            # Online commands replace both the reference trajectory and its stride style.
            base = torch.where(override, reference_cap * (task / task_cap), base)
        return base + regularization

    def physical_success(self, state, scene, contacts, stage, recovery_complete, lifted, table_meta=None):
        box_pos, _, box_vel, box_omega = state[6:]
        both = contacts[..., 2:].all(-1)
        delta, half, table_top, floor = place_geometry(box_pos, scene, table_meta)
        above_table = (delta.abs() <= half).all(-1)
        bottom = self.box_bottom(state, scene)
        on_table = above_table & ((bottom - table_top).abs() <= .04) & (box_vel.norm(dim=-1) <= .15)
        on_floor = (bottom <= .04) & (box_vel[..., 2].abs() <= .15)
        supported = torch.where(floor, on_floor, on_table)
        placed = (scene[..., 0].bool() & supported & (box_omega.norm(dim=-1) <= .50)
                  & ~contacts[..., 2:].any(-1) & (~recovery_complete | self.upright(state)))
        upright = self.upright(state)
        stage4_ok = upright & (~scene[..., 0].bool() | both)
        return torch.where(stage == 0, lifted & both, torch.where(stage == 1, both,
                           torch.where(stage == 2, placed, torch.where(stage == 4, stage4_ok, upright))))


class CarryPhysicalStats:
    """Track physical completion through clip end, including after a strict tracking failure."""

    TABLE_PENETRATION_THRESHOLD_M = .01
    GRASP_ACQUIRE_WINDOW = 5
    GRASP_ACQUIRE_CONSEC = 2
    SUSTAINED_LOST_GRIP_STREAK = 3
    MAX_RELATIVE_BOX_DROP_M = .04
    MAX_HARD_BOX_DROP_M = .08
    MAX_DROP_STREAK = 15
    TERMINAL_DROP_WINDOW = 25
    MAX_RELATIVE_BOX_FALL_VEL_MPS = .35
    MAX_INSTANT_FALL_VEL_MPS = .60
    FALL_VEL_WINDOW = 3
    GRASP_BASELINE_START = 5
    GRASP_BASELINE_END = 15
    MIN_BOX_BOTTOM_M = .03

    def __init__(self, task, clips, *, audit_safety: bool = False):
        motion = task.mdp.motion
        self.task = task
        self.stages = task.stages[clips]
        self.recovery = task.recovery_clips[clips].clone()
        self.scenes = motion.scenes[clips]
        self.ends = motion.clip_end[clips]
        self.recovery_complete = motion.recovery_complete[clips]
        self.active = torch.ones_like(self.ends, dtype=torch.bool)
        self.valid = self.active.clone()  # keep padded rows out of summaries after active shrinks
        self.failed = torch.zeros_like(self.active)
        self.completed = torch.zeros_like(self.active)
        self.lifted = torch.zeros_like(self.active)
        self.lost_grip = torch.zeros_like(self.active)
        self.completed_legacy_strict = torch.zeros_like(self.active)
        self.step_count = torch.zeros_like(self.ends, dtype=torch.long)
        self.acquire_consec = torch.zeros_like(self.step_count)
        self.grasp_established = torch.zeros_like(self.active)
        self.acquire_failed = torch.zeros_like(self.active)
        self.grasp_ref_dz = self.scenes.new_zeros(self.ends.shape)
        self.post_grasp_steps = torch.zeros_like(self.step_count)
        self.single_hand_loss_steps = torch.zeros_like(self.step_count)
        self.dual_hand_detach_steps = torch.zeros_like(self.step_count)
        self.dual_detach_streak = torch.zeros_like(self.step_count)
        self.max_dual_detach_streak = torch.zeros_like(self.step_count)
        self.dual_detach_events = torch.zeros_like(self.step_count)
        self.dual_detach_event_hist = self.step_count.new_zeros((self.step_count.numel(), 3))
        self.max_cmd_comp_drop_m = torch.zeros_like(self.grasp_ref_dz)
        self.min_rel_vz_mps = torch.zeros_like(self.grasp_ref_dz)
        self.terminal_grasp_success = torch.zeros_like(self.active)
        self.non_both_streak = torch.zeros_like(self.step_count)
        self.max_non_both_streak = torch.zeros_like(self.step_count)
        self.re_grasp_count = torch.zeros_like(self.step_count)
        self.prev_both_post_grasp = torch.zeros_like(self.active)
        self.sustained_lost_grip = torch.zeros_like(self.active)
        self.dual_hand_detach_failed = torch.zeros_like(self.active)
        self.box_slip_drop_failed = torch.zeros_like(self.active)
        self.nonfinite_failed = torch.zeros_like(self.active)
        self.safety_failed = torch.zeros_like(self.active)
        self.grasp_ref_cmd_dz = torch.zeros_like(self.grasp_ref_dz)
        self.baseline_dz_sum = torch.zeros_like(self.grasp_ref_dz)
        self.baseline_dz_count = torch.zeros_like(self.step_count)
        self.drop_streak = torch.zeros_like(self.step_count)
        self.max_drop_streak = torch.zeros_like(self.step_count)
        self.drop_tail_ring = self.grasp_ref_dz.new_zeros((self.step_count.numel(), self.TERMINAL_DROP_WINDOW))
        self.drop_tail_count = torch.zeros_like(self.step_count)
        self._tail_slots = torch.arange(self.TERMINAL_DROP_WINDOW, device=self.step_count.device)[None, :]
        self.vz_ring = self.grasp_ref_dz.new_zeros((self.step_count.numel(), self.FALL_VEL_WINDOW))
        self.vz_count = torch.zeros_like(self.step_count)
        self.in_drop_dip = torch.zeros_like(self.active)
        self.recovered_dip_count = torch.zeros_like(self.step_count)
        self.terminal_mean_drop_m = torch.zeros_like(self.grasp_ref_dz)
        self.loaded05_cmd_comp_slip_failed = torch.zeros_like(self.active)
        self.loaded05_vel_slip_failed = torch.zeros_like(self.active)
        self.clip_ids = torch.empty_like(clips)
        self.init_box_bot = torch.zeros_like(self.grasp_ref_dz)
        self._set_reference(clips)
        self.diag_step = self.step_count.new_zeros(())
        self.consec_both = torch.zeros_like(self.step_count)
        self.max_liftoff_m = torch.zeros_like(self.init_box_bot)
        self.t_first_both = torch.full_like(self.step_count, -1)
        self.t_consec2_both = torch.full_like(self.step_count, -1)
        self.t_true_liftoff = torch.full_like(self.step_count, -1)
        self.t_carry_mode = torch.full_like(self.step_count, -1)
        self.t_first_phys_fail = torch.full_like(self.step_count, -1)
        self.first_phys_reason = torch.full_like(self.step_count, -1)
        self.t_legacy_lifted = torch.full_like(self.step_count, -1)
        self.audit_safety = bool(audit_safety)
        if self.audit_safety:
            self.carry_steps = torch.zeros_like(self.ends, dtype=torch.long)
            self.carry_both_steps = torch.zeros_like(self.carry_steps)
            self.carry_ever_dropped = torch.zeros_like(self.active)
            self.table_penetration_steps = torch.zeros_like(self.carry_steps)
            self.max_table_penetration_m = self.scenes.new_zeros(self.ends.shape)
            self._valid_tables = self.table_meta.active

    def _set_reference(self, clips):
        motion = self.task.mdp.motion
        self.clip_ids.copy_(clips)
        self.scenes.copy_(motion.scenes[clips])
        tables = motion.table_meta[clips] if hasattr(motion, "table_meta") else scene_tables(self.scenes)
        if hasattr(self, "table_meta"):
            for name in tables.__annotations__:
                getattr(self.table_meta, name).copy_(getattr(tables, name))
        else:
            self.table_meta = tables
        if hasattr(motion, "box_pos"):
            start = motion.clip_start[clips]
            height = (motion.box_rot[start, 2, :].abs() * self.scenes[:, 1:4]).sum(-1)
            self.init_box_bot.copy_(motion.box_pos[start, 2] - height)

    def reset_inplace(self, active=None, *, clips=None):
        """Start a chunk without changing any tensor addresses used by the captured step."""
        if clips is not None:
            self._set_reference(clips)
        if active is None:
            self.valid.fill_(True)
        else:
            self.valid.copy_(active)
        self.active.copy_(self.valid)
        for field in (self.failed, self.completed, self.lifted, self.lost_grip, self.completed_legacy_strict,
                      self.step_count, self.acquire_consec, self.grasp_established, self.acquire_failed,
                      self.grasp_ref_dz, self.post_grasp_steps, self.single_hand_loss_steps, self.dual_hand_detach_steps,
                      self.non_both_streak, self.max_non_both_streak, self.re_grasp_count, self.prev_both_post_grasp,
                      self.sustained_lost_grip, self.dual_hand_detach_failed, self.box_slip_drop_failed,
                      self.nonfinite_failed, self.safety_failed, self.diag_step, self.consec_both,
                      self.max_liftoff_m, self.grasp_ref_cmd_dz, self.loaded05_cmd_comp_slip_failed,
                      self.loaded05_vel_slip_failed, self.dual_detach_streak, self.max_dual_detach_streak,
                      self.dual_detach_events, self.dual_detach_event_hist, self.max_cmd_comp_drop_m,
                      self.min_rel_vz_mps, self.terminal_grasp_success,
                      self.baseline_dz_sum, self.baseline_dz_count, self.drop_streak, self.max_drop_streak,
                      self.drop_tail_ring, self.drop_tail_count, self.vz_ring, self.vz_count,
                      self.in_drop_dip, self.recovered_dip_count, self.terminal_mean_drop_m):
            field.zero_()
        for field in (self.t_first_both, self.t_consec2_both, self.t_true_liftoff, self.t_carry_mode,
                      self.t_first_phys_fail, self.first_phys_reason, self.t_legacy_lifted):
            field.fill_(-1)
        if self.audit_safety:
            for field in (self.carry_steps, self.carry_both_steps, self.carry_ever_dropped,
                          self.table_penetration_steps, self.max_table_penetration_m):
                field.zero_()

    @property
    def loaded05(self):
        return self.valid & (self.stages == 4) & ~self.recovery & self.scenes[..., 0].bool()

    @property
    def loaded05_phys_failed(self):
        return self.loaded05 & self.failed

    def _track_detach(self, in_post, detached, terminal, cmd_comp_drop, rel_vz):
        prev = self.dual_detach_streak
        self.dual_detach_events.add_(detached & (prev == 0))
        current = torch.where(detached, prev + 1, 0)
        torch.maximum(self.max_dual_detach_streak, current, out=self.max_dual_detach_streak)
        # A recovery closes the previous streak. A terminal detach includes this step.
        closed = torch.where(terminal & detached, current, torch.where(in_post & ~detached, prev, 0))
        self.dual_detach_event_hist.add_(torch.stack((closed == 1, closed == 2, closed >= 3), dim=-1))
        self.dual_detach_streak.copy_(torch.where(terminal, 0, current))
        torch.maximum(self.max_cmd_comp_drop_m, torch.where(in_post, cmd_comp_drop, 0.), out=self.max_cmd_comp_drop_m)
        torch.minimum(self.min_rel_vz_mps, torch.where(in_post, rel_vz, 0.), out=self.min_rel_vz_mps)

    def _transient_regrasp_ok(self, max_steps, min_vz):
        # Evaluate independently of the zero-detach and uncompensated slip latches.
        return (self.loaded05 & self.terminal_grasp_success & ~self.acquire_failed & ~self.loaded05_phys_failed
                & ~self.nonfinite_failed & ~self.sustained_lost_grip & (self.dual_detach_events <= 2)
                & (self.post_grasp_steps > 0) & (50 * self.dual_hand_detach_steps <= self.post_grasp_steps)
                & (self.max_cmd_comp_drop_m <= .025) & (self.max_dual_detach_streak <= max_steps)
                & (self.min_rel_vz_mps >= min_vz))

    @property
    def transient_regrasp_20ms_ok(self):
        return self._transient_regrasp_ok(1, -.35)

    @property
    def transient_regrasp_40ms_ok(self):
        return self._transient_regrasp_ok(2, -.40)

    def _record_events(self, state, both, mode, step_phys_fail, step_nonfinite):
        act = self.active & (self.stages == 0)
        bottom = CarryStudentTask.box_bottom(state, self.scenes)
        if not hasattr(self.task.mdp.motion, "box_pos"):
            # Reference-free callers can only supply the first observation.
            self.init_box_bot.copy_(torch.where(act & (self.diag_step == 0), bottom, self.init_box_bot))
        rise = bottom - self.init_box_bot
        self.max_liftoff_m.copy_(torch.where(act & torch.isfinite(rise), self.max_liftoff_m.maximum(rise),
                                              self.max_liftoff_m))
        self.consec_both.copy_(torch.where(act, torch.where(both, self.consec_both + 1, 0), self.consec_both))
        # Mirror the hard margins only to explain a failure already reported by the task.
        reason = torch.where(state[0][:, 2] < .18, 0,
                             torch.where(state[1][:, 2, 2] < .35, 1, torch.where(bottom < .03, 2, 3)))
        first = act & step_phys_fail & (self.t_first_phys_fail < 0)
        self.first_phys_reason.copy_(torch.where(first, torch.where(step_nonfinite, 4, reason),
                                                 self.first_phys_reason))
        for stamp, event in ((self.t_first_both, both), (self.t_consec2_both, self.consec_both >= 2),
                             (self.t_true_liftoff, both & (rise >= .05)),
                             (self.t_carry_mode, mode == CommandMode.CARRY_MOVE),
                             (self.t_first_phys_fail, step_phys_fail), (self.t_legacy_lifted, self.lifted)):
            stamp.copy_(torch.where(act & event & (stamp < 0), self.diag_step, stamp))
        self.diag_step.add_(1)

    def add(self, state, contacts, cmd, frame, *, action_finite=None):
        # Compute all events on the rows active at the start of this step.
        act = self.active
        state_finite = torch.isfinite(torch.cat([x.flatten(1) for x in state], -1)).all(-1)
        act_fin = torch.ones_like(act) if action_finite is None else action_finite.bool()
        step_nonfinite = ~act_fin | ~state_finite
        mode = cmd[..., 3:7].argmax(-1)
        step_task_fail = self.task.failure(state, self.scenes, mode, self.recovery)
        step_phys_fail = step_task_fail | step_nonfinite
        end = frame + 1 >= self.ends
        both = contacts[..., 2:].all(-1)
        any_wrist = contacts[..., 2:].any(-1)
        neither = ~any_wrist
        loaded05 = self.loaded05
        cur_dz = state[6][..., 2] - state[0][..., 2]
        rel_vz = state[8][..., 2] - state[2][..., 2]

        in_acquire = act & loaded05 & ~self.grasp_established & ~self.acquire_failed
        self.step_count += in_acquire
        self.acquire_consec.copy_(torch.where(in_acquire, torch.where(both, self.acquire_consec + 1, 0),
                                               self.acquire_consec))
        newly_acquired = in_acquire & (self.acquire_consec >= self.GRASP_ACQUIRE_CONSEC)
        self.grasp_established |= newly_acquired
        self.grasp_ref_dz.copy_(torch.where(newly_acquired, cur_dz, self.grasp_ref_dz))
        cmd_dz = cmd[..., 9] if cmd.shape[-1] == 10 else 0.
        self.grasp_ref_cmd_dz.copy_(torch.where(newly_acquired, cmd_dz, self.grasp_ref_cmd_dz))
        self.prev_both_post_grasp |= newly_acquired
        # Confirmation on the last allowed step wins over expiration.
        self.acquire_failed |= in_acquire & (self.step_count >= self.GRASP_ACQUIRE_WINDOW) & ~self.grasp_established

        in_post = act & loaded05 & self.grasp_established & ~newly_acquired
        self.post_grasp_steps += in_post
        cur_comp_dz = cur_dz - cmd_dz
        acquire_comp_dz = self.grasp_ref_dz - self.grasp_ref_cmd_dz
        in_base_win = in_post & (self.post_grasp_steps >= self.GRASP_BASELINE_START) & (
            self.post_grasp_steps <= self.GRASP_BASELINE_END)
        baseline_dz = torch.where(
            self.baseline_dz_count > 0,
            self.baseline_dz_sum / self.baseline_dz_count.clamp_min(1),
            acquire_comp_dz,
        )
        cmd_comp_drop = baseline_dz - cur_comp_dz
        # Exclude hard drops inside frames 5-15 so a drop never poisons its own baseline.
        sample_base = in_base_win & (cmd_comp_drop <= self.MAX_HARD_BOX_DROP_M)
        self.baseline_dz_sum.add_(torch.where(sample_base, cur_comp_dz, 0.))
        self.baseline_dz_count.add_(sample_base)
        new_tail = torch.cat((self.drop_tail_ring[:, 1:], cmd_comp_drop[:, None]), dim=1)
        self.drop_tail_ring.copy_(torch.where(in_post[:, None], new_tail, self.drop_tail_ring))
        self.drop_tail_count.copy_(torch.where(
            in_post, (self.drop_tail_count + 1).clamp_max(self.TERMINAL_DROP_WINDOW), self.drop_tail_count))
        tail_mask = self._tail_slots >= (self.TERMINAL_DROP_WINDOW - self.drop_tail_count[:, None])
        term_mean_drop = (torch.where(tail_mask, self.drop_tail_ring, 0.).sum(-1)
                          / self.drop_tail_count.clamp_min(1))
        self.terminal_mean_drop_m.copy_(torch.where(in_post & end, term_mean_drop, self.terminal_mean_drop_m))
        new_vz = torch.cat((self.vz_ring[:, 1:], rel_vz[:, None]), dim=1)
        self.vz_ring.copy_(torch.where(in_post[:, None], new_vz, self.vz_ring))
        self.vz_count.copy_(torch.where(
            in_post, (self.vz_count + 1).clamp_max(self.FALL_VEL_WINDOW), self.vz_count))
        vz_mean3 = self.vz_ring.sum(-1) / self.FALL_VEL_WINDOW

        bottom = self.task.box_bottom(state, self.scenes)
        cur_deep = cmd_comp_drop > self.MAX_RELATIVE_BOX_DROP_M
        prev_drop_streak = self.drop_streak
        next_drop_streak = torch.where(in_post, torch.where(cur_deep, prev_drop_streak + 1, 0), prev_drop_streak)
        self.drop_streak.copy_(next_drop_streak)
        torch.maximum(self.max_drop_streak, next_drop_streak, out=self.max_drop_streak)
        step_hard_drop = in_post & (cmd_comp_drop > self.MAX_HARD_BOX_DROP_M)
        step_sustained_drop = in_post & (next_drop_streak >= self.MAX_DROP_STREAK)
        step_bottom_drop = in_post & (bottom < self.MIN_BOX_BOTTOM_M)
        step_terminal_drop = in_post & end & (term_mean_drop > self.MAX_RELATIVE_BOX_DROP_M)
        step_vel_slip = in_post & (
            (rel_vz < -self.MAX_INSTANT_FALL_VEL_MPS)
            | ((self.vz_count >= self.FALL_VEL_WINDOW) & (vz_mean3 < -self.MAX_RELATIVE_BOX_FALL_VEL_MPS))
        )
        step_drop_geom = step_hard_drop | step_sustained_drop | step_bottom_drop | step_terminal_drop
        step_slip_drop = step_drop_geom | step_vel_slip
        closed_dip = in_post & self.in_drop_dip & ~cur_deep & ~step_slip_drop & (prev_drop_streak < self.MAX_DROP_STREAK)
        self.recovered_dip_count.add_(closed_dip)
        self.in_drop_dip.copy_(torch.where(in_post, cur_deep & ~step_slip_drop, self.in_drop_dip))

        self.loaded05_cmd_comp_slip_failed |= step_drop_geom
        self.loaded05_vel_slip_failed |= step_vel_slip
        self.single_hand_loss_steps += in_post & any_wrist & ~both
        self.dual_hand_detach_steps += in_post & neither
        self.non_both_streak.copy_(torch.where(in_post, torch.where(both, 0, self.non_both_streak + 1),
                                                self.non_both_streak))
        torch.maximum(self.max_non_both_streak, self.non_both_streak, out=self.max_non_both_streak)
        self.re_grasp_count += in_post & both & ~self.prev_both_post_grasp
        self.prev_both_post_grasp.copy_(torch.where(in_post, both, self.prev_both_post_grasp))
        step_sustained_loss = in_post & (self.non_both_streak >= self.SUSTAINED_LOST_GRIP_STREAK)
        step_dual_detach = in_post & neither

        # Physical failure is also the WM survival label. Contact safety has its own latch.
        self.lifted |= act & (state[6][..., 2] >= .65) & both
        self.failed |= act & step_phys_fail
        self.nonfinite_failed |= act & step_nonfinite
        self.sustained_lost_grip |= step_sustained_loss
        self.dual_hand_detach_failed |= step_dual_detach
        self.box_slip_drop_failed |= step_slip_drop
        self.safety_failed |= act & (step_phys_fail | step_sustained_loss | step_dual_detach | step_slip_drop)
        self.lost_grip |= act & loaded05 & ~both

        # Include failures on the terminal step in both completion definitions.
        success = self.task.physical_success(state, self.scenes, contacts, self.stages, self.recovery_complete, self.lifted, self.table_meta)
        grasp_required_ok = ~loaded05 | self.grasp_established
        self._track_detach(in_post, step_dual_detach, act & (end | step_phys_fail), cmd_comp_drop, rel_vz)
        self.terminal_grasp_success |= act & end & loaded05 & grasp_required_ok & success
        self.completed |= act & end & ~self.safety_failed & grasp_required_ok & success
        self.completed_legacy_strict |= act & end & ~self.failed & ~self.lost_grip & success
        self._record_events(state, both, mode, step_phys_fail, step_nonfinite)
        if self.audit_safety:
            self._audit_frame(state, contacts)
        self.active &= ~(self.failed | end)

    def stage0_event_taxonomy(self, clip_names=None, include_per_clip=False) -> dict:
        """Classify once on the host. Keep repeated evaluations of a clip as separate rows."""
        counts = dict(ok=0, F0_nonfinite=0, F1_never_grasped=0, F2_grasped_not_lifted=0,
                      F3_post_lift_fail=0, F4_tilt_root_pre_lift=0)
        reason_names = {0: "root_z", 1: "tilt", 2: "box_bot", 3: "box_dist", 4: "nonfinite", -1: "none"}
        reasons = dict.fromkeys(reason_names.values(), 0)
        labels = dict(late_grasp=0, clock_before_grasp=0, legacy_lift_only=0)
        fields = ("first_phys_reason", "t_first_both", "t_consec2_both", "t_true_liftoff", "t_carry_mode",
                  "t_first_phys_fail", "t_legacy_lifted", "completed", "nonfinite_failed", "lifted")
        data = {key: getattr(self, key).tolist() for key in fields}
        rows = (self.valid & (self.stages == 0)).nonzero().flatten().tolist()
        result = dict(n_clips=len(rows), counts=counts, post_lift_reasons=reasons, labels=labels)
        if include_per_clip:
            result["per_clip"] = []
            names = getattr(self.task.mdp.motion, "names", None)
            ids = self.clip_ids.tolist()
            heights = self.max_liftoff_m.tolist()
        for i in rows:
            row = {key: values[i] for key, values in data.items()}
            reason, fail = row["first_phys_reason"], row["t_first_phys_fail"]
            lift, grasp, carry = row["t_true_liftoff"], row["t_consec2_both"], row["t_carry_mode"]
            if row["completed"]:
                category = "ok"
            elif row["nonfinite_failed"]:
                category = "F0_nonfinite"
            elif fail >= 0 and reason in (0, 1) and (lift < 0 or fail <= lift):
                category = "F4_tilt_root_pre_lift"
            elif lift >= 0:
                category = "F3_post_lift_fail"
                reasons[reason_names[reason]] += 1
            elif grasp >= 0:
                category = "F2_grasped_not_lifted"
            else:
                category = "F1_never_grasped"
            counts[category] += 1
            tags = dict(late_grasp=grasp > carry >= 0, clock_before_grasp=carry >= 0 and (grasp < 0 or grasp > carry),
                        legacy_lift_only=row["lifted"] and lift < 0)
            for key, flag in tags.items():
                labels[key] += int(flag)
            if include_per_clip:
                name = clip_names[i] if clip_names is not None else (names[ids[i]] if names else str(ids[i]))
                result["per_clip"].append(dict(clip=name, category=category, max_liftoff_m=heights[i], **row, **tags))
        return result

    def task_failed_loaded05(self):
        """Count the union once per loaded zero-stand rollout after the clip has ended."""
        return self.loaded05 & (self.acquire_failed | self.safety_failed | ~self.completed)

    def loaded05_counts(self, *, full_rollout=True, group=None):
        """Device-side counts for aggregation across probe chunks."""
        loaded = self.loaded05
        if group is not None:
            loaded = loaded & group
        fields = dict(acquire_failed=self.acquire_failed, safety_failed=self.safety_failed,
                      phys_failed=self.loaded05_phys_failed, cmd_comp_slip_failed=self.loaded05_cmd_comp_slip_failed,
                      vel_slip_failed=self.loaded05_vel_slip_failed,
                      sustained_lost_grip=self.sustained_lost_grip,
                      dual_hand_detach_failed=self.dual_hand_detach_failed, box_slip_drop_failed=self.box_slip_drop_failed,
                      nonfinite_failed=self.nonfinite_failed, legacy_lost_grip=self.lost_grip)
        # A fixed-horizon probe cannot treat every unfinished clip as a task failure.
        if full_rollout:
            fields.update(completed=self.completed, completed_legacy_strict=self.completed_legacy_strict,
                          task_failed_union=self.task_failed_loaded05())
        return dict(n_clips=loaded.sum(), **{key: (loaded & flag).sum() for key, flag in fields.items()})

    def loaded05_summary(self, *, full_rollout=True):
        def summary(group=None):
            counts = self.loaded05_counts(full_rollout=full_rollout, group=group)
            mask = self.loaded05 if group is None else self.loaded05 & group
            counts["dual_detach_events_total"] = (mask * self.dual_detach_events).sum()
            counts["recovered_dip_count"] = (mask * self.recovered_dip_count).sum()
            peaks = mask * self.max_dual_detach_streak
            counts["max_dual_detach_streak_max"] = peaks.max() if peaks.numel() else peaks.new_zeros(())
            if full_rollout:
                counts["transient_regrasp_20ms_ok"] = (mask & self.transient_regrasp_20ms_ok).sum()
                counts["transient_regrasp_40ms_ok"] = (mask & self.transient_regrasp_40ms_ok).sum()
            row = dict(zip(counts, torch.stack(tuple(counts.values())).tolist()))
            row["dual_detach_event_hist"] = (mask[:, None] * self.dual_detach_event_hist).sum(0).tolist()
            return row

        result = summary()
        names = getattr(self.task.mdp.motion, "names", None)
        ids = self.clip_ids.tolist()
        for prefix in ("B", "C"):
            mask = self.valid.new_tensor([names is not None and names[i].split("/")[-1].startswith(prefix + "_")
                                          for i in ids])
            result[f"group_{prefix.lower()}"] = summary(mask)
        return result

    def _audit_frame(self, state, contacts):
        carry = self.active & (self.stages == 1)
        both = contacts[..., 2:].all(-1)
        self.carry_steps += carry.long()
        self.carry_both_steps += (carry & both).long()
        self.carry_ever_dropped |= carry & ~both

        mdp = self.task.mdp
        if getattr(mdp, "table_sampler", None) is not None and hasattr(mdp.motion, "table_meta"):
            bp, bR = mdp.kin.forward(*state[:6], all_bodies=True)[:2]
            frame_pen_m = mdp.table_sampler.penetration(bp, bR, self.table_meta)
        else:
            body_p = mdp.kin.forward(*state[:6])[0]
            frame_pen_m = (-table_sdf(body_p, self.table_meta).amin(-1)).clamp_min(0.)
        self.table_penetration_steps += (self.active & (frame_pen_m > self.TABLE_PENETRATION_THRESHOLD_M)).long()
        torch.maximum(self.max_table_penetration_m, torch.where(self.active, frame_pen_m, 0.),
                      out=self.max_table_penetration_m)

    def safety_summary(self) -> dict:
        """Report one observation per rollout, with contact coverage weighted by active carry frames."""
        if not self.audit_safety:
            return {}
        stages = self.stages.cpu()
        depths = self.max_table_penetration_m.float().cpu()
        threshold = self.TABLE_PENETRATION_THRESHOLD_M
        carry_steps = int(self.carry_steps.sum())
        contact = dict(
            carry_continuous_contact_rate=int(self.carry_both_steps.sum()) / carry_steps if carry_steps else None,
            carry_drop_clip_count=int(self.carry_ever_dropped.sum()),
        )

        def penetration_stats(values):
            return dict(table_penetration_clip_count=int((values > threshold).sum()),
                        max_table_penetration_m=float(values.max()) if values.numel() else None)

        stage_names = getattr(self.task.mdp.motion, "stage_names", STAGES)
        per_stage = {name: penetration_stats(depths[stages == i]) for i, name in enumerate(stage_names)}
        per_stage[STAGES[1]].update(contact)
        summary = penetration_stats(depths)
        n = depths.numel()
        summary.update(
            carry_clips=int((stages == 1).sum()), **contact,
            table_penetration_threshold_m=threshold,
            table_volume_mode="oriented_slab_pedestal",
            table_penetration_rate=summary["table_penetration_clip_count"] / n if n else None,
            p95_table_penetration_m=float(torch.quantile(depths, .95)) if n else None,
            per_stage=per_stage,
        )
        return summary


@dataclass(frozen=True)
class LocalTrackingLimits:
    """Provisional local tolerances, in m, rad, m/s and rad/s."""
    box_rmse_m: float = .20
    box_p95_m: float = .30
    box_angle_rmse_rad: float = .75
    xy_speed_rmse: float = .50
    yaw_rate_rmse: float = .80
    lift_tail_steps: int = 10
    stand_speed_rmse: float = LIMITS["A"].rms_mps
    stand_yaw_rmse: float = LIMITS["A"].rms_rad_s
    loaded_stand_speed_rmse: float = LIMITS["B"].rms_mps
    loaded_stand_yaw_rmse: float = LIMITS["B"].rms_rad_s


class UnifiedFiveTaskStats:
    """One row per rollout. Score the full clip independently of strict tracking termination."""

    def __init__(self, task, clips, limits=LocalTrackingLimits()):
        self.task, self.limits = task, limits
        m = self.motion = task.mdp.motion
        self.clips = clips
        self.stage = task.stages[clips]
        self.scene = m.scenes[clips]
        self.table_meta = m.table_meta[clips] if hasattr(m, "table_meta") else scene_tables(self.scene)
        self.start, self.end = m.clip_start[clips], m.clip_end[clips]
        self.recovery = m.recovery_complete[clips]
        self.present = self.scene[:, 0].bool()
        self.zero = (self.stage == 4) & ~task.recovery_clips[clips]
        self.loaded = self.zero & self.present
        self.zero_ids = self.zero.nonzero().flatten()
        cuts = getattr(getattr(m, "commands", None), "zero_start", None)
        self.cut = (cuts if cuts is not None else zero_start_frames(m))[clips] - self.start
        self.moving = self.zero & (self.cut > 0)
        # Count policy transitions independently of the clamped reference index.
        self.transitions = torch.where(self.moving, self.cut + EVAL_HOLD, self.end - self.start)
        self.stand_length = int(self.transitions[self.zero_ids].max()) if len(self.zero_ids) else 0
        self.stand_trace = []
        self.stand_rows = []
        self.stand_limits = {
            kind: replace(lim, rms_mps=limits.loaded_stand_speed_rmse if kind in "BD" else limits.stand_speed_rmse,
                          rms_rad_s=limits.loaded_stand_yaw_rmse if kind in "BD" else limits.stand_yaw_rmse)
            for kind, lim in LIMITS.items()
        }
        self.active = torch.ones_like(clips, dtype=torch.bool)
        self.prev_xy = m.root_p[self.start, :2]
        self.yaw_u = init_causal_yaw_u(m.root_R[self.start])
        self.ref_yaw_u = self.yaw_u.clone()
        half = (m.box_rot[self.start, 2].abs() * self.scene[:, 1:4]).sum(-1)
        self.init_box_bot = m.box_pos[self.start, 2] - half
        for name in ("failed", "nonfinite", "true_lifted", "acquired", "terminal_grasp", "upright",
                     "placement_ok", "placement_and_recovery_ok", "lift_ok",
                     "drop_failed", "vel_slip_failed", "in_drop_dip"):
            setattr(self, name, torch.zeros_like(self.active))
        for name in ("both_run", "release_run", "post_steps", "single_loss", "dual_loss", "dual_run",
                     "max_dual_streak", "dual_detach_events", "loss_run", "max_loss_run", "samples",
                     "baseline_count", "drop_streak", "max_drop_streak", "drop_tail_count",
                     "vz_count", "recovered_dip_count"):
            setattr(self, name, torch.zeros_like(clips))
        for name in ("ref_path", "sim_path", "grasp_height", "baseline_sum", "max_drop", "min_rel_vz",
                     "terminal_mean_drop", "angle_ss", "pos_ss"):
            setattr(self, name, torch.zeros_like(self.init_box_bot))
        self.drop_tail_ring = self.init_box_bot.new_zeros((len(clips), CarryPhysicalStats.TERMINAL_DROP_WINDOW))
        self._tail_slots = torch.arange(CarryPhysicalStats.TERMINAL_DROP_WINDOW, device=clips.device)[None, :]
        self.vz_ring = self.init_box_bot.new_zeros((len(clips), CarryPhysicalStats.FALL_VEL_WINDOW))
        self.velocity_ss = torch.zeros_like(m.root_p[self.start])
        self.position_errors = []

    def begin(self, state):
        """Capture the actual reset pose before the first action, including reset noise."""
        if self.stand_length:
            self._stand_sample(state, torch.zeros_like(self.zero), torch.zeros_like(self.zero))

    def _stand_sample(self, state, unsafe, moving_cmd):
        p, rot, v, w = state[:4]
        i = self.zero_ids
        yaw = torch.atan2(rot[i, 1, 0], rot[i, 0, 0])
        vx, vy = v[i, :2].unbind(-1)
        c, s = yaw.cos(), yaw.sin()
        self.stand_trace.append(torch.stack((p[i, 0], p[i, 1], yaw, v[i, :2].norm(dim=-1), w[i, 2],
                                             unsafe[i], moving_cmd[i], c * vx + s * vy, c * vy - s * vx), -1))

    def _stand_scores(self, speed):
        stopped = torch.zeros_like(self.zero)
        if not self.stand_length:
            return stopped
        trace = torch.stack(self.stand_trace).cpu()
        tail_rms = []
        self.stand_rows = []
        # Transfer the small 05 cohort once, outside the simulation loop.
        info = torch.stack((self.clips, self.cut, self.transitions, self.loaded.long()), -1)[self.zero_ids]
        for j, (i, (clip, cut, end, loaded)) in enumerate(zip(self.zero_ids.tolist(), info.tolist())):
            kind = ("D" if loaded else "C") if cut else ("B" if loaded else "A")
            segment = trace[cut:end + 1, j].numpy()
            row = measure(kind, segment[:, :5], expected_steps=end - cut,
                          safe=not segment[1:, 5].any(), limits=self.stand_limits[kind])
            # Expose component diagnostics on exactly the same complete dwell tail as T_B.
            if row["rms_mps"] is None:
                tail_rms.append(trace.new_full((3,), torch.nan))
            else:
                tail_rms.append(trace[cut:end + 1, j][-TAIL:, [7, 8, 4]].square().mean(0).sqrt())
            before = int(trace[1:cut + 1, j, 6].sum())
            after = int(segment[1:, 6].sum())
            if after or (cut and not before):
                row["failures"].append("invalid_command")
                row["passed"] = False
            row.update(world=i, clip=self.motion.names[clip], cut=cut,
                       moving_steps_before=before, moving_steps_after=after)
            self.stand_rows.append(row)
        speed[self.zero_ids] = torch.stack(tail_rms).to(speed)
        stopped[self.zero_ids] = stopped.new_tensor([r["passed"] for r in self.stand_rows])
        return stopped

    def _grasp(self, both, neither, state, cmd, dest, bottom, end):
        P = CarryPhysicalStats
        # For loaded standing use the legacy five-step acquisition window.
        self.both_run = torch.where(self.active & both, self.both_run + 1, 0)
        self.release_run = torch.where(self.active & neither, self.release_run + 1, 0)
        post = self.active & self.acquired
        acquire = ~self.acquired & (self.both_run >= 2) & (~self.loaded | (dest - self.start <= 5))
        self.acquired |= acquire
        self.post_steps += post
        self.single_loss += post & ~both & ~neither
        dual = post & neither
        self.dual_loss += dual
        self.dual_detach_events += dual & (self.dual_run == 0)
        self.dual_run = torch.where(dual, self.dual_run + 1, 0)
        self.loss_run = torch.where(post & ~both, self.loss_run + 1, 0)
        self.max_dual_streak = self.max_dual_streak.maximum(self.dual_run)
        self.max_loss_run = self.max_loss_run.maximum(self.loss_run)
        height = state[6][:, 2] - state[0][:, 2] - (cmd[:, 9] if cmd.shape[1] == 10 else 0.)
        self.grasp_height = torch.where(acquire, height, self.grasp_height)
        in_base_win = post & (self.post_steps >= P.GRASP_BASELINE_START) & (self.post_steps <= P.GRASP_BASELINE_END)
        baseline = torch.where(self.baseline_count > 0,
                               self.baseline_sum / self.baseline_count.clamp_min(1),
                               self.grasp_height)
        drop = baseline - height
        sample_base = in_base_win & (drop <= P.MAX_HARD_BOX_DROP_M)
        self.baseline_sum = self.baseline_sum + torch.where(sample_base, height, 0.)
        self.baseline_count = self.baseline_count + sample_base
        rel_vz = state[8][:, 2] - state[2][:, 2]
        self.drop_tail_ring = torch.where(
            post[:, None], torch.cat((self.drop_tail_ring[:, 1:], drop[:, None]), dim=1), self.drop_tail_ring)
        self.drop_tail_count = torch.where(
            post, (self.drop_tail_count + 1).clamp_max(P.TERMINAL_DROP_WINDOW), self.drop_tail_count)
        tail_mask = self._tail_slots >= (P.TERMINAL_DROP_WINDOW - self.drop_tail_count[:, None])
        term_mean = torch.where(tail_mask, self.drop_tail_ring, 0.).sum(-1) / self.drop_tail_count.clamp_min(1)
        self.terminal_mean_drop = torch.where(post & end, term_mean, self.terminal_mean_drop)
        self.vz_ring = torch.where(
            post[:, None], torch.cat((self.vz_ring[:, 1:], rel_vz[:, None]), dim=1), self.vz_ring)
        self.vz_count = torch.where(
            post, (self.vz_count + 1).clamp_max(P.FALL_VEL_WINDOW), self.vz_count)
        vz_mean3 = self.vz_ring.sum(-1) / P.FALL_VEL_WINDOW
        cur_deep = drop > P.MAX_RELATIVE_BOX_DROP_M
        prev_streak = self.drop_streak
        self.drop_streak = torch.where(post, torch.where(cur_deep, prev_streak + 1, 0), prev_streak)
        self.max_drop_streak = self.max_drop_streak.maximum(self.drop_streak)
        step_drop_fail = post & (
            (drop > P.MAX_HARD_BOX_DROP_M)
            | (self.drop_streak >= P.MAX_DROP_STREAK)
            | (bottom < P.MIN_BOX_BOTTOM_M)
            | (end & (term_mean > P.MAX_RELATIVE_BOX_DROP_M))
        )
        step_vel_fail = post & (
            (rel_vz < -P.MAX_INSTANT_FALL_VEL_MPS)
            | ((self.vz_count >= P.FALL_VEL_WINDOW) & (vz_mean3 < -P.MAX_RELATIVE_BOX_FALL_VEL_MPS))
        )
        step_any = step_drop_fail | step_vel_fail
        closed_dip = post & self.in_drop_dip & ~cur_deep & ~step_any & (prev_streak < P.MAX_DROP_STREAK)
        self.recovered_dip_count = self.recovered_dip_count + closed_dip
        self.in_drop_dip = torch.where(post, cur_deep & ~step_any, self.in_drop_dip)
        self.drop_failed |= step_drop_fail
        self.vel_slip_failed |= step_vel_fail
        self.max_drop = self.max_drop.maximum(torch.where(post, drop, 0.))
        self.min_rel_vz = self.min_rel_vz.minimum(torch.where(post, rel_vz, 0.))

    def _track(self, state, cmd, dest):
        m, lim = self.motion, self.limits
        valid = self.active & ~self.failed
        valid &= (self.stage != 0) | (self.end - dest < lim.lift_tail_steps)
        # Keep native box diagnostics on the full zero-command phase, excluding the approach.
        valid &= ~self.zero | (dest > self.start + self.cut)
        R = state[1]
        finite_R = torch.isfinite(R).all(dim=(-2, -1))
        R_safe = torch.where(finite_R[:, None, None], R, torch.eye(3, device=R.device, dtype=R.dtype))
        heading_m, next_u = causal_safe_yaw_step(R_safe, self.yaw_u)
        ref_m, next_ref_u = causal_safe_yaw_step(m.root_R[dest], self.ref_yaw_u)
        self.yaw_u = torch.where((self.active & finite_R)[:, None], next_u, self.yaw_u)
        self.ref_yaw_u = torch.where(self.active[:, None], next_ref_u, self.ref_yaw_u)
        heading = heading_m.transpose(-1, -2)
        ref = ref_m.transpose(-1, -2)
        velocity = torch.cat((mv3(heading, state[2])[:, :2], state[3][:, 2:3]), -1)
        target = torch.where(self.zero[:, None], 0., cmd[:, :3])
        self.velocity_ss += torch.where(valid[:, None], (velocity - target).square(), 0.)
        delta = mv3(heading, state[6] - state[0]) - mv3(ref, m.box_pos[dest] - m.root_p[dest])
        trace = ((heading @ state[7]) * (ref @ m.box_rot[dest])).sum((-1, -2))
        angle = ((trace - 1.) / 2).clamp(-1, 1).acos()
        pos = delta.norm(dim=-1)
        self.samples += valid
        self.pos_ss += torch.where(valid, pos.square(), 0.)
        self.angle_ss += torch.where(valid, angle.square(), 0.)
        self.position_errors.append(torch.where(valid & self.present, pos, torch.nan))

    def add(self, state, contacts, cmd, frame, *, action_finite=None):
        p, R, _, _, _, _, box, _, vel, omega = state
        dest = frame + 1
        terminal = self.active & (dest >= self.end)
        both, neither = contacts[:, 2:].all(-1), ~contacts[:, 2:].any(-1)
        bottom = self.task.box_bottom(state, self.scene)
        self._grasp(both, neither, state, cmd, dest, bottom, dest >= self.end)
        # Compare in the original height coordinates to avoid cancellation at exactly 5 cm.
        raised = bottom >= self.init_box_bot + .05
        self.true_lifted |= self.active & (self.stage == 0) & raised & (self.both_run >= 2)
        finite = torch.isfinite(torch.cat([x.flatten(1) for x in state] + [cmd], -1)).all(-1)
        if action_finite is not None:
            finite &= action_finite
        self.nonfinite |= self.active & ~finite
        r20, r21, rzz = R[:, 2].unbind(-1)
        forward = (r20 <= -.20) & (r21.abs() <= .55)
        bend = (self.stage == 0) | (self.stage == 2) | ((self.stage == 1) & (rzz >= .15))
        tilt = (rzz < -.30) | ((rzz < .35) & ~(forward & bend))
        carrying = ((self.stage == 0) & self.true_lifted) | (self.stage == 1) | self.loaded
        drop = (bottom < .03) | ((box[:, :2] - p[:, :2]).norm(dim=-1) > .90)
        unsafe = ~finite | (p[:, 2] < .18) | tilt | (carrying & drop)
        if len(self.stand_trace) <= self.stand_length and self.stand_length:
            if not self.stand_trace:
                raise RuntimeError("call begin(reset_state) before scoring zero stands")
            self._stand_sample(state, ~finite | (~self.active & unsafe), (cmd[:, :3].abs() > 1e-6).any(-1))
        self.failed |= self.active & unsafe
        self.sim_path += torch.where(self.active & finite, (p[:, :2] - self.prev_xy).norm(dim=-1), 0.)
        self.prev_xy = p[:, :2].clone()
        path_delta = self.motion.root_p[dest, :2] - self.motion.root_p[frame, :2]
        self.ref_path += torch.where(self.active, path_delta.norm(dim=-1), 0.)
        self._track(state, cmd, dest)
        self.upright |= terminal & self.task.upright(state)
        self.terminal_grasp |= terminal & both
        self.lift_ok |= terminal & self.true_lifted & raised & both & self.upright
        delta, half_xy, top, is_floor = place_geometry(box, self.scene, self.table_meta)
        xy_err = (box[:, :2] - self.motion.box_pos[self.end, :2]).norm(dim=-1)
        floor = (bottom <= .04) & (xy_err <= .25)
        on_table = (delta.abs() <= half_xy).all(-1) & ((bottom - top).abs() <= .04)
        stable = torch.where(is_floor, floor, on_table) & (vel.norm(dim=-1) <= .15) & (omega.norm(dim=-1) <= .50)
        self.placement_ok |= terminal & (self.stage == 2) & self.present & stable & (self.release_run >= 2)
        self.placement_and_recovery_ok = self.placement_ok & (~self.recovery | self.upright)
        self.active &= ~terminal

    def scores(self):
        """Return rollout tensors. Prefixes cannot pass full physical completion."""
        lim = self.limits
        n = self.samples.clamp_min(1)
        speed = (self.velocity_ss / n[:, None]).sqrt()
        pos, angle = (self.pos_ss / n).sqrt(), (self.angle_ss / n).sqrt()
        p95 = torch.nanquantile(torch.stack(self.position_errors), .95, dim=0)
        box_ok = (pos <= lim.box_rmse_m) & (p95 <= lim.box_p95_m) & (angle <= lim.box_angle_rmse_rad)
        vel_ok = (speed[:, :2].amax(-1) <= lim.xy_speed_rmse) & (speed[:, 2] <= lim.yaw_rate_rmse)
        stopped = self._stand_scores(speed)
        tb = torch.where((self.stage == 0) | (self.stage == 2), box_ok,
                         torch.where(self.stage == 1, vel_ok & box_ok, torch.where(self.zero, stopped, vel_ok)))
        tb &= self.zero | (self.samples > 0)
        checks = dict(acquired=self.acquired, terminal_load=self.terminal_grasp & self.upright,
                      safe=~self.failed, no_sustained_loss=self.max_loss_run < 3,
                      event_cap=self.dual_detach_events <= 2,
                      fraction_cap=(self.post_steps > 0) & (50 * self.dual_loss <= self.post_steps),
                      descent_ok=~self.vel_slip_failed, drop_ok=~self.drop_failed)
        core = self.loaded & ~self.active & torch.stack(list(checks.values())).all(0)
        tiers = {f"S{k}": core & (self.max_dual_streak <= k) for k in range(3)}
        carry = self.acquired & self.terminal_grasp & self.upright & (self.max_dual_streak <= 2)
        walk = self.upright & (self.sim_path > 0) & (self.sim_path >= (.4 * self.ref_path).clamp_max(.5))
        passed = ((self.stage == 0) & self.present & self.lift_ok
                  | (self.stage == 1) & self.present & carry
                  | self.placement_and_recovery_ok | (self.stage == 3) & walk
                  | (self.stage == 4) & torch.where(self.loaded, tiers["S2"], self.upright))
        passed &= ~self.failed & ~self.active
        unsafe = self.failed | ((self.stage == 1) & (self.max_dual_streak > 2)) | (self.loaded & ~tiers["S2"])
        return dict(P=passed, T_B=tb, Y=passed & tb, K_core=core, unsafe=unsafe, **tiers,
                    placement_ok=self.placement_ok, placement_and_recovery_ok=self.placement_and_recovery_ok,
                    true_lifted=self.true_lifted, hard_failure=self.failed, nonfinite=self.nonfinite,
                    **{f"fail_{k}": self.loaded & ~v for k, v in checks.items()},
                    fail_streak_s0=self.loaded & (self.max_dual_streak > 0),
                    fail_streak_s1=self.loaded & (self.max_dual_streak > 1),
                    fail_streak_s2=self.loaded & (self.max_dual_streak > 2),
                    drop_025_ok=self.loaded & (self.max_drop <= .025),
                    post_acquire_steps=self.post_steps, dual_detach_fraction=self.dual_loss / self.post_steps.clamp_min(1),
                    single_loss_steps=self.single_loss, dual_loss_steps=self.dual_loss,
                    max_dual_streak=self.max_dual_streak, dual_detach_events=self.dual_detach_events,
                    max_cmd_comp_drop_m=self.max_drop, min_rel_vz_mps=self.min_rel_vz,
                    max_drop_streak=self.max_drop_streak, recovered_dip_count=self.recovered_dip_count,
                    terminal_mean_drop_m=self.terminal_mean_drop,
                    sim_path=self.sim_path, ref_path=self.ref_path, tracking_samples=self.samples,
                    vx_rmse=speed[:, 0], vy_rmse=speed[:, 1], wz_rmse=speed[:, 2],
                    box_pos_rmse_m=pos, box_pos_p95_m=p95, box_angle_rmse_rad=angle)

    def summary(self, strict_failed):
        scores = self.scores()
        scores["T_A"] = ~strict_failed
        groups = {name: self.stage == i for i, name in enumerate(self.motion.stage_names)}
        if "05_zero_stand" in groups:
            groups.update(empty05=self.zero & ~self.loaded, loaded05=self.loaded)
        # Keep per-world data in evaluation order so tiers, failures and paired differences are auditable.
        rows = {}
        for key, values in scores.items():
            if values.is_floating_point():
                values = torch.where(torch.isfinite(values), values, torch.nan)
                rows[key] = [x if x == x else None for x in values.tolist()]
            else:
                rows[key] = values.tolist()
        counts = {}
        for name, mask in groups.items():
            indices = mask.nonzero().flatten().tolist()
            counts[name] = dict(n=len(indices), **{k: sum(rows[k][i] for i in indices)
                                                   for k, v in scores.items() if v.dtype == torch.bool})
        for row in self.stand_rows:
            row.update({key: rows[key][row["world"]] for key in ("P", "T_B", "Y", "S2", "max_dual_streak",
                                                                    "dual_detach_fraction", "max_cmd_comp_drop_m")})
        return dict(gate_scorer_version=VERSION, stand_by_kind=summarize(self.stand_rows), stand_worlds=self.stand_rows,
                    stand_limits={k: asdict(v) for k, v in self.stand_limits.items()},
                    limits=asdict(self.limits), default_tier="S2", per_stage=counts,
                    complete=(~self.active).tolist(), per_world=rows)
