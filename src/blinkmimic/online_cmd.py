"""Per-episode online commands and their fixed-shape replay transitions."""
import torch

from .causal_planner import SchemeBCausalPlanner, causal_velocity_mode, replay_quintic_pose
from .cmd_gen import CommandMode as Mode


def _pose_step(previous, target):
    dz, pitch, box = (target - previous[:, 7:10]).unbind(-1)
    return previous[:, 7:10] + torch.stack((dz.clamp(-.015, .015), pitch.clamp(-.065, .065),
                                            box.clamp(-.025, .025)), -1)


def _mode_bits(mode):
    return (mode[:, None] == torch.arange(4, device=mode.device)).float()


def apply_stop_command(cmd, prev_cmd, stop_active, stop_mode, stop_cmd):
    stopped = torch.cat((torch.zeros_like(cmd[:, :3]), _mode_bits(stop_mode), _pose_step(prev_cmd, stop_cmd)), -1)
    return torch.where(stop_active[:, None], stopped, cmd)


MOVING_FIELDS = dict(moving_selected=((), torch.bool), moving_override=((), torch.bool),
                     moving_hold=((), torch.bool), moving_quant=((), torch.bool),
                     moving_left=((), torch.long), moving_velocity=(3, torch.float32))


def moving_step(cmd, fields, library, fresh=None, student=None, stage=None, prob=0., paired=False):
    """Only the velocity branch uses ZOH, noise and quantisation. Replay starts after its first draw."""
    v = cmd[:, :3]
    if fresh is not None:
        for key, p in (("moving_selected", prob), ("moving_hold", .75), ("moving_quant", .10)):
            draw = torch.rand_like(v[:, 0]) < p
            if key == "moving_selected":
                draw = draw & student & (stage < 4)
            fields[key] = torch.where(fresh, draw, fields[key])
        fields["moving_left"] = torch.where(fresh, 0, fields["moving_left"])
    active = fields["moving_selected"] & (v != 0).any(-1)
    for k in ("stop_active", "ramp_active"):
        if k in fields:
            active = active & ~fields[k]
    fields["moving_override"] = active
    if paired:
        return cmd
    scale = .5 + .7 * torch.rand_like(v[:, :1])
    offset = 2 * torch.rand_like(v) - 1
    # Per-axis scalar bounds keep this transition capturable on the current device.
    target = torch.stack([(v[:, i]*scale[:, 0] + offset[:, i]*span).clamp(-limit, limit)
                          for i, (span, limit) in enumerate(((.20, .8), (.15, .5), (.25, 1.)))], 1)
    noisy = target + torch.randn_like(v)*library._noise_std[:3]
    q = library._quant_step[:3]
    noisy = torch.where(fields["moving_quant"][:, None], (noisy/q).round()*q, noisy)
    left = fields["moving_left"]
    hold = active & fields["moving_hold"]
    value = torch.where((hold & (left > 0))[:, None], fields["moving_velocity"], noisy)
    ticks = torch.randint(20, 61, left.shape, device=left.device)
    fields["moving_left"] = torch.where(hold, torch.where(left > 0, left, ticks)-1, 0)
    fields["moving_velocity"] = value
    return torch.cat((torch.where(active[:, None], value, v), cmd[:, 3:]), -1)


def replay_command(cmd, previous, start, motion, frame, *, event=None, measurement=None, reflected=False):
    """Used for every imagined successor, including the critic's bootstrap command."""
    if event is not None:
        from .carry_events import apply_mode
        stage = motion.clip_stage[motion.clip_id[frame]]
        cmd = apply_mode(cmd, event, stage)
        if "ramp_active" in start:
            velocity, _ = causal_velocity_mode(motion, frame)
            if reflected:
                velocity = torch.cat((velocity[:, :1], -velocity[:, 1:]), 1)
            candidate, updates = event_ramp(torch.cat((velocity, cmd[:, 3:]), 1), previous, start,
                                             event, stage, *measurement)
            start.update(updates)
            if "ramp_unaligned" in start:
                start["ramp_unaligned"] = _ramp_unaligned(start["ramp_active"], candidate, cmd)
            cmd = torch.where(start["ramp_active"][:, None], candidate, cmd)
    elif "ramp_active" in start:
        velocity, mode = causal_velocity_mode(motion, frame)
        if all("ramp_" + k in start for k in ("age", "duration", "start")):
            # Rebind rollout fields only. The original tensors may alias a replay snapshot.
            active = start["ramp_active"]
            reset_seg = torch.zeros_like(active)
            if "ramp_mode" in start:
                old_mode = start["ramp_mode"]
                switched = active & (old_mode >= 0) & (mode != old_mode)
                free = mode == int(Mode.FREE_MOVE)
                continuing_standup = switched & free & start.get("ramp_released", torch.zeros_like(active))
                reset_seg = switched & ~continuing_standup
                start["ramp_mode"] = torch.where(active, mode, old_mode)
                start["ramp_start"] = torch.where(reset_seg[:, None], previous[:, 7:10], start["ramp_start"])
                carry = mode == int(Mode.CARRY_MOVE)
                z = torch.full_like(previous[:, 7], .76)
                goal = torch.stack((z, torch.zeros_like(z), torch.where(carry, .05, 0.)), -1)
                start["ramp_target"] = torch.where((switched & (free | carry))[:, None], goal, start["ramp_target"])
            # A restarted segment emits its anchor at age zero, then advances next tick.
            age = start["ramp_age"]
            start["ramp_age"] = torch.where(reset_seg, 0, age + active.long())
            state = {k: start["ramp_" + k] for k in ("age", "duration", "start", "target")}
            pose = replay_quintic_pose(dict(state, pose=previous[:, 7:10]), age_step=0)
            start["ramp_pose"] = torch.where(active[:, None], pose, start.get("ramp_pose", previous[:, 7:10]))
        else:
            pose = _pose_step(previous, start["ramp_target"])
        ramp = torch.cat((velocity, _mode_bits(mode), pose), -1)
        cmd = torch.where(start["ramp_active"][:, None], ramp, cmd)
    if "moving_selected" in start:
        cmd = moving_step(cmd, start, motion.commands, paired=reflected)
    if "stop_active" in start:
        cmd = apply_stop_command(cmd, previous, start["stop_active"], start["stop_mode"], start["stop_cmd"])
    return cmd


def override_mask(start):
    return start.get("stop_active", False) | start.get("ramp_active", False) | start.get("moving_override", False)


def stop_target(state, scene, contacts, stage, *, event=None, palm_dz=None):
    if event is not None:
        bearing = event.held
    else:
        bottom = state[6][:, 2] - (state[7][:, 2].abs() * scene[:, 1:4]).sum(-1)
        bearing = scene[:, 0].bool() & (stage != 3) & (contacts[:, 2:].any(-1) | ((stage == 1) & (bottom > .04)))
    mode = torch.where(bearing, int(Mode.CARRY_MOVE), int(Mode.FREE_MOVE))
    rel = (state[6][:, 2] - state[0][:, 2]).clamp(-.15, .25)
    if palm_dz is not None:
        rel = palm_dz.clamp(-.15, .25)
    target = torch.stack((torch.full_like(rel, .76), torch.zeros_like(rel), torch.where(bearing, rel, 0.)), -1)
    return mode, target


def remaining_steps(start, remaining):
    return torch.where(start["stop_active"], start["stop_remaining"].long().clamp_min(1), remaining)


def _ramp_unaligned(active, ramp, reference):
    return active & ((ramp[:, 7] - reference[:, 7]).abs() > .12)


def supervision_allowed(fields, ramp_aligned, *, include_unaligned=True):
    if ramp_aligned and "ramp_active" in fields:
        unaligned = fields.get("ramp_unaligned", False) if include_unaligned else False
        return ~(fields.get("stop_active", torch.zeros_like(fields["ramp_active"]))
                 | fields.get("moving_override", False) | unaligned)
    return ~override_mask(fields)


def dagger_scale(start, motion, loaded_scale, ramp_aligned=False):
    scale = None
    if loaded_scale != 1.:
        clip = motion.clip_id[start["f"]]
        loaded = (motion.clip_stage[clip] == 4) & ~motion.is_recovery_stage[clip] & motion.scenes[clip, 0].bool()
        scale = torch.where(loaded, loaded_scale, 1.)
    if "stop_active" in start or "ramp_active" in start or "moving_override" in start:
        allowed = supervision_allowed(start, ramp_aligned).float()
        scale = allowed if scale is None else allowed * scale
    return scale


class OnlineCommands:
    """Collection state. Replay stores the command and remaining budget BEFORE consuming this tick."""

    def __init__(self, env, kin, args):
        self.prob, self.hold = args.online_zero_cmd_prob, args.online_zero_hold_steps
        self.ramp_aligned = getattr(args, "causal_ramp_supervise", False)
        self.ramp_prob = args.causal_ramp_aug_prob
        self.event = None
        self.planner = None
        n, dev = len(env.f), env.f.device
        self.fields = {}
        self.moving_prob = getattr(args, "moving_command_override", 0.)
        if self.moving_prob:
            for k, (shape, dtype) in MOVING_FIELDS.items():
                self.fields[k] = torch.zeros((n, 3) if shape else (n,), device=dev, dtype=dtype)
        if self.ramp_prob:
            self.planner = SchemeBCausalPlanner(kin, n, dev, noise=True, seed=args.seed)
            if getattr(args, "v3_carry", False):
                self.stand = self.planner.pose.new_tensor((.76, 0., 0.))
                self.fields["ramp_unaligned"] = torch.zeros(n, device=dev, dtype=torch.bool)
                self.fields["ramp_roi_age"] = torch.full((n, 2), 9, device=dev, dtype=torch.long)
            self.fields["ramp_active"] = torch.zeros(n, device=dev, dtype=torch.bool)
        if self.prob:
            self.trigger = torch.full_like(env.f, -1)
            self.previous = torch.zeros(n, 10, device=dev)
            self.fields.update(stop_active=torch.zeros(n, device=dev, dtype=torch.bool),
                               stop_mode=torch.zeros(n, device=dev, dtype=torch.uint8),
                               stop_cmd=torch.zeros(n, 3, device=dev), stop_remaining=torch.zeros_like(env.f))

    def command(self, env, cmd, student, targets, contacts):
        m, fresh, fields = env.motion, env.ep_step == 0, self.fields
        clip = m.clip_id[env.f]
        stage = m.clip_stage[clip]
        if self.planner is not None:
            self.planner.reset_envs(fresh)
            draw = torch.rand_like(env.f, dtype=torch.float32) < self.ramp_prob
            eligible = student & ((stage == 0) | (stage == 2))
            active = torch.where(fresh, eligible & draw, fields["ramp_active"])
            if self.event is None:
                ramp = self.planner.command(env, targets, contacts)
            else:
                velocity, _ = causal_velocity_mode(m, env.f)
                snapshot = {"ramp_" + k: v for k, v in self.planner.export_state().items()}
                snapshot["ramp_roi_age"] = torch.where(fresh[:, None], 9, fields["ramp_roi_age"])
                pose = torch.where(fresh[:, None], self.stand, self.planner.pose)
                prev = torch.cat((cmd[:, :7], pose), 1)
                ramp, updates = event_ramp(torch.cat((velocity, cmd[:, 3:]), 1), prev, snapshot,
                                           self.event, stage, *self.measurement)
                fields["ramp_unaligned"] = _ramp_unaligned(active, ramp, cmd)
                fields["ramp_roi_age"] = updates.pop("ramp_roi_age")
                for key, value in updates.items():
                    setattr(self.planner, key[5:], value)
            fields.update(ramp_active=active, ramp_target=self.planner.target)
            cmd = torch.where(active[:, None], ramp, cmd)
        if self.prob:
            # The simulator may start in the middle of a clip. Sample in the remaining interval.
            left = (m.clip_end[clip] - env.f).clamp(1, env.max_episode_steps)
            late = (stage == 0) | (stage == 2)
            hi = torch.where(late, left - 1, (left - 10).clamp(0, 150))
            lo = torch.where(late, (left // 2).clamp_min(10), 25).minimum(hi)
            selected = student & (stage < 4) & (torch.rand_like(cmd[:, 0]) < self.prob)
            tick = lo + (torch.rand_like(cmd[:, 0]) * (hi - lo + 1)).long()
            self.trigger = torch.where(fresh, torch.where(selected, tick, -1), self.trigger)
            start = student & (env.ep_step == self.trigger)
            mode, target = stop_target(env.state(), m.scene(env.f), contacts, stage, event=self.event,
                                       palm_dz=getattr(self, "palm_dz", None))
            remaining = torch.where(fresh, 0, fields["stop_remaining"])
            remaining = torch.where(start, min(self.hold, env.max_episode_steps), remaining)
            fields.update(stop_active=remaining > 0, stop_remaining=remaining,
                          stop_mode=torch.where(start, mode, fields["stop_mode"]).to(torch.uint8),
                          stop_cmd=torch.where(start[:, None], target, fields["stop_cmd"]))
            previous = torch.where(fresh[:, None], cmd, self.previous)
            cmd = apply_stop_command(cmd, previous, fields["stop_active"], fields["stop_mode"], fields["stop_cmd"])
            self.previous = cmd
        if self.moving_prob:
            cmd = moving_step(cmd, fields, m.commands, fresh, student, stage, self.moving_prob)
        return cmd

    def mask_domains(self, teacher, command):
        # Pose lag suppresses supervision for one frame only. Domain exits persist until reset.
        allowed = supervision_allowed(self.fields, self.ramp_aligned, include_unaligned=False)
        teacher.logical_and_(allowed)
        command.logical_and_(allowed)

    def record(self, out):
        out.update(self.fields)
        if self.planner is not None:
            out.update({"ramp_" + k: v for k, v in self.planner.export_state().items()})
        if self.prob:
            self.fields["stop_remaining"] = (self.fields["stop_remaining"] - 1).clamp_min(0)


@torch.no_grad()
def event_ramp(cmd, previous, fields, event, stage, prediction, pelvis_h, ankle_h=.035):
    """Pure per-row planning transition for collection and latent rollouts.

    Only the delivered depth embedding supplies a new ROI. An old ROI may hold
    a posture for eight ticks but cannot begin another descent.
    """
    from .carry_events import apply_mode
    cmd = apply_mode(cmd, event, stage)
    mode = cmd[:, 3:7].argmax(-1)
    pick, place = mode == Mode.APPROACH_LIFT, mode == Mode.LOWER_PLACE
    distance = torch.stack((prediction[:, 1:3].norm(dim=-1), prediction[:, 11:13].norm(dim=-1)), 1)
    z = torch.stack((prediction[:, 3] + pelvis_h, prediction[:, 9] + ankle_h + prediction[:, 8]), 1)
    half_ok = (prediction[:, 6:9] > .015) & (prediction[:, 6:9] < .5)
    box_ok = ((prediction[:, 0].sigmoid() >= .8) & (prediction[:, 13].sigmoid() >= .8)
              & (prediction[:, 1] > 0) & half_ok.all(-1))
    table_ok = (prediction[:, 10].sigmoid() >= .8) & (prediction[:, 11] > 0) & half_ok[:, 2]
    valid = torch.stack((box_ok, table_ok), 1)
    valid &= prediction.isfinite().all(1, keepdim=True) & (distance > .05) & (z > .02) & (z < 1.25)
    age = torch.where(valid, 0, (fields["ramp_roi_age"] + 1).clamp_max(9))
    heights = torch.where(valid, z, fields["ramp_roi"])
    ranges = torch.where(valid, distance, fields["ramp_roi_range"])
    near = (pick & valid[:, 0] & (ranges[:, 0] <= .85)) | (place & valid[:, 1] & (ranges[:, 1] <= .90))
    old = fields["ramp_crouching"]
    changed = fields["ramp_mode"] != mode
    stale = torch.where(place, age[:, 1], age[:, 0])
    lifting = pick & (event.both_run >= 2)
    crouch = (pick | place) & ~lifting & (near | (old & ~changed & (stale > 0) & (stale <= 8)))
    h = torch.where(place, heights[:, 1], heights[:, 0]).nan_to_num(.4)
    target_z = torch.where(crouch, (h + .12).clamp(.42, .70), .76)
    goal = torch.stack((target_z, torch.where(crouch, ((.8-h)*2.2).clamp(.25, 1.5), 0.),
                        torch.where(crouch, h-target_z, torch.where(event.held | lifting, .05, 0.))), 1)
    trigger = changed | (old != crouch) | (fields["ramp_lifting"] != lifting)
    start = torch.where(trigger[:, None], previous[:, 7:], fields["ramp_start"])
    target = torch.where(trigger[:, None], goal, fields["ramp_target"])
    tick = torch.where(trigger, 0, fields["ramp_age"] + 1)
    pose = replay_quintic_pose(dict(age=tick, start=start, target=target, duration=fields["ramp_duration"],
                                     pose=previous[:, 7:]), 0)
    # Freeze during a brief occlusion. Never advance an unobserved downstroke.
    pose = torch.where((crouch & ~near)[:, None], previous[:, 7:], pose)
    updates = dict(ramp_roi=heights, ramp_roi_range=ranges, ramp_roi_age=age, ramp_crouching=crouch,
                   ramp_mode=mode, ramp_grip=event.both_run, ramp_release=event.release_run, ramp_held=event.held,
                   ramp_lifting=lifting, ramp_released=event.release_confirmed, ramp_age=tick, ramp_pose=pose,
                   ramp_start=start, ramp_target=target)
    return torch.cat((cmd[:, :7], pose), -1), updates
