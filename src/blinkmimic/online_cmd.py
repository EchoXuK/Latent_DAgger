"""Per-episode online commands and their fixed-shape replay transitions."""
import torch

from .causal_planner import SchemeBCausalPlanner, causal_velocity_mode, replay_quintic_pose
from .cmd_gen import CommandMode as Mode
from .motion import CONTROL_DT


def _pose_step(previous, target):
    dz, pitch, box = (target - previous[:, 7:10]).unbind(-1)
    return previous[:, 7:10] + torch.stack((dz.clamp(-.015, .015), pitch.clamp(-.065, .065),
                                            box.clamp(-.025, .025)), -1)


def _mode_bits(mode):
    return (mode[:, None] == torch.arange(4, device=mode.device)).float()


def apply_stop_command(cmd, prev_cmd, stop_active, stop_mode, stop_cmd):
    stopped = torch.cat((torch.zeros_like(cmd[:, :3]), _mode_bits(stop_mode), _pose_step(prev_cmd, stop_cmd)), -1)
    return torch.where(stop_active[:, None], stopped, cmd)


def apply_vel_command(cmd, prev_cmd, vel_active, vel_mode, vel_cmd, vel_pose):
    dx, dy, dw = (vel_cmd - prev_cmd[:, :3]).unbind(-1)
    step = torch.stack((dx.clamp(-CONTROL_DT, CONTROL_DT), dy.clamp(-CONTROL_DT, CONTROL_DT),
                        dw.clamp(-2 * CONTROL_DT, 2 * CONTROL_DT)), -1)
    moved = torch.cat((prev_cmd[:, :3] + step, _mode_bits(vel_mode), _pose_step(prev_cmd, vel_pose)), -1)
    return torch.where(vel_active[:, None], moved, cmd)


def _maneuver(mode):
    carrying = mode == int(Mode.CARRY_MOVE)
    kind = torch.randint(3, mode.shape, device=mode.device)
    x, y, w, sign = torch.rand((4, *mode.shape), device=mode.device).unbind(0)
    lo, hi = torch.where(carrying, -.25, -.35), torch.where(carrying, .55, .75)
    vx = lo + x * (hi - lo)
    vy = (2 * y - 1) * torch.where(carrying, .20, .25)
    wz = (2 * w - 1) * torch.where(carrying, .55, .85)
    vx = torch.where(vx.square() + vy.square() < .12 ** 2, torch.where(vx < 0, -.12, .12), vx)
    # Sample uniformly over the two speed intervals outside the dead band.
    speed = lo + x * (hi - lo - .30)
    speed = torch.where(speed < -.15, speed, speed + .30)
    turn = torch.where(carrying, .30 + .35 * w, .35 + .50 * w) * torch.where(sign < .5, -1., 1.)
    return torch.stack((torch.where(kind == 0, vx, torch.where(kind == 1, speed, 0.)),
                        torch.where(kind == 0, vy, 0.), torch.where(kind == 0, wz, torch.where(kind == 2, turn, 0.))), -1)


def replay_command(cmd, previous, start, motion, frame):
    """Used for every imagined successor, including the critic's bootstrap command."""
    if "ramp_active" in start:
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
    if "vel_active" in start:
        cmd = apply_vel_command(cmd, previous, start["vel_active"], start["vel_mode"], start["vel_cmd"], start["vel_pose"])
    if "stop_active" in start:
        cmd = apply_stop_command(cmd, previous, start["stop_active"], start["stop_mode"], start["stop_cmd"])
    return cmd


def override_mask(start):
    return start.get("stop_active", False) | start.get("ramp_active", False) | start.get("vel_active", False)


def stop_target(state, scene, contacts, stage):
    bottom = state[6][:, 2] - (state[7][:, 2].abs() * scene[:, 1:4]).sum(-1)
    bearing = scene[:, 0].bool() & (stage != 3) & (contacts[:, 2:].any(-1) | ((stage == 1) & (bottom > .04)))
    mode = torch.where(bearing, int(Mode.CARRY_MOVE), int(Mode.FREE_MOVE))
    rel = (state[6][:, 2] - state[0][:, 2]).clamp(-.15, .25)
    height = torch.where(torch.rand_like(rel) < .5, state[0][:, 2].clamp(.70, .785),
                         .70 + .085 * torch.rand_like(rel))
    target = torch.stack((height, torch.zeros_like(rel), torch.where(bearing, rel, 0.)), -1)
    return mode, target


def remaining_steps(start, remaining):
    for prefix in ("stop", "vel"):
        if prefix + "_active" in start:
            remaining = torch.where(start[prefix + "_active"], start[prefix + "_remaining"].long().clamp_min(1), remaining)
    return remaining


def supervision_allowed(fields, ramp_aligned):
    if ramp_aligned and "ramp_active" in fields:
        stop = fields.get("stop_active", torch.zeros_like(fields["ramp_active"]))
        return ~(stop | fields.get("vel_active", False))
    mask = override_mask(fields)
    return True if mask is False else ~mask


def dagger_scale(start, motion, loaded_scale, ramp_aligned=False):
    scale = None
    if loaded_scale != 1.:
        clip = motion.clip_id[start["f"]]
        loaded = (motion.clip_stage[clip] == 4) & ~motion.is_recovery_stage[clip] & motion.scenes[clip, 0].bool()
        scale = torch.where(loaded, loaded_scale, 1.)
    if any(k in start for k in ("stop_active", "ramp_active", "vel_active")):
        allowed = supervision_allowed(start, ramp_aligned).float()
        scale = allowed if scale is None else allowed * scale
    return scale


class OnlineCommands:
    """Collection state. Replay stores the command and remaining budget BEFORE consuming this tick."""

    def __init__(self, env, kin, args):
        self.prob, self.hold = args.online_zero_cmd_prob, args.online_zero_hold_steps
        self.ramp_aligned = getattr(args, "causal_ramp_supervise", False)
        self.ramp_prob = args.causal_ramp_aug_prob
        self.vel_prob = getattr(args, "online_vel_cmd_prob", 0.)
        self.planner = None
        n, dev = len(env.f), env.f.device
        self.fields = {}
        if self.ramp_prob:
            self.planner = SchemeBCausalPlanner(kin, n, dev, noise=True, seed=args.seed)
            self.fields["ramp_active"] = torch.zeros(n, device=dev, dtype=torch.bool)
        if self.prob or self.vel_prob:
            self.previous = torch.zeros(n, 10, device=dev)
        if self.vel_prob:
            self.vel_trigger = torch.full_like(env.f, -1)
            self.vel_hold = torch.zeros_like(env.f, dtype=torch.int16)
            self.fields.update(vel_active=torch.zeros(n, device=dev, dtype=torch.bool),
                               vel_mode=torch.zeros(n, device=dev, dtype=torch.uint8),
                               vel_cmd=torch.zeros(n, 3, device=dev, dtype=torch.float32),
                               vel_pose=torch.zeros(n, 3, device=dev, dtype=torch.float32),
                               vel_remaining=torch.zeros_like(self.vel_hold))
        if self.prob:
            self.trigger = torch.full_like(env.f, -1)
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
            ramp = self.planner.command(env, targets, contacts)
            fields.update(ramp_active=active, ramp_target=self.planner.target)
            cmd = torch.where(active[:, None], ramp, cmd)
        if self.prob:
            # The simulator may start in the middle of a clip. Sample in the remaining interval.
            left = (m.clip_end[clip] - env.f).clamp(1, env.max_episode_steps)
            late = (stage == 0) | (stage == 2)
            hi = torch.where(late, left - 1, (left - 10).clamp(0, 150))
            lo = torch.where(late, (left // 2).clamp_min(10), 25).minimum(hi)
            # Reference tails can be extended. The episode timeout still consumes real steps.
            hi = hi.clamp_max(env.max_episode_steps - self.hold)
            selected = student & (stage < 4) & (hi >= lo) & (torch.rand_like(cmd[:, 0]) < self.prob)
            if self.vel_prob:
                selected = selected & ~fields.get("ramp_active", torch.zeros_like(student))
            tick = lo + (torch.rand_like(cmd[:, 0]) * (hi - lo + 1).clamp_min(1)).long()
            self.trigger = torch.where(fresh, torch.where(selected, tick, -1), self.trigger)
            start = student & (env.ep_step == self.trigger)
            mode, target = stop_target(env.state(), m.scene(env.f), contacts, stage)
            remaining = torch.where(fresh, 0, fields["stop_remaining"])
            remaining = torch.where(start, self.hold, remaining)
            fields.update(stop_active=remaining > 0, stop_remaining=remaining,
                          stop_mode=torch.where(start, mode, fields["stop_mode"]).to(torch.uint8),
                          stop_cmd=torch.where(start[:, None], target, fields["stop_cmd"]))
        if self.prob or self.vel_prob:
            previous = torch.where(fresh[:, None], cmd, self.previous)
        if self.vel_prob:
            eligible = student & ((stage == 1) | (stage == 3) | (stage == 4))
            if self.planner is not None:
                eligible = eligible & ~fields["ramp_active"]
            if self.prob:
                eligible = eligible & (self.trigger < 0)
            # Choose the duration once at reset. The reference may end during the hold,
            # but the trigger must precede its end and the hold must fit the timeout.
            hold = torch.randint_like(env.f, 50, 101).clamp_max(env.max_episode_steps)
            hi = (m.clip_end[clip] - env.f - 1).minimum(env.max_episode_steps - hold)
            chosen = eligible & (hi >= 0) & (torch.rand_like(cmd[:, 0]) < self.vel_prob)
            tick = (torch.rand_like(cmd[:, 0]) * (hi + 1).clamp_min(1)).long()
            self.vel_trigger = torch.where(fresh, torch.where(chosen, tick, -1), self.vel_trigger)
            self.vel_hold = torch.where(fresh, hold.short(), self.vel_hold)
            start = student & (env.ep_step == self.vel_trigger)
            mode, pose = stop_target(env.state(), m.scene(env.f), contacts, stage)
            pose = torch.cat((pose[:, :1].clamp(.73, .785), pose[:, 1:]), -1)
            remaining = torch.where(start, self.vel_hold, torch.where(fresh, 0, fields["vel_remaining"]))
            fields.update(vel_active=remaining > 0, vel_remaining=remaining,
                          vel_mode=torch.where(start, mode, fields["vel_mode"]).to(torch.uint8),
                          vel_cmd=torch.where(start[:, None], _maneuver(mode), fields["vel_cmd"]),
                          vel_pose=torch.where(start[:, None], pose, fields["vel_pose"]))
            cmd = apply_vel_command(cmd, previous, fields["vel_active"], fields["vel_mode"],
                                    fields["vel_cmd"], fields["vel_pose"])
        if self.prob:
            cmd = apply_stop_command(cmd, previous, fields["stop_active"], fields["stop_mode"], fields["stop_cmd"])
        if self.prob or self.vel_prob:
            self.previous = cmd
        return cmd

    def mask_domains(self, teacher, command):
        allowed = supervision_allowed(self.fields, self.ramp_aligned)
        teacher.logical_and_(allowed)
        command.logical_and_(allowed)

    def record(self, out):
        out.update(self.fields)
        if self.planner is not None:
            out.update({"ramp_" + k: v for k, v in self.planner.export_state().items()})
        if self.prob:
            self.fields["stop_remaining"] = (self.fields["stop_remaining"] - 1).clamp_min(0)
        if "vel_remaining" in self.fields:
            self.fields["vel_remaining"] = (self.fields["vel_remaining"] - 1).clamp_min(0)
