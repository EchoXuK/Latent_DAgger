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
    if "stop_active" in start:
        cmd = apply_stop_command(cmd, previous, start["stop_active"], start["stop_mode"], start["stop_cmd"])
    return cmd


def override_mask(start):
    return start.get("stop_active", False) | start.get("ramp_active", False)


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
    return torch.where(start["stop_active"], start["stop_remaining"].long().clamp_min(1), remaining)


def supervision_allowed(fields, ramp_aligned):
    if ramp_aligned and "ramp_active" in fields:
        return ~fields.get("stop_active", torch.zeros_like(fields["ramp_active"]))
    return ~override_mask(fields)


def dagger_scale(start, motion, loaded_scale, ramp_aligned=False):
    scale = None
    if loaded_scale != 1.:
        clip = motion.clip_id[start["f"]]
        loaded = (motion.clip_stage[clip] == 4) & ~motion.is_recovery_stage[clip] & motion.scenes[clip, 0].bool()
        scale = torch.where(loaded, loaded_scale, 1.)
    if "stop_active" in start or "ramp_active" in start:
        allowed = supervision_allowed(start, ramp_aligned).float()
        scale = allowed if scale is None else allowed * scale
    return scale


class OnlineCommands:
    """Collection state. Replay stores the command and remaining budget BEFORE consuming this tick."""

    def __init__(self, env, kin, args):
        self.prob, self.hold = args.online_zero_cmd_prob, args.online_zero_hold_steps
        self.ramp_aligned = getattr(args, "causal_ramp_supervise", False)
        self.ramp_prob = args.causal_ramp_aug_prob
        self.planner = None
        n, dev = len(env.f), env.f.device
        self.fields = {}
        if self.ramp_prob:
            self.planner = SchemeBCausalPlanner(kin, n, dev, noise=True, seed=args.seed)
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
            tick = lo + (torch.rand_like(cmd[:, 0]) * (hi - lo + 1).clamp_min(1)).long()
            self.trigger = torch.where(fresh, torch.where(selected, tick, -1), self.trigger)
            start = student & (env.ep_step == self.trigger)
            mode, target = stop_target(env.state(), m.scene(env.f), contacts, stage)
            remaining = torch.where(fresh, 0, fields["stop_remaining"])
            remaining = torch.where(start, self.hold, remaining)
            fields.update(stop_active=remaining > 0, stop_remaining=remaining,
                          stop_mode=torch.where(start, mode, fields["stop_mode"]).to(torch.uint8),
                          stop_cmd=torch.where(start[:, None], target, fields["stop_cmd"]))
            previous = torch.where(fresh[:, None], cmd, self.previous)
            cmd = apply_stop_command(cmd, previous, fields["stop_active"], fields["stop_mode"], fields["stop_cmd"])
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
