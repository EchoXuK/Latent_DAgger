"""Per-episode online commands and their fixed-shape replay transitions."""
import torch

from .causal_planner import SchemeBCausalPlanner, causal_velocity_mode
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
        ramp = torch.cat((velocity, _mode_bits(mode), _pose_step(previous, start["ramp_target"])), -1)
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
    target = torch.stack((torch.full_like(rel, .76), torch.zeros_like(rel), torch.where(bearing, rel, 0.)), -1)
    return mode, target


def remaining_steps(start, remaining):
    return torch.where(start["stop_active"], start["stop_remaining"].long().clamp_min(1), remaining)


def dagger_scale(start, motion, loaded_scale):
    scale = None
    if loaded_scale != 1.:
        clip = motion.clip_id[start["f"]]
        loaded = (motion.clip_stage[clip] == 4) & ~motion.is_recovery_stage[clip] & motion.scenes[clip, 0].bool()
        scale = torch.where(loaded, loaded_scale, 1.)
    if "stop_active" in start or "ramp_active" in start:
        allowed = (~override_mask(start)).float()
        scale = allowed if scale is None else allowed * scale
    return scale


class OnlineCommands:
    """Collection state. Replay stores the command and remaining budget BEFORE consuming this tick."""

    def __init__(self, env, kin, args):
        self.prob, self.hold = args.online_zero_cmd_prob, args.online_zero_hold_steps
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
            selected = student & (stage < 4) & (torch.rand_like(cmd[:, 0]) < self.prob)
            tick = lo + (torch.rand_like(cmd[:, 0]) * (hi - lo + 1)).long()
            self.trigger = torch.where(fresh, torch.where(selected, tick, -1), self.trigger)
            start = student & (env.ep_step == self.trigger)
            mode, target = stop_target(env.state(), m.scene(env.f), contacts, stage)
            remaining = torch.where(fresh, 0, fields["stop_remaining"])
            remaining = torch.where(start, min(self.hold, env.max_episode_steps), remaining)
            fields.update(stop_active=remaining > 0, stop_remaining=remaining,
                          stop_mode=torch.where(start, mode, fields["stop_mode"]).to(torch.uint8),
                          stop_cmd=torch.where(start[:, None], target, fields["stop_cmd"]))
            previous = torch.where(fresh[:, None], cmd, self.previous)
            cmd = apply_stop_command(cmd, previous, fields["stop_active"], fields["stop_mode"], fields["stop_cmd"])
            self.previous = cmd
        return cmd

    def mask_domains(self, teacher, command):
        allowed = ~override_mask(self.fields)
        teacher.logical_and_(allowed)
        command.logical_and_(allowed)

    def record(self, out):
        out.update(self.fields)
        if self.prob:
            self.fields["stop_remaining"] = (self.fields["stop_remaining"] - 1).clamp_min(0)
