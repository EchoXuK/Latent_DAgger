"""Training-only memory and rewards. No world coordinates are added to policy inputs."""
import math

import torch

from .motion import CONTROL_DT
from .rotations import mv3

# At 50 Hz, maintain a second of overlapping 100 ms swing scores.
WINDOW, DWELL = 50, 5
HISTORY = WINDOW + DWELL - 2
FIELDS = dict(stand_active=((), torch.bool), stand_xy=(2, torch.float32), stand_turn=((), torch.float32),
              swing_history=((HISTORY, 2), torch.float32))
DIAGNOSTICS = ('zero_share', 'drift_m', 'turn_abs_rad', 'action_d2', 'swing_quality', 'gap_m',
               'stance_vxy_sq', 'foot_xy_sq', 'foot_z_sq')


def new_memory(n, device):
    return {k: torch.zeros((n, *((shape,) if isinstance(shape, int) else shape)), dtype=dtype, device=device)
            for k, (shape, dtype) in FIELDS.items()}


def reset_memory(memory, fresh):
    return {k: torch.where(fresh.reshape(-1, *([1]*(x.ndim-1))), torch.zeros_like(x), x) for k, x in memory.items()}


def zero_mask(cmd):
    return ((cmd[..., 3] > .5) | (cmd[..., 5] > .5)) & (cmd[..., :2].square().sum(-1) < 1e-8) & (
        cmd[..., 2].abs() < 1e-4)


def posture_up(root_pos, root_rot, cmd):
    cap = cmd[..., 7].clamp(.42, .78) if cmd.shape[-1] == 10 else .78
    return ((root_pos[..., 2] - .18) / (cap - .18)).clamp(0., 1.) * root_rot[..., 2, 2].clamp(0., 1.)


def acceleration(actions, previous, older, scale, steps):
    prev2 = torch.cat((older[None], previous[:-1]), 0)
    sq = ((actions - 2 * previous + prev2) * scale).square().mean(-1)
    return torch.where(steps >= 2, sq, 0.)


def anchor_sequence(memory, source_xy, source_u, xy, u, zero):
    """Latch the source pose on zero-command entry. Carry unwrapped yaw across replay starts."""
    prev_xy = torch.cat((source_xy[None], xy[:-1]), 0)
    prev_u = torch.cat((source_u[None], u[:-1]), 0)
    prev_zero = torch.cat((memory['stand_active'][None], zero[:-1]), 0)
    entry = zero & ~prev_zero
    # Index 0 denotes a segment already active in the starting replay row.
    ticks = torch.arange(1, len(zero)+1, device=xy.device)[:, None]
    idx = torch.where(entry, ticks, 0).cummax(0).values
    origins = torch.cat((memory['stand_xy'][None], prev_xy.detach()), 0)
    anchor = origins.gather(0, idx[..., None].expand_as(xy))
    cross = prev_u[..., 0] * u[..., 1] - prev_u[..., 1] * u[..., 0]
    dot = (prev_u * u).sum(-1)
    delta = torch.atan2(cross, torch.where(cross.square()+dot.square() < 1e-12, 1., dot))
    total = torch.cat((memory['stand_turn'][None], delta), 0).cumsum(0)
    offset = torch.cat((torch.zeros_like(total[:1]), total[:-1]), 0).gather(0, idx)
    turn = torch.where(zero, total[1:] - offset, 0.)
    dist_sq = torch.where(zero, (xy-anchor).square().sum(-1), 0.)
    cost = dist_sq / (dist_sq + .05**2) + turn.square() / (turn.square() + math.radians(5)**2)
    return cost, dist_sq, turn, anchor[-1]


def swing_quality(gap, speed_sq, cmd, velocity, history):
    """Each leg must clear the floor with the other planted while making commanded progress."""
    target = cmd[..., :2]
    speed = target.norm(dim=-1)
    x = ((speed - .08) / .08).clamp(0., 1.)
    gate = x.square() * (3 - 2*x)
    if cmd.shape[-1] == 10:
        gate = gate * (cmd[..., 7] >= .70) * (cmd[..., 8].abs() <= .35)
    progress = ((target * velocity[..., :2]).sum(-1) / speed.square().clamp_min(.01)).clamp(0., 1.)
    contact = torch.sigmoid((.010 - gap) / .004)
    support = contact * torch.exp(-speed_sq[..., :2].sum(-1) / .30**2)
    lift = torch.sigmoid((gap - .03) / .006) * (1 - contact)
    lift = lift * torch.exp(-torch.relu(gap - .13).square() / .05**2)
    # No reward for jumping, dragging, reversing or vibrating the swing leg.
    raw = lift * support.flip(-1) * (progress * gate)[..., None]
    # Scores are nonnegative. Preserve a break marker so a new replay window
    # cannot count a partially completed dwell immediately after a stop.
    raw = torch.where((gate > 0)[..., None], raw, -1.)
    series = torch.cat((history.transpose(0, 1), raw), 0)
    dwell = series.unfold(0, DWELL, 1).mean(-1)
    ticks = torch.arange(1, len(series)+1, device=gate.device)[:, None]
    last_break = torch.where(series[..., 0] < 0, ticks, 0).cummax(0).values
    elapsed = (ticks - last_break)[HISTORY:]
    age = torch.arange(WINDOW-1, -1, -1, device=gate.device)
    keep = elapsed[..., None] >= age + DWELL
    peaks = torch.where(keep[:, :, None], dwell.unfold(0, WINDOW, 1), 0.).amax(-1)
    left, right = peaks.unbind(-1)
    balanced = 2 * left * right / (left + right).clamp_min(1e-6)
    back = torch.arange(HISTORY-1, -1, -1, device=gate.device)
    tail = torch.where((elapsed[-1:] > back[:, None])[..., None], series[-HISTORY:], -1.)
    return gate, balanced, tail.transpose(0, 1)


def control_cost(state, cmd, heading, terms, context, cfg):
    """Both collection (T=1) and imagination use time-major transitions and the same history."""
    memory, xy0, u0, step, older, action, previous, valid = context
    shape = valid.shape
    def seq(x):
        return x.unflatten(0, shape)
    cmd = seq(cmd)
    zero = zero_mask(cmd) & valid
    xy, u = seq(state[0][..., :2]), seq(heading[..., :2, 0])
    anchor_cost, dist_sq, turn, anchor = anchor_sequence(memory, xy0, u0, xy, u, zero)
    ticks = step[None] + torch.arange(shape[0], device=step.device)[:, None]
    accel = acceleration(seq(action), seq(previous), older, cfg.action_scale, ticks)
    gap, speed = seq(terms['sole_gap']), seq(terms['sole_speed_sq'])
    local_v = seq(mv3(heading.transpose(-1, -2), state[2]))
    gate, quality, history = swing_quality(gap, speed, cmd, local_v, memory['swing_history'])
    cost = (cfg.position_weight * anchor_cost + cfg.acceleration_weight * torch.where(zero, accel, 0.)
            + cfg.swing_weight * gate * (1. - quality))
    next_mem = dict(stand_active=zero[-1], stand_xy=anchor, stand_turn=turn[-1], swing_history=history)
    def avg(x, mask=valid):
        return torch.where(mask, x, 0.).sum() / mask.sum().clamp_min(1)
    foot_zero = torch.zeros_like(action[:, 0])
    stats = torch.stack((avg(zero.float()), avg(dist_sq.sqrt(), zero), avg(turn.abs(), zero), avg(accel, zero),
                         avg(quality, valid & (gate > 0)), avg(gap.mean(-1)),
                         avg(speed[..., :2].sum(-1), valid[..., None] & (gap < .01)),
                         avg(seq(terms.get('foot_xy_sq', foot_zero))), avg(seq(terms.get('foot_z_sq', foot_zero)))))
    return torch.where(valid, cost, 0.).flatten() * CONTROL_DT, next_mem, stats.detach()


def critic_context(start, commands, alphas, moving, xy0, xy, headings, hold):
    # Context belongs to the source state of each action, including the final bootstrap state.
    H, B = commands.shape[:2]
    z = zero_mask(commands)
    prev_xy = torch.cat((xy0[None], xy), 0)
    initial = start["yaw_u"]
    u = torch.cat((initial[None], headings[..., :2, 0]), 0)
    prev = torch.cat((start["stand_active"][None], z[:-1]), 0)
    ticks = torch.arange(H, device=xy.device)[:, None]
    idx = torch.where(z & ~prev, ticks+1, 0).cummax(0).values
    anchor = torch.cat((start["stand_xy"][None], prev_xy.detach()), 0).gather(0, idx[..., None].expand_as(prev_xy))
    dist = (prev_xy-anchor).norm(dim=-1)
    # Use a bounded distance feature with 5 cm half scale.
    dist = torch.where(z, dist/(dist+.05), 0.)
    base = torch.stack((start["stand_turn"].cos(), start["stand_turn"].sin()), -1)
    c, s = base.unbind(-1)
    x, y = initial.unbind(-1)
    old = torch.stack((x*c+y*s, y*c-x*s), -1)
    origin = torch.cat((old[None], u.detach()), 0).gather(0, idx[..., None].expand_as(u))
    turn = torch.where(z, origin[..., 0]*u[..., 1]-origin[..., 1]*u[..., 0], 0.)
    off = torch.zeros_like(z[0])
    stop = start.get("stop_active", off).expand(H, B)
    ramp = start.get("ramp_active", off).expand(H, B) & ~stop
    remaining = torch.where(stop, (start.get("stop_remaining", off.long())-ticks).clamp_min(0)/hold, 0.)
    return torch.stack((stop, remaining, moving, ramp, alphas.squeeze(-1), z, dist, turn), -1)
