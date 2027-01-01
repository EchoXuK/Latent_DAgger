"""Actor objective over an imagined horizon."""

from __future__ import annotations

import torch


def actor_objective(r: torch.Tensor, d: torch.Tensor, v_boot: torch.Tensor | None, gamma: float, loop_cumprod: bool = False):
    """SHAC objective J = sum_{t<H} gamma^t c_t r_t + gamma^H c_H V(z_H), c_t = prod_{k<t} (1 - d_k).
    r, d: (H, B); v_boot: (B,) critic value of the last imagined state, or None (no bootstrap). Returns (J, c_t, c_H).
    ``loop_cumprod`` (--cuda_graph): the survival products as a loop of multiplications (same products; cumprod's
    backward tests for zeros on the host, which a CUDA graph cannot capture)."""
    H, B = r.shape
    if loop_cumprod:
        acc, cs = torch.ones_like(d[0]), []
        for t in range(H):
            acc = acc * (1 - d[t])
            cs.append(acc)
        alive = torch.stack(cs)
    else:
        alive = torch.cumprod(1 - d, 0)  # c_{t+1}
    c_t = torch.cat((torch.ones(1, B, device=r.device), alive[:-1]), 0)
    disc = gamma ** torch.arange(H, device=r.device, dtype=torch.float32).unsqueeze(-1)
    J = (disc * c_t * r).sum(0)
    c = alive[-1]
    if v_boot is not None:
        J = J + (gamma**H) * c * v_boot
    return J, c_t, c


def actor_objective_varlen(r, d_fail, v_L, gamma, m_t):
    """Discount once per valid transition, retaining bootstrap at administrative cuts."""
    D = torch.ones_like(d_fail[0])
    J = torch.zeros_like(D)
    alive = torch.ones_like(D)
    survival = []
    for t in range(len(r)):
        survival.append(alive)
        s = 1. - d_fail[t]
        J = J + D * torch.where(m_t[t], r[t], 0.)
        D = D * torch.where(m_t[t], gamma * s, 1.)
        alive = alive * torch.where(m_t[t], s, 1.)
    if v_L is not None:
        J = J + D * v_L
    return J, torch.stack(survival), alive


def boundary(x, length):
    index = length.long().view(1, -1, *([1] * (x.ndim - 2)))
    return x.gather(0, index.expand_as(x[:1])).squeeze(0)


def rollout_frames(start, last, horizon):
    """Return H+1 source states and H scoring destinations, matching Env.step_core."""
    t = torch.arange(horizon + 1, device=last.device)[:, None]
    f = start["f"]
    remaining = last - f
    frames = (f + t).minimum(last)
    for prefix in ("stop", "vel"):
        if prefix + "_active" in start:
            active = start[prefix + "_active"]
            budget = start[prefix + "_remaining"].long()
            remaining = torch.where(active, budget, remaining)
            frames = torch.where(active & (budget - t > 0), frames.minimum(last - 1), frames)
    return frames, (frames[:-1] + 1).minimum(last), remaining
