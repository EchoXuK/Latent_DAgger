"""Physical latches at control rate. A replay row holds the source, never the destination."""
from typing import NamedTuple

import torch

from .box_carry import TABLE_HALF_SIZE
from .cmd_gen import CommandMode


class CarryEventState(NamedTuple):
    support0: torch.Tensor
    support_valid: torch.Tensor
    both_run: torch.Tensor
    neither_run: torch.Tensor
    true_lifted: torch.Tensor
    held: torch.Tensor
    release_confirmed: torch.Tensor
    prelift_drop_failed: torch.Tensor
    release_run: torch.Tensor
    loss_failed: torch.Tensor
    acquisition_height: torch.Tensor
    acquired: torch.Tensor
    max_drop: torch.Tensor
    supported: torch.Tensor

    def snapshot(self):
        return {"event_" + k: v for k, v in self._asdict().items()}

    @classmethod
    def read(cls, row):
        return cls(*(row["event_" + k] for k in cls._fields))

    def copy_from(self, other):
        for dst, src in zip(self, other):
            dst.copy_(src)


def select(mask, yes, no):
    return CarryEventState(*(torch.where(mask, a, b) for a, b in zip(yes, no)))


def bottom(state, scene):
    return state[6][..., 2] - (state[7][..., 2, :].abs() * scene[..., 1:4]).sum(-1)


def initial(stage, scene, support0, recovery):
    valid = scene[..., 0].bool() & ~recovery
    held = valid & ((stage == 1) | (stage == 2) | (stage == 4))
    zero = torch.zeros_like(stage, dtype=torch.long)
    empty = torch.zeros_like(held)
    h = torch.zeros_like(support0)
    return CarryEventState(support0, valid & torch.isfinite(support0), zero, zero, held, held, empty,
                           empty, zero, empty, h, empty, h, empty)


def from_frame(motion, frame, state=None):
    clip = motion.clip_id[frame]
    start = motion.clip_start[clip]
    scene = motion.scene(frame)
    support = motion.box_pos[start, 2] - (motion.box_rot[start, 2].abs() * scene[..., 1:4]).sum(-1)
    if state is not None:
        # A randomized reset at the actual start can move the support. Mid-clip starts
        # keep the original baseline and re-confirm acquisition from live observations.
        support = torch.where(frame == start, bottom(state, scene), support)
    return initial(motion.clip_stage[clip], scene, support, motion.is_recovery_stage[clip])


def support_ok(state, scene, bot):
    table = scene[..., 7:10]
    top = table[..., 2] + TABLE_HALF_SIZE[2]
    xy = (state[6][..., :2] - table[..., :2]).abs()
    near = (xy[..., 0] <= TABLE_HALF_SIZE[0]) & (xy[..., 1] <= TABLE_HALF_SIZE[1])
    at = torch.where(top <= .04, (bot.abs() <= .04) & (xy.norm(dim=-1) <= .25),
                     near & ((bot - top).abs() <= .04))
    return at & (state[8].norm(dim=-1) <= .15) & (state[9].norm(dim=-1) <= .50)


def advance(prev, state, scene, stage, both, neither, cmd=None, active=None):
    bot = bottom(state, scene)
    approach = (stage == 0) & prev.support_valid
    pre = approach & ~prev.true_lifted
    # Center-minus-extent and reference-minus-threshold round independently.
    eps = torch.finfo(bot.dtype).eps
    failed = prev.prelift_drop_failed | (pre & (prev.support0 > .05 + eps) & (bot < prev.support0 - .05 - eps))
    grip = torch.where(both, prev.both_run + 1, 0)
    lifted = prev.true_lifted | (pre & ~failed & (grip >= 2) & (bot >= prev.support0 + .05 - eps))
    supported = (stage == 2) & prev.support_valid & support_ok(state, scene, bot)
    release_run = torch.where(supported & neither, prev.release_run + 1, 0)
    released = prev.release_confirmed | (release_run >= 4)
    held = lifted & ~released
    loss_run = torch.where(neither & held & ~supported, prev.neither_run + 1, 0)
    loss = prev.loss_failed | (loss_run >= 3)
    dz = state[6][..., 2] - state[0][..., 2]
    if cmd is not None and cmd.shape[-1] == 10:
        dz = dz - cmd[..., 9]
    acquire = held & ~prev.acquired & (grip >= 2)
    base = torch.where(acquire, dz, prev.acquisition_height)
    drop = torch.where(prev.acquired & held & (stage != 2), base - dz, 0.)
    nxt = CarryEventState(prev.support0, prev.support_valid, grip, loss_run, lifted, held, released, failed,
                          release_run, loss, base, prev.acquired | acquire, prev.max_drop.maximum(drop), supported)
    return nxt if active is None else select(active, nxt, prev)


def apply_mode(cmd, event, stage):
    """Reference switches are requests. Only confirmed events can complete 01/03."""
    mode = cmd[..., 3:7].argmax(-1)
    mode = torch.where(stage == 0, torch.where(event.held, int(CommandMode.CARRY_MOVE),
                                                int(CommandMode.APPROACH_LIFT)), mode)
    mode = torch.where(stage == 2, torch.where(event.release_confirmed, int(CommandMode.FREE_MOVE),
                                                int(CommandMode.LOWER_PLACE)), mode)
    bits = mode[..., None] == torch.arange(4, device=cmd.device)
    return torch.cat((cmd[..., :3], bits.to(cmd.dtype), cmd[..., 7:]), -1)


def imagined(prev, state, scene, stage, wrist, cmd, active):
    # A joint mode, not a product of two marginal probabilities.
    mode = wrist.detach().argmax(-1)
    with torch.no_grad():
        return advance(prev, state, scene, stage, mode == 3, mode == 0, cmd, active)


def hold_mask(scene, stage, recovery, stop, event):
    active = (stage == 1) | ((stage == 4) & ~recovery)
    if stop is not None:
        active = active | (stop & event.held)
    return scene[..., 0].bool() & active & ~event.release_confirmed
