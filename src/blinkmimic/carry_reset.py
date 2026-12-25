"""Collision-aware reset perturbations for the G1 carry scene."""

import math

import mujoco
import torch

from .box_carry import STAGES, TABLE_HALF_SIZE
from .cmd_gen import CommandMode
from .rotations import mm3, mv3, quat_to_mat, so3_exp


ANKLES = ("left_ankle_roll_link", "right_ankle_roll_link")
V3_STAGE_FLOORS = (.16, .34, .22, .12, .08)
V3_STAGE_CAPS = (.24, .44, .30, .16, .10)
STUDENT_STAGE_FLOORS = (0.17, 0.36, 0.24, 0.06, 0.07)
STUDENT_STAGE_CAPS = (0.24, 0.46, 0.30, 0.09, 0.08)


def capped_softmax(logits: torch.Tensor, cap: float) -> torch.Tensor:
    """Cap individual bin probabilities while preserving softmax ratios in the tail."""
    if cap == 0.:
        return torch.softmax(logits, dim=0)
    n = logits.numel()
    if not n or not math.isfinite(cap) or not 1. / n <= cap <= 1.:
        raise ValueError("expected 1 / num_bins <= cap <= 1")
    if cap >= 1.:
        return torch.softmax(logits, dim=0)
    if cap <= 1. / n + 1e-12:
        return torch.full_like(logits, 1. / n)

    v, order = torch.sort(logits.double(), descending=True)
    # Relative gaps retain precision for huge equal logits. Use them only to find the split.
    diffs = (v[:-1] - v[1:]).clamp_max(64.)
    v_rel = torch.cat((v.new_zeros(1), -torch.cumsum(diffs, 0)))
    L = torch.logcumsumexp(v_rel.flip(0), 0).flip(0)
    k = torch.arange(n, device=logits.device, dtype=torch.float64)
    R = 1. - k * cap
    last_split = (k + 1.) * cap >= 1. - 1e-12
    feasible = (R > 1e-12) & ((R * torch.exp(v_rel - L) <= cap + 1e-15) | last_split)
    first_k = feasible.to(torch.int64).argmax()
    idx = torch.arange(n, device=logits.device)
    tail_mask = idx >= first_k
    tail = torch.softmax(torch.where(tail_mask, v, v.new_full((), -torch.inf)), dim=0)
    # Gather R[first_k] without converting a device scalar to a host index.
    remaining = R.gather(0, first_k)
    q_sorted = torch.where(tail_mask, (remaining * tail).clamp_max(cap), v.new_full((), cap))
    q = torch.empty_like(q_sorted)
    q.scatter_(0, order, q_sorted)
    return q.to(logits.dtype)


def stage_floor_targets(stage_counts):
    """Minimum reset mass for the rare stages represented in the library."""
    floors = [0.08 if s in ("04_locomotion", "05_stand_up") else 0. for s in STAGES]
    return torch.tensor(floors, device=stage_counts.device, dtype=torch.float32) * (stage_counts > 0)


def teacher_stage_bounds(stage_counts, stage04_cap=None):
    floor = stage_floor_targets(stage_counts)
    cap = torch.ones_like(floor)
    if stage04_cap is not None:
        cap[STAGES.index("04_locomotion")] = stage04_cap
    return floor, cap


def apply_subgroup_reset_floor(probs, bin_subgroup, subgroup_counts, subgroup_floor):
    """Absolute floors. A negative subgroup id excludes bins from the transfer."""
    selected = bin_subgroup >= 0
    ids = bin_subgroup.clamp_min(0)
    base = torch.where(selected, probs.double(), 0.)
    floor = subgroup_floor.double() * (subgroup_counts > 0)
    # The parent stage budget has already been raised to cover its children.
    floor = floor * (base.sum() / floor.sum().clamp_min(1e-15)).clamp_max(1.)
    moved = apply_stage_reset_floor(base, ids, subgroup_counts, floor)
    # Excluded rows must receive neither reductions nor per-bin additions.
    return torch.where(selected, moved.to(probs.dtype), probs)


def student_stage_bounds(stage_counts, v3=False):
    """Per-stage minimum and maximum reset shares for A/B student training."""
    present = (stage_counts > 0).to(torch.float32)
    floors = torch.tensor(V3_STAGE_FLOORS if v3 else STUDENT_STAGE_FLOORS, device=stage_counts.device, dtype=torch.float32) * present
    caps = torch.tensor(V3_STAGE_CAPS if v3 else STUDENT_STAGE_CAPS, device=stage_counts.device, dtype=torch.float32) * present
    return floors, caps


def manipulation_bin_prior(motion):
    """Upweight pre-lift bins in stage 01 and pre-release carry-in-hand bins in stage 03 (mean-1 within each stage)."""
    prior = torch.ones(motion.num_bins, device=motion.bin_start.device, dtype=torch.float32)
    if getattr(motion, "commands", None) is None:
        return prior
    clip = motion.bin_clip
    stage = motion.clip_stage[clip]
    start = motion.bin_start
    clip_start = motion.clip_start[clip]
    clip_end = motion.clip_end[clip]
    modes = motion.commands.mode_id
    pre_lift = (stage == 0) & (modes[start] == int(CommandMode.APPROACH_LIFT))
    lookahead = torch.minimum(start + 25, clip_end)
    pre_place = ((stage == 2) & (modes[lookahead] == int(CommandMode.LOWER_PLACE))
                 & (start <= (clip_start + clip_end) // 2))
    raw = torch.where(pre_lift | pre_place, 2.0, prior)
    counts = stage.bincount(minlength=len(STAGES)).clamp_min(1).to(raw.dtype)
    stage_mean = torch.zeros(len(STAGES), device=raw.device, dtype=raw.dtype).index_add_(0, stage, raw) / counts
    return raw / stage_mean[stage].clamp_min(1e-6)


def clamp_stage_reset_probs(probs, bin_stage, stage_counts, floor, cap):
    """Bound per-stage reset mass within [floor, cap] while preserving within-stage bin ratios."""
    present = stage_counts > 0
    low = floor.double() * present
    low_sum = low.sum()
    low = torch.where(low_sum > 1., low / low_sum.clamp_min(1e-12), low)
    high = cap.double() * present
    high_sum = high.sum()
    uniform_present = present.double() / present.sum().clamp_min(1).double()
    scaled_high = torch.where(high_sum > 0., high / high_sum.clamp_min(1e-12), uniform_present)
    high = torch.where(present, torch.where(high_sum < 1., scaled_high, high), 0.)
    high = torch.maximum(high, low)

    current = probs.new_zeros(len(stage_counts), dtype=torch.float64).index_add_(0, bin_stage, probs.double())
    pending = present.clone()
    target = torch.zeros_like(current)
    remaining = probs.new_ones((), dtype=torch.float64)
    for _ in range(len(stage_counts)):
        weights = current * pending
        weights = torch.where(weights.sum() > 0., weights, stage_counts.double() * pending)
        total = weights.sum()
        share = remaining * (weights / torch.where(total > 0., total, 1.))
        over = pending & (share > high + 1e-12)
        finished = ~over.any()
        target = target + torch.where(over, high, torch.where(finished, share, 0.))
        remaining = (1. - target.sum()).clamp_min(0.)
        pending = pending & ~(over | finished)
    scale = target / torch.where(current > 0., current, 1.)
    uniform = torch.where(current == 0., target / stage_counts.clamp_min(1).double(), 0.)
    capped = (probs.double() * scale[bin_stage] + uniform[bin_stage]).to(probs.dtype)
    return apply_stage_reset_floor(capped, bin_stage, stage_counts, low.to(probs.dtype))


def apply_stage_reset_floor(probs, bin_stage, stage_counts, floor):
    """Fund the stage deficits by reducing above-floor mass proportionally."""
    # Thousands of bins can contribute to one stage. Accumulate before computing the transfer.
    current = probs.new_zeros(len(stage_counts), dtype=torch.float64).index_add_(0, bin_stage, probs.double())
    deficit = (floor - current).clamp_min(0.)
    surplus = (current - floor).clamp_min(0.)
    reduce = surplus * (deficit.sum() / surplus.sum().clamp_min(1e-8))
    scale = 1. - reduce / torch.where(current > 0., current, 1.)
    extra = deficit / stage_counts.clamp_min(1)
    return probs * scale[bin_stage].to(probs.dtype) + extra[bin_stage].to(probs.dtype)


def inverse_sweep_weights(groups):
    weights = torch.cat([tiles.new_full((count,), len(tiles) / count, dtype=torch.float32)
                         for tiles, count in groups])
    return weights / weights.mean()


def cap_stage_focus(probs, bin_stage, stage_counts, cap=.35):
    """Redistribute excess focus across eligible stages, retaining each stage's bin distribution."""
    current = probs.new_zeros(len(stage_counts), dtype=torch.float64).index_add_(0, bin_stage, probs.double())
    pending = stage_counts > 0
    # A small motion library can have too few stages to satisfy the nominal cap.
    limit = pending.sum().double().reciprocal().clamp_min(cap)
    target = torch.zeros_like(current)
    remaining = probs.new_ones(())
    for _ in range(len(stage_counts)):
        weights = current * pending
        weights = torch.where(weights.sum() > 0., weights, stage_counts * pending)
        total = weights.sum()
        share = remaining * (weights / torch.where(total > 0., total, 1.))
        over = share > limit
        finished = ~over.any()
        target = target + torch.where(over, limit, torch.where(finished, share, 0.))
        remaining = (1. - target.sum()).clamp_min(0.)
        pending = pending & ~(over | finished)
    scale = target / torch.where(current > 0., current, 1.)
    uniform = torch.where(current == 0., target / stage_counts.clamp_min(1), 0.)
    return probs * scale[bin_stage].to(probs.dtype) + uniform[bin_stage].to(probs.dtype)


def _collision_geoms(model, names, kind, prefix):
    groups = []
    for name in names:
        body = model.body(prefix + name).id
        geoms = (model.geom_bodyid == body) & ((model.geom_contype | model.geom_conaffinity) != 0)
        if not geoms.any() or (model.geom_type[geoms] != kind).any():
            raise ValueError(f"Unsupported reset collision geometry on {name}")
        groups.append(geoms.nonzero()[0])
    return groups


def sole_collision_spheres(model, kin, *, prefix=""):
    geoms = _collision_geoms(model, ANKLES, mujoco.mjtGeom.mjGEOM_SPHERE, prefix)
    return kin.q_lo.new_tensor(model.geom_pos[geoms]), kin.q_lo.new_tensor(model.geom_size[geoms, 0])


def _box_gap(p_a, R_a, h_a, p_b, R_b, h_b):
    """Maximum signed separating-axis gap for two oriented boxes, in meters."""
    axes_a = R_a.transpose(-1, -2)
    axes_b = R_b.transpose(-1, -2)
    a, b = torch.broadcast_tensors(axes_a.unsqueeze(-2), axes_b.unsqueeze(-3))
    crosses = torch.cross(a, b, dim=-1).flatten(-3, -2)
    valid = crosses.norm(dim=-1, keepdim=True)
    delta = p_b - p_a

    def gap(axes):
        center = mv3(axes, delta).abs()
        extent_a = mv3(mm3(axes, R_a).abs(), h_a)
        extent_b = mv3(mm3(axes, R_b).abs(), h_b)
        return center - extent_a - extent_b

    cross_gap = gap(crosses / valid.clamp_min(1e-6))
    cross_gap = torch.where(valid.squeeze(-1) > 1e-6, cross_gap, -torch.inf)
    return torch.maximum(torch.maximum(gap(axes_a).amax(-1), gap(axes_b).amax(-1)), cross_gap.amax(-1))


def _wrist_tangent_overlap(wrist_p, wrist_R, wrist_half, box_p, box_R, half, gaps):
    """Smaller tangential interval overlap (m) at each hand's nearest wrist box.

    Use the box face with the largest separating distance as the normal.
    This projection is a diagnostic, never a contact or acceptance criterion.
    """
    axes = box_R.transpose(-1, -2)[..., None, None, :, :]
    center = mv3(axes, wrist_p - box_p[..., None, None, :])
    extent = mv3(mm3(axes, wrist_R).abs(), wrist_half)
    h = half[..., None, None, :]
    overlap = (torch.minimum(center+extent, h) - torch.maximum(center-extent, -h)).clamp_min(0.)
    normal = (center.abs()-extent-h).argmax(-1, keepdim=True)
    tangent = overlap.scatter(-1, normal, torch.inf).amin(-1)
    nearest = gaps.unflatten(-1, (2, -1)).argmin(-1, keepdim=True)
    return tangent.gather(-1, nearest).squeeze(-1)


class CarryResetNoise:
    def __init__(self, model, kin, *, compile_check=False, preserve_grip=False):
        self.preserve_grip = preserve_grip
        self.reset_counts = torch.zeros(11, device=kin.device)
        self.first_grip = torch.zeros(2, device=kin.device)
        self.kin = kin
        wrists = ("left_wrist_yaw_link", "right_wrist_yaw_link")
        self.chain = kin.body_chain(ANKLES + wrists)
        self.feet_chain = kin.body_chain(ANKLES)
        wrist_geoms = _collision_geoms(model, wrists, mujoco.mjtGeom.mjGEOM_BOX, "robot/")
        tensor = kin.q_lo.new_tensor
        self.foot_offset, self.foot_radius = sole_collision_spheres(model, kin, prefix="robot/")
        self.wrist_offset = tensor(model.geom_pos[wrist_geoms])
        self.wrist_rotation = quat_to_mat(tensor(model.geom_quat[wrist_geoms]))
        self.wrist_half = tensor(model.geom_size[wrist_geoms])
        self.table_half = tensor(TABLE_HALF_SIZE)
        self.table_rotation = torch.eye(3, device=kin.device)
        self.perturb = torch.compile(self._perturb, dynamic=True) if compile_check else self._perturb

    def _foot_gaps(self, p, R):
        z = p[..., 2, None] + (R[..., 2, None, :] * self.foot_offset).sum(-1)
        return (z - self.foot_radius).flatten(-2)

    def _clearance_parts(self, state, scene, *, measure_overlap=False):
        p, R, v, w, q, qd, box_p, box_R, *_ = state
        body_p, body_R, _, _ = self.kin.forward(p, R, v, w, q, qd, body_chain=self.chain)
        foot_R, wrist_R = body_R.split(2, -3)
        foot_p, wrist_p = body_p.split(2, -2)
        foot_gap = self._foot_gaps(foot_p, foot_R)
        wrist_p = wrist_p.unsqueeze(-2) + mv3(wrist_R.unsqueeze(-3), self.wrist_offset)
        wrist_R = mm3(wrist_R.unsqueeze(-3), self.wrist_rotation)
        half = scene[..., 1:4]
        wrist_gap = _box_gap(wrist_p, wrist_R, self.wrist_half, box_p[..., None, None, :],
                             box_R[..., None, None, :, :], half[..., None, None, :]).flatten(-2)
        box_gap = box_p[..., 2] - (box_R[..., 2, :].abs() * half).sum(-1)
        tables = scene[..., 4:].unflatten(-1, (2, 3))
        table_gap = _box_gap(box_p.unsqueeze(-2), box_R.unsqueeze(-3), half.unsqueeze(-2), tables,
                             self.table_rotation, self.table_half)
        if measure_overlap:
            overlap = _wrist_tangent_overlap(wrist_p, wrist_R, self.wrist_half, box_p, box_R, half, wrist_gap)
            return foot_gap, wrist_gap, box_gap, table_gap, overlap
        return foot_gap, wrist_gap, box_gap, table_gap

    def clearances(self, state, scene):
        foot, wrist, box, table = self._clearance_parts(state, scene)
        return torch.cat((foot, wrist, box.unsqueeze(-1), table), -1)

    def _perturb(self, state, scene, shift, angles, joint_delta):
        p, R, v, w, q, qd, box_p, box_R, box_v, box_w = state
        present = scene[:, :1].bool()
        original = self._clearance_parts(state, scene, measure_overlap=self.preserve_grip)
        foot, wrist, box, table = original[:4]
        resting = (table.amin(-1, keepdim=True) < .02) | (box[:, None] < .02)
        clearance = torch.cat((foot, wrist, box[:, None], table), -1).clamp_max(0.) - .004
        foot_min = foot.clamp_max(0.) - .004
        # Evaluate both amplitudes as one batch so the compiled FK is shared.
        scales = p.new_tensor((.5, 1.))[:, None, None]
        rot = so3_exp(angles * scales)
        next_p, next_R = p + shift * scales, mm3(rot, R)
        next_q = (q + joint_delta * scales).clamp(self.kin.q_lo, self.kin.q_hi)
        next_v, next_w = mv3(rot, v), mv3(rot, w)
        next_qd = qd.expand_as(next_q)
        foot_p, foot_R, _, _ = self.kin.forward(next_p, next_R, next_v, next_w, next_q, next_qd,
                                                body_chain=self.feet_chain)
        lift = (foot_min - self._foot_gaps(foot_p, foot_R) + 1e-6).amax(-1).clamp(0., .03)
        zero = torch.zeros_like(lift)
        next_p = next_p + torch.stack((zero, zero, lift), -1)
        next_box_p = torch.where(resting, box_p, next_p + mv3(rot, box_p - p))
        next_box_R = torch.where(resting.unsqueeze(-1), box_R, mm3(rot, box_R))
        next_box_v = torch.where(resting, box_v, mv3(rot, box_v))
        next_box_w = torch.where(resting, box_w, mv3(rot, box_w))
        candidates = (next_p, next_R, next_v, next_w, next_q, next_qd, next_box_p, next_box_R, next_box_v, next_box_w)
        gaps = self._clearance_parts(candidates, scene, measure_overlap=self.preserve_grip)
        clearance_new = torch.cat((gaps[0], gaps[1], gaps[2].unsqueeze(-1), gaps[3]), -1)
        safe = present & (clearance_new >= clearance).all(-1, keepdim=True)
        if self.preserve_grip:
            before = wrist.unflatten(-1, (2, -1)).amin(-1)
            grasp = present[:, 0] & (before <= .001).all(-1)
            after = gaps[1].unflatten(-1, (2, -1)).amin(-1)
            safe &= (~grasp | (after-before <= .003).all(-1))[..., None]
            full, half = safe[1, :, 0], safe[0, :, 0]
            fraction = full.float()+.5*(half & ~full)
            selected = torch.where(full[:, None], gaps[4][1],
                                   torch.where(half[:, None], gaps[4][0], original[4]))
            initial_overlap = (original[4]*grasp[:, None]).sum(0)
            final_overlap = (selected*grasp[:, None]).sum(0)
            self.reset_counts.add_(torch.stack((present.sum(), grasp.sum(), full.sum(),
                                    (half & ~full).sum(), (present[:, 0] & ~half & ~full).sum(),
                                    (fraction*shift.norm(dim=-1)).sum(),
                                    (fraction*joint_delta.abs().mean(-1)).sum(),
                                    initial_overlap[0], initial_overlap[1], final_overlap[0], final_overlap[1])).float())
        result = state
        for i in range(2):
            candidate = (value[i] for value in candidates)
            result = tuple(torch.where(safe[i].unsqueeze(-1) if x.ndim == 3 else safe[i], x, fallback)
                           for x, fallback in zip(candidate, result))
        return result

    def __call__(self, state, scene):
        p, q = state[0], state[4]
        shift = torch.empty_like(p).uniform_(-.02, .02)
        angles = torch.empty_like(p).uniform_(-.04, .04)
        shift[:, 2] = angles[:, 2] = 0.
        return self.perturb(state, scene, shift, angles, torch.empty_like(q).uniform_(-.04, .04))
