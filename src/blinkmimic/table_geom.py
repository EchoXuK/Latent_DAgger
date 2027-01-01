"""Offline distance queries on a private copy of the G1 collision model."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco as mj
import numpy as np


WM_TABLE_PACKED_DIM = 16
WM_TABLE_FEATURE_DIM = 20
SLAB_HZ = .015
RECORDED_HZ = .01
# Augmented library: highest low pickup/place is .0943, next support is .1149.
FLOOR_MAX = .10
TABLE_PARK = (100., 100., -5.)
# Placeholder for compilation and legacy callers without clip metadata.
DEFAULT_SLAB = (.20, .20, SLAB_HZ)


@dataclass(frozen=True)
class TableSpec:
    """Two supports per clip, numpy at ingestion or batched tensors on device."""

    active: np.ndarray | torch.Tensor
    center: np.ndarray | torch.Tensor
    yaw: np.ndarray | torch.Tensor
    slab_half: np.ndarray | torch.Tensor
    pedestal_center: np.ndarray | torch.Tensor
    pedestal_half: np.ndarray | torch.Tensor
    pedestal_active: np.ndarray | torch.Tensor

    def __getitem__(self, index):
        return TableSpec(*(getattr(self, k)[index] for k in self.__annotations__))

    @classmethod
    def stack(cls, specs, device):
        import torch
        return cls(*(torch.as_tensor(np.stack([getattr(s, k) for s in specs]), device=device,
                                     dtype=torch.bool if k.endswith("active") else torch.float32)
                     for k in cls.__annotations__))

    @property
    def top(self):
        return self.center[..., 2] + self.slab_half[..., 2]

    def rotation(self):
        import torch
        c, s = self.yaw.cos(), self.yaw.sin()
        z = torch.zeros_like(c)
        return torch.stack((c, -s, z, s, c, z, z, z, torch.ones_like(c)), -1).unflatten(-1, (3, 3))

    def arrays(self):
        return {"table_" + k: getattr(self, k).cpu().numpy() for k in self.__annotations__}

    @classmethod
    def from_record(cls, record, clip):
        return cls(*(record["table_" + k][clip] for k in cls.__annotations__))

    def parts(self):
        yield self.active, self.center, self.slab_half
        yield self.pedestal_active, self.pedestal_center, self.pedestal_half


def footprint(half, quat):
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, quat / np.linalg.norm(quat))
    rot = rot.reshape(3, 3)
    axes = np.delete(np.arange(3), np.argmax(abs(rot[2])))
    # Canonicalize modulo pi/2, swapping dimensions with the chosen axis.
    if abs(rot[0, axes[1]]) > abs(rot[0, axes[0]]):
        axes = axes[::-1]
    x, y = rot[:2, axes[0]]
    return np.asarray(half)[axes], (np.arctan2(y, x) + np.pi/2) % np.pi - np.pi/2


def make_tables(xy, tops, half_xy, yaw, active):
    active = np.asarray(active, dtype=bool)
    tops = np.asarray(tops)
    slab_xy = np.clip(np.broadcast_to(half_xy, (2, 2)) + .015, .10, .22)
    half = np.column_stack((slab_xy, np.full(2, SLAB_HZ)))
    center = np.column_stack((xy, np.where(active, tops - SLAB_HZ, 0.)))
    pedestal = active & (tops > 2 * SLAB_HZ + .02)
    hz = np.where(pedestal, .5 * (tops - 2 * SLAB_HZ), .01)
    return TableSpec(active, center, np.asarray(yaw), half,
                     np.where(pedestal[:, None], np.column_stack((xy, hz)), TABLE_PARK),
                     np.column_stack((np.minimum(.055, .45 * slab_xy), hz)), pedestal)


def reference_table_spec(row, data):
    stage = row["stage"]
    xy, tops, yaw, half = np.zeros((2, 2)), np.zeros(2), np.zeros(2), np.zeros((2, 2))
    if stage in ("01_approach_lift", "03_lower_place"):
        k = int(stage == "03_lower_place")
        # Retain the floor placement XY goal even when the physical support is parked.
        xy[k] = data["object_pos_w"][-k, :2]
        recorded = float(data[f"table{k+1}_pos_w"][0, 2]) + RECORDED_HZ
        tops[k] = float(row.get("support_surface_z_m") or recorded) if k else recorded
        half[k], yaw[k] = footprint(data["carry_box_selected_size_cm"] / 200., data["object_quat_w"][-k])
    return make_tables(xy, tops, half, yaw, tops > FLOOR_MAX)


def scene_tables(scene):
    """Compatibility for synthetic scenes lacking clip orientation/footprint."""
    import torch
    center = scene[..., 4:].unflatten(-1, (2, 3))
    half = scene.new_tensor(DEFAULT_SLAB).expand_as(center).clone()
    top = center[..., 2] + SLAB_HZ
    active = scene[..., :1].bool() & (top > .04)
    h = (top[..., None] * .5 - SLAB_HZ).clamp_min(0.)
    return TableSpec(active, center, torch.zeros_like(top), half,
                     torch.cat((center[..., :2], h), -1),
                     torch.cat((torch.full_like(center[..., :2], .055), h), -1), active & (top > .05))


def pack_table_meta(meta: TableSpec) -> torch.Tensor:
    """Store two world-space supports per clip for reuse across a rollout."""
    import torch
    dtype = meta.center.dtype
    return torch.stack((meta.active.to(dtype), meta.center[..., 0], meta.center[..., 1], meta.top,
                        meta.slab_half[..., 0], meta.slab_half[..., 1], meta.yaw,
                        meta.pedestal_active.to(dtype)), -1).flatten(-2)


def mirror_packed_table_meta(packed: torch.Tensor) -> torch.Tensor:
    import torch
    active, x, y, top, hx, hy, yaw, ped = packed.unflatten(-1, (2, 8)).unbind(-1)
    return torch.stack((active, x, -y, top, hx, hy, -yaw, ped), -1).flatten(-2)


def table_meta_features(S, scene, table_meta=None) -> torch.Tensor:
    """Heading-relative slab geometry and signed box clearance for each visible support."""
    import torch
    from .rotations import mv3, yaw_mat

    if table_meta is None:
        table_meta = scene_tables(scene)
    if isinstance(table_meta, TableSpec):
        table_meta = pack_table_meta(table_meta)
    packed = table_meta.expand(*scene.shape[:-1], WM_TABLE_PACKED_DIM)
    active, cx, cy, top_z, hx, hy, yaw, ped = packed.unflatten(-1, (2, 8)).unbind(-1)
    slot_active = scene[..., :1].bool() & (active > .5)
    H = yaw_mat(S[1])
    top_world = torch.stack((cx, cy, top_z), -1)
    local_top = mv3(H.transpose(-1, -2).unsqueeze(-3), top_world - S[0].unsqueeze(-2))
    # A rectangular slab is unchanged by a half turn. Encode twice the relative angle.
    c_r, s_r = H[..., 0, 0].unsqueeze(-1), H[..., 1, 0].unsqueeze(-1)
    c_t, s_t = yaw.cos(), yaw.sin()
    c_rel, s_rel = c_t * c_r + s_t * s_r, s_t * c_r - c_t * s_r
    cos2, sin2 = c_rel * c_rel - s_rel * s_rel, 2. * s_rel * c_rel
    box_bottom = S[6][..., 2] - (S[7][..., 2, :].abs() * scene[..., 1:4]).sum(-1)
    gap_z = (box_bottom.unsqueeze(-1) - top_z).clamp(-1., 2.)
    cont = torch.cat((local_top, torch.stack((hx, hy, cos2, sin2, ped, gap_z), -1)), -1)
    mask = slot_active.unsqueeze(-1)
    return torch.cat((mask.to(cont.dtype), torch.where(mask, cont, 0.)), -1).flatten(-2)


def place_geometry(box, scene, meta):
    t = scene_tables(scene) if meta is None else meta
    delta = box[..., :2] - t.center[..., 1, :2]
    local = (delta.unsqueeze(-2) @ t.rotation()[..., 1, :2, :2]).squeeze(-2)
    return local, t.slab_half[..., 1, :2], t.top[..., 1], ~t.active[..., 1]


def table_sdf(points, meta):
    """Signed distance from each body center to the union of active oriented boxes."""
    import torch
    rotation = meta.rotation()
    distances = []
    for active, center, half in meta.parts():
        local = (points.unsqueeze(-3) - center.unsqueeze(-2)) @ rotation
        q = local.abs() - half.unsqueeze(-2)
        out_sq = q.clamp_min(0.).square().sum(-1)
        outside = torch.where(out_sq > 0, (out_sq + 1e-12).sqrt(), out_sq)
        sdf = outside + q.amax(-1).clamp_max(0.)
        distances.append(torch.where(active.unsqueeze(-1), sdf, 100.).amin(-2))
    return torch.minimum(*distances)


def table_boxes(meta):
    """Iterate active CPU boxes as (table index, part, center, half, rotation)."""
    for name, (active, center, half) in zip(("slab", "pedestal"), meta.parts()):
        for k in np.flatnonzero(active):
            c, s = np.cos(meta.yaw[k]), np.sin(meta.yaw[k])
            yield int(k), name, center[k], half[k], np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@dataclass(frozen=True)
class TableDistance:
    min_dist_m: float
    body_name: str | None
    hit_part: str | None
    table_index: int | None
    violated_margin: bool


class TableGeom:
    """State q follows robot.joint_names. Table coordinates are slab centers."""

    def __init__(self, margin_m=.025, slab_only=False):
        from .box_carry import CARRY_ASSET, task_robot
        self.margin_m = margin_m
        spec = mj.MjSpec.from_file(str(CARRY_ASSET))
        self.parts = ["slab"]
        if not slab_only:
            self.parts.append("pedestal")
        for part in self.parts:
            spec.worldbody.add_geom(name=part, type=mj.mjtGeom.mjGEOM_BOX, size=DEFAULT_SLAB,
                                    contype=0, conaffinity=0)
        self.model = m = spec.compile()
        self.data = mj.MjData(m)
        self.geoms = [m.geom(part).id for part in self.parts]
        self.robot_geoms = np.flatnonzero((m.geom_bodyid != 0) & ((m.geom_contype | m.geom_conaffinity) != 0))
        self.joints = task_robot("g1", "box_carry").joint_names
        ids = [m.joint(name).id for name in self.joints]
        self.qadr = m.jnt_qposadr[ids]
        self.limits = m.jnt_range[ids].T

    def query(self, root_p, root_R, q, tables):
        m, d = self.model, self.data
        d.qpos[:3] = root_p
        mj.mju_mat2Quat(d.qpos[3:7], np.ascontiguousarray(root_R, dtype=float).reshape(9))
        d.qpos[self.qadr] = q
        if not np.isfinite(d.qpos).all() or not np.isfinite(tables.center).all():
            raise ValueError("nonfinite robot or table pose")
        mj.mj_fwdPosition(m, d)
        witness = np.empty(6)
        best = TableDistance(float("inf"), None, None, None, False)
        for index, part, center, half, rot in table_boxes(tables):
            if part not in self.parts:
                continue
            g = self.geoms[self.parts.index(part)]
            d.geom_xpos[g], d.geom_xmat[g] = center, rot.ravel()
            m.geom_size[g], m.geom_rbound[g] = half, np.linalg.norm(half)
            for robot in self.robot_geoms:
                dist = mj.mj_geomDistance(m, d, robot, g, mj.mjMAXVAL, witness)
                # Some native CCD degeneracies return zero with separated witness points.
                # Translate both shapes identically to change roundoff without changing the gap.
                if dist == 0. and np.linalg.norm(witness[:3] - witness[3:]) > 1e-7:
                    pair = [robot, g]
                    original = d.geom_xpos[pair]
                    try:
                        for offset in (.03125, -.357, .861, -1.277):
                            d.geom_xpos[pair] = original + offset
                            dist = mj.mj_geomDistance(m, d, robot, g, mj.mjMAXVAL, witness)
                            if dist != 0.:
                                break
                    finally:
                        d.geom_xpos[pair] = original
                if dist < best.min_dist_m:
                    best = TableDistance(dist, m.body(m.geom_bodyid[robot]).name, part, index,
                                         dist < self.margin_m)
        return best


def audit_reference_table_feasibility(manifest_dir, margin_m=.025, include_legs=True, *, stage=None, max_frames=None):
    """Return the worst frame and violation count per reference with an active table."""
    from .box_carry import OMNICONTACT_JOINTS, parse_has_box
    root = Path(manifest_dir)
    detector = TableGeom(margin_m, slab_only=not include_legs)
    order = [OMNICONTACT_JOINTS.index(name) for name in detector.joints]
    results = {}
    with (root / "manifest.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (stage and row["stage"] != stage) or not parse_has_box(row):
                continue
            key = row["clip_npz"]
            with np.load(root / key, allow_pickle=False) as data:
                tables = reference_table_spec(row, data)
                if not tables.active.any():
                    if stage is not None:
                        results[key] = dict(frame=None, violated_frames=0, min_dist_m=None, violated_margin=False)
                    continue
                joints = np.clip(data["joint_pos"][:, order], *detector.limits)
                worst, count = None, 0
                for i, (p, quat, q) in enumerate(zip(data["base_pos_w"], data["base_quat_w"], joints)):
                    if max_frames and i >= max_frames:
                        break
                    R = np.empty(9)
                    mj.mju_quat2Mat(R, quat / np.linalg.norm(quat))
                    hit = detector.query(p, R, q, tables)
                    count += hit.violated_margin
                    if worst is None or hit.min_dist_m < worst.min_dist_m:
                        worst, frame = hit, i
                results[key] = dict(frame=frame, violated_frames=count, **asdict(worst))
    return results


def _init_table_witness_op():
    import torch
    import warp as wp

    @wp.func
    def _wp_sdf_z_rot(px: float, py: float, pz: float, cx: float, cy: float, cz: float,
                      c: float, s: float, hx: float, hy: float, hz: float) -> float:
        dx = px - cx
        dy = py - cy
        dz = pz - cz
        # Matches (point - center) @ R_z(yaw), i.e., R_z(-yaw) @ delta.
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        qx = wp.abs(lx) - hx
        qy = wp.abs(ly) - hy
        qz = wp.abs(dz) - hz
        ox = wp.max(qx, 0.0)
        oy = wp.max(qy, 0.0)
        oz = wp.max(qz, 0.0)
        return wp.sqrt(ox * ox + oy * oy + oz * oz) + wp.min(wp.max(wp.max(qx, qy), qz), 0.0)

    @wp.kernel(enable_backward=False)
    def _wp_table_witness(
        bp: wp.array2d[wp.vec3],
        bR: wp.array2d[wp.mat33],
        body: wp.array[int],
        local_pts: wp.array[wp.vec3],
        rad: wp.array[float],
        n_pts: int,
        active: wp.array2d[int],
        center: wp.array2d[wp.vec3],
        slab_half: wp.array2d[wp.vec3],
        ped_active: wp.array2d[int],
        ped_center: wp.array2d[wp.vec3],
        ped_half: wp.array2d[wp.vec3],
        yaw: wp.array2d[float],
        initial_pen: float,
        win_pt_out: wp.array[int],
        win_box_out: wp.array[int],
    ):
        row = wp.tid()
        a0 = active[row, 0] != 0
        a1 = active[row, 1] != 0
        p0 = ped_active[row, 0] != 0
        p1 = ped_active[row, 1] != 0
        if not (a0 or a1 or p0 or p1):
            win_pt_out[row] = 0
            win_box_out[row] = 0
            return
        c0 = wp.cos(yaw[row, 0])
        s0 = wp.sin(yaw[row, 0])
        c1 = wp.cos(yaw[row, 1])
        s1 = wp.sin(yaw[row, 1])
        ctr0 = center[row, 0]
        ctr1 = center[row, 1]
        h0 = slab_half[row, 0]
        h1 = slab_half[row, 1]
        pctr0 = ped_center[row, 0]
        pctr1 = ped_center[row, 1]
        ph0 = ped_half[row, 0]
        ph1 = ped_half[row, 1]

        best_pen = initial_pen
        best_pt = int(0)
        best_box = int(0)
        for m in range(n_pts):
            bi = body[m]
            pt = bp[row, bi] + bR[row, bi] @ local_pts[m]
            r = rad[m]
            if a0:
                pen = r - _wp_sdf_z_rot(pt[0], pt[1], pt[2], ctr0[0], ctr0[1], ctr0[2], c0, s0, h0[0], h0[1], h0[2])
                if pen > best_pen:
                    best_pen = pen
                    best_pt = m
                    best_box = 0
            if a1:
                pen = r - _wp_sdf_z_rot(pt[0], pt[1], pt[2], ctr1[0], ctr1[1], ctr1[2], c1, s1, h1[0], h1[1], h1[2])
                if pen > best_pen:
                    best_pen = pen
                    best_pt = m
                    best_box = 1
            if p0:
                pen = r - _wp_sdf_z_rot(pt[0], pt[1], pt[2], pctr0[0], pctr0[1], pctr0[2], c0, s0, ph0[0], ph0[1], ph0[2])
                if pen > best_pen:
                    best_pen = pen
                    best_pt = m
                    best_box = 2
            if p1:
                pen = r - _wp_sdf_z_rot(pt[0], pt[1], pt[2], pctr1[0], pctr1[1], pctr1[2], c1, s1, ph1[0], ph1[1], ph1[2])
                if pen > best_pen:
                    best_pen = pen
                    best_pt = m
                    best_box = 3
        win_pt_out[row] = best_pt
        win_box_out[row] = best_box

    @torch.library.custom_op(
        "blinkmimic::table_sampler_witness",
        mutates_args=(),
        schema="(Tensor bp, Tensor bR, Tensor body, Tensor local_pts, Tensor rad, Tensor active, "
               "Tensor center, Tensor slab_half, Tensor ped_active, Tensor ped_center, "
               "Tensor ped_half, Tensor yaw, bool signed) -> (Tensor, Tensor)",
    )
    def _table_sampler_witness(
        bp: torch.Tensor,
        bR: torch.Tensor,
        body: torch.Tensor,
        local_pts: torch.Tensor,
        rad: torch.Tensor,
        active: torch.Tensor,
        center: torch.Tensor,
        slab_half: torch.Tensor,
        ped_active: torch.Tensor,
        ped_center: torch.Tensor,
        ped_half: torch.Tensor,
        yaw: torch.Tensor,
        signed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = bp.shape[0]
        if bp.is_cuda:
            win_pt = torch.empty((N,), device=bp.device, dtype=torch.int32)
            win_box = torch.empty((N,), device=bp.device, dtype=torch.int32)
            stream = wp.stream_from_torch(torch.cuda.current_stream(bp.device))
            wp.launch(
                _wp_table_witness, dim=(N,),
                inputs=[
                    wp.from_torch(bp.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                    wp.from_torch(bR.detach().contiguous().float(), dtype=wp.mat33, requires_grad=False),
                    wp.from_torch(body.detach().contiguous().int(), dtype=wp.int32),
                    wp.from_torch(local_pts.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                    wp.from_torch(rad.detach().contiguous().float(), requires_grad=False),
                    int(local_pts.shape[0]),
                    wp.from_torch(active.detach().contiguous().int(), dtype=wp.int32),
                    wp.from_torch(center.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                    wp.from_torch(slab_half.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                    wp.from_torch(ped_active.detach().contiguous().int(), dtype=wp.int32),
                    wp.from_torch(ped_center.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                    wp.from_torch(ped_half.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                    wp.from_torch(yaw.detach().contiguous().float(), requires_grad=False),
                    -float("inf") if signed else 0.,
                    wp.from_torch(win_pt),
                    wp.from_torch(win_box),
                ],
                device=wp.device_from_torch(bp.device),
                stream=stream,
            )
            return win_pt, win_box
        with torch.no_grad():
            from .rotations import mv3
            win_pt = torch.zeros((N,), device=bp.device, dtype=torch.int32)
            win_box = torch.zeros((N,), device=bp.device, dtype=torch.int32)
            row_mask = active.any(-1) | ped_active.any(-1)
            if not row_mask.any():
                return win_pt, win_box
            if not row_mask.all():
                bp = bp[row_mask]
                bR = bR[row_mask]
                active = active[row_mask]
                center = center[row_mask]
                slab_half = slab_half[row_mask]
                ped_active = ped_active[row_mask]
                ped_center = ped_center[row_mask]
                ped_half = ped_half[row_mask]
                yaw = yaw[row_mask]
            pts = bp[:, body, :] + mv3(bR[:, body, :, :], local_pts)
            c, s = yaw.cos(), yaw.sin()
            z = torch.zeros_like(c)
            rot = torch.stack((c, -s, z, s, c, z, z, z, torch.ones_like(c)), -1).unflatten(-1, (3, 3))
            pens = []
            for act, ctr, hlf in ((active, center, slab_half), (ped_active, ped_center, ped_half)):
                loc = (pts.unsqueeze(-3) - ctr.unsqueeze(-2)) @ rot
                q = loc.abs() - hlf.unsqueeze(-2)
                out_sq = q.clamp_min(0.).square().sum(-1)
                sdf = torch.where(out_sq > 0, (out_sq + 1e-12).sqrt(), out_sq) + q.amax(-1).clamp_max(0.)
                if signed:
                    pen = torch.where(act.unsqueeze(-1), rad - sdf, -torch.inf)
                else:
                    pen = torch.where(act.unsqueeze(-1), (rad - sdf).relu(), torch.zeros_like(sdf))
                pens.append(pen)
            # Shape (M_rows, 4, M): box order matches Warp kernel (0=t0_slab, 1=t1_slab, 2=t0_ped, 3=t1_ped).
            all_pen = torch.cat(pens, dim=-2)
            flat_idx = all_pen.flatten(-2).argmax(-1).to(torch.int32)
            m_pts = local_pts.shape[0]
            pt_r, box_r = (flat_idx % m_pts), (flat_idx // m_pts)
            if row_mask.all():
                return pt_r, box_r
            win_pt[row_mask] = pt_r
            win_box[row_mask] = box_r
            return win_pt, win_box

    @_table_sampler_witness.register_fake
    def _table_sampler_witness_fake(bp, bR, body, local_pts, rad, active, center, slab_half,
                                    ped_active, ped_center, ped_half, yaw, signed):
        N = bp.shape[0]
        return bp.new_empty((N,), dtype=torch.int32), bp.new_empty((N,), dtype=torch.int32)

    def _no_grad_table_setup(ctx, inputs, output):
        pass

    def _no_grad_table_backward(ctx, g0, g1):
        return (None,) * 13

    _table_sampler_witness.register_autograd(_no_grad_table_backward, setup_context=_no_grad_table_setup)
    return _table_sampler_witness


_TABLE_WITNESS_OP = None


def _get_table_witness_op():
    global _TABLE_WITNESS_OP
    if _TABLE_WITNESS_OP is None:
        _TABLE_WITNESS_OP = _init_table_witness_op()
    return _TABLE_WITNESS_OP


class RobotTableSampler:
    """Sample actual palm/foot OBBs and swept spheres with Envelope Theorem single-witness grad."""

    def __init__(self, kin, model=None):
        from itertools import product
        import torch
        from .self_collision import capsule, carry_model, colliders, rotation
        m = carry_model() if model is None else model
        corners = np.array(list(product((-1., 1.), repeat=3)))
        palm = np.concatenate((corners, np.eye(3), -np.eye(3), np.zeros((1, 3))))
        body, points, radii = [], [], []
        for i in colliders(m):
            g = m.geom(i)
            if "hand_box" in g.name or "foot_body" in g.name:
                samples = palm if "hand_box" in g.name else corners
                local = g.pos + (samples * g.size) @ rotation(g).T
                r = 0.
            elif any(k in g.name for k in ("wrist", "pelvis", "hip", "thigh", "shin", "linkage", "torso", "elbow")):
                a, b, r = capsule(g)
                local = (a, (a + b) / 2, b)
            else:
                continue
            body.extend([kin.body_names.index(m.body(m.geom_bodyid[i]).name)] * len(local))
            points.extend(local)
            radii.extend([r] * len(local))
        self.body = torch.tensor(body, device=kin.device)
        self.body_i32 = self.body.to(torch.int32)
        self.local_pts = torch.tensor(np.array(points), dtype=torch.float32, device=kin.device)
        self.rad = torch.tensor(radii, dtype=torch.float32, device=kin.device)
        if str(kin.device).startswith("cuda"):
            import warp as wp
            wp.init()
        _get_table_witness_op()

    def penetration(self, bp, bR, table_meta):
        return self._penetration(bp, bR, table_meta, signed=False)

    def signed_penetration(self, body_p, body_R, meta):
        """Positive overlap or negative gap to the nearest active table part."""
        return self._penetration(body_p, body_R, meta, signed=True)

    def _penetration(self, bp, bR, table_meta, *, signed):
        import torch
        from .rotations import mv3
        lead = bp.shape[:-2]
        flat_p = bp.reshape(-1, *bp.shape[-2:])
        flat_R = bR.reshape(-1, *bR.shape[-3:])
        N = flat_p.shape[0]
        active = table_meta.active.reshape(-1, 2).expand(N, 2)
        center = table_meta.center.reshape(-1, 2, 3).expand(N, 2, 3)
        slab_half = table_meta.slab_half.reshape(-1, 2, 3).expand(N, 2, 3)
        ped_active = table_meta.pedestal_active.reshape(-1, 2).expand(N, 2)
        ped_center = table_meta.pedestal_center.reshape(-1, 2, 3).expand(N, 2, 3)
        ped_half = table_meta.pedestal_half.reshape(-1, 2, 3).expand(N, 2, 3)
        yaw = table_meta.yaw.reshape(-1, 2).expand(N, 2)

        win_pt, win_box = _get_table_witness_op()(
            flat_p, flat_R, self.body_i32, self.local_pts, self.rad,
            active, center, slab_half, ped_active, ped_center, ped_half, yaw, signed,
        )
        win_pt_l = win_pt.long()
        win_box_l = win_box.long()
        win_body = self.body[win_pt_l]
        rows = torch.arange(N, device=flat_p.device)
        pt_w = flat_p[rows, win_body] + mv3(flat_R[rows, win_body], self.local_pts[win_pt_l])
        r_w = self.rad[win_pt_l]

        # Gather single winning box across (t0_slab, t1_slab, t0_ped, t1_ped).
        all_act = torch.cat((active, ped_active), dim=1)
        all_ctr = torch.cat((center, ped_center), dim=1)
        all_hlf = torch.cat((slab_half, ped_half), dim=1)
        all_yaw = torch.cat((yaw, yaw), dim=1)
        b_act = all_act[rows, win_box_l]
        b_ctr = all_ctr[rows, win_box_l]
        b_hlf = all_hlf[rows, win_box_l]
        b_yaw = all_yaw[rows, win_box_l]
        c, s = b_yaw.cos(), b_yaw.sin()
        d = pt_w - b_ctr
        lx = c * d[:, 0] + s * d[:, 1]
        ly = -s * d[:, 0] + c * d[:, 1]
        lz = d[:, 2]
        local = torch.stack((lx, ly, lz), -1)
        q = local.abs() - b_hlf
        out_sq = q.clamp_min(0.).square().sum(-1)
        sdf = torch.where(out_sq > 0, (out_sq + 1e-12).sqrt(), out_sq) + q.amax(-1).clamp_max(0.)
        if signed:
            return torch.where(b_act, r_w - sdf, -torch.inf).reshape(lead)
        pen = torch.where(b_act, (r_w - sdf).relu(), torch.zeros_like(sdf))
        return pen.reshape(lead)
