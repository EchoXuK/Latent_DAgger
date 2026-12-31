"""Fixed-shape carry collision queries with Envelope Theorem gradients and Warp witness kernels.

MuJoCo resolves XML defaults, fromto and exclusions once. On CUDA, fused Warp kernels locate the
closest witness pair/point in registers (zero intermediate global tensors, CUDA Graph safe);
autograd differentiates strictly through the single winning pair/point so VRAM stays tiny and
gradients are always finite even for parallel/overlapping segments.
"""
from itertools import combinations

import mujoco as mj
import numpy as np
import torch
import warp as wp

from .rotations import mm3, mv3

BUCKETS = ("A1", "A2", "A3", "B", "C", "D", "E1", "E2")

# Unit-cube edge endpoint signs (12 edges) and face + body centers (7 points).
_BOX_EDGE_A = np.array([
    [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
    [-1, -1, -1], [-1, -1, 1], [1, -1, -1], [1, -1, 1],
    [-1, -1, -1], [-1, 1, -1], [1, -1, -1], [1, 1, -1],
], dtype=np.float32)
_BOX_EDGE_B = np.array([
    [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1],
    [-1, 1, -1], [-1, 1, 1], [1, 1, -1], [1, 1, 1],
    [-1, -1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, 1],
], dtype=np.float32)
_BOX_CENTERS = np.array([
    [0, 0, 0],
    [1, 0, 0], [-1, 0, 0],
    [0, 1, 0], [0, -1, 0],
    [0, 0, 1], [0, 0, -1],
], dtype=np.float32)


def carry_model():
    from .box_carry import CARRY_ASSET
    return mj.MjModel.from_xml_path(str(CARRY_ASSET))


def rotation(g):
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, g.quat)
    return mat.reshape(3, 3)


def capsule(g):
    kind = g.type[0]
    r, half = g.size[:2]
    axis = 2
    if kind == mj.mjtGeom.mjGEOM_BOX:
        # RMS transverse half-size. Retained for capsule-based helpers (e.g., table_geom imports).
        axis = g.size.argmax()
        r = np.sqrt(np.mean(np.delete(g.size, axis) ** 2))
        half = max(0., g.size[axis] - r)
    elif kind == mj.mjtGeom.mjGEOM_SPHERE:
        half = 0.
    elif kind != mj.mjtGeom.mjGEOM_CAPSULE:
        raise ValueError(g.name)
    offset = rotation(g)[:, axis] * half
    return g.pos - offset, g.pos + offset, r


def colliders(m):
    return [i for i in range(m.ngeom) if m.geom_contype[i] and "foot_sphere" not in m.geom(i).name]


def _part(name):
    for part, prefixes in (("upper", ("hip", "thigh")), ("lower", ("shin", "linkage", "foot_body")),
                           ("hand", ("wrist", "hand")), ("arm", ("shoulder", "elbow")),
                           ("pelvis", ("pelvis",)), ("torso", ("torso",)), ("head", ("head",))):
        if name.removeprefix("left_").removeprefix("right_").startswith(prefixes):
            return part
    raise ValueError(name)


def _bucket(a, b):
    x, y = _part(a), _part(b)
    parts = {x, y}
    opposite = a.split("_")[0] != b.split("_")[0]
    if opposite and parts <= {"lower", "upper"}:
        return ("A1", "A2", "A3")[(x == "upper") + (y == "upper")]
    if opposite and parts == {"hand"}:
        return "B"
    if parts == {"upper", "torso"}:
        return "D"
    if parts & {"hand", "arm"}:
        if parts & {"torso", "head"}:
            return "C"
        if parts & {"upper", "lower", "pelvis"}:
            return "E1" if "hand" in parts else "E2"


def collision_pairs(m):
    excluded = set(m.exclude_signature)
    buckets = {k: [] for k in BUCKETS}
    for i, j in combinations(colliders(m), 2):
        a, b = sorted(map(int, m.geom_bodyid[[i, j]]))
        if a == b or m.body_parentid[b] == a or (a << 16) + b in excluded:
            continue
        # E1 includes palm/foot boxes even though the physical masks suppress their contacts.
        key = _bucket(m.geom(i).name, m.geom(j).name)
        if key:
            buckets[key].append((i, j))
    return buckets


# ----------------------------------------------------------------------------
# Differentiable primitives (Envelope Theorem: detach witness, diff 1 point)
# ----------------------------------------------------------------------------

def segment_distance(a, b, c, d):
    """Exact segment-segment distance with Envelope Theorem gradients (no 1/det blowup)."""
    with torch.no_grad():
        u, v, w = b - a, d - c, a - c
        uu = u.square().sum(-1)
        vv = v.square().sum(-1)
        uv = (u * v).sum(-1)
        uw = (u * w).sum(-1)
        vw = (v * w).sum(-1)
        det = uu * vv - uv.square()
        parallel = det <= 1e-8 * uu * vv + 1e-24
        safe_det = torch.where(parallel, torch.ones_like(det), det)
        s = torch.where(parallel, torch.zeros_like(det), (uv * vw - vv * uw) / safe_det).clamp(0., 1.)
        t = torch.where(vv > 1e-12, (uv * s + vw) / vv.clamp_min(1e-12), torch.zeros_like(vv)).clamp(0., 1.)
        s = torch.where(uu > 1e-12, (uv * t - uw) / uu.clamp_min(1e-12), torch.zeros_like(uu)).clamp(0., 1.)
        t = torch.where(vv > 1e-12, (uv * s + vw) / vv.clamp_min(1e-12), torch.zeros_like(vv)).clamp(0., 1.)
        s = s.detach()
        t = t.detach()
    gap = (a + s.unsqueeze(-1) * (b - a)) - (c + t.unsqueeze(-1) * (d - c))
    return (gap.square().sum(-1) + 1e-12).sqrt()


def box_sdf(p, half):
    """Exact signed distance from local-frame points to an axis-aligned box with finite gradients."""
    q = p.abs() - half
    out_sq = q.clamp_min(0.).square().sum(-1)
    outside = torch.where(out_sq > 0, (out_sq + 1e-12).sqrt(), out_sq)
    return outside + q.amax(-1).clamp_max(0.)


def _seg_box_witness_torch(a, b, half):
    """Exact (or <0.5 mm interior) minimizing parameter t in [0, 1] for segment [a, b] vs AABB."""
    u = b - a
    uu = u.square().sum(-1)
    degenerate = uu < 1e-16
    nz = u.abs() > 1e-8
    safe_u = torch.where(nz, u, torch.ones_like(u))

    # Kay-Kajiya slab interval [t_enter, t_exit] intersected with [0, 1].
    inv = 1.0 / safe_u
    t1 = (-half - a) * inv
    t2 = (half - a) * inv
    lo_k = torch.where(nz, torch.minimum(t1, t2), torch.where((a >= -half) & (a <= half), 0.0, 2.0))
    hi_k = torch.where(nz, torch.maximum(t1, t2), torch.where((a >= -half) & (a <= half), 1.0, -1.0))
    t_enter = lo_k.amax(-1).clamp_min(0.0)
    t_exit = hi_k.amin(-1).clamp_max(1.0)
    intersect = t_enter <= t_exit

    # Endpoint derivatives f'(0) and f'(1) directly from a and b (no t * u).
    fp0 = (u * (a - a.clamp(-half, half))).sum(-1)
    fp1 = (u * (b - b.clamp(-half, half))).sum(-1)

    if not torch.compiler.is_compiling():
        # Exact sparse early-exit path for eager / custom_op CPU fallback (avoids dense 12-step
        # bisection + 16-sample intersecting search on the >95% segments already solved at endpoints).
        t_star = torch.where(fp1 <= 0.0, torch.ones_like(uu), torch.zeros_like(uu))
        h_full = half.expand_as(a)

        need_bisect = (~degenerate) & (~intersect) & (fp0 < 0.0) & (fp1 > 0.0)
        if need_bisect.any():
            a_s = a[need_bisect]
            u_s = u[need_bisect]
            h_s = h_full[need_bisect]
            lo_s = torch.zeros(a_s.shape[0], device=a.device, dtype=a.dtype)
            hi_s = torch.ones_like(lo_s)
            for _ in range(12):
                mid = 0.5 * (lo_s + hi_s)
                p_m = a_s + mid.unsqueeze(-1) * u_s
                right = (u_s * (p_m - p_m.clamp(-h_s, h_s))).sum(-1) <= 0.0
                lo_s = torch.where(right, mid, lo_s)
                hi_s = torch.where(right, hi_s, mid)
            t_sep_s = 0.5 * (lo_s + hi_s)
            p_sep = a_s + t_sep_s.unsqueeze(-1) * u_s
            active = (p_sep.abs() > h_s).to(u.dtype)
            fpp = (u_s.square() * active).sum(-1)
            fp = (u_s * (p_sep - p_sep.clamp(-h_s, h_s))).sum(-1)
            t_sep_s = torch.where(fpp > 1e-12, (t_sep_s - fp / fpp.clamp_min(1e-12)).clamp(0.0, 1.0), t_sep_s)
            t_star[need_bisect] = t_sep_s

        need_int = (~degenerate) & intersect
        if need_int.any():
            a_i = a[need_int]
            u_i = u[need_int]
            h_i = h_full[need_int]
            inv_i = inv[need_int]
            nz_i = nz[need_int]
            t0_i = t_enter[need_int].clamp(0.0, 1.0)
            t1_i = t_exit[need_int].clamp(0.0, 1.0)
            tz_i = (-a_i * inv_i).clamp(0.0, 1.0)
            tz_i = torch.where(nz_i, tz_i.clamp(t0_i.unsqueeze(-1), t1_i.unsqueeze(-1)), t0_i.unsqueeze(-1))
            span_i = t1_i - t0_i
            fracs = torch.arange(1, 12, device=a.device, dtype=a.dtype) / 12.0
            t_mid_i = t0_i.unsqueeze(-1) + fracs * span_i.unsqueeze(-1)
            cand = torch.cat((t0_i.unsqueeze(-1), t1_i.unsqueeze(-1), tz_i, t_mid_i), -1)  # (M, 16)
            pts = a_i.unsqueeze(-2) + cand.unsqueeze(-1) * u_i.unsqueeze(-2)
            sdfs = box_sdf(pts, h_i.unsqueeze(-2))
            best_i = sdfs.argmin(-1)
            t_int_i = cand.gather(-1, best_i.unsqueeze(-1)).squeeze(-1)
            d_best_i = sdfs.gather(-1, best_i.unsqueeze(-1)).squeeze(-1)
            lo_i = torch.maximum(t0_i, t_int_i - span_i * (1.0 / 12.0))
            hi_i = torch.minimum(t1_i, t_int_i + span_i * (1.0 / 12.0))
            for _ in range(6):
                w_i = hi_i - lo_i
                m1 = lo_i + w_i * (1.0 / 3.0)
                m2 = lo_i + w_i * (2.0 / 3.0)
                d1 = box_sdf(a_i + m1.unsqueeze(-1) * u_i, h_i)
                d2 = box_sdf(a_i + m2.unsqueeze(-1) * u_i, h_i)
                lt = d1 < d2
                hi_i = torch.where(lt, m2, hi_i)
                lo_i = torch.where(lt, lo_i, m1)
                cand_d = torch.where(lt, d1, d2)
                cand_t = torch.where(lt, m1, m2)
                better = cand_d < d_best_i
                d_best_i = torch.where(better, cand_d, d_best_i)
                t_int_i = torch.where(better, cand_t, t_int_i)
            t_star[need_int] = t_int_i

        return torch.where(degenerate, torch.zeros_like(t_star), t_star)

    # Branchless dense path for torch.compile(fullgraph=True).
    def _deriv(t):
        p = a + t.unsqueeze(-1) * u
        return (u * (p - p.clamp(-half, half))).sum(-1)

    lo = torch.zeros_like(uu)
    hi = torch.ones_like(uu)
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        right = _deriv(mid) <= 0.0
        lo = torch.where(right, mid, lo)
        hi = torch.where(right, hi, mid)
    t_sep = 0.5 * (lo + hi)
    p_sep = a + t_sep.unsqueeze(-1) * u
    active = (p_sep.abs() > half).to(u.dtype)
    fpp = (u.square() * active).sum(-1)
    fp = _deriv(t_sep)
    t_sep = torch.where(fpp > 1e-12, (t_sep - fp / fpp.clamp_min(1e-12)).clamp(0.0, 1.0), t_sep)
    t_sep = torch.where(fp0 >= 0.0, torch.zeros_like(t_sep),
                        torch.where(fp1 <= 0.0, torch.ones_like(t_sep), t_sep))

    # Intersecting case: check endpoints, 3 axis zero-crossings, and 11 interior samples + 6-step ternary refinement
    # (matching _wp_seg_box_witness so CPU and CUDA agree to <0.01 mm).
    t0 = t_enter.clamp(0.0, 1.0)
    t1_c = t_exit.clamp(0.0, 1.0)
    tz = (-a * inv).clamp(0.0, 1.0)
    tz = torch.where(nz, tz.clamp(t0.unsqueeze(-1), t1_c.unsqueeze(-1)), t0.unsqueeze(-1))
    span = t1_c - t0
    fracs = torch.arange(1, 12, device=a.device, dtype=a.dtype) / 12.0
    t_mid = t0.unsqueeze(-1) + fracs * span.unsqueeze(-1)
    cand = torch.cat((t0.unsqueeze(-1), t1_c.unsqueeze(-1), tz, t_mid), -1)  # (..., 16)
    pts = a.unsqueeze(-2) + cand.unsqueeze(-1) * u.unsqueeze(-2)
    sdfs = box_sdf(pts, half.unsqueeze(-2))
    best_i = sdfs.argmin(-1)
    t_int = cand.gather(-1, best_i.unsqueeze(-1)).squeeze(-1)
    d_best = sdfs.gather(-1, best_i.unsqueeze(-1)).squeeze(-1)
    lo_i = torch.maximum(t0, t_int - span * (1.0 / 12.0))
    hi_i = torch.minimum(t1_c, t_int + span * (1.0 / 12.0))
    for _ in range(6):
        w_i = hi_i - lo_i
        m1 = lo_i + w_i * (1.0 / 3.0)
        m2 = lo_i + w_i * (2.0 / 3.0)
        d1 = box_sdf(a + m1.unsqueeze(-1) * u, half)
        d2 = box_sdf(a + m2.unsqueeze(-1) * u, half)
        lt = d1 < d2
        hi_i = torch.where(lt, m2, hi_i)
        lo_i = torch.where(lt, lo_i, m1)
        cand_d = torch.where(lt, d1, d2)
        cand_t = torch.where(lt, m1, m2)
        better = cand_d < d_best
        d_best = torch.where(better, cand_d, d_best)
        t_int = torch.where(better, cand_t, t_int)

    t_star = torch.where(intersect, t_int, t_sep)
    return torch.where(degenerate, torch.zeros_like(t_star), t_star)


def segment_box_sdf(a, b, half):
    """Minimum signed distance from line segment [a, b] to AABB in box frame (Envelope Theorem)."""
    with torch.no_grad():
        t_star = _seg_box_witness_torch(a, b, half).detach()
    p_win = a + t_star.unsqueeze(-1) * (b - a)
    return box_sdf(p_win, half)


# ----------------------------------------------------------------------------
# Fused Warp kernels for CUDA (register-only witness search, CUDA Graph safe)
# ----------------------------------------------------------------------------

@wp.func
def _wp_box_sdf(p: wp.vec3, h: wp.vec3) -> float:
    qx = wp.abs(p[0]) - h[0]
    qy = wp.abs(p[1]) - h[1]
    qz = wp.abs(p[2]) - h[2]
    ox = wp.max(qx, 0.0)
    oy = wp.max(qy, 0.0)
    oz = wp.max(qz, 0.0)
    out = wp.sqrt(ox * ox + oy * oy + oz * oz)
    ins = wp.min(wp.max(wp.max(qx, qy), qz), 0.0)
    return out + ins


@wp.func
def _wp_seg_box_deriv(a: wp.vec3, u: wp.vec3, h: wp.vec3, t: float) -> float:
    px = a[0] + t * u[0]
    py = a[1] + t * u[1]
    pz = a[2] + t * u[2]
    dx = px - wp.clamp(px, -h[0], h[0])
    dy = py - wp.clamp(py, -h[1], h[1])
    dz = pz - wp.clamp(pz, -h[2], h[2])
    return u[0] * dx + u[1] * dy + u[2] * dz


@wp.func
def _wp_seg_box_witness(a: wp.vec3, b: wp.vec3, h: wp.vec3) -> wp.vec2:
    u = b - a
    uu = wp.dot(u, u)
    if uu < 1e-16:
        return wp.vec2(_wp_box_sdf(a, h), 0.0)

    t_enter = float(0.0)
    t_exit = float(1.0)
    for k in range(3):
        ak = a[k]
        uk = u[k]
        hk = h[k]
        if wp.abs(uk) <= 1e-8:
            if ak < -hk or ak > hk:
                t_enter = 2.0
                t_exit = -1.0
        else:
            inv = 1.0 / uk
            t1 = (-hk - ak) * inv
            t2 = (hk - ak) * inv
            t_enter = wp.max(t_enter, wp.min(t1, t2))
            t_exit = wp.min(t_exit, wp.max(t1, t2))

    if t_enter <= t_exit:
        # Intersecting: check endpoints, 3 axis zero-crossings, and 11 interior samples.
        t_best = t_enter
        d_best = _wp_box_sdf(a + t_best * u, h)
        d_e = _wp_box_sdf(a + t_exit * u, h)
        if d_e < d_best:
            d_best = d_e
            t_best = t_exit
        for k in range(3):
            if wp.abs(u[k]) > 1e-8:
                tz = wp.clamp(-a[k] / u[k], t_enter, t_exit)
                dz = _wp_box_sdf(a + tz * u, h)
                if dz < d_best:
                    d_best = dz
                    t_best = tz
        span = t_exit - t_enter
        for k in range(1, 12):
            tm = t_enter + (float(k) * (1.0 / 12.0)) * span
            dm = _wp_box_sdf(a + tm * u, h)
            if dm < d_best:
                d_best = dm
                t_best = tm
        # One local 6-step ternary/golden refinement around best sample to nail interior minimum (<0.1 mm).
        lo_i = wp.max(t_enter, t_best - span * (1.0 / 12.0))
        hi_i = wp.min(t_exit, t_best + span * (1.0 / 12.0))
        for _ in range(6):
            m1 = lo_i + (hi_i - lo_i) * 0.3333333
            m2 = lo_i + (hi_i - lo_i) * 0.6666667
            d1 = _wp_box_sdf(a + m1 * u, h)
            d2 = _wp_box_sdf(a + m2 * u, h)
            if d1 < d2:
                hi_i = m2
                if d1 < d_best:
                    d_best = d1
                    t_best = m1
            else:
                lo_i = m1
                if d2 < d_best:
                    d_best = d2
                    t_best = m2
        return wp.vec2(d_best, t_best)

    # Separated: monotonic 1D bisection on f'(t) + 1 clamped Newton step.
    fp0 = _wp_seg_box_deriv(a, u, h, 0.0)
    if fp0 >= 0.0:
        return wp.vec2(_wp_box_sdf(a, h), 0.0)
    fp1 = _wp_seg_box_deriv(a, u, h, 1.0)
    if fp1 <= 0.0:
        return wp.vec2(_wp_box_sdf(b, h), 1.0)
    lo = float(0.0)
    hi = float(1.0)
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if _wp_seg_box_deriv(a, u, h, mid) <= 0.0:
            lo = mid
        else:
            hi = mid
    t_star = 0.5 * (lo + hi)
    p = a + t_star * u
    fpp = float(0.0)
    if wp.abs(p[0]) > h[0]:
        fpp += u[0] * u[0]
    if wp.abs(p[1]) > h[1]:
        fpp += u[1] * u[1]
    if wp.abs(p[2]) > h[2]:
        fpp += u[2] * u[2]
    if fpp > 1e-12:
        fp = _wp_seg_box_deriv(a, u, h, t_star)
        t_star = wp.clamp(t_star - fp / fpp, 0.0, 1.0)
    return wp.vec2(_wp_box_sdf(a + t_star * u, h), t_star)


@wp.kernel(enable_backward=False)
def _wp_cb_witness(
    a_w: wp.array2d[wp.vec3],
    b_w: wp.array2d[wp.vec3],
    bp_box: wp.array2d[wp.vec3],
    bR_box: wp.array2d[wp.mat33],
    box_half: wp.array[wp.vec3],
    cb_cap: wp.array[int],
    cb_box: wp.array[int],
    t_out: wp.array2d[float],
):
    row, k = wp.tid()
    ci = cb_cap[k]
    bi = cb_box[k]
    p_box = bp_box[row, bi]
    Rt = wp.transpose(bR_box[row, bi])
    a_loc = Rt @ (a_w[row, ci] - p_box)
    b_loc = Rt @ (b_w[row, ci] - p_box)
    res = _wp_seg_box_witness(a_loc, b_loc, box_half[bi])
    t_out[row, k] = res[1]


@wp.func
def _wp_box_in_other(
    R_rel: wp.mat33,
    t_rel: wp.vec3,
    h_src: wp.vec3,
    h_tgt: wp.vec3,
    edge_a: wp.array[wp.vec3],
    edge_b: wp.array[wp.vec3],
    centers: wp.array[wp.vec3],
) -> wp.vec4:
    """Returns (min_dist, win_x, win_y, win_z) in source box local frame."""
    d_best = float(1.0e9)
    wx = float(0.0)
    wy = float(0.0)
    wz = float(0.0)
    for e in range(12):
        ea = wp.cw_mul(edge_a[e], h_src)
        eb = wp.cw_mul(edge_b[e], h_src)
        ea_t = R_rel @ ea + t_rel
        eb_t = R_rel @ eb + t_rel
        res = _wp_seg_box_witness(ea_t, eb_t, h_tgt)
        if res[0] < d_best:
            d_best = res[0]
            pt = ea + res[1] * (eb - ea)
            wx, wy, wz = pt[0], pt[1], pt[2]
    for c in range(7):
        pt = wp.cw_mul(centers[c], h_src)
        dc = _wp_box_sdf(R_rel @ pt + t_rel, h_tgt)
        if dc < d_best:
            d_best = dc
            wx, wy, wz = pt[0], pt[1], pt[2]
    return wp.vec4(d_best, wx, wy, wz)


@wp.kernel(enable_backward=False)
def _wp_bb_witness(
    bp_box: wp.array2d[wp.vec3],
    bR_box: wp.array2d[wp.mat33],
    box_half: wp.array[wp.vec3],
    bb_a: wp.array[int],
    bb_b: wp.array[int],
    edge_a: wp.array[wp.vec3],
    edge_b: wp.array[wp.vec3],
    centers: wp.array[wp.vec3],
    dir_out: wp.array2d[int],
    win_local_out: wp.array2d[wp.vec3],
):
    row, k = wp.tid()
    ai = bb_a[k]
    bi = bb_b[k]
    pA = bp_box[row, ai]
    RA = bR_box[row, ai]
    pB = bp_box[row, bi]
    RB = bR_box[row, bi]
    hA = box_half[ai]
    hB = box_half[bi]
    R_BA = wp.transpose(RB) @ RA
    t_BA = wp.transpose(RB) @ (pA - pB)
    R_AB = wp.transpose(R_BA)
    t_AB = -(R_AB @ t_BA)
    resA = _wp_box_in_other(R_BA, t_BA, hA, hB, edge_a, edge_b, centers)
    resB = _wp_box_in_other(R_AB, t_AB, hB, hA, edge_a, edge_b, centers)
    if resA[0] <= resB[0]:
        dir_out[row, k] = 0
        win_local_out[row, k] = wp.vec3(resA[1], resA[2], resA[3])
    else:
        dir_out[row, k] = 1
        win_local_out[row, k] = wp.vec3(resB[1], resB[2], resB[3])


@torch.library.custom_op("blinkmimic::self_col_cb_witness", mutates_args=())
def _self_col_cb_witness(
    a_w: torch.Tensor,
    b_w: torch.Tensor,
    bp_box: torch.Tensor,
    bR_box: torch.Tensor,
    box_half: torch.Tensor,
    cb_cap: torch.Tensor,
    cb_box: torch.Tensor,
) -> torch.Tensor:
    N = a_w.shape[0]
    K = cb_cap.shape[0]
    if a_w.is_cuda:
        t_out = torch.empty((N, K), device=a_w.device, dtype=torch.float32)
        stream = wp.stream_from_torch(torch.cuda.current_stream(a_w.device))
        wp.launch(
            _wp_cb_witness, dim=(N, K),
            inputs=[
                wp.from_torch(a_w.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                wp.from_torch(b_w.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                wp.from_torch(bp_box.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                wp.from_torch(bR_box.detach().contiguous().float(), dtype=wp.mat33, requires_grad=False),
                wp.from_torch(box_half.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                wp.from_torch(cb_cap.detach().contiguous().int(), dtype=wp.int32),
                wp.from_torch(cb_box.detach().contiguous().int(), dtype=wp.int32),
                wp.from_torch(t_out),
            ],
            device=wp.device_from_torch(a_w.device),
            stream=stream,
        )
        return t_out
    with torch.no_grad():
        p_box = bp_box[:, cb_box, :]
        Rt = bR_box[:, cb_box, :, :].transpose(-1, -2)
        a_loc = mv3(Rt, a_w[:, cb_cap, :] - p_box)
        b_loc = mv3(Rt, b_w[:, cb_cap, :] - p_box)
        return _seg_box_witness_torch(a_loc, b_loc, box_half[cb_box])


@_self_col_cb_witness.register_fake
def _self_col_cb_witness_fake(a_w, b_w, bp_box, bR_box, box_half, cb_cap, cb_box):
    return a_w.new_empty((a_w.shape[0], cb_cap.shape[0]), dtype=torch.float32)


def _no_grad_cb_setup(ctx, inputs, output):
    pass


def _no_grad_cb_backward(ctx, grad_out):
    return (None,) * 7


_self_col_cb_witness.register_autograd(_no_grad_cb_backward, setup_context=_no_grad_cb_setup)


@torch.library.custom_op("blinkmimic::self_col_bb_witness", mutates_args=())
def _self_col_bb_witness(
    bp_box: torch.Tensor,
    bR_box: torch.Tensor,
    box_half: torch.Tensor,
    bb_a: torch.Tensor,
    bb_b: torch.Tensor,
    edge_a: torch.Tensor,
    edge_b: torch.Tensor,
    centers: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N = bp_box.shape[0]
    K = bb_a.shape[0]
    if bp_box.is_cuda:
        dir_out = torch.empty((N, K), device=bp_box.device, dtype=torch.int32)
        win_out = torch.empty((N, K, 3), device=bp_box.device, dtype=torch.float32)
        stream = wp.stream_from_torch(torch.cuda.current_stream(bp_box.device))
        wp.launch(
            _wp_bb_witness, dim=(N, K),
            inputs=[
                wp.from_torch(bp_box.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                wp.from_torch(bR_box.detach().contiguous().float(), dtype=wp.mat33, requires_grad=False),
                wp.from_torch(box_half.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                wp.from_torch(bb_a.detach().contiguous().int(), dtype=wp.int32),
                wp.from_torch(bb_b.detach().contiguous().int(), dtype=wp.int32),
                wp.from_torch(edge_a.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                wp.from_torch(edge_b.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                wp.from_torch(centers.detach().contiguous().float(), dtype=wp.vec3, requires_grad=False),
                wp.from_torch(dir_out),
                wp.from_torch(win_out, dtype=wp.vec3),
            ],
            device=wp.device_from_torch(bp_box.device),
            stream=stream,
        )
        return dir_out, win_out
    with torch.no_grad():
        pA, RA = bp_box[:, bb_a, :], bR_box[:, bb_a, :, :]
        pB, RB = bp_box[:, bb_b, :], bR_box[:, bb_b, :, :]
        hA, hB = box_half[bb_a], box_half[bb_b]
        R_BA = mm3(RB.transpose(-1, -2), RA)
        t_BA = mv3(RB.transpose(-1, -2), pA - pB)
        R_AB = R_BA.transpose(-1, -2)
        t_AB = -mv3(R_AB, t_BA)

        def _eval_side(R_rel, t_rel, h_src, h_tgt):
            n_b = R_rel.shape[0]
            ea = edge_a[None, None] * h_src[None, :, None, :]
            eb = edge_b[None, None] * h_src[None, :, None, :]
            ctr = (centers[None, None] * h_src[None, :, None, :]).expand(n_b, -1, -1, -1)
            ea_t = mv3(R_rel.unsqueeze(-3), ea) + t_rel.unsqueeze(-2)
            eb_t = mv3(R_rel.unsqueeze(-3), eb) + t_rel.unsqueeze(-2)
            ctr_t = mv3(R_rel.unsqueeze(-3), ctr) + t_rel.unsqueeze(-2)
            h_e = h_tgt[None, :, None, :]
            t_edge = _seg_box_witness_torch(ea_t, eb_t, h_e)
            p_edge = ea + t_edge.unsqueeze(-1) * (eb - ea)
            d_edge = box_sdf(ea_t + t_edge.unsqueeze(-1) * (eb_t - ea_t), h_e)
            d_ctr = box_sdf(ctr_t, h_e)
            all_d = torch.cat((d_edge, d_ctr), -1)
            all_p = torch.cat((p_edge, ctr), -2)
            best_i = all_d.argmin(-1)
            best_d = all_d.gather(-1, best_i.unsqueeze(-1)).squeeze(-1)
            best_p = all_p.gather(-2, best_i[..., None, None].expand(*best_i.shape, 1, 3)).squeeze(-2)
            return best_d, best_p

        dA, pA_loc = _eval_side(R_BA, t_BA, hA, hB)
        dB, pB_loc = _eval_side(R_AB, t_AB, hB, hA)
        pick_a = dA <= dB
        dir_out = torch.where(pick_a, 0, 1).to(torch.int32)
        win_out = torch.where(pick_a.unsqueeze(-1), pA_loc, pB_loc)
        return dir_out, win_out


@_self_col_bb_witness.register_fake
def _self_col_bb_witness_fake(bp_box, bR_box, box_half, bb_a, bb_b, edge_a, edge_b, centers):
    N, K = bp_box.shape[0], bb_a.shape[0]
    return (bp_box.new_empty((N, K), dtype=torch.int32),
            bp_box.new_empty((N, K, 3), dtype=torch.float32))


def _no_grad_bb_setup(ctx, inputs, output):
    pass


def _no_grad_bb_backward(ctx, g0, g1):
    return (None,) * 8


_self_col_bb_witness.register_autograd(_no_grad_bb_backward, setup_context=_no_grad_bb_setup)


class SelfCollisionModel:
    def __init__(self, kin, model=None):
        m = carry_model() if model is None else model
        ids = colliders(m)
        dev = kin.device
        if str(dev).startswith("cuda"):
            wp.init()
        self.body = torch.tensor([kin.body_names.index(m.body(m.geom_bodyid[i]).name) for i in ids],
                                 device=dev)
        a, b, r = zip(*(capsule(m.geom(i)) for i in ids))
        self.a, self.b, self.radius = (torch.as_tensor(np.array(x), dtype=torch.float32, device=dev)
                                       for x in (a, b, r))
        pairs = collision_pairs(m)
        self.pairs = [p for group in pairs.values() for p in group]
        self.sizes = tuple(map(len, pairs.values()))
        self.n_h = sum(self.sizes[:3])

        # Exact geom-type dispatch: capsule/sphere <-> capsule/sphere, capsule/sphere <-> OBB, OBB <-> OBB.
        is_box = [m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX for i in ids]
        box_local_ids = [idx for idx, flag in enumerate(is_box) if flag]
        box_slot = {idx: slot for slot, idx in enumerate(box_local_ids)}
        self.box_geom_idx = torch.tensor(box_local_ids, device=dev)
        self.box_pos = torch.as_tensor(
            np.array([m.geom_pos[ids[idx]] for idx in box_local_ids]), dtype=torch.float32, device=dev)
        self.box_rot = torch.as_tensor(
            np.array([rotation(m.geom(ids[idx])) for idx in box_local_ids]), dtype=torch.float32, device=dev)
        box_half = np.array([m.geom_size[ids[idx]] for idx in box_local_ids], dtype=np.float32)
        self.box_half = torch.as_tensor(box_half, dtype=torch.float32, device=dev)
        self.edge_a = torch.as_tensor(_BOX_EDGE_A, dtype=torch.float32, device=dev)
        self.edge_b = torch.as_tensor(_BOX_EDGE_B, dtype=torch.float32, device=dev)
        self.centers = torch.as_tensor(_BOX_CENTERS, dtype=torch.float32, device=dev)

        cc, cb, bb = [], [], []
        cc_pos, cb_pos, bb_pos = [], [], []
        for k, (gi, gj) in enumerate(self.pairs):
            li, lj = ids.index(gi), ids.index(gj)
            bi, bj = is_box[li], is_box[lj]
            if not bi and not bj:
                cc.append((li, lj))
                cc_pos.append(k)
            elif bi and bj:
                bb.append((box_slot[li], box_slot[lj]))
                bb_pos.append(k)
            else:
                cap_i, box_j = (lj, box_slot[li]) if bi else (li, box_slot[lj])
                cb.append((cap_i, box_j))
                cb_pos.append(k)

        self.cc_i, self.cc_j = torch.tensor(cc, device=dev).T
        self.cb_cap, self.cb_box = torch.tensor(cb, device=dev).T
        self.bb_a, self.bb_b = torch.tensor(bb, device=dev).T
        self.cb_cap_i32 = self.cb_cap.to(torch.int32)
        self.cb_box_i32 = self.cb_box.to(torch.int32)
        self.bb_a_i32 = self.bb_a.to(torch.int32)
        self.bb_b_i32 = self.bb_b.to(torch.int32)
        self.cc_r = self.radius[self.cc_i] + self.radius[self.cc_j]
        self.cb_r = self.radius[self.cb_cap]
        order = cc_pos + cb_pos + bb_pos
        inv_order = [0] * len(order)
        for cat_idx, orig_idx in enumerate(order):
            inv_order[orig_idx] = cat_idx
        self.inv_order = torch.tensor(inv_order, device=dev)
        # Keep legacy attributes available for any external inspector.
        self.i, self.j = torch.tensor([(ids.index(i), ids.index(j)) for i, j in self.pairs], device=dev).T
        self.r = self.radius[self.i] + self.radius[self.j]

    @staticmethod
    def bucket_names():
        return BUCKETS

    def distances(self, bp, bR):
        lead = bp.shape[:-2]
        flat_p = bp.reshape(-1, *bp.shape[-2:])
        flat_R = bR.reshape(-1, *bR.shape[-3:])
        p, R = flat_p[:, self.body, :], flat_R[:, self.body, :, :]
        a, b = p + mv3(R, self.a), p + mv3(R, self.b)

        # Group 1: capsule/sphere <-> capsule/sphere (Envelope Theorem).
        d_cc = segment_distance(a[:, self.cc_i, :], b[:, self.cc_i, :],
                                a[:, self.cc_j, :], b[:, self.cc_j, :]) - self.cc_r

        # World poses of all OBBs.
        bp_box = p[:, self.box_geom_idx, :] + mv3(R[:, self.box_geom_idx, :, :], self.box_pos)
        bR_box = mm3(R[:, self.box_geom_idx, :, :], self.box_rot)

        # Group 2: capsule/sphere <-> OBB (single winning point).
        t_cb = _self_col_cb_witness(a, b, bp_box, bR_box, self.box_half, self.cb_cap_i32, self.cb_box_i32)
        p_cb_w = a[:, self.cb_cap, :] + t_cb.unsqueeze(-1) * (b[:, self.cb_cap, :] - a[:, self.cb_cap, :])
        cb_Rt = bR_box[:, self.cb_box, :, :].transpose(-1, -2)
        p_cb_loc = mv3(cb_Rt, p_cb_w - bp_box[:, self.cb_box, :])
        d_cb = box_sdf(p_cb_loc, self.box_half[self.cb_box]) - self.cb_r

        # Group 3: OBB <-> OBB (single winning point from exact 12-edge + 7-center search).
        win_dir, win_local = _self_col_bb_witness(
            bp_box, bR_box, self.box_half, self.bb_a_i32, self.bb_b_i32,
            self.edge_a, self.edge_b, self.centers,
        )
        pick_a = (win_dir == 0).unsqueeze(-1)
        pick_am = pick_a.unsqueeze(-1)
        pA, RA = bp_box[:, self.bb_a, :], bR_box[:, self.bb_a, :, :]
        pB, RB = bp_box[:, self.bb_b, :], bR_box[:, self.bb_b, :, :]
        p_src = torch.where(pick_a, pA, pB)
        R_src = torch.where(pick_am, RA, RB)
        p_tgt = torch.where(pick_a, pB, pA)
        R_tgt = torch.where(pick_am, RB, RA)
        h_tgt = torch.where(pick_a, self.box_half[self.bb_b], self.box_half[self.bb_a])
        p_w = p_src + mv3(R_src, win_local)
        p_loc = mv3(R_tgt.transpose(-1, -2), p_w - p_tgt)
        d_bb = box_sdf(p_loc, h_tgt)

        out = torch.cat((d_cc, d_cb, d_bb), -1)[:, self.inv_order]
        return out.reshape(*lead, len(self.pairs))

    def bucket_penetrations(self, bp, bR):
        pen = (-self.distances(bp, bR)).relu()
        return {k: v.amax(-1) for k, v in zip(BUCKETS, pen.split(self.sizes, -1))}

    def tier_r_penetrations(self, bp, bR):
        return (-self.distances(bp, bR)[..., self.n_h:]).relu()

    def costs(self, bp, bR, ref_self_pen):
        dist = self.distances(bp, bR)
        hard = (.010 - dist[..., :self.n_h]).relu()
        excess = (-dist[..., self.n_h:] - ref_self_pen.clamp_min(.005)).relu()
        return ((hard / .02).clamp_max(2.).square().sum(-1),
                (excess / .03).clamp_max(2.).square().sum(-1))
