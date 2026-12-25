"""Batched rotation utilities (quaternions are wxyz, rotation matrices act on column vectors)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

# InstantTrack: when true, 3x3 products are written elementwise (multiply + sum) instead of with the matmul
# operator, so torch.compile fuses them into its Triton kernels instead of launching one cuBLAS batched
# GEMV per rotation (tens of ms and thousands of tiny kernels per training iteration otherwise).
ELEMENTWISE = False


def mm3(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """A @ B for (..., 3, 3) matrices (broadcasting)."""
    if not ELEMENTWISE:
        return A @ B
    return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2)


def mv3(A: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """A @ v for (..., 3, 3) matrices and (..., 3) vectors (broadcasting)."""
    if not ELEMENTWISE:
        return (A @ v.unsqueeze(-1)).squeeze(-1)
    return (A * v.unsqueeze(-2)).sum(-1)


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))  # fmt: skip


def mat_to_quat(m: torch.Tensor) -> torch.Tensor:
    """Robust matrix -> quaternion (wxyz, w >= 0)."""
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    qw = torch.sqrt(torch.clamp(1 + m00 + m11 + m22, min=1e-10)) / 2
    qx = torch.sqrt(torch.clamp(1 + m00 - m11 - m22, min=1e-10)) / 2
    qy = torch.sqrt(torch.clamp(1 - m00 + m11 - m22, min=1e-10)) / 2
    qz = torch.sqrt(torch.clamp(1 - m00 - m11 + m22, min=1e-10)) / 2
    cands = torch.stack(
        (
            torch.stack((qw, (m21 - m12) / (4 * qw), (m02 - m20) / (4 * qw), (m10 - m01) / (4 * qw)), -1),
            torch.stack(((m21 - m12) / (4 * qx), qx, (m01 + m10) / (4 * qx), (m02 + m20) / (4 * qx)), -1),
            torch.stack(((m02 - m20) / (4 * qy), (m01 + m10) / (4 * qy), qy, (m12 + m21) / (4 * qy)), -1),
            torch.stack(((m10 - m01) / (4 * qz), (m02 + m20) / (4 * qz), (m12 + m21) / (4 * qz), qz), -1),
        ),
        dim=-2,
    )
    idx = torch.stack((qw, qx, qy, qz), -1).argmax(-1)
    q = torch.gather(cands, -2, idx[..., None, None].expand(idx.shape + (1, 4))).squeeze(-2)
    q = F.normalize(q, dim=-1)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues for a fixed unit axis (..., 3) and angle (...)."""
    x, y, z = axis.unbind(-1)
    c, s = torch.cos(angle), torch.sin(angle)
    C = 1 - c
    return torch.stack(
        (
            c + x * x * C, x * y * C - z * s, x * z * C + y * s,
            y * x * C + z * s, c + y * y * C, y * z * C - x * s,
            z * x * C - y * s, z * y * C + x * s, c + z * z * C,
        ),
        dim=-1,
    ).reshape(angle.shape + (3, 3))  # fmt: skip


def so3_exp(v: torch.Tensor) -> torch.Tensor:
    """Rotation vector (..., 3) -> matrix, smooth at zero."""
    theta2 = (v * v).sum(-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-8
    a = torch.where(small, 1 - theta2 / 6, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - theta2 / 24, (1 - torch.cos(theta)) / (theta2 + 1e-12))
    K = skew(v)
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand(K.shape)
    return eye + a[..., None] * K + b[..., None] * mm3(K, K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Matrix -> rotation vector via the quaternion (stable near 0 and pi)."""
    q = mat_to_quat(R)
    return quat_to_rotvec(q)


def quat_to_rotvec(q: torch.Tensor) -> torch.Tensor:
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)
    v = q[..., 1:]
    sin_half = torch.linalg.norm(v, dim=-1, keepdim=True)
    half = torch.atan2(sin_half, q[..., :1])
    scale = torch.where(sin_half < 1e-6, 2.0 / torch.clamp(q[..., :1], min=1e-6), 2 * half / (sin_half + 1e-12))
    return v * scale


def skew(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(v.shape[:-1] + (3, 3))


def rot_angle_sq(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    """Squared geodesic angle between rotations, differentiable (via acos of trace, clamped)."""
    tr = (Ra * Rb).sum((-1, -2))  # trace(Ra^T Rb)
    cos = torch.clamp((tr - 1) / 2, -1 + 1e-6, 1 - 1e-6)
    return torch.acos(cos) ** 2


RECOVER_HEADING = False

def yaw_mat(R: torch.Tensor) -> torch.Tensor:
    """Heading (yaw-only) rotation of R, from the projected x axis."""
    if RECOVER_HEADING:
        return safe_yaw_mat(R)
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = torch.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(R.shape[:-2] + (3, 3))


def safe_yaw_mat(R: torch.Tensor, proj_thresh: float = .25) -> torch.Tensor:
    """Single-frame heading using the lateral axis near vertical forward pitch."""
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    ly_c, ly_s = R[..., 1, 1], -R[..., 0, 1]
    nx = torch.sqrt(fx * fx + fy * fy + 1e-9)
    ny = torch.sqrt(ly_c * ly_c + ly_s * ly_s + 1e-9)
    c = torch.where(nx >= proj_thresh, fx / nx, ly_c / ny)
    s = torch.where(nx >= proj_thresh, fy / nx, ly_s / ny)
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(R.shape[:-2] + (3, 3))


def continuous_clip_yaw_mat(R_seq: torch.Tensor, proj_thresh: float = 0.15) -> torch.Tensor:
    """Offline heading for one (T, 3, 3) clip, bridging short projections along the shortest arc."""
    fx, fy = R_seq[:, 0, 0], R_seq[:, 1, 0]
    ok = (R_seq[:, 2, 2] >= proj_thresh) & (torch.hypot(fx, fy) >= proj_thresh)
    psi = torch.atan2(fy, fx)
    t = torch.arange(len(psi), device=psi.device)
    # Nearest reliable frame on each side. Collapse missing endpoints onto the available anchor.
    left = torch.where(ok, t, -1).cummax(0).values
    right = torch.where(ok, t, len(t)).flip(0).cummin(0).values.flip(0)
    anchored = (left >= 0) | (right < len(t))
    l = torch.where(left >= 0, left, right).clamp_max(len(t) - 1)
    r = torch.where(right < len(t), right, l)
    delta = psi[r] - psi[l]
    arc = torch.atan2(delta.sin(), delta.cos())
    u = (t - l).to(psi.dtype) / (r - l).clamp_min(1)
    fallback = torch.atan2(-R_seq[:, 0, 1], R_seq[:, 1, 1])
    psi = torch.where(ok, psi, torch.where(anchored, psi[l] + u * arc, fallback))
    c, s = psi.cos(), psi.sin()
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(-1, 3, 3)


def mat_to_6d(R: torch.Tensor) -> torch.Tensor:
    """First two columns, flattened (6D continuous rotation representation)."""
    return R[..., :, :2].reshape(R.shape[:-2] + (6,))


def quat_slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot)
    s = torch.sin(theta)
    t = t[..., None]
    w0 = torch.where(s < 1e-6, 1 - t, torch.sin((1 - t) * theta) / (s + 1e-12))
    w1 = torch.where(s < 1e-6, t, torch.sin(t * theta) / (s + 1e-12))
    return F.normalize(w0 * q0 + w1 * q1, dim=-1)


def init_causal_yaw_u(R, r_lo=.15):
    """Prefer the forward axis whenever it contributes to the interpolated heading."""
    x = R[..., :2, 0]
    y = torch.stack((R[..., 1, 1], -R[..., 0, 1]), -1)
    rx, ry = [(v.square().sum(-1, keepdim=True) + 1e-12).sqrt() for v in (x, y)]
    prefer_x = ((R[..., 2, 2, None] >= r_lo) & (rx >= r_lo)) | (ry < r_lo)
    return F.normalize(torch.where(prefer_x, x, y), dim=-1, eps=1e-12)


def causal_safe_yaw_step(R, prev_u, r_lo=.15, r_hi=.30, gyro_z=None, recover=None):
    x = R[..., :2, 0]
    y = torch.stack((R[..., 1, 1], -R[..., 0, 1]), -1)
    rx, ry = [(v.square().sum(-1, keepdim=True) + 1e-12).sqrt() for v in (x, y)]
    y_aligned = torch.where((y * prev_u).sum(-1, keepdim=True) < 0, -y, y)
    y_u = torch.where(ry > r_lo, y_aligned / ry, prev_u)
    # A backward-pointing projection must never interpolate across the atan2 branch cut.
    proj_x = (x * y_u).sum(-1)
    w = ((proj_x - r_lo) / (r_hi - r_lo)).clamp(0., 1.)
    x_u = torch.where(proj_x.unsqueeze(-1) > r_lo, x / rx, y_u)
    cross = y_u[..., 0] * x_u[..., 1] - y_u[..., 1] * x_u[..., 0]
    delta = torch.atan2(cross, (y_u * x_u).sum(-1))
    psi = torch.atan2(y_u[..., 1], y_u[..., 0]) + w * delta
    if recover is None:
        recover = RECOVER_HEADING
    if recover:
        # Restrict measurement corrections to a finite turn per tick, even at the antipode.
        predicted = torch.atan2(prev_u[..., 1], prev_u[..., 0])
        if gyro_z is not None:
            predicted = predicted + (.02 * gyro_z).clamp(-.30, .30)
        reliable = (rx[..., 0] > .35) & (R[..., 2, 2] > .5)
        forward = torch.where(reliable[..., None], x, prev_u)
        innovation = torch.where(reliable, torch.atan2(forward[..., 1], forward[..., 0]), psi) - predicted
        step = torch.atan2(innovation.sin(), innovation.cos()).clamp(-.10, .10)
        psi = predicted + step
    c, s = psi.cos(), psi.sin()
    z, one = torch.zeros_like(c), torch.ones_like(c)
    H = torch.stack((c, -s, z, s, c, z, z, z, one), -1).reshape_as(R)
    return H, torch.stack((c, s), -1)


def causal_clip_yaw_mat(R_seq: torch.Tensor, r_lo: float = 0.15, r_hi: float = 0.30) -> torch.Tensor:
    """Scan time first, optionally batching independent clips on the remaining axes."""
    if len(R_seq) == 0:
        return R_seq.clone()
    u = init_causal_yaw_u(R_seq[0], r_lo=r_lo)
    headings = []
    for R in R_seq:
        H, u = causal_safe_yaw_step(R, u, r_lo=r_lo, r_hi=r_hi)
        headings.append(H)
    return torch.stack(headings)
