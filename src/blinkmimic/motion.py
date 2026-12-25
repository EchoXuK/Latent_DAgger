"""Reference motion library: retargeted clips resampled to 50 Hz, with FK of tracked bodies."""

from __future__ import annotations

import glob
import os
from typing import Callable

import numpy as np
import torch

from .sole import sole_motion

from .kinematics import Kinematics
from .robot import MotionArrays, RobotSpec
from .rotations import causal_clip_yaw_mat, mat_to_6d, mm3, mv3, quat_slerp, quat_to_mat, so3_log, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling


GOAL_Q_OFFSET = 15  # index of the joint positions q(f+1) in the goal vector (first future frame: dp 3, rot 6, v 3, w 3, then q)


class MotionLib:
    object_state = False

    def __init__(self, files: list[str], kin: Kinematics, device: str, load_motion: Callable[[str], MotionArrays]):
        if not files:
            raise ValueError("No reference motions found")
        self.device = device
        self.names = [os.path.splitext(os.path.basename(f))[0] for f in files]
        ps, qs, js = [], [], []
        lens = []
        for f in files:
            p, quat, j, src_fps = load_motion(f)
            p, quat, j = (torch.tensor(x, dtype=torch.float32) for x in (p, quat, j))
            # Keep exact frame indices for clips already at the control rate.
            n = p.shape[0]
            if src_fps != 1 / CONTROL_DT:
                n = int(np.floor((p.shape[0] - 1) / src_fps / CONTROL_DT)) + 1
                t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * src_fps
                i0 = t.floor().long().clamp(max=p.shape[0] - 2)
                a = (t - i0.float()).clamp(0, 1)
                p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
                j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
                quat = quat_slerp(quat[i0], quat[i0 + 1], a)
            ps.append(p), qs.append(quat), js.append(j)
            lens.append(n)
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0).to(device)  # dtype: one clip gives an empty (float) tensor
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for p, quat, j in zip(ps, qs, js):
            R = quat_to_mat(quat)
            v = _gradient(p, CONTROL_DT)
            qd = _gradient(j, CONTROL_DT)
            # angular velocity (world) by central differences of rotations
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
            w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
            w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
            root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)
        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        self.root_p, self.root_R, self.root_v, self.root_w = cat(root_p), cat(root_R), cat(root_v), cat(root_w)
        self.q, self.qd = cat(jq), cat(jqd)
        if self.object_state:
            # Scan clips in parallel on CPU. Right padding cannot affect a valid prefix.
            headings = causal_clip_yaw_mat(torch.nn.utils.rnn.pad_sequence(root_R))
            self.causal_yaw = cat([headings[:n, i] for i, n in enumerate(lens)])
        with torch.no_grad():
            bp, bR, bv, bw = [], [], [], []
            for s in range(0, self.num_frames, 65536):
                e = min(s + 65536, self.num_frames)
                out = kin.forward(self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e])
                bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
            self.body_p, self.body_R, self.body_v, self.body_w = torch.cat(bp), torch.cat(bR), torch.cat(bv), torch.cat(bw)
        # per-frame static goal parts: q, qd, root velocities in the root frame
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[:, 2, 2]  # -(projected gravity z) of the reference root: g_b = R^T (0,0,-1)
        # 1 s bins
        bin_clip, bin_start, frame_bin = [], [], []
        start = 0
        for c, n in enumerate(lens):
            # Carry bins each need a valid transition from which to reset.
            nb = (n - int(self.object_state) + BIN_FRAMES - 1) // BIN_FRAMES
            frame_bin.append((torch.arange(n) // BIN_FRAMES).clamp(max=nb - 1) + len(bin_clip))
            bin_clip.extend([c] * nb)
            bin_start.extend(start + b * BIN_FRAMES for b in range(nb))
            start += n
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        self.frame_bin = torch.cat(frame_bin).to(device)

    @staticmethod
    def from_dir(path: str, robot: RobotSpec, kin: Kinematics, device: str) -> MotionLib:
        files = sorted(glob.glob(os.path.join(path, robot.motion_glob)))
        return MotionLib(files, kin, device, robot.load_motion)

    def set_ref_contact(self, feet: list[int], margin: float = 0.015, vmax: float | None = None, q: float = 0.05,
                        *, calibrated: bool = False, local_floor_clips: tuple[int, ...] = (),
                        run_clips: tuple[int, ...] = (), exact_soles: bool = False, sole_spheres: tuple[torch.Tensor, torch.Tensor] | None = None) -> None:
        """Compute reference contacts and, for calibrated clips, the offsets used by foot tracking."""
        if exact_soles and (not calibrated or sole_spheres is None):
            raise ValueError("Exact sole labels require calibrated MJCF spheres")
        if calibrated and run_clips and sole_spheres is None:
            raise ValueError("Running contact calibration requires the sole collision spheres")
        z, vh = self.body_p[:, feet, 2], self.body_v[:, feet, :2].norm(dim=-1)
        vmax = (0.85 if calibrated else 0.5) if vmax is None else vmax
        contact = torch.empty_like(z, dtype=torch.bool)
        self.ref_foot_offset = torch.zeros_like(z) if calibrated else None
        nominal = 0.035
        window = torch.arange(-15, 16, device=z.device) if local_floor_clips else None
        start = 0
        for clip, n in enumerate(self.clip_len.tolist()):
            end = start + n
            height = z[start:end]
            floor = height.quantile(q, dim=0)
            slow = vh[start:end] < vmax
            if calibrated:
                clip_floor = floor.amin()
                offset = clip_floor - clip_floor.clamp(0.028, 0.042)
                if clip in local_floor_clips:
                    # A shared, local reference floor removes height drift during walking without tilting the feet.
                    lower = (height - offset).amin(-1)
                    rows = (torch.arange(n, device=z.device)[:, None] + window).clamp(0, n - 1)
                    offset = offset + (lower[rows].quantile(.20, dim=-1) - nominal).clamp_min(0.)[:, None]
                self.ref_foot_offset[start:end] = offset
                low = (height - offset) < nominal + margin
                if exact_soles:
                    gap, speed_sq = sole_motion(self.body_p[start:end, feet], self.body_R[start:end, feet],
                                                self.body_v[start:end, feet], self.body_w[start:end, feet], sole_spheres)
                    low = gap - offset < .010
                    slow = speed_sq[..., :2].sum(-1) < (1.15 if clip in run_clips else vmax) ** 2
                elif clip in run_clips:
                    # Use the lowest collider's contact point when the stance foot rolls.
                    center, radius = sole_spheres
                    rotation = self.body_R[start:end, feet]
                    sphere = mv3(rotation.unsqueeze(-3), center)
                    gap, lowest = (height.unsqueeze(-1) + sphere[..., 2] - radius).min(-1)
                    point = sphere.gather(-2, lowest[..., None, None].expand(*lowest.shape, 1, 3)).squeeze(-2)
                    point[..., 2] -= radius.expand_as(sphere[..., 2]).gather(-1, lowest.unsqueeze(-1)).squeeze(-1)
                    velocity = self.body_v[start:end, feet] + torch.cross(self.body_w[start:end, feet], point, dim=-1)
                    low = gap - offset < .02
                    slow = velocity[..., :2].norm(dim=-1) < 1.15
                raw = low & slow
                # Fill only short speed-induced gaps between two stance frames of this foot.
                filled = raw.clone()
                filled[1:-1] |= raw[:-2] & low[1:-1] & raw[2:]
                pair = (raw[:-3] & ~raw[1:-2] & ~raw[2:-1] & low[1:-2] & low[2:-1] & raw[3:])
                filled[1:-2] |= pair
                filled[2:-1] |= pair
                contact[start:end] = filled
            else:
                contact[start:end] = (height < floor + margin) & slow
            start = end
        self.ref_contact = contact.float()

    def goal_dim(self, K: int) -> int:
        return K * (3 + 6 + 3 + 3 + 2 * self.q.shape[-1])

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Goal features from the reference only: K future frames relative to the current reference frame."""
        fut = self.future_frames(f, K)  # (B,K)
        H = yaw_mat(self.root_R[f])  # (B,3,3)
        Ht = H.transpose(-1, -2).unsqueeze(1)
        dp = mv3(Ht, self.root_p[fut] - self.root_p[f].unsqueeze(1))
        rot = mat_to_6d(mm3(Ht, self.root_R[fut]))
        feats = torch.cat(
            (dp, rot, self.root_v_local[fut], self.root_w_local[fut], self.q[fut], self.qd[fut] * 0.1), -1
        )  # (B,K,15+2J)
        return feats.reshape(f.shape[0], -1)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g
