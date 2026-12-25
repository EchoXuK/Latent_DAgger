"""Analytic MDP heads shared by the simulator and the world model (SuperMimic paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world linear/angular
velocity, joint positions and velocities. The carry task appends the box's (p, R, v, w).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .box_carry import BOX_FEATURE_DIM, CARRY_TERMINATION_BODIES, box_features
from .kinematics import Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, so3_exp, yaw_mat
from .sole import sole_motion, velocity_errors
from .sensing import SensingCfg, obs_noise


def state_dim(J: int, object_state: bool = False) -> int:
    return 13 + 2 * J + 13 * object_state


def obs_dim(J: int) -> int:
    return J + J + 3 + 3 + J + 6


def obs_scale(J: int) -> torch.Tensor:
    # normalization of the obs before the policy (qd and angular velocity are large)
    return torch.cat(
        (torch.ones(J), torch.full((J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(J), torch.ones(6))
    )


CONTACT_Z = 0.045  # ankle-roll link origin height below which a foot counts as in contact (as in tools/eval_metrics.py)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    box_pos_std: float = 0.15
    box_ori_std: float = 0.4
    box_linvel_std: float = 0.5
    box_angvel_std: float = 3.14
    w_box_pos: float = 1.5
    w_box_ori: float = 0.5
    w_box_linvel: float = 0.5
    w_box_angvel: float = 0.5
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    term_root_pos: float = 0.5
    term_body_pos: float = 0.5
    term_box_pos: float = 0.25
    term_box_ori: float = 0.8
    w_foot_pos: float = 0.0
    foot_pos_std: float = 0.09
    foot_xy_std: float = .09
    foot_z_std: float = .09
    anisotropic_feet: bool = False
    exact_soles: bool = False
    local_velocity: bool = False
    adaptive_stand_height: bool = False
    sole_stability: bool = False


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S[:6]
    fields = (p, mat_to_quat(R), v, w, q, qd)
    if len(S) > 6:
        box_p, box_R, box_v, box_w = S[6:]
        fields += (box_p, mat_to_quat(box_R), box_v, box_w)
    return torch.cat(fields, -1)


def unflatten_state(x: torch.Tensor, object_state: bool = False):
    if object_state:
        x, box = x[..., :-13], x[..., -13:]
    J = (x.shape[-1] - 13) // 2
    S = (x[..., :3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13:13 + J], x[..., 13 + J:])
    if object_state:
        S += (box[..., :3], quat_to_mat(box[..., 3:7]), box[..., 7:10], box[..., 10:13])
    return S


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S[:6]
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )


def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J



class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg(),
                 xi_slices: dict[str, slice] | None = None):
        self.xi_slices = (xi_slices or {}) if sensing.imu is None else {}
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.obs_dim, self.xi_dim = obs_dim(J), xi_dim
        self.critic_extra = J + len(kin.tracked_idx) * 3 + 3 + 6 + self.xi_dim
        self.obs_noise = obs_noise(sensing, J).to(dev)
        self.obs_scale = obs_scale(J).to(dev)
        if motion.object_state:
            self.obs_dim += BOX_FEATURE_DIM
            self.critic_extra += BOX_FEATURE_DIM
            self.obs_noise = torch.cat((self.obs_noise, self.obs_noise.new_zeros(BOX_FEATURE_DIM)))
            self.obs_scale = torch.cat((self.obs_scale, self.obs_scale.new_ones(BOX_FEATURE_DIM)))
            tracked = [kin.body_names[index] for index in kin.tracked_idx]
            self.term_bodies = torch.tensor([tracked.index(name) for name in CARRY_TERMINATION_BODIES], device=dev)
        # InstantTrack contact reward (training only): tracked-body indices of the feet, set by the trainer
        self.feet: list[int] = []
        self.sole_spheres = None

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S[:6]
        # Stateful IMU configurations already apply their own sensor transform.
        slices = self.xi_slices if xi.shape[-1] == self.xi_dim else {}
        if "imu_tilt" in slices:
            rp = xi[..., slices["imu_tilt"]]
            R = mm3(R, so3_exp(torch.cat((rp, torch.zeros_like(rp[..., :1])), -1)))
        Rt = R.transpose(-1, -2)
        ang_vel = mv3(Rt, w)
        if "gyro_bias" in slices:
            ang_vel = ang_vel + xi[..., slices["gyro_bias"]]
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        rel = mat_to_6d(mm3(Rt, self.motion.root_R[f]))
        obs = torch.cat((q - self.default_q - dq0, qd, ang_vel, g_b, a_prev, rel), -1)
        return self.with_box_features(obs, S, f)

    def with_box_features(self, features, S, f):
        if self.motion.object_state:
            features = torch.cat((features, box_features(S, self.motion.scene(f))), -1)
        return features

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def step_reward_limit(self, f):
        """Per-frame score cap for simulator returns, excluding the imagination-only foot bonus."""
        c = self.cfg
        limit = MAX_STEP_REWARD + (c.w_foot_pos * CONTROL_DT if len(self.feet) else 0.)
        if not self.motion.object_state:
            return limit
        box_weight = c.w_box_pos + c.w_box_ori + c.w_box_linvel + c.w_box_angvel
        return limit + CONTROL_DT * box_weight * self.motion.scene(f)[..., 0]

    def _aligned_body_positions(self, p, R, rp, rR, f):
        # Align the reference links to the simulated pelvis XY and relative yaw, retaining reference height.
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_pos = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), self.motion.body_p[f] - rp.unsqueeze(-2))
        return ref_pos, dR

    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0, kinematic_terms: bool = False):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        ``w_contact`` > 0 adds the InstantTrack contact term: a smooth foot-contact indicator (ankle-roll
        origin below 4.5 cm in legacy runs, exact collision gaps in V3) matched to the reference's contact state, plus low horizontal foot speed while
        the reference foot is down. Evaluation keeps ``w_contact = 0``, i.e. the paper's reward."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S[:6]
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        ref_bp, dR = self._aligned_body_positions(p, R, rp, rR, f)
        ref_bR = mm3(dR.unsqueeze(-3), m.body_R[f])
        position_error = ref_bp - bp
        body_pos_sq = position_error.square().sum(-1)
        e_pos = body_pos_sq.mean(-1)
        if c.w_foot_pos and len(self.feet):
            foot_error = position_error[..., self.feet, :]
            z_error = foot_error[..., 2]
            offset = getattr(m, "ref_foot_offset", None)
            if offset is not None:
                z_error = z_error - offset[f]
            foot_sq = foot_error[..., :2].square().sum(-1) + z_error.square()
            e_foot = foot_sq.mean(-1)
            if c.anisotropic_feet:
                xy_sq = foot_error[..., :2].square().sum(-1)
                e_foot = (xy_sq / c.foot_xy_std**2 + z_error.square() / c.foot_z_std**2).mean(-1)
            if c.w_foot_pos > 0 and offset is not None:
                reward_body_pos_sq = body_pos_sq.clone()
                reward_body_pos_sq[..., self.feet] = foot_sq
                e_pos = reward_body_pos_sq.mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        if c.local_velocity:
            e_lv, e_av = velocity_errors(dR, m.body_v[f], m.body_w[f], m.root_v[f], bv, bw, v)
        else:
            e_lv = ((m.body_v[f] - bv) ** 2).sum(-1).mean(-1)
            e_av = ((m.body_w[f] - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        root_track = 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
        body_style = torch.exp(-e_pos / c.body_pos_std**2) + torch.exp(-e_ori / c.body_ori_std**2)
        r_track = (
            body_style
            + torch.exp(-e_lv / c.body_linvel_std**2)
            + torch.exp(-e_av / c.body_angvel_std**2)
            + root_track
            + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        )
        if c.w_foot_pos and len(self.feet):
            exponent = e_foot if c.anisotropic_feet else e_foot / c.foot_pos_std**2
            r_track = r_track + c.w_foot_pos * torch.exp(-exponent)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if (c.exact_soles and (w_contact > 0 or terms)) or (c.sole_stability and kinematic_terms):
            gap, sole_speed = sole_motion(bp[..., self.feet, :], bR[..., self.feet, :, :],
                                          bv[..., self.feet, :], bw[..., self.feet, :], self.sole_spheres, smooth=True)
        if w_contact > 0:
            if c.exact_soles:
                c_sim = torch.sigmoid((.010 - gap) / .004)
                c_ref = m.ref_contact[f]
                slip = sole_speed[..., :2].sum(-1)
            else:
                fz, rz = bp[..., self.feet, 2], m.body_p[f][..., self.feet, 2]
                c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
                rc = getattr(m, "ref_contact", None)
                c_ref = rc[f] if rc is not None else (rz < CONTACT_Z).float()
                slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        detail = None
        if terms:
            detail = {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
            if c.anisotropic_feet and c.w_foot_pos and len(self.feet):
                detail.update(foot_xy_sq=xy_sq.mean(-1), foot_z_sq=z_error.square().mean(-1))
            if c.exact_soles or (c.sole_stability and kinematic_terms):
                detail.update(sole_gap=gap, sole_speed_sq=sole_speed)
            if kinematic_terms:
                detail.update(body_style=body_style * CONTROL_DT, body_p=bp, body_v=bv)
        if m.object_state:
            box_p, box_R, box_v, box_w = S[6:]
            ref_p, ref_R, ref_v, ref_w = m.box_state(f)
            present = m.scene(f)[..., 0].bool()
            e_bp = ((box_p - ref_p) ** 2).sum(-1)
            e_bR = rot_angle_sq(box_R, ref_R)
            e_bv = ((box_v - ref_v) ** 2).sum(-1)
            e_bw = ((box_w - ref_w) ** 2).sum(-1)
            box_track = (
                c.w_box_pos * torch.exp(-e_bp / c.box_pos_std**2)
                + c.w_box_ori * torch.exp(-e_bR / c.box_ori_std**2)
                + c.w_box_linvel * torch.exp(-e_bv / c.box_linvel_std**2)
                + c.w_box_angvel * torch.exp(-e_bw / c.box_angvel_std**2)
            )
            box_reward = box_track * CONTROL_DT
            # Mask the total separately from the logged box term. Reusing the masked term in
            # both outputs triggers a Triton 3.6 layout conversion error with fused rotations.
            r = torch.where(present, r + box_reward, r)
            if terms:
                detail.update(
                    e_key_body_pos=body_pos_sq.index_select(-1, self.term_bodies).amax(-1),
                    box_track=torch.where(present, box_reward, 0.0),
                    e_box_pos=torch.where(present, e_bp, 0.0),
                    e_box_ori=torch.where(present, e_bR, 0.0),
                    e_box_linvel=torch.where(present, e_bv, 0.0),
                    e_box_angvel=torch.where(present, e_bw, 0.0),
                )
        return (r, detail) if terms else r

    def _carry_termination_errors(self, S, f, terms):
        if terms is not None:
            return terms["e_root_pos"], terms["e_key_body_pos"], terms["e_box_pos"], terms["e_box_ori"]
        m = self.motion
        p, R = S[:2]
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(*S[:6])[0]
        ref_bp, _ = self._aligned_body_positions(p, R, rp, rR, f)
        body_pos_sq = (ref_bp - bp).square().sum(-1).index_select(-1, self.term_bodies).amax(-1)
        box_pos_sq = (S[6] - m.box_pos[f]).square().sum(-1)
        return (p - rp).square().sum(-1), body_pos_sq, box_pos_sq, rot_angle_sq(S[7], m.box_rot[f])

    def termination(self, S, f, *, terms=None) -> torch.Tensor:
        c = self.cfg
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        failed = (e_z > c.term_height) | (e_tilt > c.term_tilt)
        if self.motion.object_state:
            root, body, box_pos, box_ori = self._carry_termination_errors(S, f, terms)
            present = self.motion.scene(f)[..., 0].bool()
            box_failed = (box_pos > c.term_box_pos**2) | (box_ori > c.term_box_ori**2)
            failed = failed | (root > c.term_root_pos**2) | (body > c.term_body_pos**2) | (present & box_failed)
        return failed

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04, *, terms=None) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        c = self.cfg
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - c.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - c.term_tilt) / tt))
        if self.motion.object_state:
            root, body, box_pos, box_ori = self._carry_termination_errors(S, f, terms)
            # Scale squared errors by the local slope at each physical threshold.
            root_alive = torch.sigmoid((c.term_root_pos**2 - root) / (2 * c.term_root_pos * tz))
            body_alive = torch.sigmoid((c.term_body_pos**2 - body) / (2 * c.term_body_pos * tz))
            box_pos_alive = torch.sigmoid((c.term_box_pos**2 - box_pos) / (2 * c.term_box_pos * tz))
            box_ori_alive = torch.sigmoid((c.term_box_ori**2 - box_ori) / (2 * c.term_box_ori * tt))
            present = self.motion.scene(f)[..., 0].bool()
            alive = alive * root_alive * body_alive * torch.where(present, box_pos_alive * box_ori_alive, 1.0)
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S[:6]
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.body_p[f] - rp.unsqueeze(-2))
        e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
        e_root = mv3(Ht, rp - p)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
        features = torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi), -1)
        return self.with_box_features(features, S, f)
