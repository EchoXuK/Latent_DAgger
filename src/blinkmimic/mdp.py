"""Analytic MDP heads shared by the simulator and the world model (SuperMimic paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world linear/angular
velocity, joint positions and velocities. The carry task appends the box's (p, R, v, w).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .box_carry import BOX_FEATURE_DIM, CARRY_LEG_BODIES, CARRY_TERMINATION_BODIES, box_features
from .kinematics import Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, safe_yaw_mat, so3_exp, yaw_mat
from .sensing import SensingCfg, obs_noise
from .table_geom import place_geometry, scene_tables
from .teacher_route_a import bounded_hinge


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
    sugar_gait: bool = False
    self_col_weight_h: float = 0.
    self_col_weight_r: float = 0.
    table_pen_weight: float = 0.
    leg_lift_free: float = 0.065
    slip_std: float = 0.22
    w_clear: float = 1.0
    ankle_clearance: float = 0.090  # Equivalent target without collision geometry.
    ankle_ori_free: float = 0.25
    sole_clearance: float = 0.055
    max_sole_clearance: float = 0.180
    w_high_kick: float = 0.35
    local_ref_reward: bool = False
    v4_table_clearance: bool = False
    table_pen_clearance_m: float = .005
    table_pen_ref_cap_m: float = .003
    v4_all_stage_gait: bool = False
    carry_gait_phase_scale: float = .5
    place_table_clearance_m: float | None = None

    def foot_weight(self, present):
        return self.w_foot_pos * ~present if self.sugar_gait else self.w_foot_pos


def movement_gate(velocity_xy, yaw_rate):
    demand = velocity_xy.norm(dim=-1) + .25 * yaw_rate.abs()
    raw = torch.sigmoid((demand - .06) / .02)
    zero = 1. / (1. + math.exp(3.))
    # Explicit zero also covers rounding differences in fused sigmoid kernels.
    return torch.where(demand > 0., ((raw - zero) / (1. - zero)).clamp(0., 1.), 0.)


def gait_terms(cfg, sole_z, velocity_xy, foot_contacts, ref_contact, stage, weight, stop_active=None, *, ref_sole_z=None):
    """Non-positive rates. Each branch applies its own movement gate to clearance."""
    speed_sq = velocity_xy.square().sum(-1)
    support = foot_contacts.detach().clamp(0., 1.)
    slip = weight * (support.square() * (torch.exp(-speed_sq / cfg.slip_std**2) - 1.)).mean(-1)
    active, locomotion = stage < 4, stage == 3
    if stop_active is not None:
        active = active & ~stop_active
        locomotion = locomotion & ~stop_active
    swing = 1. - support
    low_mask = torch.where(locomotion.unsqueeze(-1), swing * (1. - ref_contact), swing)
    low = bounded_hinge((cfg.sole_clearance - sole_z) / .020)
    upper = cfg.max_sole_clearance
    if ref_sole_z is not None:
        upper = (ref_sole_z + .030).clamp_min(upper)
    high = bounded_hinge((sole_z - upper) / .050)
    clear = torch.where(active, -cfg.w_clear * (low_mask * low).mean(-1), 0.)
    high_mask = active if cfg.v4_all_stage_gait else locomotion
    clear = clear + torch.where(high_mask, -cfg.w_high_kick * (swing * high).mean(-1), 0.)
    # Keep phase supervision differentiable, including through the Joint16 marginals.
    phase = -weight * (foot_contacts - ref_contact).square().mean(-1)
    if cfg.v4_all_stage_gait:
        phase_scale = torch.where(locomotion, 1., torch.where(active, cfg.carry_gait_phase_scale, 0.))
        return slip, clear, phase * phase_scale
    return slip, clear, torch.where(locomotion, phase, 0.)


def _lift_error_sq(dz, margin):
    """Reference minus simulated Z. Only upward motion gets a free margin."""
    return torch.relu(dz).square() + torch.relu(-dz - margin).square()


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
        tracked = [kin.body_names[index] for index in kin.tracked_idx]
        self.torso_idx = tracked.index("torso_link") if "torso_link" in tracked else 0
        if motion.object_state:
            # Real carry libraries bind these to their FK order. Export stubs need neither model.
            self.self_col_model = getattr(motion, "self_col_model", None)
            self.table_sampler = getattr(motion, "table_sampler", None)
            self.obs_dim += BOX_FEATURE_DIM
            self.critic_extra += BOX_FEATURE_DIM
            self.obs_noise = torch.cat((self.obs_noise, self.obs_noise.new_zeros(BOX_FEATURE_DIM)))
            self.obs_scale = torch.cat((self.obs_scale, self.obs_scale.new_ones(BOX_FEATURE_DIM)))
            self.term_bodies = torch.tensor([tracked.index(name) for name in CARRY_TERMINATION_BODIES], device=dev)
            # Offline evaluators can switch termination per checkpoint with fixed reward weights.
            self.sugar_termination = cfg.sugar_gait
            self.leg_mask = torch.tensor([name in CARRY_LEG_BODIES for name in tracked], device=dev)
            self.term_legs = self.leg_mask[self.term_bodies]
            self.palm_term_mask = torch.tensor(
                [name in ("left_palm_link", "right_palm_link") for name in CARRY_TERMINATION_BODIES], device=dev)
        # InstantTrack contact reward (training only): tracked-body indices of the feet, set by the trainer
        self.feet: list[int] = []
        self.sole_offsets = self.sole_radii = self.ref_sole_z = None

    def set_sole_spheres(self, offsets: torch.Tensor, radii: torch.Tensor) -> None:
        if offsets.shape != (2, 4, 3) or radii.shape != (2, 4):
            raise ValueError(f"Expected (2, 4, 3) and (2, 4) sole spheres, got {offsets.shape}, {radii.shape}")
        self.sole_offsets = offsets.detach().to(device=self.obs_scale.device, dtype=torch.float32)
        self.sole_radii = radii.detach().to(device=self.obs_scale.device, dtype=torch.float32)
        # The reference is immutable. Cache its per-foot floor-relative height before capture.
        if len(self.feet):
            self.ref_sole_z = self.foot_sole_z(self.motion.body_p, self.motion.body_R).detach()

    def foot_sole_z(self, bp: torch.Tensor, bR: torch.Tensor) -> torch.Tensor:
        """Smooth lowest sphere bottom per foot, unbiased when the sole is level."""
        ankle_z = bp[..., self.feet, 2]
        if self.sole_offsets is None:
            return ankle_z - (self.cfg.ankle_clearance - self.cfg.sole_clearance)
        rot_z = bR[..., self.feet, 2, :].unsqueeze(-2)
        sphere_z = ankle_z.unsqueeze(-1) + (rot_z * self.sole_offsets).sum(-1) - self.sole_radii
        tau = .003
        return -tau * (torch.logsumexp(-sphere_z / tau, dim=-1) - math.log(4.))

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
        """Per-frame positive tracking cap, shared by reset sampling and both P2 branches."""
        c = self.cfg
        if not self.motion.object_state:
            return MAX_STEP_REWARD + (c.w_foot_pos * CONTROL_DT if len(self.feet) else 0.)
        present = self.motion.scene(f)[..., 0].bool()
        foot_weight = c.foot_weight(present) if len(self.feet) else 0.
        box_weight = c.w_box_pos + c.w_box_ori + c.w_box_linvel + c.w_box_angvel
        return MAX_STEP_REWARD + CONTROL_DT * foot_weight + CONTROL_DT * box_weight * present

    def key_body_error(self, error, f):
        """Maximum squared error with stride freedom in 02/04 and palm swing in 04."""
        key = error.index_select(-2, self.term_bodies)
        if not getattr(self, "sugar_termination", self.cfg.sugar_gait):
            return key.square().sum(-1).amax(-1)
        stage = self.motion.clip_stage[self.motion.clip_id[f]]
        stride = ((stage == 1) | (stage == 3)).unsqueeze(-1) & self.term_legs
        xy = torch.where(stride, 0., key[..., :2].square().sum(-1))
        dz = key[..., 2]
        error_sq = xy + torch.where(stride, _lift_error_sq(dz, self.cfg.leg_lift_free), dz.square())
        free_palm = (stage == 3).unsqueeze(-1) & self.palm_term_mask
        return torch.where(free_palm, error_sq * (4. / 9.), error_sq).amax(-1)

    def _aligned_body_positions(self, p, R, rp, rR, f):
        # Align the reference links to the simulated pelvis XY and relative yaw, retaining reference height.
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_pos = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), self.motion.body_p[f] - rp.unsqueeze(-2))
        return ref_pos, dR

    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0, kinematic_terms: bool = False,
               *, foot_contacts: torch.Tensor | None = None, stop_active=None):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        Joint16 training supplies destination foot contacts. Legacy imagination uses InstantTrack.
        Offline tracking evaluation leaves both inputs at their defaults."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S[:6]
        collisions = m.object_state and (c.self_col_weight_h > 0 or c.self_col_weight_r > 0 or c.table_pen_weight > 0)
        if collisions:
            pos, rot, vel, omega = self.kin.forward(p, R, v, w, q, qd, all_bodies=True)
            idx = self.kin.tracked_idx
            bp, bR = pos[..., idx, :], rot[..., idx, :, :]
            bv, bw = vel[..., idx, :], omega[..., idx, :]
        else:
            bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        ref_bp, dR = self._aligned_body_positions(p, R, rp, rR, f)
        ref_bR = mm3(dR.unsqueeze(-3), m.body_R[f])
        position_error = ref_bp - bp
        train_gait = c.sugar_gait and w_contact > 0
        if train_gait and foot_contacts is None:
            raise ValueError("Joint16 gait rewards require destination foot contacts")
        if c.sugar_gait:
            stage = m.clip_stage[m.clip_id[f]]
            present = m.scene(f)[..., 0].bool()
            dz = position_error[..., 2]  # reference minus simulated height
            # Keep the original SUGAR tracking score when contact rewards are disabled.
            free_stage = stage < (4 if train_gait else 3)
            if train_gait and stop_active is not None:
                free_stage = free_stage & ~stop_active
            leg_z = _lift_error_sq(dz, c.leg_lift_free if train_gait else .055)
            free = free_stage.unsqueeze(-1) & self.leg_mask
            body_pos_sq = position_error[..., :2].square().sum(-1) + torch.where(free, leg_z, dz.square())
        else:
            body_pos_sq = position_error.square().sum(-1)
        foot_weight = c.w_foot_pos
        if c.w_foot_pos and len(self.feet):
            foot_error = position_error[..., self.feet, :]
            z_error = foot_error[..., 2]
            offset = getattr(m, "ref_foot_offset", None)
            if offset is not None:
                z_error = z_error - offset[f]
            foot_z_sq = z_error.square()
            if train_gait:
                # Apply the same margin after floor calibration for both tracking terms.
                foot_z_sq = torch.where(free_stage.unsqueeze(-1), _lift_error_sq(z_error, c.leg_lift_free), foot_z_sq)
            foot_sq = foot_error[..., :2].square().sum(-1) + foot_z_sq
            e_foot = foot_sq.mean(-1)
            if c.sugar_gait:
                foot_weight = c.foot_weight(present)
            if c.w_foot_pos > 0 and offset is not None:
                # The calibrated floor belongs to the unboxed foot target only.
                calibrated = torch.where(present[..., None], body_pos_sq[..., self.feet], foot_sq) if c.sugar_gait else foot_sq
                body_pos_sq = body_pos_sq.clone()
                body_pos_sq[..., self.feet] = calibrated
        e_pos = body_pos_sq.mean(-1)
        ori_sq = rot_angle_sq(ref_bR, bR)
        if train_gait and c.ankle_ori_free > 0 and len(self.feet):
            swing = (1. - foot_contacts.detach().clamp(0., 1.)) * free_stage.unsqueeze(-1)
            ankle_sq = ori_sq[..., self.feet]
            relaxed = torch.relu(torch.sqrt(ankle_sq + 1e-8) - c.ankle_ori_free).square()
            ori_sq = ori_sq.clone()
            ori_sq[..., self.feet] = torch.lerp(ankle_sq, relaxed, swing.to(ori_sq.dtype))
        e_ori = ori_sq.mean(-1)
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
            r_track = r_track + foot_weight * torch.exp(-e_foot / c.foot_pos_std**2)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if train_gait:
            ref_sole_z = self.ref_sole_z[f] if self.ref_sole_z is not None else self.foot_sole_z(m.body_p[f], m.body_R[f])
            slip, clear, phase = gait_terms(c, self.foot_sole_z(bp, bR), bv[..., self.feet, :2],
                                            foot_contacts, m.ref_contact[f], stage, w_contact, stop_active,
                                            ref_sole_z=ref_sole_z)
            move = movement_gate(m.root_v[f][..., :2], m.root_w[f][..., 2])
            r = r + (slip + phase + move * clear) * CONTROL_DT
        elif w_contact > 0:
            fz, rz = bp[..., self.feet, 2], m.body_p[f][..., self.feet, 2]
            c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
            rc = getattr(m, "ref_contact", None)  # MotionLib.set_ref_contact (--ref_contact_fix), else the fixed 4.5 cm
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
            if kinematic_terms:
                detail.update(body_style=body_style * CONTROL_DT, body_p=bp, body_v=bv,
                              torso_R=bR[..., self.torso_idx, :, :], q=q)
                if c.local_ref_reward:
                    # Body style and foot positions already use pelvis XY and relative yaw.
                    local_dR = safe_yaw_mat(mm3(R, rR.transpose(-1, -2)))
                    e_lv_l = (mv3(local_dR.unsqueeze(-3), m.body_v[f]) - bv).square().sum(-1).mean(-1)
                    e_av_l = (mv3(local_dR.unsqueeze(-3), m.body_w[f]) - bw).square().sum(-1).mean(-1)
                    e_rp_l = (rp[..., 2] - p[..., 2]).square()
                    e_ro_l = rot_angle_sq(mm3(local_dR, rR), R)
                    local_track = (
                        body_style
                        + torch.exp(-e_lv_l / c.body_linvel_std**2)
                        + torch.exp(-e_av_l / c.body_angvel_std**2)
                        + .5 * torch.exp(-e_rp_l / c.root_pos_std**2)
                        + .5 * torch.exp(-e_ro_l / c.root_ori_std**2)
                    )
                    if c.w_foot_pos and len(self.feet):
                        local_track = local_track + foot_weight * torch.exp(-e_foot / c.foot_pos_std**2)
                    detail["local_track"] = local_track * CONTROL_DT
                if train_gait:
                    detail.update(gait_slip=slip, gait_clear=clear, gait_phase=phase)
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
                    e_key_body_pos=self.key_body_error(position_error, f),
                    box_track=torch.where(present, box_reward, 0.0),
                    e_box_pos=torch.where(present, e_bp, 0.0),
                    e_box_ori=torch.where(present, e_bR, 0.0),
                    e_box_linvel=torch.where(present, e_bv, 0.0),
                    e_box_angvel=torch.where(present, e_bw, 0.0),
                )
                if kinematic_terms and c.local_ref_reward:
                    anchor_l = torch.cat((p[..., :2], rp[..., 2:3]), -1)
                    ref_bp_l = anchor_l + mv3(local_dR, ref_p - rp)
                    e_bp_l = (box_p - ref_bp_l).square().sum(-1)
                    e_bR_l = rot_angle_sq(box_R, mm3(local_dR, ref_R))
                    e_bv_l = (box_v - mv3(local_dR, ref_v)).square().sum(-1)
                    e_bw_l = (box_w - mv3(local_dR, ref_w)).square().sum(-1)
                    local_box_track = (
                        c.w_box_pos * torch.exp(-e_bp_l / c.box_pos_std**2)
                        + c.w_box_ori * torch.exp(-e_bR_l / c.box_ori_std**2)
                        + c.w_box_linvel * torch.exp(-e_bv_l / c.box_linvel_std**2)
                        + c.w_box_angvel * torch.exp(-e_bw_l / c.box_angvel_std**2)
                    )
                    detail["local_box_track"] = torch.where(present, local_box_track * CONTROL_DT, 0.)
            if collisions:
                if c.self_col_weight_h > 0 or c.self_col_weight_r > 0:
                    hard, soft = self.self_col_model.costs(pos, rot, m.ref_self_pen[f])
                else:
                    hard = soft = torch.zeros_like(r)
                if c.table_pen_weight > 0:
                    meta = m.table_meta[m.clip_id[f]]
                    if c.v4_table_clearance:
                        depth = self.table_sampler.signed_penetration(pos, rot, meta)
                        clearance = c.table_pen_clearance_m
                        if c.place_table_clearance_m is not None:
                            is_place = m.clip_stage[m.clip_id[f]] == 2
                            clearance = torch.where(is_place, float(c.place_table_clearance_m), float(clearance))
                        excess = (depth + clearance - m.ref_table_pen[f].clamp_max(c.table_pen_ref_cap_m)).relu()
                        table = torch.where(present & meta.active.any(-1), (excess / .03).clamp_max(2.5).square(), 0.)
                    else:
                        depth = self.table_sampler.penetration(pos, rot, meta)
                        excess = (depth - m.ref_table_pen[f].clamp_min(.010)).relu()
                        table = torch.where(present & meta.active.any(-1), (excess / .05).clamp_max(2.).square(), 0.)
                else:
                    table = torch.zeros_like(r)
                r = r - (c.self_col_weight_h * hard + c.self_col_weight_r * soft + c.table_pen_weight * table) * CONTROL_DT
                if terms:
                    detail.update(self_col_h_cost=hard, self_col_r_cost=soft, table_pen_cost=table)
        return (r, detail) if terms else r

    def _carry_termination_errors(self, S, f, terms):
        if terms is not None:
            return terms["e_root_pos"], terms["e_key_body_pos"], terms["e_box_pos"], terms["e_box_ori"]
        m = self.motion
        p, R = S[:2]
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(*S[:6])[0]
        ref_bp, _ = self._aligned_body_positions(p, R, rp, rR, f)
        body_pos_sq = self.key_body_error(ref_bp - bp, f)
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

    @property
    def student_critic_dim(self) -> int:
        geometry = BOX_FEATURE_DIM + 8 if self.motion.object_state else 0
        return inv_dim(self.num_j) + self.xi_dim + geometry + 4 + 3 + 5

    def student_critic_features(self, S, f, xi, contacts, *, stop_active=None, vel_active=None,
                                ramp_active=None) -> torch.Tensor:
        """Local state and current context only. Commands are normalized separately by Critic."""
        m = self.motion
        parts = [invariant_features(S), xi]
        if m.object_state:
            scene = m.scene(f)
            present = scene[..., 0].bool()
            parts.append(box_features(S, scene))  # masks all 24 payload channels when absent
            meta = m.table_meta[m.clip_id[f]] if hasattr(m, "table_meta") else scene_tables(scene)
            _, place_half_xy, place_top, place_floor = place_geometry(S[6], scene, meta)
            use_pickup = meta.active[..., 0] & ~meta.active[..., 1]
            center = torch.where(use_pickup[..., None], meta.center[..., 0, :], meta.center[..., 1, :])
            half_xy = torch.where(use_pickup[..., None], meta.slab_half[..., 0, :2], place_half_xy)
            top = torch.where(use_pickup, meta.top[..., 0], place_top)
            floor = torch.where(use_pickup, torch.zeros_like(place_floor), place_floor)
            # place_geometry returns table-axis deltas. Start in world axes for the robot heading.
            delta = S[6] - center
            local = mv3(safe_yaw_mat(S[1]).transpose(-1, -2), delta)
            bottom = S[6][..., 2] - (S[7][..., 2, :].abs() * scene[..., 1:4]).sum(-1)
            support = torch.where(floor, 0., top)
            table = torch.stack((meta.active.any(-1).to(top.dtype), floor.to(top.dtype),
                                 local[..., 0], local[..., 1], half_xy[..., 0], half_xy[..., 1],
                                 top, bottom - support), -1)
            parts.append(torch.where(present[..., None], table, 0.))
        zero = xi.new_zeros(xi.shape[:-1])
        flags = torch.stack([zero if x is None else x.to(xi.dtype)
                             for x in (stop_active, vel_active, ramp_active)], -1)
        if hasattr(m, "clip_stage"):
            # Fixed classes avoid the scalar range checks in eager one_hot.
            index = m.clip_stage[m.clip_id[f]].long().clamp(0, 4)
            stage = (index[..., None] == torch.arange(5, device=index.device)).to(xi.dtype)
        else:
            stage = xi.new_zeros((*xi.shape[:-1], 5))
        return torch.cat((*parts, contacts.to(xi.dtype), flags, stage), -1)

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
