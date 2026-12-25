"""Simulator domain randomization and the layout of the sim context xi.

The world model and critic see persistent physical parameters in xi. The policy observes
their effects. Timing jitter and external disturbances stay outside xi. The defaults are the paper's G1 setup: friction once per env, joint (encoder)
offsets per episode, and a CoM offset of ``RobotSpec.com_body`` once per env. A robot can switch on
more terms in ``RobotSpec.dr``. Deployment uses batched tensor writes to the expanded model.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mujoco
import torch
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from .robot import RobotSpec


@dataclass(frozen=True)
class DomainRandCfg:
    friction_range: tuple[float, float] = (0.3, 1.2)
    """Contact friction, sampled once per env."""
    friction_geoms: str | None = None
    """Regex of the robot geoms that get it (None: every robot geom). Robot geoms win over the
    ground either by MuJoCo's max-of-pair rule (ground at the bottom of the range) or by priority."""
    joint_offset: dict[str, float] = field(default_factory=lambda: {".*": 0.01})
    """Joint regex -> half-range (rad) of the encoder offset, per episode: the policy reads q + bias and
    the PD target moves by -bias, as on a robot whose encoder zero is off."""
    com_mass_range: tuple[float, float] | None = None
    """None: ``com_body`` CoM offset once per env. Otherwise ``com_body`` is randomized per episode by
    pseudo-inertia: mass scale in this range and CoM shift in ``RobotSpec.com_range``."""
    link_mass_range: tuple[float, float] | None = None
    """Per-link mass scale (inertia scaled with it, pseudo-inertia), per episode."""
    link_mass_exclude: tuple[str, ...] = ()
    """Bodies kept out of the link-mass term (``com_body`` always is)."""
    solref_geoms: str | None = None
    solref_timeconst: tuple[float, float] = (0.02, 0.02)
    solref_dampratio: tuple[float, float] = (1.0, 1.0)
    """Contact solref of ``solref_geoms`` (shared across them), per episode."""
    pd_gain_scale: tuple[tuple[tuple[int, ...], tuple[float, float], tuple[float, float]], ...] = ()
    """(actuator ids, kp scale range, kd scale range), per joint and episode."""
    armature_range: tuple[float, float] | None = None
    damping_range: tuple[float, float] | None = None
    """Per-joint scale of the rotor armature / passive joint damping, per episode."""
    push_interval_s: tuple[float, float] | None = None
    push_velocity: tuple[float, ...] = (0.0,) * 6
    """Root velocity kick (x, y, z, roll, pitch, yaw half-ranges) every push_interval_s."""
    reset_pos: tuple[float, float, float] = (0.05, 0.05, 0.01)
    reset_rot: tuple[float, float, float] = (0.1, 0.1, 0.2)
    reset_lin_vel: tuple[float, float, float] = (0.5, 0.5, 0.2)
    reset_ang_vel: tuple[float, float, float] = (0.52, 0.52, 0.78)
    reset_joint_pos: float = 0.1
    reset_joint_vel: float = 0.0
    """Half-ranges of the offsets from the reference state at episode start."""
    effort_scale_range: tuple[float, float] | None = None
    box_mass_range: tuple[float, float] | None = None
    box_friction_range: tuple[float, float] | None = None
    table_friction_range: tuple[float, float] | None = None
    box_com_frac: float = 0.
    action_delay_substeps: int = 0
    force_interval_s: tuple[float, float] | None = None
    force_duration_s: tuple[float, float] = (.3, .7)
    torso_force_n: float = 0.
    box_force_n: float = 0.
    sensor_imu_tilt: float = 0.
    sensor_gyro_bias: float = 0.
    sensor_obs_delay_prob: float = 0.
    sensor_drop_prob: float = 0.
    depth_delay_max_steps: int = 0
    depth_hold_prob: float = 0.
    # Visual-only perturbations stay outside the dynamics context xi.
    clutter_count: int = 0
    cam_pos_jitter_m: float = 0.
    cam_rot_jitter_deg: float = 0.
    depth_bg_clutter_prob: float = 0.


def _match(patterns: dict[str, float], names, default: float = 0.0) -> list[float]:
    out = []
    for n in names:
        val = default
        for pat, v in patterns.items():
            if re.fullmatch(pat, n):
                val = v
        out.append(val)
    return out


class XiLayout:
    """Slices of xi and its normalization (center, half-range) for the networks."""

    def __init__(self, robot: RobotSpec, device: str):
        c, s = robot.dr, robot.sensing
        J = robot.num_joints
        self.slices: dict[str, slice] = {}
        centers, scales = [], []

        def add(name: str, center: list[float], scale: list[float]):
            n = sum(sl.stop - sl.start for sl in self.slices.values())
            self.slices[name] = slice(n, n + len(center))
            centers.extend(center), scales.extend(scale)

        lo, hi = c.friction_range
        add("friction", [(lo + hi) / 2], [(hi - lo) / 2])
        add("joint_offset", [0.0] * J, [max(h, 1e-6) for h in _match(c.joint_offset, robot.joint_names)])
        add("com", [0.0] * 3, [0.05] * 3)  # fixed scale (the paper setup's normalization)
        if c.com_mass_range is not None:
            add("com_mass", [sum(c.com_mass_range) / 2], [(c.com_mass_range[1] - c.com_mass_range[0]) / 2])
        self.link_bodies: list[str] = []
        if c.link_mass_range is not None:
            m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
            excl = (robot.com_body, *c.link_mass_exclude)
            self.link_bodies = [m.body(b).name for b in range(1, m.nbody)
                                if m.body_mass[b] > 0 and not any(re.fullmatch(p, m.body(b).name) for p in excl)]  # fmt: skip
            add("link_mass", [sum(c.link_mass_range) / 2] * len(self.link_bodies),
                [(c.link_mass_range[1] - c.link_mass_range[0]) / 2] * len(self.link_bodies))  # fmt: skip
        if c.solref_geoms is not None:
            add("solref", [sum(c.solref_timeconst) / 2, sum(c.solref_dampratio) / 2],
                [max((c.solref_timeconst[1] - c.solref_timeconst[0]) / 2, 1e-6),
                 max((c.solref_dampratio[1] - c.solref_dampratio[0]) / 2, 1e-6)])  # fmt: skip
        if c.pd_gain_scale:
            add("kp", [1.0] * J, [0.2] * J)
            add("kd", [1.0] * J, [0.5] * J)
        if c.armature_range is not None:
            add("armature", [sum(c.armature_range) / 2] * J, [(c.armature_range[1] - c.armature_range[0]) / 2] * J)
        if c.damping_range is not None:
            add("damping", [sum(c.damping_range) / 2] * J, [(c.damping_range[1] - c.damping_range[0]) / 2] * J)
        for key, bounds, width in (("effort_scale", c.effort_scale_range, J), ("box_mass", c.box_mass_range, 1),
                                   ("box_friction", c.box_friction_range, 1), ("table_friction", c.table_friction_range, 1)):
            if bounds is not None:
                lo, hi = bounds
                add(key, [(lo + hi) / 2] * width, [max((hi - lo) / 2, 1e-6)] * width)
        if c.box_com_frac:
            add("box_com", [0.] * 3, [c.box_com_frac] * 3)
        if c.action_delay_substeps:
            half = c.action_delay_substeps / 2
            add("action_lag", [half], [max(half, 1.)])
        if s.imu is None and c.sensor_imu_tilt:
            add("imu_tilt", [0.] * 2, [c.sensor_imu_tilt] * 2)
        if s.imu is None and c.sensor_gyro_bias:
            add("gyro_bias", [0.] * 3, [c.sensor_gyro_bias] * 3)
        if s.imu is not None:
            add("imu_tilt", [0.0, 0.0], [max(s.imu.tilt, 1e-6)] * 2)
            add("gyro_bias", [0.0] * 3, [max(s.imu.gyro_bias, 1e-6)] * 3)
        if s.joint_vel_filter is not None:
            lo, hi = s.joint_vel_filter.tau_scale_range
            add("qd_tau_scale", [(lo + hi) / 2], [max((hi - lo) / 2, 1e-6)])
        self.dim = len(centers)
        self.center = torch.tensor(centers, device=device)
        self.scale = torch.tensor(scales, device=device)

    def normalize(self, xi: torch.Tensor) -> torch.Tensor:
        return (xi - self.center) / self.scale

    def get(self, xi: torch.Tensor, name: str) -> torch.Tensor:
        return xi[..., self.slices[name]]


class DomainRandomizer:
    """Samples and applies the per-env simulator parameters of ``robot.dr`` and writes them into xi.

    ``env`` is the :class:`blinkmimic.env.TrackingSim` (it carries ``scene``, ``sim``, ``num_envs`` and
    ``device``, which mjlab's ``dr`` functions use).
    """

    def __init__(self, robot: RobotSpec, layout: XiLayout, env, eval_mode: bool):
        self.cfg, self.spec, self.layout, self.env = robot.dr, robot, layout, env
        self.eval_mode = eval_mode
        c, sim, ent = self.cfg, env.sim, env.robot
        dev = env.device
        self.J = robot.num_joints
        self.com_body_id = int(ent.indexing.body_ids[ent.find_bodies(robot.com_body)[0][0]])
        self.joint_offset_half = torch.tensor(_match(c.joint_offset, robot.joint_names), device=dev)
        geom_names = ent.geom_names
        self.friction_geoms = (ent.indexing.geom_ids if c.friction_geoms is None else
                               ent.indexing.geom_ids[[i for i, n in enumerate(geom_names) if re.fullmatch(c.friction_geoms, n)]])  # fmt: skip
        self.ground_geoms = torch.nonzero(torch.as_tensor(sim.mj_model.geom_bodyid == 0, device=dev)).flatten()
        if c.solref_geoms is not None:
            model = sim.mj_model
            ids = [g for g in ent.indexing.geom_ids.tolist() if model.geom_contype[g] and
                   any(re.fullmatch(c.solref_geoms, name.split("/")[-1])
                       for name in (model.geom(g).name, model.body(model.geom_bodyid[g]).name))]
            if not ids:
                raise ValueError(f"No collision geoms matched solref_geoms={c.solref_geoms!r}")
            self.solref_geoms = torch.tensor(ids, device=dev)
        self.dof_ids = ent.indexing.joint_v_adr

        # Carry G1 uses built-in position actuators. Batch its joint-ordered
        # gains and inertial parameters, retaining mjlab terms for other rigs.
        self.batched_physics = env.object_state and any((
            c.com_mass_range, c.link_mass_range, c.armature_range, c.damping_range, c.pd_gain_scale,
        ))
        self.builtin_pd = (self.batched_physics and len(c.pd_gain_scale) == 1
                           and c.pd_gain_scale[0][0] == tuple(range(self.J)))
        # mjlab dr terms used per episode, with their resolved entity configs
        self._terms: list[tuple] = []
        if c.com_mass_range is not None and not self.batched_physics:
            (t1, t2, t3) = robot.com_range
            cfg = SceneEntityCfg("robot", body_names=(robot.com_body,))
            alpha = (math.log(c.com_mass_range[0]) / 2, math.log(c.com_mass_range[1]) / 2)
            self._terms.append((dr.pseudo_inertia, cfg, dict(alpha_range=alpha, t1_range=t1, t2_range=t2, t3_range=t3)))
        if c.link_mass_range is not None and not self.batched_physics:
            cfg = SceneEntityCfg("robot", body_names=tuple(f"^{re.escape(b)}$" for b in layout.link_bodies))
            alpha = (math.log(c.link_mass_range[0]) / 2, math.log(c.link_mass_range[1]) / 2)
            self._terms.append((dr.pseudo_inertia, cfg, dict(alpha_range=alpha)))
        if c.link_mass_range is not None:
            self.link_body_ids = ent.indexing.body_ids[[ent.body_names.index(b) for b in layout.link_bodies]]
        if c.effort_scale_range is not None or self.builtin_pd:
            model = sim.mj_model
            self.ctrl_ids = torch.cat([act.global_ctrl_ids for act in ent.actuators])
            joints = model.actuator_trnid[self.ctrl_ids.tolist(), 0]
            if [model.joint(j).name.split("/")[-1] for j in joints] != list(robot.joint_names):
                raise ValueError("joint scaling requires one actuator per joint in action order")
        for act_ids, kp, kd in (() if self.builtin_pd else c.pd_gain_scale):
            cfg = SceneEntityCfg("robot", actuator_ids=list(act_ids))
            self._terms.append((dr.pd_gains, cfg, dict(kp_range=kp, kd_range=kd, operation="scale")))
        if c.armature_range is not None and not self.batched_physics:
            cfg = SceneEntityCfg("robot", joint_names=(".*",))
            self._terms.append((dr.joint_armature, cfg, dict(ranges=c.armature_range, operation="scale", shared_random=False)))
        if c.damping_range is not None and not self.batched_physics:
            cfg = SceneEntityCfg("robot", joint_names=(".*",))
            self._terms.append((dr.joint_damping, cfg, dict(ranges=c.damping_range, operation="scale", shared_random=False)))
        fields = {"geom_friction"}
        if self.builtin_pd:
            fields.update(dr.pd_gains.model_fields)
        if c.effort_scale_range is not None:
            fields.add("actuator_forcerange")
        if self.batched_physics:
            if c.armature_range:
                fields.update(dr.joint_armature.model_fields)
            if c.damping_range:
                fields.update(dr.joint_damping.model_fields)
        mass_dr = any((c.box_mass_range, c.box_com_frac, c.com_mass_range, c.link_mass_range))
        if mass_dr:
            fields.update(dr.pseudo_inertia.model_fields)
        if c.com_mass_range is None and not eval_mode:
            fields.add("body_ipos")
        if c.solref_geoms is not None:
            fields.add("geom_solref")
        for func, cfg, _ in self._terms:
            cfg.resolve(env.scene)
            fields.update(func.model_fields)
        self.recompute = max((func.recompute for func, _, _ in self._terms), default=RecomputeLevel.none)
        if mass_dr:
            self.recompute = RecomputeLevel.set_const
        elif self.batched_physics and c.armature_range:
            self.recompute = max(self.recompute, RecomputeLevel.set_const_0)
        sim.expand_model_fields(tuple(sorted(fields)))

    # ------------------------------------------------------------------ once per env
    def startup(self, xi: torch.Tensor):
        c, sim, N, dev = self.cfg, self.env.sim, self.env.num_envs, self.env.device
        xi[:, self.layout.slices["friction"]] = 1.0 if self.eval_mode else torch.empty(N, 1, device=dev).uniform_(*c.friction_range)
        # ground (world body): lowest friction of the range, since MuJoCo takes the max of a pair
        sim.model.geom_friction[:, self.ground_geoms, 0] = c.friction_range[0] if not self.eval_mode else 1.0
        sim.model.geom_friction[:, self.friction_geoms, 0] = xi[:, self.layout.slices["friction"]]
        if c.com_mass_range is None and not self.eval_mode:
            com = torch.stack([torch.empty(N, device=dev).uniform_(lo, hi) for lo, hi in self.spec.com_range], -1)
            xi[:, self.layout.slices["com"]] = com
            default_com = sim.get_default_field("body_ipos")[self.com_body_id]
            sim.model.body_ipos[:, self.com_body_id] = default_com + com
        if "com_mass" in self.layout.slices:
            xi[:, self.layout.slices["com_mass"]] = 1.0
        if "box_mass" in self.layout.slices:
            from .box_carry import BOX_MASS
            xi[:, self.layout.slices["box_mass"]] = BOX_MASS
        for name in ("box_com", "action_lag", "imu_tilt", "gyro_bias"):
            if name in self.layout.slices:
                xi[:, self.layout.slices[name]] = 0.
        for name in ("link_mass", "kp", "kd", "armature", "damping", "effort_scale", "box_friction", "table_friction"):
            if name in self.layout.slices:
                xi[:, self.layout.slices[name]] = 1.0
        if "solref" in self.layout.slices:
            xi[:, self.layout.slices["solref"]] = sim.get_default_field("geom_solref")[self.solref_geoms[:1]]
        if "qd_tau_scale" in self.layout.slices:
            xi[:, self.layout.slices["qd_tau_scale"]] = 1.0

    # ------------------------------------------------------------------ per episode
    def reset_masked(self, xi: torch.Tensor, mask: torch.Tensor):
        """reset() of the worlds where mask is true (joint offsets only; TrackingSim.reset_masked checks the config)."""
        if self.eval_mode:
            return
        sl = self.layout.slices["joint_offset"]
        new = (2 * torch.rand(xi.shape[0], self.J, device=xi.device) - 1) * self.joint_offset_half
        xi[:, sl] = torch.where(mask.unsqueeze(-1), new, xi[:, sl])

    def reset(self, xi: torch.Tensor, env_ids: torch.Tensor):
        if self.eval_mode:
            return
        c, sim, env, L = self.cfg, self.env.sim, self.env, self.layout
        n, dev = len(env_ids), env.device
        xi[env_ids, L.slices["joint_offset"]] = (2 * torch.rand(n, self.J, device=dev) - 1) * self.joint_offset_half
        if c.solref_geoms is not None:
            tc = torch.empty(n, 1, device=dev).uniform_(*c.solref_timeconst)
            dr_ = torch.empty(n, 1, device=dev).uniform_(*c.solref_dampratio)
            sim.model.geom_solref[env_ids[:, None], self.solref_geoms, 0] = tc
            sim.model.geom_solref[env_ids[:, None], self.solref_geoms, 1] = dr_
            xi[env_ids, L.slices["solref"]] = torch.cat((tc, dr_), -1)
        if self.batched_physics:
            # For density scaling + translation, inertia about the CoM scales
            # linearly and its axes do not change. Avoid the generic eigensolver
            # and its tensor-to-host validity check during deployment resets.
            for key, bounds in (("com_mass", c.com_mass_range), ("link_mass", c.link_mass_range)):
                if bounds is None:
                    continue
                if key == "com_mass":
                    rows, ids = env_ids, self.com_body_id
                    offset = torch.stack([torch.empty(n, device=dev).uniform_(lo, hi)
                                          for lo, hi in self.spec.com_range], -1)
                    sim.model.body_ipos[rows, ids] = sim.get_default_field("body_ipos")[ids] + offset
                else:
                    rows, ids = env_ids[:, None], self.link_body_ids
                factor = torch.empty_like(sim.model.body_mass[rows, ids]).uniform_(*bounds)
                sim.model.body_mass[rows, ids] = sim.get_default_field("body_mass")[ids] * factor
                sim.model.body_inertia[rows, ids] = sim.get_default_field("body_inertia")[ids] * factor[..., None]
            for field, bounds in (("dof_armature", c.armature_range), ("dof_damping", c.damping_range)):
                if bounds is not None:
                    scale = torch.empty(n, self.J, device=dev).uniform_(*bounds)
                    getattr(sim.model, field)[env_ids[:, None], self.dof_ids] = sim.get_default_field(field)[self.dof_ids] * scale
        for func, cfg, params in self._terms:
            func(env, env_ids, asset_cfg=cfg, **params)
        if c.effort_scale_range is not None:
            scale = torch.empty(n, self.J, device=dev).uniform_(*c.effort_scale_range)
            limits = sim.get_default_field("actuator_forcerange")[self.ctrl_ids]
            sim.model.actuator_forcerange[env_ids[:, None], self.ctrl_ids] = limits * scale[..., None]
            xi[env_ids, L.slices["effort_scale"]] = scale
        if c.action_delay_substeps:
            lag = torch.randint(c.action_delay_substeps + 1, (n,), device=dev)
            env.action_lag[env_ids] = lag
            xi[env_ids, L.slices["action_lag"]] = lag.float()[:, None]
        if self.spec.sensing.imu is None:
            for name, half, width in (("imu_tilt", c.sensor_imu_tilt, 2), ("gyro_bias", c.sensor_gyro_bias, 3)):
                if half:
                    xi[env_ids, L.slices[name]] = torch.empty(n, width, device=dev).uniform_(-half, half)
        # read the applied values back into xi
        if c.com_mass_range is not None:
            b = self.com_body_id
            xi[env_ids, L.slices["com_mass"]] = (sim.model.body_mass[env_ids, b] / sim.get_default_field("body_mass")[b]).unsqueeze(-1)
            xi[env_ids, L.slices["com"]] = sim.model.body_ipos[env_ids, b] - sim.get_default_field("body_ipos")[b]
        if c.link_mass_range is not None:
            b = self.link_body_ids
            xi[env_ids, L.slices["link_mass"]] = sim.model.body_mass[env_ids[:, None], b] / sim.get_default_field("body_mass")[b]
        if self.builtin_pd:
            _, p_range, d_range = c.pd_gain_scale[0]
            kp = torch.empty(n, self.J, device=dev).uniform_(*p_range)
            kd = torch.empty_like(kp).uniform_(*d_range)
            rows, ids = env_ids[:, None], self.ctrl_ids
            sim.model.actuator_gainprm[rows, ids, 0] = sim.get_default_field("actuator_gainprm")[ids, 0] * kp
            bias = sim.get_default_field("actuator_biasprm")
            sim.model.actuator_biasprm[rows, ids, 1] = bias[ids, 1] * kp
            sim.model.actuator_biasprm[rows, ids, 2] = bias[ids, 2] * kd
            xi[env_ids, L.slices["kp"]], xi[env_ids, L.slices["kd"]] = kp, kd
        elif c.pd_gain_scale:
            kp = torch.ones(n, self.J, device=dev)
            kd = torch.ones(n, self.J, device=dev)
            for act in env.robot.actuators:
                kp[:, act.target_ids] = act.stiffness[env_ids] / act.default_stiffness[env_ids]
                kd[:, act.target_ids] = act.damping[env_ids] / act.default_damping[env_ids]
            xi[env_ids, L.slices["kp"]], xi[env_ids, L.slices["kd"]] = kp, kd
        if c.armature_range is not None:
            xi[env_ids, L.slices["armature"]] = sim.model.dof_armature[env_ids[:, None], self.dof_ids] / sim.get_default_field("dof_armature")[self.dof_ids]
        if c.damping_range is not None:
            default = sim.get_default_field("dof_damping")[self.dof_ids]
            xi[env_ids, L.slices["damping"]] = torch.where(default > 0, sim.model.dof_damping[env_ids[:, None], self.dof_ids] / default.clamp(min=1e-9), 1.0)
        # sensing terms (they shape what the policy reads, so the world model and critic get them too)
        s = self.spec.sensing
        if s.imu is not None:
            xi[env_ids, L.slices["imu_tilt"]] = torch.empty(n, 2, device=dev).uniform_(-s.imu.tilt, s.imu.tilt)
            xi[env_ids, L.slices["gyro_bias"]] = torch.empty(n, 3, device=dev).uniform_(-s.imu.gyro_bias, s.imu.gyro_bias)
        if s.joint_vel_filter is not None:
            xi[env_ids, L.slices["qd_tau_scale"]] = torch.empty(n, 1, device=dev).uniform_(*s.joint_vel_filter.tau_scale_range)


class DeploySensorBuffer:
    """Fixed-size policy-side delay lines. The synchronized WM targets bypass these queues."""

    def __init__(self, cfg: DomainRandCfg, num_envs: int, body_dim: int, device, *, paired_depth: bool = False):
        self.cfg = cfg
        self.img_age = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.elapsed = torch.zeros_like(self.img_age)
        self.body_enabled = bool(cfg.sensor_obs_delay_prob or cfg.sensor_drop_prob)
        self.depth_enabled = bool(cfg.depth_delay_max_steps or cfg.depth_hold_prob)
        if self.body_enabled:
            self.body_lag = torch.zeros(num_envs, dtype=torch.bool, device=device)
            self.prev_body = torch.zeros(num_envs, body_dim, device=device)
            self.held_body = torch.zeros_like(self.prev_body)
        if self.depth_enabled:
            self.rows = torch.arange(num_envs, device=device)
            self.depth_lag = torch.zeros_like(self.rows)
            self.ring = torch.zeros(num_envs, cfg.depth_delay_max_steps + 1, 1, 18, 32, device=device)
            self.held_depth = torch.zeros_like(self.ring[:, 0])
            if paired_depth:
                self.mirror_ring = torch.zeros_like(self.ring)
                self.held_mirror_depth = torch.zeros_like(self.held_depth)

    def body_step(self, body, reset_mask):
        if not self.body_enabled:
            return body
        lag = torch.rand(len(body), device=body.device) < self.cfg.sensor_obs_delay_prob
        self.body_lag.copy_(torch.where(reset_mask, lag, self.body_lag))
        delayed = torch.where((self.body_lag & ~reset_mask)[:, None], self.prev_body, body)
        self.prev_body.copy_(body)
        drop = torch.rand(len(body), device=body.device) < self.cfg.sensor_drop_prob
        out = torch.where((drop & ~reset_mask)[:, None], self.held_body, delayed)
        self.held_body.copy_(out)
        return out

    def _push_depth(self, ring, depth, reset_mask):
        shifted = torch.cat((depth[:, None], ring[:, :-1]), 1)
        ring.copy_(torch.where(reset_mask[:, None, None, None, None], depth[:, None], shifted))
        return ring[self.rows, self.depth_lag]

    def depth_step(self, depth, reset_mask, mirror_depth=None):
        if not self.depth_enabled:
            return depth if mirror_depth is None else (depth, mirror_depth)
        if mirror_depth is not None and not hasattr(self, "mirror_ring"):
            raise ValueError("mirror_depth requires paired_depth=True")
        lag = torch.randint(self.ring.shape[1], self.depth_lag.shape, device=depth.device)
        self.depth_lag.copy_(torch.where(reset_mask, lag, self.depth_lag))
        delayed = self._push_depth(self.ring, depth, reset_mask)
        hold = torch.rand(len(depth), device=depth.device) < self.cfg.depth_hold_prob
        self.elapsed.copy_(torch.where(reset_mask, 0, self.elapsed + 1))
        self.keep = hold & ~reset_mask
        self.img_age.copy_(torch.where(self.keep, self.img_age + 1, self.elapsed.minimum(self.depth_lag)))
        keep = (hold & ~reset_mask)[:, None, None, None]
        out = torch.where(keep, self.held_depth, delayed)
        self.held_depth.copy_(out)
        if mirror_depth is None:
            return out
        mirror_delayed = self._push_depth(self.mirror_ring, mirror_depth, reset_mask)
        mirror_out = torch.where(keep, self.held_mirror_depth, mirror_delayed)
        self.held_mirror_depth.copy_(mirror_out)
        return out, mirror_out

    def export_state(self, *, paired=False, include_depth_history=True):
        state = dict(img_age=self.img_age, elapsed=self.elapsed)
        if self.body_enabled:
            state.update(body_lag=self.body_lag, prev_body=self.prev_body, held_body=self.held_body)
        if self.depth_enabled:
            state["depth_lag"] = self.depth_lag
            if include_depth_history:
                state.update(depth_ring=self.ring, held_depth=self.held_depth)
                if paired:
                    # held_mirror_depth is already persisted as policy_mirror_depth.
                    state["mirror_ring"] = self.mirror_ring
        return {k: v.clone() for k, v in state.items()}

    def image_labels(self, labels, reset):
        """Push once after depth_step, using exactly its lag and hold draws."""
        if not self.depth_enabled:
            return labels
        if not hasattr(self, "label_ring"):
            self.label_ring = labels[:, None].expand(-1, self.ring.shape[1], -1).clone()
            self.held_label = labels.clone()
        shifted = torch.cat((labels[:, None], self.label_ring[:, :-1]), 1)
        self.label_ring.copy_(torch.where(reset[:, None, None], labels[:, None], shifted))
        delayed = self.label_ring[self.rows, self.depth_lag]
        self.held_label.copy_(torch.where(self.keep[:, None], self.held_label, delayed))
        return self.held_label


class ImaginedSensorQueue:
    """Replay stores pixels. Rollouts advance the queue in encoder coordinates."""

    def __init__(self, cfg, state, encode_depth):
        self.cfg = cfg
        self.lag = state.get("body_lag")
        self.depth_lag = state.get("depth_lag")
        if self.lag is not None:
            self.prev, self.body = state["prev_body"], state["held_body"]
        if self.depth_lag is not None:
            images = state["depth_ring"]
            self.ring = encode_depth(images.flatten(0, 1)).unflatten(0, images.shape[:2])
            self.depth = encode_depth(state["held_depth"])
            self.rows = torch.arange(len(images), device=images.device)
            self.img_age, self.elapsed = state["img_age"], state["elapsed"]

    def step(self, body, depth):
        if self.lag is not None:
            drop = torch.rand(len(body), device=body.device) < self.cfg.sensor_drop_prob
            delayed = torch.where(self.lag[:, None], self.prev[:, :body.shape[-1]], body)
            self.prev = body
            self.body = torch.where(drop[:, None], self.body[:, :body.shape[-1]], delayed)
            body = self.body
        if self.depth_lag is not None:
            self.ring = torch.cat((depth[:, None], self.ring[:, :-1]), 1)
            hold = torch.rand(len(depth), device=depth.device) < self.cfg.depth_hold_prob
            self.depth = torch.where(hold[:, None], self.depth, self.ring[self.rows, self.depth_lag])
            self.elapsed = self.elapsed + 1
            self.img_age = torch.where(hold, self.img_age + 1, self.elapsed.minimum(self.depth_lag))
            depth = self.depth
        return body, depth
