"""Motion-tracking simulator on mjlab (MuJoCo-Warp).

The environment is a thin batched wrapper: it applies the joint setpoint, steps MuJoCo-Warp, labels
the transition with the analytic reward/termination of :mod:`blinkmimic.mdp`, and resets episodes to
reference-motion states drawn by return-based bin sampling (SuperMimic paper Appendix D.1). Domain randomization
(:mod:`blinkmimic.dr`) and the policy's sensing (:mod:`blinkmimic.sensing`) follow ``RobotSpec``.
"""

from __future__ import annotations

import hashlib
import math
import random

import mujoco
import numpy as np
import torch
import mujoco_warp as mjwarp
import warp as wp
from mjlab.entity.data import EntityData
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from .box_carry import BOX_MASS, PARK_POSITION, STAGES, mask_box_state, scene_entities
from .carry_reset import (
    CarryResetNoise, apply_stage_reset_floor, capped_softmax, clamp_stage_reset_probs, manipulation_bin_prior,
    student_stage_bounds, teacher_stage_bounds, apply_subgroup_reset_floor,
)
from .dr import DomainRandomizer, XiLayout
from .mdp import MAX_STEP_REWARD, MDP, flatten_state
from .motion import CONTROL_DT, MotionLib
from .robot import RobotSpec
from .rotations import mat_to_quat, quat_to_mat, so3_exp, yaw_mat
from .sensing import ObsPipeline


# A python scalar written through a tensor index (x[ids] = 0.0) is copied host-to-device from pageable memory, which
# synchronizes the stream: 13 of the 14 host syncs per training step came from the reset path.
# The same writes with a device-side 0-dim value do not synchronize and give identical values.
def _dev_scalar(t: torch.Tensor, v):
    return torch.full((), v, dtype=t.dtype, device=t.device)


def _clear_state(self, env_ids=None) -> None:  # mjlab EntityData.clear_state without host syncs
    if self.is_actuated:
        env_ids = self._resolve_env_ids(env_ids)
        for t in (self.joint_pos_target, self.joint_vel_target, self.joint_effort_target, self.tendon_len_target,
                  self.tendon_vel_target, self.tendon_effort_target, self.site_effort_target):  # fmt: skip
            t[env_ids] = _dev_scalar(t, 0.0)


def _sim_reset(self, env_ids=None) -> None:  # mjlab Simulation.reset without host syncs
    with wp.ScopedDevice(self.wp_device):
        if env_ids is None:
            self._reset_mask.fill_(True)
        else:
            self._reset_mask.fill_(False)
            self._reset_mask[env_ids] = _dev_scalar(self._reset_mask._tensor, True)
        if self.use_cuda_graph and self.reset_graph is not None:
            wp.capture_launch(self.reset_graph)
        else:
            mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)


EntityData.clear_state, Simulation.reset = _clear_state, _sim_reset

DECIMATION = 4  # 4 physics substeps of 5 ms per 50 Hz control step
PHYSICS_DT = CONTROL_DT / DECIMATION


SUPPORTS = ("table1", "table2", "table1_pedestal", "table2_pedestal")


def _carry_contacts(spec):
    for geom in spec.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
            geom.contype, geom.conaffinity, geom.condim = 1, 102, 1
    # Wrist capsules extend into the palm. Exclude both wrist bodies on every support.
    for name in SUPPORTS:
        for side in ("left", "right"):
            for axis in ("yaw", "pitch"):
                spec.add_exclude(bodyname1=f"robot/{side}_wrist_{axis}_link", bodyname2=f"{name}/table")


def make_scene_cfg(robot: RobotSpec, num_envs: int, object_state: bool = False, clutter_count: int = 0) -> SceneCfg:
    entities = {"robot": robot.robot_cfg()}
    if object_state:
        entities.update(scene_entities(clutter_count=clutter_count))
    return SceneCfg(
        num_envs=num_envs,
        env_spacing=0.0,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities=entities,
        spec_fn=_carry_contacts if object_state else None,
    )


def make_sim(robot: RobotSpec) -> SimulationCfg:
    return SimulationCfg(
        njmax=robot.njmax,
        nconmax=robot.nconmax,
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            integrator="implicitfast",
            cone="pyramidal",
            solver="newton",
            iterations=100,
            ls_iterations=50,
            tolerance=1e-6,
            ccd_iterations=35,
        ),
    )


def _bin_ema_w(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, wt: torch.Tensor, old: float) -> torch.Tensor:
    """_bin_ema over the samples with weight wt = 1 (the others weight 0): fixed size, no host-side selection."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x * wt)
    cnt = torch.zeros_like(stat).index_add_(0, bins, wt)
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


def _bin_ema(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, old: float) -> torch.Tensor:
    """EMA update of per-bin statistics with possibly repeated bin indices: the samples of a bin are averaged, then
    one EMA step is taken for every bin that received at least one sample (no host sync)."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x)
    cnt = torch.zeros_like(stat).index_add_(0, bins, torch.ones_like(x))
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


class CommonDisturbanceSchedule:
    """One independent event stream per clip. Times are zero-based 20 ms transitions."""

    @staticmethod
    def stream_names(clips, stream_ids=None):
        if stream_ids is not None:
            if len(stream_ids) != len(clips):
                raise ValueError("expected one stream ID per world")
            return list(stream_ids)
        seen, names = {}, []
        for clip in clips:
            repeat = seen.get(clip, 0)
            names.append(f"{clip}#r{repeat}" if repeat else clip)
            seen[clip] = repeat + 1
        return names

    def __init__(self, clip_ids, lengths, seed, dr, device="cpu"):
        self.stream_ids = list(clip_ids)
        # Store only event starts. A sentinel after clip end makes padded steps inert.
        self.world = torch.arange(len(clip_ids), device=device)
        self.steps = torch.as_tensor(lengths, device=device) - 1
        self.seed = seed
        for kind, bounds in (("push", dr.push_interval_s), ("force", dr.force_interval_s)):
            if bounds is None:
                continue
            streams = []
            for clip, length in zip(clip_ids, lengths, strict=True):
                key = hashlib.sha256(f"{seed}/{clip}/{kind}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(key[:16], "little"))
                events = []
                step = -1
                while step < length - 1:
                    interval = rng.uniform(*bounds)
                    step += max(1, math.ceil(interval / CONTROL_DT))
                    if kind == "push":
                        values = rng.uniform(-1, 1, 6)
                    else:
                        values = (rng.uniform(*dr.force_duration_s), *rng.uniform(-math.pi, math.pi, 2))
                    events.append((step, interval, *values))
                streams.append(events)
            table = np.zeros((len(streams), max(map(len, streams)), len(streams[0][0])), dtype=np.float32)
            for i, events in enumerate(streams):
                table[i, :len(events)] = events
            setattr(self, kind, torch.as_tensor(table, device=device))
            setattr(self, kind + "_index", torch.zeros_like(self.world))

    def advance(self, kind, phys_step):
        table = getattr(self, kind)
        index = getattr(self, kind + "_index")
        event = table[self.world, index]
        due = (phys_step == event[:, 0]) & (phys_step < self.steps)
        index.add_(due)
        return due, table[self.world, index, 1], event[:, 2:]


class EvalDisturbanceAudit:
    """Hash raw per-world samples, and only the world-frame kicks actually applied."""

    def __init__(self, env):
        self.n = env.N
        fields = dict(xi=env.xi, friction=env.layout.get(env.xi, "friction"), push_timer=env.push_timer)
        if env.force_enabled:
            fields["force_timer"] = env.force_timer
        if env.object_state:
            model = env.sim.model
            fields.update(box_mass=model.body_mass[:, env.box_body], box_friction=model.geom_friction[:, env.box_geom, 0])
        self.initial = {}
        for name, tensor in fields.items():
            rows = tensor.detach().cpu().contiguous().numpy().reshape(-1, *tensor.shape[1:])
            self.initial[name] = [hashlib.sha256(row.tobytes()).hexdigest() for row in rows]
            if len(rows) == 1:
                self.initial[name] *= self.n
        self.kicks = []

    def summary(self):
        counts, first = [0] * self.n, [None] * self.n
        digests = [hashlib.sha256() for _ in counts]
        if self.kicks:
            mask, vectors = map(torch.stack, zip(*self.kicks))
            indices = mask.nonzero()
            applied = vectors[indices[:, 0], indices[:, 1]].cpu().numpy()
            for (step, world), vector in zip(indices.tolist(), applied):
                if not counts[world]:
                    first[world] = step
                counts[world] += 1
                digests[world].update(vector.tobytes())
        return dict(initial_dr_sha256=self.initial, kick_count=counts, first_kick_step=first,
                    kick_vec_sha256=[d.hexdigest() for d in digests])


class TrackingSim:
    """Batched motion-tracking simulator for the robot of ``robot``."""

    def __init__(self, sim_cfg: SimulationCfg, num_envs: int, robot: RobotSpec, motion: MotionLib, mdp: MDP,
                 device: str, gamma: float = 0.99, eval_mode: bool = False, max_episode_steps: int = 500,
                 reset_noise: bool = True, randomize: bool | None = None, fail_reset: float = 0.0, bin_fix: bool = False,
                 carry_reset: bool = False, compile_reset: bool = False, student_curriculum: bool = False,
                 clutter_count: int | None = None, clutter_enabled: bool | None = None,
                 approach_start_boost: float = 0., loaded05_start_boost: float = 0.,
                 eval_box_mass_range=None, common_disturbances=False, reset_soft_bin_cap: float = 0.0,
                 teacher_stage04_cap=0., teacher_loaded05_floor=0., contact_fail_reset_share=0.):  # fmt: skip
        """``randomize`` (default: not eval_mode) switches domain randomization, observation noise and
        delay, and pushes; ``eval_mode`` switches evaluation bookkeeping (no auto-reset, episode starts
        exactly on the reference)."""
        if not eval_mode and (eval_box_mass_range is not None or common_disturbances):
            raise ValueError("evaluation overrides require eval_mode")
        if reset_soft_bin_cap != 0. and not 1. / motion.num_bins <= reset_soft_bin_cap <= 1.:
            raise ValueError("reset_soft_bin_cap must be zero or between 1 / num_bins and 1")
        self.reset_soft_bin_cap = float(reset_soft_bin_cap)
        self.eval_box_mass_range = eval_box_mass_range
        self.common_schedule = self.disturbance_audit = None
        self.substep_probe = None
        self.device = device
        self.object_state = motion.object_state
        self.approach_start_boost = approach_start_boost
        self.loaded05_start_boost = loaded05_start_boost
        self.randomize = (not eval_mode) if randomize is None else randomize
        self.clutter_count = (robot.dr.clutter_count if clutter_count is None else clutter_count) if self.object_state else 0
        self.clutter_enabled = (self.randomize if clutter_enabled is None else bool(clutter_enabled)) and self.clutter_count > 0
        self.scene = Scene(make_scene_cfg(robot, num_envs, self.object_state, clutter_count=self.clutter_count), device=device)
        self.sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=self.scene.compile(), device=device)
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        self.robot = self.scene["robot"]
        assert list(self.robot.joint_names) == list(robot.joint_names), self.robot.joint_names
        self.N = num_envs
        self.J = robot.num_joints
        self.spec = robot
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        self.eval_mode = eval_mode
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        dev = self.device
        self.default_q = self.robot.data.default_joint_pos[0].clone()
        self.alpha = torch.tensor(robot.action_scale_list(), device=dev)

        # ---- sim context xi (layout in blinkmimic.dr; paper setup: friction, joint offsets, com offset) ----
        self.layout = XiLayout(robot, dev)
        assert self.layout.dim == mdp.xi_dim, (self.layout.dim, mdp.xi_dim)
        self.xi = torch.zeros(self.N, self.layout.dim, device=dev)
        self.randomizer = DomainRandomizer(robot, self.layout, self, eval_mode=not self.randomize)
        self.randomizer.startup(self.xi)
        if self.object_state:
            self.box = self.scene["box"]
            self.box_geom = int(self.box.indexing.geom_ids[0])
            self.box_body = int(self.box.indexing.body_ids[0])
            self.table_mocap = [self.scene[name].indexing.mocap_id for name in SUPPORTS]
            self.table_geoms = [int(self.scene[name].indexing.geom_ids[0]) for name in SUPPORTS]
            # The randomizer already expands mass, CoM and friction for deployment.
            fields = ("geom_size", "geom_rbound", "geom_aabb")
            if self.randomizer.recompute != RecomputeLevel.set_const:
                fields += ("body_inertia",)
                if eval_box_mass_range is not None:
                    fields += ("body_mass",)
            self.sim.expand_model_fields(fields)
            self.box_park = torch.tensor(PARK_POSITION, device=dev)
            self.table_park = torch.tensor((PARK_POSITION[0], PARK_POSITION[1], -5.0), device=dev)
        if self.clutter_count > 0:
            props = [self.scene[f"clutter_{i}"].indexing for i in range(self.clutter_count)]
            self.clutter_mocap = [prop.mocap_id for prop in props]
            self.clutter_geoms = [int(prop.geom_ids[0]) for prop in props]
            self.clutter_is_cyl = [i % 2 == 1 for i in range(self.clutter_count)]
            self._prop_mocap = torch.tensor(self.clutter_mocap, device=dev)
            self._prop_geoms = torch.tensor(self.clutter_geoms, device=dev)
            self._prop_cyl = torch.tensor(self.clutter_is_cyl, device=dev)
            self._prop_zone = torch.arange(self.clutter_count, device=dev) % 3
            self._identity = torch.tensor((1., 0., 0., 0.), device=dev)
            # Background, box-adjacent and corridor ranges for hx, hy, hz and cylinder radius.
            self._prop_ranges = torch.tensor([
                [[.06, .18], [.18, .55], [.35, .75], [.08, .22]],
                [[.06, .16], [.06, .18], [.10, .48], [.06, .15]],
                [[.06, .18], [.06, .20], [.08, .40], [.06, .16]],
            ], device=dev)[self._prop_zone]
        self.carry_reset_noise = None
        self.student_curriculum = False
        self.teacher_stage04_cap = teacher_stage04_cap
        self.teacher_loaded05_floor = teacher_loaded05_floor
        self.contact_fail_reset_share = contact_fail_reset_share
        self.base_stage_floor = None
        self.student_stage_floor = None
        self.student_stage_cap = None
        self.student_bin_prior = None
        self.stage_reset_floor = None
        self.stage_reset_cap = None
        self.bin_prior = None
        if carry_reset and self.object_state and not eval_mode:
            self.bin_stage = motion.clip_stage[motion.bin_clip]
            self.stage_counts = torch.bincount(self.bin_stage, minlength=len(STAGES))
            self.base_stage_floor, self.teacher_cap = teacher_stage_bounds(self.stage_counts, teacher_stage04_cap or None)
            if teacher_loaded05_floor:
                clips = motion.bin_clip
                ids = torch.where(motion.is_recovery_stage[clips], 2, motion.scenes[clips, 0].long())
                self.bin_subgroup = torch.where(self.bin_stage == 4, ids, -1)
                self.subgroup_counts = torch.bincount(self.bin_subgroup + 1, minlength=4)[1:]
                self.subgroup_floor = self.base_stage_floor.new_tensor([0., teacher_loaded05_floor, 0.])
                self.base_stage_floor[4] = self.base_stage_floor[4].maximum(
                    self.subgroup_floor[1] * (self.subgroup_counts[1] > 0))
            self.student_stage_floor, self.student_stage_cap = student_stage_bounds(self.stage_counts)
            self.student_bin_prior = manipulation_bin_prior(motion)
            self.set_student_curriculum(student_curriculum)
            if self.reset_noise:
                self.carry_reset_noise = CarryResetNoise(self.sim.mj_model, mdp.kin, compile_check=compile_reset)

        # ---- sensing (stateful signal chain only if the robot defines one) ----
        self.pipe = ObsPipeline(robot, mdp, self.layout, dev, PHYSICS_DT)
        self.obs_fresh = torch.ones(self.N, dtype=torch.bool, device=dev)
        self._obs = self._obs_state = None
        if robot.sensing.imu is not None:
            m = self.sim.mj_model
            adr = lambda name: int(m.sensor_adr[m.sensor(f"robot/{name}").id])  # noqa: E731
            self._gyro_adr, self._accel_adr = adr(robot.sensing.imu.gyro_sensor), adr(robot.sensing.imu.accel_sensor)
        self.push_timer = torch.zeros(self.N, device=dev)
        self.push_enabled = robot.dr.push_interval_s is not None and (self.randomize or common_disturbances)
        if self.push_enabled:
            self.push_timer.uniform_(*robot.dr.push_interval_s)
            self.push_limit = torch.tensor(robot.dr.push_velocity, device=dev)
        self.delayed_action = self.randomize and robot.dr.action_delay_substeps > 0
        if robot.dr.action_delay_substeps:
            if robot.dr.action_delay_substeps > DECIMATION:
                raise ValueError("action delay exceeds one control step")
            self.action_lag = torch.zeros(self.N, dtype=torch.long, device=dev)
            self.target_prev = self.default_q.expand(self.N, -1).clone()
        self.force_enabled = (self.randomize or common_disturbances) and robot.dr.force_interval_s is not None
        if self.force_enabled:
            self.torso_body = int(self.robot.indexing.body_ids[self.robot.body_names.index("torso_link")])
            self.force_timer = torch.zeros_like(self.push_timer)
            self.force_remaining = torch.zeros_like(self.push_timer)
            self.torso_force = torch.zeros(self.N, 3, device=dev)
            self.box_force = torch.zeros_like(self.torso_force)

        # ---- episode bookkeeping ----
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, self.J, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        bin_max = mdp.step_reward_limit(motion.bin_start)
        self.G_max = bin_max / (1 - gamma)
        self.bin_G = torch.full((motion.num_bins,), 0.0, device=dev)
        self.bin_contact_fail = torch.zeros_like(self.bin_G)
        self.grip_acquired = torch.zeros_like(self.ep_step, dtype=torch.bool)
        self.grip_both = torch.zeros_like(self.grip_acquired)
        self.grip_streak = torch.zeros_like(self.ep_step)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        # InstantTrack: share of resets sent one bin before recent failure points (per-bin termination rate)
        self.fail_reset = fail_reset
        # index_put_ with duplicate bin indices keeps one arbitrary episode per bin and step (undefined
        # behaviour); bin_fix averages the episodes of a bin first (as supermimic_vibed's update_bin_returns)
        self.bin_fix = bin_fix
        # --eprobe_share: externally set reset distribution (train.py: the windows before the deployed
        # policy's evaluation-condition failures), mixed in with share focus_share
        self.focus_q, self.focus_share = None, 0.0
        self.focus_static, self.focus_share_t = False, None  # use_static_focus()
        self.bin_fail = torch.zeros(motion.num_bins, device=dev)
        prev = torch.arange(motion.num_bins, device=dev) - 1
        self.bin_prev = torch.where((prev >= 0) & (motion.bin_clip[prev.clamp(min=0)] == motion.bin_clip), prev, prev + 1)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reset(torch.arange(self.N, device=dev))

    @property
    def num_envs(self) -> int:
        return self.N

    # ------------------------------------------------------------------ state
    def _free_body_state(self, entity, ids=slice(None)):
        # qpos/qvel are current after a step; derived xpos lags a substep.
        idx = entity.indexing
        root_q = self.sim.data.qpos[ids][:, idx.free_joint_q_adr]
        root_v = self.sim.data.qvel[ids][:, idx.free_joint_v_adr]
        p = root_q[:, :3] - self.scene.env_origins[ids]
        R = quat_to_mat(root_q[:, 3:7])  # MuJoCo uses wxyz
        # free joint velocity: world-frame linear velocity of the root origin, angular velocity in the root frame
        w = (R @ root_v[:, 3:6].unsqueeze(-1)).squeeze(-1)
        return p, R, root_v[:, :3].clone(), w

    def state(self, ids=slice(None)):
        d = self.robot.data
        S = self._free_body_state(self.robot, ids) + (d.joint_pos[ids].clone(), d.joint_vel[ids].clone())
        if self.object_state:
            S += mask_box_state(self._free_body_state(self.box, ids), self.motion.scene(self.f[ids])[..., 0].bool())
        return S

    def _reset_box(self, env_ids, frames, box_state):
        scene = self.motion.scene(frames)
        present = scene[:, :1].bool()
        pos, rot, vel, omega = box_state
        origin = self.scene.env_origins[env_ids]
        pos = torch.where(present, pos, self.box_park) + origin
        self.box.write_root_link_pose_to_sim(torch.cat((pos, mat_to_quat(rot)), -1), env_ids=env_ids)
        self.box.write_root_link_velocity_to_sim(torch.cat((vel, omega), -1), env_ids=env_ids)

        half = torch.where(present, scene[:, 1:4], 0.15)
        model = self.sim.model
        model.geom_size[env_ids, self.box_geom] = half
        model.geom_rbound[env_ids, self.box_geom] = half.norm(dim=-1)
        model.geom_aabb[env_ids, self.box_geom] = torch.stack((torch.zeros_like(half), half), -2)
        squared = half.square()
        c, sl = self.spec.dr, self.layout.slices
        mass = BOX_MASS

        def sample(bounds, nominal):
            return torch.where(present, torch.empty_like(half[:, :1]).uniform_(*bounds), nominal)

        mass_range = self.eval_box_mass_range or (c.box_mass_range if self.randomize else None)
        if mass_range is not None:
            mass = sample(mass_range, BOX_MASS)
            model.body_mass[env_ids, self.box_body] = mass[:, 0]
            if "box_mass" in sl:
                self.xi[env_ids, sl["box_mass"]] = mass
        if self.randomize:
            if c.box_com_frac:
                frac = torch.where(present, torch.empty_like(half).uniform_(-c.box_com_frac, c.box_com_frac), 0.)
                model.body_ipos[env_ids, self.box_body] = frac * half
                self.xi[env_ids, sl["box_com"]] = frac
            for key, bounds, geoms in (("box_friction", c.box_friction_range, (self.box_geom,)),
                                       ("table_friction", c.table_friction_range, self.table_geoms)):
                if bounds is not None:
                    friction = sample(bounds, 1.)
                    for geom in geoms:
                        model.geom_friction[env_ids, geom, 0] = friction[:, 0]
                    self.xi[env_ids, sl[key]] = friction
        model.body_inertia[env_ids, self.box_body] = (mass / 3) * (squared.sum(-1, keepdim=True) - squared)
        meta = self.motion.table_meta[self.motion.clip_id[frames]]
        h = meta.yaw * .5
        zero = torch.zeros_like(h)
        quat = torch.stack((h.cos(), zero, zero, h.sin()), -1)
        for part, (active, center, size) in enumerate(meta.parts()):
            for k in range(2):
                i = 2 * part + k
                mocap, geom = self.table_mocap[i], self.table_geoms[i]
                xyz = torch.where(active[:, k, None], center[:, k], self.table_park)
                self.sim.data.mocap_pos[env_ids, mocap] = xyz + origin
                self.sim.data.mocap_quat[env_ids, mocap] = quat[:, k]
                extent = size[:, k]
                model.geom_size[env_ids, geom] = extent
                model.geom_rbound[env_ids, geom] = extent.norm(dim=-1)
                model.geom_aabb[env_ids, geom] = torch.stack((torch.zeros_like(extent), extent), -2)

    def _reset_clutter(self, env_ids, frames, robot_pos, robot_rot, box_state):
        """Place all slots in parallel, rejecting intersections with the approach corridor."""
        data, model = self.sim.data, self.sim.model
        rows = env_ids[:, None]
        origin = self.scene.env_origins[env_ids, None]
        if not self.clutter_enabled:
            data.mocap_pos[rows, self._prop_mocap] = self.table_park + origin
            data.mocap_quat[rows, self._prop_mocap] = self._identity
            return

        scene = self.motion.scene(frames)
        present = scene[:, :1].bool()
        box_r = torch.hypot(scene[:, 1:2], scene[:, 2:3])
        a, b = robot_pos[:, None, :2], box_state[0][:, None, :2]
        ab = b - a
        heading = yaw_mat(robot_rot)
        fwd, left = heading[:, None, :2, 0], heading[:, None, :2, 1]
        bx, by = (ab * fwd).sum(-1), (ab * left).sum(-1)

        shape = (len(env_ids), self.clutter_count)
        lo, hi = self._prop_ranges.unbind(-1)
        dims = torch.lerp(lo, hi, torch.rand(*shape, 4, device=self.device))
        hx, hy, hz, radius = dims.unbind(-1)
        active, sign, behind, u, v, angle = torch.rand(6, *shape, device=self.device).unbind()
        side = torch.where(sign < .5, 1., -1.)
        near_x = torch.where(behind < .5, bx + .42 + .38*u, bx - .15 + .60*u)
        near_y = torch.where(behind < .5, by - .55 + 1.10*v, by + side * (.42 + .43*v))
        mid_x = torch.where(present, near_x.clamp(.45, 1.85), .65 + .90*u)
        mid_y = torch.where(present, near_y, side * (.42 + .48*v))
        zone = self._prop_zone
        x = torch.where(zone == 0, 1.15 + .70*u, torch.where(zone == 1, mid_x, .45 + 1.10*u))
        y = torch.where(zone == 0, -.85 + 1.70*v, torch.where(zone == 1, mid_y, side * (.48 + .47*v)))
        center = a + x[..., None] * fwd + y[..., None] * left
        cyl = self._prop_cyl
        r = torch.where(cyl, radius, torch.hypot(hx, hy))
        t = (((center - a) * ab).sum(-1) / ab.square().sum(-1).clamp_min(1e-6)).clamp(0., 1.)
        nearest = a + t[..., None] * ab
        keep = (active < .65) & ((center - a).norm(dim=-1) >= r + .40)
        keep &= ~present | (((center - b).norm(dim=-1) >= r + box_r + .25)
                            & ((center - nearest).norm(dim=-1) >= r + box_r + .10))

        tables = self.motion.table_meta[self.motion.clip_id[frames]]
        gap = (center[:, :, None] - tables.center[:, None, :, :2]).norm(dim=-1)
        minimum = r[..., None] + tables.slab_half[:, None, :, :2].norm(dim=-1) + .15
        keep &= (~tables.active[:, None] | (gap >= minimum)).all(-1)

        half_yaw = (angle - .5) * torch.pi
        zero = torch.zeros_like(radius)
        quat = torch.stack((half_yaw.cos(), zero, zero, half_yaw.sin()), -1)
        pos = torch.cat((center, hz[..., None]), -1)
        data.mocap_pos[rows, self._prop_mocap] = torch.where(keep[..., None], pos, self.table_park) + origin
        data.mocap_quat[rows, self._prop_mocap] = torch.where(keep[..., None], quat, self._identity)
        # Cylinder size encodes (radius, half-height, 0), its AABB uses XYZ extents.
        box_size = dims[..., :3]
        size = torch.where(cyl[:, None], torch.stack((radius, hz, zero), -1), box_size)
        half = torch.where(cyl[:, None], torch.stack((radius, radius, hz), -1), box_size)
        model.geom_size[rows, self._prop_geoms] = size
        model.geom_rbound[rows, self._prop_geoms] = torch.where(cyl, torch.hypot(radius, hz), box_size.norm(dim=-1))
        model.geom_aabb[rows, self._prop_geoms] = torch.stack((torch.zeros_like(half), half), -2)

    # ------------------------------------------------------------------ reset
    def set_student_curriculum(self, enabled: bool):
        self.student_curriculum = bool(enabled)
        if self.base_stage_floor is None:
            return
        if self.student_curriculum:
            self.stage_reset_floor = self.student_stage_floor
            self.stage_reset_cap = self.student_stage_cap
            self.bin_prior = self.student_bin_prior
        else:
            self.stage_reset_floor = self.base_stage_floor
            self.stage_reset_cap = self.teacher_cap if getattr(self, "teacher_stage04_cap", 0.) else None
            self.bin_prior = None

    def record_teacher_contact(self, out, active, loaded):
        """Record the first three-step failure per episode separately from return statistics."""
        step = out["ep_step"]
        keep = step > 0
        acquired = keep & self.grip_acquired
        prev = keep & self.grip_both
        streak = torch.where(acquired, self.grip_streak, 0)
        out.update(acquired_0=acquired, both_0=prev, streak_0=streak)
        wrists = out["contact"][:, 2:]
        both = wrists.all(-1)
        self.grip_acquired.copy_(acquired | (active & both & prev & (~loaded | (step < 5))))
        self.grip_both.copy_(active & both)
        bad = active & acquired & torch.where(loaded, ~both, ~wrists.any(-1))
        self.grip_streak.copy_(torch.where(streak >= 3, 3, torch.where(bad, streak + 1, 0)))
        bins = self.motion.frame_bin[out["f"]]
        self.bin_contact_fail.index_add_(0, bins, (bad & (streak == 2)).float())

    def reset_probabilities(self, gate: torch.Tensor | None = None) -> torch.Tensor:
        """``gate`` (reset_masked): a 0-dim bool; the running average bin_w_avg only advances where it is true (the
        eager reset samples only when an episode ended)."""
        m = self.motion
        cap = getattr(self, "reset_soft_bin_cap", 0.0)
        soft = (capped_softmax(-25.0 * self.bin_G / self.G_max, cap) if cap > 0
                else torch.softmax(-25.0 * self.bin_G / self.G_max, 0))
        if gate is None:
            self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        else:
            self.bin_w_avg.copy_(torch.where(gate, self.bin_w_avg * 0.999 + 0.001 * soft, self.bin_w_avg))
        probs = 0.5 / m.num_bins + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        if self.fail_reset > 0:
            fail = torch.zeros_like(self.bin_fail).index_add_(0, self.bin_prev, self.bin_fail)
            fail = fail / fail.sum().clamp(min=1e-6)
            probs = (1 - self.fail_reset) * probs + self.fail_reset * torch.where(fail.sum() > 0, fail, probs)
        if self.focus_static:  # reset_masked: device-side focus (share 0 leaves probs bitwise unchanged)
            probs = (1 - self.focus_share_t) * probs + self.focus_share_t * self.focus_q
        elif self.focus_q is not None and self.focus_share > 0:
            probs = (1 - self.focus_share) * probs + self.focus_share * self.focus_q
        if self.bin_prior is not None:
            weighted = probs * self.bin_prior
            probs = weighted / weighted.sum().clamp_min(1e-12)
        share = getattr(self, "contact_fail_reset_share", 0.)
        if share:
            mass = self.bin_contact_fail.sum()
            contact = self.bin_contact_fail / mass.clamp_min(1.)
            probs = torch.where(mass > 0, (1 - share) * probs + share * contact, probs)
        if self.stage_reset_cap is not None and self.stage_reset_floor is not None:
            probs = clamp_stage_reset_probs(probs, self.bin_stage, self.stage_counts,
                                            self.stage_reset_floor, self.stage_reset_cap)
        elif self.stage_reset_floor is not None:
            probs = apply_stage_reset_floor(probs, self.bin_stage, self.stage_counts, self.stage_reset_floor)
        if getattr(self, "teacher_loaded05_floor", 0.) and not self.student_curriculum:
            probs = apply_subgroup_reset_floor(probs, self.bin_subgroup, self.subgroup_counts, self.subgroup_floor)
        return probs

    def sample_frames(self, n: int, gate: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.motion
        bins = torch.multinomial(self.reset_probabilities(gate), n, replacement=True)
        start = m.bin_start[bins]
        clip = m.bin_clip[bins]
        end = torch.minimum(start + 50, m.clip_end[clip])  # keep >= 1 step before the clip end
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        if self.object_state and self.approach_start_boost > 0:
            # Retain the sampled clip (including box height). Split the boosted interval in half.
            draw, offset = torch.rand(2, n, device=self.device).unbind(0)
            boosted = (m.clip_stage[clip] == 0) & (draw < self.approach_start_boost)
            first = m.clip_start[clip]
            width = (m.clip_end[clip] - first).clamp_max(33)  # inclusive offsets 0..32
            early = torch.where(draw < .5 * self.approach_start_boost, first, first + (offset * width).long())
            f = torch.where(boosted, early, f)
            bins = torch.where(boosted, m.frame_bin[f], bins)
        if self.object_state and getattr(self, "loaded05_start_boost", 0.) > 0:
            loaded05 = (m.clip_stage[clip] == 4) & ~m.is_recovery_stage[clip] & m.scenes[clip, 0].bool()
            draw, offset = torch.rand(2, n, device=self.device).unbind(0)
            boosted_l05 = loaded05 & (draw < self.loaded05_start_boost)
            first = m.clip_start[clip]
            width = (m.clip_end[clip] - first) // 2 + 1
            early = torch.where(draw < .5 * self.loaded05_start_boost, first, first + (offset * width).long())
            f = torch.where(boosted_l05, early, f)
            bins = torch.where(boosted_l05, m.frame_bin[f], bins)
        return f, bins

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            bins = self.motion.frame_bin[frames]
        m, c = self.motion, self.spec.dr
        ref = m.ref_state(frames)
        p, R, v, w, q, qd = ref[:6]
        box_state = ref[6:]
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(n, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = so3_exp(u(c.reset_rot)) @ R
            v = v + u(c.reset_lin_vel)
            w = w + u(c.reset_ang_vel)
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel)
        if self.carry_reset_noise is not None:
            scene = m.scene(frames)
            present = scene[:, :1].bool()
            carry = self.carry_reset_noise(ref, scene, m.table_meta[m.clip_id[frames]])
            p, R, v, w, q, qd = (torch.where(present.unsqueeze(-1) if x.ndim == 3 else present, x, no_box)
                                  for x, no_box in zip(carry[:6], (p, R, v, w, q, qd)))
            box_state = carry[6:]
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        # mjlab's reset clears solver warm-start data and actuator targets, so it runs before the writes
        self.sim.reset(env_ids)
        self.scene.reset(env_ids)
        pose = torch.cat((p + self.scene.env_origins[env_ids], mat_to_quat(R)), -1)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim(q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim(qd, env_ids=env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        if c.action_delay_substeps:
            self.target_prev[env_ids] = q
        if self.force_enabled:
            self.force_timer[env_ids] = torch.empty(n, device=dev).uniform_(*c.force_interval_s)
            self.force_remaining.index_fill_(0, env_ids, 0.)
            self.torso_force.index_fill_(0, env_ids, 0.)
            self.box_force.index_fill_(0, env_ids, 0.)
        if self.object_state:
            self._reset_box(env_ids, frames, box_state)
            if self.clutter_count > 0:
                self._reset_clutter(env_ids, frames, p, R, box_state)
        self.f[env_ids] = frames
        self.ep_step.index_fill_(0, env_ids, 0)  # index_fill_: no host sync (see _dev_scalar)
        self.a_prev.index_fill_(0, env_ids, 0.0)
        self.start_bin[env_ids] = bins
        self.ep_disc_ret.index_fill_(0, env_ids, 0.0)
        self.ep_ret.index_fill_(0, env_ids, 0.0)
        self.randomizer.reset(self.xi, env_ids)  # after scene.reset, which would restore actuator defaults
        level = self.randomizer.recompute if self.randomize else RecomputeLevel.none
        if self.object_state:
            level = max(level, RecomputeLevel.set_const_0)
        if self.eval_box_mass_range is not None:
            level = RecomputeLevel.set_const
        if level > RecomputeLevel.none:
            self.sim.recompute_constants(level)
        if self.object_state:
            self.a_prev[env_ids] = (q - self.default_q - self.xi[env_ids, 1:1 + self.J]) / self.alpha
        self.obs_fresh.index_fill_(0, env_ids, True)

    def use_static_focus(self):
        """Keep the focus distribution and share in fixed device tensors (updated in place by set_focus), so a captured
        reset_masked follows them."""
        self.focus_static = True
        self.focus_q = torch.full((self.motion.num_bins,), 1.0 / self.motion.num_bins, device=self.device)
        self.focus_share_t = torch.zeros((), device=self.device)

    def set_focus(self, q: torch.Tensor, share: float):
        if self.focus_static:
            self.focus_q.copy_(q), self.focus_share_t.fill_(share)
        else:
            self.focus_q, self.focus_share = q, share

    def reset_masked(self, mask: torch.Tensor, frames: torch.Tensor | None = None):
        """reset() of the worlds where ``mask`` is true, as fixed-size masked updates of all worlds (no host-side ids, so
        it can be captured in a CUDA graph). Worlds outside the mask are left bitwise unchanged; the reset worlds get the
        same values as reset() would give them for the same frames and random draws (random draws are made for all
        worlds, so the random stream differs from reset()). Only the configuration used here is supported: no pushes,
        no sensing state, no per-episode mjlab randomization terms, no actuator delays."""
        assert not self.object_state and not self.eval_mode and not self.pipe.stateful and not self.push_enabled
        assert not self.randomizer._terms and self.spec.dr.solref_geoms is None and self.spec.dr.com_mass_range is None
        N, dev, m, c = self.N, self.device, self.motion, self.spec.dr
        d = mask
        d1 = d.unsqueeze(-1)
        if frames is None:
            frames, bins = self.sample_frames(N, gate=d.any())
        else:
            bins = m.frame_bin[frames]
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(N, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = so3_exp(u(c.reset_rot)) @ R
            v = v + u(c.reset_lin_vel)
            w = w + u(c.reset_ang_vel)
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        # Simulation.reset (solver warm start, controls, ...) of the masked worlds, before the writes
        sim = self.sim
        sim._reset_mask.copy_(d)
        with wp.ScopedDevice(sim.wp_device):
            if sim.use_cuda_graph and sim.reset_graph is not None:
                wp.capture_launch(sim.reset_graph)
            else:
                mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)
        # Scene.reset: the robot's actuator targets (no actuator delays, no sensors; the terrain has no state)
        ed = self.robot.data
        for t in (ed.joint_pos_target, ed.joint_vel_target, ed.joint_effort_target, ed.tendon_len_target,
                  ed.tendon_vel_target, ed.tendon_effort_target, ed.site_effort_target):  # fmt: skip
            t.masked_fill_(d.view(-1, *([1] * (t.dim() - 1))), 0.0)
        # the writes of reset(): root pose, root velocity (angular in the new root frame), joints, position targets
        idx = self.robot.indexing
        qa, va = idx.free_joint_q_adr, idx.free_joint_v_adr
        qpos, qvel = sim.data.qpos, sim.data.qvel
        pose = torch.cat((p + self.scene.env_origins, mat_to_quat(R)), -1)
        qpos[:, qa] = torch.where(d1, pose, qpos[:, qa])
        qvel[:, va] = torch.where(d1, torch.cat((v, quat_apply_inverse(pose[:, 3:7], w)), -1), qvel[:, va])
        qpos[:, idx.joint_q_adr] = torch.where(d1, q, qpos[:, idx.joint_q_adr])
        qvel[:, idx.joint_v_adr] = torch.where(d1, qd, qvel[:, idx.joint_v_adr])
        ed.joint_pos_target.copy_(torch.where(d1, q, ed.joint_pos_target))
        self.f.copy_(torch.where(d, frames, self.f))
        self.ep_step.masked_fill_(d, 0)
        self.a_prev.masked_fill_(d1, 0.0)
        self.start_bin.copy_(torch.where(d, bins, self.start_bin))
        self.ep_disc_ret.masked_fill_(d, 0.0)
        self.ep_ret.masked_fill_(d, 0.0)
        self.randomizer.reset_masked(self.xi, d)
        self.obs_fresh |= d

    def step_tail_masked(self, out: dict) -> dict:
        """step_tail() without host-side ids (capturable): bin statistics of the ended episodes and reset_masked. Instead
        of per-episode tensors, out gets n_done and the sums ep_len_sum / ep_ret_norm_sum over the ended episodes."""
        assert self.bin_fix, "reset_masked needs --bin_fix (the index_put_ update keeps an arbitrary episode per bin)"
        done, term, f = out["done"], out["term"], out["f"]
        dw = done.float()
        T = self.ep_step.float()
        boot = torch.where(term, 0.0, (self.gamma**T) * (self.ep_ret / T) / (1 - self.gamma))
        G = self.ep_disc_ret + boot
        self.bin_G.copy_(_bin_ema_w(self.bin_G, self.start_bin, G, dw, 0.8))
        if self.fail_reset > 0:
            fb = self.motion.frame_bin[f.clamp(max=self.motion.num_frames - 1)]
            bf = torch.where(done.any(), self.bin_fail * 0.999, self.bin_fail)
            self.bin_fail.copy_(_bin_ema_w(bf, fb, term.float(), dw, 0.9))
        out["n_done"] = dw.sum()
        out["ep_len_sum"] = (T * dw).sum()
        out["ep_ret_norm_sum"] = (self.ep_ret / (T * MAX_STEP_REWARD) * dw).sum()
        self.reset_masked(done)
        return out

    def refresh(self):
        """Recompute derived quantities (body poses) so the robot's mjlab data match ``state()`` after a reset."""
        self.sim.forward()

    # ------------------------------------------------------------------ observation
    def _imu_site(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.sim.data.sensordata
        return d[:, self._gyro_adr : self._gyro_adr + 3], d[:, self._accel_adr : self._accel_adr + 3]

    def observe(self) -> torch.Tensor:
        """Policy observation of the current state (training: noisy; eval: noise- and delay-free)."""
        S = self.state()
        if not self.pipe.stateful:
            o = self.mdp.obs(S, self.a_prev, self.xi, self.f)
            self._obs = self.mdp.add_noise(o) if self.randomize else o
            return self._obs
        if self._obs_state is None or self.obs_fresh.any():
            # just reset: filters start converged on the true values (accelerometer: gravity only)
            fresh = self.obs_fresh.unsqueeze(-1)
            Rs = S[1] @ self.pipe.site_rot if self.spec.sensing.imu is not None else S[1]
            gyro = (Rs.transpose(-1, -2) @ S[3].unsqueeze(-1)).squeeze(-1)
            accel = Rs[..., 2, :] * 9.81
            init = self.pipe.init_state(S, self.xi, gyro, accel)
            init["prev_raw"] = self.pipe.raw_obs(init, S, self.a_prev, self.xi, self.f)
            st = init if self._obs_state is None else {k: torch.where(fresh, init[k], x) for k, x in self._obs_state.items()}
        else:
            st = self._obs_state
        raw = self.pipe.raw_obs(st, S, self.a_prev, self.xi, self.f)
        self._obs, self._obs_state = self.pipe.observe(st, raw, noise=self.randomize, delay=self.randomize)
        self.obs_fresh[:] = False
        return self._obs

    def reset_eval_disturbances(self, seed=0, *, frames=None, common_seed=None, stream_ids=None, schedule_lengths=None):
        """Start a fresh evaluation round, including startup DR and the episode reset."""
        if not self.eval_mode:
            raise RuntimeError("reset_eval_disturbances requires eval_mode")
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        self.disturbance_audit = None
        self.done_eval.zero_()
        self.failed_eval.zero_()
        self._obs = self._obs_state = None
        self.xi.zero_()
        self.randomizer.startup(self.xi)
        self.push_timer.zero_()
        if self.push_enabled:
            self.push_timer.uniform_(*self.spec.dr.push_interval_s)
        if frames is None:
            frames = self.motion.clip_start[self.motion.clip_id[self.f]]
        self.reset(torch.arange(self.N, device=self.device), frames.clone())
        self.common_schedule = None
        if common_seed is not None:
            clips = self.motion.clip_id[frames]
            names = [self.motion.names[i] for i in clips.tolist()]
            self.common_schedule = CommonDisturbanceSchedule(
                CommonDisturbanceSchedule.stream_names(names, stream_ids),
                self.motion.clip_len[clips].tolist() if schedule_lengths is None else schedule_lengths,
                common_seed, self.spec.dr, self.device)
            if self.push_enabled:
                self.push_timer.copy_(self.common_schedule.push[:, 0, 1])
            if self.force_enabled:
                self.force_timer.copy_(self.common_schedule.force[:, 0, 1])

    def _disturbance_scale(self, ids=slice(None)):
        if not self.object_state:
            return torch.ones_like(self.push_timer[ids])
        clip = self.motion.clip_id[self.f[ids]]
        stage = self.motion.clip_stage[clip]
        present = self.motion.scenes[clip, 0].bool()
        return torch.where(present, torch.where((stage == 0) | (stage == 2), .30, .55), 1.)

    def _push(self, done: torch.Tensor) -> torch.Tensor:
        """Post-transition velocity impulse. Keep the batch fixed even when no kick is due."""
        self.push_timer.sub_(CONTROL_DT)
        if self.common_schedule is None:
            due = (self.push_timer <= 0) & ~done
            draw = torch.rand(self.N, 6, device=self.device).mul_(2).sub_(1)
            interval = torch.empty_like(self.push_timer).uniform_(*self.spec.dr.push_interval_s)
        else:
            due, interval, draw = self.common_schedule.advance("push", self.ep_step)
            self.last_kick = due
        kick = draw * self.push_limit * self._disturbance_scale()[:, None]
        if self.disturbance_audit is not None:
            self.disturbance_audit.kicks.append((due, kick))
        data, idx = self.sim.data, self.robot.indexing
        # Free-joint angular velocity is stored in local coordinates.
        quat = data.qpos[:, idx.free_joint_q_adr][:, 3:7]
        delta = torch.cat((kick[:, :3], quat_apply_inverse(quat, kick[:, 3:])), -1)
        old = data.qvel[:, idx.free_joint_v_adr]
        data.qvel[:, idx.free_joint_v_adr] = torch.where(due[:, None], old + delta, old)
        self.push_timer.copy_(torch.where(due, interval, self.push_timer))
        return due

    def _external_force(self):
        """Hold a constant horizontal force for a sampled number of control intervals."""
        c = self.spec.dr
        self.force_timer.sub_(CONTROL_DT)
        if self.common_schedule is None:
            start = self.force_timer <= 0
            interval = torch.empty_like(self.force_timer).uniform_(*c.force_interval_s)
            duration = torch.empty_like(self.force_remaining).uniform_(*c.force_duration_s)
        else:
            start, interval, values = self.common_schedule.advance("force", self.ep_step)
            duration = values[:, 0]
        self.force_timer.copy_(torch.where(start, interval, self.force_timer))
        self.force_remaining.copy_(torch.where(start, duration, self.force_remaining))
        active = self.force_remaining > 0
        if self.common_schedule is not None:
            active &= self.ep_step < self.common_schedule.steps
        scale = self._disturbance_scale()
        targets = ((self.torso_force, self.torso_body, scale * c.torso_force_n),)
        if self.object_state:
            present = self.motion.scenes[self.motion.clip_id[self.f], 0]
            targets += ((self.box_force, self.box_body, scale * present * c.box_force_n),)
        for i, (force, body, magnitude) in enumerate(targets):
            angle = (torch.empty_like(scale).uniform_(-3.14159265, 3.14159265)
                     if self.common_schedule is None else values[:, i + 1])
            xy = torch.stack((angle.cos(), angle.sin()), -1) * magnitude[:, None]
            force[:, :2].copy_(torch.where(start[:, None], xy, force[:, :2]))
            force.mul_(active[:, None])
            self.sim.data.xfrc_applied[:, body, :3] = force
        self.force_remaining.sub_(CONTROL_DT).clamp_min_(0.)
        return active

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor) -> dict:
        out = self.step_core(a)
        if self.eval_mode:
            self.failed_eval |= out["term"] & ~self.done_eval
            self.done_eval |= out["done"]
            return out
        return self.step_tail(out)

    def step_core(self, a: torch.Tensor, *, score=None, force_truncate=None, stop_remaining=None) -> dict:
        """The step up to the episode ends: no host synchronization, so it can be captured in a CUDA
        graph (train.py --collect_graph). The simulator wrapper rebinds f, ep_step and a_prev."""
        if self.pipe.stateful and self._obs is None:
            self.observe()
        o, o_state = self._obs, self._obs_state
        self._obs = None
        S = self.state()
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        target = self.default_q + xi[:, 1 : 1 + self.J] + self.alpha * a
        if self.force_enabled:
            force_active = self._external_force()
        if not self.delayed_action:
            self.robot.set_joint_position_target(target)
        for sub in range(DECIMATION):
            if self.delayed_action:
                self.robot.set_joint_position_target(torch.where((self.action_lag <= sub)[:, None], target, self.target_prev))
            self.scene.write_data_to_sim()
            self.sim.step()
            if self.eval_mode and self.substep_probe is not None:
                self.substep_probe()
            self.scene.update(PHYSICS_DT)
            if self.pipe.stateful:
                gyro, accel = self._imu_site() if self.spec.sensing.imu is not None else (None, None)
                self._obs_state = self.pipe.filter_update(self._obs_state, self.robot.data.joint_vel, gyro, accel, self.xi,
                                                          PHYSICS_DT, noise=self.randomize)  # fmt: skip
        if self.delayed_action:
            self.target_prev.copy_(target)
        S1 = self.state()
        f1 = f + 1
        if score is None:
            r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True)
            term = self.mdp.termination(S1, f1, terms=terms)
        else:
            r, term, terms = score(S1, f1, a, a_prev)
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        at_end = f1 >= clip_end
        if stop_remaining is not None:
            # Score against the last legal destination repeatedly. Keep the next source
            # at end-1 so replay's f+1 convention never enters the following clip.
            f1 = torch.where(at_end & (stop_remaining > 1), clip_end - 1, f1)
            at_end = (at_end & (stop_remaining <= 1)) | (stop_remaining == 1)
        timeout = at_end | (ep_step + 1 >= self.max_episode_steps)
        if force_truncate is not None:
            timeout = timeout | force_truncate
            term = term & ~force_truncate
        done = term | timeout
        out = {
            "s": flatten_state(S), "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms, "cut": done,
        }  # fmt: skip
        if self.pipe.stateful:
            out["o"], out["obs_state"] = o, self.pipe.pack(o_state)
        if self.push_enabled:
            out["cut"] = done | self._push(done)
        if self.force_enabled:
            out["force_active"] = force_active
            out["cut"] = out["cut"] | force_active
        # bookkeeping
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        return out

    def step_tail(self, out: dict, return_reset_ids: bool = False, curriculum_mask=None) -> dict:
        """Episode ends of a training step: bin statistics and resets of the ended episodes (host-side ids)."""
        done, term, f = out["done"], out["term"], out["f"]
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if return_reset_ids:
            out["reset_ids"] = ids
        if len(ids) > 0:
            T = self.ep_step[ids].float()
            curriculum_ids = ids if curriculum_mask is None else ids[curriculum_mask[ids]]
            if len(curriculum_ids):
                # Truncated episodes bootstrap with their mean reward.
                t = T if curriculum_mask is None else self.ep_step[curriculum_ids].float()
                ret = self.ep_ret[curriculum_ids]
                failed = term[curriculum_ids]
                boot = torch.where(failed, 0.0, (self.gamma**t) * (ret / t) / (1 - self.gamma))
                G = self.ep_disc_ret[curriculum_ids] + boot
                b = self.start_bin[curriculum_ids]
                if self.bin_fix:
                    self.bin_G.copy_(_bin_ema(self.bin_G, b, G, 0.8))
                else:
                    self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
                if self.fail_reset > 0:
                    fb = self.motion.frame_bin[f[curriculum_ids].clamp(max=self.motion.num_frames - 1)]
                    self.bin_fail.mul_(0.999)
                    if self.bin_fix:
                        self.bin_fail.copy_(_bin_ema(self.bin_fail, fb, failed.float(), 0.9))
                    else:
                        self.bin_fail.index_put_((fb,), 0.9 * self.bin_fail[fb] + 0.1 * failed.float())
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * self.mdp.step_reward_limit(f[ids]))
            self.reset(ids)
        return out
