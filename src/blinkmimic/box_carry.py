"""Five-stage G1 references and the corresponding MuJoCo box and supports."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg

from .table_geom import DEFAULT_SLAB, TableSpec, reference_table_spec
from .cmd_gen import CommandLib, reference_modes, zero_start_frames
from .dr import DomainRandCfg
from .motion import CONTROL_DT, MotionLib
from .robot import RobotSpec, get_robot
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, yaw_mat

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOTIONS = ROOT / "box_carry_three_stage_v2" / "augmented"
CARRY_ASSET = ROOT / "data" / "g1_carry" / "g1_29dof.xml"
STAGES = ("01_approach_lift", "02_carry_move", "03_lower_place", "04_locomotion", "05_stand_up")
ZERO_STAND_STAGE = "05_zero_stand"
STAGE_SLOT = {**{s: i for i, s in enumerate(STAGES)}, ZERO_STAND_STAGE: 4}
CARRY_LEG_BODIES = ("left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link")
CARRY_TERMINATION_BODIES = ("torso_link", *CARRY_LEG_BODIES, "left_palm_link", "right_palm_link")
TABLE_HALF_SIZE = DEFAULT_SLAB  # compatibility for synthetic scenes
BOX_MASS = 2.0
DR_PROFILES = ("base", "deploy_v1")
PARK_POSITION = (100.0, 100.0, 1.0)
BOX_FEATURE_DIM = 25  # presence, pose (3+6), velocities (3+3), half size (3), table centers (6)
OMNICONTACT_JOINTS = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint", "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)


def stage_index(stage: str) -> int:
    return STAGE_SLOT[stage]


def parse_has_box(row: dict) -> bool:
    flag = (row.get("has_box") or "").strip().lower()
    return flag in ("true", "1", "yes") if flag else stage_index(row["stage"]) < 3


def resolve_parent_captures(manifest_path):
    """Map clip_npz to original capture, irrespective of split or manifest order."""
    with Path(manifest_path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {row["clip_npz"]: row for row in rows}
    if len(index) != len(rows) or not all(key.strip() for key in index):
        raise ValueError("duplicate or missing clip_npz")
    parents = {}

    def resolve(key, visiting):
        if key in parents:
            return parents[key]
        if key in visiting or key not in index:
            raise ValueError(f"missing or cyclic parent clip {key!r} in {visiting}")
        row = index[key]
        if row["stage"] == ZERO_STAND_STAGE:
            capture = resolve((row.get("source_npz") or "").strip(), visiting | {key})
        else:
            capture = (row.get("capture_id") or "").strip()
        if not capture:
            raise ValueError(f"missing parent capture for {key}")
        parents[key] = capture
        return capture

    for key in index:
        resolve(key, set())
    zero = [parents[k] for k, row in index.items() if row["stage"] == ZERO_STAND_STAGE]
    return parents, dict(rows=len(rows), parent_groups=len(set(parents.values())),
                         zero_rows=len(zero), zero_parent_groups=len(set(zero)))


def verify_disjoint_parent_splits(rows_by_split, parent_map):
    owners = {}
    for split, rows in rows_by_split.items():
        for row in rows:
            key = row if isinstance(row, str) else row["clip_npz"]
            capture = parent_map.get(key)
            if not capture or not capture.strip():
                raise ValueError(f"unresolved parent for {key}")
            owners.setdefault(capture, set()).add(split)
    leaks = sorted(key for key, splits in owners.items() if len(splits) > 1)
    if leaks:
        raise ValueError(f"parent capture leakage: {leaks}")


def reference_tables(row, data):
    return reference_table_spec(row, data).center


def task_robot(name: str, task: str, *, dr_profile: str = "base") -> RobotSpec:
    if dr_profile not in DR_PROFILES or (dr_profile != "base" and task != "box_carry"):
        raise ValueError(f"Unsupported dr_profile={dr_profile!r} for {task}")
    robot = get_robot(name)
    if task == "tracking":
        return robot
    if task != "box_carry" or name != "g1":
        raise ValueError(f"Unsupported task {task!r} for robot {name!r}")
    if not CARRY_ASSET.is_file():
        raise FileNotFoundError(f"Missing {CARRY_ASSET}; run python tools/prepare_box_carry_assets.py")

    def spec():
        model = mujoco.MjSpec.from_file(str(CARRY_ASSET))
        for element in [*model.actuators, *model.keys]:
            model.delete(element)
        model.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
        return model

    def robot_cfg():
        return replace(robot.robot_cfg(), spec_fn=spec)

    if dr_profile == "deploy_v1":
        dr = DomainRandCfg(
            friction_range=(.25, 1.35), joint_offset={".*": .02},
            com_mass_range=(.85, 1.20), link_mass_range=(.85, 1.15),
            solref_geoms=".*_foot_sphere_[1-4]", solref_timeconst=(.01, .03), solref_dampratio=(.8, 1.2),
            pd_gain_scale=((tuple(range(29)), (.85, 1.15), (.80, 1.25)),),
            armature_range=(.90, 1.15), damping_range=(.75, 1.35), effort_scale_range=(.80, 1.00),
            box_mass_range=(.8, 4.5), box_friction_range=(.45, 1.35), table_friction_range=(.40, 1.20),
            box_com_frac=.15, action_delay_substeps=4,
            push_interval_s=(4., 8.), push_velocity=(.45, .45, .08, .35, .35, .35),
            force_interval_s=(6., 12.), force_duration_s=(.3, .7), torso_force_n=30., box_force_n=8.,
            sensor_imu_tilt=.03, sensor_gyro_bias=.015, sensor_obs_delay_prob=.25, sensor_drop_prob=.03,
            depth_delay_max_steps=3, depth_hold_prob=.40,
            clutter_count=6, cam_pos_jitter_m=.015, cam_rot_jitter_deg=2., depth_bg_clutter_prob=.25,
        )
        robot = replace(robot, dr=dr, com_range=((-0.03, .03), (-.05, .05), (-.05, .05)))
    bodies = tuple(name.replace("wrist_yaw", "palm") for name in robot.tracked_bodies)
    return replace(robot, mjcf_path=str(CARRY_ASSET), robot_cfg=robot_cfg, tracked_bodies=bodies,
                   motion_dir=str(DEFAULT_MOTIONS), njmax=2000, nconmax=128)


def scene_entities(clutter_count: int = 0) -> dict[str, EntityCfg]:
    def box():
        return mujoco.MjSpec.from_string(f"""<mujoco><worldbody><body name="box" pos="0 0 .3">
          <freejoint name="box_joint"/><geom name="box_geom" type="box" size=".15 .15 .15" mass="{BOX_MASS}"
          contype="4" conaffinity="91" friction="1 .005 .0001" condim="4" rgba=".8 .55 .25 1"/>
          </body></worldbody></mujoco>""")

    def table(part="slab"):
        size = " ".join(map(str, TABLE_HALF_SIZE))
        return mujoco.MjSpec.from_string(f"""<mujoco><worldbody><body name="table" mocap="true" pos="0 0 -5">
          <geom name="{part}" type="box" size="{size}" contype="8" conaffinity="22" condim="1"
          friction="1 .005 .0001" rgba=".3 .5 .6 1"/></body></worldbody></mujoco>""")

    def clutter(cylinder):
        shape, size = ("cylinder", ".10 .25") if cylinder else ("box", ".12 .12 .25")
        return mujoco.MjSpec.from_string(f"""<mujoco><worldbody><body name="prop" mocap="true" pos="100 100 -5">
          <geom name="visual" type="{shape}" size="{size}" contype="0" conaffinity="0" group="0"/>
          </body></worldbody></mujoco>""")

    entities = {"box": EntityCfg(spec_fn=box), "table1": EntityCfg(spec_fn=table), "table2": EntityCfg(spec_fn=table)}
    for name in ("table1_pedestal", "table2_pedestal"):
        entities[name] = EntityCfg(spec_fn=lambda: table("pedestal"))
    for i in range(clutter_count):
        entities[f"clutter_{i}"] = EntityCfg(spec_fn=lambda cylinder=i % 2 == 1: clutter(cylinder))
    return entities


def task_motion(task, motion_dir, robot, kin, device, *, with_commands=False, cmd_dim: int = 7,
                safe_yaw_cmd: bool = False, split: str | tuple[str, ...] = "train"):
    directory = motion_dir or robot.motion_dir
    if task == "box_carry":
        return CarryMotionLib(directory, kin, device, robot.joint_names, with_commands=with_commands, cmd_dim=cmd_dim,
                              safe_yaw_cmd=safe_yaw_cmd, split=split)
    if split != "train":
        raise ValueError("split selection requires box_carry")
    if with_commands:
        raise ValueError("Expert commands require the box_carry task")
    return MotionLib.from_dir(directory, robot, kin, device)


class CarryMotionLib(MotionLib):
    object_state = True

    def __init__(self, directory, kin, device, joint_names, *, with_commands=False, cmd_dim: int = 7,
                 safe_yaw_cmd: bool = False, split: str | tuple[str, ...] = "train"):
        root = Path(directory)
        with (root / "manifest.csv").open(newline="") as manifest:
            rows = list(csv.DictReader(manifest))
        if {STAGES[4], ZERO_STAND_STAGE} <= {row["stage"] for row in rows}:
            raise ValueError("manifest cannot mix 05_stand_up and 05_zero_stand")
        selected = {x.strip() for x in (split.split(",") if isinstance(split, str) else split)}
        if not selected or selected - {"train", "val", "test", "all"}:
            raise ValueError(f"invalid split {split!r}")
        rows = [row for row in rows if ("all" in selected or row["split"] in selected) and row["stage"] in STAGE_SLOT]
        if not rows:
            raise ValueError(f"no carry clips for split {split!r}")
        self.loaded_split_counts = dict(Counter(row["split"] for row in rows))
        rows.sort(key=lambda row: (row["stage"], row["clip_npz"]))
        records = {str(root / row["clip_npz"]): row for row in rows}
        if len(records) != len(rows):
            raise ValueError("duplicate clip_npz in selected splits")
        joint_order = [OMNICONTACT_JOINTS.index(name) for name in joint_names]
        lo, hi = kin.q_lo.cpu().numpy(), kin.q_hi.cpu().numpy()
        box_states, scenes, specs = [], [], []
        mode_ids = []

        def load_reference(path):
            row = records[path]
            has_box = parse_has_box(row)
            with np.load(path, allow_pickle=False) as data:
                fps = float(data["fps"].item())
                if has_box:
                    pos, quat = data["base_pos_w"], data["base_quat_w"]
                    joints = data["joint_pos"][:, joint_order]
                else:
                    pos, quat = data["root_pos"], data["root_quat"][:, [3, 0, 1, 2]]
                    joints = data["dof_pos"]
                n = len(pos)
                if fps != 1 / CONTROL_DT or n < 2 or n != int(row["output_frames"]):
                    raise ValueError(f"Expected {row['output_frames']} reference frames at 50 Hz in {path}")
                if joints.shape != (n, len(joint_names)) or pos.shape != (n, 3) or quat.shape != (n, 4):
                    raise ValueError(f"Unexpected G1 state shape in {path}")
                if has_box:
                    # The NPZ quaternion already includes the geometry rotation.
                    box = np.concatenate(tuple(data[key] for key in
                                               ("object_pos_w", "object_quat_w", "object_lin_vel_w", "object_ang_vel_w")), -1)
                    half = data["carry_box_selected_size_cm"] / 200.0
                else:
                    box = np.zeros((n, 13), dtype=np.float32)
                    box[:, 3] = 1.0
                    half = np.zeros(3, dtype=np.float32)
                specs.append(reference_table_spec(row, data))
                tables = specs[-1].center
                if with_commands:
                    mode_ids.append(torch.from_numpy(reference_modes(row, data, n)))
            if box.shape != (n, 13) or not all(np.isfinite(a).all() for a in (pos, quat, joints, box, half, tables)):
                raise ValueError(f"Invalid state or scene data in {path}")
            if has_box and (half.shape != (3,) or np.any(half <= 0)):
                raise ValueError(f"Invalid box dimensions in {path}")
            box_states.append(torch.as_tensor(box, dtype=torch.float32))
            scenes.append(np.concatenate(([has_box], half, tables.ravel())))
            # Build the FK, velocities and action targets from the same feasible joint angles.
            return pos, quat, np.clip(joints, lo, hi), fps

        super().__init__(list(records), kin, device, load_reference)
        self.stages = [row["stage"] for row in records.values()]
        self.clip_stage = torch.tensor([stage_index(stage) for stage in self.stages], device=device)
        self.stage_names = (*STAGES[:4], ZERO_STAND_STAGE if ZERO_STAND_STAGE in self.stages else STAGES[4])
        self.is_recovery_stage = torch.tensor([stage == STAGES[4] for stage in self.stages], device=device)
        self.place_clips = self.clip_stage == STAGES.index("03_lower_place")
        self.names = [f"{stage}/{name}" for stage, name in zip(self.stages, self.names)]
        self.table_meta = TableSpec.stack(specs, device)
        from .self_collision import SelfCollisionModel, carry_model
        from .table_geom import RobotTableSampler
        model = carry_model()
        self.self_col_model = SelfCollisionModel(kin, model)
        self.table_sampler = RobotTableSampler(kin, model)
        with torch.no_grad():
            self.ref_self_pen = self.q.new_empty(self.num_frames, len(self.self_col_model.pairs) - self.self_col_model.n_h)
            self.ref_table_pen = self.q.new_empty(self.num_frames)
            # Avoid 76-thread OpenMP barrier thrashing on small (2048, 22, 12, 3) CPU witness tensors.
            prev_threads = torch.get_num_threads()
            cap_threads = str(device) == "cpu" and prev_threads > 8
            if cap_threads:
                torch.set_num_threads(8)
            try:
                for start in range(0, self.num_frames, 2048):
                    sl = slice(start, start + 2048)
                    bp, bR = kin.forward(self.root_p[sl], self.root_R[sl], self.root_v[sl], self.root_w[sl],
                                         self.q[sl], self.qd[sl], all_bodies=True)[:2]
                    self.ref_self_pen[sl] = self.self_col_model.tier_r_penetrations(bp, bR)
                    meta = self.table_meta[self.clip_id[sl]]
                    self.ref_table_pen[sl] = self.table_sampler.penetration(bp, bR, meta)
            finally:
                if cap_threads:
                    torch.set_num_threads(prev_threads)
        self.scenes = torch.as_tensor(np.stack(scenes), dtype=torch.float32, device=device)
        box = torch.cat(box_states).to(device)
        self.box_pos, quat, self.box_lin_vel, self.box_ang_vel = box.split((3, 4, 3, 3), -1)
        self.box_rot = quat_to_mat(quat)
        self.commands = (CommandLib(self, torch.cat(mode_ids), cmd_dim=cmd_dim, safe_yaw_cmd=safe_yaw_cmd)
                         if with_commands else None)
        self.empty_arm_rest_q = self._empty_arm_rest(joint_names)
        if with_commands:
            self.recovery_complete = torch.tensor(
                [(row.get("recovery_complete") or "").strip().lower() == "true" for row in records.values()],
                device=device,
            )

    def _empty_arm_rest(self, joint_names):
        """Mirror the median pose of empty stands, excluding the braking prefix."""
        empty = (self.clip_stage == 4) & ~self.is_recovery_stage & ~self.scenes[:, 0].bool()
        frames = torch.arange(self.num_frames, device=self.q.device)
        mask = empty[self.clip_id] & (frames >= zero_start_frames(self)[self.clip_id])
        if not mask.any():
            return None
        arm_idx = [i for i, name in enumerate(joint_names)
                   if any(part in name for part in ("shoulder", "elbow", "wrist"))]
        positions = {joint_names[i]: j for j, i in enumerate(arm_idx)}
        median = self.q[mask][:, arm_idx].median(dim=0).values
        sym = torch.empty_like(median)
        for name, left in positions.items():
            if name.startswith("left_"):
                right = positions[name.replace("left_", "right_", 1)]
                sign = -1 if "roll" in name or "yaw" in name else 1
                sym[left] = .5 * (median[left] + sign * median[right])
                sym[right] = sign * sym[left]
        return sym.detach().clone()

    def scene(self, f):
        """Per-clip presence, half size and two support centers."""
        return self.scenes[self.clip_id[f]]

    def walking_clip_indices(self) -> tuple[int, ...]:
        walking = []
        for clip, (stage, name) in enumerate(zip(self.stages, self.names)):
            action = name.casefold().replace("-", "_").replace(" ", "_")
            if stage == STAGES[3] and "run" not in action and ("walk" in action or "side_step" in action):
                walking.append(clip)
        return tuple(walking)

    def running_clip_indices(self) -> tuple[int, ...]:
        return tuple(clip for clip, (stage, name) in enumerate(zip(self.stages, self.names))
                     if stage == STAGES[3] and "run" in name.casefold())

    def box_state(self, f):
        return self.box_pos[f], self.box_rot[f], self.box_lin_vel[f], self.box_ang_vel[f]

    def ref_state(self, f):
        return super().ref_state(f) + self.box_state(f)

    def goal_dim(self, K):
        return super().goal_dim(K) + 15 * K + 1

    def goal(self, f, K):
        base = super().goal(f, K)
        heading_t = yaw_mat(self.root_R[f]).transpose(-1, -2).unsqueeze(-3)
        pos, rot, vel, omega = self.box_state(self.future_frames(f, K))
        box = torch.cat((mv3(heading_t, pos - self.root_p[f].unsqueeze(-2)), mat_to_6d(mm3(heading_t, rot)),
                         mv3(heading_t, vel), mv3(heading_t, omega)), -1)
        presence = self.scene(f)[..., :1]
        return torch.cat((base, presence, torch.where(presence.bool(), box.flatten(-2), 0.0)), -1)


def mask_box_state(box, present):
    """Canonical storage for an absent box: zero translation/velocity and a valid identity rotation."""
    pos, rot, vel, omega = box
    present = present.unsqueeze(-1)
    eye = torch.eye(3, device=rot.device, dtype=rot.dtype)
    return (torch.where(present, pos, 0.0), torch.where(present.unsqueeze(-1), rot, eye),
            torch.where(present, vel, 0.0), torch.where(present, omega, 0.0))


def box_features(S, scene):
    heading_t = yaw_mat(S[1]).transpose(-1, -2)
    pos, rot, vel, omega = S[6:]
    presence, half, tables = scene.split((1, 3, 6), -1)
    table_delta = tables.unflatten(-1, (2, 3)) - S[0].unsqueeze(-2)
    relative = mv3(heading_t.unsqueeze(-3), table_delta)
    relative_tables = torch.where(tables.unflatten(-1, (2, 3))[..., 2:] > 0, relative, 0.).flatten(-2)
    features = torch.cat((mv3(heading_t, pos - S[0]), mat_to_6d(mm3(heading_t, rot)),
                          mv3(heading_t, vel), mv3(heading_t, omega), half, relative_tables), -1)
    return torch.cat((presence, torch.where(presence.bool(), features, 0.0)), -1)
