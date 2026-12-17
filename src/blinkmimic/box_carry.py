"""Five-stage G1 references and the corresponding MuJoCo box and supports."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg

from .cmd_gen import CommandLib, reference_modes
from .motion import CONTROL_DT, MotionLib
from .robot import RobotSpec, get_robot
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, yaw_mat

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOTIONS = ROOT / "box_carry_three_stage_v2" / "augmented"
CARRY_ASSET = ROOT / "data" / "g1_carry" / "g1_29dof.xml"
STAGES = ("01_approach_lift", "02_carry_move", "03_lower_place", "04_locomotion", "05_stand_up")
CARRY_TERMINATION_BODIES = (
    "torso_link", "left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link",
    "left_palm_link", "right_palm_link",
)
TABLE_HALF_SIZE = (0.2, 0.2, 0.01)
BOX_MASS = 2.0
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


def task_robot(name: str, task: str) -> RobotSpec:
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
        # Collision bits are ground=1, robot=2, box=4, supports=8.
        for geom in model.geoms:
            if geom.contype or geom.conaffinity:
                geom.contype, geom.conaffinity = 2, 1 | 4
        return model

    def robot_cfg():
        return replace(robot.robot_cfg(), spec_fn=spec)

    bodies = tuple(name.replace("wrist_yaw", "palm") for name in robot.tracked_bodies)
    return replace(robot, mjcf_path=str(CARRY_ASSET), robot_cfg=robot_cfg, tracked_bodies=bodies,
                   motion_dir=str(DEFAULT_MOTIONS), njmax=1000, nconmax=256)


def scene_entities() -> dict[str, EntityCfg]:
    def box():
        return mujoco.MjSpec.from_string(f"""<mujoco><worldbody><body name="box" pos="0 0 .3">
          <freejoint name="box_joint"/><geom name="box_geom" type="box" size=".15 .15 .15" mass="{BOX_MASS}"
          contype="4" conaffinity="11" friction="1 .005 .0001" condim="4" rgba=".8 .55 .25 1"/>
          </body></worldbody></mujoco>""")

    def table():
        size = " ".join(map(str, TABLE_HALF_SIZE))
        return mujoco.MjSpec.from_string(f"""<mujoco><worldbody><body name="table" mocap="true" pos="0 0 -5">
          <geom name="slab" type="box" size="{size}" contype="8" conaffinity="4"
          friction="1 .005 .0001" rgba=".3 .5 .6 1"/></body></worldbody></mujoco>""")

    return {"box": EntityCfg(spec_fn=box), "table1": EntityCfg(spec_fn=table), "table2": EntityCfg(spec_fn=table)}


def task_motion(task, motion_dir, robot, kin, device, *, with_commands=False, cmd_dim: int = 7):
    directory = motion_dir or robot.motion_dir
    if task == "box_carry":
        return CarryMotionLib(directory, kin, device, robot.joint_names, with_commands=with_commands, cmd_dim=cmd_dim)
    if with_commands:
        raise ValueError("Expert commands require the box_carry task")
    return MotionLib.from_dir(directory, robot, kin, device)


class CarryMotionLib(MotionLib):
    object_state = True

    def __init__(self, directory, kin, device, joint_names, *, with_commands=False, cmd_dim: int = 7):
        root = Path(directory)
        with (root / "manifest.csv").open(newline="") as manifest:
            rows = [row for row in csv.DictReader(manifest) if row["split"] == "train" and row["stage"] in STAGES]
        rows.sort(key=lambda row: (row["stage"], row["clip_npz"]))
        records = {str(root / row["clip_npz"]): row for row in rows}
        joint_order = [OMNICONTACT_JOINTS.index(name) for name in joint_names]
        lo, hi = kin.q_lo.cpu().numpy(), kin.q_hi.cpu().numpy()
        box_states, scenes = [], []
        mode_ids = []

        def load_reference(path):
            row = records[path]
            has_box = row["stage"] in STAGES[:3]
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
                    tables = np.stack((data["table1_pos_w"][0], data["table2_pos_w"][0]))
                    if row["support_surface_assignment"] == "box_bottom_minus_median_gap_nearest_recorded_table2":
                        tables[1, :2] = box[-1, :2]
                        tables[1, 2] = float(row["support_surface_z_m"]) - TABLE_HALF_SIZE[2]
                else:
                    box = np.zeros((n, 13), dtype=np.float32)
                    box[:, 3] = 1.0
                    half = np.zeros(3, dtype=np.float32)
                    tables = np.zeros((2, 3), dtype=np.float32)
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
        self.clip_stage = torch.tensor([STAGES.index(stage) for stage in self.stages], device=device)
        self.place_clips = self.clip_stage == STAGES.index("03_lower_place")
        self.names = [f"{stage}/{name}" for stage, name in zip(self.stages, self.names)]
        self.scenes = torch.as_tensor(np.stack(scenes), dtype=torch.float32, device=device)
        box = torch.cat(box_states).to(device)
        self.box_pos, quat, self.box_lin_vel, self.box_ang_vel = box.split((3, 4, 3, 3), -1)
        self.box_rot = quat_to_mat(quat)
        self.commands = CommandLib(self, torch.cat(mode_ids), cmd_dim=cmd_dim) if with_commands else None
        if with_commands:
            self.recovery_complete = torch.tensor(
                [(row.get("recovery_complete") or "").strip().lower() == "true" for row in records.values()],
                device=device,
            )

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
    relative_tables = mv3(heading_t.unsqueeze(-3), table_delta).flatten(-2)
    features = torch.cat((mv3(heading_t, pos - S[0]), mat_to_6d(mm3(heading_t, rot)),
                          mv3(heading_t, vel), mv3(heading_t, omega), half, relative_tables), -1)
    return torch.cat((presence, torch.where(presence.bool(), features, 0.0)), -1)
