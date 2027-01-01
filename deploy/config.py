"""Fixed SDK order and motor contract, shared by both processes and the exporter."""
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/g1_student_v4_9450.onnx"
CONFIG = ROOT / "configs/g1_box_carry_sim2sim.yaml"
MODES = {"hardware_500hz": 500, "train_parity_200hz": 200}
SCENES = ("table_carry", "floor_box", "empty", "multi_box", "box_34_30_29", "long_table")
BOX_PRESET_NAMES = ("default", "small", "wide", "tall", "large", "box34_w30", "box34_w34", "box34_w29")
TABLE_PRESET_NAMES = ("default", "low", "mid_low", "mid_high", "high")


def config(path=CONFIG):
    return yaml.safe_load(Path(path).read_text())


def bilateral(parts):
    return [side + "_" + part for side in ("left", "right") for part in parts.split()]


G1_JOINT_NAMES = [name + "_joint" for name in (
    bilateral("hip_pitch hip_roll hip_yaw knee ankle_pitch ankle_roll")
    + ["waist_yaw", "waist_roll", "waist_pitch"]
    + bilateral("shoulder_pitch shoulder_roll shoulder_yaw elbow wrist_roll wrist_pitch wrist_yaw"))]
Q0 = np.array([-.312, 0, 0, .669, -.363, 0] * 2 + [0.] * 3
              + [.2, .2, 0, .6, 0, 0, 0, .2, -.2, 0, .6, 0, 0, 0])
A, B, C, D = .003609725, .010177520, .025101925, .00425
ARMATURE = np.array([B, C, B, C, 2*A, 2*A]*2 + [B, 2*A, 2*A] + ([A]*5 + [D]*2)*2)
EFFORT = np.array([105., 150, 95, 155, 55, 55]*2 + [95, 60, 60] + ([32]*4 + [30, 7, 7])*2)
KP = np.array([75., 110, 55, 140, 38, 38]*2 + [65, 55, 55] + ([35]*4 + [25, 18, 18])*2)
KD = np.array([4., 6.5, 3.2, 7.5, 2.2, 2.2]*2 + [3.5, 3, 3] + ([1.8]*4 + [1.4, 1.1, 1.1])*2)
SCALE = np.array([.35, .34, .43, .28, .36, .36]*2 + [.37, .27, .27] + ([.23]*4 + [.30, .097, .097])*2)
MOTORS = dict(default_joint_pos=Q0, joint_stiffness=KP, joint_damping=KD,
              effort_limit=EFFORT, action_scale=SCALE, armature=ARMATURE)


def arguments(role):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--transport", choices=["tcp", "unix", "inproc"], default="inproc" if role == "local" else "tcp")
    p.add_argument("--endpoint")
    p.add_argument("--scene", choices=SCENES)
    p.add_argument("--box-preset", choices=BOX_PRESET_NAMES)
    p.add_argument("--table-preset", choices=TABLE_PRESET_NAMES)
    p.add_argument("--physics-mode", choices=MODES)
    p.add_argument("--headless", action="store_true")
    if role != "controller":
        p.add_argument("--viewer", choices=["control", "native"], default="control",
                       help="robot hotkeys in control view, terminal-only control with native MuJoCo UI")
    p.add_argument("--input-type", choices=["keyboard", "none"], default="keyboard")
    p.add_argument("--onnx", type=Path, default=MODEL)
    p.add_argument("--auto-engage", action="store_true")
    p.add_argument("--log-dir", type=Path)
    p.add_argument("--safety-harness", action="store_true")
    p.add_argument("--scripted-demo", choices=["empty_stand", "full_cycle", "estop"])
    args = p.parse_args()
    args.root = ROOT
    if (role == "local") != (args.transport == "inproc") or (args.scripted_demo and role != "local"):
        p.error("use deploy.run_sim2sim for inproc and scripted demos, tcp/unix for separate peers")
    cfg = config(args.config)
    if role != "controller":
        cfg["viewer"] = args.viewer
    if args.scene:
        cfg["scene"] = args.scene
    elif args.scripted_demo == "empty_stand":
        cfg["scene"] = "empty"
    if args.physics_mode:
        cfg["physics_mode"] = args.physics_mode
    if args.safety_harness:
        cfg["gantry"]["safety_harness"] = True
    if args.box_preset or args.table_preset:
        from deploy.sim.scene_builder import BOX_PRESETS, TABLE_PRESETS
        if args.box_preset:
            preset = BOX_PRESETS[args.box_preset]
            cfg["box"] = dict(preset=args.box_preset, half_size=list(preset["half_size"]),
                              mass=float(preset["mass"]), rgba=list(preset["rgba"]))
        if args.table_preset:
            cfg["table"] = dict(preset=args.table_preset, heights=list(TABLE_PRESETS[args.table_preset]))
    if cfg["rates"]["policy"] != 50:
        p.error("the exported history and planner require 50 Hz")
    return args, cfg
