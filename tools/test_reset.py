"""Check that state() reflects a reset immediately (no stale data)."""
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
parser = argparse.ArgumentParser(); parser.add_argument("--robot", type=str, default="g1"); args = parser.parse_args()
import torch
if not torch.cuda.is_available():
    os.environ.setdefault("WARP_CACHE_PATH", str(Path(tempfile.gettempdir()) / f"blink-warp-{os.getuid()}"))
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, unflatten_state
from blinkmimic.motion import MotionLib
from blinkmimic.robot import get_robot
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
robot = get_robot(args.robot)
kin = Kinematics(robot, dev)
if dev == "cpu" and args.robot == "g1" and not any(Path(robot.motion_dir).glob(robot.motion_glob)):
    # Carry-only workspaces ship G1 locomotion tracks in NPZ instead of LAFAN CSV.
    root = Path(__file__).resolve().parents[1] / "box_carry_three_stage_v2/augmented_zero_stand_v2/04_locomotion/train"

    def load_walk(path):
        with np.load(path) as data:
            return data["root_pos"], data["root_quat"][:, [3, 0, 1, 2]], data["dof_pos"], float(data["fps"])

    files = []
    for path in sorted(root.glob("*.npz")):
        if len(load_walk(path)[0]) > 201:
            files.append(str(path))
        if len(files) == 4:
            break
    print("CPU reset using G1 locomotion clips", len(files))
    motion = MotionLib(files, kin, dev, load_walk)
else:
    motion = MotionLib.from_dir(robot.motion_dir, robot, kin, dev)
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot.sensing)
env = TrackingSim(make_sim(robot), 64, robot, motion, mdp, dev, eval_mode=True)
ids = torch.arange(64, device=dev)
# Evaluation does not auto-reset. Keep all 30 warm-up steps inside the clip.
env.reset(ids, motion.clip_start[ids % len(motion.names)])
for _ in range(30):
    env.step(torch.zeros(64, robot.num_joints, device=dev))
fr = motion.clip_start[ids % len(motion.names)] + 200
env.reset(ids, fr)
S = env.state(); ref = motion.ref_state(fr)
print("no refresh:", [round((a - b).abs().max().item(), 4) for a, b in zip(S, ref)])
env.refresh()
S = env.state()
print("after refresh:", [round((a - b).abs().max().item(), 4) for a, b in zip(S, ref)])
out = env.step(torch.zeros(64, robot.num_joints, device=dev))
print("step s vs ref:", [round((a - b).abs().max().item(), 4) for a, b in zip(unflatten_state(out["s"]), ref)])
