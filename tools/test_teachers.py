"""CPU checks for the archived teacher configs, assets and evaluated models."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from blinkmimic.box_carry import task_robot
from blinkmimic.dr import XiLayout
from blinkmimic.kinematics import Kinematics
from blinkmimic.networks import Critic, WorldModel
from blinkmimic.teacher_route_a import validate_teacher_source_gate
from blinkmimic.tri_latent import ReconstructionHeads, TriLatentPolicy, tri_world_kwargs
from blinkmimic.tri_training import checkpoint_xi_slices, load_warm_start_teacher
from scripts.teacher import NAMES, ROOT, evaluations, training


def parsed(module, argv):
    # Stop before importing the simulator or allocating CUDA tensors.
    path = ROOT / "src" / "blinkmimic" / (module + ".py")
    source = path.read_text().split("\nimport mujoco\n", 1)[0]
    if module == "evaluate":
        source = source.split("args = parser.parse_args()", 1)[0] + "args = parser.parse_args()"
    scope = {"__file__": str(path)}
    with patch.object(sys, "argv", [module, *argv]):
        exec(compile(source, str(path), "exec"), scope)
    return vars(scope["args"])


class ArchivedTeachers(unittest.TestCase):
    def test_motion_files(self):
        shared = ROOT / "box_carry_three_stage_v2"
        for name in ("augmented_zero_stand", "augmented_zero_stand_v2"):
            folder = shared / name
            with (folder / "manifest.csv").open() as stream:
                files = [row["clip_npz"] for row in csv.DictReader(stream) if row["split"] == "train"]
            self.assertEqual(len(files), 1062)
            self.assertEqual(len(set(files)), 1062)
            for file in files:
                p = (folder / file).resolve(strict=True)
                self.assertTrue(p.is_relative_to(shared) and p.is_file())

    def test_configs_and_pairing(self):
        audits = {}
        for name in NAMES:
            folder = ROOT / "teachers" / name
            cfg = json.loads((folder / "args.json").read_text())
            actual = parsed("train", training(cfg, "logs/test")[2:])
            for key, value in cfg.items():
                if key == "motion_dir":
                    value = str(ROOT / value)
                self.assertEqual(actual[key], value, (name, key))
            ev = json.loads((folder / "evaluation.json").read_text())
            self.assertEqual(ev["iteration"], cfg["iterations"])
            jobs = list(evaluations(folder, Path("out"), folder / "weights.pt"))
            self.assertEqual(len(jobs), 4)
            for job in jobs[:3]:
                args = parsed("evaluate", job[2:])
                self.assertEqual((args["seed"], args["repeats"], args["common_disturbance_seed"]), (42, 3, 42))
                label = Path(args["output"]).stem
                score = ev["scores"][label]
                self.assertEqual((score["n_clips"], score["n_rollouts"], score["nonfinite_failed"]), (1062, 3186, 0))
                self.assertEqual(score["audit_sha256"], audits.setdefault(label, score["audit_sha256"]))
            self.assertEqual(set(ev["torque_5ms"]), {"loaded05", "02_carry_move"})

    def test_strict_load_and_warm_start(self):
        robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
        kin, layout = Kinematics(robot, "cpu"), XiLayout(robot, "cpu")
        for name, it, dim in (("old", 8000, 2), ("v3a", 3500, 4), ("joint16", 8000, 16)):
            folder = ROOT / "teachers" / name
            path = folder / "weights.pt"
            meta = json.loads((folder / "provenance.json").read_text())
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), meta["weights_sha256"])
            ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            validate_teacher_source_gate(ck)
            cfg = ck["args"]
            self.assertEqual(cfg, json.loads((folder / "args.json").read_text()))
            self.assertEqual((ck["iteration"], ck["nonfinite"]), (it, 0))
            self.assertEqual(ck["wm"]["wrist_head.3.weight"].shape[0], dim)
            self.assertEqual(checkpoint_xi_slices(ck), layout.slices)
            pi = TriLatentPolicy(cfg["hist"], cfg["tri_variant"])
            dec = ReconstructionHeads(cfg["hist"], cfg["tri_variant"])
            wm = WorldModel(robot.num_joints, layout.dim, use_prev_action=robot.has_action_delay,
                            hidden=tuple(map(int, cfg["wm_hidden"].split(","))), structured=cfg["wm_structured"],
                            object_state=True, joint_wrist_contact=cfg.get("wm_joint_wrist_contact", False),
                            joint_contact_modes=cfg.get("wm_joint_contact_modes", False),
                            **tri_world_kwargs(cfg["tri_variant"], kin))
            size = ck["critic"]["norm.mean"].numel()
            critic, failure = Critic(size), Critic(size)
            for key, model in (("pi", pi), ("decoders", dec), ("wm", wm), ("critic", critic), ("fail_head", failure)):
                model.load_state_dict(ck[key], strict=True)
            if name == "old":
                old = ck
            if name == "v3a":
                load_warm_start_teacher(old, pi, dec, wm, critic, failure, checkpoint_xi_slices(old), layout.slices)


if __name__ == "__main__":
    unittest.main()
