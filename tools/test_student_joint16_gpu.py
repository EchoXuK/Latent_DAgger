"""Opt-in Joint16 distillation smoke test. Run from the repo with PYTHONPATH=src.

Use trainreg run -- .venv/bin/python tools/test_student_joint16_gpu.py NEW_DIR --confirm-registered
on a selected GPU. Without --confirm-registered this only verifies existing outputs.
The stage fixtures exercise optimizer paths, not the policy's eligibility to advance.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from blinkmimic.alternating import GateController


def read(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def run(root):
    root.mkdir(parents=True, exist_ok=False)

    def train(name, *args):
        subprocess.run(["bash", "scripts/train.sh", str(root / name), *args],
                       env=dict(os.environ, PYTHON=sys.executable), check=True)
        return root / name / "last.pt"

    start = train("fresh", "--preset", "alternating_p2_deploy", "--num_envs", "1024",
                  "--buffer_steps", "80", "--warmup_steps", "64", "--wm_batch", "256",
                  "--pi_batch", "256", "--depth_chunk", "512", "--iterations", "4", "--joint_decay_end", "8500")
    resumed = train("resume", "--resume", str(start), "--iterations", "6")
    for stage in (1.5, 2, 3):
        # Stages 1.5 and 2 fork from the same fresh student. Stage 3 must also
        # restore populated WM, actor, and critic optimizers from the Stage 2 run.
        ck = read(resumed if stage != 3 else root / "fixture_s2/last.pt")
        gate = GateController(**ck["gate"])
        gate._move(stage, 0, ck["iteration"], "isolated functional test")
        fixture = root / f"fixture_s{stage}_input.pt"
        with fixture.open("xb") as f:
            torch.save(dict(ck, gate=gate.state_dict(), smoke_fixture=True), f)
        train(f"fixture_s{stage}", "--resume", str(fixture), "--iterations", str(ck["iteration"] + 4),
              "--log_every", "2")


def steps(ck, key):
    opt = ck[key]
    return {int(v["step"]) for v in opt.get("adam", opt)["state"].values() if "step" in v}


def verify(root):
    fresh = read(root / "fresh/last.pt")
    resume = read(root / "resume/last.pt")
    assert fresh["iteration"] == 4 and resume["iteration"] == 6
    assert steps(fresh, "opt_cmd") == {20} and steps(resume, "opt_cmd") == {30}
    assert resume["args"]["teacher_ckpt"] is None and resume["gate"]["stage1_step"] == 6
    teacher = read(Path(fresh["args"]["teacher_ckpt"]))
    torch.testing.assert_close(fresh["teacher_pi"], teacher["pi"], rtol=0, atol=0)
    torch.testing.assert_close(fresh["wm"], teacher["wm"], rtol=0, atol=0)
    for name, stage in (("fresh", 1), ("resume", 1), ("fixture_s1.5", 1.5), ("fixture_s2", 2), ("fixture_s3", 3)):
        ck = read(root / name / "last.pt")
        args, gate, ref = ck["args"], ck["gate"], ck["teacher_wm_ref"]
        assert ck["alternating_gate_version"] == 6 and gate["stage"] == stage and ck["nonfinite"] == 0
        assert gate["deploy_formal_evals_used"] == 0 and gate["gate_interval"] == 150
        assert args["wm_joint_contact_modes"] and args["wrist_sampling"] == "joint_importance"
        assert args["wm_lag_mode"] == ref["wm_input_semantics"] == "layer2_structural"
        assert args["safe_yaw_cmd"] and Path(args["motion_dir"]).name == "augmented_zero_stand_v2"
        assert args["dr_profile"] == "deploy_v1" and args["cmd_dim"] == 10 and ck["joint_decay_end"] == 8500
        assert ref["wm_tensor_sha256"] == fresh["teacher_wm_ref"]["wm_tensor_sha256"]
        torch.testing.assert_close(ck["teacher_pi"], teacher["pi"], rtol=0, atol=0)
        torch.testing.assert_close(ref["wm"], teacher["wm"], rtol=0, atol=0)
        before = read(root / "fixture_s2/last.pt") if stage == 3 else fresh if stage == 1 else resume

        def changed(model, prefix):
            keys = [key for key in ck[model] if key.startswith(prefix)]
            assert keys
            return any(not torch.equal(before[model][k], ck[model][k]) for k in keys)

        assert not changed("pi_live", "depth_encoder.")
        assert changed("pi_live", "actor.") == (stage >= 2)
        assert changed("wm", "wrist_head.") == changed("wm", "dynamics_head.") == (stage >= 1.5)
        assert changed("critic", "student_net.") == (stage >= 1.5)
        if name != "fresh":
            assert changed("pi_live", "cmd_encoder.")
        if stage >= 1.5:
            assert ck["iteration"] == before["iteration"] + 4
            assert steps(ck, "opt_wm") == ({40} if stage == 3 else {20})
            assert steps(ck, "opt_pi") == {1.5: set(), 2: {4}, 3: {8}}[stage]
            assert steps(ck, "opt_v") == ({80, 160} if stage == 3 else {80})
            assert steps(ck, "opt_cmd_rl") == ({4} if stage == 3 else set())
            for model in ("wm", "pi_live", "critic"):
                assert all(torch.isfinite(value).all() for value in ck[model].values()), model
            records = (root / name / "joint_replay.jsonl").read_text().splitlines()
            assert len(records) == 2 and all(0 < json.loads(row)["ess"] <= args["wm_batch"] + 1e-4 for row in records)
        print(f"{name}: it={ck['iteration']} stage={stage} nonfinite=0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--confirm-registered", action="store_true")
    options = parser.parse_args()
    if options.confirm_registered:
        run(options.root)
    verify(options.root)
