"""CPU checks for the archived Model B run. Run via scripts/model_b.sh verify."""
import csv
import json
import sys
from pathlib import Path

import torch

from blinkmimic.tri_latent import BODY, TriLatentPolicy


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def verify_motions():
    root = Path("box_carry_three_stage_v2/augmented")
    with (root / "manifest.csv").open(newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["split"] == "train"]
    paths = {root / row["clip_npz"] for row in rows}
    frames = sum(int(row["output_frames"]) for row in rows)
    if len(paths) != 1036 or len(rows) != len(paths) or frames != 351958:
        raise ValueError(f"Unexpected manifest: {len(paths)} motions, {frames} frames")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    print(f"Found {len(paths)} motions, {frames} frames")


@torch.inference_mode()
def verify_weights(run, teacher):
    full = load(run / "last.pt")
    missing = {"wm", "pi_live", "opt_pi", "opt_wm", "opt_cmd", "critic", "gate", "teacher_pi"} - full.keys()
    if missing or full["iteration"] != 7704:
        raise ValueError(f"Unexpected resume checkpoint, missing keys: {missing}")
    torch.testing.assert_close(full["teacher_pi"], load(teacher)["pi"], rtol=0, atol=0)
    model = TriLatentPolicy(10, "direct_body_p2", with_commands=True, predict_rel_root=True, cmd_dim=10).eval()
    body = torch.zeros(2, 10, BODY)
    depth = torch.ones(2, 18, 32)
    cmd = torch.zeros(2, 10)
    cmd[0, 3] = cmd[1, 5] = 1
    for step in (5202, 7276, 7704):
        ck = load(run / f"ckpt_{step:06d}.pt")
        if ck["iteration"] != step or ck["args"]["cmd_dim"] != 10:
            raise ValueError(f"Unexpected student checkpoint at {step}")
        model.load_state_dict(ck["pi"])
        actions = model.forward_deploy(body, depth, cmd)
        if actions.shape != (2, 29) or not torch.isfinite(actions).all():
            raise ValueError(f"Invalid actions at {step}")
        if step == 7704:
            torch.testing.assert_close(ck["pi"], full["pi"], rtol=0, atol=0)
        print(f"Student {step} loaded, CPU forward pass OK")

    result = json.loads((run / "eval_student_full.json").read_text())
    if (result["iteration"], result["eval_branch"], result["n_clips"], result["n_failed"],
            result["physical_success_count"]) != (7704, "student", 1036, 190, 965):
        raise ValueError("Unexpected archived student evaluation")
    print("Teacher, EMA parameters, resume keys and archived evaluation OK")


if __name__ == "__main__":
    verify_motions()
    verify_weights(Path(sys.argv[1]), Path(sys.argv[2]))
