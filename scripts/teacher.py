"""Run one archived teacher recipe or its three-repeat evaluation."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("old", "v3a", "joint16")
MOTION = "box_carry_three_stage_v2/augmented_zero_stand_v2"


def training(config, out):
    flags = ["--log_dir", str(out)]
    for key, value in config.items():
        if value is False or value is None:
            continue
        flags.append("--" + key)
        if value is not True:
            flags.append(str(value))
    return ["-m", "blinkmimic.train", *flags]


def evaluations(folder, out, ckpt):
    shared = ["--ckpt", str(ckpt), "--motion_dir", MOTION, "--seed", "42", "--repeats", "3"]
    evaluate = ["-m", "blinkmimic.evaluate", "--run_dir", str(folder), *shared, "--eval_branch", "teacher",
                "--eval_cmd_dim", "10", "--safe_yaw_cmd", "--common_disturbance_seed", "42"]
    for name, extra in (("clean", []), ("mass13", ["--dr_from", "self", "--eval_box_mass_range", "1.0,3.0"]),
                        ("deploy_v1", ["--dr_from", "self"])):
        yield [*evaluate, *extra, "--output", str(out / (name + ".json"))]
    yield ["tools/audit_loaded05_torque.py", *shared, "--stages", "loaded05,02_carry_move",
           "--output", str(out / "torque_5ms.json")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "eval"))
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("--out", type=Path, help="new output directory, defaults to logs/<name>_<action>")
    parser.add_argument("--base", type=Path, help="input for the original teacher warm start")
    parser.add_argument("--ckpt", type=Path, help="evaluate a newly trained snapshot instead of archived weights")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.base and (args.name != "old" or args.action != "train"):
        parser.error("--base applies to train old only")
    if args.ckpt and args.action != "eval":
        parser.error("--ckpt applies to eval only")
    os.chdir(ROOT)
    out = args.out or Path("logs") / f"{args.name}_{args.action}"
    folder = Path("teachers") / args.name
    if args.action == "train":
        config = json.loads((folder / "args.json").read_text())
        if args.base:
            config["warm_start_ckpt"] = str(args.base)
        required = config.get("warm_start_ckpt")
        commands = [training(config, out)]
    else:
        required = args.ckpt or folder / "weights.pt"
        commands = evaluations(folder, out, required)
    if not args.dry_run:
        if required and (not Path(required).is_file() or Path(required).stat().st_size < 1024):
            parser.error(f"missing checkpoint or Git LFS pointer: {required}")
        out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    env.setdefault("OMP_NUM_THREADS", "4")
    if env.get("GPU_ID"):
        env["CUDA_VISIBLE_DEVICES"] = env["GPU_ID"]
    for command in commands:
        argv = [sys.executable, "-u", *command]
        print(shlex.join(argv), flush=True)
        if not args.dry_run:
            subprocess.run(argv, env=env, check=True)


if __name__ == "__main__":
    main()
