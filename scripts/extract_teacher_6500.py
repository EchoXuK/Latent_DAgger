"""Build the fixed teacher_joint16_v3_f0_s0 diagnostic tables from the full local checkout.

Usage: python scripts/extract_teacher_6500.py --source ../Latent_DAgger
The input run may keep growing. Only complete log records through iteration 6500
and two explicitly named, immutable checkpoints are read. No trainer imports.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

import torch

RUN = "teacher_joint16_v3_f0_s0"
END = 6500
ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def csv_text(rows):
    out = io.StringIO()
    fields = list(dict.fromkeys(["iteration", *(k for row in rows for k in row)]))
    writer = csv.DictWriter(out, fieldnames=fields,
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def flatten(record, prefix=""):
    for k, value in record.items():
        name = prefix + k
        if isinstance(value, dict):
            yield from flatten(value, name + "_")
        elif isinstance(value, list):
            for i, v in enumerate(value):
                yield f"{name}_{i:02}", v
        else:
            yield name, value


def prefix(path, last):
    buf = bytearray()
    with path.open("rb") as src:
        for line in src:
            buf.extend(line)
            if line.endswith(b"\n") and last(line):
                return bytes(buf)
    raise ValueError(f"Missing cutoff record in {path.name}")


def checkpoint(path):
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(state["iteration"] == int(path.stem[-6:]) <= END, path.name)
    result = {k: state[k] for k in ("iteration", "sim_steps", "saved_at")}
    result.update(sha256=sha(path.read_bytes()), size_bytes=path.stat().st_size, keys=sorted(state))
    result["network_finite"] = {
        k: all(bool(torch.isfinite(t).all()) for t in state[k].values())
        for k in ("pi", "wm", "critic", "decoders", "fail_head", "pi_live") if k in state
    }
    if "wrist_schedule" in state:
        result["wrist_schedule"] = {k: v for k, v in state["wrist_schedule"].items() if k != "window"}
    return result


def build(source):
    path = source / "logs" / RUN
    static = {k: (path / k).read_bytes() for k in ("args.json", "effective_args_diff.json", "policy_start.txt")}
    args, diff = (json.loads(static[k]) for k in ("args.json", "effective_args_diff.json"))
    require(all(args[r["key"]] == r["final"] for r in diff), "effective arguments")
    require(int(static["policy_start.txt"]) == args["wm_only_iters"] == 400, "policy boundary")
    require(args["num_envs"] == 4096 and args["buffer_steps"] == 320 and args["paired_critic"]
            and args["teacher_sensor_queue"] and args["replay_policy_depth"]
            and args["dr_profile"] == "deploy_v1", "replay assumptions")
    require(args["motion_dir"].endswith("/box_carry_three_stage_v2/augmented_zero_stand_v2"), "motion set")
    failures = {}
    for suffix in ("132430", "132807"):
        attempt = path.with_name(RUN + "_oom_" + suffix)
        trace = (attempt / "stdout.log").read_text()
        require("wp.capture_launch(self.step_graph)" in trace and "Warp CUDA error 2: out of memory" in trace,
                "different OOM site")
        failures[attempt.name] = dict(
            args_identical=(attempt / "args.json").read_bytes() == static["args.json"],
            effective_args_identical=(attempt / "effective_args_diff.json").read_bytes() == static["effective_args_diff.json"],
            error=trace.strip().splitlines()[-1],
            calls=[f.split("/")[-1].replace('"', '') for f in trace.splitlines() if 'File "' in f][-5:],
        )
    require(all(r["args_identical"] and r["effective_args_identical"] for r in failures.values()),
            "OOM comparison arguments")
    for row in diff:
        for key in ("default", "final", "prior"):
            if isinstance(row[key], str):
                row[key] = row[key].replace(str(Path(args["motion_dir"]).parents[1]) + "/", "")
    args["motion_dir"] = "box_carry_three_stage_v2/augmented_zero_stand_v2"
    raw = dict(static)
    data = {}
    for name in ("train_log.csv", "tri_metrics.csv", "depth_geometry.csv", "v3_metrics.jsonl", "joint_replay.jsonl"):
        tabular = name.endswith(".csv")
        raw[name] = prefix(path / name, lambda line: line.startswith(f"{END},".encode()) if tabular
                           else json.loads(line)["iteration"] == END)
        lines = raw[name].decode().splitlines()
        rows = list(csv.DictReader(lines) if tabular else map(json.loads, lines))
        require([int(row["iteration"]) for row in rows] == list(range(100, END+1, 100)), name)
        data[name] = [dict(flatten(r)) for r in rows]
    train, tri, geometry, wrist, replay = data.values()
    for a, b, c, w in zip(train, tri, geometry, wrist, strict=True):
        a.update(b)
        a.update(c)
        for key in c.keys() & w.keys() - {"iteration"}:
            require(float(c[key]) == w.pop(key), key)
    raw["stdout.log"] = prefix(path / "stdout.log", lambda line: line.startswith(f"--eprobe it {END}:".encode()))
    stdout = raw["stdout.log"].decode().splitlines()
    key_events = [line for line in stdout if line.startswith((
        "Training schedule", "Parameters ", "box_carry:", "Frozen WM", "--eprobe:", "cuda_graph:",
        "policy updates", "--lr_decay_ret", "Warp ")) or '"cuda:0"' in line]
    probes, details = [], []
    for line in stdout:
        if not line.startswith("--eprobe it "):
            continue
        match = re.fullmatch(r"--eprobe it (\d+): lead (\d+) \| (\d+)/(\d+) failures (\[.*\]) \| ([\d.]+) s", line)
        require(match, "probe format")
        it, lead, failed, n = map(int, match.groups()[:4])
        items = ast.literal_eval(match[5])
        require(len(items) <= min(failed, 8), "invalid failure sample")
        probes.append(dict(iteration=it, lead=lead, failed=failed, worlds=n, failure_fraction=failed/n,
                           printed=len(items), unlisted=failed-len(items), seconds=match[6]))
        for clip, frame in items:
            details.append(dict(iteration=it, task=clip.split("/")[0], clip=clip.split("/")[1], frame=frame))
    require([r["iteration"] for r in probes] == list(range(args["eprobe_start"], END+1, args["eprobe_every"])),
            "incomplete probe series")
    checkpoints = {p: checkpoint(path / p) for p in ("ckpt_006452.pt", "full_I003500.pt")}
    require(all(all(c["network_finite"].values()) for c in checkpoints.values()), "nonfinite model")
    baseline = checkpoints["full_I003500.pt"]["wrist_schedule"]
    require(baseline["baseline"] == wrist[5]["adjoint_p99_mean"] and baseline["index"] == 0, "wrist baseline")
    require(args["wrist_geom_eta"] is None and not args["eta_smoke"], "unexpected wrist override")
    previous = None
    for row in wrist:
        updates = row["eta_updates"]
        require(row["eta_next"] == 0 and row["eta_invalid"] == 0, "recheck schedule assumptions")
        if updates:
            row["window_status"] = "partial" if updates % 200 else "baseline" if updates == 200 else "rejected"
            row["p99_limit"] = 2 * baseline["baseline"]
            row["loss3_limit"] = max(baseline["previous"] + .0005, 1.05 * baseline["baseline_rate"])
            if row["window_status"] == "rejected":
                require(row["adjoint_p99_mean"] > row["p99_limit"]
                        and row["imagined_hold_loss3"] <= row["loss3_limit"]
                        and row["eta_rejected"] == updates//200-1, "recheck rejection reason")
        for field in ("first_grip_initial", "first_grip_kept", "reset_candidates_present", "reset_candidates_fallback"):
            row["delta_" + field] = int(row[field] - (previous[field] if previous else 0))
        row["delta_keep_rate"] = row["delta_first_grip_kept"] / row["delta_first_grip_initial"]
        row["delta_fallback_rate"] = row["delta_reset_candidates_fallback"] / row["delta_reset_candidates_present"]
        previous = row
    for table in [train, wrist, replay]:
        for row in table:
            for key, value in row.items():
                if value is not None and value != "" and key != "window_status":
                    require(math.isfinite(float(value)), key)
    # Same paired FP16 image fields in both layouts. Count only the additional history.
    image_bytes = args["num_envs"] * 18 * 32 * 2
    ring = 4  # box_carry.task_robot deploy_v1, three delayed frames and current
    layout = dict(frame_batch_bytes=image_bytes, depth_ring_length=ring,
                  full_history_bytes=image_bytes*args["buffer_steps"]*(2*ring+1),
                  compact_tail_bytes=image_bytes*2*(ring-1))
    meta = dict(run=RUN, iteration_cutoff=END, trace=key_events, attempts=failures,
                checkpoints=checkpoints, history_layout=layout,
                input_prefix_sha256={k: sha(v) for k,v in raw.items()},
                config=args, effective_args_diff=diff)
    return {"run.json": dump(meta), "training.csv": csv_text(train),
            "wrist_reset.csv": csv_text(wrist), "replay.csv": csv_text(replay),
            "probes.csv": csv_text(probes), "probe_failures.csv": csv_text(details)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--check", action="store_true", help="Compare with committed data without writing")
    opts = cli.parse_args()
    torch.set_num_threads(1)
    result = build(opts.source.resolve(strict=True))
    dest = ROOT / "trainlog" / RUN / "it_006500"
    require(dest.resolve().is_relative_to(ROOT), "invalid destination")
    if not opts.check:
        dest.mkdir(parents=True, exist_ok=True)
    for key, body in result.items():
        output = dest / key
        require(not output.is_symlink() and len(body.encode()) < 500_000, key)
        if opts.check:
            require(output.read_bytes() == body.encode(), key)
        else:
            output.write_bytes(body.encode())
        print(key, len(body.splitlines()), len(body.encode()))
