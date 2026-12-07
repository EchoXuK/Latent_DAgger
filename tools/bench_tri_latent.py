"""Select a carry simulator batch by steady-state real transitions per second on one GPU."""

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
from pathlib import Path


def measure(directory, n, actor_updates, tri_variant, wm_batch, pi_batch, carry_nconmax, tri_actor_input=None):
    steps = math.ceil(1_024_000 / n)
    run = directory / f"n{n}"
    args = ["bash", "scripts/train.sh", str(run), "--task", "box_carry", "--policy_mode", "tri_latent",
            "--tri_variant", tri_variant, "--wm_batch", str(wm_batch), "--pi_batch", str(pi_batch),
            "--num_envs", str(n), "--buffer_steps", str(steps), "--warmup_steps", str(steps),
            "--wm_only_iters", "0", "--actor_updates", str(actor_updates), "--iterations", "40", "--log_every", "10",
            "--ckpt_every", "40", "--ckpt_minutes", "0"]
    if carry_nconmax is not None:
        args.extend(("--carry_nconmax", str(carry_nconmax)))
    if tri_actor_input is not None:
        args.extend(("--tri_actor_input", tri_actor_input))
    print(f"Benchmarking {n} environments, {steps} replay rows", flush=True)
    proc = subprocess.run(args)
    data = {"num_envs": n, "buffer_steps": steps, "actor_updates": actor_updates, "tri_variant": tri_variant,
            "wm_batch": wm_batch, "pi_batch": pi_batch, "carry_nconmax": carry_nconmax,
            "tri_actor_input": tri_actor_input, "returncode": proc.returncode}
    if proc.returncode:
        tail = (run / "stdout.log").read_text(errors="replace")[-12000:]
        memory_errors = ("out of memory", "cudaerrormemoryallocation", "failed to allocate", "error 2: out of memory")
        if not any(token in tail.lower() for token in memory_errors):
            raise RuntimeError(f"Training failed with status {proc.returncode}. See {run / 'stdout.log'}")
        return dict(data, status="out_of_memory")
    with (run / "train_log.csv").open() as stream:
        rows = list(csv.DictReader(stream))[-4:]
    with (run / "tri_metrics.csv").open() as stream:
        metrics = list(csv.DictReader(stream))[-4:]
    if [int(r["iteration"]) for r in rows] != [10, 20, 30, 40]:
        raise ValueError(f"Incomplete timing windows in {run}")
    rates = []
    for first, last in zip(rows, rows[1:]):
        elapsed = (float(last["wall_h"]) - float(first["wall_h"])) * 3600
        rates.append((int(last["sim_steps"]) - int(first["sim_steps"])) / elapsed)
    if not all(math.isfinite(float(row[k])) for row in rows for k in ("wm_loss", "pi_loss", "v_loss")):
        raise ValueError(f"Nonfinite losses in {run}")
    if tri_variant == "expanded":
        keys = ("body_latent_mse_scaled", "depth_latent_mse_scaled", "priv_latent_mse_scaled")
        if not all(math.isfinite(float(row[k])) for row in metrics for k in keys):
            raise ValueError(f"Nonfinite latent prediction loss in {run}")
    # Verify the captured optimizers actually ran at the requested frequencies throughout the benchmark.
    import torch
    checkpoint = torch.load(run / "last.pt", map_location="cpu", weights_only=False, mmap=True)
    settings = checkpoint["args"]
    expected = {"opt_wm": settings["wm_batches"], "opt_pi": actor_updates,
                "opt_v": settings["critic_epochs"] * settings["critic_minibatches"]}
    count = {}
    for name, per_iteration in expected.items():
        steps_taken = {int(state["step"]) for state in checkpoint[name]["state"].values()}
        if steps_taken != {40 * per_iteration}:
            raise ValueError(f"{name} step counts {steps_taken} at {run}; expected {40 * per_iteration}")
        count[name] = steps_taken.pop()
    return dict(data, status="ok", transitions_per_second=statistics.median(rates),
                window_rates=rates, iterations_per_window=10, optimizer_steps=count,
                peak_reserved_gib=float(metrics[-1]["peak_reserved_gib"]),
                collect_ms=statistics.median(float(r["collect_ms"]) for r in metrics[1:]),
                wm_ms=statistics.median(float(r["wm_updates_ms"]) for r in metrics[1:]),
                actor_ms=statistics.median(float(r["actor_ms"]) for r in metrics[1:]),
                critic_ms=statistics.median(float(r["critic_ms"]) for r in metrics[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--num_envs", type=int, nargs="+", default=(6144, 8192, 10240), metavar="N")
    parser.add_argument("--actor_updates", type=int, default=1)
    parser.add_argument("--tri_variant", choices=("original", "expanded"), default="original")
    parser.add_argument("--tri_actor_input", choices=("residual", "reencoded"))
    parser.add_argument("--wm_batch", type=int, default=2048)
    parser.add_argument("--pi_batch", type=int, default=1024)
    parser.add_argument("--carry_nconmax", type=int)
    args = parser.parse_args()
    trials_dir = args.directory / "expanded" if args.tri_variant == "expanded" else args.directory
    if args.tri_variant == "expanded":
        args.tri_actor_input = args.tri_actor_input or "reencoded"
        trials_dir /= args.tri_actor_input
    elif args.tri_actor_input is not None:
        parser.error("--tri_actor_input requires --tri_variant expanded")
    if (args.wm_batch, args.pi_batch) != (2048, 1024):
        trials_dir /= f"wm{args.wm_batch}_pi{args.pi_batch}"
    if args.carry_nconmax is not None:
        trials_dir /= f"contacts{args.carry_nconmax}"
    trials_dir.mkdir(parents=True, exist_ok=True)
    results = []
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    for n in args.num_envs:
        path = trials_dir / f"n{n}.json"
        result = json.loads(path.read_text()) if path.exists() else None
        if (result is None or result["status"] != "ok" or result.get("actor_updates", 1) != args.actor_updates
                or result.get("visible_devices") != visible_devices):
            result = measure(trials_dir, n, args.actor_updates, args.tri_variant, args.wm_batch, args.pi_batch,
                             args.carry_nconmax, args.tri_actor_input)
            result["visible_devices"] = visible_devices
            path.write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
        print(json.dumps(result), flush=True)
    usable = [r for r in results if r["status"] == "ok"]
    if not usable:
        raise RuntimeError("All measured environment counts exceeded available GPU memory.")
    winner = max(usable, key=lambda r: r["transitions_per_second"])
    path = args.directory / "winner.json"
    path.write_text(json.dumps({"winner": winner, "trials": results}, indent=2) + "\n")
    print(f"Selected {winner['num_envs']} environments at {winner['transitions_per_second']:.0f} steps/s", flush=True)


if __name__ == "__main__":
    main()
