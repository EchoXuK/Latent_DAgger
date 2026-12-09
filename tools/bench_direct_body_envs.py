"""Find the fastest measured environment count for the full direct-body carry training loop."""
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
from pathlib import Path

from evaluate_carry_pair import budgets, load, save

ITERATIONS = 160
# The 320-row buffer fills after 103 updates with 64 warm-up rows and UTD 0.4.
FIRST_SAMPLE = 110


def measure(directory, source, n, repeat):
    folder = directory / f"n{n}_r{repeat}"
    output = folder / "measurement.json"
    if output.is_file():
        return json.loads(output.read_text())
    folder.mkdir(exist_ok=True)
    args = ["bash", "scripts/train.sh", str(folder), "--policy_mode", "tri_latent", "--tri_variant", "direct_body",
            "--seed", "0", "--num_envs", str(n), "--buffer_steps", "320", "--warmup_steps", "64", "--utd", ".4",
            "--wm_window", "8", "--wm_batch", "2048", "--wm_batches", "5", "--actor_updates", "1",
            "--critic_cadence", "actor", "--pi_batch", "2048", "--horizon", "32", "--log_every", "100",
            "--throughput_every", "10", "--iterations", str(ITERATIONS), "--full_at_updates", str(ITERATIONS),
            "--ckpt_minutes", "0"]
    print(f"Starting A benchmark with {n} environments, repetition {repeat}", flush=True)
    with (folder / "launcher.log").open("w") as log:
        code = subprocess.run(args, cwd=source, stdout=log, stderr=subprocess.STDOUT).returncode
    record = dict(num_envs=n, repetition=repeat, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), returncode=code)
    if code:
        logs = (folder / "launcher.log").read_text(errors="replace")[-32000:].lower()
        if not any(message in logs for message in ("out of memory", "cudaerrormemoryallocation", "failed to allocate",
                                                    "cuda error 2", "memory allocation error")):
            raise RuntimeError(f"Benchmark exited with code {code}: {folder/'launcher.log'}")
        record["status"] = "out_of_memory"
    else:
        ck = load(folder / "last.pt")
        counts = budgets(ck, ITERATIONS)
        with (folder / "throughput.csv").open() as stream:
            samples = [r for r in csv.DictReader(stream) if int(r["iteration"]) >= FIRST_SAMPLE]
        if [int(r["iteration"]) for r in samples] != list(range(FIRST_SAMPLE, ITERATIONS+1, 10)):
            raise ValueError(f"Incomplete post-fill timing windows in {folder}")
        rates = []
        for previous, current in zip(samples, samples[1:]):
            steps = int(current["sim_steps"]) - int(previous["sim_steps"])
            if steps != 25*n or int(current["nonfinite"]):
                raise ValueError(f"Unexpected effective budget in {folder}")
            elapsed = float(current["monotonic_s"]) - float(previous["monotonic_s"])
            rates.append(steps / elapsed)
        with (folder / "train_log.csv").open() as stream:
            train_row = list(csv.DictReader(stream))[-1]
        if not all(math.isfinite(float(train_row[k])) for k in ("pi_loss","wm_loss","v_loss")):
            raise ValueError(f"Nonfinite training loss in {folder}")
        with (folder / "tri_metrics.csv").open() as stream:
            phase = list(csv.DictReader(stream))[-1]
        record.update(status="ok", steps_per_second=statistics.median(rates), window_rates=rates,
                      updates_per_second=statistics.median(rates)/(2.5*n),
                      peak_torch_reserved_gib=float(phase["peak_reserved_gib"]),
                      actor_updates=counts["actor"], wm_updates=counts["wm"], critic_updates=counts["critic"])
    save(output, record)
    print(json.dumps(record), flush=True)
    return record


def sweep(directory, source):
    directory.mkdir(parents=True, exist_ok=True)
    measured = {}
    def test(n):
        if n > 0 and n not in measured:
            measured[n] = measure(directory, source, n, 1)
    def valid():
        return [n for n, result in measured.items() if result["status"] == "ok"]
    def fastest():
        return max(valid(), key=lambda n: measured[n]["steps_per_second"])

    for n in (2048, 3027, 4096, 5120, 6144, 7168, 8192, 10240, 12288, 16384):
        test(n)
        if measured[n]["status"] == "out_of_memory":
            break
        if len(valid()) >= 5 and n - fastest() >= 2048:
            break
    if not valid():
        for n in (1536, 1024):
            test(n)
            if valid():
                break
    if not valid():
        raise RuntimeError("The direct-body training loop did not fit on this device")
    for spacing in (512, 256):
        center = round(fastest()/256)*256
        for n in (center-spacing, center+spacing):
            limit = min((q for q, row in measured.items() if row["status"] == "out_of_memory"), default=16385)
            if 0 < n < limit:
                test(n)

    finalists = sorted(valid(), key=lambda n: measured[n]["steps_per_second"], reverse=True)[:2]
    repeated = []
    for n in reversed(finalists):
        repeated.append(measure(directory, source, n, 2))
    confirmed = {}
    for row in repeated:
        if row["status"] == "ok":
            n = row["num_envs"]
            confirmed[n] = statistics.median(measured[n]["window_rates"] + row["window_rates"])
    if not confirmed:
        raise RuntimeError("Neither finalist completed its independent repeat")
    winner = max(confirmed, key=confirmed.get)
    result = dict(num_envs=winner, steps_per_second=confirmed[winner], finalists=confirmed,
                  trials=[*measured.values(), *repeated], window_updates=10, first_sample=FIRST_SAMPLE,
                  metric="median real transitions per second across both repetitions, including simulation and all updates")
    save(directory / "winner.json", result)
    print(f"Selected {winner} environments at {confirmed[winner]:.0f} real steps/s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    sweep(args.directory.resolve(), args.source.resolve())
