"""Official strict A/B evaluation at equal successful actor updates and nearest elapsed training times."""
import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from blinkmimic.box_carry import STAGES

ROOT = Path(__file__).resolve().parents[1]
MILESTONES = (8582, 18828, 25176)
DIRECTORIES = ("direct_A", "strict_B")
WEIGHTS = ("deployed", "online")
SEEDS = (0, 1)
WALL_MINUTES = (55, 120)


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=1, allow_nan=False, ensure_ascii=False))
    temp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def actual_updates(state):
    adam = state.get("adam", state)
    steps = {int(item["step"]) for item in adam["state"].values() if "step" in item}
    if len(steps) != 1:
        raise ValueError(f"optimizer parameters disagree on step count: {steps}")
    return steps.pop()


def budgets(ck, u):
    a = ck["args"]
    actual = {name: actual_updates(ck[key]) for name, key in
              (("wm", "opt_wm"), ("actor", "opt_pi"), ("critic", "opt_v"))}
    n = ck["iteration"]
    if actual != dict(wm=5*n, actor=u, critic=20*n) or ck["actor_updates_done"] != u:
        raise ValueError(f"update mismatch at {u}: {actual}, attempts {n}")
    sat, real, imag_sat, imag, valid = map(int, ck["budget_counts"])
    if real != ck["sim_steps"] * 29 or imag != valid * 29:
        raise ValueError("executed component counts disagree with collection or valid imagination")
    return dict(**actual, attempts=n, nonfinite=ck["nonfinite"], real_steps=ck["sim_steps"], imagined_starts=n*a["pi_batch"],
                imagined_valid=valid, critic_valid_visits=valid*a["critic_epochs"], minutes=ck["wall_time"]/60,
                decay_start=ck["ctrl"]["decay_at"], real_saturation=[sat, real], imagined_saturation=[imag_sat, imag])


def evaluate(run, checkpoint, tag, weights, seed):
    output = run / "eval" / f"{tag}_{weights}_e{seed}.json"
    if output.exists():
        return
    tmp = output.with_suffix(".tmp")
    cmd = [sys.executable, "-u", "-m", "blinkmimic.evaluate", "--ckpt", str(checkpoint), "--run_dir", str(run),
           "--pair_details", "--seed", str(seed), "--repeats", "1", "--output", str(tmp)]
    if weights == "online":
        cmd.append("--online")
    with output.with_suffix(".log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = read(tmp)
    if result["n_clips"] != 1036 or result["per_stage"][STAGES[1]]["clips"] != 501:
        raise ValueError("wrong evaluation library")
    if result["weights"] != weights or result["evaluation_seed"] != seed:
        raise ValueError("wrong policy or reset seed")
    tmp.replace(output)
    print(f"{run.name} {tag} {weights} seed {seed}: {1036-result['n_failed']}/1036", flush=True)


def run_arm(run, tapes, updates=None):
    from probe_carry_pair import check_models
    out = run / "eval"
    out.mkdir(exist_ok=True)
    recorded = {}
    for u in (updates or MILESTONES):
        path = run / f"full_U{u:06d}.pt"
        with (out / f"U{u:06d}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            recorded[u] = budgets(load(path), u)
            for weights in WEIGHTS:
                for seed in SEEDS:
                    evaluate(run, path, f"U{u:06d}", weights, seed)
            check_models([path], tapes, out, "cuda:0")
    if updates:
        return
    save(out / "budgets.json", recorded)
    candidates = [(p, load(p)["wall_time"]/60) for p in sorted(run.glob("ckpt_*.pt"))]
    selected = {}
    for minutes in WALL_MINUTES:
        path, actual = min(candidates, key=lambda pair: abs(pair[1]-minutes))
        if abs(actual-minutes) > 2.5:
            selected[minutes] = dict(available=False, closest_minutes=actual)
            continue
        selected[minutes] = dict(available=True, minutes=actual, checkpoint=path.name)
        for seed in SEEDS:
            evaluate(run, path, f"T{minutes:03d}", "deployed", seed)
    save(out / "wall.json", selected)


def paired(rows_a, rows_b, names, stages, sources):
    if any(set(r["per_clip"]) != set(names) for r in rows_a + rows_b):
        raise ValueError("eval clip names disagree with augmented manifest")
    def arrays(row):
        ok = np.array([k not in row["per_clip_fail_rate"] for k in names])
        frame = np.array([row["first_failure_frames"][k][0] for k in names])
        bits = np.array([row["first_failure_bits"][k][0] for k in names])
        if not np.array_equal(ok, frame < 0) or not np.array_equal(ok, bits == 0):
            raise ValueError("per-clip outcomes disagree with first hard failure")
        return ok.astype(int), frame, bits
    a = [arrays(r) for r in rows_a]
    b = [arrays(r) for r in rows_b]
    result = {}
    for group, mask in [("all", np.ones(len(names), bool)), *[(s, stages == s) for s in STAGES]]:
        per_seed, deltas = [], []
        for seed, (oa, fa, ba), (ob, fb, bb) in zip(SEEDS, a, b):
            delta = oa[mask] - ob[mask]
            common = mask & (oa == 0) & (ob == 0)
            counts = lambda bits: [int(np.sum((bits[mask] & (1 << j)) != 0)) for j in range(6)]
            per_seed.append(dict(seed=seed, success_a=int(oa[mask].sum()), success_b=int(ob[mask].sum()),
                                 gain=int((delta > 0).sum()), loss=int((delta < 0).sum()), both_failed=int(common.sum()),
                                 median_first_failure_shift=float(np.median((fa-fb)[common])) if common.any() else None,
                                 first_failure_counts_a=counts(ba), first_failure_counts_b=counts(bb)))
            deltas.append(delta)
        # Average evaluation seeds within clip, then resample entire source recordings jointly for A and B.
        d = np.mean(deltas, axis=0)
        labels, idx = np.unique(sources[mask], return_inverse=True)
        size = np.bincount(idx)
        effect = np.bincount(idx, weights=d)
        rng = np.random.default_rng(20261209)
        draws = rng.multinomial(len(labels), np.ones(len(labels))/len(labels), size=4000)
        boot = 100 * (draws @ effect) / (draws @ size)
        result[group] = dict(n=len(d), sources=len(labels), pp=100*d.mean(), ci95=np.percentile(boot, [2.5,97.5]).tolist(),
                             per_seed=per_seed)
    return result


def sampling_performance(run, budgets_by_update):
    with (run / "train_log.csv").open() as stream:
        train = list(csv.DictReader(stream))
    rows = [json.loads(line) for line in (run / "wrist.jsonl").read_text().splitlines()] if (run / "wrist.jsonl").exists() else []
    info = {}
    for u, budget in budgets_by_update.items():
        stop = budget["attempts"]
        logged = [row for row in train if int(row["iteration"]) <= stop]
        throughput = [float(row["it_per_s"]) for row in logged[1:]]
        item = dict(median_it_per_s=float(np.median(throughput)) if throughput else None)
        sample = [r for r in rows if r["iteration"] <= stop]
        if sample:
            counts = np.array([r["diagnostics"] for r in sample])
            di = counts.sum(0)
            raw = np.sum([r["tally"] for r in sample], axis=0)
            hist = raw.sum(axis=(1,2))
            item["wrist"] = dict(sampled_wm_updates=int(di[9]), candidate_counts=hist[0].tolist(), drawn_counts=hist[1].tolist(),
                                 stage_side_counts=raw.tolist(), window_event_candidate=di[5]/di[9], window_event_drawn=di[6]/di[9],
                                 mean_unique_events=di[3]/di[9], mean_event_slots=di[4]/di[9],
                                 max_weight=float(counts[:,2].max()), effective_sample_fraction=di[0]**2/(512*di[9]*di[1]),
                                 valid_natural=di[8]/di[9], valid_auxiliary=di[7]/di[9],
                                 median_auxiliary_forward_ms=float(np.median([r["auxiliary_forward_ms"] for r in sample])))
            with (run/"tri_metrics.csv").open() as stream:
                phases = [r for r in csv.DictReader(stream) if int(r["iteration"]) <= stop]
            item["median_phase_ms"] = {key: float(np.median([float(r[key]) for r in phases])) for key in
                                       ("collect_ms","render_and_noise_ms","wm_updates_ms","actor_ms","critic_ms")}
            item["peak_reserved_gib"] = max(float(r["peak_reserved_gib"]) for r in phases)
        info[u] = item
    return info

def report(pair, manifest):
    with manifest.open() as f:
        meta = {r["stage"] + "/" + Path(r["clip_npz"]).stem: r for r in csv.DictReader(f)
                if r["split"] == "train" and r["stage"] in STAGES}
    names = sorted(meta)
    stages = np.array([meta[k]["stage"] for k in names])
    sources = np.array([meta[k]["source_sha256"] for k in names])
    folders = [pair / arm / "eval" for arm in DIRECTORIES]
    budgets_by_arm = {arm:read(folder / "budgets.json") for arm, folder in zip(DIRECTORIES, folders)}
    times = {arm:read(folder / "wall.json") for arm, folder in zip(DIRECTORIES, folders)}
    performance = {arm:sampling_performance(pair / arm, budgets_by_arm[arm]) for arm in DIRECTORIES}
    metrics = {}
    tags = [(f"U{u:06d}", w) for u in MILESTONES for w in WEIGHTS]
    tags.extend((f"T{t:03d}","deployed") for t in WALL_MINUTES if all(v[str(t)]["available"] for v in times.values()))
    lines = ["# 本体直连 A 与严格基线 B 的配对结果", "", "两组训练种子均为 0。成功片段数按评估种子 0、1 顺序列出。差值为 A 减 B 的百分点，95% 区间按源动作整组配对重采样 4,000 次。", "",
             "|比较点|权重|全集 A / B|全集差值 [95% 区间]|搬运 A / B|搬运差值 [95% 区间]|",
             "|---|---|---|---|---|---|"]
    for tag, weight in tags:
        samples = [[read(folder / f"{tag}_{weight}_e{s}.json") for s in SEEDS] for folder in folders]
        key = f"{tag}_{weight}"
        comparison = paired(*samples, names, stages, sources)
        metrics[key] = comparison
        def cells(data):
            p = data["per_seed"]
            left, right = (",".join(str(x["success_"+arm]) for x in p) for arm in ("a","b"))
            return f"{left} / {right}|{data['pp']:+.2f} [{data['ci95'][0]:+.2f}, {data['ci95'][1]:+.2f}]"
        lines.append(f"|{tag}|{weight}|{cells(comparison['all'])}|{cells(comparison[STAGES[1]])}|")
    lines.extend(["", "## 更新、时间与有效样本", "",
                  "|训练组|成功 actor|WM / critic 步数|真实转移|有效想象转移|训练分钟|",
                  "|---|---:|---:|---:|---:|---:|"])
    for u in MILESTONES:
        for arm in DIRECTORIES:
            v = budgets_by_arm[arm][str(u)]
            lines.append(f"|{arm}|{v['actor']:,}|{v['wm']:,} / {v['critic']:,}|{v['real_steps']:,}|{v['imagined_valid']:,}|{v['minutes']:.1f}|")
    wrist = performance["direct_A"][str(MILESTONES[-1])]["wrist"]
    lines.extend(["", f"按日志周期抽查 {wrist['sampled_wm_updates']} 次 WM 更新。"
                  f"候选窗口中的接触切换比例为 {wrist['window_event_candidate']:.1%}，辅助抽取窗口为 {wrist['window_event_drawn']:.1%}。"
                  f"重要性权重上限实测 {wrist['max_weight']:.3f}，有效样本比例 {wrist['effective_sample_fraction']:.1%}。"
                  f"每次辅助前向的中位耗时为 {wrist['median_auxiliary_forward_ms']:.2f} ms。"])
    for t in WALL_MINUTES:
        log = []
        for arm in DIRECTORIES:
            v = times[arm][str(t)]
            log.append(f"{arm} {v['minutes']:.1f} 分钟" if v["available"] else f"{arm} 最近存档 {v['closest_minutes']:.1f} 分钟，超出匹配容差")
        lines.append(f"目标 {t} 分钟对应{'、'.join(log)}。")
    lines.extend(["", "## 固定真实动作带", "", "下表为最终模型在 A120 动作带全部有箱有效帧上的结果。箱体位置以厘米计，转角以度计。", "",
                  "|预测步长|A 位置 / 转角 RMSE|B 位置 / 转角 RMSE|","|---|---|---|"])
    probes = [read(folder / "wm_full_U025176.json")["tapes"]["A120"] for folder in folders]
    for h in ("1","8","32"):
        e = [p["horizons"][h]["all"] for p in probes]
        cells = [f"{v['box_position_rmse_cm']:.3f} / {v['box_orientation_rmse_deg']:.3f}" for v in e]
        lines.append(f"|{h}|{'|'.join(cells)}|")
    wrists = probes[0]["wrist"]["all"]
    historic = pair / "validation/wm_last.json"
    baseline = read(historic)["tapes"]["A120"]["wrist"]["all"] if historic.exists() else None
    lines.extend(["", "腕箱切换以左右腕分别匹配、再合并计数。匹配容差为一帧。", "",
                  "|A 的权重|建立 F1|解除 F1|Brier|ECE|","|---|---|---|---|---|"])
    for label, data in [("历史三路 A",baseline),("本体直连 A",wrists)]:
        if data:
            ev = data["tolerance_1"]["both"]
            lines.append(f"|{label}|{ev['onset']['f1']:.4f}|{ev['release']['f1']:.4f}|{data['brier']:.4f}|{data['ece']:.4f}|")
    lines.extend(["", "各阶段新增成功、退步、共同失败的首帧差与六类首败边界计数保存在 paired_results.json。"
                  "各次评估保留逐片段首败、指令饱和、分阶段奖励与物理误差。"
                  "测量的训练时间和有效想象转移位于各组 eval/budgets.json。"
                  "两组同时改变了多项训练条件，训练种子间方差须另行估计。"])
    progression = {}
    for arm, folder in zip(DIRECTORIES, folders):
        for weights in WEIGHTS:
            previous = None
            for u in MILESTONES:
                current = [read(folder / f"U{u:06d}_{weights}_e{seed}.json") for seed in SEEDS]
                if previous is not None:
                    earlier_u, earlier_rows = previous
                    progression[f"{arm}_{weights}_{earlier_u}_to_{u}"] = paired(current, earlier_rows, names, stages, sources)
                previous = u, current
    save(pair / "paired_results.json", dict(comparisons=metrics, progression=progression,
                                            budgets=budgets_by_arm, wall=times, performance=performance))
    tmp = pair / ".配对训练结果.tmp"
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(pair / "配对训练结果.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["arm", "report"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--updates", type=int, choices=MILESTONES, nargs="+", help="score completed milestones while training continues")
    parser.add_argument("--tapes", type=Path, default=ROOT / "logs/tri_latent_ab_audit/probes")
    parser.add_argument("--manifest", type=Path, default=ROOT / "box_carry_three_stage_v2/augmented/manifest.csv")
    args = parser.parse_args()
    if args.action == "arm":
        run_arm(args.directory.resolve(), args.tapes, args.updates)
    else:
        report(args.directory.resolve(), args.manifest)
