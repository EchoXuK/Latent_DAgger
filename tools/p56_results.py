"""Check optimizer steps and evaluate paired, capture-clustered diagnostic forks."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from blinkmimic.box_carry import resolve_parent_captures
from blinkmimic.release_gate import cohort

STUDENTS = "base legacy_cap ratio old_velocity no_moving old_reset old_critic no_collision no_grip old_heading".split()
TEACHERS = "teacher replay16 dynamic_box no_delay".split()


def check_updates(start, end, student, expected_steps=200):
    def steps(ck, key):
        opt = ck[key]
        adam = opt.get("adam", opt)
        # PyTorch renumbers optimizer IDs when saving migrated groups.
        return {(g, j): int(adam["state"][i]["step"]) for g, group in enumerate(adam["param_groups"])
                for j, i in enumerate(group["params"]) if "step" in adam["state"].get(i, {})}
    result = {}
    for key in ["opt_pi", "opt_wm"]:
        before, after = steps(start, key), steps(end, key)
        delta = {after[i]-before.get(i, 0) for i in after}
        if len(delta) != 1 or min(delta) < expected_steps or (key == "opt_pi" and max(delta) != expected_steps):
            raise ValueError(f"{key} steps {delta} (expected {expected_steps})")
        result[key] = delta.pop()
    if student and "opt_perception" in end:
        perc = steps(end, "opt_perception")
        p_delta = set(perc.values())
        if len(p_delta) != 1 or min(p_delta) < expected_steps:
            raise ValueError(f"opt_perception steps {p_delta} (expected >= {expected_steps})")
        result["opt_perception"] = p_delta.pop()
    if "wrist_schedule" in end and isinstance(end["wrist_schedule"], dict):
        ws = end["wrist_schedule"]
        result["eta_index"] = int(ws.get("index", 0))
        result["eta_rejected"] = int(ws.get("rejected", 0))
    if end["nonfinite"] != start["nonfinite"] or not end["args"]["diagnostic_fork"]:
        raise ValueError("skipped steps or missing diagnostic_fork")
    if student and not any(not torch.equal(v, end["pi_live"][k]) for k, v in start["pi_live"].items()
                           if k.startswith("actor.")):
        raise ValueError("actor weights unchanged")
    for model in ("pi", "pi_live", "critic", "wm"):
        if not all(torch.isfinite(t).all() for t in end.get(model, {}).values()):
            raise ValueError(f"nonfinite {model}")
    return result


def summarize(r, groups):
    p = r["unified_tasks"]
    w = p["per_world"]
    names = r["eval_disturbance_audit"]["clips"]
    if (len(names) != len(groups) or set(names) != set(groups) or not all(p["complete"])
            or r["nonfinite_failed"] or any(w["nonfinite"]) or r["eval_split"] != "val"):
        raise ValueError("bad validation cohort")
    strict = np.array(w["P"]) & ~np.array(w["unsafe"])
    group = np.array([groups[n] for n in names])
    for name, key in (("02", "C_S2"), ("loaded05", "S2")):
        strict[group == name] &= np.array(w[key])[group == name]
    y = strict & np.array(w["T_B"])
    rmse = np.stack([w[k+"_rmse"] for k in ("vx", "vy", "wz")], -1)
    return dict(P=int(sum(w["P"])), strict=int(strict.sum()), Y=int(y.sum()), unsafe=int(sum(w["unsafe"])),
                rmse=rmse.mean(0).tolist(), by_group={g: [int(strict[group == g].sum()), int((group == g).sum())]
                                                     for g in sorted(set(group))}), np.array([strict, y], float)


def paired(diff, names, parents):
    labels, inv = np.unique([parents[k] for k in names], return_inverse=True)
    # Resample whole parent captures, keeping each repeated clip and both policies paired.
    rng = np.random.default_rng(0)
    counts = rng.multinomial(len(labels), np.full(len(labels), 1/len(labels)), size=10000)[:, inv]
    boot = counts @ diff.T/counts.sum(1, keepdims=True)
    return {k: [float(x.mean()), *np.quantile(b, [.025, .975]).tolist()]
            for k, x, b in zip(("strict", "Y"), diff, boot.T)}


def _read_v3_tail(run_dir: Path):
    metrics_file = run_dir / "v3_metrics.jsonl"
    if not metrics_file.is_file():
        return None
    lines = [ln for ln in metrics_file.read_text().splitlines() if ln.strip()]
    if not lines:
        return None
    last = json.loads(lines[-1])
    keys = ("iteration", "eta_next", "eta_rejected", "table_bce", "support_bce", "eq_mse", "sole_gap")
    return {k: last[k] for k in keys if k in last}


def _format_comparison_md(out, prev_summary, cross_ci, steps):
    order = ("01", "02", "03", "04", "empty05", "loaded05")
    lines = [
        f"# P5/P6 修复后 {steps} 步配对消融汇总与修复前后对照",
        "",
        "## 1. 本轮 14 分支验证集（122 段，实体桌板 + deploy_v1 + 杂物）结果",
        "",
        "| 分支 | P | 严格通过 | 严格 Y | 不安全 | 六组严格通过 (01/02/03/04/空05/负05) | 严格通过差 [95% CI] | 严格 Y 差 [95% CI] | η_next | table / box BCE |",
        "|---|---:|---:|---:|---:|---|---|---|---|---|",
    ]
    for name in (*TEACHERS, *STUDENTS):
        r = out[name]
        grp = " / ".join(str(r["by_group"][g][0]) for g in order)
        is_base = name in ("teacher", "base")
        s_ci = "基准" if is_base else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * v for v in r["delta_ci"]["strict"]))
        y_ci = "基准" if is_base else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * v for v in r["delta_ci"]["Y"]))
        tail = r.get("v3_tail") or {}
        eta_txt = f"{tail['eta_next']:.2g}" if "eta_next" in tail and tail["eta_next"] is not None else "-"
        bce_txt = (f"{tail['table_bce']:.3f} / {tail['support_bce']:.3f}"
                   if "table_bce" in tail and "support_bce" in tail else "-")
        lines.append(f"| `{name}` | {r['P']} | {r['strict']} | {r['Y']} | {r['unsafe']} | {grp} | {s_ci} | {y_ci} | {eta_txt} | {bce_txt} |")
    if prev_summary:
        lines.extend([
            "",
            "## 2. 修复后 vs 修复前（`results/p56_v3`）逐分支净变化",
            "",
            "| 分支 | 旧严格通过 | 新严格通过 | Δ严格通过 (条) | 旧严格 Y | 新严格 Y | Δ严格 Y (条) | 旧不安全 | 新不安全 | 跨轮配对 Δ严格% [95% CI] |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for name in (*TEACHERS, *STUDENTS):
            if name not in prev_summary:
                continue
            old, new = prev_summary[name], out[name]
            ci_txt = "-"
            if name in cross_ci:
                ci_txt = "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * v for v in cross_ci[name]["strict"]))
            lines.append(
                f"| `{name}` | {old['strict']} | {new['strict']} | {new['strict'] - old['strict']:+d} | "
                f"{old['Y']} | {new['Y']} | {new['Y'] - old['Y']:+d} | "
                f"{old['unsafe']} | {new['unsafe']} | {ci_txt} |"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--student-prefix", default="logs/p56_")
    parser.add_argument("--teacher-prefix", default="logs/p56_")
    parser.add_argument("--teacher-dir", default="")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--compare", type=Path, help="optional previous paired_summary.json for pre/post diff")
    args = parser.parse_args()
    root = args.root
    out = {}
    vectors = {}
    audit = None
    def load(path):
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    for team, role, prefix in [(TEACHERS, "teacher", args.teacher_prefix), (STUDENTS, "student", args.student_prefix)]:
        source = load(root/f"{role}.pt")
        for name in team:
            path = Path(args.teacher_dir if name == "teacher" and args.teacher_dir else prefix+name)
            ck = load(path/"last.pt")
            a = SimpleNamespace(**ck["args"])
            updates = check_updates(source, ck, role == "student", expected_steps=args.steps)
            report = json.loads((root/"paired"/f"{name}.json").read_text())
            if (not report["solid_tables"] or report["iteration"] != ck["iteration"]
                    or report.get("eval_branch", "teacher") != role or a.seed != 0 or not report["eval_clutter"]):
                raise ValueError(name)
            if audit is None:
                audit = report["eval_disturbance_audit"]
                groups, _ = cohort(a)
                file = Path(a.motion_dir)/"manifest.csv"
                mapping, _ = resolve_parent_captures(file)
                with file.open() as stream:
                    parents = {r["stage"]+"/"+Path(r["clip_npz"]).stem: mapping[r["clip_npz"]]
                               for r in csv.DictReader(stream)}
            if report["eval_disturbance_audit"] != audit:
                raise ValueError("rollout order, randomization or disturbance schedule mismatch")
            result, vector = summarize(report, groups)
            vectors[name] = vector
            if name == team[0]:
                ref = vector
            result.update(updates, delta_ci=paired(vector-ref, audit["clips"], parents))
            tail = _read_v3_tail(path)
            if tail is not None:
                result["v3_tail"] = tail
            out[name] = result
            print(name, result["P"], result["strict"], result["Y"], result["unsafe"], flush=True)
            del ck
    (root/"paired_summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    if args.compare and args.compare.is_file():
        prev_summary = json.loads(args.compare.read_text())
        prev_paired_dir = args.compare.parent / "paired"
        cross_ci = {}
        for name, vec in vectors.items():
            prev_report_file = prev_paired_dir / f"{name}.json"
            if prev_report_file.is_file():
                prev_rep = json.loads(prev_report_file.read_text())
                if prev_rep.get("eval_disturbance_audit") == audit:
                    _, prev_vec = summarize(prev_rep, groups)
                    cross_ci[name] = paired(vec - prev_vec, audit["clips"], parents)
        if cross_ci:
            (root/"cross_compare_ci.json").write_text(json.dumps(cross_ci, indent=2, allow_nan=False))
        md = _format_comparison_md(out, prev_summary, cross_ci, args.steps)
        (root/"postfix_comparison.md").write_text(md)
        print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
