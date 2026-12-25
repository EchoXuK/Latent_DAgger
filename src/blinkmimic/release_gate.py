"""Selection on complete validation captures, followed by closed-loop hold tests."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile

import torch

from .box_carry import parse_has_box
from .parent_splits import partition


def cohort(args):
    root = Path(args.motion_dir)
    labels, signature = partition(root, args.parent_split, args.fold)
    if signature != args.split_digest:
        raise ValueError("validation split changed")
    groups, holds = {}, []
    with (root / "manifest.csv").open() as stream:
        for r in csv.DictReader(stream):
            path = r["clip_npz"]
            if labels[path] != "val":
                continue
            name = r["stage"] + "/" + Path(path).stem
            group = r["stage"][:2]
            if group == "05":
                group = "loaded05" if parse_has_box(r) else "empty05"
                holds.append(str((root/path).resolve()))
            if name in groups:
                raise ValueError(f"duplicate validation name {name}")
            groups[name] = group
    return groups, holds


def score(report, groups):
    unified = report["unified_tasks"]
    rows = unified["per_world"]
    audit = report["eval_disturbance_audit"]
    names = audit["clips"]
    if (report["eval_split"] != "val" or report["eval_branch"] != "student"
            or not report["solid_tables"] or not report.get("eval_clutter")
            or report["weights"] != "deployed" or audit["common_seed"] != 0 or audit["seed"] != 0
            or set(names) != groups.keys() or len(names) != len(groups)
            or set(groups.values()) != {"01", "02", "03", "04", "loaded05", "empty05"}
            or unified["complete"] != [True]*len(names)
            or any(len(v) != len(names) for v in rows.values())):
        raise ValueError("incomplete or mismatched validation cohort")
    counts = {}
    errors = []
    for i, name in enumerate(names):
        g = groups[name]
        record = counts.setdefault(g, dict(n=0, P=0, Y=0, safe=0))
        ok = rows["P"][i] and not rows["unsafe"][i]
        if g in ("02", "loaded05"):
            ok = (ok and rows["C_S2" if g == "02" else "S2"][i]
                  and rows["max_dual_streak"][i] <= 2 and rows["max_cmd_comp_drop_m"][i] <= .04)
        record["n"] += 1
        record["P"] += int(ok)
        record["Y"] += int(ok and rows["T_B"][i])
        record["safe"] += int(not rows["unsafe"][i])
        errors.extend(rows[k+"_rmse"][i] for k in ("vx", "vy", "wz"))
    if not all(x is not None and math.isfinite(x) for x in errors):
        raise ValueError("nonfinite tracking error")
    rates = lambda k: [v[k]/v["n"] for v in counts.values()]
    rank = [mean(rates("Y")), min(rates("Y")), -mean(errors)]
    eligible = (not any(rows["nonfinite"]) and not report["nonfinite_failed"]
                and min(rates("P")) >= .90 and min(rates("safe")) >= .90)
    return dict(counts=counts, rank=rank, safety=mean(rates("safe")), physics_pass=eligible)


def hold_pass(rows, holds):
    required = {(hz, name) for hz in (200, 500)
                for name in [*holds, "forward", "fast", "reverse", "lateral", "turn"]}
    return (len(rows) == len(required) and {(r["hz"], r["case"]) for r in rows} == required
            and all(r["pass_hold"] and not r["projection"] and not r["fault"] and r["duration"] == 180.
                    and r["peak_m"] <= .05 and abs(r["net_deg"]) <= 5 and r["ds"] >= .99
                    and r["max_cmd_comp_drop_m"] <= .04 and r["max_dual_streak"] <= 2 for r in rows))


def validate(args, candidate, previous):
    if args.diagnostic_fork or not args.solid_tables or args.dr_profile != "deploy_v1":
        raise ValueError("ineligible training configuration")
    groups, holds = cohort(args)
    root = Path(args.log_dir)/"v3_validation"
    root.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix=f'i{candidate["iteration"]:06d}_', dir=root))
    ckpt = path/"candidate.pt"
    torch.save(candidate, ckpt)

    def run(name, *argv):
        with (path/f"{name}.log").open("w") as stream:
            subprocess.run([sys.executable, *argv], stdout=stream, stderr=subprocess.STDOUT, check=True)

    try:
        for name, options in (("clean", []), ("deploy", ["--dr_from", "self", "--eval_clutter"])):
            run(name, "-m", "blinkmimic.evaluate", "--run_dir", args.log_dir, "--ckpt", ckpt,
                "--eval_split", "val", "--seed", "0", "--common_disturbance_seed", "0",
                "--eval_branch", "student", "--pair_details", "--output", path/f"{name}.json", *options)
        report = json.loads((path/"deploy.json").read_text())
        clean = json.loads((path/"clean.json").read_text())
        for entry in (clean, report):
            if (entry.get("split_digest") != args.split_digest or entry["iteration"] != candidate["iteration"]
                    or entry["eval_split"] != "val" or set(entry["per_clip"]) != groups.keys()):
                raise ValueError("candidate, cohort or fold changed during validation")
        stats = score(report, groups)
        stats.update(eligible=False, split_digest=args.split_digest, evidence=str(path))
        if stats["physics_pass"] and (not previous or stats["rank"] > previous["rank"]):
            model = path/"policy.onnx"
            run("export", "-m", "deploy.export.export_student_onnx", "--ckpt", ckpt, "--out", model)
            (path/"cohort.json").write_text(json.dumps(holds))
            run("hold", "-m", "tools.eval_v3_stability", "--model", model, "--cohort", path/"cohort.json",
                "--seconds", "180", "--output", path/"hold.jsonl")
            stats["eligible"] = hold_pass([json.loads(s) for s in (path/"hold.jsonl").read_text().splitlines()], holds)
        (path/"score.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
        return stats
    finally:
        ckpt.unlink(missing_ok=True)
