"""Validate original results and paired probes. No simulator, network or writes to run logs."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "box_carry_three_stage_v2/augmented/manifest.csv"
TAGS = ("4600", "5202", "6046", "6849", "6849_b", "7276", "7276_b", "7704", "7704_b")
BRANCHES = ("student_full", "live_a", "teacher_openloop", "student_hold")
CARRY = "02_carry_move"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def originals(run, out):
    source = {}
    for row in (run / "start.sha256").read_text().splitlines():
        digest, path = row.split(maxsplit=1)
        source[path] = sha(ROOT / path)
        if source[path] != digest:
            raise ValueError(f"{path} differs from the training snapshot")
    trend = run / "student_trend"
    files = [run / f"eval_{k}.json" for k in BRANCHES] + [trend / f"{k}.json" for k in TAGS]
    files += [run / fn for fn in ("args.json", "last.pt", "ckpt_007704.pt", "train_log.csv",
                                    "alternating_gate.jsonl", "shadow_metrics.csv", "alternating_metrics.csv")]
    for file in files + [MANIFEST, trend / "clips.csv"]:
        source[str(file.relative_to(ROOT))] = sha(file)
    (out / "sources.sha256").write_text("".join(f"{v}  {k}\n" for k, v in source.items()))
    x = pd.read_csv(trend / "clips.csv", index_col="clip_id")
    m = pd.read_csv(MANIFEST, low_memory=False)
    m = m[m.split == "train"].sort_values(["stage", "clip_npz"]).reset_index(drop=True)
    assert len(x) == len(m) == 1036 and x.length.sum() == 351958
    assert (x.name == m.stage + "/" + m.clip_npz.str.split("/").str[-1].str[:-4]).all()
    assert (x.length == m.output_frames).all() and (x.stage == m.stage).all()
    x[["capture_id", "turn_band", "speed_band"]] = m[["capture_id", "turn_band", "speed_band"]]
    for k in BRANCHES:
        d = json.loads((run / f"eval_{k}.json").read_text())
        assert d["iteration"] == 7704 and d["n_rollouts"] == len(x) and set(d["per_clip"]) == set(x.name)
        x[k] = (~x.name.isin(d["failed"])).astype(int)
        assert len(x) - x[k].sum() == d["n_failed"]
        if k == "student_full":
            for dest, src in (("bits", "first_failure_bits"), ("step", "first_failure_frames")):
                x[dest] = x.name.map(lambda name: d[src][name][0])
            assert ((x.bits != 0) == (x.step > 0)).all() and ((x.bits == 0) == (x[k] == 1)).all()
            assert (x.step < x.length).all()
            assert sum(s["physical_success_count"] for s in d["per_stage"].values()) == d["physical_success_count"]
            x["return"] = x.name.map(d["per_clip"])
    results = []
    for k in TAGS:
        data = json.loads((trend / f"{k}.json").read_text())
        assert data["seed"] == 0 and not data["held_commands"] and data["weights"] == "deployed"
        values = np.array(data["outcomes"])
        assert values.shape == (len(x), 4)
        x[f"gate_{k}"] = values[:, 0]
        assert x[f"gate_{k}"].sum() == round(data["success"] * len(x))
        mask = x.stage.eq(CARRY)
        results.append(dict(tag=k, tracking=values[:, 0].sum(), physical=values[:, 1].sum(),
                            carry_short=values[mask & (x.length <= 500), 0].sum(),
                            carry_long=values[mask & (x.length > 500), 0].sum(),
                            both=values[:, :2].prod(axis=1).sum()))
    x["late_passes_of_6"] = x[[f"gate_{k}" for k in TAGS[-6:]]].sum(axis=1)
    pd.DataFrame(results).to_csv(out / "trend.csv", index=False)
    return x


def contrast(left, right, group):
    # Cluster on the recording. Different clips from one capture can share content.
    assert left.index.equals(right.index) and right.index.equals(group.index) and not group.isna().any()
    delta = right - left
    cluster = delta.groupby(group, sort=False).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(7704)
    draws = rng.integers(0, len(cluster), (5000, len(cluster)))
    sums = cluster[draws].sum(axis=1)
    lo, hi = np.quantile(100 * sums[:, 0] / sums[:, 1], [.025, .975])
    return dict(n=len(delta), groups=len(cluster), before=left.sum(), after=right.sum(), gain=(delta > 0).sum(),
                loss=(delta < 0).sum(), delta_pp=100*delta.mean(), lo_pp=lo, hi_pp=hi)


def verify_probes(raw, out, x):
    def read(name):
        return pd.read_csv(io.BytesIO(raw[name]))

    tables = {Path(k).stem: read(k).set_index("clip_id") for k in raw if k.startswith("probes/")}
    carry = x[x.stage == CARRY]
    summaries, comparisons = [], []
    for mode, frame in sorted(tables.items()):
        full = mode.startswith("full_")
        subset = x if full else carry
        assert frame.index.equals(subset.index)
        assert frame[["track", "physical", "survival"]].isin([0, 1]).all().all()
        assert (frame.physical <= frame.survival).all() and ((frame.failure_step < 0) == frame.track.eq(1)).all()
        assert (frame.failure_step < subset.length).all()
        same = (frame.track & frame.physical).sum()
        row = dict(mode=mode, n=len(frame), tracking=frame.track.sum(), physical=frame.physical.sum(),
                   survival=frame.survival.sum(), both=same, track_only=frame.track.sum()-same,
                   physical_only=frame.physical.sum()-same)
        if full:
            for key in ("track", "physical"):
                x[f"{mode}_{key}"] = frame[key]
            for stage, group in frame.groupby(subset.stage):
                row[stage[:2]+"_track"] = group.track.sum()
                row[stage[:2]+"_physical"] = group.physical.sum()
        else:
            assert (frame.length == subset.length).all() and (frame.bits.eq(0) == frame.track.eq(1)).all()
            assert np.allclose(frame.filter(like="projection_m").sum(axis=1), frame.box_m, atol=4e-6)
            row.update(long_track=frame.track[frame.length > 500].sum(), pos_only=frame.bits.eq(16).sum(),
                       ori_only=frame.bits.eq(32).sum(), simultaneous=frame.bits.eq(48).sum())
        summaries.append(row)
        if full or mode == "base":
            continue
        ref = "repeat" if mode.endswith("_repeat") else "base"
        for key in ("track", "physical"):
            comparisons.append(dict(reference=ref, mode=mode, metric=key,
                                    **contrast(tables[ref][key], frame[key], subset.capture_id)))
    for ref, mod in (("full_base", "full_sync"), ("full_repeat", "full_sync_repeat")):
        for key in ("track", "physical"):
            comparisons.append(dict(reference=ref, mode=mod, metric=key,
                                    **contrast(tables[ref][key], tables[mod][key], x.capture_id)))
    for key in ("track", "physical"):
        comparisons.append(dict(reference="paired_mean", mode="sync_mean", metric=key, **contrast(
            (tables["full_base"][key] + tables["full_repeat"][key]) / 2,
            (tables["full_sync"][key] + tables["full_sync_repeat"][key]) / 2, x.capture_id)))
    pd.DataFrame(summaries).to_csv(out / "probes.csv", index=False, float_format="%.0f")
    pd.DataFrame(comparisons).to_csv(out / "paired.csv", index=False, float_format="%.4f")
    x.to_csv(out / "clips.csv", encoding="utf-8-sig")
    x[x.student_full.eq(0)].sort_values(["late_passes_of_6", "stage", "step"]).to_csv(
        out / "failures.csv", encoding="utf-8-sig")
    w = read("wm.csv")
    assert w.clip_id.isin(carry.index).all() and not w.duplicated(["clip_id", "start"]).any()
    assert (w.start % 32 == 0).all() and (w.start+32 < w.clip_id.map(x.length)).all()
    assert np.isfinite(w.to_numpy()).all()
    for k in ("replay", "closed"):
        print(k, "box position threshold count matrix (sim rows, WM columns)")
        print(pd.crosstab(w.sim_max_box > .25, w[k+"_max_box"] > .25))
    w.describe(percentiles=[.5, .9, .95]).T.to_csv(out / "world.csv", float_format="%.6f")
    for k in ("base", "repeat"):
        mask = tables[k].query("bits == 16")
        print(k, len(mask), "translation majority", int((mask.root_projection_m > mask.box_m * .5).sum()),
              "median steps since 16 cm", (mask.failure_step-mask.box16_step).median())
        print(mask.filter(like="projection_m").mean())
    return pd.DataFrame(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True, help="Folder with probes/*.csv and wm.csv, or archive")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    x = originals(args.run.resolve(), args.out)
    if args.raw.is_dir():
        raw = {str(f.relative_to(args.raw)): f.read_bytes()
               for f in [args.raw / "wm.csv", *sorted((args.raw / "probes").glob("*.csv"))]}
    else:
        with zipfile.ZipFile(args.raw) as archive:
            raw = {name: archive.read(name) for name in archive.namelist()}
    summaries = verify_probes(raw, args.out, x)
    if args.raw.is_dir():
        with zipfile.ZipFile(args.out / "measurements.zip", "w") as archive:
            for name, content in raw.items():
                archive.writestr(zipfile.ZipInfo(name), content, compress_type=zipfile.ZIP_DEFLATED)
    template = Path(__file__).with_name("model_b_audit.html")
    if template.exists():
        fields = ["name", "length", "bits", "step", "live_a", "teacher_openloop", "late_passes_of_6",
                  "full_base_track", "full_repeat_track", "full_sync_track", "full_sync_repeat_track",
                  "full_base_physical", "full_repeat_physical", "full_sync_physical", "full_sync_repeat_physical"]
        clips_json = x[fields].to_json(orient="values", force_ascii=False).replace("<", r"\u003c")
        page = template.read_text().replace("__CLIPS__", clips_json)
        page = page.replace("__PROBES__", summaries.to_json(orient="records"))
        (args.out / "index.html").write_text(page)


if __name__ == "__main__":
    main()
