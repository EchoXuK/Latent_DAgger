"""Measure actual 5 ms wrist torques on loaded zero-stand and carry clips."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch

from blinkmimic.phase0_eval import Deployment, add_probe_arguments
from blinkmimic.torque_audit import audit_substep_torque_and_support


def parse_stages(value):
    stages = tuple(s.strip() for s in value.split(","))
    if set(stages) - {"loaded05", "02_carry_move"} or len(set(stages)) != len(stages):
        raise argparse.ArgumentTypeError("expected loaded05 and/or 02_carry_move, without duplicates")
    return stages


def summarize_torque(rows):
    summary = dict(events=sum(len(row["events"]) for row in rows))
    for period in ("pre", "all"):
        stats = [r["overall"] if period == "all" else r["windows"]["pre"] for r in rows]
        n = summary[period + "_n"] = sum(s["n"] for s in stats)
        has_field = all("overspeed_22_count" in s for s in stats if s["n"])
        count = sum(s["overspeed_22_count"] for s in stats if s["n"]) if has_field else None
        summary[f"overspeed_22_{period}_count"] = count
        summary[f"overspeed_22_{period}_rate"] = count / n if n and has_field else None
        summary[f"overspeed_22_{period}_rate_by_joint"] = [
            sum(s["overspeed_22_rate_by_joint"][j] * s["n"] for s in stats if s["n"]) / n for j in range(4)
        ] if n and has_field else None
        for level in ("actuator", "joint"):
            hits = sum(s[level + "_rate"] * s["n"] for s in stats if s["n"])
            summary[f"{level}_{period}_rate"] = hits / n if n else None
    return summary


@torch.no_grad()
def run(args):
    stages = getattr(args, "stages", "loaded05")
    if isinstance(stages, str):
        stages = parse_stages(stages)
    sim = Deployment(args, pushes=True)
    m = sim.motion
    masks = {"loaded05": (m.clip_stage == 4) & ~m.is_recovery_stage & m.scenes[:, 0].bool(),
             "02_carry_move": (m.clip_stage == 1) & m.scenes[:, 0].bool()}
    groups = [masks[name].nonzero().flatten() for name in stages]
    if not all(len(g) for g in groups):
        raise ValueError("no clips for a requested torque stage")
    clips = torch.cat(groups).repeat(args.repeats)
    labels = [name for name, group in zip(stages, groups) for _ in range(len(group))] * args.repeats
    lengths = m.clip_len[clips]
    sim.reset(clips, lengths, causal=False)
    env = sim.env
    model = env.sim.mj_model
    ranges = env.sim.model.actuator_forcerange[:].cpu().numpy()
    steps = min(int(lengths.max()) - 1, args.steps or int(lengths.max()))
    counts = 4 * np.minimum(lengths.cpu().numpy() - 1, steps)
    # Keep only each clip's own substeps. Bound transient GPU storage even for long carry clips.
    data = [np.empty((n, model.nu + 2 * model.nv + 4), dtype=np.float32) for n in counts]
    samples = []

    def capture():
        d = env.sim.data
        samples.append(torch.cat((d.actuator_force[:], d.qfrc_actuator[:], d.qvel[:],
                                  sim.support.sample(), sim.camera.contacts()[:, 2:]), 1))

    env.substep_probe = capture
    try:
        start = 0
        for t in range(steps):
            sim.step()
            if len(samples) >= 128 or t + 1 == steps:
                chunk = torch.stack(samples).cpu().numpy()
                for i in np.flatnonzero(counts > start):
                    dest = data[i][start:start + len(chunk)]
                    dest[:] = chunk[:len(dest), i]
                start += len(chunk)
                samples.clear()
    finally:
        env.substep_probe = None
    rows = []
    extended = "02_carry_move" in stages
    for i, clip in enumerate(clips.tolist()):
        def records():
            a, b = model.nu, model.nu + model.nv
            for x in data[i]:
                yield (SimpleNamespace(actuator_force=x[:a], qfrc_actuator=x[a:b], qvel=x[b:-4]),
                       x[-4], x[-3], x[-2:].astype(bool))
        result = audit_substep_torque_and_support(model, records(), actuator_forcerange=ranges[i if len(ranges) > 1 else 0])
        if extended:
            result["stage"] = labels[i]
        rows.append(dict(clip=m.names[clip], **result))
    report = dict(kind="torque", seed=args.seed, steps=steps, worlds=rows)
    if extended:
        report["per_stage_summary"] = {s: summarize_torque([r for r in rows if r["stage"] == s]) for s in stages}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_probe_arguments(parser)
    parser.add_argument("--stages", type=parse_stages, default="loaded05")
    args = parser.parse_args()
    result = run(args)
    with args.output.open("w") as stream:
        json.dump(result, stream, allow_nan=False)
    print(",".join(args.stages), "worlds", len(result["worlds"]), "control steps", result["steps"])
