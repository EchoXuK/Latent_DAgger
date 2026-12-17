"""Open-loop WM audit on the same three recorded 32-action tapes, using the online sensor encoders."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from blinkmimic.box_carry import STAGES, task_motion, task_robot
from blinkmimic.dr import XiLayout
from blinkmimic.kinematics import Kinematics
from blinkmimic.networks import WorldModel, evaluation_weights
from blinkmimic.tri_latent import CAUSAL_VARIANTS, TriLatentPolicy, tri_world_kwargs
from blinkmimic.tri_training import carry_state


def match_events(predicted, truth, valid, tolerance):
    """Match only adjacent valid observations within the same tape, hand, event type and live segment."""
    result = np.zeros((2, 2, 3), dtype=np.int64)
    for column in range(valid.shape[1]):
        edges = np.diff(np.r_[False, valid[:, column], False].astype(int))
        for start, stop in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            for hand in (0, 1):
                pred = np.diff(predicted[start:stop, column, hand].astype(int))
                actual = np.diff(truth[start:stop, column, hand].astype(int))
                for kind, direction in enumerate((1, -1)):
                    p, y = np.flatnonzero(pred == direction), np.flatnonzero(actual == direction)
                    i = j = hits = 0
                    while i < len(p) and j < len(y):
                        if p[i] < y[j] - tolerance:
                            i += 1
                        elif y[j] < p[i] - tolerance:
                            j += 1
                        else:
                            hits += 1
                            i += 1
                            j += 1
                    result[hand, kind] += hits, len(p), len(y)
    return result


def event_metrics(counts):
    hits, pred, truth = map(int, counts)
    return dict(tp=hits, predicted=pred, observed=truth, precision=hits / pred if pred else None,
                recall=hits / truth if truth else None, f1=2 * hits / (pred + truth) if pred + truth else None)


def score_contacts(probabilities, labels, valid):
    p, y = probabilities[valid].ravel(), labels[valid].ravel()
    if not len(p):
        return None
    bins = np.minimum((p * 10).astype(int), 9)
    calibration = []
    for i in range(10):
        ix = bins == i
        if ix.any():
            calibration.append(dict(bin=i, n=int(ix.sum()), probability=float(p[ix].mean()), observed=float(y[ix].mean())))
    rows = dict(n=len(p), positive=int(y.sum()), brier=float(np.mean((p - y)**2)), calibration=calibration,
                ece=sum(v['n'] * abs(v['probability'] - v['observed']) for v in calibration) / len(p))
    for tol in (0, 1):
        counts = match_events(probabilities >= .5, labels, valid, tol)
        rows[f"tolerance_{tol}"] = {
            side: {kind: event_metrics(c) for kind, c in zip(("onset", "release"), matrix)}
            for side, matrix in zip(("left", "right", "both"), [*counts, counts.sum(0)])}
    return rows


@torch.inference_mode()
def probe(wm, pi, motion, layout, data, device):
    inputs = ("s", "f", "a", "a_prev", "xi", "stage", "valid", "contact")
    x = {key: data[key].to(device) for key in inputs}
    state = carry_state(x["s"][0])
    scene = motion.scene(x["f"][0])
    boxed = scene[:, 0].bool()
    xi = layout.normalize(x["xi"])
    z = None
    if pi is not None:
        z = pi.encode_all(data["hist"][0].to(device), data["image"][0].to(device), data["priv"][0].to(device))
        references = pi.normalize_goal(data["priv"][1:, :, 30:].to(device))
    horizons, probs = {}, []
    for t in range(32):
        args = state, x["a"][t], x["a_prev"][t], xi, scene
        if wm.causal_carry:
            state, logits = wm.step_carry(*args)
            probs.append(logits[:, 2:].sigmoid())
        elif pi is None:
            state = wm.step(*args)
        else:
            state, logits, z = wm.step_latent(*args, z, references[t])
            probs.append(logits[:, 2:].sigmoid())
        if t + 1 not in (1, 8, 32):
            continue
        error = wm.state_error(state, carry_state(x["s"][t+1]))
        horizons[t+1] = {}
        for stage, select in [("all", torch.ones_like(boxed)), *[(s, x["stage"] == i) for i, s in enumerate(STAGES)]]:
            valid = x["valid"][t] & select
            if not valid.any():
                continue
            box = error[valid & boxed]
            row = dict(n=int(valid.sum()), joint_rmse_deg=float(error[valid, 12:41].square().mean().sqrt().rad2deg()),
                       box_n=len(box))
            if len(box):
                row.update(box_position_rmse_cm=float(box[:, 70:73].square().sum(-1).mean().sqrt()*100),
                           box_orientation_rmse_deg=float(box[:, 73:76].square().sum(-1).mean().sqrt().rad2deg()))
            horizons[t+1][stage] = row
    result = dict(horizons=horizons)
    if probs:
        pred = torch.stack(probs).cpu().numpy()
        truth = x["contact"][:, :, 2:].cpu().numpy()
        live = (x["valid"][:-1] & boxed).cpu().numpy()
        stages = x["stage"].cpu().numpy()
        result["wrist"] = {name: score_contacts(pred, truth, live & group) for name, group in
                           [("all", np.ones_like(stages, bool)), *[(s, stages == i) for i, s in enumerate(STAGES[:3])]]}
    return result


def check_models(checkpoints, tapes, destination, device):
    checkpoints = [p for p in checkpoints if not (destination / f"wm_{p.stem}.json").exists()]
    if not checkpoints:
        return
    robot = task_robot("g1", "box_carry")
    layout = XiLayout(robot, device)
    kin = Kinematics(robot, device)
    motion = task_motion("box_carry", None, robot, kin, device)
    torch.backends.cuda.matmul.allow_tf32 = False
    for path in checkpoints:
        output = destination / f"wm_{path.stem}.json"
        ck = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
        args = ck["args"]
        variant = args.get("tri_variant") if args.get("policy_mode") == "tri_latent" else None
        pi = None
        if variant and variant not in CAUSAL_VARIANTS:
            pi = TriLatentPolicy(args["hist"], variant).to(device).eval()
            pi.load_state_dict(evaluation_weights(ck, online=True))
        wm = WorldModel(29, layout.dim, use_prev_action=robot.has_action_delay, object_state=True,
                        hidden=tuple(map(int, args["wm_hidden"].split(","))), structured=args["wm_structured"],
                        **(tri_world_kwargs(variant, kin, wm_weights=ck["wm"]) if variant else {})).to(device).eval()
        wm.load_state_dict(ck["wm"])
        result = dict(checkpoint=str(path.resolve()), iteration=ck["iteration"],
                      encoder_weights=None if wm.causal_carry else "online", tapes={})
        for tag in ("A55", "A120", "B120"):
            data = torch.load(tapes / f"windows_{tag}.pt", mmap=True, map_location="cpu", weights_only=True)
            result["tapes"][tag] = probe(wm, pi, motion, layout, data, device)
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False, indent=1))
        tmp.replace(output)
        print(f"Fixed action tapes complete for {path.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--tapes", type=Path, default=Path("logs/tri_latent_ab_audit/probes"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    check_models(args.checkpoints, args.tapes, args.out, args.device)
