"""Closed-loop command-to-zero benchmark. Keep physics, sensors and actor history across the switch."""
import argparse
import json

import numpy as np
import torch

from g1_stand import CONFIRM, LIMITS, VERSION, first_run, measure

from blinkmimic.carry_task import CarryStudentTask
from blinkmimic.motion import CONTROL_DT as DT
from blinkmimic.phase0_eval import Deployment, add_probe_arguments

REGIMES = ("01_lift_to_zero", "02_carry_to_zero", "03_place_to_zero", "04_loco_to_zero")
COUNTS = (32, 48, 32, 30)


def runs(mask):
    edges = np.diff(np.r_[0, mask, 0])
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def quiet_metrics(trace, loaded, kicks, forces, safe):
    """trace[0] is the last pose before the switch, followed by one row per control step."""
    kind = "D" if loaded else "C"
    stand = measure(kind, trace, safe=safe)
    speed, yaw = trace[1:, 3], np.abs(trace[1:, 4])
    brake = first_run((speed < .15) & (yaw < .20))
    calm = (speed < LIMITS[kind].calm_mps) & (yaw < LIMITS[kind].calm_rad_s)
    # A kick is applied after its transition. For sustained forces, time recovery from release.
    events = [("kick", int(i), int(i + 1)) for i in np.flatnonzero(kicks)]
    events += [("force", i, j) for i, j in runs(forces)]
    recoveries = []
    for kind, start, end in sorted(events):
        lag = first_run(calm[end:])
        recoveries.append(dict(kind=kind, step=start, recovery_s=None if lag is None else (lag + 1) * DT,
                               within_2s=lag is not None and (lag + 1) * DT <= 2.))
    def seconds(t):
        return None if t is None else (t + 1) * DT
    return dict(brake_time_s=seconds(brake), settle_time_s=stand["settle_time_s"], stand=stand,
                settled_total_s=int(calm.sum()) * DT, post_settle_drift_m=stand["drift_m"],
                post_settle_yaw_deg=stand["drift_deg"], disturbances=recoveries,
                re_settle_within_2s_rate=rate(sum(x["within_2s"] for x in recoveries), len(recoveries)))


def rate(k, n):
    return k / n if n else None


def support_metrics(hands, drop, vz, safe, upright, normal, stride, sub_hands):
    """Start from the verified two-wrist acquisition at the switch, without a new grace period."""
    both, dual = hands.all(1), ~hands.any(1)
    spans = runs(dual)
    longest = max((b - a for a, b in spans), default=0)
    core = bool(safe and upright and both[-1] and not any(b - a >= 3 for a, b in runs(~both))
                and len(spans) <= 2 and 50 * dual.sum() <= len(dual) and vz.min() >= -.35 and drop.max() <= .04)
    impacts = []
    for a, b in spans:
        if b == len(dual):
            continue
        t = b * stride
        while t < len(normal) and not sub_hands[t].any():
            t += 1
        if t == len(normal):
            continue
        stop = t + 1
        while stop < min(len(normal), t + 5 * stride + 1) and sub_hands[stop].any():
            stop += 1
        values = normal[t:stop]
        impacts.append(dict(start=a, end=b, reconnect_sample=t, peak_n=float(values.max()),
                            impulse_ns=float(values.sum() * DT / stride), ok=bool(values.max() <= 150)))
    return dict(K_core=core, **{f"S{k}": core and longest <= k for k in range(3)},
                max_dual_streak=longest, dual_detach_events=len(spans), dual_fraction=float(dual.mean()),
                max_cmd_comp_drop_m=max(0., float(drop.max())), drop_025_ok=bool(drop.max() <= .025),
                min_rel_vz_mps=float(vz.min()), impacts=impacts,
                peak_normal_n=max((x["peak_n"] for x in impacts), default=None),
                impact_pass_rate=rate(sum(x["ok"] for x in impacts), len(impacts)))


def summarize(rows):
    result = {}
    for name in REGIMES:
        group = [r for r in rows if r["regime"] == name]
        n, switched, passed = len(group), sum(r["switched"] for r in group), sum(r["passed"] for r in group)
        impacts = [x for r in group if r["switched"] for x in r.get("impacts", [])]
        events = [x for r in group if r["switched"] for x in r["disturbances"]]
        result[name] = dict(N_total=n, N_switched=switched, N_pass=passed, end_to_end_rate=rate(passed, n),
                            conditional_rate=rate(passed, switched), impact_events=len(impacts),
                            impact_pass_rate=rate(sum(x["ok"] for x in impacts), len(impacts)),
                            re_settle_within_2s_rate=rate(sum(x["within_2s"] for x in events), len(events)))
    return result


def select(motion, limit):
    selected = []
    for stage, count in enumerate(COUNTS):
        ids = (motion.clip_stage == stage).nonzero().flatten()
        ordered = ids[motion.clip_len[ids].argsort(stable=True)]
        n = min(len(ids), count, limit or count)
        if n:
            selected.append(ordered[((torch.arange(n, device=ids.device) * 2 + 1) * len(ids)) // (2 * n)])
    if not selected:
        raise ValueError("no switch candidates")
    return torch.cat(selected)


@torch.no_grad()
def run(args):
    runner = Deployment(args, pushes=args.profile == "push_dr")
    m = runner.motion
    clips = select(m, args.max_clips_per_regime).repeat(args.repeats)
    stage = m.clip_stage[clips]
    steps = args.steps or 2000
    # Finish manipulation clips. For continuous carry/loco, cut the moving policy at 2 s.
    cut = m.clip_len[clips] - 1
    cut = torch.where((stage == 1) | (stage == 3), cut.clamp_max(100), cut)
    if args.steps:
        cut = cut.clamp_max(steps)
    runner.reset(clips, cut + steps + 1, causal=True)
    env = runner.env
    scene = m.scenes[clips]
    initial = CarryStudentTask.box_bottom(env.state(), scene)
    masses = env.sim.model.body_mass[:, env.box_body].tolist()
    stride = 4 if args.substep_impact else 1
    support = []
    def sample():
        support.append(torch.cat((runner.support.sample(), runner.camera.contacts()[:, 2:]), 1))
    if args.substep_impact:
        env.substep_probe = sample
    history = []
    loaded = stage < 0
    bearing = loaded
    for t in range(int(cut.max()) + steps):
        switched = t >= cut
        loaded = torch.where(t == cut, bearing, loaded)
        cmd, finite = runner.step(zero=switched, loaded=loaded, switch=t == cut)
        if not args.substep_impact:
            sample()
        s = env.state()
        p, R, v, w, _, _, box, _, bv, bw = s
        bottom = CarryStudentTask.box_bottom(s, scene)
        distance = (box[:, :2] - p[:, :2]).norm(dim=-1)
        r20, r21, rzz = R[:, 2].unbind(-1)
        bend = ((stage == 0) | (stage == 2) | ((stage == 1) & (rzz >= .15))) & ~switched
        tilt = (rzz < -.30) | ((rzz < .35) & (~bend | (r20 > -.2) | (r21.abs() > .55)))
        fall = (p[:, 2] < .18) | tilt | ~finite
        table = scene[:, 7:10]
        top = table[:, 2] + .01
        floor = (bottom <= .04) & ((box[:, :2] - m.box_pos[m.clip_end[clips], :2]).norm(dim=-1) <= .25)
        placed = torch.where(top <= .04, floor, ((bottom - top).abs() <= .04) &
                             ((box[:, :2] - table[:, :2]).abs().amax(-1) <= .2))
        placed &= (bv.norm(dim=-1) <= .15) & (bw.norm(dim=-1) <= .50)
        # Keep carrying through brief vertical unloading of a freely held box.
        airborne = (bottom > .04) & ((bottom - top).abs() > .04) & ((stage != 0) | (bottom - initial > .04))
        bearing = ((stage != 3) & (support[-1][:, 0].ge(1.) | (airborne & runner.contacts[:, 2:].any(-1))))
        columns = [*p[:, :2].unbind(1), v[:, :2].norm(dim=-1), w[:, 2].abs(), fall,
                   CarryStudentTask.upright(s), bottom - initial, placed, (bottom < .03) | (distance > .90),
                   box[:, 2] - p[:, 2], cmd[:, 9], bv[:, 2] - v[:, 2], loaded,
                   env.last_kick if env.push_enabled else stage < 0,
                   runner.force_active if env.force_enabled else stage < 0, ~finite,
                   torch.atan2(R[:, 1, 0], R[:, 0, 0])]
        history.append(torch.stack(columns, 1))
    data = torch.stack(history).cpu().numpy()
    forces = torch.stack(support).cpu().numpy()
    rows = []
    for i, (clip, k, start) in enumerate(zip(clips.tolist(), stage.tolist(), cut.tolist())):
        trace = data[:start + steps, i]
        samples = forces[:stride * len(trace), i]
        hands = samples[stride - 1::stride, 2:].astype(bool)
        before, after = trace[:start], trace[start:]
        previous = hands[max(0, start - 2):start]
        loaded = bool(after[0, 12])
        acquired = len(previous) == 2 and previous.all()
        eligible = (acquired and before[-1, 6] >= .05 if k == 0 else acquired if k == 1 else
                    before[-1, 7] and len(previous) == 2 and not previous.any() if k == 2 else
                    np.linalg.norm(before[-1, :2] - before[0, :2]) > .05)
        switched = bool(eligible and not before[:, 4].any() and (loaded == (k < 2)))
        finite = bool(np.isfinite(trace).all() and np.isfinite(samples).all() and not trace[:, 15].any())
        safe = bool(finite and not after[:, 4].any() and not (loaded and after[:, 8].any()))
        clean = np.nan_to_num(after.astype(float), nan=0., posinf=0., neginf=0.)
        window = trace[start - 1:, [0, 1, 16, 2, 3]]
        metrics = quiet_metrics(window, loaded, clean[:, 13], clean[:, 14], safe)
        upright = bool(after[-1, 5])
        passed = switched and safe and upright
        if loaded:
            post = samples[start * stride:]
            drop = (float(before[-1, 9]) - clean[0, 10]) - (clean[:, 9] - clean[:, 10])
            metrics.update(support_metrics(hands[start:], np.nan_to_num(drop), clean[:, 11], safe and acquired, upright,
                                           np.nan_to_num(post[:, 1].astype(float), posinf=0., neginf=0.),
                                           stride, post[:, 2:].astype(bool)))
            passed &= metrics["S2"]
        if args.profile == "calm_dr":
            passed &= metrics["stand"]["passed"] and all(x["ok"] for x in metrics.get("impacts", []))
        rows.append(dict(clip=m.names[clip], stream_id=env.common_schedule.stream_ids[i], regime=REGIMES[k], switched=switched, switch_step=start,
                         loaded=loaded, box_mass=masses[i], finite=finite, safe=safe, passed=bool(passed), **metrics))
    return dict(kind="zero", profile=args.profile, seed=args.seed, steps=steps, impact_dt=DT / stride,
                gate_scorer_version=VERSION, brake_thresholds=dict(speed=.15, yaw_rate=.20),
                confirmation_s=CONFIRM * DT, settle_thresholds=dict(speed=LIMITS["C"].calm_mps, yaw_rate=.06),
                smoke=bool(args.steps), per_regime=summarize(rows), worlds=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_probe_arguments(parser)
    parser.add_argument("--profile", choices=("calm_dr", "push_dr"), default="calm_dr")
    parser.add_argument("--max_clips_per_regime", type=int)
    parser.add_argument("--substep_impact", action="store_true")
    args = parser.parse_args()
    result = run(args)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=1))
    print(args.profile, "regime | pass/total | pass/switched")
    for name, row in result["per_regime"].items():
        print(f"{name} | {row['N_pass']}/{row['N_total']} | {row['N_pass']}/{row['N_switched']}")
