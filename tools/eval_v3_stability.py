"""Offline G1 Sim2Sim benchmark. Never import the diagnostic projection in deployment."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np

from deploy.config import G1_JOINT_NAMES, MODEL, MODES, Q0, SCALE, config
from deploy.controller.fsm import Controller
from deploy.controller.onnx_runner import OnnxRunner
from deploy.run_sim2sim import Script
from deploy.sim.run_sim_loop import Simulator


def partner(name):
    return name.replace('left_', '@').replace('right_', 'left_').replace('@', 'right_')


PERM = [G1_JOINT_NAMES.index(partner(n)) for n in G1_JOINT_NAMES]
SIGN = np.array([-1 if '_roll_' in n or '_yaw_' in n else 1 for n in G1_JOINT_NAMES], np.float32)


def reflect(x):
    return x[..., PERM] * SIGN


def mirror_inputs(feed):
    h = feed['body_history']
    q, qd, w, g, a = np.split(h, [29, 58, 61, 64], -1)
    polar = np.array([1, -1, 1], np.float32)
    cmd = feed['command'].copy()
    cmd[:, 1:3] *= -1
    return dict(feed, command=cmd, body_history=np.concatenate(
        (reflect(q), reflect(qd), -w * polar, g * polar, reflect(a)), -1))


class ProjectionProbe(OnnxRunner):
    def evaluate(self, feed):
        actions, latent, finite, peak = super().evaluate(feed)
        if feed["command"][0, 3] > .5 and feed["alpha_d"].item() == 0:
            other, _, ok, size = super().evaluate(mirror_inputs(feed))
            actions = .5 * (actions + reflect(other))
            finite, peak = finite & ok, np.maximum(peak, size)
        return actions, latent, finite, peak


def metrics(samples, hz):
    rows = np.asarray(samples)
    drift = np.linalg.norm(rows[:, :2] - rows[0, :2], axis=1)
    yaw = np.rad2deg(np.unwrap(rows[:, 2]))
    q = rows[:, 7:]
    spectrum = np.abs(np.fft.rfft((q-q.mean(0))*np.hanning(len(q))[:, None], axis=0))**2
    f = np.fft.rfftfreq(len(q), 1/hz)
    band = (f >= 4) & (f <= 5.5)
    ds = rows[:, 3:5].prod(1).mean()
    return dict(peak_m=float(drift.max()), net_deg=float(yaw[-1]-yaw[0]),
                absolute_deg=float(np.abs(np.diff(yaw)).sum()), ds=float(ds),
                left=float(rows[:, 3].mean()), right=float(rows[:, 4].mean()),
                grip=float(rows[:, 5].mean()), z_m=float(rows[:, 6].mean()),
                leg_4_5hz_fraction=float(spectrum[band].sum()/max(1e-20, spectrum[1:].sum())))


def loaded_clip(sample):
    # C_ contains both empty and loaded captures. Fail closed on ambiguous layouts.
    with np.load(sample) as data:
        boxed = {"object_pos_w", "object_quat_w", "joint_pos", "carry_box_selected_size_cm",
                 "base_pos_w", "base_quat_w"}.issubset(data.files)
        empty = {"root_pos", "root_quat", "dof_pos"}.issubset(data.files)
        if boxed == empty:
            raise ValueError(f"unrecognized stand clip layout: {sample}")
        return boxed


def run(case):
    mode, name, projected, velocity, decel, seconds, model, out = case
    cfg = deepcopy(config())
    sample = Path(name) if name.endswith(".npz") else None
    if name.startswith(("A_", "B_", "C_")) and sample is None:
        sample = (Path(__file__).resolve().parents[1]/"box_carry_three_stage_v2/augmented_zero_stand_v2"
                  / f"05_zero_stand/train/{name}.npz")
    loaded = loaded_clip(sample) if sample else name == "loaded"
    cfg.update(scene="empty", physics_mode=mode)
    if loaded:
        from blinkmimic.box_carry import OMNICONTACT_JOINTS
        sample = sample or Path(__file__).resolve().parents[1]/"box_carry_three_stage_v2/augmented_zero_stand_v2/05_zero_stand/train/B_00.npz"
        with np.load(sample) as data:
            cfg["box"]["half_size"] = (data["carry_box_selected_size_cm"]/200.).tolist()
            joints = data["joint_pos"][0, [OMNICONTACT_JOINTS.index(k) for k in G1_JOINT_NAMES]]
            loaded_q = np.concatenate((data["base_pos_w"][0], data["base_quat_w"][0], joints,
                                       data["object_pos_w"][0], data["object_quat_w"][0]))
    assert not cfg["gantry"]["safety_harness"] and not (projected and loaded)
    sim = Simulator(cfg)
    hz, d = sim.hz, sim.d
    runner = (ProjectionProbe if projected else OnnxRunner)(model)
    ctrl = Controller(runner, cfg, out / "faults")
    script = Script("full_cycle", hz)
    release = None
    if loaded:
        d.qpos[:] = loaded_q
        d.qvel[:] = 0
        mj.mj_forward(sim.m, d)
        sim.gantry.enter("SLACK", d)
        ctrl.enter("POLICY_ACTIVE", 0., sim.observe(True))
        # Explicit operator command, independent of the uncalibrated auto planner.
        ctrl.manager.auto = False
        ctrl.manager.select(2)
        release = 0
    if not loaded and sample:
        with np.load(sample) as data:
            d.qpos[:3] = data['root_pos'][0]
            d.qpos[3:7] = data['root_quat'][0, [3, 0, 1, 2]]
            d.qpos[7:36] = data['dof_pos'][0]
        d.qvel[:] = 0
        mj.mj_forward(sim.m, d)
        sim.gantry.enter("SLACK", d)
        ctrl.enter("POLICY_ACTIVE", 0., sim.observe(True))
        release = 0
    brake = anchor = None
    trace = []
    duration = round(hz*seconds)
    failure = None
    speeds = []
    ref_height = None
    max_drop = 0.
    missing = max_missing = 0
    for i in range(duration + 25*hz):
        tick = i % sim.decimation == 0
        keys = []
        if release is None:
            if sim.gantry.state != "SLACK":
                _, keys = script.step(i, sim.gantry.state)
                if "9" in keys:
                    sim.control("9")
            elif tick:
                release = i
        if release is not None and tick:
            start = release if sample else release + hz
            if i == start:
                keys = list("3X" if loaded else "1")
                ctrl.manager.request[:] = velocity
            if i == start + (5*hz if any(velocity) else 0):
                if any(velocity) and not np.allclose(ctrl.cmd[:3], velocity, atol=1e-5):
                    raise AssertionError(("command never reached target", name, ctrl.cmd[:3]))
                brake = (i, d.qpos[:2].copy())
                ctrl.manager.config["deceleration"][0] = decel
                keys += ["X"]
        s = sim.observe(tick)
        low = ctrl.tick(i/hz, s, keys, tick)
        if ctrl.reason:
            failure = ctrl.reason
            break
        if brake is not None and anchor is None and tick and not ctrl.cmd[:3].any():
            anchor = (i, d.qpos[:2].copy())
        if release is not None and any(velocity) and i >= start + hz and brake is None:
            w, x, y, z = d.qpos[3:7]
            yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            speeds.append(np.cos(yaw)*d.qvel[0]+np.sin(yaw)*d.qvel[1])
        if anchor is not None:
            if ctrl.cmd[:3].any():
                failure = 'nonzero during hold'
                break
            w, x, y, z = d.qpos[3:7]
            c = sim.contact
            if loaded and tick:
                height = d.qpos[38] - d.qpos[2] - ctrl.cmd[9]
                if ref_height is None:
                    ref_height = height
                max_drop = max(max_drop, ref_height-height)
                missing = 0 if c.left_wrist or c.right_wrist else missing+1
                max_missing = max(max_missing, missing)
            trace.append((*d.qpos[:2], np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)),
                          c.left_foot, c.right_foot, c.left_wrist and c.right_wrist,
                          d.qpos[2], *d.qpos[7:19]))
            if len(trace) == duration + 1:
                break
        sim.step(i/hz, low)
        ctrl.delivered()
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            failure = 'nonfinite'
            break
    ctrl.finish()
    result = dict(hz=hz, case=name, projection=projected, decel=decel, velocity=velocity,
                  duration=max(0, len(trace)-1)/hz, fault=failure,
                  forward_gain=float(np.mean(speeds)/velocity[0]) if speeds and velocity[0] else None)
    result.update(max_cmd_comp_drop_m=float(max_drop), max_dual_streak=max_missing,
                  request_peak=ctrl.safety.request_peak.tolist(),
                  saturation_duty=(ctrl.safety.saturated/max(ctrl.safety.requests, 1)).tolist())
    if anchor is not None and len(trace) > 1:
        result.update(metrics(trace, hz), brake_m=float(np.linalg.norm(anchor[1]-brake[1])),
                      brake_s=(anchor[0]-brake[0])/hz)
    result['pass_hold'] = bool(len(trace) == duration+1 and not failure and result['peak_m'] <= .05
                               and abs(result['net_deg']) <= 5 and result['ds'] >= .99
                               and max_drop <= .04 and max_missing <= 2
                               and (not loaded or (trace[-1][5] and result['grip'] >= .98)))
    return result


def cases(args):
    decel = config()["velocity"]["deceleration"][0]
    cohort = json.loads(args.cohort.read_text()) if args.cohort else None
    for mode in MODES:
        for name, velocity in [('stand', (0, 0, 0)), ('loaded', (0, 0, 0)),
                               *((k, (0, 0, 0)) for k in ('A_00', 'A_03', 'C_00', 'C_01')),
                               ('forward', (.4, 0, 0)), ('fast', (.8, 0, 0)), ('reverse', (-.4, 0, 0)),
                               ('lateral', (0, .4, 0)), ('turn', (0, 0, .6))]:
            if cohort is not None:
                if name == 'stand':
                    for sample in cohort:
                        yield mode, sample, False, velocity, decel, args.seconds, args.model, args.output.parent
                elif any(velocity):
                    yield mode, name, False, velocity, decel, args.seconds, args.model, args.output.parent
                continue
            for projection in ([False] if name == 'loaded' else [False, True]):
                yield mode, name, projection, velocity, decel, args.seconds, args.model, args.output.parent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--seconds', type=float, default=180.)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cohort', type=Path, help='validation stand clips for single-pass release evaluation')
    parser.add_argument('--case-index', type=int, help='run a single isolated case by index')
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    suite = list(cases(args))
    if args.case_index is not None:
        print(json.dumps(run(suite[args.case_index]), allow_nan=False))
        raise SystemExit

    def isolated(i):
        result = subprocess.run([sys.executable, "-X", "faulthandler", __file__, "--case-index", str(i),
                                 "--seconds", str(args.seconds), "--model", str(args.model),
                                 "--output", str(args.output), *(["--cohort", str(args.cohort)] if args.cohort else [])], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"{suite[i][:5]} exited {result.returncode} {result.stderr[-2000:]} {result.stdout[-500:]}")
        return json.loads(result.stdout.splitlines()[-1])

    with args.output.open('x') as stream, ThreadPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(isolated, i) for i in range(len(suite))]
        failed = 0
        for job in as_completed(jobs):
            try:
                row = job.result()
            except Exception as exc:
                print(exc, file=sys.stderr, flush=True)
                failed += 1
                continue
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(row, flush=True)
        if failed:
            raise SystemExit(f"{failed} failed cases")
