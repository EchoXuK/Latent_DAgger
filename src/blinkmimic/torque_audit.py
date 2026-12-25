"""Opt-in 5 ms G1 wrist and box support diagnostics, one world per trace."""

from contextlib import contextmanager
from types import SimpleNamespace

import mujoco
import numpy as np


def compute_two_level_saturation(actuator_force, qfrc_actuator, actuator_limit, joint_limit, ratio=.98):
    """Limits are positive magnitudes for the unit-gear G1 wrist joints."""
    effective = np.minimum(actuator_limit, joint_limit)
    return (np.abs(actuator_force) >= ratio * np.asarray(actuator_limit),
            np.abs(qfrc_actuator) >= ratio * effective)


def _events(low):
    edges = np.diff(np.r_[0, low, 0])
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def split_event_windows(low, dt=.005, window_ms=100):
    """Partition one world's low-support mask. The first restored sample is time zero."""
    low = np.asarray(low, dtype=bool)
    if low.ndim != 1 or dt <= 0 or window_ms < 0:
        raise ValueError("expected one world, positive dt and nonnegative window")
    width = int(np.floor(window_ms / (1000 * dt) + 1e-9))
    pre, post, reconnect = np.zeros((3, len(low)), bool)
    for start, end in _events(low):
        pre[max(0, start - width):start] = True
        if end < len(low):
            reconnect[end] = True
            post[end + 1:end + width + 1] = True
    pre &= ~(low | reconnect)
    post &= ~(low | reconnect)
    overlap = pre & post
    return dict(pre=pre & ~overlap, during=low, reconnect=reconnect, post=post & ~overlap,
                overlap=overlap, baseline=~(pre | low | reconnect | post))


def _wrist_ids(model):
    names = [f"{side}_wrist_{axis}_joint" for side in ("left", "right") for axis in ("pitch", "yaw")]
    joints = [next(j for j in range(model.njnt) if model.joint(j).name.split("/")[-1] == name)
              for name in names]
    actuators = []
    for j in joints:
        ids = np.flatnonzero((model.actuator_trnid[:, 0] == j)
                             & (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
        if len(ids) != 1 or model.actuator_gear[ids[0], 0] != 1:
            raise ValueError(f"expected one unit-gear actuator on {model.joint(j).name}")
        actuators.append(int(ids[0]))
    return names, joints, actuators, model.jnt_dofadr[joints]


def _support(model, data):
    """Sum forces *on the box*, excluding support surfaces. MuJoCo reports force on geom2."""
    fz = normal = 0.
    wrists = [False, False]
    wrench = np.zeros(6)
    for i, contact in enumerate(data.contact):
        a, b = contact.geom
        ga, gb = model.geom(a).name, model.geom(b).name
        if gb == "box/box_geom":
            robot, sign = a, 1
        elif ga == "box/box_geom":
            robot, sign = b, -1
        else:
            continue
        name = model.body(model.geom_bodyid[robot]).name
        if not name.startswith("robot/"):
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        fz += sign * (wrench[:3] @ contact.frame.reshape(3, 3)[:, 2])
        if name.endswith(("_wrist_yaw_link", "_palm_link")):
            normal += max(0., wrench[0])
            if contact.dist <= contact.includemargin:
                wrists[int("right_" in name)] = True
    return fz, normal, wrists


def audit_substep_torque_and_support(model, samples, *, actuator_forcerange=None, dt=.005):
    """Consume successive MjData samples or (MjData, Fz_rob, summed_palm_normal) tuples.

    A fourth tuple field may supply (left_contact, right_contact) for S2 regrasp timing.
    A generator may reuse MjData. For DR, supply the world's full (nu,2) actuator ranges.
    The impact integral covers reconnection through +100 ms or the next loss, whichever comes first.
    """
    if not np.isclose(dt, .005):
        raise ValueError("expected 5 ms substeps")
    names, joints, aids, dofs = _wrist_ids(model)
    ar = np.asarray(model.actuator_forcerange if actuator_forcerange is None else actuator_forcerange)[aids]
    jr = model.jnt_actfrcrange[joints]
    records, contacts = [], []
    for sample in samples:
        if isinstance(sample, tuple):
            data, fz, normal = sample[:3]
            wrists = sample[3] if len(sample) == 4 else None
        else:
            data = sample
            fz, normal, wrists = _support(model, data)
        if wrists is not None:
            contacts.append(tuple(wrists))
        records.append((data.actuator_force[aids], data.qfrc_actuator[dofs], data.qvel[dofs], fz, normal))
    if not records:
        raise ValueError("empty substep trace")
    act, joint, vel, fz, normal = map(np.asarray, zip(*records))
    if not all(np.isfinite(x).all() for x in (act, joint, vel, fz, normal)):
        raise ValueError("nonfinite torque or support sample")

    def limits(ranges, values):
        magnitude = np.where(values < 0, -ranges[:, 0], ranges[:, 1])
        return np.where(magnitude > 0, magnitude, np.inf)

    a_sat, j_sat = compute_two_level_saturation(act, joint, limits(ar, act), limits(jr, joint))
    low = fz < 1.
    masks = split_event_windows(low, dt)

    def stats(mask):
        if not mask.any():
            return dict(n=0)
        O = np.abs(vel[mask]) > 22.0
        return dict(n=int(mask.sum()), actuator_rate=float(a_sat[mask].any(-1).mean()),
                    overspeed_22_count=int(O.any(-1).sum()),
                    overspeed_22_rate=float(O.any(-1).mean()),
                    overspeed_22_rate_by_joint=O.mean(0).tolist(),
                    joint_rate=float(j_sat[mask].any(-1).mean()),
                    actuator_rate_by_joint=a_sat[mask].mean(0).tolist(),
                    joint_rate_by_joint=j_sat[mask].mean(0).tolist(),
                    max_abs_qd=float(np.abs(vel[mask]).max()), p99_abs_qd=float(np.quantile(np.abs(vel[mask]), .99)),
                    max_abs_qd_by_joint=np.abs(vel[mask]).max(0).tolist(),
                    p99_abs_qd_by_joint=np.quantile(np.abs(vel[mask]), .99, axis=0).tolist())

    events = []
    width = int(round(.1 / dt))
    ticks = np.arange(len(low))

    def impact_stats(end, detached):
        stop = end + 1
        while stop < min(end + width + 1, len(low)) and not detached[stop]:
            stop += 1
        impact = normal[end:stop]
        return dict(peak_normal_n=float(impact.max()), above_150_n=bool(impact.max() > 150),
                    impulse_ns=float(impact.sum() * dt), impact_samples=len(impact))

    spans = _events(low)
    for i, (start, end) in enumerate(spans):
        left = max(start - width, spans[i - 1][1] + 1 if i else 0)
        right = min(end + width + 1, spans[i + 1][0] if i + 1 < len(spans) else len(low))
        row = dict(start=start, duration_ms=(end - start) * dt * 1000,
                   reconnect=end if end < len(low) else None,
                   pre=stats(masks["pre"] & (ticks >= left) & (ticks < start)),
                   during=stats((ticks >= start) & (ticks < end)),
                   post=stats(masks["post"] & (ticks > end) & (ticks < right)))
        if end < len(low):
            row.update(impact_stats(end, low))
        events.append(row)

    # A low net vertical force need not imply loss of both palms. Identify S2
    # candidates at control boundaries, then locate recontact at substep resolution.
    regrasp = []
    if contacts:
        if len(contacts) != len(low):
            raise ValueError("partial wrist contact trace")
        stride = round(.02 / dt)
        hands = np.asarray(contacts, dtype=bool)
        dual = ~hands.any(-1)
        both = hands[stride - 1::stride].all(-1)
        acquired = np.flatnonzero(both[1:] & both[:-1]) + 1
        for start, end in _events(dual[stride - 1::stride]):
            if not acquired.size or start <= acquired[0] or end - start > 2 or end >= len(both):
                continue
            reconnect = end * stride
            while dual[reconnect]:
                reconnect += 1
            regrasp.append(dict(start_tick=start, detached_ticks=end - start, reconnect=reconnect,
                                **impact_stats(reconnect, dual)))
    return dict(dt=dt, s2_regrasps=regrasp if contacts else None, joints=names, actuator_id=aids, dof_id=dofs.tolist(), actuator_forcerange=ar.tolist(),
                joint_actuatorfrcrange=jr.tolist(), actuator_force=act.tolist(), qfrc_actuator=joint.tolist(),
                joint_vel=vel.tolist(), Fz_rob=fz.tolist(), palm_normal_n=normal.tolist(),
                overall=stats(np.ones_like(low)), windows={k: stats(v) for k, v in masks.items()}, events=events)


@contextmanager
def record_substep_audit(env, world=0):
    """Short evaluation probes only. Read back one world without replacing the normal step loop."""
    import mujoco_warp as mjwarp

    if not env.eval_mode or not env.object_state or not 0 <= world < env.N:
        raise ValueError("expected a carry evaluation world")
    sim = env.sim
    model = sim.mj_model
    data = mujoco.MjData(model)
    if not np.isclose(model.opt.timestep, .005):
        raise ValueError("expected 5 ms substeps")
    ranges = sim.model.actuator_forcerange[:]
    limits = ranges[world if len(ranges) > 1 else 0].cpu().numpy().copy()
    report = {}
    samples = []

    def capture():
        mjwarp.get_data_into(data, model, sim.wp_data, world_id=world)
        forces = SimpleNamespace(actuator_force=data.actuator_force.copy(),
                                 qfrc_actuator=data.qfrc_actuator.copy(), qvel=data.qvel.copy())
        samples.append((forces, *_support(model, data)))

    previous = env.substep_probe
    env.substep_probe = capture
    try:
        yield report
    finally:
        env.substep_probe = previous
    report.update(audit_substep_torque_and_support(model, samples, actuator_forcerange=limits))
