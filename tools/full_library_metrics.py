"""Materialize five time-aligned sets of control frames and CSV indexes from full_library_rollout."""
import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

import mujoco as mj
import numpy as np

from blinkmimic.box_carry import CARRY_ASSET, CARRY_TERMINATION_BODIES, OMNICONTACT_JOINTS
from blinkmimic.self_collision import BUCKETS, collision_pairs
from blinkmimic.table_geom import DEFAULT_SLAB, TableSpec, table_boxes

GROUPS = ("reference", "teacher", "student_safety", "student_train", "student_corrected")
# Source file and first-stop column (strict, safety, training).
RUNS = (("reference", None), ("teacher", 0), ("student", 1), ("student", 2), ("corrected", 1))
DT = .02
GAP_CAP = .05


def self_geom_distance(m, d, a, b, witness):
    """Retry inconsistent zero-distance CCD results without changing relative geometry."""
    dist = mj.mj_geomDistance(m, d, a, b, mj.mjMAXVAL, witness)
    if dist == 0. and np.linalg.norm(witness[:3] - witness[3:]) > 1e-7:
        original = d.geom_xpos[[a, b]]
        try:
            for shift in (.03125, -.357, .861, -1.277):
                d.geom_xpos[[a, b]] = original + shift
                dist = mj.mj_geomDistance(m, d, a, b, mj.mjMAXVAL, witness)
                if dist != 0.:
                    break
        finally:
            d.geom_xpos[[a, b]] = original
    return dist


def self_collision_frames(pen, sizes, reference=None):
    """Reduce after applying the reference allowance to each individual Tier R pair."""
    cuts = np.cumsum(sizes)
    soft = pen[:, cuts[2]:]
    ref = soft if reference is None else reference[:len(pen), cuts[2]:]
    result = dict(self_col_pen=pen.max(1), self_col_tier_h=pen[:, :cuts[2]].max(1),
                  self_col_tier_r_excess=np.maximum(soft - np.maximum(ref, .005), 0).max(1))
    for name, values in zip(BUCKETS, np.split(pen, cuts[:-1], axis=1)):
        result["self_col_" + name] = values.max(1)
    return result


def self_collision_metrics(a):
    depth = a["self_col_pen"]
    result = dict(self_col_frames=int((depth > 0).sum()), self_col_peak_m=float(depth.max()),
                  self_col_10mm_frames=int((depth > .010).sum()))
    for name in (*BUCKETS, "tier_h", "tier_r_excess"):
        key = "self_col_" + name
        result[key + "_frames"] = int((a[key] > 0).sum())
        result[key + "_peak_m"] = float(a[key].max())
    return result


class Geometry:
    """Query robot colliders against each actual tabletop, independent of simulation contact masks."""
    def __init__(self, joints):
        spec = mj.MjSpec.from_file(str(CARRY_ASSET))
        spec.worldbody.add_geom(name="slab", type=mj.mjtGeom.mjGEOM_BOX,
                                size=DEFAULT_SLAB, contype=0, conaffinity=0)
        self.m = m = spec.compile()
        self.d = mj.MjData(m)
        self.body_names = [m.body(i).name for i in range(1, m.nbody)]
        self.slab = m.geom("slab").id
        self.g = np.flatnonzero((m.geom_bodyid != 0) & ((m.geom_contype | m.geom_conaffinity) != 0))
        pairs = collision_pairs(m)
        self.sizes = tuple(map(len, pairs.values()))
        self.pairs = np.array([p for group in pairs.values() for p in group])
        self.local_pairs = np.searchsorted(self.g, self.pairs)
        self.joints = [m.joint(name).id for name in joints]
        self.jadr = m.jnt_qposadr[self.joints]
        self.limits = m.jnt_range[self.joints].T.astype("f")
        self.feet = np.array([np.flatnonzero((m.geom_bodyid[self.g] == m.body(side+"_ankle_roll_link").id)
                                            & (m.geom_type[self.g] == mj.mjtGeom.mjGEOM_SPHERE))
                              for side in ("left", "right")])
        assert self.feet.shape == (2, 4) and (m.geom_type[self.g[self.feet]] == mj.mjtGeom.mjGEOM_SPHERE).all()
        self.ankles = [self.body_names.index(side+"_ankle_roll_link") for side in ("left", "right")]
        self.knees = [self.body_names.index(side+"_knee_link") for side in ("left", "right")]
        self.key = [self.body_names.index(b) for b in CARRY_TERMINATION_BODIES]

    def evaluate(self, state, tables, reference=None):
        m, d, g = self.m, self.d, self.g
        n = len(state)
        qpos = np.empty((n, m.nq))
        qpos[:, :7] = state[:, :7]
        qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
        qpos[:, self.jadr] = state[:, 13:42]
        bodies = np.empty((n, m.nbody-1, 3), "f")
        anchors = np.empty((n, 29, 3), "f")
        pos = np.empty((n, len(g), 3))
        rot = np.empty((n, len(g), 9))
        root_R = np.empty((n, 3, 3))
        for i in range(n):
            d.qpos[:] = qpos[i]
            mj.mj_fwdKinematics(m, d)
            bodies[i] = d.xpos[1:]
            root_R[i] = d.xmat[1].reshape(3, 3)
            anchors[i] = d.xanchor[self.joints]
            pos[i] = d.geom_xpos[g]
            rot[i] = d.geom_xmat[g]
        # Cull using bounding spheres, then query the original oriented shapes (including flat palms).
        pen = np.zeros((n, len(self.pairs)), "f")
        left, right = self.local_pairs.T
        close = (norm(pos[:, left] - pos[:, right]) <= m.geom_rbound[self.pairs].sum(1))
        witness = np.empty(6)
        for frame, pair in zip(*np.nonzero(close)):
            ids = self.pairs[pair]
            d.geom_xpos[ids] = pos[frame, self.local_pairs[pair]]
            d.geom_xmat[ids] = rot[frame, self.local_pairs[pair]]
            pen[frame, pair] = max(0., -self_geom_distance(m, d, *ids, witness))
        collision = self_collision_frames(pen, self.sizes, reference)
        if reference is None:
            collision["_ref_pair_pen"] = pen
        sole = (pos[:, self.feet, 2] - m.geom_size[g[self.feet], 0]).min(-1)
        gap = np.full((n, 2, len(self.body_names)), GAP_CAP, "f")
        for t, _, center, half, rotation in table_boxes(tables):
            d.geom_xpos[self.slab] = center
            d.geom_xmat[self.slab] = rotation.ravel()
            m.geom_size[self.slab] = half
            m.geom_rbound[self.slab] = np.linalg.norm(half)
            lower = np.maximum(np.abs((pos - center) @ rotation) - half, 0.)
            close = (lower**2).sum(-1) <= (m.geom_rbound[g]+GAP_CAP)**2
            for i, j in zip(*np.nonzero(close)):
                geom = g[j]
                body = m.geom_bodyid[geom]-1
                d.geom_xpos[geom] = pos[i, j]
                d.geom_xmat[geom] = rot[i, j]
                dist = mj.mj_geomDistance(m, d, geom, self.slab, mj.mjMAXVAL, witness)
                # Same degeneracy guard as blinkmimic.table_geom.TableGeom.query.
                if dist == 0. and np.linalg.norm(witness[:3]-witness[3:]) > 1e-7:
                    for shift in (.03125, -.357, .861, -1.277):
                        d.geom_xpos[geom] = pos[i, j] + shift
                        d.geom_xpos[self.slab] = center.astype(float) + shift
                        dist = mj.mj_geomDistance(m, d, geom, self.slab, mj.mjMAXVAL, witness)
                        if dist != 0.:
                            break
                    d.geom_xpos[self.slab] = center
                gap[i, t, body] = min(gap[i, t, body], dist)
        return dict(body_xyz=bodies, joint_xyz=anchors, root_R=root_R.astype("f"),
                    sole_z=sole.astype("f"), ankle_z=bodies[:, self.ankles, 2],
                    knee_z=bodies[:, self.knees, 2], table_gap=gap, **collision)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else None


def angle_delta(a, b):
    return np.arctan2(a[:, 1]*b[:, 0]-a[:, 0]*b[:, 1], (a*b).sum(1))


def quat_distance(a, b):
    a, b = a.astype(float), b.astype(float)
    a /= norm(a)[:, None]
    b /= norm(b)[:, None]
    return (4*np.arcsin(np.clip(np.minimum(norm(a-b), norm(a+b))*.5, 0, 1))).astype("f")


def tracking_errors(v, ref, n, present):
    # The MDP uses the yaw of the relative rotation for the seven termination bodies.
    delta_R = v["root_R"] @ ref["root_R"][:n].transpose(0, 2, 1)
    angle = np.arctan2(delta_R[:, 1, 0], delta_R[:, 0, 0])
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    key = ref["body_xyz"][:n, geo.key] - ref["root_p"][:n, None]
    x, y = key[:, :, 0], key[:, :, 1]
    key[:, :, 0], key[:, :, 1] = c*x-s*y, s*x+c*y
    key += v["root_p"][:, None]
    key[:, :, 2] -= v["root_delta"][:, 2:3]
    v["key_max_error"] = norm(key - v["body_xyz"][:, geo.key]).max(1)
    v["tilt_error"] = np.abs(v["root_R"][:, 2, 2]-ref["root_R"][:n, 2, 2])
    # Compare the two box poses in their respective causal pelvis heading frames.
    err = v["yaw_error"]
    c, s = np.cos(err), np.sin(err)
    diff = ref["box_p"][:n] - ref["root_p"][:n]
    x, y = diff[:, 0], diff[:, 1]
    diff[:, 0], diff[:, 1] = c*x-s*y, s*x+c*y
    v["box_local_error"] = norm(v["box_p"]-v["root_p"]-diff) * present
    c, s = np.cos(err*.5), np.sin(err*.5)
    w, x, y, z = ref["box_quat"][:n].T
    aligned = np.stack((c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w), -1)
    v["box_local_angle_error"] = quat_distance(v["box_quat"], aligned) * present


def derive(state, yaw, scene, ref, tables):
    p, q, box = state[:, :3], state[:, 13:42], state[:, 71:74]
    v = geo.evaluate(state, tables, None if ref is None else ref["_ref_pair_pen"])
    v.update(root_p=p, root_quat=state[:, 3:7], root_v=state[:, 7:10], root_w=state[:, 10:13],
             yaw_u=yaw, q=q, qd=state[:, 42:71], box_p=box, box_quat=state[:, 74:78],
             box_v=state[:, 78:81], box_w=state[:, 81:84])
    if ref is None:
        ref = v
    n = len(q)
    drift = p-ref["root_p"][:n]
    yaw_err = angle_delta(yaw, ref["yaw_u"][:n])
    v.update(root_delta=drift, drift_xy=norm(drift[:, :2]), yaw_error=yaw_err,
             root_angle_error=quat_distance(v["root_quat"], ref["root_quat"][:n]),
             q_error=q-ref["q"][:n], joint_error=norm(v["joint_xyz"]-ref["joint_xyz"][:n]),
             body_error=norm(v["body_xyz"]-ref["body_xyz"][:n]),
             box_error=norm(box-ref["box_p"][:n]), box_angle_error=quat_distance(v["box_quat"], ref["box_quat"][:n]),
             sole_error=v["sole_z"]-ref["sole_z"][:n])
    tracking_errors(v, ref, n, scene[0])
    # Remove XY and yaw drift, retaining the vertical error.
    xyz = ref["joint_xyz"][:n].copy() - ref["root_p"][:n, None, :]
    c, s = np.cos(yaw_err)[:, None], np.sin(yaw_err)[:, None]
    x, y = xyz[:, :, 0], xyz[:, :, 1]
    xyz[:, :, 0], xyz[:, :, 1] = c*x-s*y, s*x+c*y
    xyz += p[:, None, :]
    xyz[:, :, 2] -= drift[:, 2:3]
    v["joint_error_aligned"] = norm(v["joint_xyz"]-xyz)
    # Backward differences so that truncation never incorporates a future sample.
    for order, key in ((2, "q_acc"), (3, "q_jerk")):
        v[key] = np.zeros_like(q)
        v[key][order:] = np.diff(q.astype(float), n=order, axis=0)/DT**order
    ankle = v["body_xyz"][:, geo.ankles, :2]
    v["ankle_xy_speed"] = norm(np.diff(ankle, axis=0, prepend=ankle[:1]))/DT
    v["jitter_rad"] = np.sqrt(np.mean((v["q_acc"] * (DT**2 / 2))**2, axis=1))
    v["table_pen"] = np.maximum(-v["table_gap"].min((1, 2)), 0)
    v["table_hit"] = v["table_pen"] > 0
    v["time_s"] = np.arange(n, dtype="f") * DT
    w, x, y, z = v["box_quat"].T
    row = np.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1)
    v["box_bottom_z"] = box[:, 2] - np.abs(row) @ scene[1:4]
    return v


def tracking_detail(v, why):
    if "tracking" not in why:
        return ""
    cfg = setup["thresholds"]
    local = "local_tracking" in why
    box = "box_local" if local else "box"
    tests = dict(height=abs(v["root_delta"][-1, 2]), tilt=v["tilt_error"][-1],
                 body_pos=v["key_max_error"][-1], box_pos=v[box+"_error"][-1],
                 box_ori=v[box+"_angle_error"][-1])
    if not local:
        tests["root_pos"] = norm(v["root_delta"][-1])
    return "+".join(k for k, value in tests.items() if value > cfg["term_"+k])


def events(v, info):
    # One row per contiguous penetration of a given link and table.
    gap = v["table_gap"]
    rows = []
    for t, b in zip(*np.nonzero((gap < 0).any(0))):
        depth = -gap[:, t, b]
        edges = np.flatnonzero(np.diff(np.r_[False, depth > 0, False]))
        for start, end in edges.reshape(-1, 2):
            peak = int(start + depth[start:end].argmax())
            rows.append(dict(**info, table=int(t+1), body=geo.body_names[b], start=int(start),
                             last=int(end-1), frames=int(end-start), peak_frame=peak, peak_m=float(depth[peak])))
    return rows


def first_reason(group, stage, v, stop):
    if stop < 0:
        return "clip_end"
    strict, safety, fail, track, bad, phys, lost, detach, slip = v["flags"][-1]
    why = []
    if bad:
        why.append("nonfinite")
    if group == "teacher" and strict:
        why.append("global_tracking")
    if group == "student_train" and track:
        why.append("local_tracking" if stage[:2] in ("02", "04") else "global_tracking")
    if group in ("student_safety", "student_corrected"):
        why.extend(k for k, hit in (("grip_loss", lost), ("dual_detach", detach), ("slip", slip)) if hit)
    if (fail and group == "student_train") or (phys and group in ("student_safety", "student_corrected")):
        if v["root_p"][-1, 2] < .18:
            why.append("pelvis_low")
        if v["root_R"][-1, 2, 2] < .35:
            why.append("tilt")
        if v["cmd"][-1, 5]:
            if v["box_bottom_z"][-1] < .03:
                why.append("box_low")
            if norm(v["box_p"][-1, :2] - v["root_p"][-1, :2]) > .90:
                why.append("box_far")
        if not why:
            why.append("physical")
    assert why
    return "+".join(why)


def measure(v, n, has_box):
    a = {k: x[:n] for k, x in v.items()}
    pen = a["table_pen"]
    hit = a["table_hit"]
    stance = (a["sole_z"] < .01)
    return dict(**self_collision_metrics(a), frames=n, drift_mean_m=float(a["drift_xy"].mean()), drift_max_m=float(a["drift_xy"].max()),
                pelvis_min_m=float(a["root_p"][:, 2].min()), pelvis_rzz_initial=float(a["root_R"][0, 2, 2]),
                pelvis_rzz_min=float(a["root_R"][:, 2, 2].min()),
                pelvis_rzz_below_035_frames=int((a["root_R"][:, 2, 2] < .35).sum()),
                drift_end_m=float(a["drift_xy"][-1]), yaw_mae_deg=float(np.abs(np.rad2deg(a["yaw_error"])).mean()),
                root_z_rmse_m=rms(a["root_delta"][:, 2]), q_rmse_rad=rms(a["q_error"]),
                mpjpe_m=float(a["joint_error"].mean()), aligned_mpjpe_m=float(a["joint_error_aligned"].mean()),
                box_rmse_m=rms(a["box_error"]) if has_box else None,
                box_angle_rmse_rad=rms(a["box_angle_error"]) if has_box else None,
                box_local_rmse_m=rms(a["box_local_error"]) if has_box else None,
                box_local_angle_rmse_rad=rms(a["box_local_angle_error"]) if has_box else None,
                left_sole_peak_m=float(a["sole_z"][:, 0].max()), right_sole_peak_m=float(a["sole_z"][:, 1].max()),
                sole_min_m=float(a["sole_z"].min()), sole_rmse_m=rms(a["sole_error"]),
                sole_below_minus_10mm_frames=int((a["sole_z"].min(1) < -.01).sum()),
                ankle_speed_near_floor_mps=float(a["ankle_xy_speed"][stance].mean()) if stance.any() else None,
                left_knee_peak_m=float(a["knee_z"][:, 0].max()), right_knee_peak_m=float(a["knee_z"][:, 1].max()),
                jitter_rms_mrad=None if n < 3 else 1000*rms(a["jitter_rad"][2:]),
                acc_rms_rad_s2=rms(a["q_acc"][2:]), jerk_rms_rad_s3=rms(a["q_jerk"][3:]),
                table_frames=int(hit.sum()), table_first=int(hit.argmax()) if hit.any() else -1,
                table_runs=int(np.count_nonzero(np.diff(np.r_[False, hit].astype(int)) > 0)),
                table_peak_m=float(pen.max()), table_10mm_frames=int((pen > .01).sum()))


def process(i):
    ref = data["reference"]
    start, length = int(ref["start"][i]), int(ref["length"][i])
    scene = ref["scene"][i]
    tables = TableSpec.from_record(ref, i)
    name = setup["clips"][i]
    stage = name.split("/")[0]
    stops = [-1 if col is None else int(data[src]["first"][i, col]) for src, col in RUNS]
    sizes = [stop+1 if stop >= 0 else length for stop in stops]
    assert max(sizes) == length and min(sizes) >= 2
    common = min(sizes)
    paired = min(sizes[2], sizes[4])
    file = f"frames/{i:04d}.npz"
    record = dict(joint_names=np.array(setup["joint_names"]), body_names=np.array(geo.body_names),
                  scene=scene, clip=np.array(name), table_active=tables.active)
    rows, windows, contacts = [], [], []
    reference = None
    for group, (src, col), stop, n in zip(GROUPS, RUNS, stops, sizes):
        sl = slice(start, start+n)
        raw = data[src]
        state = raw["state"][sl]
        assert np.isfinite(state).all()
        v = derive(state, raw["yaw"][sl], scene, reference, tables)
        info = dict(clip_id=i, stage=stage, clip=name, group=group)
        source_info = {}
        if group == "reference":
            reference = v
            v["reference_cmd"] = ref["commands"][sl]
            with np.load(Path(setup["library"])/setup["reference_paths"][i], allow_pickle=False) as z:
                v["source_q"] = (z["joint_pos"][:, order] if scene[0] else z["dof_pos"]).astype("f")
                if "source_frame_index" in z:
                    v["source_frame"] = z["source_frame_index"]
            np.testing.assert_allclose(v["q"], np.clip(v["source_q"], *geo.limits), atol=1e-6, rtol=0)
            diff = np.abs(v["source_q"] - v["q"])
            source_info = dict(source_clipped_frames=int((diff > 1e-6).any(-1).sum()),
                               source_clip_max_rad=float(diff.max()))
            if source_info["source_clipped_frames"]:
                before = state.copy()
                before[:, 13:42] = v["source_q"]
                src_geo = geo.evaluate(before, tables)
                for k in ("joint_xyz", "table_gap", "sole_z"):
                    v["source_"+k] = src_geo[k]
            else:
                for k in ("joint_xyz", "table_gap", "sole_z"):
                    v["source_"+k] = v[k]
            pen = np.maximum(-v["source_table_gap"].min((1, 2)), 0)
            source_info.update(source_table_frames=int((pen > 0).sum()), source_table_peak_m=float(pen.max()))
        else:
            for k in ("action", "flags", "contact"):
                v[k] = raw[k][sl]
            if src != "teacher":
                v["cmd"] = raw["cmd"][sl]
                v["correction"] = np.zeros((n, 3), "f")
                v["correction"][1:] = v["cmd"][1:, :3] - ref["commands"][start:start+n-1, :3]
                if src == "student":
                    assert (v["correction"] == 0).all()
                else:
                    assert np.max(norm(v["correction"][:, :2])) <= .30001
                    assert np.max(np.abs(v["correction"][:, 2])) <= .50001
            flags = v["flags"]
            hits = (flags[:, 0] if col == 0 else flags[:, 1] if col == 1 else flags[:, 2:5].any(1))
            assert not hits[:-1].any() and hits[-1] == (stop >= 0)
            assert not flags[:, 4].any()
            np.testing.assert_allclose(state[0], ref["state"][start], atol=1e-5, rtol=1e-5)
        record.update({group+"/"+k: arr for k, arr in v.items() if k != "_ref_pair_pen"})
        contacts.extend(events(v, info))
        why = first_reason(group, stage, v, stop)
        capped = group == "student_train" and n > 501
        for j, key in enumerate(("strict_frame", "safety_frame")):
            hits = np.flatnonzero(v["flags"][:,j]) if group != "reference" else []
            source_info[key] = int(hits[0]) if len(hits) else -1
        rows.append(dict(**info, file=file, has_box=int(scene[0]), ref_frames=length, stop_frame=stop, reason=why,
                         tracking_terms=tracking_detail(v, why),
                         last_frame=n-1, last_s=(n-1)*DT, episode_last_frame=500 if capped else n-1,
                         episode_reason="timeout" if capped else why, **measure(v, n, scene[0]), **source_info))
        windows.append(dict(**info, window="all_five", **measure(v, common, scene[0])))
        if group in ("student_safety", "student_corrected"):
            windows.append(dict(**info, window="safety_vs_corrected", **measure(v, paired, scene[0])))
        if group == "student_train":
            windows.append(dict(**info, window="train_with_timeout", **measure(v, min(n,501), scene[0])))
    np.savez_compressed(out/file, **record)
    return rows, windows, contacts


def write_csv(name, rows):
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, window):
    summary = []
    for stage in ["all", *sorted(set(r["stage"] for r in rows))]:
        for group in GROUPS:
            items = [r for r in rows if r["group"] == group and stage in ("all", r["stage"])]
            if not items:
                continue
            stats = dict(window=window, stage=stage, group=group, clips=len(items),
                         frames=sum(r["frames"] for r in items))
            if window == "own" and group != "reference":
                stats["clip_end"] = sum(r["stop_frame"] < 0 for r in items)
                stats["terminated"] = len(items)-stats["clip_end"]
                stats["safety_within_valid"] = sum(r["safety_frame"] >= 0 for r in items)
                stats["strict_within_valid"] = sum(r["strict_frame"] >= 0 for r in items)
            if window == "train_with_timeout":
                episodes = [r for r in full if r["group"] == group and stage in ("all",r["stage"])]
                stats["timeout"] = sum(r["episode_reason"] == "timeout" for r in episodes)
                stats["clip_end"] = sum(r["episode_reason"] == "clip_end" for r in episodes)
                stats["terminated"] = len(items) - stats["timeout"] - stats["clip_end"]
            for key in items[0]:
                if key.startswith("self_col_"):
                    if key.endswith("_frames"):
                        stats[key] = sum(r[key] for r in items)
                        stats[key.removesuffix("_frames") + "_clips"] = sum(r[key] > 0 for r in items)
                    elif key.endswith("_peak_m"):
                        stats[key] = max(r[key] for r in items)
            stats.update(table_clips=sum(r["table_frames"] > 0 for r in items),
                         table_10mm_clips=sum(r["table_10mm_frames"] > 0 for r in items),
                         table_frames=sum(r["table_frames"] for r in items),
                         table_peak_m=max(r["table_peak_m"] for r in items))
            for k in ("drift_mean_m", "drift_end_m", "yaw_mae_deg", "root_z_rmse_m", "q_rmse_rad",
                      "mpjpe_m", "aligned_mpjpe_m", "box_rmse_m", "box_angle_rmse_rad",
                      "box_local_rmse_m", "box_local_angle_rmse_rad",
                      "left_sole_peak_m", "right_sole_peak_m", "sole_rmse_m", "left_knee_peak_m",
                      "right_knee_peak_m", "ankle_speed_near_floor_mps", "jitter_rms_mrad",
                      "acc_rms_rad_s2", "jerk_rms_rad_s3"):
                values = [r[k] for r in items if r[k] is not None]
                stats[k] = float(np.mean(values)) if values else None
            summary.append(stats)
    return summary


def main():
    global out, data, geo, setup, order, full
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    out = args.out
    (out/"frames").mkdir(exist_ok=True)
    setup = json.loads((out/"raw/setup.json").read_text())
    data = {}
    for src in dict(RUNS):
        with np.load(out/"raw"/(src+".npz")) as z:
            data[src] = dict(z)
        print("Loaded", src, data[src]["state"].shape)
    geo = Geometry(setup["joint_names"])
    order = [OMNICONTACT_JOINTS.index(k) for k in setup["joint_names"]]
    assert np.array_equal(data["reference"]["length"].cumsum() - data["reference"]["length"],
                          data["reference"]["start"])
    full, windows, contacts = [], [], []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for count, (rows, paired, hits) in enumerate(pool.imap(process, range(len(setup["clips"])), chunksize=2), 1):
            full.extend(rows)
            windows.extend(paired)
            contacts.extend(hits)
            if count % 100 == 0:
                print(count, "clips", len(contacts), "link-table events")
    assert len(full) == 5*len(setup["clips"]) and len(windows) == 8*len(setup["clips"])
    write_csv("clips.csv", full)
    write_csv("reference.csv", sorted([r for r in full if r["group"] == "reference"],
                                      key=lambda r: -r["table_peak_m"]))
    write_csv("windows.csv", windows)
    write_csv("collisions.csv", sorted(contacts, key=lambda r: (r["clip_id"],r["group"],r["start"])))
    summary = summarize(full, "own")
    for window in ("all_five", "safety_vs_corrected", "train_with_timeout"):
        summary += summarize([r for r in windows if r["window"] == window], window)
    write_csv("summary.csv", summary)
    for r in summary:
        if r["stage"] == "all":
            print(r["window"], r["group"], r["frames"], r.get("clip_end"), r["table_clips"],
                  r["drift_mean_m"], r["jitter_rms_mrad"])


if __name__ == "__main__":
    main()
