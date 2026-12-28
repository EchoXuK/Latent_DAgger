"""Build a separate G1 zero-command corpus from the unmodified carry references."""

import argparse
import csv
import math
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from blinkmimic.box_carry import (
    DEFAULT_MOTIONS, OMNICONTACT_JOINTS, STAGES, ZERO_STAND_STAGE, parse_has_box, scene_entities, task_motion, task_robot,
)
from blinkmimic.carry_reset import ANKLES, CarryResetNoise, sole_collision_spheres
from blinkmimic.cmd_gen import CommandMode
from blinkmimic.kinematics import Kinematics
from blinkmimic.motion import CONTROL_DT
from blinkmimic.rotations import mat_to_quat, quat_slerp, quat_to_mat, so3_exp, so3_log

OUTPUT = DEFAULT_MOTIONS.with_name("augmented_zero_stand")
FPS = 50
HOLD = 150


def sample(values, time, *, rotation=False):
    start = time.floor().long()
    end = time.ceil().long()
    alpha = (time - start).reshape(len(time), *([1] * (values.ndim - 1)))
    if rotation:
        return quat_slerp(values[start], values[end], alpha.squeeze(-1).to(values.dtype))
    return torch.lerp(values[start], values[end], alpha.to(values.dtype))


def stop_times(end):
    # Integrate (1 + cos(pi*t))/2 over 25 ticks. Use the same source clock
    # for every joint, object and orientation to preserve the recorded grasp.
    count = min(125, end - 12)
    assert count >= 100
    u = torch.arange(1, 26, dtype=torch.float64) / 25
    brake = end - 12.5 + 12.5 * (u + torch.sin(math.pi * u) / math.pi)
    brake[-1] = end
    return torch.cat((end - 12.5 + torch.arange(1 - count, 1, dtype=torch.float64),
                      brake, torch.full((HOLD,), end, dtype=torch.float64)))


def velocity(x, *, angular=False):
    i = torch.arange(len(x))
    lo, hi = (i - 1).clamp_min(0), (i + 1).clamp_max(len(x) - 1)
    if angular:
        R = quat_to_mat(x)
        delta = so3_log(R[hi] @ R[lo].transpose(-1, -2))
    else:
        delta = x[hi] - x[lo]
    dt = ((hi - lo) * CONTROL_DT).reshape(len(x), *([1] * (delta.ndim - 1)))
    return delta / dt


def brake_ramp(length):
    u = ((torch.arange(length) - (length - HOLD - 26)) / 25).clamp(0, 1)
    return .5 - .5 * torch.cos(math.pi * u)


def sat_signed_distance(boxA, boxB):
    """Maximum signed projection gap on 6 face normals and 9 unit edge crosses."""
    pa, ra, ha = boxA
    pb, rb, hb = boxB
    a, b = ra.T, rb.T
    cross = np.cross(a[:, None], b).reshape(9, 3)
    norm = np.linalg.norm(cross, axis=1)
    valid = norm > 1e-12
    axes = np.vstack((a, b, cross[valid] / norm[valid, None]))
    return (abs(axes @ (pb - pa)) - abs(axes @ ra) @ ha - abs(axes @ rb) @ hb).max()


class WristContact:
    """G1 and a free box compiled with the same collision bits as the carry scene."""

    def __init__(self, robot, half):
        spec = mujoco.MjSpec()
        spec.attach(robot.robot_cfg().spec_fn(), prefix="robot/", frame=spec.worldbody.add_frame())
        box = scene_entities()["box"].spec_fn()
        box.geom("box_geom").size = half
        spec.attach(box, prefix="", frame=spec.worldbody.add_frame())
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        self.joints = [m.joint("robot/" + name).qposadr[0] for name in robot.joint_names]
        self.box = m.geom("box_geom").id
        self.wrists = []
        for side in ("left", "right"):
            body = m.body(f"robot/{side}_wrist_yaw_link").id
            ids = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
            assert len(ids) == 3 and (m.geom_type[ids] == mujoco.mjtGeom.mjGEOM_BOX).all()
            self.wrists.append(ids)

    def set_tail(self, raw):
        self.data.qpos[:3] = raw["base_pos_w"][-1]
        self.data.qpos[3:7] = raw["base_quat_w"][-1]
        self.data.joint("box_joint").qpos[:] = np.r_[raw["object_pos_w"][-1], raw["object_quat_w"][-1]]
        mujoco.mj_normalizeQuat(self.model, self.data.qpos)

    def distances(self, q):
        m, d = self.model, self.data
        d.qpos[self.joints] = q
        mujoco.mj_forward(m, d)

        def obb(i):
            return d.geom_xpos[i], d.geom_xmat[i].reshape(3, 3), m.geom_size[i]

        box = obb(self.box)
        return np.array([min(sat_signed_distance(obb(i), box) for i in ids) for ids in self.wrists])

    def contacts(self):
        touching = set()
        for c in self.data.contact:
            if c.dist <= c.includemargin and self.box in c.geom:
                touching.update(c.geom)
        return tuple(any(i in touching for i in ids) for ids in self.wrists)

    def solve(self, q0, kin):
        # Each scalar gap depends only on its own 7-DOF chain. Perturb the two
        # independent chains in parallel to form both rows of the Jacobian.
        q = q0.double().numpy().copy()
        arms = q[15:].reshape(2, 7)
        lo = np.maximum(kin.q_lo.numpy()[15:], q[15:] - .079999).reshape(2, 7)
        hi = np.minimum(kin.q_hi.numpy()[15:], q[15:] + .079999).reshape(2, 7)
        for _ in range(24):
            gap = self.distances(q)
            error = -.0025 - gap
            if abs(error).max() < 1e-6:
                return torch.from_numpy(q).float()
            jac = np.empty_like(arms)
            for j in range(7):
                probe = q.copy()
                probe[15+j::7] += 1e-5
                jac[:, j] = (self.distances(probe) - gap) / 1e-5
            step = error / ((jac ** 2).sum(axis=1) + .01 ** 2)
            arms[:] = np.clip(arms + step[:, None] * jac, lo, hi)
        raise ValueError(f"wrist solve did not converge: {self.distances(q)}")


class Builder:
    def __init__(self, source, robot, kin, *, fix_wrist_contact=False):
        self.fix_wrist_contact = fix_wrist_contact
        self.original_q = {}
        self.source, self.robot, self.kin = source, robot, kin
        with (source / "manifest.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.original = [r for r in rows if r["split"] == "train" and r["stage"] in STAGES]
        # Keep manifest order on disk. MotionLib uses sorted indices for sampling.
        self.rows = sorted(self.original, key=lambda r: (r["stage"], r["clip_npz"]))
        if len(self.rows) != 1036 or sum(r["stage"] in STAGES[:4] for r in self.rows) != 1030:
            raise ValueError("expected the 1,036-clip baseline")
        self.motion = m = task_motion("box_carry", source, robot, kin, "cpu")
        self.feet = [robot.tracked_bodies.index(name) for name in ANKLES]
        model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        self.center, self.radius = sole_collision_spheres(model, kin)
        self.gaps = self.clearance(m.body_p, m.body_R)
        self.speed = m.root_v.norm(dim=-1)
        self.sdk_to_omni = [robot.joint_names.index(name) for name in OMNICONTACT_JOINTS]

    def clearance(self, pos, rot):
        z = pos[:, self.feet, 2, None] + (rot[:, self.feet, 2, None, :] * self.center).sum(-1)
        return (z - self.radius).amin(-1)

    def ground(self, p, R, q):
        v = torch.zeros_like(p)
        pos, rot = self.kin.forward(p, R, v, v, q, torch.zeros_like(q))[:2]
        return -self.clearance(pos, rot).amin(-1)

    def walking_ends(self):
        m = self.motion
        choices = []
        for clip in m.walking_clip_indices():
            start, end = int(m.clip_start[clip]), int(m.clip_end[clip])
            frames = torch.arange(max(start + 112, end - 75), end + 1)
            if not len(frames):
                continue
            score = self.speed[frames] + .02 * m.qd[frames].norm(dim=-1) + self.gaps[frames].diff().abs().flatten()
            t = int(frames[score.argmin()])
            if self.speed[t] < .1 and m.root_gz[t] > .97 and self.speed[t-100:t].mean() > .1:
                choices.append(t)
        if len(choices) < 4:
            raise ValueError("not enough upright walking stops")
        return choices[:4]

    def carry_ends(self):
        m = self.motion
        level = m.box_rot[:, 2, 1].abs() > .95
        steady = (level & (m.root_gz > .92) & (m.root_p[:, 2] > .61) & (self.speed < .12)
                  & (self.gaps.abs().amax(-1) < .025) & (self.gaps.diff().abs().flatten() < .001))
        candidates, stops = [], []
        for i, row in enumerate(self.rows):
            if row["stage"] != STAGES[1] or float(row["hand_contact_fraction"]) != 1.:
                continue
            start, end = int(m.clip_start[i]), int(m.clip_end[i])
            frames = steady[start:end+1].nonzero().flatten() + start
            if not len(frames):
                continue
            score = self.speed[frames] + m.box_lin_vel[frames].norm(dim=-1) + .01 * m.qd[frames].norm(dim=-1)
            t = int(frames[score.argmin()])
            size = tuple(int(x) for x in row["box_size_cm"].split("x"))
            candidates.append((math.prod(size), float(m.box_pos[t, 2]), t))
            moving = frames[frames >= start + 137]
            if not len(moving):
                continue
            # Find a slow two-foot stop with a preceding stretch of genuine loaded travel.
            distance = (m.root_p[moving, :2] - m.root_p[moving - 137, :2]).norm(dim=-1)
            moving = moving[(distance > .25) & (distance < 1.2)]
            if len(moving):
                cost = self.speed[moving] + m.box_lin_vel[moving].norm(dim=-1) + .01 * m.qd[moving].norm(dim=-1)
                t = int(moving[cost.argmin()])
                if level[t-137:t+1].all() and m.root_gz[t-137:t+1].min() > .9:
                    stops.append((float(cost.min()), t))

        # Cover the volume range, then spread each group's picks across carrying heights.
        selected = []
        candidates.sort()
        for lo, hi in ((0, 8500), (8500, 16500), (16500, math.inf)):
            group = sorted((z, t) for volume, z, t in candidates if lo <= volume < hi)
            if len(group) < 4:
                raise ValueError(f"not enough stable grips for volume {lo}..{hi}")
            selected.extend(group[round(i * (len(group)-1) / 3)][1] for i in range(4))
        used = {int(m.clip_id[t]) for t in selected}
        loaded = [t for _, t in sorted(stops) if int(m.clip_id[t]) not in used][:4]
        if len(loaded) != 4:
            raise ValueError("not enough slow loaded stops")
        return selected, loaded

    def stance(self, i, frame, rng):
        # SDK order: symmetric leg flexion, opposite hip rolls for stance width.
        # Counter-rotate the hips against the pelvis pitch to keep both soles level.
        q = torch.tensor(self.robot.default_joint_pos_list())
        q[15:] = torch.lerp(q[15:], self.motion.q[frame, 15:], .45)
        q[15:] += torch.tensor(rng.uniform(-.035, .035, 14), dtype=q.dtype)
        pitch = -.04 + .1 * ((i * 7) % 12) / 11
        knee = (.40, .67, .94, 1.10)[i // 3]
        for side, sign in ((0, 1), (6, -1)):
            roll = sign * (.02 + .045 * (i % 3))
            q[side:side+6] = q.new_tensor([-.5*knee - pitch, roll, 0., knee, -.5*knee, -roll])
        q = q.clamp(self.kin.q_lo, self.kin.q_hi)[None]
        R = so3_exp(q.new_tensor([[0., pitch, 0.]]))
        p = q.new_zeros((1, 3))
        p[:, 2] = self.ground(p, R, q)
        return self.empty_hand(*(x.repeat_interleave(300, dim=0) for x in (p, R, q)))

    @staticmethod
    def empty_hand(p, R, q):
        quat = mat_to_quat(R)
        return dict(fps=FPS, root_pos=p, root_quat=quat[:, [1, 2, 3, 0]], root_lin_vel=velocity(p),
                    root_ang_vel=velocity(quat, angular=True), dof_pos=q, dof_vel=velocity(q))

    def walking_stop(self, frame):
        m = self.motion
        start = int(m.clip_start[m.clip_id[frame]])
        time = stop_times(frame - start) + start
        p, q = sample(m.root_p, time), sample(m.q, time)
        R = quat_to_mat(sample(mat_to_quat(m.root_R[start:frame+1]), time - start, rotation=True))
        # Retarget the two measured sole heights by a small smooth pelvis roll.
        ramp = brake_ramp(len(time))
        pose = R[-1:]
        for _ in range(3):
            v = torch.zeros_like(p[-1:])
            bp, br = self.kin.forward(p[-1:], pose, v, v, q[-1:], torch.zeros_like(q[-1:]))[:2]
            gap = self.clearance(bp, br)[0]
            lateral = pose[0, :, 1]
            span = (bp[0, self.feet[0]] - bp[0, self.feet[1]]) @ lateral
            tilt = ((gap[1] - gap[0]) / span).clamp(-.1, .1)
            R = R @ so3_exp(torch.stack((tilt * ramp, ramp * 0, ramp * 0), -1))
            pose = R[-1:]
        p[:, 2] += self.ground(p, R, q)
        return self.empty_hand(p, R, q)

    def update_arm_bodies(self, out, q, changed):
        # OmniContact's 39 slots interleave left/right links. EE 0:2 are the two palms.
        slots = [17, 20, 23, 24, *range(27, 39)]
        names = [name.replace("_joint", "_link") for pair in
                 zip(self.robot.joint_names[15:22], self.robot.joint_names[22:]) for name in pair]
        names.extend(("left_palm_link", "right_palm_link"))
        p, R = out["base_pos_w"], quat_to_mat(out["base_quat_w"])
        v = torch.zeros_like(p)
        bp, br = self.kin.forward(p, R, v, v, q, torch.zeros_like(q), body_chain=self.kin.body_chain(names))[:2]
        for key, value in (("pos_w", bp), ("quat_w", mat_to_quat(br))):
            body, ee = out["body_" + key], out["ee_" + key]
            if key == "quat_w":
                value = torch.where((value * body[:, slots]).sum(-1, keepdim=True) < 0, -value, value)
            body[changed, slots] = value[changed]
            ee[changed, :2] = value[changed, -2:]

    def loaded(self, frame, moving, name):
        m = self.motion
        clip = int(m.clip_id[frame])
        start = int(m.clip_start[clip])
        end = frame - start
        time = stop_times(end) if moving else torch.full((300,), float(end))
        # Preserve all OmniContact keys and metadata. Resample only time series.
        with np.load(self.source / self.rows[clip]["clip_npz"], allow_pickle=False) as src:
            out = dict(src)
        for key, value in out.items():
            if key == "contact_info":
                out[key] = value[time.round().long().numpy()]
            elif key.startswith(("base_", "body_", "ee_", "object_", "joint_", "table")) or key == "source_frame_index":
                if value.ndim and len(value) == int(m.clip_len[clip]):
                    out[key] = sample(torch.from_numpy(value), time, rotation="quat" in key)
        q = sample(m.q, time + start)
        if self.fix_wrist_contact:
            self.original_q[name] = q
            contact = WristContact(self.robot, out["carry_box_selected_size_cm"] / 200.)
            contact.set_tail(out)
            fixed = contact.solve(q[-1], self.kin)
            if moving:
                ramp = brake_ramp(len(q))
                q = (q + ramp[:, None] * (fixed - q[-1])).clamp(self.kin.q_lo, self.kin.q_hi)
            else:
                q = fixed.expand_as(q)
            self.update_arm_bodies(out, q, slice(len(q) - HOLD - 25 if moving else 0, None))
        out["joint_pos"] = q[:, self.sdk_to_omni]
        out["joint_vel"] = velocity(out["joint_pos"])
        dz = self.ground(out["base_pos_w"], quat_to_mat(out["base_quat_w"]), q)
        for name in ("base", "body", "ee", "object"):
            pos = out[name + "_pos_w"]
            pos[..., 2] += dz if pos.ndim == 2 else dz[:, None]
            if name != "ee":
                out[name + "_lin_vel_w"] = velocity(pos)
                out[name + "_ang_vel_w"] = velocity(out[name + "_quat_w"], angular=True)
        for key in ("table1_pos_w", "table2_pos_w"):
            out[key][:] = torch.tensor([0., 0., -5.])
        out.update(tables_available=False, segment_stage=ZERO_STAND_STAGE)
        return out

    def write(self, output):
        rows = [dict(row, has_box=parse_has_box(row)) for row in self.original if row["stage"] in STAGES[:4]]
        train = output / ZERO_STAND_STAGE / "train"
        train.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        walks = self.walking_ends()
        holds, stops = self.carry_ends()
        for group, frames in (("A", walks * 3), ("B", holds), ("C", walks + stops)):
            for i, frame in enumerate(frames):
                row = self.rows[int(self.motion.clip_id[frame])]
                has_box = parse_has_box(row)
                if group == "A":
                    data = self.stance(i, frame, rng)
                elif has_box:
                    data = self.loaded(frame, group == "C", f"{group}_{i:02d}")
                else:
                    data = self.walking_stop(frame)
                path = train / f"{group}_{i:02d}.npz"
                if path.is_symlink() or (path.exists() and path.stat().st_nlink > 1):
                    raise ValueError(f"refusing to write through linked file {path}")
                np.savez_compressed(path, **data)
                n = len(data["base_pos_w" if has_box else "root_pos"])
                rows.append(dict(stage=ZERO_STAND_STAGE, split="train", cycle_id=path.stem, has_box=has_box,
                                 clip_npz=str(path.relative_to(output)), output_fps=FPS, output_frames=n,
                                 duration_s=n / FPS, box_size_cm=row["box_size_cm"] if has_box else "",
                                 source_npz=row["clip_npz"], source_fps=FPS, variant=(
                                     "augmented_zero_stand_v2" if self.fix_wrist_contact else "augmented_zero_stand")))
        with (output / "manifest.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def verify_reset_noise(noise, motion, frames, old_q):
    # Pair ordinary draws and random corners of the full perturbation envelope.
    f = frames.repeat_interleave(64)
    scene = motion.scene(f)
    state = motion.ref_state(f)
    original = (*state[:4], old_q.repeat_interleave(64, 0), *state[5:])
    for label, ref in (("original", original), ("fixed", state)):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            random = noise(ref, scene)
            shift = torch.randn_like(ref[0]).sign() * .02
            angles = torch.randn_like(ref[0]).sign() * .04
            shift[:, 2] = angles[:, 2] = 0.
            corners = noise.perturb(ref, scene, shift, angles, torch.randn_like(ref[4]).sign() * .04)
        lower = noise.clearances(ref, scene).clamp_max(0.) - .004001
        for kind, sample in (("random", random), ("corners", corners)):
            assert all(x.isfinite().all() for x in sample)
            assert (noise.clearances(sample, scene) >= lower).all(), (label, kind)
            wrist = noise._clearance_parts(sample, scene)[1]
            if label == "fixed":
                assert wrist.min() >= -.006901
            print(f"{label} {kind}: {len(f)} resets, deepest wrist {-1000*wrist.min():.3f} mm")


def verify(output, robot, kin, builder):
    m = task_motion("box_carry", output, robot, kin, "cpu", with_commands=True, cmd_dim=10)
    assert len(m.names) == 1062 and not m.is_recovery_stage.any()
    assert m.stage_names[-1] == ZERO_STAND_STAGE
    for owner in (m, m.commands):
        for name, value in vars(owner).items():
            if torch.is_tensor(value) and value.is_floating_point():
                assert value.isfinite().all(), name
    clips = (m.clip_stage == 4).nonzero().flatten()
    assert len(clips) == 32 and m.scenes[clips, 0].sum() == 16
    gap = builder.clearance(m.body_p, m.body_R)
    max_gap = 0.
    tails, old_q = [], []
    for i in clips.tolist():
        name = m.names[i].split("/")[-1]
        start, end = int(m.clip_start[i]), int(m.clip_end[i]) + 1
        moving = name.startswith("C")
        tail = end - HOLD if moving else start
        box = bool(m.scenes[i, 0])
        assert box == (name.startswith("B") or (moving and int(name.split("_")[1]) >= 4))
        with np.load(output / ZERO_STAND_STAGE / "train" / f"{name}.npz", allow_pickle=False) as raw:
            for key, values in raw.items():
                if np.issubdtype(values.dtype, np.number):
                    assert np.isfinite(values).all(), (name, key)
                if "vel" in key:
                    assert not values[tail-start:].any(), (name, key)
            if box:
                assert raw["contact_info"][:, 2:].all(), name
                if builder.fix_wrist_contact:
                    original = builder.original_q[name]
                    q = torch.from_numpy(raw["joint_pos"])[:, np.argsort(builder.sdk_to_omni)]
                    assert torch.equal(q, m.q[start:end])
                    assert torch.equal(q[:, :15], original[:, :15])
                    delta = (q - original).abs().max().item()
                    assert delta <= .08, (name, delta)
                    contact = WristContact(robot, raw["carry_box_selected_size_cm"] / 200.)
                    contact.set_tail(raw)
                    mm = 1000 * contact.distances(q[-1])
                    assert ((mm >= -2.9) & (mm <= -2.1)).all(), (name, mm)
                    assert all(contact.contacts()), name
                    tails.append(end - 1)
                    old_q.append(original[-1])
                    print(f"{name} SAT mm {mm[0]:.5f} {mm[1]:.5f} mj_forward L+R max_dq {delta:.7f}")
        assert (m.commands.mode_id[start:end] == (CommandMode.CARRY_MOVE if box else CommandMode.FREE_MOVE)).all()
        assert not m.commands.smooth_vel[tail:end].any(), name
        assert not m.qd[tail:end].any() and not m.root_v[tail:end].any()
        assert gap[start:end].amin() >= -.002, name
        max_gap = max(max_gap, gap[tail:end].abs().amax().item())
        assert gap[tail:end].abs().amax() <= .002, (name, gap[end-1])
        if moving:
            assert 275 <= end - start <= 325 and m.commands.smooth_vel[start:tail].abs().max() > .05
        else:
            assert end - start == 300
        if box:
            assert (m.box_rot[start:end, 2, 1].abs() > .95).all()
            assert (m.scenes[i, 4:].view(2, 3) == torch.tensor([0., 0., -5.])).all()
            assert not m.box_lin_vel[tail:end].any() and not m.box_ang_vel[tail:end].any()
    if builder.fix_wrist_contact:
        assert len(tails) == 16
        verify_reset_noise(CarryResetNoise(contact.model, kin), m, torch.tensor(tails), torch.stack(old_q))
    print(f"OK: {len(m.names)} clips, {m.num_frames} frames, finite 10D commands, no recovery exemptions")
    print(f"OK: A=12 B=12 C=8, 16 free and 16 loaded, zero hold velocities, max sole gap {max_gap*1000:.3f} mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_MOTIONS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--fix_wrist_contact", action="store_true")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if args.fix_wrist_contact and (output == OUTPUT.resolve() or OUTPUT.resolve() in output.parents):
        parser.error("--fix_wrist_contact requires --output outside augmented_zero_stand")
    for original in (source, DEFAULT_MOTIONS.resolve()):
        if output == original or original in output.parents or output in original.parents:
            parser.error("output must be separate from the source corpus")
    for path in (output / "manifest.csv", output / ZERO_STAND_STAGE, output / ZERO_STAND_STAGE / "train"):
        if path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
            parser.error(f"unsafe output link: {path}")
    output.mkdir(parents=True, exist_ok=True)
    for stage in STAGES[:4]:
        target = source / stage
        link = output / stage
        if not link.is_symlink():
            link.symlink_to(os.path.relpath(target, output), target_is_directory=True)
        if link.resolve() != target.resolve():
            parser.error(f"unexpected stage target: {link}")
    robot = task_robot("g1", "box_carry")
    kin = Kinematics(robot, "cpu")
    builder = Builder(source, robot, kin, fix_wrist_contact=args.fix_wrist_contact)
    builder.write(output)
    verify(output, robot, kin, builder)


if __name__ == "__main__":
    main()
