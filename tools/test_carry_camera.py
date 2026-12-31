"""Compare Warp depths to MuJoCo and verify pixel equivalence for both render optimizations."""

import argparse
import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch
import warp as wp

from blinkmimic.box_carry import STAGES, task_motion, task_robot
from blinkmimic.carry_camera import CarryCamera, HEIGHT, MOUNT_POS, NEAR, SENSOR_NEAR, WIDTH, camera_rays, clean_depth
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.mirror import Mirror
from blinkmimic.rotations import so3_exp


def check(mirrored=False, *, deploy=False, dev="cuda:0"):
    robot = task_robot("g1", "box_carry", dr_profile="deploy_v1" if deploy else "base")
    root = Path(robot.motion_dir)
    with (root / "manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    selected = [next(r.copy() for r in rows if r["stage"] == stage and r["split"] == "train") for stage in STAGES]
    # Choose an elevated placement so the stage-specific support labels are exercised.
    selected[2] = next(r.copy() for r in rows if r["stage"] == STAGES[2] and r["split"] == "train"
                       and "355_5818822_003" in r["clip_npz"])
    for row in selected:
        row["clip_npz"] = str(root / row["clip_npz"])
    kin = Kinematics(robot, dev)
    with tempfile.TemporaryDirectory() as tmp:
        with (Path(tmp) / "manifest.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=selected[0])
            writer.writeheader()
            writer.writerows(selected)
        motion = task_motion("box_carry", tmp, robot, kin, dev)
    layout = XiLayout(robot, dev)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, xi_slices=layout.slices)
    env = TrackingSim(make_sim(robot), 15, robot, motion, mdp, dev, eval_mode=True, randomize=deploy)
    ids = torch.arange(15, device=dev)
    frames = torch.stack((motion.clip_start, motion.clip_start + motion.clip_len // 2, motion.clip_end), -1).flatten()
    if deploy:
        torch.manual_seed(42)
    env.reset(ids, frames)
    subset = ids[::2]
    for selected, full in zip(env.state(subset), env.state()):
        torch.testing.assert_close(selected, full[subset])
    camera = CarryCamera(env, render_reset_subset=deploy)
    if deploy:
        # Alternate both extremes within each stage and in the subset render.
        t = torch.linspace(-1, 1, env.N, device=dev)
        dx = torch.where(ids % 2 == 0, -.015, .015)
        dp = torch.stack((dx, .006*t, .004*t.flip(0)), -1)
        delta = so3_exp(torch.stack((.015*t, .012*t.flip(0), .01 + .02*t), -1))
        camera._set_extrinsics(slice(None), dp, delta)
    if mirrored:
        camera.prepare_mirror(Mirror(robot, layout.slices, dev, layout.link_bodies))
    gpu = camera.raw(mirrored=mirrored).clamp(max=2)
    if deploy:
        assert not (gpu < .12).any(), gpu.min()
    torch.testing.assert_close(camera.raw(ids[::2], mirrored=mirrored).clamp(max=2), gpu[::2])
    meters, targets = camera.raw(mirrored=mirrored, with_targets=True)
    subset_meters, subset_targets = camera.raw(ids[::2], mirrored=mirrored, with_targets=True)
    torch.testing.assert_close(meters.clamp(max=2), gpu, atol=0, rtol=0)
    torch.testing.assert_close(subset_meters, meters[::2])
    torch.testing.assert_close(subset_targets.foreground, targets.foreground[::2])
    torch.testing.assert_close(subset_targets.visible, targets.visible[::2])
    torch.testing.assert_close(subset_targets.table_visible, targets.table_visible[::2])
    assert targets.visible.any() and not targets.visible[9:].any()
    assert not targets.foreground[9:].any()
    if deploy:
        assert (camera.cam_offset != camera.mount_pos).any()
        indices = ids[[12, 4, 1]]
        part, labels = camera.raw(indices, mirrored=mirrored, with_targets=True)
        assert camera.subsets
        torch.testing.assert_close(part, meters[indices], atol=0, rtol=0)
        for field in ("visible", "foreground", "ankle_height", "table_visible"):
            torch.testing.assert_close(getattr(labels, field), getattr(targets, field)[indices], atol=0, rtol=0)
    if mirrored:
        # The reflected-ray path uses the original mount on a reflected scene.
        # Compare at that same mount, independent of the mirrored-jitter FK check below.
        reference = gpu
        if deploy:
            camera.mirror_cam_offset.copy_(camera.cam_offset)
            camera.mirror_cam_rot.copy_(camera.cam_rot)
            reference = camera.raw(mirrored=True).clamp(max=2)
            camera._set_extrinsics(slice(None), dp, delta)
        camera.fast_mirror = True
        if MOUNT_POS[1] != 0:
            with np.testing.assert_raises(ValueError):
                camera.raw(mirrored=True)
        camera.allow_approx_fast_mirror = True
        fast, fast_labels = camera.raw(mirrored=True, with_targets=True)
        if deploy:
            assert not (fast < .12).any(), fast.min()
        selected = ids[::3]
        part, labels = camera.raw(selected, mirrored=True, with_targets=True)
        torch.testing.assert_close(part, fast[selected], atol=0, rtol=0)
        assert torch.equal(labels.visible, fast_labels.visible[selected])
        difference = (reference - fast.clamp(max=2)).abs()
        print(f"shared-BVH vs mirrored FK at matching mounts, max {difference.max().item():.6g} m, "
              f"p99 {difference.quantile(.99).item():.6g} m")
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    rays, rotation = camera_rays()
    offsets = (camera.mirror_cam_offset if mirrored else camera.cam_offset).cpu().numpy()
    rotations = (camera.mirror_cam_rot if mirrored else camera.cam_rot).cpu().numpy()
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    qpos = env.sim.data.qpos.cpu().numpy()
    mocap_pos = env.sim.data.mocap_pos.cpu().numpy()
    mocap_quat = env.sim.data.mocap_quat.cpu().numpy()
    geoms = [env.box_geom, *env.table_geoms, *getattr(env, "clutter_geoms", [])]
    sizes = env.sim.model.geom_size[:, geoms].cpu().numpy()
    bounds = env.sim.model.geom_rbound[:, geoms].cpu().numpy()
    aabbs = env.sim.model.geom_aabb[:, geoms].cpu().numpy().reshape(env.N, len(geoms), 6)
    hit_props = set()
    all_errors, near_hits, box_pixels, masks = [], 0, [], []
    table_masks = []
    for i in range(15):
        data.qpos[:] = qpos[i]
        data.mocap_pos[:] = mocap_pos[i]
        data.mocap_quat[:] = mocap_quat[i]
        if mirrored:
            origin = env.scene.env_origins[i].cpu().numpy()
            for entity in (env.robot, env.box):
                adr = entity.indexing.free_joint_q_adr.cpu().numpy()
                data.qpos[adr[1]] = 2 * origin[1] - qpos[i, adr[1]]
            robot_adr = env.robot.indexing.free_joint_q_adr.cpu().numpy()
            data.qpos[robot_adr[[4, 6]]] *= -1
            box_adr = env.box.indexing.free_joint_q_adr.cpu().numpy()
            box_rot = np.empty(9)
            mujoco.mju_quat2Mat(box_rot, qpos[i, box_adr[3:7]].astype(np.float64))
            box_rot = box_rot.reshape(3, 3)
            reflection = np.diag([1, -1, 1]) @ box_rot @ np.diag([1, 1, -1])
            assert reflection[2, 1] == box_rot[2, 1]
            reflected_quat = np.empty(4)
            mujoco.mju_mat2Quat(reflected_quat, reflection.flatten())
            data.qpos[box_adr[3:7]] = reflected_quat
            joints = env.robot.indexing.joint_q_adr.cpu().numpy()
            for j, name in enumerate(robot.joint_names):
                other = name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
                sign = -1 if "_roll_" in name or "_yaw_" in name else 1
                data.qpos[joints[j]] = sign * qpos[i, joints[robot.joint_names.index(other)]]
            data.mocap_pos[:, 1] = 2 * origin[1] - data.mocap_pos[:, 1]
            data.mocap_quat[:, 1::2] *= -1
        model.geom_size[geoms] = sizes[i]
        model.geom_rbound[geoms] = bounds[i]
        model.geom_aabb[geoms] = aabbs[i]
        # mj_multiRay also culls against each single-geom body's compiled BVH.
        model.bvh_aabb[model.body_bvhadr[model.geom_bodyid[geoms]]] = aabbs[i]
        mujoco.mj_forward(model, data)
        torso_rot = data.xmat[camera.torso].reshape(3, 3)
        if deploy:
            rotation = rotations[i]
        origin = data.xpos[camera.torso] + torso_rot @ (offsets[i] if deploy else MOUNT_POS)
        directions = np.ascontiguousarray(rays @ (torso_rot @ rotation).T)
        geom = np.empty(len(rays), dtype=np.int32)
        dist = np.empty(len(rays))
        mujoco.mj_multiRay(model, data, origin, directions.ravel(), groups, True, -1, geom, dist, None, len(rays), 1e6)
        near = min(.09, NEAR + 2. * max(0., MOUNT_POS[0] - float(offsets[i, 0]))) if deploy else NEAR
        close = np.flatnonzero((dist >= 0) & (dist <= near))
        near_hits += len(close)
        for j in close:
            if deploy:
                hit = mujoco.mj_ray(model, data, origin + directions[j] * near, directions[j], groups, True, -1,
                                    geom[j:j + 1])
                dist[j] = near + hit if hit >= 0 else -1
                continue
            for _ in range(24):
                start = dist[j] + 1e-4
                seg = mujoco.mj_ray(model, data, origin + directions[j] * start, directions[j], groups, True, -1,
                                    geom[j:j + 1])
                dist[j] = start + seg if seg >= 0 else -1
                if dist[j] < 0 or dist[j] > NEAR:
                    break
        # Recast sub-range hits on the mount shell, leaving other close objects intact.
        shell = (dist >= 0) & (dist * rays[:, 0] < SENSOR_NEAR) & (model.geom_bodyid[geom] == camera.torso)
        for j in np.flatnonzero(shell):
            hit = mujoco.mj_ray(model, data, origin + directions[j] * near, directions[j], groups, True,
                                camera.torso, geom[j:j + 1])
            dist[j] = near + hit if hit >= 0 else -1
        optical_depth = np.where(dist >= 0, dist * rays[:, 0], 1e6)
        assert not ((model.geom_bodyid[geom] == camera.torso) & (optical_depth < SENSOR_NEAR)).any()
        in_range = (optical_depth >= SENSOR_NEAR) & (optical_depth <= 2)
        if deploy:
            hit_props.update(set(geom[in_range]) & set(env.clutter_geoms))
        masks.append(((geom == env.box_geom) & in_range).reshape(HEIGHT, WIDTH))
        table_masks.append((np.isin(geom, env.table_geoms[1::2]) & in_range).reshape(HEIGHT, WIDTH))
        cpu = optical_depth.clip(0, 2).reshape(HEIGHT, WIDTH)
        all_errors.append(np.abs(gpu[i].cpu().numpy() - cpu))
        box_pixels.append(int((geom == env.box_geom).sum()))
    if deploy:
        assert hit_props.intersection(env.clutter_geoms[::2]) and hit_props.intersection(env.clutter_geoms[1::2])
    errors = np.stack(all_errors)
    print(f"Warp {dev}/MuJoCo deploy={deploy} mirrored={mirrored} {errors.size} pixels, near hits {near_hits}, p99 {np.quantile(errors, .99):.6g} m, "
          f"max {errors.max():.6g} m, box counts {box_pixels}")
    assert max(box_pixels) > 0 and np.quantile(errors, .999) < .001 and errors.max() < .02
    np.testing.assert_array_equal(targets.visible.cpu().numpy(), np.stack(masks).sum((1, 2)) >= 2)
    expected_mask = (clean_depth(torch.tensor(np.stack(masks), device=dev, dtype=torch.float32) * 2) * 255).round()
    assert ((expected_mask - targets.foreground).abs() <= 1).float().mean() > .999
    expected_table = clean_depth(torch.tensor(np.stack(table_masks), device=dev, dtype=torch.float32) * 2)
    torch.testing.assert_close(targets.table_visible, expected_table.flatten(1).any(-1))
    assert targets.table_visible.any() and not targets.table_visible.all()


@torch.no_grad()
def check_deduplicated(dev="cuda:0"):
    robot = task_robot("g1", "box_carry")
    kin, layout = Kinematics(robot, dev), XiLayout(robot, dev)
    motion = task_motion("box_carry", None, robot, kin, dev)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing)
    env = TrackingSim(make_sim(robot), len(motion.names), robot, motion, mdp, dev, eval_mode=True)
    original = CarryCamera(env)
    groups = env.sim.mj_model.geom_group.copy()
    optimized = CarryCamera(env, deduplicate_meshes=True, render_reset_subset=True)
    full_dedup = CarryCamera(env, deduplicate_meshes=True)
    # The carry XML now has exactly one copy of each visual mesh.
    assert optimized.rc.bvh_ngeom == original.rc.bvh_ngeom
    np.testing.assert_array_equal(groups, env.sim.mj_model.geom_group)
    mirror = Mirror(robot, layout.slices, dev)
    original.prepare_mirror(mirror)
    optimized.prepare_mirror(mirror)
    full_dedup.prepare_mirror(mirror)
    peak = 0.

    def compare(ids=None):
        nonlocal peak
        for mirrored in (False, True):
            reference, ref_labels = original.raw(ids, mirrored=mirrored, with_targets=True)
            depth, labels = optimized.raw(ids, mirrored=mirrored, with_targets=True)
            torch.testing.assert_close(depth, reference, atol=0, rtol=0)
            error = (clean_depth(depth) - clean_depth(reference)).abs().max().item()
            peak = max(peak, error)
            assert error == 0., f"Pixel mismatch {error:.6f} (mirrored={mirrored})"
            for name in ("visible", "foreground", "ankle_height", "table_visible"):
                torch.testing.assert_close(getattr(labels, name), getattr(ref_labels, name), atol=0, rtol=0)

    ids = torch.arange(env.N, device=dev)
    shuffled = ids[torch.randperm(len(ids), device=dev)]
    for frames in (motion.clip_start, motion.clip_start + motion.clip_len // 2, motion.clip_end):
        env.reset(ids, frames)
        compare()
        for rows in shuffled.split(optimized.subset_limit):
            compare(rows)
    env.reset(ids, motion.clip_start)
    for _ in range(3):
        env.step(torch.zeros(env.N, env.J, device=dev))
        env.f.copy_(torch.minimum(env.f, motion.clip_end - 1))
    subset = ids[::9].flip(0)
    support_frames = motion.clip_end.flip(0)[subset] - 1
    env.reset(subset, support_frames)
    compare(subset)
    compare()
    for count in (1, 31, 32, 33, 65, optimized.subset_limit, optimized.subset_limit + 1):
        compare(shuffled[:count])
    assert set(optimized.subsets) == {32, 64, 128, 512}

    # The optimized paired path reuses its gathered worlds, including variable box sizes.
    data = env.sim.wp_data
    pose = tuple(wp.to_torch(getattr(data, name)) for name in ("qpos", "qvel", "mocap_pos", "mocap_quat"))
    snapshots = [t.clone() for t in pose]
    env.randomize = True
    torch.manual_seed(17)
    reference = full_dedup.images(subset, paired=True, with_targets=True)
    torch.manual_seed(17)
    actual = optimized.images(subset, paired=True, with_targets=True)
    for a, b in zip(actual[:3], reference[:3]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    for field in ("visible", "foreground", "ankle_height", "table_visible"):
        torch.testing.assert_close(getattr(actual[-1], field), getattr(reference[-1], field), atol=0, rtol=0)
    _, mirror_targets = full_dedup.raw(subset, mirrored=True, with_targets=True)
    torch.manual_seed(17)
    with patch.object(optimized, "_gather_subset", wraps=optimized._gather_subset) as gather:
        paired = optimized.images(subset, paired=True, with_targets=True, mirror_targets=True)
    gather.assert_called_once_with(subset)
    for a, b in zip(paired[:3], reference[:3]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(paired[3], mirror_targets.visible)
    for a, b in zip(pose, snapshots):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    print(f"{env.N} clips plus live subset reset: BVH {original.rc.bvh_ngeom} -> {optimized.rc.bvh_ngeom} geoms, "
          f"max clean pixel error {peak:.6g}, identical paired noise and geometry labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dedup", action="store_true", help="validate deduplicated depths over the full carry library")
    args = parser.parse_args()
    for deploy in (False, True):
        for mirrored in (False, True):
            check(mirrored, deploy=deploy, dev=args.device)
    if args.dedup:
        check_deduplicated(args.device)
