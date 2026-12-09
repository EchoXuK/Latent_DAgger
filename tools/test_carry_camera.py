"""Compare live Warp images against independent MuJoCo near-hit continuation at 15 clip poses."""

import csv
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import torch

from blinkmimic.box_carry import STAGES, task_motion, task_robot
from blinkmimic.carry_camera import CarryCamera, HEIGHT, MOUNT_POS, NEAR, WIDTH, camera_rays
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.mirror import Mirror


def check(mirrored=False):
    robot = task_robot("g1", "box_carry")
    root = Path(robot.motion_dir)
    with (root / "manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    selected = [next(r.copy() for r in rows if r["stage"] == stage and r["split"] == "train") for stage in STAGES]
    for row in selected:
        row["clip_npz"] = str(root / row["clip_npz"])
    dev = "cuda:0"
    kin = Kinematics(robot, dev)
    with tempfile.TemporaryDirectory() as tmp:
        with (Path(tmp) / "manifest.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=selected[0])
            writer.writeheader()
            writer.writerows(selected)
        motion = task_motion("box_carry", tmp, robot, kin, dev)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim)
    env = TrackingSim(make_sim(robot), 15, robot, motion, mdp, dev, eval_mode=True)
    ids = torch.arange(15, device=dev)
    frames = torch.stack((motion.clip_start, motion.clip_start + motion.clip_len // 2, motion.clip_end), -1).flatten()
    env.reset(ids, frames)
    subset = ids[::2]
    for selected, full in zip(env.state(subset), env.state()):
        torch.testing.assert_close(selected, full[subset])
    camera = CarryCamera(env)
    if mirrored:
        camera.prepare_mirror(Mirror(robot, XiLayout(robot, dev).slices, dev))
    gpu = camera.raw(mirrored=mirrored).clamp(max=2)
    torch.testing.assert_close(camera.raw(ids[::2], mirrored=mirrored).clamp(max=2), gpu[::2])
    if mirrored:
        camera.fast_mirror = True
        fast = camera.raw(mirrored=True).clamp(max=2)
        difference = (gpu-fast).abs()
        print(f"shared-BVH vs actual mirrored FK, max {difference.max().item():.6g} m, "
              f"p99 {difference.quantile(.99).item():.6g} m")
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    rays, rotation = camera_rays()
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    qpos = env.sim.data.qpos.cpu().numpy()
    mocap_pos = env.sim.data.mocap_pos.cpu().numpy()
    sizes = env.sim.model.geom_size[:, env.box_geom].cpu().numpy()
    all_errors, near_hits, box_pixels = [], 0, []
    for i in range(15):
        data.qpos[:] = qpos[i]
        data.mocap_pos[:] = mocap_pos[i]
        if mirrored:
            origin = env.scene.env_origins[i].cpu().numpy()
            for entity in (env.robot, env.box):
                adr = entity.indexing.free_joint_q_adr.cpu().numpy()
                data.qpos[adr[1]] = 2 * origin[1] - qpos[i, adr[1]]
                data.qpos[adr[[4, 6]]] *= -1
            joints = env.robot.indexing.joint_q_adr.cpu().numpy()
            for j, name in enumerate(robot.joint_names):
                other = name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
                sign = -1 if "_roll_" in name or "_yaw_" in name else 1
                data.qpos[joints[j]] = sign * qpos[i, joints[robot.joint_names.index(other)]]
            data.mocap_pos[:, 1] = 2 * origin[1] - data.mocap_pos[:, 1]
            data.mocap_quat[:, 1::2] *= -1
        model.geom_size[env.box_geom] = sizes[i]
        model.geom_rbound[env.box_geom] = np.linalg.norm(sizes[i])
        model.geom_aabb[env.box_geom, 3:] = sizes[i]
        mujoco.mj_forward(model, data)
        torso_rot = data.xmat[camera.torso].reshape(3, 3)
        origin = data.xpos[camera.torso] + torso_rot @ MOUNT_POS
        directions = np.ascontiguousarray(rays @ (torso_rot @ rotation).T)
        geom = np.empty(len(rays), dtype=np.int32)
        dist = np.empty(len(rays))
        mujoco.mj_multiRay(model, data, origin, directions.ravel(), groups, True, -1, geom, dist, None, len(rays), 1e6)
        close = np.flatnonzero((dist >= 0) & (dist <= NEAR))
        near_hits += len(close)
        for j in close:
            for _ in range(24):
                start = dist[j] + 1e-4
                seg = mujoco.mj_ray(model, data, origin + directions[j] * start, directions[j], groups, True, -1,
                                    geom[j:j + 1])
                dist[j] = start + seg if seg >= 0 else -1
                if dist[j] < 0 or dist[j] > NEAR:
                    break
        cpu = np.where(dist >= 0, dist * rays[:, 0], 2).clip(0, 2).reshape(HEIGHT, WIDTH)
        all_errors.append(np.abs(gpu[i].cpu().numpy() - cpu))
        box_pixels.append(int((geom == env.box_geom).sum()))
    errors = np.stack(all_errors)
    print(f"GPU/CPU {errors.size} pixels, near hits {near_hits}, p99 {np.quantile(errors, .99):.6g} m, "
          f"max {errors.max():.6g} m, box counts {box_pixels}")
    assert near_hits > 0 and max(box_pixels) > 0 and np.quantile(errors, .999) < .001 and errors.max() < .02


if __name__ == "__main__":
    check()
    check(mirrored=True)
