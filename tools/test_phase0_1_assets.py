"""G1 carry asset, scene and optical calibration contracts. No policy required."""
import csv
from pathlib import Path
import tempfile
import unittest

import mujoco as mj
import numpy as np
import torch

from blinkmimic import camera_spec as camera
from blinkmimic.box_carry import CARRY_ASSET, DEFAULT_MOTIONS, box_features, task_motion, task_robot
from blinkmimic.carry_camera import CarryCamera, clean_depth
from blinkmimic.carry_reset import CarryResetNoise
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.mirror import Mirror
from blinkmimic.table_geom import TableSpec, footprint, make_tables, table_sdf
from blinkmimic.teacher_route_a import extract_wrist_geom_params, extract_wrist_pd_params
from deploy.config import ARMATURE, EFFORT, KP, KD, Q0, SCALE
from deploy.sim.depth_sensor import DepthSensor
from deploy.sim.scene_builder import build_scene, contact_lookup


class CarryAssets(unittest.TestCase):
    def test_body_and_drives(self):
        m = mj.MjModel.from_xml_path(str(CARRY_ASSET))
        self.assertEqual(m.body("torso_link").mass[0], 7.95)
        self.assertEqual(m.cam("head_camera").fovy[0], 55)
        for part in ("body", "glass", "mount"):
            g = m.geom("head_gemini335_" + part)
            self.assertEqual((g.group[0], g.contype[0], g.conaffinity[0]), (4, 0, 0))
            self.assertTrue((CARRY_ASSET.parent / "meshes" / (m.mesh(g.dataid[0]).name + ".STL")).is_file())
        d = mj.MjData(m)
        for q in (0., Q0):
            d.qpos[7:] = q
            mj.mj_forward(m, d)
            self.assertEqual(d.ncon, 0)
        robot = task_robot("g1", "box_carry")
        np.testing.assert_array_equal(m.jnt_actfrcrange[1:], np.stack((-EFFORT, EFFORT), 1))
        np.testing.assert_array_equal(m.dof_damping[6:], .001)
        description = mj.MjModel.from_xml_path(str(CARRY_ASSET.parent.parent / "g1_description/g1_29dof.xml"))
        np.testing.assert_array_equal(description.jnt_actfrcrange[1:], m.jnt_actfrcrange[1:])
        acts = robot.robot_cfg().articulation.actuators
        for key, expected in zip(("effort_limit", "stiffness", "damping", "armature"), (EFFORT, KP, KD, ARMATURE)):
            np.testing.assert_array_equal([getattr(a, key) for a in acts], expected)
        np.testing.assert_array_equal(robot.action_scale_list(), SCALE)
        pd = extract_wrist_pd_params(robot, "cpu")
        for x, v in zip((pd.effort, pd.kp0, pd.kd0, pd.scale), (7., 18., 1.1, .097)):
            torch.testing.assert_close(x, torch.full_like(x, v))

    def test_collision_masks(self):
        m = build_scene()
        self.assertEqual(len(contact_lookup(m)), 28)
        for i in range(m.ngeom):
            g = m.geom(i)
            if not g.contype[0]:
                self.assertEqual(g.conaffinity[0], 0)
                continue
            self.assertEqual(g.priority[0], int("foot_sphere" in g.name))
            bits = (g.contype[0], g.conaffinity[0], g.condim[0])
            if g.name == "ground":
                self.assertEqual(bits, (1, 102, 1))
            elif g.name == "box_geom":
                self.assertEqual(bits, (4, 91, 4))
            elif "table" in g.name:
                self.assertEqual(bits, (8, 22, 1))
            elif "foot_sphere" in g.name:
                self.assertEqual(bits, (32, 1, 3))
                self.assertEqual(g.priority[0], 1)
                self.assertAlmostEqual(g.pos[2] - g.size[0], -.035)
            elif "foot_body" in g.name:
                self.assertEqual(bits, (16, 30, 1))
                self.assertAlmostEqual(g.pos[2] - g.size[2], -.031)
            elif "hand_box" in g.name:
                self.assertEqual(bits, (64, 71, 1))
                np.testing.assert_array_equal(g.friction, [1, .005, .0001])
            else:
                self.assertEqual(bits, (2, 95, 1))
                self.assertEqual(g.group[0], 3)
        for side in ("left", "right"):
            self.assertEqual(m.body(side + "_wrist_yaw_link").mass[0], .254576)
            self.assertAlmostEqual(m.geom(side + "_hand_box_1").pos[0], .035)
            self.assertAlmostEqual(m.geom(side + "_hand_box_1").size[0], .030)
            for table in ("pickup_table", "place_table", "pickup_table_pedestal", "place_table_pedestal"):
                for axis in ("yaw", "pitch"):
                    wrist = m.body(f"{side}_wrist_{axis}_link").id
                    self.assertIn((wrist << 16) + m.body(table).id, m.exclude_signature)

    def test_contact_mix(self):
        m = build_scene()
        def pair(a, b):
            i, j = m.geom(a).id, m.geom(b).id
            if (m.geom_contype[i] & m.geom_conaffinity[j]) | (m.geom_contype[j] & m.geom_conaffinity[i]):
                return max(m.geom_condim[[i, j]]), max(m.geom_priority[[i, j]])
        hand, sole = "left_hand_box_1", "left_foot_sphere_1"
        for other in ("right_thigh_collision", "torso_collision", "right_hand_box_2"):
            self.assertEqual(pair(hand, other), (1, 0))
        for other in ("pickup_table_geom", "right_shin_collision", "right_foot_body_collision", "box_geom"):
            self.assertIsNone(pair(sole, other))
        self.assertIsNone(pair(hand, "place_table_geom"))
        self.assertEqual(pair(sole, "ground"), (3, 1))
        self.assertEqual(pair("left_foot_body_collision", "box_geom"), (4, 0))
        self.assertEqual(pair(hand, "box_geom"), (4, 0))
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        i, j = m.geom(hand).id, m.geom("box_geom").id
        d.qpos[36:39] = d.geom_xpos[i] + [.11, 0, 0]
        for mu in (.6, 1.4):
            m.geom_friction[j, 0] = mu
            mj.mj_forward(m, d)
            contacts = [c for c in d.contact if set(c.geom) == {i, j}]
            self.assertTrue(contacts)
            self.assertEqual(contacts[0].dim, 4)
            self.assertAlmostEqual(contacts[0].friction[0], max(1., mu))

    def test_support_axes_and_optics(self):
        half = np.array([.10, .13, .16])
        for angle in (0., np.pi, np.pi/2, -np.pi/2):
            for axis in np.eye(3)[:2]:
                q = np.r_[np.cos(angle/2), axis*np.sin(angle/2)]
                dims, yaw = footprint(half, q)
                self.assertAlmostEqual(yaw, 0.)
                self.assertEqual(sorted(dims), sorted(half[:2] if abs(angle) != np.pi/2
                                                       else (half[int(axis[1])], half[2])))
        meta = make_tables([[0, 0], [0, 0]], [.5, 0.], [.1, .2], [np.pi/2, 0.], [True, False])
        t = TableSpec.stack([meta], "cpu")
        p = torch.tensor([[[.20, 0., .485], [.20, 0., .2], [0., 0., .2]]])
        self.assertEqual((table_sdf(p, t) < 0).tolist(), [[True, False, True]])
        rays, rot = camera.camera_rays()
        u, v = np.meshgrid(np.arange(48)+.5, np.arange(27)+.5)
        optical = np.stack(((u*848/48-camera.CX)/camera.FX, (v*480/27-camera.CY)/camera.FY,
                            np.ones_like(u)), -1).reshape(-1, 3)
        optical /= np.linalg.norm(optical, axis=-1, keepdims=True)
        np.testing.assert_allclose(rays @ rot.T, optical @ camera.R_CD.T @ camera.R_TC.T, atol=1e-14)

    @unittest.skipUnless(torch.cuda.is_available(), "Warp CUDA parity")
    def test_depth_and_reset(self):
        dev = "cuda:0"
        robot = task_robot("g1", "box_carry")
        kin, layout = Kinematics(robot, dev), XiLayout(robot, dev)
        with (DEFAULT_MOTIONS / "manifest.csv").open() as f:
            row = next(r for r in csv.DictReader(f) if "355_5818822_003_03" in r["clip_npz"])
        row["clip_npz"] = str(DEFAULT_MOTIONS / row["clip_npz"])
        with tempfile.TemporaryDirectory() as temp:
            with (Path(temp) / "manifest.csv").open("w") as f:
                w = csv.DictWriter(f, fieldnames=row)
                w.writeheader()
                w.writerow(row)
            lib = task_motion("box_carry", temp, robot, kin, dev, split="all")
        mdp = MDP(kin, lib, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim)
        env = TrackingSim(make_sim(robot), 2, robot, lib, mdp, dev, eval_mode=True)
        f = torch.cat((lib.clip_start, lib.clip_end))
        env.reset(torch.arange(2, device=dev), f)
        meta = lib.table_meta[lib.clip_id[f]]
        self.assertEqual(meta.active.tolist(), [[False, True]]*2)
        scene = lib.scene(f)
        features = box_features(env.state(), scene)
        self.assertEqual(features.shape, (2, 25))
        self.assertFalse(features[:, 19:22].any())
        noise = CarryResetNoise(env.sim.mj_model, kin)
        self.assertEqual(noise.foot_radius.shape, (2, 4))
        wrist = extract_wrist_geom_params(env.sim.mj_model, kin, prefix="robot/")
        self.assertEqual(wrist.offset.shape, (2, 3, 3))
        perturbed = noise(env.state(), scene, meta)
        self.assertTrue(noise.clearances(perturbed, scene, meta).isfinite().all())
        mirror = Mirror(robot, layout.slices, dev)
        torch.testing.assert_close(mirror.table_meta(meta).yaw, -meta.yaw)
        cam = CarryCamera(env)
        cam.prepare_mirror(mirror)
        raw, targets = cam.raw(with_targets=True)
        self.assertFalse(cam.fast_mirror)
        self.assertTrue(targets.table_visible.any())
        torch.testing.assert_close(cam.images(paired=True, mirror_targets=True)[3],
                                   cam.raw(mirrored=True, with_targets=True)[1].visible)
        sensor = DepthSensor(build_scene())
        m = sensor.model
        d = mj.MjData(m)
        ids = [sensor.box, sensor.pickup, sensor.place, *sensor.posts[::-1]]
        for i in range(2):
            half = env.sim.model.geom_size[i, [env.box_geom, *env.table_geoms]].cpu().numpy()
            m.geom_size[ids] = half
            m.geom_rbound[ids] = np.linalg.norm(half, axis=-1)
            m.geom_aabb[ids, 3:] = m.bvh_aabb[m.body_bvhadr[m.geom_bodyid[ids]], 3:] = half
            for key in ("qpos", "mocap_pos", "mocap_quat"):
                getattr(d, key)[:] = getattr(env.sim.data, key)[i].cpu().numpy()
            mj.mj_forward(m, d)
            frame = sensor.capture(d)
            self.assertEqual(frame.box_visible, bool(targets.visible[i]))
            self.assertLess(np.abs(frame.image - clean_depth(raw)[i].cpu().numpy()).mean(), 1e-3)


if __name__ == "__main__":
    unittest.main()
