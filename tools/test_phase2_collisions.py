"""Collision geometry, reference allowances, gradients and shared reward regressions."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch

from blinkmimic.box_carry import DEFAULT_MOTIONS, task_motion, task_robot
from blinkmimic.carry_task import CarryStudentTask
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, RewardCfg
from blinkmimic.motion import CONTROL_DT
from blinkmimic.self_collision import BUCKETS, SelfCollisionModel, box_sdf, capsule, carry_model, segment_distance
from blinkmimic.table_geom import TableSpec, make_tables
from tools.full_library_metrics import Geometry, self_collision_frames, self_collision_metrics, self_geom_distance


class Collisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = task_robot("g1", "box_carry")
        cls.kin = Kinematics(cls.robot, "cpu")
        with (DEFAULT_MOTIONS / "manifest.csv").open() as stream:
            row = next(r for r in csv.DictReader(stream) if "355_5818822_003_03" in r["clip_npz"])
        row["clip_npz"] = str(DEFAULT_MOTIONS / row["clip_npz"])
        with tempfile.TemporaryDirectory() as directory:
            with (Path(directory) / "manifest.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
                writer.writerow(row)
            cls.lib = task_motion("box_carry", directory, cls.robot, cls.kin, "cpu", split="all")
        cls.model, cls.sampler = cls.lib.self_col_model, cls.lib.table_sampler

    def test_distances(self):
        m = carry_model()
        d = mj.MjData(m)
        ids = [m.joint(n).qposadr[0] for n in self.robot.joint_names]
        kin = self.kin
        q = torch.rand(32, 29, generator=torch.Generator().manual_seed(17))
        q = kin.q_lo + q * (kin.q_hi - kin.q_lo)
        q[0] = 0.
        q[1] = torch.tensor(self.robot.default_joint_pos_list())
        z = torch.zeros(len(q), 3)
        bp, bR = kin.forward(z, torch.eye(3).expand(len(q), 3, 3), z, z, q, q * 0, all_bodies=True)[:2]
        predicted = self.model.distances(bp, bR).numpy()
        expected = np.empty_like(predicted)
        witness = np.empty(6)
        for i, pose in enumerate(q):
            d.qpos[ids] = pose
            mj.mj_forward(m, d)
            expected[i] = [self_geom_distance(m, d, a, b, witness) for a, b in self.model.pairs]
        box_count = (m.geom_type[np.array(self.model.pairs)] == mj.mjtGeom.mjGEOM_BOX).sum(1)
        errors = abs(predicted - expected)
        print("pairs", dict(zip(BUCKETS, self.model.sizes)))
        for key, mask in (("capsule-capsule", box_count == 0), ("capsule-box", box_count == 1),
                          ("box-box", box_count == 2)):
            e = errors[:, mask]
            pair = np.array(self.model.pairs)[mask][np.unravel_index(e.argmax(), e.shape)[1]]
            print(key, "n", e.size, "mean/p95/max mm", 1000 * np.array([e.mean(), np.quantile(e, .95), e.max()]),
                  "worst", [m.geom(k).name for k in pair], "over 2mm", (e >= .002).sum(), flush=True)
        # Exact segment-box SDF keeps cc/bb within 2 mm and all separated pairs within 0.1 mm.
        # For deeply penetrating cb pairs (e.g. pose=18 left_hip_collision <-> right_foot_body_collision,
        # MuJoCo MTV=-64.90 mm), exact segment-box interior SDF (-68.71 mm) is strictly more conservative
        # than convex capsule-box MTV, so verify exact dense-SDF fidelity (<0.1 mm) and MTV bound (<5 mm).
        separated = expected >= 0
        self.assertLess(errors[separated].max(), .0001)
        self.assertLess(errors[:, box_count != 1].max(), .002)
        cb_pen = (~separated) & (box_count == 1)[None, :]
        if cb_pen.any():
            self.assertLess(errors[cb_pen].max(), .005)
            ts = np.linspace(0., 1., 10001)
            for row_i, col_i in zip(*np.nonzero(cb_pen)):
                gi, gj = self.model.pairs[col_i]
                gb, gc = (gi, gj) if m.geom_type[gi] == mj.mjtGeom.mjGEOM_BOX else (gj, gi)
                d.qpos[ids] = q[row_i]
                mj.mj_forward(m, d)
                rb = d.geom_xmat[gb].reshape(3, 3)
                pb = d.geom_xpos[gb]
                half = m.geom_size[gb]
                a0, b0, rad = capsule(m.geom(gc))
                bc = m.geom_bodyid[gc]
                al = rb.T @ ((d.xpos[bc] + d.xmat[bc].reshape(3, 3) @ a0) - pb)
                bl = rb.T @ ((d.xpos[bc] + d.xmat[bc].reshape(3, 3) @ b0) - pb)
                pts = al[None, :] + ts[:, None] * (bl - al)[None, :]
                dense = float(box_sdf(torch.from_numpy(pts).float(), torch.from_numpy(half).float()).min().item()) - rad
                self.assertLess(abs(predicted[row_i, col_i] - dense), .0001)

    def test_gradients_and_reference(self):
        x = torch.zeros(3, 3, requires_grad=True)
        segment_distance(x, x, x, x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        p1 = torch.tensor([[0., 0., 0.]], requires_grad=True)
        p2 = torch.tensor([[1., 0., 0.]], requires_grad=True)
        p3 = torch.tensor([[0., .1, 0.]], requires_grad=True)
        p4 = torch.tensor([[1., .1, 0.]], requires_grad=True)
        segment_distance(p1, p2, p3, p4).sum().backward()
        for t in (p1, p2, p3, p4):
            self.assertTrue(torch.isfinite(t.grad).all())
            self.assertLessEqual(t.grad.abs().max().item(), 2.0)
        p = torch.zeros(2, self.kin.num_bodies, 3, requires_grad=True)
        R = torch.eye(3).expand(*p.shape, 3)
        ref = self.model.tier_r_penetrations(p, R).detach()
        h, r = self.model.costs(p, R, ref)
        self.assertTrue((h > 0).all() and (r == 0).all())
        self.assertFalse(torch.autograd.grad(r.sum(), p, retain_graph=True)[0].any())
        self.assertTrue(torch.autograd.grad(h.sum(), p)[0].isfinite().all())
        dist = torch.full((1, len(self.model.pairs)), -.004, requires_grad=True)
        with patch.object(self.model, "distances", return_value=dist):
            _, r = self.model.costs(p, R, torch.zeros_like(ref))
            self.assertFalse(torch.autograd.grad(r.sum(), dist)[0].any())

    def test_table_and_compile(self):
        p = torch.full((2, self.kin.num_bodies, 3), 5.)
        p[:, self.kin.body_names.index("left_wrist_yaw_link")] = torch.tensor([-.09, 0., .485])
        R = torch.eye(3).expand(*p.shape, 3)
        tables = TableSpec.stack([make_tables([[0, 0]]*2, [.5, 0], [.1, .1], [.7, 0], [on, False])
                                  for on in (True, False)], "cpu")
        # The second palm center is in the middle of the pedestal/slab union.
        pen = self.sampler.penetration(p, R, tables)
        self.assertGreaterEqual(pen[0], .015 - 1e-6)
        self.assertEqual(pen[1], 0.)
        ref = self.model.tier_r_penetrations(p, R)
        def query(p, R, ref, tables):
            return *self.model.costs(p, R, ref), self.sampler.penetration(p, R, tables)
        p.requires_grad_()
        out = torch.compile(query, fullgraph=True)(p, R, ref, tables)
        torch.testing.assert_close(out, query(p, R, ref, tables))
        self.assertTrue(torch.autograd.grad(sum(out).sum(), p)[0].isfinite().all())

    def test_teacher_student(self):
        lib, kin = self.lib, self.kin
        f = torch.arange(36)
        state = list(lib.ref_state(f))
        a = torch.zeros_like(state[4])
        mdp = MDP(kin, lib, a[0], 0, cfg=RewardCfg(self_col_weight_h=2., self_col_weight_r=1., table_pen_weight=1.5))
        task = CarryStudentTask(mdp, self.robot.joint_names)
        _, terms = mdp.reward(state, f, a, a, terms=True)
        self.assertFalse(terms["self_col_r_cost"].any() or terms["table_pen_cost"].any())
        state[4] = kin.q_lo + torch.rand(a.shape, generator=torch.Generator().manual_seed(3)) * (kin.q_hi - kin.q_lo)
        state[0] = lib.table_meta.center[0, 1].expand(len(f), 3)
        with patch.object(kin, "forward", wraps=kin.forward) as fk:
            total, terms = mdp.reward(state, f, a, a, terms=True, kinematic_terms=True)
            cmd = torch.zeros(len(f), 10)
            cmd[:, 5] = 1.
            args = (state, lib.scene(f), cmd, cmd[:, :4])
            student = task.reward(*args, terms, 0., table_pen_weight=1.5)
            self.assertEqual(fk.call_count, 1)
        base = MDP(kin, lib, a[0], 0)
        raw, plain = base.reward(state, f, a, a, terms=True, kinematic_terms=True)
        student_raw = task.reward(*args, plain, 0.)
        h, r, t = [terms[k + "_cost"] for k in ("self_col_h", "self_col_r", "table_pen")]
        self.assertTrue(all(x.any() for x in (h, r, t)))
        cost = (2*h + r + 1.5*t) * CONTROL_DT
        torch.testing.assert_close(raw - total, cost)
        torch.testing.assert_close(student_raw - student, cost)
        # The same positive penetration must be free when already present in the reference.
        bp, bR = kin.forward(*state[:6], all_bodies=True)[:2]
        allowed = self.sampler.penetration(bp, bR, lib.table_meta[lib.clip_id[f]])
        with patch.object(lib, "ref_table_pen", allowed):
            _, exempt = mdp.reward(state, f, a, a, terms=True)
            self.assertFalse(exempt["table_pen_cost"].any())

    def test_library_buckets(self):
        geo = Geometry(self.robot.joint_names)
        self.assertEqual(geo.sizes, self.model.sizes)
        self.assertEqual(geo.sizes, (9, 12, 4, 16, 24, 4, 88, 88))
        state = np.zeros((2, 84))
        state[:, 3] = 1
        state[1, 14] = -.45
        tables = make_tables([[0, 0]]*2, [0, 0], [.1, .1], [0, 0], [False]*2)
        result = geo.evaluate(state, tables)
        self.assertGreater(result["self_col_A1"][1], 0.)
        pen = np.diag(np.arange(1, 9) * .003)
        ref = pen.copy()
        ref[4, 4] = .003
        frames = self_collision_frames(pen, [1]*8, ref)
        stats = self_collision_metrics(frames)
        self.assertEqual(stats["self_col_frames"], 8)
        self.assertEqual(stats["self_col_10mm_frames"], 5)
        self.assertEqual(stats["self_col_tier_h_frames"], 3)
        self.assertEqual(stats["self_col_tier_r_excess_frames"], 1)
        for i, key in enumerate(BUCKETS):
            self.assertEqual(stats[f"self_col_{key}_frames"], 1)
            self.assertEqual(stats[f"self_col_{key}_peak_m"], pen[i, i])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_parity_and_graph(self):
        from blinkmimic.table_geom import RobotTableSampler
        device = torch.device("cuda:0")
        m = carry_model()
        kin_cuda = Kinematics(self.robot, device)
        scm_cuda = SelfCollisionModel(kin_cuda, m)
        sampler_cuda = RobotTableSampler(kin_cuda, m)
        q = torch.rand(32, 29, generator=torch.Generator().manual_seed(17))
        q = self.kin.q_lo + q * (self.kin.q_hi - self.kin.q_lo)
        q[0] = 0.
        q[1] = torch.tensor(self.robot.default_joint_pos_list())
        z = torch.zeros(len(q), 3)
        bp, bR = self.kin.forward(z, torch.eye(3).expand(len(q), 3, 3), z, z, q, q * 0, all_bodies=True)[:2]
        d_cpu = self.model.distances(bp, bR)
        d_cuda = scm_cuda.distances(bp.to(device), bR.to(device)).cpu()
        self.assertLess((d_cpu - d_cuda).abs().max().item(), 1e-4)

        tables_cpu = TableSpec.stack([make_tables([[0, 0]] * 2, [.5, 0], [.1, .1], [.7, 0], [on, False])
                                      for on in (True, False)], "cpu")
        tables_cuda = TableSpec(*(getattr(tables_cpu, k).to(device) for k in TableSpec.__annotations__))
        p_tb = torch.full((2, self.kin.num_bodies, 3), 5.)
        p_tb[:, self.kin.body_names.index("left_wrist_yaw_link")] = torch.tensor([-.09, 0., .485])
        R_tb = torch.eye(3).expand(*p_tb.shape, 3)
        t_cpu = self.sampler.penetration(p_tb, R_tb, tables_cpu)
        t_cuda = sampler_cuda.penetration(p_tb.to(device), R_tb.to(device), tables_cuda).cpu()
        self.assertLess((t_cpu - t_cuda).abs().max().item(), 1e-4)

        p1 = torch.tensor([[0., 0., 0.]], device=device, requires_grad=True)
        p2 = torch.tensor([[1., 0., 0.]], device=device, requires_grad=True)
        p3 = torch.tensor([[0., .1, 0.]], device=device, requires_grad=True)
        p4 = torch.tensor([[1., .1, 0.]], device=device, requires_grad=True)
        segment_distance(p1, p2, p3, p4).sum().backward()
        for t in (p1, p2, p3, p4):
            self.assertTrue(torch.isfinite(t.grad).all())
            self.assertLessEqual(t.grad.abs().max().item(), 2.0)

        s = torch.cuda.Stream(device=device)
        with torch.cuda.stream(s):
            bp_g = bp.to(device).detach().clone().requires_grad_(True)
            bR_g = bR.to(device).detach().clone().requires_grad_(True)
            ref_g = scm_cuda.tier_r_penetrations(bp_g.detach(), bR_g.detach())
            tbl_g = TableSpec(*(getattr(tables_cuda, k)[:1].expand(len(q), *([-1] * (getattr(tables_cuda, k).ndim - 1))).contiguous()
                                for k in TableSpec.__annotations__))

            def query(p, R, ref, tbl):
                h, r = scm_cuda.costs(p, R, ref)
                return (h + r + sampler_cuda.penetration(p, R, tbl)).sum()

            cquery = torch.compile(query, fullgraph=True)
            gw_p, gw_R = torch.autograd.grad(cquery(bp_g, bR_g, ref_g, tbl_g), (bp_g, bR_g))
            s.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=s):
                gg_p, gg_R = torch.autograd.grad(cquery(bp_g, bR_g, ref_g, tbl_g), (bp_g, bR_g))
            s.synchronize()
            graph.replay()
            s.synchronize()
            self.assertTrue(torch.isfinite(gg_p).all() and torch.isfinite(gg_R).all())
            torch.testing.assert_close(gg_p, gw_p, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(gg_R, gw_R, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
