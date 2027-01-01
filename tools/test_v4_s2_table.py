"""CPU checks for signed table clearance, lift targets and Wave 2 options."""

import contextlib
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from blinkmimic.box_carry import CarryMotionLib, task_robot
from blinkmimic.carry_task import CarryStudentTask
from blinkmimic.cmd_gen import CommandMode
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, RewardCfg
from blinkmimic.motion import CONTROL_DT
from blinkmimic.rotations import mv3
from tools import test_v4_step0_s1 as s1


class TableClearance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = task_robot("g1", "box_carry")
        cls.kin = Kinematics(cls.robot, "cpu")
        cls.default = torch.tensor(cls.robot.default_joint_pos_list())
        cls.f = torch.arange(4)
        # Only the second slab is active. A zero-initialized witness would pick the first.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.csv").write_text("stage,clip_npz,output_frames,split,has_box\n"
                                               "03_lower_place,box.npz,4,train,true\n")
            np.savez(root / "box.npz", fps=50., base_pos_w=np.tile([0., 0., .8], (4, 1)),
                     base_quat_w=np.tile([1., 0., 0., 0.], (4, 1)), joint_pos=np.zeros((4, 29)),
                     object_pos_w=np.tile([0., 0., .7], (4, 1)),
                     object_quat_w=np.tile([2**-.5, 2**-.5, 0., 0.], (4, 1)),
                     object_lin_vel_w=np.zeros((4, 3)), object_ang_vel_w=np.zeros((4, 3)),
                     carry_box_selected_size_cm=np.array([40., 20., 40.]), table2_pos_w=[[0., 0., .49]])
            cls.motion = CarryMotionLib(root, cls.kin, "cpu", cls.robot.joint_names)
        cls.motion.ref_table_pen[:] = torch.tensor([0., 0., .025, 0.])
        cls.a = torch.zeros_like(cls.motion.q)

    def mdp(self, **options):
        cfg = RewardCfg(table_pen_weight=1.5, **options)
        return MDP(self.kin, self.motion, self.default, 0, cfg=cfg)

    def inputs(self):
        state = self.motion.ref_state(self.f)
        # Translate the whole robot to give its lowest sample a prescribed gap above the slab.
        sampler = self.motion.table_sampler
        p, R = self.kin.forward(*state[:6], all_bodies=True)[:2]
        points = p[:, sampler.body] + mv3(R[:, sampler.body], sampler.local_pts)
        lowest = (points[..., 2] - sampler.rad).amin(-1)
        state[0][:, 2] += .5 - lowest + torch.tensor([.5, .002, -.012, -.012])
        state[6][:, 2] = torch.tensor([.68, .97, .90, .75])
        cmd = torch.zeros(4, 10)
        cmd[:, 3 + CommandMode.APPROACH_LIFT] = 1.
        cmd[:, 7] = .78
        cmd[:, 9] = torch.tensor([-.10, .12, -.10, .12])
        return state, self.motion.scene(self.f), cmd, torch.ones(4, 4)

    def test_real_signed_distance_cost_and_gradient(self):
        mdp = self.mdp(v4_table_clearance=True)
        state = self.inputs()[0]
        root = state[0].requires_grad_()
        p, R = self.kin.forward(*state[:6], all_bodies=True)[:2]
        meta = self.motion.table_meta[self.motion.clip_id[self.f]]
        signed = mdp.table_sampler.signed_penetration(p, R, meta)
        torch.testing.assert_close(signed, torch.tensor([-.5, -.002, .012, .012]), atol=2e-7, rtol=0.)
        self.assertTrue(torch.equal(mdp.table_sampler.penetration(p, R, meta), signed.relu()))
        _, terms = mdp.reward(state, self.f, self.a, self.a, terms=True)
        cost = terms["table_pen_cost"]
        self.assertEqual(cost[0].item(), 0.)
        self.assertGreater(cost[1].item(), 0.)
        torch.testing.assert_close(cost, (torch.tensor([0., .003, .014, .017]) / .03).square(),
                                   atol=1e-5, rtol=0.)
        grad, = torch.autograd.grad(cost.sum(), root)
        self.assertTrue(grad.isfinite().all())
        self.assertEqual(grad[0].norm().item(), 0.)
        self.assertLess(grad[1, 2].item(), 0.)  # Descending the cost moves up.

    def test_reference_cap_and_saturation(self):
        state = self.inputs()[0]
        depth = torch.tensor([-.002, .2, .012, .012])
        for enabled in (False, True):
            mdp = self.mdp(v4_table_clearance=enabled)
            sampler = mdp.table_sampler = Mock()
            sampler.penetration.return_value = depth.relu()
            sampler.signed_penetration.return_value = depth
            _, terms = mdp.reward(state, self.f, self.a, self.a, terms=True)
            expected = (torch.tensor([.003/.03, 2.5, .014/.03, .017/.03]) if enabled else
                        torch.tensor([0., 2., 0., .002/.05]))
            torch.testing.assert_close(terms["table_pen_cost"], expected.square())
            self.assertEqual(terms["table_pen_cost"][2].item() == 0., not enabled)

    def test_bitwise_legacy_outputs(self):
        # Float32 CPU outputs from the pre-Wave-2 MDP and student on the same batch.
        teacher = torch.tensor([.12458454072475433, .09837277233600616, .10260626673698425, .12433305382728577])
        cost = torch.tensor([0., 0., 0., .0015999185852706432])
        student = torch.tensor([.04896349832415581, .05025502294301987, .05079389363527298, .05048501491546631])
        args = self.inputs()
        for options in ({}, dict(v4_table_clearance=False, table_pen_clearance_m=.05, table_pen_ref_cap_m=0.)):
            mdp = self.mdp(**options)
            task = CarryStudentTask(mdp, self.robot.joint_names)
            total, terms = mdp.reward(args[0], self.f, self.a, self.a, terms=True, kinematic_terms=True)
            self.assertTrue(torch.equal(total, teacher))
            self.assertTrue(torch.equal(terms["table_pen_cost"], cost))
            result = task.reward(*args, terms, 0., blend=1., v4_table_clearance=mdp.cfg.v4_table_clearance)
            self.assertTrue(torch.equal(result, student))

    def test_dynamic_lift_height(self):
        mdp = self.mdp()
        task = CarryStudentTask(mdp, self.robot.joint_names)
        state, scene, cmd, contacts = self.inputs()
        _, terms = mdp.reward(state, self.f, self.a, self.a, terms=True, kinematic_terms=True)
        # Center palms on the level box for unit grasp and normalize the command multiplier to 1.
        terms["body_p"][:, task.palms] = state[6][:, None, :]
        def score(command, enabled):
            return task.reward(state, scene, command, contacts, terms, 0., blend=1.,
                               track_cap=4. + .6 * CONTROL_DT, v4_table_clearance=enabled)

        # Targets [.68, .90, .68, .90] and actual box heights [.68, .97, .90, .75].
        legacy_error = torch.tensor([.07, .07, 0., 0.])
        dynamic_error = torch.tensor([0., 0., .12, .10])
        expected = .68 * .6 * (torch.exp(-(dynamic_error / .22).square())
                               - torch.exp(-(legacy_error / .22).square()))
        torch.testing.assert_close(score(cmd, True) - score(cmd, False), expected, atol=5e-7, rtol=0.)
        self.assertTrue(torch.equal(score(cmd[:, :7], True), score(cmd[:, :7], False)))

    def test_compiled_teacher_and_student(self):
        mdp = self.mdp(v4_table_clearance=True)
        task = CarryStudentTask(mdp, self.robot.joint_names)
        args = self.inputs()
        args[0][0].requires_grad_()

        def score(state, scene, cmd, contacts):
            total, terms = mdp.reward(state, self.f, self.a, self.a, terms=True, kinematic_terms=True)
            student = task.reward(state, scene, cmd, contacts, terms, 0., blend=1., v4_table_clearance=True)
            return total, terms["table_pen_cost"], student

        eager = score(*args)
        compiled = torch.compile(score, backend="eager", fullgraph=True)(*args)
        for actual, expected in zip(compiled, eager):
            self.assertTrue(torch.equal(actual, expected))
        for result in (compiled, eager):
            grad, = torch.autograd.grad(sum(result).sum(), args[0][0])
            self.assertTrue(grad.isfinite().all())


class WaveTwoOptions(unittest.TestCase):
    def test_defaults_resume_and_overrides(self):
        defaults = dict(idle_arm_quad_weight=.8, v4_table_clearance=False,
                        table_pen_clearance_m=.005, table_pen_ref_cap_m=.003)
        saved = dict(idle_arm_quad_weight=0., v4_table_clearance=True,
                     table_pen_clearance_m=.05, table_pen_ref_cap_m=.02)
        resume = ["--resume=last.pt"]
        overrides = ["--v4_table_clearance", "--idle_arm_quad_weight=0",
                     "--table_pen_clearance_m=.05", "--table_pen_ref_cap_m=.02"]
        for argv, prior, expected in (([], None, defaults), (resume, {}, defaults), (overrides, None, saved),
                                      (resume, saved, saved), (resume + overrides, defaults, saved)):
            args = s1.TrainingOptions.resolve(argv, prior)["args"]
            self.assertEqual({key: getattr(args, key) for key in expected}, expected)

    def test_invalid_fresh_and_restored_values(self):
        for key, invalid in (("idle_arm_quad_weight", (-.01, math.inf, math.nan)),
                             ("table_pen_clearance_m", (-.001, .051, math.nan)),
                             ("table_pen_ref_cap_m", (-.001, .021, math.inf))):
            for value in invalid:
                for argv, prior in (([f"--{key}={value}"], None), (["--resume=last.pt"], {key: value})):
                    with self.subTest(argv=argv, prior=prior), contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit):
                            s1.TrainingOptions.resolve(argv, prior)


if __name__ == "__main__":
    unittest.main()
