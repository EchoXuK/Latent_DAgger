"""CPU regressions for the V4 deployment score, schedule and idle posture reward."""

import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from blinkmimic.box_carry import CarryMotionLib, task_robot
from blinkmimic.carry_gate import FIVE_TASK_GROUPS, score_v4_deploy_snapshot
from blinkmimic.carry_task import CarryStudentTask, stop_stability
from blinkmimic.cmd_gen import CommandMode
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import CONTROL_DT
from deploy.controller.onnx_runner import OnnxRunner
from g1_stand import HOLD_FRAMES


class StepZero(unittest.TestCase):
    def test_contact_capacity(self):
        self.assertEqual(task_robot("g1", "box_carry").nconmax, 128)

    def test_depth_gate_first_two_ticks(self):
        runner = OnnxRunner.__new__(OnnxRunner)
        runner.history = np.empty((1, 10, 93), np.float32)
        state = SimpleNamespace(q=np.zeros(29), qd=np.zeros(29), gyro=np.zeros(3), quat=[1., 0., 0., 0.])
        depth = SimpleNamespace(image=None)
        for first, second, initial, stepped in (
                (CommandMode.FREE_MOVE, CommandMode.APPROACH_LIFT, 0., .1),
                (CommandMode.APPROACH_LIFT, CommandMode.FREE_MOVE, 1., .9)):
            runner.reset()
            # At the endpoints a spurious first step would be hidden by clipping.
            with patch("deploy.controller.onnx_runner.np.clip", wraps=np.clip) as clip:
                for mode, expected in ((first, initial), (second, stepped)):
                    inputs = runner.inputs(state, depth, np.eye(10)[3 + mode])
                    self.assertEqual(runner.alpha_d, expected)
                    self.assertEqual(inputs["alpha_d"].item(), np.float32(expected))
                self.assertEqual(clip.call_count, 1)

    def test_weighted_score_and_safety(self):
        rows = {k: dict(n=10, Y=i) for i, k in enumerate(FIVE_TASK_GROUPS)}
        rows["loaded05"].update(n=50, Y=25, table_pen=2, hard_failure=2, fail_streak_s2=1)
        rows["empty05"].update(table_pen_failed=3, table_pen=9, unsafe=5, hard_failure=10)
        score = score_v4_deploy_snapshot(dict(per_stage=rows), idle_arm_err=.35)
        self.assertTrue(score["safe"])
        self.assertEqual(score["safety"], .92)
        self.assertEqual(score["table_pen_rate"], .05)
        self.assertEqual(score["per_task_Y"], {k: i / 10 for i, k in enumerate(FIVE_TASK_GROUPS)})
        self.assertAlmostEqual(score["composite_score"], .02 + .05 + .03 + .04 + .05 - .025)
        for options in (dict(min_safety=.921), dict(max_table_pen=.049), dict(idle_arm_err=.351),
                        dict(hard_nonfinite=1)):
            self.assertFalse(score_v4_deploy_snapshot(rows, **options)["safe"])
        rows["loaded05"]["nonfinite"] = 1
        self.assertFalse(score_v4_deploy_snapshot(rows)["safe"])
        self.assertEqual(score_v4_deploy_snapshot(rows, hard_nonfinite=2)["nonfinite"], 3)

    def test_missing_or_invalid_group(self):
        rows = {k: dict(n=1, Y=1, nonfinite=1) for k in FIVE_TASK_GROUPS[:-1]}
        for bad in (None, dict(n=0, Y=0), dict(n=1), dict(n=1, Y=None), dict(n=1, Y=2),
                    dict(n=1, Y=-1), dict(n=1, Y=math.nan)):
            if bad is not None:
                rows["loaded05"] = bad
            self.assertEqual(score_v4_deploy_snapshot(rows, hard_nonfinite=2, idle_arm_err=.2),
                             dict(safe=False, composite_score=None, safety=None, table_pen_rate=None,
                                  nonfinite=2, per_task_Y={}, idle_arm_err=.2, missing_group="loaded05"))


class TrainingOptions(unittest.TestCase):
    @staticmethod
    def resolve(argv, prior=None):
        path = Path(__file__).resolve().parents[1] / "src/blinkmimic/train.py"
        # Execute real parsing and validation up to the simulator imports.
        source = path.read_text().split("\nimport mujoco\n")[0]
        scope = {"__file__": str(path)}
        with patch.object(sys, "argv", ["train", *argv]):
            exec(compile(source, str(path), "exec"), scope)
        args = scope["args"]
        if args.resume:
            explicit = scope["explicit_options"](scope["parser"], argv)
            scope["merge_resume"](args, prior, explicit)
            scope["validate_schedule"](1 if args.actor_updates is None else args.actor_updates)
        return scope

    def test_resume_defaults_overrides_and_effective_args(self):
        defaults = dict(v4_idle_posture=False, idle_arm_rest_weight=.25, idle_waist_zero_weight=.15,
                        idle_stop_pose_weight=.35, idle_arm_quad_weight=.8, stage3_wm_batches=None)
        expected = dict(v4_idle_posture=True, idle_arm_rest_weight=.3, idle_waist_zero_weight=.2,
                        idle_stop_pose_weight=.45, idle_arm_quad_weight=1., stage3_wm_batches=6)
        resume = ["--resume", "last.pt"]
        for argv, prior, want in (([], None, defaults), (resume, {}, defaults), (resume, expected, expected)):
            args = self.resolve(argv, prior)["args"]
            self.assertEqual({key: getattr(args, key) for key in want}, want)
        argv = resume + ["--v4_idle_posture", "--idle_arm_rest_weight=.3", "--idle_waist_zero_weight", ".2",
                         "--idle_stop_pose_weight=.45", "--idle_arm_quad_weight=1", "--stage3_wm_batches", "6"]
        prior = dict(defaults, actor_updates=2, stage3_wm_batches=4, carry_nconmax=512)
        scope = self.resolve(argv, prior)
        args = scope["args"]
        self.assertEqual((args.actor_updates, args.carry_nconmax), (2, 512))
        self.assertEqual({key: getattr(args, key) for key in expected}, expected)
        with tempfile.TemporaryDirectory() as directory:
            args.log_dir = directory
            scope["write_effective_args"](args, prior, scope["explicit_options"](scope["parser"], argv))
            rows = json.loads((Path(directory) / "effective_args_diff.json").read_text())
            self.assertEqual({r["key"]: r["final"] for r in rows if r["source"] == "cli" and r["key"] in expected},
                             expected)

    def test_invalid_fresh_and_resumed_settings(self):
        for key, value in (("stage3_wm_batches", 0), ("stage3_wm_batches", -2), ("stage3_wm_batches", 3),
                           ("idle_arm_rest_weight", -.1), ("idle_arm_rest_weight", .71),
                           ("idle_waist_zero_weight", math.inf), ("idle_stop_pose_weight", math.nan),
                           ("idle_stop_pose_weight", .46)):
            arg = f"--{key}={value}"
            for argv, prior in ((["--actor_updates=2", arg], None),
                                (["--resume=last.pt", arg], dict(actor_updates=2)),
                                (["--resume=last.pt"], {"actor_updates": 2, key: value})):
                with self.subTest(argv=argv, prior=prior), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        self.resolve(argv, prior)


class IdlePosture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = task_robot("g1", "box_carry")
        cls.kin = Kinematics(cls.robot, "cpu")
        cls.default = torch.tensor(cls.robot.default_joint_pos_list())
        cls.motion = cls.load_motion("05_zero_stand", with_commands=False)
        cls.mdp = MDP(cls.kin, cls.motion, cls.default, 33)
        cls.task = CarryStudentTask(cls.mdp, cls.robot.joint_names)

    @classmethod
    def load_motion(cls, stage, with_commands):
        # The moving prefix outnumbers the hold. Including it would change every median.
        n = 2 * HOLD_FRAMES + 1
        q = cls.default.repeat(n, 1)
        q[:-HOLD_FRAMES, 15:] = -.3
        q[-HOLD_FRAMES:, 15:] += torch.linspace(.01, .14, 14)
        q[-1, 15:] = .5
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.csv").write_text("stage,clip_npz,output_frames,split,has_box\n"
                                               f"{stage},C_test.npz,{n},train,false\n")
            np.savez(root / "C_test.npz", fps=50., root_pos=np.tile([0., 0., .8], (n, 1)),
                     root_quat=np.tile([0., 0., 0., 1.], (n, 1)), dof_pos=q.numpy())
            return CarryMotionLib(root, cls.kin, "cpu", cls.robot.joint_names, with_commands=with_commands)

    def test_rest_targets(self):
        rest = self.motion.empty_arm_rest_q
        self.assertIsNone(self.motion.commands)
        self.assertEqual(rest.shape, (14,))
        self.assertFalse(rest.requires_grad)
        self.assertTrue(torch.equal(rest, self.task.arm_rest_q))
        names = [self.robot.joint_names[i] for i in self.task.arms]
        sample = self.motion.q[-2, self.task.arms]
        for suffix in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                       "wrist_pitch", "wrist_roll", "wrist_yaw"):
            left, right = [names.index(f"{side}_{suffix}_joint") for side in ("left", "right")]
            sign = 1 if suffix in ("shoulder_pitch", "elbow", "wrist_pitch") else -1
            self.assertEqual(rest[left], .5 * (sample[left] + sign * sample[right]))
            self.assertEqual(rest[right], sign * rest[left])
        motion = self.load_motion("04_locomotion", with_commands=True)
        self.assertIsNone(motion.empty_arm_rest_q)
        task = CarryStudentTask(MDP(self.kin, motion, self.default, 33), self.robot.joint_names)
        self.assertTrue(torch.equal(task.arm_rest_q, self.default[task.arms]))

    def inputs(self, modes, *, speed=0., grad=False):
        n = len(modes)
        f = torch.full((n,), self.motion.num_frames - 3)
        state = list(self.motion.ref_state(f))
        q = state[4]
        q[:, self.task.arms] = self.task.arm_rest_q
        q[1:, self.task.arms] += .6
        q[1:, self.robot.joint_names.index("waist_pitch_joint")] = math.radians(25)
        q.requires_grad_(grad)
        state[2][:, 0] = speed
        a = torch.zeros_like(q)
        _, terms = self.mdp.reward(state, f, a, a, terms=True, kinematic_terms=True)
        self.assertIs(terms["q"], q)
        self.assertEqual(self.robot.tracked_bodies[self.mdp.torso_idx], "torso_link")
        # Isolate the student objective from teacher tracking and joint-limit costs.
        for key in ("track", "body_style", "box_track", "joint_limit"):
            terms[key] = torch.zeros(n)
        cmd = torch.zeros(n, 10)
        cmd[torch.arange(n), 3 + torch.tensor(modes)] = 1.
        cmd[:, 7] = .8
        scene = self.motion.scene(f)
        scene[:, 0] = torch.tensor(modes) != CommandMode.FREE_MOVE
        scene[:, 1:4] = .12
        return tuple(state), scene, cmd, torch.ones(n, 4), terms, 0.

    def test_free_and_stop(self):
        args = self.inputs([CommandMode.FREE_MOVE] * 2)
        upright, hunched = self.task.reward(*args, blend=1., v4_idle_posture=True)
        self.assertGreater(upright - hunched, .15 * CONTROL_DT)
        good, bad = self.task.reward(*args, zero_cmd_cont_stab_weight=1., v4_idle_posture=True)
        self.assertGreater(good, bad)
        self.assertLess(bad, 0.)

    def test_torso_alone_cannot_reduce_stop_cost(self):
        for speed in (0., .09, .4):
            args = self.inputs([CommandMode.FREE_MOVE] * 2, speed=speed)
            state, _, _, _, terms, _ = args
            # Keep q and pelvis identical, varying only the torso rotation supplied by FK.
            state[4][1] = state[4][0]
            self.assertTrue(torch.equal(state[1][0], state[1][1]))
            self.assertLess(terms["torso_R"][1, 2, 2], terms["torso_R"][0, 2, 2])
            costs = self.task.reward(*args, zero_cmd_cont_stab_weight=1., v4_idle_posture=True)
            self.assertLess(costs[1], costs[0])
            expected = (.35 * .15 * (terms["torso_R"][1, 2, 2].square() - 1.)
                        * torch.sigmoid(torch.tensor((1. - .85) / .03)) * CONTROL_DT)
            torch.testing.assert_close(costs[1] - costs[0], expected, atol=3e-9, rtol=0.)

    def test_high_error_arm_pull_and_stop_mask(self):
        args = self.inputs([CommandMode.FREE_MOVE] * 3 + [CommandMode.CARRY_MOVE,
                            CommandMode.APPROACH_LIFT, CommandMode.LOWER_PLACE])
        state, _, cmd, _, _, _ = args
        q, arms = state[4], self.task.arms
        q[:, arms] = self.task.arm_rest_q + 1.25
        q.requires_grad_()
        cmd[2, 0] = .5
        opts = dict(v4_idle_posture=True, zero_cmd_cont_stab_weight=1.,
                    stop_active=torch.tensor([False, True, False, True, False, False]))
        reward = self.task.reward(*args, **opts, idle_arm_quad_weight=.8)
        no_quad = self.task.reward(*args, **opts, idle_arm_quad_weight=0.)
        self.assertTrue(torch.equal(reward[2:], no_quad[2:]))
        gate = torch.sigmoid((state[1][:2, 2, 2] - .85) / .03)
        torch.testing.assert_close(reward[:2] - no_quad[:2], -.8 * 1.25**2 * gate * CONTROL_DT)
        for value, minimum in ((reward, .3), (no_quad, .001)):
            dq, = torch.autograd.grad(value.sum(), q)
            pull = dq[:2, arms]
            self.assertTrue((pull.norm(dim=-1) > minimum * CONTROL_DT).all())
            self.assertTrue(((pull * (self.task.arm_rest_q - q[:2, arms])).sum(-1) > 0.).all())

    def test_loaded_stop_and_manipulation_pitch(self):
        args = self.inputs([CommandMode.CARRY_MOVE, CommandMode.CARRY_MOVE, CommandMode.APPROACH_LIFT,
                            CommandMode.LOWER_PLACE], speed=.09)
        for pitch in (0., .35):
            args[2][:, 8] = pitch
            options = dict(blend=1., zero_cmd_cont_stab_weight=1.)
            legacy = self.task.reward(*args, **options)
            self.assertTrue(torch.equal(legacy, self.task.reward(*args, **options, v4_idle_posture=True)))

    def test_fk_gradients_and_full_graph(self):
        args = self.inputs([CommandMode.FREE_MOVE] * 2, grad=True)
        q, torso = args[0][4], args[4]["torso_R"]
        options = dict(blend=1., zero_cmd_cont_stab_weight=1., v4_idle_posture=True)
        reward = self.task.reward(*args, **options)
        compiled = torch.compile(self.task.reward, backend="eager", fullgraph=True)
        self.assertTrue(torch.equal(reward, compiled(*args, **options)))
        dq, dR = torch.autograd.grad(reward.sum(), (q, torso), retain_graph=True)
        via_fk, = torch.autograd.grad(torso, q, grad_outputs=dR)
        for gradient in (dq[:, self.task.arms], dq[:, self.task.waist], dR, via_fk[:, self.task.waist]):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum(), 0.)

    def legacy_sample(self):
        args = self.inputs([CommandMode.FREE_MOVE] * 2 + [CommandMode.CARRY_MOVE] * 2, speed=.09)
        state, _, cmd, _, terms, _ = args
        state[3][:, 2] = .03
        state[5][:] = .2
        terms["body_v"][:, self.task.feet, 0] = .035
        cmd[:, 8] = .1
        vel = state[2][:, :2].square().sum(-1)
        yaw = state[3][:, 2].square()
        feet = terms["body_v"][:, self.task.feet, :2].square().sum(-1)
        joints = state[5].square().mean(-1)
        drift = torch.arange(4) * .00001
        stop_args = vel, yaw, feet, joints, torch.ones(4), cmd[:, 5].bool(), drift, drift
        opts = dict(blend=.65, zero_cmd_cont_stab_weight=1.5, dwell_drift=(drift, drift))
        return args, stop_args, opts

    def test_bitwise_legacy_outputs(self):
        args, stop_args, opts = self.legacy_sample()
        # Float32 CPU outputs from the pre-Wave-1 functions on the mixed batch above.
        stop = torch.tensor([-.5614573955535889, -.5614990592002869, -.5166565179824829, -.516657829284668])
        reward = torch.tensor([.01514451950788498, .015143278986215591, .020510926842689514, .02051088772714138])
        self.assertTrue(torch.equal(stop_stability(*stop_args), stop))
        self.assertTrue(torch.equal(stop_stability(*stop_args, empty_pose_score=torch.zeros(4)), stop))
        self.assertTrue(torch.equal(self.task.reward(*args, **opts), reward))
        disabled = self.task.reward(*args, **opts, v4_idle_posture=False, idle_arm_rest_weight=.5,
                                    idle_waist_zero_weight=.3, idle_stop_pose_weight=.45)
        self.assertTrue(torch.equal(disabled, reward))


if __name__ == "__main__":
    unittest.main()
