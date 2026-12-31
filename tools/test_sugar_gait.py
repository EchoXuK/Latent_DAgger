"""Joint16 reward, gradient and collection contracts. Run with PYTHONPATH=src."""
import copy
import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import torch

from blinkmimic.alternating import cmd_domain_exit
from blinkmimic.box_carry import CARRY_LEG_BODIES, STAGES, ZERO_STAND_STAGE, task_robot
from blinkmimic.carry_gate import CarryGateProbe
from blinkmimic.carry_reset import capped_softmax, sole_collision_spheres
from blinkmimic.carry_task import CarryStudentTask
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, RewardCfg, flatten_state, gait_terms, movement_gate
from blinkmimic.motion import CONTROL_DT
from blinkmimic.networks import WorldModel
from blinkmimic.objective import actor_objective_varlen
from blinkmimic.rotations import axis_angle_to_mat, rot_angle_sq
from blinkmimic.tri_training import TriLatentUpdates

if __package__:
    from .test_tri_latent import _loaded05_fixture, load_entrypoint_functions
else:
    from test_tri_latent import _loaded05_fixture, load_entrypoint_functions


class Gait(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = task_robot("g1", "box_carry")
        cls.kin = Kinematics(cls.robot, "cpu")
        cls.spheres = sole_collision_spheres(mujoco.MjModel.from_xml_path(str(cls.robot.mjcf_path)), cls.kin)

    def setUp(self):
        robot, kin = self.robot, self.kin
        self.f = f = torch.arange(6)
        self.scene = scene = torch.zeros(6, 10)
        scene[:, 0] = torch.tensor([1, 1, 1, 0, 1, 0])
        scene[:, 1:4] = .12
        p = torch.tensor([[0., 0., .80]]).repeat(6, 1)
        R = torch.eye(3).repeat(6, 1, 1)
        v = torch.zeros_like(p)
        q = torch.tensor(robot.default_joint_pos_list()).repeat(6, 1)
        self.a = a = torch.zeros_like(q)
        box = p + torch.tensor([.25, 0., .04])
        box_R = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]).repeat(6, 1, 1)
        self.state = p, R, v, v, q, a, box, box_R, v, v
        bp, bR, bv, bw = kin.forward(*self.state[:6])
        self.motion = m = SimpleNamespace(
            object_state=True, root_p=p, root_R=R, root_v=v.clone(), root_w=v.clone(),
            body_p=bp, body_R=bR, body_v=bv, body_w=bw, box_pos=box, box_rot=box_R,
            box_state=lambda i: (box[i], box_R[i], v[i], v[i]), scene=lambda i: scene[i], scenes=scene,
            stages=(*STAGES[:4], ZERO_STAND_STAGE, ZERO_STAND_STAGE), clip_id=f, clip_start=f,
            clip_stage=torch.tensor([0, 1, 2, 3, 4, 4]), is_recovery_stage=f < 0,
            ref_contact=torch.ones(6, 2), ref_foot_offset=torch.zeros(6, 2))
        self.cfg = RewardCfg(sugar_gait=True, w_foot_pos=.5, w_box_ori=1.2, w_action_rate=-.05)
        self.knee = robot.joint_names.index("left_knee_joint")
        self.pitch = robot.joint_names.index("left_ankle_pitch_joint")
        self.mdp = MDP(kin, m, q[0], 33, cfg=self.cfg)
        self.task = CarryStudentTask(self.mdp, robot.joint_names)
        self.mdp.feet = torch.tensor(self.task.feet)
        self.mdp.set_sole_spheres(*self.spheres)
        self.cmd = torch.zeros(6, 10)
        self.cmd[f, torch.tensor([4, 5, 6, 3, 5, 3])] = 1.
        self.cmd[:, 7] = .80
        self.cmd[:, 9] = .04

    def score(self, state=None, **kwargs):
        return self.mdp.reward(state or self.state, self.f, self.a, self.a, terms=True, **kwargs)

    def test_caps_and_reset_sampling(self):
        cap = self.task.track_cap(self.f)
        torch.testing.assert_close(cap, torch.tensor([.174, .174, .174, .110, .174, .110]))
        self.assertTrue(torch.equal(cap, self.mdp.step_reward_limit(self.f)))
        self.assertEqual(movement_gate(torch.zeros(2), torch.tensor(0.)).item(), 0.)
        reward, terms = self.score(w_contact=.6, foot_contacts=torch.ones(6, 2), kinematic_terms=True)
        for name in ("gait_slip", "gait_clear", "gait_phase"):
            self.assertFalse(terms[name].any())
        torch.testing.assert_close(reward, cap)
        g_max = cap / (1 - .99)
        logits = -25. * (.9 * reward / (1 - .99)) / g_max
        torch.testing.assert_close(capped_softmax(logits, .25), torch.full_like(cap, 1 / 6))
        # The legacy blend fallback uses only the available positive foot bonus.
        self.cmd[:, 3:7] = 0.
        self.cmd[self.f, 3 + 2 * self.scene[:, 0].long()] = 1.
        inputs = self.state, self.scene, self.cmd, torch.ones(6, 4), terms, .6
        fallback = .04 + .4 * (cap - .04) + self.scene[:, 0] * CONTROL_DT
        torch.testing.assert_close(self.task.reward(*inputs, 1.), fallback)
        torch.testing.assert_close(self.task.reward(*inputs, 1., track_cap=cap), cap)
        torch.testing.assert_close(self.task.reward(*inputs, .15, track_cap=cap), torch.lerp(fallback, cap, .15))

    def test_tracking_dead_zone_and_calibration(self):
        m = self.motion
        leg = self.task.feet[0]
        m.ref_foot_offset[:, 0] = .03
        m.body_p[:, leg, 2] -= torch.tensor([.045, -.02, .075, -.03, .045, -.03])
        _, terms = self.score()
        expected = torch.tensor([0., .02, .02, 0., .045, 0.]).square() / m.body_p.shape[1]
        torch.testing.assert_close(terms["e_body_pos"], expected, atol=1e-8, rtol=1e-5)
        self.assertAlmostEqual(terms["e_key_body_pos"][0].item(), .045**2)
        m.body_p[0, self.task.palms[0], 2] -= .045
        self.assertGreater(self.score()[1]["e_body_pos"][0], 0.)

    def test_calibrated_ankle_and_swing_orientation(self):
        m, leg = self.motion, self.task.feet[0]
        contacts = torch.tensor([[0., 1.]]).expand(6, 2)
        train = dict(w_contact=.6, foot_contacts=contacts)
        _, baseline = self.score(**train)
        m.ref_foot_offset[:, 0] = .030
        m.body_p[:, leg, 2] -= .030
        _, lifted = self.score(**train)
        # In 04 the calibrated 6 cm lift must be free in both e_body_pos and the separate foot bonus.
        torch.testing.assert_close(lifted["track"][3], baseline["track"][3], atol=0., rtol=0.)
        self.assertFalse(lifted["e_body_pos"][:4].any())
        self.assertTrue((lifted["e_body_pos"][4:] > 0).all())
        _, stopped = self.score(**train, stop_active=self.f >= 0)
        self.assertLess(stopped["track"][3], lifted["track"][3])
        self.assertEqual(stopped["track"][3], self.score()[1]["track"][3])

        angles = torch.tensor([.2, .2, .2, .35, .2, .2])
        m.body_R[:, leg] = m.body_R[:, leg] @ axis_angle_to_mat(torch.tensor([0., 1., 0.]), angles)
        raw = rot_angle_sq(m.body_R, self.kin.forward(*self.state[:6])[1])
        for kw in ({}, dict(w_contact=0., foot_contacts=contacts), dict(w_contact=.6, foot_contacts=torch.ones_like(contacts)),
                   dict(**train, stop_active=self.f >= 0)):
            self.assertTrue(torch.equal(self.score(**kw)[1]["e_body_ori"], raw.mean(-1)))
        expected = raw.clone()
        expected[:4, leg] = torch.relu(angles[:4] - .25).square()
        torch.testing.assert_close(self.score(**train)[1]["e_body_ori"], expected.mean(-1), atol=1e-7, rtol=1e-5)

    def test_local_global_and_cached_termination(self):
        m, mdp = self.motion, self.mdp
        tracked = [mdp.kin.body_names[i] for i in mdp.kin.tracked_idx]
        for name in (*CARRY_LEG_BODIES, "torso_link", "left_palm_link"):
            for axis in (0, 1, 2):
                bp = m.body_p.clone()
                m.body_p[:, tracked.index(name), axis] += .60
                expected = torch.ones(6, dtype=torch.bool)
                if name in CARRY_LEG_BODIES and axis != 2:
                    expected[[1, 3]] = False
                if name == "left_palm_link":
                    expected[3] = False
                _, terms = self.score()
                for cached in (terms, None):
                    self.assertTrue(torch.equal(mdp.termination(self.state, self.f, terms=cached), expected))
                    self.assertTrue(torch.equal(mdp.soft_termination(self.state, self.f, terms=cached) > .5, expected))
                for soft in (True, False):
                    self.assertTrue(torch.equal(self.task.local_termination(self.state, self.f, soft=soft) > .5, expected))
                m.body_p = bp

    def test_gates_signs_and_gradients(self):
        stage = self.motion.clip_stage
        p = torch.full((6, 2), .25, requires_grad=True)
        v = torch.zeros(6, 2, 2)
        v[:, 0, 0] = .22
        v.requires_grad_()
        z = torch.full((6, 2), .030)
        z[2] = .055
        z.requires_grad_()
        inputs = self.cfg, z, v, p, self.motion.ref_contact, stage, .6
        slip, clear, phase = gait_terms(*inputs)
        torch.testing.assert_close(slip, torch.full_like(slip, .6 * .25**2 * (math.exp(-1) - 1) / 2))
        self.assertEqual((clear < 0).tolist(), [True, True, False, False, False, False])
        self.assertEqual((phase < 0).tolist(), [False, False, False, True, False, False])
        self.assertAlmostEqual(phase[3].item(), -.6 * .75**2)
        stop = gait_terms(*inputs, stop_active=stage >= 0)
        torch.testing.assert_close(stop[0], slip)
        self.assertFalse(stop[1].any() or stop[2].any())
        dv, dp = torch.autograd.grad(slip.sum(), (v, p), allow_unused=True, retain_graph=True)
        self.assertIsNone(dp)
        self.assertTrue((dv[:, 0, 0] < 0).all() and dv.isfinite().all())
        dz, dv, dp = torch.autograd.grad(clear.sum(), (z, v, p), allow_unused=True)
        self.assertIsNone(dp)
        self.assertIsNone(dv)
        self.assertTrue(dz[0, 0] > 0 and not dz[2:].any() and dz.isfinite().all())
        self.assertTrue((torch.autograd.grad(phase.sum(), p)[0][3] > 0).all())
        self.assertAlmostEqual(movement_gate(torch.zeros(2), torch.tensor(-.48)).item(), .95021293, places=6)
        self.assertAlmostEqual(movement_gate(torch.tensor([.08, 0.]), torch.tensor(0.)).item(), .71766877, places=6)

    def left_foot_fk(self, pitch, ankle_z):
        p, R, v, w, q, qd = (x[:1].clone() for x in self.state[:6])
        hip = self.robot.joint_names.index("left_hip_pitch_joint")
        q[:, self.pitch] = pitch - q[:, hip] - q[:, self.knee]
        q.requires_grad_()
        bp, bR, bv, _ = self.kin.forward(p, R, v, w, q, qd)
        # Set the base height once, keeping the full physical joint Jacobian.
        bp = bp.clone()
        bp[..., 2] += ankle_z - bp[0, self.task.feet[0], 2].detach()
        return q, bp, bR, bv

    def test_sole_geometry_and_fallback(self):
        mdp = self.mdp
        offsets, radii = self.spheres
        for bad in ((offsets[:, :3], radii), (offsets, radii[:, :3])):
            with self.assertRaises(ValueError):
                mdp.set_sole_spheres(*bad)
        bp = self.motion.body_p.clone()
        bp[..., 2] = .092
        level = torch.eye(3).expand_as(self.motion.body_R)
        expected = torch.full((6, 2), .057)
        torch.testing.assert_close(mdp.foot_sole_z(bp, level), expected)
        unbound = MDP(self.kin, self.motion, self.state[4][0], 33, cfg=self.cfg)
        unbound.feet = mdp.feet
        torch.testing.assert_close(unbound.foot_sole_z(bp, level), expected)
        # A tiny roll in either direction must leave finite, continuous gradients at level.
        angles = torch.tensor([-1e-6, 0., 1e-6], requires_grad=True)
        rotations = axis_angle_to_mat(torch.tensor([1., 0., 0.]), angles)[:, None].expand_as(level[:3])
        heights = mdp.foot_sole_z(bp[:3], rotations)
        grad, = torch.autograd.grad(heights.sum(), angles)
        self.assertTrue(grad.isfinite().all() and grad.abs().max() < 1e-5)

    def test_forefoot_droop_penalized(self):
        q, bp, bR, bv = self.left_foot_fk(math.pi / 6, .092)
        z = self.mdp.foot_sole_z(bp, bR)
        self.assertGreater(bp[0, self.task.feet[0], 2], .09)
        self.assertLess(z[0, 0], .015)
        self.assertAlmostEqual(z[0, 0].item(), .00309868, places=5)
        contacts = torch.tensor([[0., 1.]])
        _, clear, _ = gait_terms(self.cfg, z, bv[:, self.task.feet, :2], contacts, contacts, self.f[1:2], .6)
        self.assertLess(clear[0], -.30)
        grad, = torch.autograd.grad(clear.sum(), q)
        self.assertTrue(grad.isfinite().all() and grad[0, self.pitch] < 0.)

    def test_slow_walk_nonzero_clearance_penalty(self):
        q, bp, bR, bv = self.left_foot_fk(0., .040)
        left = self.mdp.foot_sole_z(bp, bR)[:, :1]
        z = torch.cat((left, torch.zeros_like(left)), -1)
        v = bv[:, self.task.feet, :2]
        self.assertFalse(v.any())
        contacts = torch.tensor([[.1, 1.]])
        _, clear, _ = gait_terms(self.cfg, z, v, contacts, torch.ones_like(contacts), self.f[1:2], .6)
        score = movement_gate(torch.tensor([[.1, 0.]]), torch.zeros(1)) * clear
        self.assertAlmostEqual(score.item(), -.33938624, places=5)
        grad, = torch.autograd.grad(score.sum(), (q,))
        self.assertTrue(grad.isfinite().all() and grad[0, self.knee].abs() > 0.)

    def test_stage04_high_kick_and_palm_tolerance(self):
        z = torch.tensor([[.01, 0.], [.08, 0.], [.35, 0.]], requires_grad=True)
        contacts = torch.tensor([[0., 1.]]).expand_as(z)
        stage = torch.full((3,), 3)
        args = self.cfg, z, torch.zeros(3, 2, 2), contacts, contacts
        slip, clear, phase = gait_terms(*args, stage, .6)
        self.assertFalse(slip.any() or phase.any())
        self.assertTrue(clear[0] < 0 and clear[1] == 0 and clear[2] < 0)
        grad, = torch.autograd.grad(clear.sum(), z)
        self.assertTrue(grad[0, 0] > 0 and grad[1, 0] == 0 and grad[2, 0] < 0)
        reference = torch.tensor([[.01, 0.], [.08, 0.], [.33, 0.]])
        allowed = gait_terms(*args, stage, .6, ref_sole_z=reference)[1]
        self.assertTrue(allowed[0] < 0 and allowed[2] == 0)
        reference[2, 0] = .30
        self.assertLess(gait_terms(*args, stage, .6, ref_sole_z=reference)[1][2], 0.)
        self.assertEqual(gait_terms(*args, stage - 2, .6)[1][2], 0.)
        for palm in self.task.palms:
            for error, failed in ((.65, False), (.76, True)):
                self.motion.body_p[[1, 3], palm, 0] += torch.tensor([.55, error])
                self.check_termination([False, True, False, failed, False, False])
                self.motion.body_p[[1, 3], palm, 0] -= torch.tensor([.55, error])

    def check_termination(self, expected):
        mdp = self.mdp
        for terms in (None, self.score()[1]):
            self.assertEqual(mdp.termination(self.state, self.f, terms=terms).tolist(), expected)
            self.assertEqual((mdp.soft_termination(self.state, self.f, terms=terms) > .5).tolist(), expected)
        for soft in (False, True):
            self.assertEqual((self.task.local_termination(self.state, self.f, soft=soft) > .5).tolist(), expected)

    def test_lift_termination_and_eval_switch(self):
        leg = self.task.feet[0]
        self.motion.body_p[:, leg, 2] -= .54
        self.check_termination([True, False, True, False, True, True])
        self.mdp.cfg = RewardCfg()
        self.mdp.feet = []
        for enabled in (False, True, False):
            self.mdp.sugar_termination = enabled
            self.check_termination([True, not enabled, True, not enabled, True, True])
            if not enabled:
                baseline = self.score()[0]
            else:
                self.assertTrue(torch.equal(baseline, self.score()[0]))
        self.mdp.sugar_termination = True
        self.motion.body_p[:, leg, 2] -= .04
        self.check_termination([True] * 6)
        self.motion.body_p[:, leg, 2] += 1.12
        self.check_termination([True] * 6)

    def test_offline_entrypoints_switch_per_checkpoint(self):
        # Stop at the first simulator-dependent call, after each entrypoint selects its MDP rules.
        class Selected(Exception):
            pass

        self.mdp.cfg = RewardCfg()
        sensor = SimpleNamespace(contacts=Mock())
        evaluate = load_entrypoint_functions(
            "evaluate", ("evaluate",), torch=torch, TrackingSim=object, mdp=self.mdp, motion=self.motion,
            networks=SimpleNamespace(), camera=sensor, robot=self.robot, CarryStudentTask=Mock(side_effect=Selected)
        )["evaluate"]
        for args in ({"sugar_gait": True}, {}, {"sugar_gait": False}):
            with self.assertRaises(Selected):
                evaluate(None, dict(args=dict(args, hist=10, goal_frames=10)))
            self.assertEqual(self.mdp.sugar_termination, args.get("sugar_gait", False))
            self.assertFalse(self.mdp.cfg.sugar_gait)
        if __package__:
            from .full_library_rollout import rollout
        else:
            from full_library_rollout import rollout
        options = dict(teacher=dict(amp="none", sugar_gait=True), student=dict(amp="none"))
        env = SimpleNamespace(motion=self.motion, N=6, reset_eval_disturbances=Mock(side_effect=Selected))
        with patch.dict(rollout.__globals__, DEV="cpu", networks=SimpleNamespace()):
            for label in ("student", "teacher", "corrected"):
                with self.assertRaises(Selected):
                    rollout(None, label, env, None, self.task, options, dict.fromkeys(options))
                self.assertEqual(self.mdp.sugar_termination, label == "teacher")
                self.assertFalse(self.mdp.cfg.sugar_gait)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA Graph capture requires CUDA")
    def test_cuda_graph_reward_and_termination(self):
        def on_device(source):
            return {k: v.cuda() if torch.is_tensor(v) else v for k, v in vars(source).items()}

        kin = copy.copy(self.kin)
        vars(kin).update(on_device(self.kin))
        m = SimpleNamespace(**on_device(self.motion))
        scene = self.scene.cuda()
        state = tuple(x.cuda() for x in self.state)
        m.scene = lambda i: scene[i]
        m.box_state = lambda i: tuple(x[i] for x in state[6:])
        mdp = MDP(kin, m, state[4][0], 33, cfg=self.cfg)
        mdp.feet = self.mdp.feet.cuda()
        mdp.set_sole_spheres(*self.spheres)
        f, a = self.f.cuda(), self.a.cuda()
        contacts = torch.ones(6, 2, device="cuda")
        m.root_v[:, 0] = .1
        m.ref_contact[3, 0] = 0.
        state[0][:, 2] -= m.body_p[:, self.task.feet[0], 2] - .04

        def step():
            r, terms = mdp.reward(state, f, a, a, terms=True, w_contact=.6, foot_contacts=contacts,
                                  kinematic_terms=True, stop_active=f == 2)
            return r, terms["gait_clear"], mdp.termination(state, f, terms=terms), mdp.soft_termination(state, f)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = step()
        for support in (1., .1, 0.):
            contacts[:, 0] = support
            graph.replay()
            torch.testing.assert_close(actual, step())
        self.assertLess(actual[1][3], 0.)

    def test_real_and_imagined_scores(self):
        m = self.motion
        m.root_v[:, 0] = .18
        m.ref_contact[3, 1] = 0.
        self.cmd[:, 0] = .18
        p = self.state[0].clone()
        p[:, 2] -= self.motion.body_p[:, self.task.feet[0], 2] - .06
        state = (p, self.state[1], m.root_v, *self.state[3:])
        contacts = torch.tensor([[True, False, True, True]]).repeat(6, 1)
        camera = Mock()
        camera.contacts.return_value = contacts
        args = SimpleNamespace(sugar_gait=True, contact_reward=.6, teacher_hold_scale=0.,
                               approach_tilt_mode="fixed", approach_tilt_margin=.25)
        scope = load_entrypoint_functions(
            "train", ("_teacher_real_score", "_reward_term", "_student_score", "_p2_real_score",
                      "_causal_alternating_reward"), args=args, camera=camera, torch=torch, mdp=self.mdp,
            MDP=MDP, OBJECT_STATE=True, student_task=self.task, motion=m, cmd_domain_exit=cmd_domain_exit)
        inputs = state, self.f, self.a, self.a
        real, _, terms = scope["_teacher_real_score"](*inputs)
        camera.contacts.assert_called_once_with()
        self.assertIs(terms["contacts"], contacts)
        imagined = scope["_reward_term"](*inputs, foot_contacts=contacts[:, :2].float())[0]
        torch.testing.assert_close(imagined, real)
        # Isolate the penalty from the branch-dependent blending of the relaxed tracking terms.
        _, shared = self.score(state, w_contact=.6, foot_contacts=contacts[:, :2].float(), kinematic_terms=True)
        move = movement_gate(m.root_v[:, :2], m.root_w[:, 2])
        delta = (shared["gait_slip"] + shared["gait_phase"] + move * shared["gait_clear"]) * CONTROL_DT
        torch.testing.assert_close(real, shared["track"] + shared["box_track"] + delta)
        self.assertTrue((delta < 0).all())
        self.assertLess(shared["gait_clear"][3], 0.)
        no_gait = dict(shared, gait_slip=0., gait_clear=0., gait_phase=0.)

        def student_base():
            return self.task.reward(state, self.scene, self.cmd, contacts.float(), no_gait, .6, .15,
                                    track_cap=self.task.track_cap(self.f))

        reward = torch.compile(scope["_causal_alternating_reward"], backend="eager", fullgraph=True)
        for student in (False, True):
            use = torch.full((6,), student)
            extra = use, torch.tensor(.15), False
            collected = scope["_p2_real_score"](*inputs, self.cmd, contacts, *extra)[0]
            predicted = reward(*inputs, self.cmd, contacts.float(), *extra)[0]
            torch.testing.assert_close(collected, predicted)
            if student:
                torch.testing.assert_close(collected - student_base(), delta)
            else:
                torch.testing.assert_close(collected, real)
        self.cmd[:, 0] = 0.
        changed = scope["_p2_real_score"](*inputs, self.cmd, contacts, *extra)[0]
        torch.testing.assert_close(changed - student_base(), (shared["gait_slip"] + shared["gait_phase"]) * CONTROL_DT)
        self.assertTrue(((changed - student_base())[:4] > delta[:4]).all())

    def test_32_step_clearance_through_fk(self):
        # A controlled joint increment isolates the FK path from other WM and tracking gradients.
        length = 32
        f = self.f[1].expand(length)
        state = [s[f] for s in self.state]
        state[0][:, 2] += .06 - self.motion.body_p[1, self.task.feet[0], 2]
        state[2][:, 0] = .25
        increments = torch.zeros_like(state[4], requires_grad=True)
        state[4] = state[4] + increments.cumsum(0)
        contacts = torch.tensor([[0., 1.]]).expand(length, 2)
        _, terms = self.mdp.reward(state, f, increments, self.a[f], terms=True, kinematic_terms=True,
                                   w_contact=.6, foot_contacts=contacts)
        r = terms["gait_clear"][:, None] * CONTROL_DT
        mask = torch.arange(length)[:, None] < 27
        objective, _, _ = actor_objective_varlen(r, torch.zeros_like(r), None, .99, mask)
        grad, = torch.autograd.grad(objective.sum(), increments)
        self.assertTrue(grad.isfinite().all())
        self.assertTrue(grad[0, self.knee].abs() > grad[26, self.knee].abs() > 0.)
        self.assertFalse(grad[27:].any())

    def test_direct_contacts_without_wrist_rewards(self):
        tri = object.__new__(TriLatentUpdates)
        tri.teacher_foot_contact, tri.teacher_wrist_contact = True, False
        tri.policy = SimpleNamespace(command=lambda x, _: x)
        logits = torch.randn(6, 16, requires_grad=True)
        tri.world = SimpleNamespace(joint_contact_modes=True, step_depth=lambda *a: self.a)
        tri.world.contact_probabilities = lambda x: WorldModel.contact_probabilities(tri.world, x)
        tri.step_carry_dynamics = lambda *a: (self.state, logits)
        result = tri._direct_step(self.state, self.a, self.a, self.a, self.a, None, self.scene, None)
        contacts, wrists = tri.world.contact_probabilities(logits)
        torch.testing.assert_close(result[4], wrists)
        torch.testing.assert_close(result[5], contacts[:, :2])
        self.assertTrue(torch.autograd.grad(result[5].sum(), logits)[0].abs().sum() > 0)

    def test_version_defaults(self):
        resolve = load_entrypoint_functions("train", ("resolve_sugar_gait",), math=math)["resolve_sugar_gait"]
        for joint, resume, prior, default in ((True, False, {}, True), (False, False, {}, False),
                                               (True, True, {}, False), (True, True, {"sugar_gait": True}, True)):
            args = SimpleNamespace(sugar_gait=None, wm_joint_contact_modes=joint, tri_variant="direct_body_p2",
                                   contact_reward=.6, resume=resume)
            resolve(args, prior)
            self.assertEqual(args.sugar_gait, default)


class TeacherSnapshots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helpers = load_entrypoint_functions(
            "train", ("teacher_probe_due", "teacher_probe_view", "teacher_monitor_step",
                      "teacher_monitor_metrics", "teacher_improved", "_link_checkpoint", "_save_atomic"),
            torch=torch, math=math, copy=copy, os=os)

    def test_full_probe_schedule_and_view(self):
        due = self.helpers["teacher_probe_due"]
        explicit = {400, 1500, 2500, 3500, 8000}
        self.assertEqual([it for it in range(1, 8001) if due(it, explicit, "admitted")],
                         [400, 1500, 2500, 3500, *range(4000, 8001, 500)])
        for gate in ("warmup", "halted"):
            self.assertFalse(due(8000, explicit, gate))
        motion = SimpleNamespace(commands=None, recovery_complete=torch.zeros(3, dtype=torch.bool))
        original = SimpleNamespace(motion=motion)
        commands = Mock()
        view, head = self.helpers["teacher_probe_view"](motion, original, commands)
        self.assertIs(head.motion, view)
        self.assertIs(original.motion, motion)
        self.assertIsNone(motion.commands)
        self.assertIs(view.commands, commands)
        self.assertIs(view.recovery_complete, motion.recovery_complete)

    def test_best_ranking_and_rolling_monitor(self):
        better = self.helpers["teacher_improved"]
        record = self.helpers["teacher_monitor_step"]
        metrics = self.helpers["teacher_monitor_metrics"]
        window = torch.zeros(2, 9)
        x = torch.tensor(1.)
        record(window, 1, x*99, x*99, [], [], [], [])
        record(window, 2, x, x, [x, x*2], [x*.8], [x], [x*10])
        # The ring must continue at the same iteration after a full checkpoint.
        restored = window.clone()
        record(restored, 3, x*2, x*.5, [x*3], [x*.6], [x*2], [x*5])
        stats = metrics(restored)
        for name, value in dict(wm_loss=1.5, wm_err8=.75, v_loss=2., ep_ret_norm=.7, survival=.8).items():
            self.assertAlmostEqual(stats[name], value)
        best = dict(physical_success=.93, success=.98, nonfinite_failed=0, rollouts=1062, **stats)
        self.assertTrue(better(best, None, 1062))
        self.assertTrue(better(dict(best, physical_success=.94, success=.97, wm_err8=.8), best, 1062))
        self.assertTrue(better(dict(best, success=.99, wm_err8=.8), best, 1062))
        self.assertTrue(better(dict(best, wm_err8=.74), best, 1062))
        for change in ({}, dict(success=.97, wm_err8=.2), dict(wm_err8=.76), dict(success=None),
                       dict(physical_success=.92, success=1.), dict(nonfinite_failed=1, physical_success=1.),
                       dict(physical_success=math.nan), dict(physical_success=None),
                       dict(success=math.nan), dict(wm_err8=math.inf), dict(rollouts=128, success=1.)):
            self.assertFalse(better(dict(best, **change), best, 1062))

    def test_teacher_physical_after_tracking_failure(self):
        n, steps = 4, 35
        p, state, contacts, cmd = _loaded05_fixture("cpu", n, steps)
        ids = torch.arange(n)
        p.task.stages[:2] = 1
        probe = object.__new__(CarryGateProbe)
        probe.physical, probe.task, probe.motion = p, p.task, p.task.mdp.motion
        m = probe.motion
        m.names, m.clip_start = list("abcd"), ids * 0
        m.clip_len, m.clip_id = m.clip_end + 1, torch.zeros(steps + 1, dtype=torch.long)
        m.commands = SimpleNamespace(sample_cmd=lambda f, train: cmd)
        probe.worlds, probe.ends, probe.valid = ids, ids.clone(), ids >= 0
        probe.history, probe.commands, probe.alpha = torch.zeros(n, 1, 2), torch.zeros_like(cmd), torch.zeros(n, 1)
        probe.tracking_failed, probe.physical_failed = ids.clone(), ids.clone()
        probe.raw_action_finite, probe.actions = ids >= 0, torch.zeros(n, 29)
        probe.camera = SimpleNamespace(contacts=lambda: contacts)
        probe.use_graph, probe.default_steps, probe.long_chunk = False, None, None
        probe.totals, probe.chunks = torch.zeros(5), [(ids, steps)]
        probe._snapshot = lambda policy, deploy: policy
        probe._predict = Mock()
        env = probe.env = SimpleNamespace(done_eval=ids < 0, failed_eval=ids < 0, ep_ret=torch.zeros(n),
                                          ep_disc_ret=torch.zeros(n), f=ids * 0, ep_step=ids * 0,
                                          a_prev=torch.zeros_like(probe.actions), observe=lambda: torch.zeros(n, 2))
        probe.live_state = env.f, env.ep_step, env.a_prev
        env.reset = lambda worlds, frames: env.f.copy_(frames)

        def simulate(action, score):
            frame = env.f.clone()
            env.f, env.ep_step, env.a_prev = frame + 1, env.ep_step + 1, action
            contacts[0, 2:] = frame[0] < steps - 1  # 02 terminal release
            contacts[2, 2:] = frame[2] != 3  # 05 transient dual detach
            return dict(s1=flatten_state(state), f=frame, done=ids >= 0, term=ids >= 0)

        env.step_core = simulate
        score = probe.run(None, "teacher", teacher_physical=True)
        self.assertEqual(score["control_steps"], steps)
        self.assertEqual(score["success"], 0.)
        self.assertEqual(score["nonfinite_failed"], 0)
        self.assertEqual(score["physical_success"], .5)
        self.assertEqual(score["loaded05_completed"], 1)
        self.assertTrue(torch.equal(probe.commands, cmd))
        probe._predict.assert_called_with(None, deploy=False, alignment=False)

    def test_teacher_probe_releases_on_failure(self):
        factory, gc = Mock(), Mock()
        factory.return_value.run.side_effect = RuntimeError("probe failed")
        scope = load_entrypoint_functions(
            "train", ("probe_teacher", "teacher_probe_view"), dev="cpu", args=SimpleNamespace(seed=3),
            motion=SimpleNamespace(), mdp=SimpleNamespace(), teacher_commands=Mock(), robot=Mock(), K=10, Hh=10,
            CarryGateProbe=factory, training_weights=lambda: None, torch=torch, gc=gc, copy=copy)
        rng = torch.get_rng_state()
        with patch.object(torch.cuda, "empty_cache") as release, self.assertRaisesRegex(RuntimeError, "probe failed"):
            scope["probe_teacher"](4000, None, None)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertFalse(factory.call_args.kwargs["use_graph"])
        factory.return_value.run.assert_called_once_with(None, "teacher", teacher_physical=True)
        factory.return_value.close.assert_called_once()
        gc.collect.assert_called_once()
        release.assert_called_once()

    def test_atomic_full_snapshot_survives_last_replacement(self):
        save, link = self.helpers["_save_atomic"], self.helpers["_link_checkpoint"]
        with tempfile.TemporaryDirectory() as tmp:
            last = os.path.join(tmp, "last.pt")
            best = os.path.join(tmp, "best_teacher.pt")
            payload = {name: {"weights": torch.ones(1)} for name in
                       ("pi", "pi_live", "wm", "decoders", "critic", "fail_head", "opt_pi", "opt_wm", "opt_v")}
            for iteration in (4000, 6500):
                meta = dict(iteration=iteration, physical_success=.95, success=.99, nonfinite_failed=0, wm_err8=.65, rollouts=1062)
                save(dict(payload, iteration=iteration, ctrl=dict(best_teacher=meta)), last)
                link(last, best)
                self.assertTrue(os.path.samefile(last, best))
            save(dict(payload, iteration=8000), last)
            loaded = torch.load(best, map_location="cpu", weights_only=True)
            self.assertEqual(loaded["iteration"], 6500)
            self.assertEqual(loaded["ctrl"]["best_teacher"], meta)
            self.assertTrue(payload.keys() <= loaded.keys())
            self.assertFalse(os.path.samefile(last, best))
            self.assertEqual(sorted(os.listdir(tmp)), ["best_teacher.pt", "last.pt"])


if __name__ == "__main__":
    unittest.main()
