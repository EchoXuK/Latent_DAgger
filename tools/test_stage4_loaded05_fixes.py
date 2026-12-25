"""CPU regressions for corrected loaded05 references, student scores and start frames."""

import contextlib
import io
import math
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from blinkmimic.box_carry import OMNICONTACT_JOINTS, ZERO_STAND_STAGE, task_motion, task_robot
from blinkmimic.carry_reset import CarryResetNoise, manipulation_bin_prior, student_stage_bounds
from blinkmimic.carry_task import CarryStudentTask
from blinkmimic.cmd_gen import CommandMode
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import CONTROL_DT

if __package__:
    from . import build_zero_stand_stage as build
    from .test_tri_latent import load_entrypoint_functions
else:
    import build_zero_stand_stage as build
    from test_tri_latent import load_entrypoint_functions


LIBRARY = build.OUTPUT.with_name("augmented_zero_stand_v2")
WEIGHTS = dict(loaded05_slip_weight=.5, loaded05_detach_weight=.5, loaded05_box_still_weight=.25)


class Stage4Loaded05Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
        cls.kin = kin = Kinematics(robot, "cpu")
        layout = XiLayout(robot, "cpu")
        cls.motion = m = task_motion("box_carry", LIBRARY, robot, kin, "cpu", with_commands=True, cmd_dim=10)
        cls.mdp = MDP(kin, m, torch.tensor(robot.default_joint_pos_list()), layout.dim,
                      robot.sensing, xi_slices=layout.slices)
        cls.task = CarryStudentTask(cls.mdp, robot.joint_names)
        cls.loaded = torch.where((m.clip_stage == 4) & ~m.is_recovery_stage & m.scenes[:, 0].bool())[0]

    def test_v2_corpus_sat_and_mj_contact_q12(self):
        for extra in ([], ["--output", str(LIBRARY / ".." / build.OUTPUT.name)]):
            err = io.StringIO()
            with patch.object(sys, "argv", ["build", "--fix_wrist_contact", *extra]), contextlib.redirect_stderr(err), \
                    patch.object(build.Path, "mkdir", side_effect=AssertionError("attempted write")):
                with self.assertRaises(SystemExit):
                    build.main()
            self.assertIn("outside augmented_zero_stand", err.getvalue())

        m = self.motion
        names = [m.names[i].split("/")[-1] for i in self.loaded]
        self.assertEqual(names, [f"B_{i:02d}" for i in range(12)] + [f"C_{i:02d}" for i in range(4, 8)])
        order = [OMNICONTACT_JOINTS.index(j) for j in self.robot.joint_names]
        original_dir = build.Path(os.getenv("BLINKMIMIC_LEGACY_ZERO", build.OUTPUT))
        gaps = []
        for clip, name in zip(self.loaded, names):
            path = LIBRARY / ZERO_STAND_STAGE / "train" / f"{name}.npz"
            start, end = int(m.clip_start[clip]), int(m.clip_end[clip]) + 1
            moving = name.startswith("C")
            hold = 150 if moving else 300
            with self.subTest(name=name), np.load(path) as raw, np.load(original_dir / path.relative_to(LIBRARY)) as old:
                q = torch.from_numpy(raw["joint_pos"][:, order])
                original = torch.from_numpy(old["joint_pos"][:, order])
                self.assertTrue(torch.equal(q, m.q[start:end]))
                self.assertTrue(torch.equal(q[:, :15], original[:, :15]))
                delta = q - original
                self.assertLessEqual(delta.abs().max().item(), .08)
                self.assertTrue((q[-hold:] == q[-1]).all())
                for key, value in raw.items():
                    if key.startswith(("base_", "object_")):
                        np.testing.assert_array_equal(value, old[key])
                    if "vel" in key:
                        self.assertFalse(value[-hold:].any(), key)
                np.testing.assert_array_equal(raw["joint_vel"], build.velocity(torch.from_numpy(raw["joint_pos"])))
                if moving:
                    u = ((torch.arange(len(q)) - (len(q) - 176)) / 25).clamp(0, 1)
                    ramp = .5 - .5 * torch.cos(math.pi * u)
                    expected = (original + ramp[:, None] * delta[-1]).clamp(self.kin.q_lo, self.kin.q_hi)
                    torch.testing.assert_close(q, expected, rtol=0, atol=2e-7)
                    self.assertFalse(delta[ramp == 0].any())
                    self.assertLess(np.abs(raw["joint_vel"] - old["joint_vel"]).max(), .26)

                check = build.WristContact(self.robot, raw["carry_box_selected_size_cm"] / 200.)
                check.set_tail(raw)
                mm = 1000 * check.distances(m.q[end - 1])
                gaps.append(mm)
                self.assertTrue(((mm >= -2.9) & (mm <= -2.1)).all())
                self.assertEqual(check.contacts(), (True, True))
                for side, hand in enumerate(("left", "right")):
                    palm = check.data.body(f"robot/{hand}_palm_link")
                    np.testing.assert_allclose(raw["ee_pos_w"][-1, side], palm.xpos, atol=2e-6)
                    np.testing.assert_array_equal(raw["body_pos_w"][:, 37+side], raw["ee_pos_w"][:, side])
                print(f"{name} SAT {mm[0]:.5f}/{mm[1]:.5f} mm, mj_forward L+R, max dq {delta.abs().max():.7f}")
        # Independently reproduce the six gaps via torch FK and the reset sampler's SAT implementation.
        noise = CarryResetNoise(check.model, self.kin)
        f = m.clip_end[self.loaded]
        wrist = noise._clearance_parts(m.ref_state(f), m.scene(f))[1].reshape(16, 2, 3)
        np.testing.assert_allclose(1000 * wrist.amin(-1).numpy(), gaps, atol=.002)
        # Check the final accepted amplitude, including fallbacks, on all loaded clips.
        guarded = CarryResetNoise(check.model, self.kin, preserve_grip=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            selected = guarded(m.ref_state(f), m.scene(f))
        raw = guarded._clearance_parts(m.ref_state(f), m.scene(f), measure_overlap=True)
        final = guarded._clearance_parts(selected, m.scene(f), measure_overlap=True)
        self.assertTrue((final[1].reshape(16, 2, 3).amin(-1) <= wrist.amin(-1)+.003001).all())
        totals = guarded.reset_counts
        self.assertEqual(totals[1].item(), 16)
        self.assertEqual(totals[2:5].sum().item(), 16)
        torch.testing.assert_close(totals[-4:], torch.cat([raw[4].sum(0), final[4].sum(0)]))
        self.assertTrue((totals[-4:] > 0).all())
        print("16 loaded resets, full/half/fallback and mean L/R overlap before/after (m)",
              totals[2:5].tolist(), (totals[-4:]/16).tolist())

    def test_loaded05_options(self):
        parser = Mock()
        parser.error.side_effect = ValueError
        resolve = load_entrypoint_functions("train", ("resolve_loaded05_args",), parser=parser)["resolve_loaded05_args"]
        enabled = dict(WEIGHTS, loaded05_start_boost=.4)
        for saved, cli, expected in (({}, {}, dict.fromkeys(enabled, 0.)), (enabled, {}, enabled),
                                     (enabled, dict.fromkeys(enabled, 0.), dict.fromkeys(enabled, 0.))):
            args = SimpleNamespace(**cli)
            resolve(args, saved)
            self.assertEqual(vars(args), expected)
        for key in enabled:
            for value in (-.1, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    resolve(SimpleNamespace(), {key: value})
        with self.assertRaises(ValueError):
            resolve(SimpleNamespace(loaded05_start_boost=1.01), {})

    def test_loaded05_rewards_isolation_and_grads_q17(self):
        m = self.motion
        f = m.clip_end[self.loaded]
        state, scene = m.ref_state(f), m.scene(f)
        cmd = m.commands.sample_cmd(f - 1, train=False)
        cmd[:, :3] = 0.
        cmd[:, 9] = .09
        self.assertTrue((cmd[:, 3:7].argmax(-1) == CommandMode.CARRY_MOVE).all())
        act = torch.zeros_like(state[4])
        _, terms = self.mdp.reward(state, f, act, act, terms=True, kinematic_terms=True)
        terms = {k: x.detach() for k, x in terms.items()}
        contacts = torch.ones(len(f), 4)
        contacts[:, 2:] = torch.linspace(.9, .1, len(f))[:, None]
        contacts.requires_grad_()
        drop = torch.tensor([0., .01, .04, .06, .12, .4, .06, .06] * 2)
        speed = torch.tensor([0., .05, .18, .33, .7, 2., .18, .18] * 2)
        drop[:6] = 0.
        speed[8:14] = 0.
        state[2][:, 2] = .02
        state[6][:, 2] = state[0][:, 2] + cmd[:, 9] - drop
        state[8][:, 2] = state[2][:, 2] - speed
        state[9][:, 1] = .1
        pos, vel = state[6].requires_grad_(), state[8].requires_grad_()
        stage = torch.full_like(f, 4)
        blend = torch.full_like(drop, .3)
        inputs = state, scene, cmd, contacts, terms, .6
        reward = self.task.reward
        off = dict.fromkeys(WEIGHTS, 0.)
        # Stage 3 reference blend endpoint with no contacts or foot slip.
        cfg = self.mdp.cfg
        legacy = terms["body_style"] + .4 * (terms["track"] - terms["body_style"] + terms["box_track"])
        legacy = legacy + (cfg.w_action_rate * terms["action_rate"] + cfg.w_joint_limit * terms["joint_limit"]) * CONTROL_DT
        no_grip = reward(state, scene, cmd, torch.zeros_like(contacts), terms, .6, stage=stage, **off)
        self.assertTrue(torch.equal(legacy.view(torch.int32), no_grip.view(torch.int32)))
        for mix in (None, blend):
            base = reward(*inputs, mix)
            self.assertTrue(torch.equal(base, reward(*inputs, mix, stage=stage, **off)))
            for other in (None, *[torch.full_like(stage, i) for i in range(4)]):
                self.assertTrue(torch.equal(base, reward(*inputs, mix, stage=other, **WEIGHTS)))
            self.assertTrue(torch.equal(base, reward(*inputs, mix, stage=stage, recovery=stage == 4, **WEIGHTS)))
            empty = scene.clone()
            empty[:, 0] = 0
            empty_inputs = state, empty, *inputs[2:], mix
            self.assertTrue(torch.equal(reward(*empty_inputs), reward(*empty_inputs, stage=stage, **WEIGHTS)))

        def change(**weights):
            return reward(*inputs, blend, stage=stage, **weights) - reward(*inputs, blend)

        slip = change(loaded05_slip_weight=.5)
        cost = .5 * (((speed - .08).relu() / .25).clamp_max(2).square()
                     + ((drop - .02).relu() / .04).clamp_max(2).square())
        torch.testing.assert_close(slip, -.5 * CONTROL_DT * cost, rtol=0., atol=3e-8)
        for seq in (slip[:6], slip[8:14]):
            self.assertTrue((seq[:2] == 0).all() and (seq[1:5].diff() < 0).all())
            self.assertAlmostEqual(float(seq[4].detach()), float(seq[5].detach()))
        gp, gv = torch.autograd.grad(slip.sum(), (pos, vel))
        self.assertTrue(gp.isfinite().all() and gv.isfinite().all())
        self.assertTrue((gp[10:12, 2] > 0).all() and (gv[2:4, 2] > 0).all())
        detach = change(loaded05_detach_weight=.5)
        self.assertTrue((detach < 0).all() and (detach.diff() < 0).all())
        gc, = torch.autograd.grad(detach.sum(), contacts)
        torch.testing.assert_close(gc[:, 2:], .5 * CONTROL_DT * (1 - contacts[:, [3, 2]]), rtol=0., atol=1e-8)
        cmd[1, 0], cmd[2, 2] = .2, .2
        still = change(loaded05_box_still_weight=.25)
        expected = (torch.exp(-vel.square().sum(-1) / .1**2) * math.exp(-.1**2 / .25**2) - 1.) * .25 * CONTROL_DT
        expected[1:3] = 0.
        torch.testing.assert_close(still, expected, rtol=0., atol=2e-8)
        self.assertTrue((still[1:3] == 0).all() and still[0] < 0)

        args = SimpleNamespace(contact_reward=.6, approach_tilt_mode="fixed", approach_tilt_margin=.25, **WEIGHTS)
        score = load_entrypoint_functions("train", ("_student_score",), args=args, student_task=self.task,
                                          motion=m)["_student_score"]
        compiled = torch.compile(score, backend="eager", fullgraph=True)
        for soft in (False, True):
            values = state, f, cmd, contacts, terms, blend
            actual = compiled(*values, soft=soft)
            self.assertTrue(torch.equal(actual[0], reward(*inputs, blend, stage=stage, **WEIGHTS)))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual, score(*values, soft=soft))))

    def test_loaded05_start_boost_preserves_mass(self):
        m, n = self.motion, 200_000
        sim = object.__new__(TrackingSim)
        sim.device, sim.motion, sim.object_state = "cpu", m, True
        sim.approach_start_boost = 0.
        sim.bin_stage = m.clip_stage[m.bin_clip]
        sim.stage_counts = sim.bin_stage.bincount()
        sim.stage_reset_floor, sim.stage_reset_cap = student_stage_bounds(sim.stage_counts)
        sim.bin_prior = manipulation_bin_prior(m)
        sim.bin_G, sim.G_max = torch.zeros(m.num_bins), 1.
        sim.bin_w_avg = torch.full_like(sim.bin_G, 1. / m.num_bins)
        sim.focus_static, sim.focus_q, sim.fail_reset = False, None, 0.
        gate = torch.tensor(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            bins = torch.multinomial(sim.reset_probabilities(gate), n, replacement=True)
            clip = m.bin_clip[bins]
            start = m.bin_start[bins]
            end = torch.minimum(start + 50, m.clip_end[clip])
            baseline = start + (torch.rand(n) * (end - start).float()).long()
            rng = torch.get_rng_state()
            torch.manual_seed(37)
            sim.loaded05_start_boost = 0.
            f0, b0 = sim.sample_frames(n, gate)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertTrue(torch.equal(f0, baseline) and torch.equal(b0, bins))
            torch.manual_seed(37)
            sim.loaded05_start_boost = .4
            f1, b1 = sim.sample_frames(n, gate)

        mask = torch.isin(clip, self.loaded)
        self.assertTrue(torch.equal(f0[~mask], f1[~mask]))
        changed = f0 != f1
        half = (m.clip_end[clip] - m.clip_start[clip]) // 2
        self.assertTrue(((f1 - m.clip_start[clip])[changed] <= half[changed]).all())
        rates = []
        for f, b in ((f0, b0), (f1, b1)):
            c = m.clip_id[f]
            self.assertTrue(torch.equal(clip, c))
            self.assertTrue(torch.equal(b, m.frame_bin[f]))
            self.assertTrue((f < m.clip_end[c]).all())
            loaded = torch.isin(c, self.loaded)
            group_b = torch.isin(c[loaded], self.loaded[:12])
            offset = (f - m.clip_start[c])[loaded]
            rates.append([x.float().mean().item() for x in
                          (loaded, group_b, ~group_b, offset == 0, offset <= half[loaded])])
        print("200k loaded/B/C/first/first half", " ".join(f"{x:.3%}->{y:.3%}" for x, y in zip(*rates)))
        before, after = rates
        self.assertEqual(before[:3], after[:3])
        self.assertGreater(after[3], before[3] + .15)
        self.assertAlmostEqual(after[3], .2, delta=.025)
        self.assertAlmostEqual(after[4], .4 + .6 * before[4], delta=.025)


if __name__ == "__main__":
    unittest.main()
