"""CPU regressions for the Stage 3 carry student and its reset sampler."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from blinkmimic.box_carry import TABLE_HALF_SIZE, task_motion, task_robot
from blinkmimic.carry_reset import manipulation_bin_prior, student_stage_bounds
from blinkmimic.carry_task import CarryPhysicalStats, CarryStudentTask
from blinkmimic.cmd_gen import CommandMode
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import CONTROL_DT

if __package__:
    from .test_tri_latent import load_entrypoint_functions
else:
    from test_tri_latent import load_entrypoint_functions


LIBRARY = Path(__file__).resolve().parents[1] / "box_carry_three_stage_v2/augmented_zero_stand"
if not LIBRARY.is_dir():
    LIBRARY = LIBRARY.with_name("augmented_zero_stand_v2")


class Stage3ApproachFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
        kin = Kinematics(robot, "cpu")
        layout = XiLayout(robot, "cpu")
        cls.motion = task_motion("box_carry", LIBRARY, robot, kin, "cpu", with_commands=True, cmd_dim=10)
        cls.mdp = MDP(kin, cls.motion, torch.tensor(robot.default_joint_pos_list()), layout.dim,
                      robot.sensing, xi_slices=layout.slices)
        cls.task = CarryStudentTask(cls.mdp, robot.joint_names)

    def test_approach_tilt_ref_margin_q14(self):
        m = self.motion
        clips, = torch.where(m.clip_stage == 0)
        lengths = m.clip_len[clips] - 1
        # f is the scored state, reached under the command issued at f - 1.
        f = torch.cat([torch.arange(s + 1, e + 1) for s, e in zip(m.clip_start[clips], m.clip_end[clips])])
        self.assertEqual((len(clips), len(f)), (156, 43314))
        state, scene = m.ref_state(f), m.scene(f)
        clip = m.clip_id[f]
        mode, recovery = m.commands.mode_id[f - 1], self.task.recovery_clips[clip]
        ref = m.root_R[f, 2, 2]
        opts = dict(stage=m.clip_stage[clip], ref_rzz=ref, approach_tilt_mode="ref_margin", approach_tilt_margin=.25)
        fail = self.task.failure
        fixed = fail(state, scene, mode, recovery, approach_tilt_mode="fixed")
        repaired = fail(state, scene, mode, recovery, **opts)
        self.assertTrue(torch.equal(fixed, ref < .35))
        self.assertEqual(clip[fixed].unique().numel(), 87)
        self.assertFalse(repaired.any())

        # Isolate the three orientation factors. Root height and box support are separate risks.
        high = state[0].clone()
        high[:, 2] = 1.
        survival = 1. - fail((high, *state[1:]), torch.zeros_like(scene), mode, recovery, soft=True, **opts)
        deep = ref < .60
        self.assertEqual(int(deep.sum()), 6549)
        self.assertTrue((mode[deep] == CommandMode.APPROACH_LIFT).all())
        side, forward = state[1][:, 2, 1], state[1][:, 2, 0]
        expected = torch.where(deep, torch.sigmoid(torch.tensor(.25 / .04)) * torch.sigmoid((.55 - side.abs()) / .05)
                               * torch.sigmoid((-.20 - forward) / .06), torch.sigmoid((ref - .35) / .04))
        torch.testing.assert_close(survival, expected, rtol=0, atol=2e-7)
        windows = survival.unfold(0, 32, 1).prod(-1)
        same_clip = clip[31:] == clip[:-31]
        deep_windows = same_clip & deep.unfold(0, 32, 1).all(-1)
        worst_deep = windows[deep_windows].min().item()
        worst = torch.stack([s.unfold(0, 32, 1).prod(-1).min() for s in survival.split(lengths.tolist())])
        print(f"Q14: 87 -> 0 / 156, worst 32 steps {worst.min():.7f}, deep {worst_deep:.7f}, "
              f"{int((worst >= .90).sum())}/156 >= .90, worst clip {m.names[clips[worst.argmin()]]}")
        self.assertGreaterEqual(worst_deep, .90)
        self.assertGreaterEqual(worst.min().item(), .90)

    def test_directional_guards_and_fixed_evaluation(self):
        m = self.motion
        clip = torch.where(m.clip_stage == 0)[0][0]
        f = m.clip_start[clip].expand(8)
        state, scene = m.ref_state(f), m.scene(f)
        mode = torch.full_like(f, CommandMode.APPROACH_LIFT)
        recovery = torch.zeros_like(f, dtype=torch.bool)
        stage = torch.zeros_like(f)
        ref = torch.full_like(f, .20, dtype=torch.float)
        state[0][:, 2] = .8
        state[1][:, 2] = torch.tensor([-.98, 0., .20])
        state[1][0, 2, 1] = .65
        state[1][1, 2, 0] = .10
        state[1][2, 2, 2] = ref[2] - .30
        state[0][3, 2] = .15
        fail = self.task.failure
        opts = dict(stage=stage, ref_rzz=ref, approach_tilt_mode="ref_margin")
        unsafe = torch.arange(8) < 4
        self.assertTrue(torch.equal(fail(state, scene, mode, recovery, **opts), unsafe))
        self.assertTrue(torch.equal(fail(state, scene, mode, recovery, soft=True, **opts) > .5, unsafe))

        stats = CarryPhysicalStats(self.task, m.clip_id[f])
        cmd = m.commands.sample_cmd(f, train=False)
        state[1][:, 2, 2] = torch.tensor([.349, .35] * 4)
        state[0][:, 2] = .8
        stats.add(state, torch.ones(8, 4, dtype=torch.bool), cmd, f)
        self.assertTrue(torch.equal(stats.failed, state[1][:, 2, 2] < .35))

        stage[:4] = torch.arange(1, 5)
        mode[4] = CommandMode.CARRY_MOVE
        recovery[5] = True
        ref[6:] = torch.tensor([.60, .8])
        for soft in (True, False):
            fixed = fail(state, scene, mode, recovery, soft=soft)
            for kwargs in (opts, dict(opts, stage=None), dict(opts, ref_rzz=None)):
                self.assertTrue(torch.equal(fixed, fail(state, scene, mode, recovery, soft=soft, **kwargs)))

    def test_approach_start_boost_preserves_mass_c3(self):
        m, n = self.motion, 200_000
        sim = object.__new__(TrackingSim)
        sim.device, sim.motion, sim.object_state = "cpu", m, True
        sim.bin_stage = m.clip_stage[m.bin_clip]
        sim.stage_counts = sim.bin_stage.bincount()
        sim.stage_reset_floor, sim.stage_reset_cap = student_stage_bounds(sim.stage_counts)
        sim.bin_prior = manipulation_bin_prior(m)
        sim.bin_G, sim.G_max = torch.zeros(m.num_bins), 1.
        sim.bin_w_avg = torch.full_like(sim.bin_G, 1. / m.num_bins)
        sim.focus_static, sim.focus_q, sim.fail_reset = False, None, 0.
        gate = torch.tensor(False)  # freeze EMA across draws
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            bins = torch.multinomial(sim.reset_probabilities(gate), n, replacement=True)
            start = m.bin_start[bins]
            end = torch.minimum(start + 50, m.clip_end[m.bin_clip[bins]])
            baseline = start + (torch.rand(n) * (end - start).float()).long()
            rng = torch.get_rng_state()
            torch.manual_seed(37)
            sim.approach_start_boost = 0.
            f0, b0 = sim.sample_frames(n, gate)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertTrue(torch.equal(f0, baseline) and torch.equal(b0, bins))
            torch.manual_seed(37)
            sim.approach_start_boost = .25
            f1, b1 = sim.sample_frames(n, gate)

        clip = m.clip_id[f0]
        self.assertTrue(torch.equal(clip, m.clip_id[f1]))
        approach = m.clip_stage[clip] == 0
        self.assertTrue(torch.equal(f0[~approach], f1[~approach]))
        self.assertTrue(((f1 - m.clip_start[clip])[f1 != f0] <= 32).all())
        rates = []
        for f, b in ((f0, b0), (f1, b1)):
            c = m.clip_id[f]
            self.assertTrue(torch.equal(b, m.frame_bin[f]))
            self.assertTrue((f < m.clip_end[c]).all())
            selected = m.clip_stage[c] == 0
            first = m.clip_start[c[selected]]
            low = m.box_pos[first, 2] < .25
            offset = f[selected] - first
            rates.append([x.float().mean().item() for x in (selected, low, ~low, offset == 0, offset < 32)])
        before, after = rates
        print(f"C3: n={n}, 01/low/high/first/first32 " + " ".join(f"{x:.3%}->{y:.3%}" for x, y in zip(before, after)))
        for a, b in zip(before[:3], after[:3]):
            self.assertLess(abs(a - b), .005)
        self.assertGreaterEqual(after[3], .10)
        self.assertGreater(after[3], before[3] + .10)
        self.assertGreater(after[4], before[4] + .15)

    def test_table_pen_penalty_q8(self):
        for shape in ((10,), (30,), (3, 10)):
            with self.subTest(shape=shape):
                self._check_table(shape)

    def _check_table(self, shape):
        # Two increasing incursions, within tolerance, floor, excluded stages,
        # absent box, second table, and a centered pedestal penetration.
        stage = torch.tensor([0, 0, 0, 0, 1, 3, 4, 0, 2, 2]).repeat(torch.Size(shape).numel() // 10).reshape(shape)
        f = torch.zeros_like(stage)
        state = self.motion.ref_state(f)
        scene = torch.zeros(*shape, 10)
        scene[..., :4] = torch.tensor([1., .1, .1, .1])
        scene[..., 6] = .50 - TABLE_HALF_SIZE[2]
        scene[..., 7] = 1.
        scene[..., 9] = scene[..., 6]
        scene.reshape(-1, 10)[3::10, 6] = .04 - TABLE_HALF_SIZE[2]
        scene.reshape(-1, 10)[7::10, 0] = 0.
        body = torch.full((*shape, len(self.mdp.kin.tracked_idx), 3), 3.)
        body[..., 0, :] = torch.tensor([.025, 0., .25])
        flat = body.reshape(-1, body.shape[-2], 3)
        flat[1::10, 0, 0] = .005
        flat[2::10, 0, 0] = .05
        flat[3::10, 0, 2] = .02
        flat[8::10, 0, 0] = 1.025
        flat[9::10, 0, 0] = 0.
        body.requires_grad_()
        cmd = torch.zeros(*shape, 10)
        cmd[..., 3 + CommandMode.APPROACH_LIFT] = 1.
        contacts = torch.zeros(*shape, 4)
        terms = dict(body_p=body, body_v=torch.zeros_like(body), action_rate=torch.zeros(shape),
                     joint_limit=torch.zeros(shape), body_style=torch.full(shape, .03),
                     track=torch.full(shape, .07), box_track=torch.full(shape, .04))
        args = (state, scene, cmd, contacts, terms, .6)
        reward = self.task.reward
        base = reward(*args)
        legacy = terms["body_style"] + .4 * (terms["track"] - terms["body_style"] + terms["box_track"])
        self.assertTrue(torch.equal(base, legacy))
        with patch.object(self.task, "_table_penalty", side_effect=AssertionError("disabled path")):
            self.assertTrue(torch.equal(base, reward(*args, table_pen_weight=0., stage=stage)))
        result = reward(*args, table_pen_weight=.2, stage=stage)
        cost = torch.tensor([.16, .64, 0., 0., 0., 0., 0., 0., .16, .81]).repeat(f.numel() // 10).reshape(shape)
        self.assertEqual(result.shape, shape)
        torch.testing.assert_close(base - result, .2 * cost * CONTROL_DT, rtol=0, atol=1e-8)
        self.assertTrue(torch.equal(base[cost == 0], result[cost == 0]))
        # The recessed post cannot reach the saturation depth. Exercise the cap with a wide fixture.
        from blinkmimic.table_geom import scene_tables
        wide = scene_tables(scene)
        wide.pedestal_half[..., :2] = .2
        saturated = self.task._table_penalty(body, scene, scene[..., 0].bool(), wide)
        self.assertTrue((saturated.flatten()[9::10] == 4.).all())
        self.assertLess(result.flatten()[1], result.flatten()[0])
        grad, = torch.autograd.grad(result.sum(), body)
        self.assertTrue(grad.isfinite().all())
        self.assertTrue((grad[..., 0, 0][(cost > 0) & (cost < .81)] > 0).all())
        self.assertFalse(grad[cost == 0].any())
        blend = torch.full(shape, .3)
        blended = reward(*args, blend)
        penalized = reward(*args, blend, table_pen_weight=.2, stage=stage)
        torch.testing.assert_close(blended - penalized, .2 * cost * CONTROL_DT, rtol=0, atol=2e-8)
        for mode in CommandMode:
            cmd.zero_()
            cmd[..., 3 + mode] = 1.
            fallback = reward(*args, table_pen_weight=.2)
            active = mode in (CommandMode.APPROACH_LIFT, CommandMode.LOWER_PLACE)
            self.assertEqual(bool((fallback < reward(*args)).any()), active)

    def test_training_options_and_scores(self):
        parser = Mock()
        parser.error.side_effect = ValueError
        args = SimpleNamespace(contact_reward=.6)
        scope = load_entrypoint_functions(
            "train", ("resolve_approach_args", "_student_score", "_causal_alternating_reward",
                      "_alternating_reward", "_p2_real_score"), args=args, parser=parser, torch=torch,
            student_task=self.task, MDP=MDP, mdp=self.mdp, motion=self.motion)
        resolve = scope["resolve_approach_args"]
        defaults = dict(approach_tilt_mode="fixed", approach_tilt_margin=.25, approach_start_boost=0., table_pen_weight=0.)
        enabled = dict(approach_tilt_mode="ref_margin", approach_tilt_margin=.28, approach_start_boost=.25,
                       table_pen_weight=.2)
        old = SimpleNamespace()
        resolve(old, {})
        self.assertEqual(vars(old), defaults)
        resolve(old, enabled)
        self.assertEqual(vars(old), defaults)
        resolve(args, enabled)
        self.assertEqual(vars(args), dict(enabled, contact_reward=.6))
        for invalid in (dict(approach_tilt_margin=0.), dict(approach_start_boost=-.01), dict(approach_start_boost=1.1),
                        dict(table_pen_weight=-1.), dict(table_pen_weight=float("nan"))):
            with self.assertRaises(ValueError):
                resolve(SimpleNamespace(), invalid)

        m = self.motion
        f = torch.where((m.clip_stage[m.clip_id] == 0) & (m.root_R[:, 2, 2] < .2))[0][:16]
        state, cmd = m.ref_state(f), m.commands.sample_cmd(f - 1, train=False)
        act = torch.zeros_like(state[4])
        contacts = torch.ones(len(f), 4)
        inputs = (state, f, act, act, cmd, contacts, torch.ones_like(f, dtype=torch.bool), torch.full((len(f),), .3))
        real, done, *_ = scope["_p2_real_score"](*inputs, True)
        imagined, soft, _ = scope["_causal_alternating_reward"](*inputs, True)
        self.assertTrue(torch.equal(real, imagined))
        self.assertFalse(done.any())
        self.assertTrue(torch.equal(scope["_alternating_reward"](*inputs)[1], soft))
        _, terms = self.mdp.reward(state, f, act, act, terms=True, kinematic_terms=True)
        score = scope["_student_score"]
        score_inputs = (state, f, cmd, contacts, terms, inputs[-1])
        compiled = torch.compile(score, backend="eager", fullgraph=True)
        for use_soft in (False, True):
            expected = score(*score_inputs, soft=use_soft)
            actual = compiled(*score_inputs, soft=use_soft)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, actual)))


if __name__ == "__main__":
    unittest.main()
