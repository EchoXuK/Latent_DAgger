"""CPU contracts for V4.5 deployment selection, student supervision and replay."""

from contextlib import redirect_stderr, redirect_stdout
import io
import math
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from blinkmimic import joint_replay
from blinkmimic.alternating import GateController
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.carry_gate import CarryGateProbe, FIVE_TASK_GROUPS
from blinkmimic.mdp import MDP, inv_dim
from blinkmimic.networks import Critic
from blinkmimic.optim import clean_rows
from blinkmimic.rotations import so3_exp
from blinkmimic.table_geom import scene_tables
from blinkmimic.tri_latent import P2_VARIANT, TriLatentPolicy, command_alignment, corrupt_student_depth
from blinkmimic.tri_training import TriLatentUpdates
from tools import test_v4_s2_table, test_v4_step0_s1
from tools.test_tri_latent import p2_gate_fixture
from tools.test_v4_s3_s4 import sample
from tools.test_v4_s5_s6 import NoScalarReads, train


def setUpModule():
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_rng_state, torch.get_rng_state())
    torch.manual_seed(45)


class DeploymentSelection(unittest.TestCase):
    def test_stage3_composite_and_table_limit(self):
        scope = p2_gate_fixture(None, GateController(stage=3, rung=3), None)
        probe = Mock()
        scope.update(CarryGateProbe=Mock(return_value=probe), _wm_actions=None, log_alternating_gate=Mock())
        scope["args"].v4_stage3_deploy_rank = True
        probe.run.side_effect = lambda *a, **kw: dict(survival_50=.98, nonfinite_failed=0)

        def check(it, y, pen):
            rows = {name: dict(n=100, Y=y) for name in FIVE_TASK_GROUPS}
            probe.run_five_task_snapshot.return_value = dict(per_stage=rows, table_pen_rate=pen)
            with patch("gc.collect"), patch("torch.cuda.empty_cache"), redirect_stdout(io.StringIO()):
                updated = scope["check_stage3_safety"](it)
            stats = scope["log_alternating_gate"].call_args.args[-1]
            return updated, stats

        updated, first = check(1, 90, .08)
        self.assertTrue(updated)
        updated, second = check(2, 88, .01)
        self.assertTrue(updated)
        self.assertLess(second["five_task_score"]["mean_Y"], first["five_task_score"]["mean_Y"])
        best = scope["best_deploy_policy"]
        self.assertEqual(best["selection_mode"], "v4_deploy_composite")
        self.assertAlmostEqual(best["composite_score"], .875)
        updated, rejected = check(3, 100, .081)
        self.assertFalse(updated)
        self.assertFalse(rejected["v4_deploy_score"]["safe"])
        self.assertIs(scope["best_deploy_policy"], best)

    def test_probe_counts_penetrating_clips_once(self):
        # Two eligible hits, a threshold tie, a carry, an absent box, and an early terminal.
        n = 6
        clips = torch.arange(n)
        probe = CarryGateProbe.__new__(CarryGateProbe)
        probe.motion = NS(clip_stage=torch.tensor([0, 2, 2, 1, 0, 2]), table_meta=clips)
        probe.env = NS(state=lambda rows: (clips[rows],) * 6, f=clips, failed_eval=clips < 0)
        probe.mdp = NS(kin=Mock(), table_sampler=Mock())
        probe.mdp.kin.forward.return_value = (clips, clips)
        probe.mdp.table_sampler.penetration.side_effect = [
            torch.tensor([.02, .00, .01, .09, .09, .00]),
            torch.tensor([.03, .02, .01, .09, .09, .09]),
        ]
        probe.fast_clips, probe.chunks = None, [(clips, 2)]
        probe._snapshot = probe._reset = probe._predict = probe._simulate = Mock()
        probe.task = None
        probe.camera = NS(contacts=lambda: torch.zeros(n, 4))
        probe.commands, probe.raw_action_finite = torch.zeros(n, 10), clips >= 0
        stats = Mock(scene=torch.zeros(n, 10), present=clips != 4, active=clips >= 0,
                     table_meta=clips, stand_length=0)
        stats.summary.return_value = dict(stand_worlds=[], per_stage={})
        stats.add.side_effect = lambda *a, **kw: stats.active.fill_(True).index_fill_(0, clips[-1:], False)
        with patch("blinkmimic.carry_gate.UnifiedFiveTaskStats", return_value=stats):
            result = probe.run_five_task_snapshot(None)
        self.assertEqual(result["table_pen_clips"], 2)
        self.assertEqual(result["table_pen_rate"], 2 / n)


class StudentCritic(unittest.TestCase):
    def test_support_slots_and_se2(self):
        mdp = MDP.__new__(MDP)
        mdp.num_j, mdp.xi_dim = 3, 6
        _, (state, scene, _, contacts, _, _) = sample([1, 3, 3])
        scene[:, 4:] = torch.tensor([.10, -.20, .30, .50, .15, .45])
        f, xi = torch.arange(3), torch.zeros(3, 6)
        meta = scene_tables(scene)
        meta.active[:] = torch.tensor([[True, False], [False, True], [True, True]])
        meta.slab_half[..., :2] = torch.tensor([[.12, .14], [.18, .21]])
        mdp.motion = NS(object_state=True, clip_id=f, clip_stage=torch.tensor([0, 2, 2]),
                        scene=lambda frame: scene[frame], table_meta=meta)
        features = mdp.student_critic_features
        with NoScalarReads():
            x = features(state, f, xi, contacts)
        start = inv_dim(3) + 6 + 25
        pickup = [1., 0., .15, .20, .12, .14, .315, .365]
        place = [1., 0., -.25, -.15, .18, .21, .465, .215]
        torch.testing.assert_close(x[:, start:start + 8], torch.tensor([pickup, place, place]))
        compiled = torch.compile(features, fullgraph=True, backend="eager")
        torch.testing.assert_close(compiled(state, f, xi, contacts), x)

        yaw = so3_exp(torch.tensor([0., 0., .85]))
        shift = torch.tensor([2., -1., 0.])
        rotated = list(state)
        for i in (0, 6):
            rotated[i] = state[i] @ yaw.T + shift
            rotated[i + 1] = yaw @ state[i + 1]
        # scene_tables shares its center storage with the scene.
        meta.center.copy_(meta.center @ yaw.T + shift)
        meta.yaw.add_(.85)
        torch.testing.assert_close(features(rotated, f, xi, contacts), x, atol=1e-6, rtol=1e-6)

    def test_post_norm_mask_and_gradient(self):
        options = dict(in_dim=20, conditional=True, student_base_dim=40, student_cmd_dim=10, student_in_dim=50)
        for index, span in ((None, (3, 35)), (2, None), (2, (2, 34)), (2, (3, 41)), (2, (3, 3))):
            with self.assertRaises(ValueError):
                Critic(**options, student_presence_index=index, student_unboxed_slice=span)
        critic = Critic(**options, student_presence_index=2, student_unboxed_slice=(3, 35))
        critic.student_norm.mean.fill_(.5)
        x = torch.ones(2, 50)
        x[0, 2:35] = 0.
        z = critic.features(x.requires_grad_(), student=True)
        grad, = torch.autograd.grad(z.sum(), x)
        for tensor in (z, grad):
            self.assertFalse(tensor[0, 3:35].any())
            self.assertTrue(tensor[1, 3:35].ne(0).all())
            self.assertTrue(tensor[0, 35:].ne(0).all())


class Schedules(unittest.TestCase):
    def test_rung_specific_drop(self):
        metrics = dict(a_drop=.035, real_vs_imag_gap=0., b_survival_50=.95, imag_survival_b=.95,
                       physical_success=.90, physical_survival=.95)
        gate = GateController(stage=2, rung=3)
        self.assertEqual(gate.rung3_a_drop_max, .025)
        self.assertEqual(gate.observe(1, metrics), "regression")
        gate = GateController(stage=2, rung=3, rung3_a_drop_max=.045)
        self.assertEqual(gate.observe(gate.rung_steps, metrics), "hold")
        self.assertEqual(gate.observe(2 * gate.rung_steps, metrics), "specialization_passed")
        for rung in range(4):
            gate = GateController(stage=2, rung=rung, rung3_a_drop_max=.045)
            self.assertEqual(gate.observe(1, dict(a_drop=.050 if rung == 3 else .025)), "regression")

    def test_independent_cosine_rates(self):
        gate = GateController(stage=3, entered=20, stage3_decay_iters=100, stage3_lr_min=3e-6,
                              stage3_wm_lr_min=1.5e-5, stage3_critic_lr_min=3e-5)
        legacy = GateController(stage=3, entered=20, stage3_decay_iters=100, stage3_lr_min=3e-6)
        for it in (20, 45, 70, 120):
            w = .5 * (1. + math.cos(math.pi * (it - 20) / 100))
            pi, wm = gate.learning_rates(it, 200, 1e-4)
            self.assertAlmostEqual(pi, 3e-6 + 17e-6 * w, places=12)
            self.assertAlmostEqual(wm, 1.5e-5 + 5e-6 * w, places=12)
            self.assertAlmostEqual(gate.stage3_critic_lr(it), 3e-5 + 27e-5 * w, places=12)
            self.assertEqual(legacy.learning_rates(it, 200, 1e-4), (pi, pi))
            self.assertEqual(legacy.stage3_critic_lr(it), 3e-4)
        gate.stage = 2
        self.assertEqual(gate.stage3_critic_lr(120), 3e-4)

    def test_wm_normalizer_rows(self):
        wm = Mock(use_table_meta=False)
        args = NS(compile_more=False)
        gate = GateController()
        update = train("update_wm_normalizers", FROZEN_STAGE1_WM=False, ALTERNATING=True, MODEL_B_ALTERNATING=True,
                       args=args, gate=gate, wm=wm, clean_rows=clean_rows, decode_state=lambda x: x, OBJECT_STATE=False,
                       _wm_norm_data=lambda s, s1, a, *rest: (s, s1, a))["update_wm_normalizers"]
        rows = {key: torch.ones(4, 1) for key in ("s", "s1", "a", "a_prev", "xi")}
        rows.update(is_student=torch.tensor([False, True, True, True]),
                    in_teacher_domain=torch.tensor([False, True, False, False]),
                    force_active=torch.tensor([False, False, False, True]))
        for gate.stage, args.stage3_wm_norm_all in ((3, False), (3, True), (2, True)):
            update(rows)
            expected = torch.tensor([True, True, gate.stage == 3 and args.stage3_wm_norm_all, False])
            inputs, _, _, _, mask = wm.update_normalizers.call_args.args
            self.assertTrue(torch.equal(mask, expected))
            self.assertTrue(torch.equal(inputs[:, 0], expected.float()))


class Clearance(unittest.TestCase):
    def test_place_only_override(self):
        fixture = test_v4_s2_table.TableClearance()
        fixture.setUpClass()
        state = fixture.inputs()[0]
        mdp = fixture.mdp(v4_table_clearance=True, table_pen_clearance_m=.004, place_table_clearance_m=.001)
        mdp.table_sampler = Mock()
        mdp.table_sampler.signed_penetration.return_value = torch.full((4,), -.002)
        for stage, cost in ((0, (.002 / .03) ** 2), (2, 0.)):
            fixture.motion.clip_stage.fill_(stage)
            _, terms = mdp.reward(state, fixture.f, fixture.a, fixture.a, terms=True)
            self.assertAlmostEqual(terms["table_pen_cost"][0].item(), cost)


class Replay(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(77)
        self.batch = 1024
        self.buffer = buf = ReplayBuffer(100, 1, "cpu", 3, 1, object_state=True, tri_latent=True)
        buf.size = buf.T
        buf.use_device_ptr(device_size=True)
        buf.data["f"][:, 0] = torch.arange(buf.T)
        buf.data["ep_step"].fill_(2)
        buf.data["contact"][::5, 0, 0] = True
        stages = torch.zeros(buf.T, dtype=torch.long)
        stages[17], stages[48] = 3, 4
        self.motion = NS(clip_id=torch.arange(buf.T), clip_stage=stages, scene=lambda f: torch.ones(len(f), 1))

    def test_exact_legacy_draw(self):
        b = self.batch
        age, env = self.buffer.window_indices(4 * b, 1, 0)
        mode, events = joint_replay.window_events(self.buffer, self.motion, age, env, 1)
        modes, changes, mixture = joint_replay.proposals(joint_replay.mode_counts(mode), events)
        picks = torch.cat((torch.arange(b // 2), joint_replay.draw(modes, b // 4), joint_replay.draw(changes, b // 4)))
        weights = (len(age) * mixture[picks]).reciprocal()
        torch.manual_seed(77)
        replay = joint_replay.JointReplay(b, 1, stage34_floor=0.)
        w = replay.sample(self.buffer, self.motion)
        self.assertTrue(torch.equal(replay.last[2], picks))
        self.assertTrue(torch.equal(w["importance"][:, 0], weights))
        self.assertTrue(torch.equal(w["f"][:, 0], age[picks]))

    def test_floor_mirror_pairs_and_mis(self):
        b = self.batch
        replay = joint_replay.JointReplay(b, 1, stage34_floor=.12)
        shares, weights = [], []
        with patch.object(joint_replay, "draw", wraps=joint_replay.draw) as draw, NoScalarReads():
            for _ in range(12):
                w = replay.sample(self.buffer, self.motion)
                shares.append(self.motion.clip_stage[w["f"][:, 0]] >= 3)
                weights.append(w["importance"][:, 0])
        counts = [b // 2] + [call.args[1] for call in draw.call_args_list[:3]]
        self.assertEqual(sum(counts), b)
        self.assertTrue(all(n % 2 == 0 for n in counts))
        self.assertEqual(counts[-1], 122)
        share, weight = torch.stack(shares), torch.stack(weights)
        self.assertTrue(share[:, -counts[-1]:].all())
        self.assertGreater(share.float().mean(), share[:, :b // 2].float().mean() + .09)
        self.assertAlmostEqual(weight.mean().item(), 1., delta=.015)
        self.assertAlmostEqual((weight * share).mean().item(), .02, delta=.004)

    def test_empty_stratum(self):
        self.motion.clip_stage.zero_()
        self.buffer.data["contact"].zero_()
        replay = joint_replay.JointReplay(self.batch, 1, stage34_floor=.12)
        with NoScalarReads():
            w = replay.sample(self.buffer, self.motion)
        torch.testing.assert_close(w["importance"], torch.ones(self.batch, 1))
        self.assertGreater(w["f"][-122:].unique().numel(), 40)


class StudentDepth(unittest.TestCase):
    def test_corruption(self):
        torch.manual_seed(37)
        depth = torch.full((512, 1, 18, 32), .5, dtype=torch.float16)
        rng = torch.get_rng_state()
        self.assertIs(corrupt_student_depth(depth, 0.), depth)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        with NoScalarReads():
            aug = corrupt_student_depth(depth, .5)
        self.assertEqual((aug.shape, aug.dtype), (depth.shape, depth.dtype))
        self.assertTrue((depth == .5).all())
        self.assertTrue(((aug >= 0.) & (aug <= 1.)).all())
        changed = (aug != depth).flatten(1).any(1)
        self.assertAlmostEqual(changed.float().mean().item(), .5, delta=.07)
        self.assertTrue((aug[changed] == 0.).any())
        self.assertTrue((aug[changed] == 1.).any())
        compiled = torch.compile(corrupt_student_depth, fullgraph=True, backend="eager")
        torch.set_rng_state(rng)
        self.assertTrue(torch.equal(compiled(depth, .5), aug))

    @torch.no_grad()
    def test_alignment_keeps_clean_teacher_action(self):
        torch.manual_seed(23)
        teacher = TriLatentPolicy(variant=P2_VARIANT)
        policy = TriLatentPolicy(variant=P2_VARIANT, with_commands=True)
        body = torch.randn(4, 10, 99)
        priv = torch.randn(4, teacher.priv_norm.mean.numel())
        priv[:, teacher.presence_index] = 1.
        cmd = torch.zeros(4, 7)
        cmd[:, 4] = 1.
        depth = torch.rand(4, 1, 18, 32)
        corrupted = corrupt_student_depth(depth, 1.)
        actions = []
        teacher.actor.register_forward_hook(lambda module, args, out: actions.append(out.clone()))
        for shared in (True, False):
            actions.clear()
            inputs = policy, teacher, body, depth, cmd, priv, 1.
            clean = command_alignment(*inputs, shared_depth=shared)
            actual = command_alignment(*inputs, shared_depth=shared, student_depth_input=corrupted)
            self.assertEqual(len(actions), 4)
            self.assertTrue(torch.equal(actions[0], actions[2]))
            self.assertFalse(torch.equal(clean[0], actual[0]))
            encoded = (teacher if shared else policy).encode_depth(corrupted)
            torch.testing.assert_close(actual[0], policy.encode_cmd(body, encoded, cmd))
            expected_cos = torch.nn.functional.cosine_similarity(encoded, teacher.encode_depth(depth))
            torch.testing.assert_close(actual[-1], expected_cos)
            self.assertFalse(torch.equal(actual[-1], clean[-1]))
            torch.testing.assert_close(actual[3], (actions[3] - actions[0]).square().mean(-1), atol=0., rtol=0.)

    def test_fit_cmd_mirrors_before_augmentation(self):
        torch.manual_seed(47)
        tri = TriLatentUpdates.__new__(TriLatentUpdates)
        n = 8
        tri.args = NS(wm_batch=n, hist=10, cmd_action_weight=1., student_depth_aug_prob=.8)
        tri.policy = tri.teacher = TriLatentPolicy(variant=P2_VARIANT, with_commands=True).requires_grad_(False)
        tri.mirror = NS(carry_body=lambda x: x, contact_perm=[1, 0, 3, 2])
        tri.command_scale = torch.ones(256)
        tri.command_metrics, tri.command_nonfinite = torch.zeros(6), torch.zeros((), dtype=torch.long)
        tri.decoders = NS(cmd_aux_head=torch.nn.Linear(256, 17))
        tri.command_supervision = tri._command_supervision
        tri._command_labels = Mock(return_value=(torch.ones(n, 25), torch.ones(n, tri.policy.priv_norm.mean.numel())))
        depth = torch.full((n, 1, 18, 32), .25)
        visible = torch.ones(n, dtype=torch.bool)
        valid = torch.arange(n) < n - 1
        rows = dict(body=torch.zeros(n, 10, 99), depth=depth, mirror_depth=1. - depth, cmd=torch.zeros(n, 7),
                    contact0=torch.zeros(n, 4), visible=visible, mirror_visible=visible, ep_step=torch.ones(n),
                    sample_mask=valid)
        buffer = Mock()
        buffer.sample_commands.return_value = rows
        params = list(tri.decoders.cmd_aux_head.parameters())
        optimizer = torch.optim.SGD(params, lr=.001)
        expected = depth.clone()
        expected[1::2] = .75
        expected[-1] = 0.
        rng = torch.get_rng_state()
        augmented = clean_rows(corrupt_student_depth(expected, .8), valid)
        torch.set_rng_state(rng)
        with patch.object(tri.teacher, "encode_depth", wraps=tri.teacher.encode_depth) as encode, NoScalarReads():
            tri.fit_cmd(buffer, optimizer, params)
        self.assertEqual(encode.call_count, 2)
        self.assertTrue(torch.equal(encode.call_args_list[0].args[0], expected))
        self.assertTrue(torch.equal(encode.call_args_list[1].args[0], augmented))
        self.assertTrue(tri.command_metrics.isfinite().all())

    def test_cli_validation_and_resume(self):
        resolve = test_v4_step0_s1.TrainingOptions.resolve
        self.assertEqual(resolve([])["args"].student_depth_aug_prob, 0.)
        saved = dict(student_depth_aug_prob=.8, stage3_wm_lr_min=1.5e-5, stage3_critic_lr_min=3e-5,
                     rung3_a_drop_max=.045, stage3_wm_norm_all=True, v4_stage3_deploy_rank=True,
                     joint_replay_stage34_floor=.12, place_table_clearance_m=.001)
        resume = ["--resume=last.pt"]
        restored = resolve(resume, saved)["args"]
        self.assertEqual({key: getattr(restored, key) for key in saved}, saved)
        override = resolve(resume + ["--student_depth_aug_prob=0"], saved)["args"]
        self.assertEqual(override.student_depth_aug_prob, 0.)
        for bad in (-.1, .801, math.inf, math.nan):
            with self.subTest(bad=bad), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    resolve([f"--student_depth_aug_prob={bad}"])
                with self.assertRaises(SystemExit):
                    resolve(resume, dict(student_depth_aug_prob=bad))


if __name__ == "__main__":
    unittest.main()
