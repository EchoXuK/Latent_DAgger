"""CPU regressions for all-stage gait, table-conditioned dynamics and wrist gradients."""

import contextlib
import hashlib
import io
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from blinkmimic.alternating import GateController
from blinkmimic.box_carry import BOX_FEATURE_DIM, task_robot
from blinkmimic.deploy_gate import _check_weights, _paired_rollout, resolve_teacher_wm_ref
from blinkmimic.dr import XiLayout
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import RewardCfg, flatten_state, gait_terms
from blinkmimic.mirror import Mirror
from blinkmimic.networks import RunningNorm, WorldModel
from blinkmimic.rotations import so3_exp
from blinkmimic.table_geom import (
    WM_TABLE_FEATURE_DIM, WM_TABLE_PACKED_DIM, mirror_packed_table_meta, pack_table_meta,
    scene_tables, table_meta_features,
)
from blinkmimic.teacher_route_a import bounded_hinge
from blinkmimic.tri_latent import P2_VARIANT, p2_contact_options, tri_world_kwargs
from blinkmimic.tri_training import TriLatentUpdates, inherit_p2_world
from tools import test_v4_step0_s1
from tools.test_tri_latent import load_entrypoint_functions

ROOT = Path(__file__).resolve().parents[1]


class Gait(unittest.TestCase):
    def test_default_matches_original(self):
        cfg = RewardCfg()
        self.assertFalse(cfg.v4_all_stage_gait)
        stage = torch.arange(5).repeat(2)
        rng = torch.Generator().manual_seed(31)
        z, contacts, ref, ref_z = torch.rand(4, 10, 2, generator=rng).unbind()
        velocity = torch.randn(10, 2, 2, generator=rng) * .1
        weight = torch.rand(10, generator=rng)
        support = contacts.clamp(0., 1.)
        slip = weight * (support.square() * (torch.exp(-velocity.square().sum(-1) / cfg.slip_std**2) - 1.)).mean(-1)
        phase = -weight * (contacts - ref).square().mean(-1)
        swing = 1. - support
        for stop in (None, torch.arange(10) >= 5):
            live = torch.ones_like(stage, dtype=torch.bool) if stop is None else ~stop
            walk = (stage == 3) & live
            mask = torch.where(walk[:, None], swing * (1. - ref), swing)
            low = bounded_hinge((cfg.sole_clearance - z) / .020)
            for reference in (None, ref_z):
                upper = cfg.max_sole_clearance
                if reference is not None:
                    upper = (reference + .030).clamp_min(upper)
                high = bounded_hinge((z - upper) / .050)
                clear = torch.where((stage < 4) & live, -cfg.w_clear * (mask * low).mean(-1), 0.)
                clear += torch.where(walk, -cfg.w_high_kick * (swing * high).mean(-1), 0.)
                got = gait_terms(cfg, z, velocity, contacts, ref, stage, weight, stop, ref_sole_z=reference)
                for actual, expected in zip(got, (slip, clear, torch.where(walk, phase, 0.))):
                    self.assertTrue(torch.equal(actual, expected))

    def test_carry_high_low_phase_and_gradient(self):
        cfg = RewardCfg(v4_all_stage_gait=True, carry_gait_phase_scale=.3)
        stage = torch.arange(5).repeat(2)
        stop = torch.arange(10) >= 5
        contacts = torch.full((10, 2), .25, requires_grad=True)
        ref = torch.ones_like(contacts)
        for height in (0., .28):
            z = torch.full_like(contacts, height)
            _, clear, phase = gait_terms(cfg, z, torch.zeros(10, 2, 2), contacts, ref, stage, 2., stop)
            end = 3 if height == 0 else 4
            self.assertTrue((clear[:end] < 0).all())
            self.assertTrue((clear[end:] == 0).all())
            scale = torch.tensor([.3, .3, .3, 1.] + [0.] * 6)
            torch.testing.assert_close(phase, -2. * .75**2 * scale)
            grad, = torch.autograd.grad(phase.sum(), contacts)
            torch.testing.assert_close(grad, 1.5 * scale[:, None].expand_as(grad))


class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
        cls.kin = Kinematics(cls.robot, "cpu")
        cls.mirror = Mirror(cls.robot, {}, "cpu")

    def setUp(self):
        torch.manual_seed(541)
        p = torch.tensor([.3, -.4, .78]).repeat(4, 1)
        v = torch.zeros_like(p)
        q = torch.tensor(self.robot.default_joint_pos_list()).repeat(4, 1)
        self.S = (p, so3_exp(torch.randn(4, 3) * .3), v, v, q, torch.zeros_like(q),
                  p + torch.tensor([.26, .02, .1]), so3_exp(torch.randn(4, 3) * .4), v, v)
        self.scene = torch.tensor([1., .1, .14, .12, .5, -.3, .46, .9, .4, .57]).repeat(4, 1)
        self.meta = replace(scene_tables(self.scene), yaw=torch.randn(4, 2))
        self.meta.slab_half[:, 1, 1] = .15
        self.meta.active[1, 0] = False
        self.meta.pedestal_active[0, 1] = False
        self.packed = pack_table_meta(self.meta)
        self.inputs = self.S, torch.randn_like(q), torch.randn_like(q), torch.randn(4, 3), self.scene

    def world(self, xi_dim=3, **kwargs):
        return WorldModel(29, xi_dim, use_prev_action=True, hidden=(32, 32), structured=True, object_state=True,
                          joint_contact_modes=True, joint_prior_head=True, **tri_world_kwargs(P2_VARIANT, self.kin),
                          **kwargs)

    def test_pack_mirror_mask_and_broadcast(self):
        self.assertEqual(self.packed.shape, (4, WM_TABLE_PACKED_DIM))
        self.assertEqual(WM_TABLE_PACKED_DIM, 16)
        mirror = self.mirror
        reflected = mirror_packed_table_meta(self.packed)
        self.assertTrue(torch.equal(reflected, pack_table_meta(mirror.table_meta(self.meta))))
        self.scene[-1, 0] = 0
        expected = table_meta_features(self.S, self.scene, self.meta)
        self.assertEqual(expected.shape, (4, 20))
        self.assertFalse(expected[-1].any())
        self.assertFalse(expected[1, :10].any())
        self.assertEqual(expected[0, 18], 0.)
        bottom = self.S[6][:, 2] - (self.S[7][:, 2].abs() * self.scene[:, 1:4]).sum(-1)
        torch.testing.assert_close(expected[:3, 19], bottom[:3] - self.meta.top[:3, 1])
        actual = table_meta_features(mirror.state(self.S), mirror.box_scene(self.scene), reflected)
        expected_mirror = expected.clone()
        expected_mirror[:, [2, 7, 12, 17]] *= -1
        torch.testing.assert_close(actual, expected_mirror)
        batched = tuple(x.expand(3, *x.shape) for x in self.S)
        out = table_meta_features(batched, self.scene.expand(3, -1, -1), self.packed)
        torch.testing.assert_close(out, expected.expand(3, -1, -1))

    def test_se2_and_half_turn(self):
        base = table_meta_features(self.S, self.scene, self.meta)
        rotated = replace(self.meta, yaw=self.meta.yaw + math.pi)
        torch.testing.assert_close(table_meta_features(self.S, self.scene, rotated), base)
        angle = .84
        R = so3_exp(torch.tensor([0., 0., angle]))
        shift = torch.tensor([1., -.8, 0.])
        state = list(self.S)
        for i in (0, 6):
            state[i] = state[i] @ R.T + shift
            state[i+1] = R @ state[i+1]
        moved = replace(self.meta, center=self.meta.center @ R.T + shift, yaw=self.meta.yaw + angle,
                        pedestal_center=self.meta.pedestal_center @ R.T + shift)
        scene = torch.cat((self.scene[:, :4], moved.center.flatten(-2)), -1)
        torch.testing.assert_close(table_meta_features(state, scene, moved), base)

    def test_normalizers_and_fallback(self):
        legacy = self.world()
        wm = self.world(table_meta=True)
        self.assertEqual(wm.table_in_dim, WM_TABLE_FEATURE_DIM)
        self.assertEqual(wm.in_dim, legacy.in_dim + 20)
        self.assertIsInstance(wm.table_in_norm, RunningNorm)
        self.assertEqual(wm.table_in_norm.mean.shape, (9,))
        inputs = wm.inputs(*self.inputs, self.packed)
        mask = torch.tensor([True, True, False, False])
        targets = torch.zeros(4, wm.out_dim)
        wm.update_normalizers(inputs, targets, targets, self.scene, mask)
        start = wm.robot_in_dim
        box = inputs[mask, start + 1:start + BOX_FEATURE_DIM]
        tables = inputs[mask, -20:].reshape(-1, 10)
        for norm, selected in ((wm.box_in_norm, box), (wm.table_in_norm, tables[tables[:, 0].bool(), 1:])):
            self.assertEqual(norm.count, len(selected))
            torch.testing.assert_close(norm.mean, selected.mean(0))
            torch.testing.assert_close(norm.var, selected.var(0, unbiased=False))
        self.assertEqual(wm.table_in_norm.count, 3)
        normalized = wm._features(*self.inputs, self.packed)
        self.assertFalse(normalized[1, -20:-10].any())
        saved = {k: v.clone() for k, v in wm.table_in_norm.state_dict().items()}
        inputs[:, -20:] = 0.
        wm.update_normalizers(inputs, targets, targets, self.scene)
        torch.testing.assert_close(wm.table_in_norm.state_dict(), saved, rtol=0, atol=0)
        torch.testing.assert_close(wm.step_carry(*self.inputs), wm.step_carry(
            *self.inputs, table_meta=scene_tables(self.scene)), rtol=0, atol=0)
        torch.testing.assert_close(wm.step(*self.inputs, table_meta=self.packed),
                                   wm.step_carry(*self.inputs, table_meta=self.packed)[0])

    def test_legacy_rng_and_checkpoint_architecture(self):
        with self.assertRaisesRegex(ValueError, "table_meta requires object_state"):
            WorldModel(29, 3, table_meta=True)
        before = torch.get_rng_state()
        legacy = self.world()
        after = torch.get_rng_state()
        torch.set_rng_state(before)
        explicit = self.world(table_meta=False)
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        self.assertFalse(hasattr(legacy, "table_in_norm"))
        torch.testing.assert_close(legacy.state_dict(), explicit.state_dict(), rtol=0, atol=0)
        for enabled, model in ((False, legacy), (True, self.world(table_meta=True))):
            weights = model.state_dict()
            self.assertEqual(p2_contact_options(weights)["table_meta"], enabled)
            options = tri_world_kwargs(P2_VARIANT, self.kin, wm_weights=weights)
            restored = WorldModel(29, 3, True, (32, 32), object_state=True, structured=True, **options)
            restored.load_state_dict(weights, strict=True)
            args = NS(wm_hidden="32,32", wm_structured=True)
            source = dict(args=dict(tri_variant=P2_VARIANT), wm=weights)
            inherit_p2_world(args, source)
            self.assertEqual(args.wm_table_meta, enabled)
            if not enabled:
                args.wm_table_meta = True
                with self.assertRaisesRegex(ValueError, "--wm_table_meta"):
                    inherit_p2_world(args, source)

    def test_deploy_teacher_first_width(self):
        layout = XiLayout(self.robot, "cpu")
        slices = {k: [s.start, s.stop] for k, s in layout.slices.items()}
        cfg = dict(dr_profile="deploy_v1", tri_variant=P2_VARIANT, wm_hidden="32,32", wm_structured=True)
        args = NS(**cfg, migrate_deploy_gate_teacher=None, expected_student_sha256=None,
                  expected_teacher_sha256=None, teacher_ckpt="teacher.pt")
        floor = torch.full((70,), .001)
        for enabled, width, wrong in ((True, 396, 376), (False, 376, 396)):
            with self.subTest(table_meta=enabled):
                wm = self.world(xi_dim=layout.dim, table_meta=enabled)
                weights = wm.state_dict()
                self.assertEqual(weights["in_norm.mean"].numel(), 351)
                self.assertEqual(weights["net.0.weight"].shape[1], width)
                _check_weights(weights, wm.state_dict(), wm_arch_version=2)
                teacher = dict(wm=weights, wm_arch_version=2, pi={str(i): torch.zeros(1) for i in range(37)},
                               xi_slices=slices, args=cfg, iteration=3500)
                with patch("blinkmimic.deploy_gate.file_sha256", return_value="a" * 64):
                    ref = resolve_teacher_wm_ref(args, None, self.robot, layout, wm, floor, fresh_teacher=teacher)
                self.assertEqual(ref["wm_arch_version"], 2)
                self.assertEqual(ref["wm_first_width"], width)

                bad = weights.copy()
                bad["net.0.weight"] = torch.zeros(weights["net.0.weight"].shape[0], wrong)
                with self.assertRaises(ValueError):
                    _check_weights(bad, weights, wm_arch_version=2)
                with self.assertRaisesRegex(ValueError, f"first layer width {width}"):
                    _check_weights(bad, bad, wm_arch_version=2)

    def test_window_mirror_and_compiled_wrist_gradients(self):
        wm = self.world(table_meta=True)
        torch.nn.init.normal_(wm.wrist_head[-1].weight, std=.05)
        tri = TriLatentUpdates.__new__(TriLatentUpdates)
        tri.world, tri.mirror = wm, self.mirror
        tri.motion = NS(table_meta=self.meta, clip_id=torch.arange(4))
        frames = torch.arange(4)
        packed = tri.window_table_meta(frames)
        self.assertTrue(torch.equal(packed[::2], self.packed[::2]))
        self.assertTrue(torch.equal(packed[1::2], mirror_packed_table_meta(self.packed[1::2])))
        tri.world_contact_step = torch.compile(wm.step_carry, backend="eager", fullgraph=True)
        tri.teacher_wrist_contact = True
        for detach in (False, True):
            tri.detach_wrist_state = detach
            _, logits = tri.step_carry_dynamics(*self.inputs, compiled=True, table_meta=packed)
            expected = wm.step_carry(*self.inputs, detach_wrist_state=detach, table_meta=packed)
            torch.testing.assert_close(logits, expected[1])
            # The only path from contact logits to provisional dynamics is wrist_geometry.
            grad, = torch.autograd.grad(logits.square().sum(), wm.dynamics_head.weight, allow_unused=True)
            if detach:
                self.assertIsNone(grad)
            else:
                self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_joint16_table_and_prior_backward(self):
        wm = self.world(table_meta=True)
        torch.nn.init.normal_(wm.wrist_head[-1].weight, std=.03)
        torch.nn.init.normal_(wm.dynamics_head.weight, std=.01)
        for latent in (False, True):
            wm.zero_grad(set_to_none=True)
            packed = self.packed.clone().requires_grad_()
            if latent:
                result = wm.step_latent(*self.inputs, torch.zeros(4, wm.visual_dim),
                                        return_prior=True, table_meta=packed)
            else:
                result = wm.step_carry(*self.inputs, return_prior=True, table_meta=packed)
            outputs = (*result[0], *result[1:])
            self.assertTrue(all(t.isfinite().all() for t in outputs))
            sum(t.square().mean() for t in outputs).backward()
            for name, param in wm.named_parameters():
                if latent or not name.startswith("depth_dynamics."):
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(param.grad.isfinite().all(), name)
            for grad in (wm.wrist_head[-1].weight.grad, wm.prior_head.weight.grad, wm.dynamics_head.weight.grad,
                         wm.net[0].weight.grad[:, -20:], packed.grad[:, 1:7]):
                self.assertGreater(grad.norm(), 0.)
                self.assertTrue(grad.isfinite().all())
            self.assertFalse(packed.grad[1, :8].any())

    def test_paired_rollout_reindexes_tables(self):
        s = flatten_state(self.S)
        cohort = dict(s=s, s1=s.expand(32, -1, -1), scene=self.scene, table_meta=self.packed,
                      xi_n=self.inputs[3], lag=torch.zeros(4),
                      a=self.inputs[1].expand(32, -1, -1), a_prev=self.inputs[2].expand(32, -1, -1))
        valid8 = torch.tensor([True, False, True, True])
        valid32 = torch.tensor([False, False, True, True])

        def carry(state, a, prev, xi, scene, *, table_meta):
            torch.testing.assert_close(table_meta, self.packed[valid8])
            return state, a[:, :4]

        def step(state, a, prev, xi, scene, *, table_meta):
            torch.testing.assert_close(table_meta, self.packed[valid32])
            return state

        world = NS(use_table_meta=True, step_carry=carry, step=step, state_error=WorldModel.increments)
        errors, _ = _paired_rollout(world, cohort, valid8, valid32, "legacy")
        self.assertEqual([len(errors[k]) for k in (8, 32)], [3, 2])


class Stage1Survival(unittest.TestCase):
    def test_model_b_promotion_and_legacy_state(self):
        metrics = dict(cosine=.90, action_rms=.15, physical_survival=.95, survival_50=.78)
        default = GateController()
        self.assertEqual(default.stage1_survival_min, .80)
        for step in (1, 2):
            self.assertEqual(default.observe(step, metrics), "hold")
        self.assertEqual(default.stage, 1)

        gate = GateController(stage1_survival_min=.75)
        self.assertEqual(gate.observe(1, metrics), "hold")
        legacy = gate.state_dict()
        del legacy["stage1_survival_min"]
        self.assertEqual(GateController(**legacy).stage1_survival_min, .80)
        self.assertEqual(gate.observe(2, metrics), "shadow_alignment_passed")
        self.assertEqual(gate.stage, 1.5)

    def test_stage2_threshold(self):
        gate = GateController(stage=2, stage1_survival_min=.75)
        metrics = dict(a_drop=0., real_vs_imag_gap=0., imag_survival_b=.90)
        self.assertEqual(gate.observe(gate.rung_steps, dict(metrics, b_survival_50=.849)), "hold")
        self.assertEqual(gate.observe(2 * gate.rung_steps, dict(metrics, b_survival_50=.85)), "rung_passed")

    def test_cli_and_resume(self):
        resolve = test_v4_step0_s1.TrainingOptions.resolve
        resume = ["--resume=resume.pt"]
        flag = ["--stage1_survival_min=.75"]
        prior = dict(stage1_survival_min=.77)
        for argv, saved, expected in (([], None, .80), (flag, None, .75), (resume, {}, .80),
                                      (resume, prior, .77), (resume + flag, prior, .75)):
            with self.subTest(argv=argv, saved=saved):
                self.assertEqual(resolve(argv, saved)["args"].stage1_survival_min, expected)
        for value in (0, -.1, 1.01, "nan", "inf"):
            invalid = [f"--stage1_survival_min={value}"]
            for argv, saved in ((invalid, None), (resume + invalid, prior),
                                (resume, dict(stage1_survival_min=float(value)))):
                with self.subTest(argv=argv, saved=saved), contextlib.redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(SystemExit):
                        resolve(argv, saved)
                    self.assertIn("--stage1_survival_min must be finite", err.getvalue())


class Integration(unittest.TestCase):
    def test_critic_sync_and_empty_warmup(self):
        sync = Mock()
        scope = load_entrypoint_functions(
            "train", ["warmup_causal_critic"], torch=torch, opt_v=NS(param_groups=[]), start_it=0,
            reward_blend=torch.zeros(()), gate=NS(stage=2, reward_blend=lambda *_: 0.),
            args=NS(student_reward="command", v4_stratified_starts=False), critic_warmup_rollout=lambda: (None, ()),
            critic_update=Mock(return_value=(torch.tensor(1.),)), sync_critic_target=sync)
        scope["warmup_causal_critic"](0)
        sync.assert_not_called()
        sync.side_effect = lambda: self.assertEqual(scope["critic_update"].call_count, 3)
        with contextlib.redirect_stdout(io.StringIO()):
            scope["warmup_causal_critic"](3)
        sync.assert_called_once_with()

    def test_cli_and_resume(self):
        resolve = test_v4_step0_s1.TrainingOptions.resolve
        base = ["--task=box_carry", "--policy_mode=tri_latent", "--tri_variant=direct_body_p2",
                "--wm_joint_contact_modes", "--wrist_sampling=joint_importance"]
        resume = ["--resume=resume.pt"]
        for flags, prior in ((base + ["--wm_table_meta", "--v4_all_stage_gait", "--sugar_gait"], None),
                             (resume + ["--carry_gait_phase_scale=0"], dict(wm_table_meta=True, sugar_gait=True,
                              wm_joint_contact_modes=True, tri_variant=P2_VARIANT, v4_all_stage_gait=True,
                              carry_gait_phase_scale=.7))):
            scope = resolve(flags + ["--contact_reward=.60"], prior)
            args = scope["args"]
            scope["resolve_sugar_gait"](args, prior)
            scope["validate_v4_context"](args, False, True)
            self.assertTrue(args.sugar_gait and args.wm_table_meta and args.v4_all_stage_gait)
            self.assertEqual(args.carry_gait_phase_scale, 0. if prior else .5)
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in (["--wm_table_meta"], base + ["--v4_all_stage_gait", "--no_sugar_gait"],
                          *([f"--carry_gait_phase_scale={v}"] for v in (-.1, 2.1, "inf", "nan"))):
                with self.assertRaises(SystemExit):
                    resolve(flags)
            with self.assertRaises(SystemExit):
                resolve(resume + ["--wm_table_meta"], {})
            scope = resolve(resume + ["--v4_all_stage_gait"], {})
            scope["resolve_sugar_gait"](scope["args"], {})
            with self.assertRaises(SystemExit):
                scope["validate_v4_context"](scope["args"], False, True)

    def test_resume_script(self):
        script = (ROOT / "scripts/train.sh").read_text()
        builder = script.split('saved=$("${python_cmd[@]}" -c \'', 1)[1].split("\n'", 1)[0]
        values = dict(carry_gait_phase_scale=0., table_pen_clearance_m=.004, table_pen_ref_cap_m=.001,
                      stage1_survival_min=.75)
        switches = ("wm_table_meta", "v4_all_stage_gait", "v4_table_clearance")
        for enabled in (True, False):
            args = dict.fromkeys(switches, enabled)
            args.update(tri_variant=P2_VARIANT, student_mode="alternating")
            args.update(values if enabled else dict.fromkeys(values))
            with patch.object(torch, "load", return_value={"args": args}), \
                    patch.object(sys, "argv", ["", "mock.pt", "", ""]), contextlib.redirect_stdout(io.StringIO()) as out:
                exec(builder, {})
            flags = out.getvalue().splitlines()[1:]
            for name in switches:
                self.assertEqual("--" + name in flags, enabled)
            for key, value in values.items():
                self.assertEqual(f"--{key}={value}" in flags, enabled)
                self.assertNotIn(f"--{key}=None", flags)

    def test_box_carry_pin(self):
        digest = hashlib.sha256((ROOT / "src/blinkmimic/box_carry.py").read_bytes()).hexdigest()
        self.assertEqual(digest, "807f9914abfdea87a0dea919da124228308a4e017dc8fbbb594d242a78cb684d")


if __name__ == "__main__":
    unittest.main()
