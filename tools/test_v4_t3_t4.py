"""CPU contracts for the optional depth encoder, actor LayerNorm and deploy ROI."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from blinkmimic import networks
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.carry_gate import CarryGateProbe
from blinkmimic.table_geom import SLAB_HZ
from blinkmimic.teacher_route_a import freeze_teacher_backbones
from blinkmimic.tri_latent import (
    P0_VARIANT, P2_VARIANT, REL_ROOT_FRAMES, ROI_METRICS, DepthEncoderV4, ReconstructionHeads,
    TriLatentPolicy, depth_geometry_errors, masked_mean, perturb_depth_v4, policy_arch_options, roi_geometry_errors,
)
from blinkmimic.tri_training import TriLatentUpdates, frozen_command_modules, inherit_p2_policy
from tools import test_v4_step0_s1

ROOT = Path(__file__).resolve().parents[1]
V4 = dict(v4_depth_encoder=True, v4_actor_layernorm=True)
STUDENT = dict(variant=P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10)
STRESS = dict(bg_patch_prob=1., bg_patches=3, hole_patch_prob=1., hole_patches=2, pixel_drop_prob=.25)


def updates(pi, heads, **kwargs):
    world = networks.WorldModel(29, 33, hidden=(32, 32), object_state=True, causal_visual_dim=64, contact_modes=True)
    return TriLatentUpdates(pi, world, heads, None, None, None, None, NS(tri_actor_input="latent", **kwargs))


def inputs():
    depth = torch.rand(4, 1, 18, 32)
    box = torch.zeros(4, 25)
    box[:, [0, 4, 22]] = 1.
    visible = torch.tensor([True, False, True, False])
    foreground = torch.randint(256, depth.shape, dtype=torch.uint8)
    return (depth, torch.rand_like(depth), box, visible, foreground, ~visible,
            torch.rand(4), torch.rand(4), torch.ones_like(visible))


class Wave6(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(patch.object(networks, "AMP_DTYPE", None))
        torch.manual_seed(42)

    def test_default_parity(self):
        pi = TriLatentPolicy(**STUDENT)
        rng = torch.get_rng_state()
        torch.manual_seed(42)
        explicit = TriLatentPolicy(**STUDENT, v4_depth_encoder=False, v4_actor_layernorm=False)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(list(pi.state_dict()), list(explicit.state_dict()))
        torch.testing.assert_close(pi.state_dict(), explicit.state_dict(), atol=0, rtol=0)
        self.assertFalse(hasattr(pi, "roi_head"))
        self.assertIsInstance(pi.actor[1], nn.ELU)
        self.assertEqual(policy_arch_options(pi.state_dict()), dict.fromkeys(V4, False))
        self.assertEqual(pi.depth_encoder[5].in_features, 48 * 18 * 32)
        data = inputs()
        depth, clean, box, visible, fg, table, pelvis, ankle, place = data
        d = pi.depth_norm(depth.flatten(1)).view_as(depth)
        z = pi.depth_ln(pi.depth_encoder(d.contiguous(memory_format=torch.channels_last))).tanh()
        self.assertTrue(torch.equal(z, explicit.encode_depth(depth)))
        heads = ReconstructionHeads(10, P2_VARIANT)
        tri = updates(pi, heads)
        weight = 1 + fg.float() * (4. / 255)
        expected = (weight * (heads.reconstruct_depth(z) - clean).abs()).sum() / weight.sum()
        errors, valid = depth_geometry_errors(heads.depth_box_head(z), box, visible, table, pelvis, ankle, place, SLAB_HZ)
        geo = masked_mean(errors, valid)
        rng = torch.get_rng_state()
        recon, geom = tri._depth_supervision(*data)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(recon, expected))
        self.assertTrue(torch.equal(geom, (geo * torch.tensor([1., 1., .1, 1., 1.])).sum()))
        self.assertTrue(torch.equal(tri.depth_metrics, torch.cat((geo, valid.sum(0), expected[None]))))

    def test_mask_attention_and_losses(self):
        pi = TriLatentPolicy(variant=P2_VARIANT, v4_depth_encoder=True)
        enc = pi.depth_encoder
        self.assertIsInstance(enc, DepthEncoderV4)
        self.assertFalse({"grid_x", "grid_y"}.intersection(enc.state_dict()))
        self.assertEqual(enc.proj[0].in_features, 1955)
        pi.depth_norm.mean.fill_(.3)
        data = inputs()
        depth, clean, box, visible, fg, table, pelvis, ankle, place = data
        depth[:, :, 0, :5] = torch.tensor([0., 1., .04, .985, .5])
        seen = []
        with enc.register_forward_pre_hook(lambda m, args: seen.append(args[0])), \
                enc.attn.register_forward_hook(lambda m, args, out: seen.append(out)):
            z = pi.encode_depth(depth[:, 0])
        x, gate = seen
        self.assertTrue(x.is_contiguous(memory_format=torch.channels_last))
        self.assertEqual(x.shape, (4, 2, 18, 32))
        self.assertTrue((x[:, :, 0, :4] == 0).all())
        self.assertTrue((x[:, 1, 0, 4] == 1).all())
        self.assertTrue(((gate > 0) & (gate < 1)).all())
        self.assertEqual(z.shape, (4, 64))
        self.assertTrue(torch.equal(z, pi.encode_depth(depth)))
        heads = ReconstructionHeads(10, P2_VARIANT)
        tri = updates(pi, heads, depth_inv_weight=1.25)
        aug = perturb_depth_v4(depth, fg)
        with patch("blinkmimic.tri_training.perturb_depth_v4", return_value=aug):
            recon, geom = tri._depth_supervision(*data)
        weight = .15 + .85 * (clean < .75).float() + fg.float() * (6. / 255)
        torch.testing.assert_close(recon, (weight * (heads.reconstruct_depth(z) - clean).abs()).sum() / weight.sum())
        za = pi.encode_depth(aug)
        inv = (za - z).square().mean() + .5 * (1. - F.cosine_similarity(za, z).mean())
        roi = sum(masked_mean(*roi_geometry_errors(pi.roi_head(view), box, visible, table, pelvis,
                                                  place, SLAB_HZ)).sum() for view in (z, za))
        base = (tri.depth_metrics[:5] * torch.tensor([1., 1., .1, 1., 1.])).sum()
        torch.testing.assert_close(geom, base + 1.25 * inv + .25 * roi)
        (recon + geom).backward()
        for name, param in nn.ModuleList([enc, pi.roi_head, heads.depth_box_head]).named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(param.grad.isfinite().all() and param.grad.abs().sum() > 0, name)

    def test_perturbation(self):
        depth = torch.full((256, 1, 18, 32), .9)
        fg = torch.zeros_like(depth, dtype=torch.uint8)
        fg[..., :16] = 255
        bg = perturb_depth_v4(depth, fg[:, 0], bg_patch_prob=1., hole_patches=0, pixel_drop_prob=0., jitter=False)
        self.assertTrue(torch.equal(bg[..., :16], depth[..., :16]))
        self.assertTrue((bg[..., 16:] != depth[..., 16:]).any())
        jitter = perturb_depth_v4(depth - .85, bg_patches=0, hole_patches=0, pixel_drop_prob=0.)
        self.assertTrue((jitter >= .045).all())

        def stress(image):
            return perturb_depth_v4(image, fg, generator=torch.Generator().manual_seed(7919), **STRESS)

        rng = torch.get_rng_state()
        noisy = stress(depth)
        self.assertTrue(torch.equal(noisy, stress(depth)))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        # Two small cutouts plus 25% dropout remove about 29% of fully valid pixels.
        self.assertAlmostEqual((noisy == 0).float().mean().item(), .29, delta=.015)
        depth[..., ::8] = 0.  # A sensor frame with 12.5% missing returns before stress.
        self.assertGreater((stress(depth) == 0).float().mean(), .35)

    def test_roi_labels(self):
        box = torch.zeros(7, 25)
        box[:, :4] = torch.tensor([1., .3, .4, -.2])
        box[:, 22:] = torch.tensor([.9, 1.2, -.3])
        box[2, 22] = -.1
        box[3, 22] = 1.
        box[4, 0] = 0.
        box[6, 24] = -2.
        visible = torch.arange(7) == 0
        place, table = torch.arange(7) != 1, torch.arange(7) != 5
        pred = torch.zeros(7, 6)
        pred[:, [0, 3]] = 2.
        errors, valid = roi_geometry_errors(pred, box, visible, table, torch.full((7,), .8), place, .05)
        self.assertEqual(len(ROI_METRICS), 6)
        torch.testing.assert_close(errors[0, [1, 2, 4, 5]], torch.tensor([.6, .5, .55, 1.5]))
        self.assertEqual(errors[6, 4], 0.)
        support = torch.tensor([True, False, False, False, False, False, True])
        ones = torch.ones_like(visible)
        self.assertTrue(torch.equal(valid, torch.stack((ones, visible, visible, ones, support, support), -1)))
        self.assertTrue((errors[~valid] == 0).all())
        for idx, target in ((0, visible), (3, support)):
            torch.testing.assert_close(errors[:, idx], F.softplus(torch.where(target, -2., 2.)))

    def test_arch_and_inheritance(self):
        self.assertEqual(REL_ROOT_FRAMES, 5)
        with self.assertRaisesRegex(ValueError, "causal carry"):
            TriLatentPolicy(v4_depth_encoder=True)
        self.assertIsInstance(TriLatentPolicy(v4_actor_layernorm=True).body_encoder[1], nn.LayerNorm)
        pi = TriLatentPolicy(**STUDENT, **V4)
        for module in (pi.priv_encoder, pi.actor, pi.cmd_encoder, pi.hat_rel):
            self.assertIsInstance(module[1], nn.LayerNorm)
            self.assertIsInstance(module[2], nn.ELU)
        self.assertEqual(pi.hat_rel[-1].out_features, 30)
        args = NS()
        state = pi.state_dict()
        inherit_p2_policy(args, {"pi": state})
        self.assertEqual(vars(args), V4)
        self.assertEqual(policy_arch_options(state), V4)
        for key in V4:
            with self.assertRaisesRegex(ValueError, key):
                inherit_p2_policy(NS(), dict(args={key: False}, pi=state))
            with self.assertRaisesRegex(ValueError, key):
                inherit_p2_policy(NS(**{key: True}), dict(pi={}))

    def test_carry_gate_snapshot(self):
        probe = CarryGateProbe.__new__(CarryGateProbe)
        probe.hist, probe.device = 10, "cpu"
        probe.models, probe.graphs, probe.long_probe = {}, {}, None
        for arch in (V4, {}):
            with self.subTest(arch=arch):
                source = TriLatentPolicy(**STUDENT, **arch)
                snapshot = probe._snapshot(source, True)
                self.assertEqual(list(snapshot.state_dict()), list(source.state_dict()))
                torch.testing.assert_close(snapshot.state_dict(), source.state_dict(), atol=0, rtol=0)

    def test_cli(self):
        resolve = test_v4_step0_s1.TrainingOptions.resolve
        resume = ["--resume=last.pt"]
        args = resolve(resume + ["--student_depth_dropout=.2"], dict(**V4, depth_inv_weight=2.))["args"]
        self.assertEqual((args.v4_depth_encoder, args.v4_actor_layernorm, args.depth_inv_weight,
                          args.student_depth_dropout), (True, True, 2., .2))
        for flag in ("--student_depth_dropout=.51", "--depth_inv_weight=nan", "--depth_inv_weight=5.1",
                     "--student_depth_dropout=inf", "--v4_actor_layernorm", "--v4_depth_encoder"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    resolve([flag])
                with self.assertRaises(SystemExit):
                    resolve(resume + [flag], {})

    def test_clip_and_freeze(self):
        for variant in (P0_VARIANT, P2_VARIANT):
            pi = TriLatentPolicy(variant=variant, v4_depth_encoder=True)
            heads = ReconstructionHeads(10, variant, v4_depth_encoder=True)
            tri = updates(pi, heads)
            replay = ReplayBuffer(2, 2, "cpu", 29, 33, object_state=True, tri_latent=True,
                                  tri_variant=variant, v4_depth_encoder=True)
            self.assertIn("foreground1", replay.fields)
            self.assertTrue(tri.supervise_depth)
            modules = (tri.world, pi.priv_encoder, pi.priv_ln, pi.depth_encoder, pi.depth_ln, pi.roi_head, heads)
            tri.validate_wm_clip_params([p for m in modules for p in m.parameters()])
            self.assertTrue(set(pi.roi_head.parameters()).issubset(tri.depth_clip_params))
            self.assertIn(pi.roi_head, frozen_command_modules(pi, heads))
            freeze_teacher_backbones(pi)
            self.assertFalse(pi.roi_head.training or any(p.requires_grad for p in pi.roi_head.parameters()))
            frozen = updates(pi, heads, freeze_teacher_backbones=True)
            frozen.validate_wm_clip_params([*frozen.world.parameters(), *heads.parameters()])

    def test_student_dropout_isolation(self):
        tri = TriLatentUpdates.__new__(TriLatentUpdates)
        tri.student_depth_dropout = .5
        z, delayed = torch.ones(2, 64), torch.full((2, 64), .4)
        tri.policy, tri.teacher = Mock(), Mock()
        tri.policy.act_dual.return_value = tri.policy.command_encoded.return_value = z
        tri.teacher.act_encoded.return_value = z
        tri._causal_transition = Mock(return_value=())
        with patch("torch.rand", return_value=torch.zeros(2, 1)):
            tri._causal_alternating_step(None, z, z, z, None, None, None, None,
                                         torch.tensor([False, True]), None, with_oracle=True, policy_z=delayed)
            torch.testing.assert_close(tri.policy.act_dual.call_args.args[1], torch.stack((delayed[0], z[1] * 0)))
            self.assertTrue(torch.equal(tri.teacher.act_encoded.call_args.args[1], delayed))
            self.assertTrue(torch.equal(tri._causal_transition.call_args.args[5], z))
            tri._causal_student_step(None, z, z, None, None, None, None, None, policy_z=delayed)
            self.assertTrue((tri.policy.command_encoded.call_args.args[1] == 0).all())
            self.assertTrue(torch.equal(tri._causal_transition.call_args.args[5], z))

    def test_onnx_roundtrip(self):
        from deploy.config import Q0
        from deploy.controller.onnx_runner import OnnxRunner
        from deploy.export import export_student_onnx as export

        pi = TriLatentPolicy(**STUDENT, **V4).eval()
        with tempfile.TemporaryDirectory() as directory:
            ckpt, graph = Path(directory) / "student.pt", Path(directory) / "student.onnx"
            torch.save(dict(pi=pi.state_dict(), args=V4, iteration=11), ckpt)
            with patch.object(sys, "argv", ["export", "--ckpt", str(ckpt), "--out", str(graph)]):
                export.main()  # Includes 64 FP32 samples and a strict 1e-5 check for each output.
            runner = OnnxRunner(graph)
            self.assertEqual(runner.output_names, ["actions", "latent_z_b", "roi"])
            self.assertTrue(runner.has_roi)
            meta = runner.session.get_modelmeta().custom_metadata_map
            for name in (*V4, "has_roi_head"):
                self.assertTrue(json.loads(meta[name]))
            state = NS(q=Q0, qd=np.zeros(29), gyro=np.zeros(3), quat=np.array([1., 0., 0., 0.]))
            depth = NS(image=next(export.samples())[1])
            cmd = np.zeros(10, np.float32)
            cmd[3] = 1.  # ROI still sees the ungated image during free movement.
            self.assertEqual(len(runner.step(state, depth, cmd)), 3)
            self.assertEqual(runner.last_roi.shape, (6,))
            probs = runner.last_roi[[0, 3]]
            self.assertTrue(((probs >= 0.) & (probs <= 1.)).all())
            with torch.no_grad():
                expected = pi.predict_roi(pi.encode_depth(torch.from_numpy(depth.image)))
            np.testing.assert_allclose(runner.last_roi, expected[0].numpy(), rtol=0, atol=1e-5)
            runner.reset()
            self.assertIsNone(runner.last_roi)

    def test_pinned_source(self):
        path = ROOT / "src/blinkmimic/box_carry.py"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "807f9914abfdea87a0dea919da124228308a4e017dc8fbbb594d242a78cb684d")


if __name__ == "__main__":
    unittest.main()
