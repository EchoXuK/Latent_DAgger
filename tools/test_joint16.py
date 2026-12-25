"""CPU contracts for the from-scratch joint foot/wrist teacher."""
import contextlib
import io
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from blinkmimic.box_carry import task_robot
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.dr import XiLayout
from blinkmimic.joint_replay import JointReplay, mode_counts, proposals, window_events
from blinkmimic.kinematics import Kinematics
from blinkmimic.networks import WorldModel, contact_mode_id, joint_contact_loss
from blinkmimic.tri_latent import P2_VARIANT, tri_world_kwargs
from blinkmimic.tri_training import scaled_latent_losses

if __package__:
    from .test_phase1_routeb import ROOT, cli
    from .test_tri_latent import load_entrypoint_functions
else:
    from test_phase1_routeb import ROOT, cli
    from test_tri_latent import load_entrypoint_functions


def bits(ids):
    return ((ids[..., None] >> torch.arange(3, -1, -1)) & 1).bool()


class JointDynamics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
        self.kin = Kinematics(robot, "cpu")
        self.layout = XiLayout(robot, "cpu")
        self.model = self.world()
        n = 16
        v = torch.zeros(n, 3)
        p = v + torch.tensor([0., 0., .76])
        R = torch.eye(3).repeat(n, 1, 1)
        q = torch.tensor(robot.default_joint_pos_list()).repeat(n, 1)
        self.state = (p, R, v, v, q, q * 0, p + torch.tensor([.25, 0., 0.]), R, v, v)
        self.scene = torch.zeros(n, 10)
        self.scene[:, 0], self.scene[:, 1:4] = 1., .12
        self.inputs = (self.state, torch.randn_like(q), torch.randn_like(q), torch.zeros(n, self.layout.dim), self.scene)

    def world(self, sd=None):
        options = tri_world_kwargs(P2_VARIANT, self.kin, wm_weights=sd)
        if sd is None:
            options["joint_contact_modes"] = True
        return WorldModel(29, self.layout.dim, use_prev_action=True, hidden=(32, 32), object_state=True,
                          structured=True, **options)

    def test_all_labels_mirror_and_ce(self):
        ids = torch.arange(16)
        labels = bits(ids)
        present = self.scene[:, 0].bool()
        torch.testing.assert_close(contact_mode_id(labels, present), ids)
        torch.testing.assert_close(contact_mode_id(labels, ~present), ids // 4 * 4)
        perm = [1, 0, 3, 2]
        mirrored = contact_mode_id(labels[:, perm], present)
        self.assertEqual(mirrored.tolist(), [0, 2, 1, 3, 8, 10, 9, 11, 4, 6, 5, 7, 12, 14, 13, 15])
        logits = torch.eye(16) * 60.
        self.assertLess(joint_contact_loss(logits, labels, present).max().item(), 1e-6)
        margins, wrist = self.model.contact_probabilities(logits)
        torch.testing.assert_close(margins, labels.float())
        torch.testing.assert_close(wrist, torch.eye(4).repeat(4, 1))

    def test_mixture_and_no_box(self):
        m = self.model
        self.assertIsNone(m.wrist_dynamics_head)
        modes, scores = torch.randn(16, 82) * .02, torch.randn(16)
        with torch.no_grad():
            m.dynamics_head.bias.copy_(modes.flatten())
            m.wrist_head[-1].bias.copy_(scores)
        self.scene[8:, 0] = 0
        state, logits = m.step_carry(*self.inputs)
        self.assertTrue(logits.isfinite().all())
        expected = torch.stack([scores.softmax(0) @ modes] * 8 + [scores[::4].softmax(0) @ modes[::4]] * 8)
        torch.testing.assert_close(state, m._next_state(self.state, expected, self.scene))
        p, wrist = m.contact_probabilities(logits)
        torch.testing.assert_close(wrist[8:, 0], torch.ones(8))
        torch.testing.assert_close(p[8:, 2:], torch.zeros(8, 2))
        state2, feet = m.step_c(*self.inputs)
        torch.testing.assert_close(state2, state)
        torch.testing.assert_close(feet.sigmoid(), p[:, :2])
        target = bits(torch.arange(16))
        ce = joint_contact_loss(logits, target, self.scene[:, 0].bool())
        torch.testing.assert_close(ce[8:], -scores[::4].log_softmax(0)[torch.arange(8, 16) // 4])
        ce.sum().backward()
        self.assertTrue(m.wrist_head[-1].bias.grad.isfinite().all())

    def test_physics_gradients_and_reload(self):
        m = self.model
        with torch.no_grad():
            m.dynamics_head.weight.normal_(std=.005)
            m.wrist_head[-1].weight.normal_(std=.01)
        self.inputs[1].requires_grad_()
        state, logits = m.step_carry(*self.inputs)
        logits.retain_grad()
        loss = sum(s.square().mean() for s in state)
        loss.backward()
        for grad in (self.inputs[1].grad, logits.grad, m.wrist_head[-1].weight.grad):
            self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0.)
        grad = m.dynamics_head.weight.grad.view(16, 82, -1)
        for group in (grad[:, :70], grad[:, 70:]):
            self.assertTrue((group.abs().sum((1, 2)) > 0).all())
        sd = m.state_dict()
        loaded = self.world(sd)
        loaded.load_state_dict(sd, strict=True)
        torch.testing.assert_close(loaded.step_carry(*self.inputs), (state, logits))
        with self.assertRaises(ValueError):
            WorldModel(29, 222, joint_contact_modes=True, wrist_contact_modes=True,
                       object_state=True, contact_modes=True, causal_visual_dim=64)

    def test_compiled_latent_step(self):
        z = torch.randn(16, 64)
        expected = self.model.step_latent(*self.inputs, z)
        compiled = torch.compile(self.model.step_latent, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(*self.inputs, z), expected)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.buffer = b = ReplayBuffer(10, 2, "cpu", 29, 222, object_state=True, tri_latent=True,
                                       tri_variant=P2_VARIANT, mirror_depth=True)
        b.size, b.ptr = 10, 8
        b.use_device_ptr(device_size=True)
        b.data["ep_step"].fill_(3)
        b.data["f"][:, 0] = 1
        self.motion = SimpleNamespace(scene=lambda f: f[:, None].float())
        self.rows = b._row(torch.arange(10))

    def test_mixture_weights_and_cap(self):
        counts = torch.zeros(128, 16)
        events = torch.zeros(128, 8)
        for q in proposals(counts, events):
            torch.testing.assert_close(q, torch.full_like(q, 1 / 128))
        counts[:, 15] = 8
        counts[0, 6], counts[0, 15] = 8, 0
        events[-1, 1] = 1
        mode, change, q = proposals(counts, events)
        self.assertGreater(mode[0], mode[1])
        self.assertGreater(change[-1], change[0])
        for p in (mode, change, q):
            self.assertTrue((p >= 0.).all() and (p <= 8 / 128).all())
            torch.testing.assert_close(p.sum(), torch.tensor(1.))
        importance = 1 / (128 * q)
        self.assertTrue((importance <= 2.).all())
        # Exact expectation of the three fixed-size strata on a nonconstant per-window objective.
        y = torch.arange(128).float().square()
        expected = .5 * (importance * y).mean() + .25 * ((mode + change) * importance * y).sum()
        torch.testing.assert_close(expected, y.mean())
        with self.assertRaises(ValueError):
            JointReplay(12, 8)

    def test_real_ring_masks_and_side_specific_events(self):
        b, r = self.buffer, self.rows
        b.data["contact"][r] = bits(torch.tensor([0, 9, 6, 15, 1, 2, 4, 8, 3, 7]))[:, None]
        b.data["cut"][r[2], 0] = True
        b.data["force_active"] = torch.zeros_like(b.data["cut"])
        b.data["force_active"][r[1], 1] = True
        mode, events = window_events(b, self.motion, torch.tensor([0, 0]), torch.tensor([0, 1]), 4)
        self.assertEqual(mode.tolist(), [[0, 9, 6, -1], [-1] * 4])
        self.assertEqual(events.tolist(), [[1, 1, 1, 1, 1, 0, 0, 1], [1, 0, 0, 0, 0, 0, 0, 0]])
        b.data["ep_step"][r[4], 0] = 0
        mode, events = window_events(b, self.motion, torch.tensor([3]), torch.tensor([0]), 2)
        self.assertEqual(events.sum(), 0)
        self.assertEqual(mode_counts(mode).sum(), 2)

    def test_materialization_mirroring_and_unique_counts(self):
        b = self.buffer
        b.data["contact"][:, :, :] = True
        b.data["depth"].fill_(2.)
        b.data["mirror_depth"].fill_(3.)
        replay = JointReplay(32, 8)
        w = replay.sample(b, self.motion)
        modes, events, picks, weights, age, env = replay.last
        self.assertEqual(len(w["clean1"]), 16)
        self.assertEqual(len(w["s"]), 32)
        self.assertEqual(picks[:16].tolist(), list(range(16)))
        self.assertTrue((w["depth0"][1::2] == 3).all() and (w["depth0"][::2] == 2).all())
        q = proposals(mode_counts(modes), events)[2]
        torch.testing.assert_close(w["importance"][:, 0], 1 / (128 * q[picks]))
        stats = replay.diagnostics(b.N)
        self.assertTrue(0 < stats["ess"] <= 32.)
        expected = {int(t) + j for t, e in zip(age, env) if e == 0 for j in range(8)}
        self.assertEqual(stats["unique_modes"][15], len(expected))
        self.assertGreater(stats["drawn_modes"][15], len(expected))
        self.assertFalse(b.data["depth"].eq(3).any())

    def test_weighted_robot_box_and_depth(self):
        norm = SimpleNamespace(std=lambda: torch.ones(12))
        world = SimpleNamespace(robot_out_dim=12, inc_norm=norm, box_inc_norm=norm,
                                state_error=lambda pred, _: pred)
        wm_error = load_entrypoint_functions("train", ["_wm_err"], torch=torch, wm=world,
                                             args=SimpleNamespace(freeze_box_weight=False),
                                             ERR_FLOOR=torch.zeros(12), OBJECT_STATE=True,
                                             decode_state=lambda x: x)["_wm_err"]
        error = torch.zeros(3, 2, 24)
        error[:, :, :12] = torch.tensor([[1.], [2.], [3.]])[:, :, None]
        error[:, :, 12:] = torch.tensor([[4.], [5.], [6.]])[:, :, None]
        valid = torch.tensor([[1., 0.], [1., 1.], [1., 0.]])
        weights = torch.tensor([[.25], [1.5], [2.]])
        scene = torch.tensor([[1.], [1.], [0.]])
        value, _ = wm_error(error, error, valid * weights, scene)
        robot = .25 + 4 * 3 + 9 * 2
        box = (.25 * 16 + 3 * 25) / 3.25 * 5.25
        self.assertAlmostEqual(value.item(), (robot + box) / 3, places=4)
        without_box, _ = wm_error(error, error, valid * weights, scene * 0)
        self.assertAlmostEqual(without_box.item(), robot / 3, places=5)
        latent = scaled_latent_losses(error, error * 0, torch.ones(24), valid, (12, 12), weights)
        self.assertAlmostEqual(latent[0].item(), robot / 3, places=5)


class ExperimentTests(unittest.TestCase):
    def test_resume_shell_preserves_joint_sampler(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = vars(cli(("--task box_carry --policy_mode tri_latent --tri_variant direct_body_p2 "
                            "--wm_joint_contact_modes --wrist_sampling joint_importance "
                            "--num_envs 4096 --wm_batch 2048 --wm_window 8 --iterations 5").split()))
            torch.save(dict(args=cfg), root / "last.pt")
            wrapper = root / "wrapper"
            wrapper.write_text('#!/bin/bash\nif [[ $1 == -c ]]; then exec "$INTERPRETER" "$@"; fi\n'
                               'shift 3\nprintf "%s\\n" "$@"\n')
            wrapper.chmod(0o700)
            env = dict(os.environ, PYTHON=str(wrapper), INTERPRETER=sys.executable)
            result = subprocess.check_output(["bash", "scripts/train.sh", str(root / "check"), "--resume",
                                              str(root / "last.pt"), "--iterations", "6"], env=env, text=True, cwd=ROOT)
            args = cli(result.splitlines())
            self.assertTrue(args.wm_joint_contact_modes)
            self.assertEqual((args.wrist_sampling, args.iterations), ("joint_importance", 6))

    def test_configuration_guards(self):
        base = "--task box_carry --policy_mode tri_latent --tri_variant direct_body_p2".split()
        flags = "--wm_joint_contact_modes --wrist_sampling joint_importance".split()
        opts = cli(base + flags)
        self.assertTrue(opts.wm_joint_wrist_contact)
        self.assertFalse(cli([]).wm_joint_contact_modes)
        for bad in (flags[:1], flags[1:], *[flags + x.split() for x in (
                "--wm_wrist_contact_modes", "--wm_batch 12", "--wm_window 0", "--warmup_steps 2",
                "--student_mode alternating", "--warm_start_ckpt legacy.pt", "--freeze_teacher_backbones",
                "--teacher_ckpt old.pt", "--teacher_warmup_gate", "--tri_variant direct_body_p1")]):
            with self.subTest(bad=bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli(base + bad)

    def test_launcher_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "logs").mkdir()
            script = root / "scripts/train_teacher_joint16.sh"
            shutil.copy(ROOT / "scripts" / script.name, script)
            shutil.copy(ROOT / "scripts/presets.sh", root / "scripts")
            (root / "scripts/train.sh").write_text(
                'source scripts/presets.sh\n'
                'echo "$1"\n'
                'echo "${PRESET[$3]}"\n'
                'shift 3\n'
                'printf "%s\\n" "$@"\n')

            def run(*argv, **extra):
                env = dict(os.environ, GPU_ID="1", MODE="train", OUT_DIR="")
                return subprocess.run([script, *argv], cwd=root, env=env | extra, text=True, capture_output=True)

            flag = "--confirm-registered"
            self.assertEqual(run().returncode, 2)
            for kw in (dict(GPU_ID="1,2"), dict(OUT_DIR="logs/stage2a_teacher_s0_v3a"), dict(MODE="bad")):
                self.assertEqual(run(flag, **kw).returncode, 2)
            for mode, it, warm, name in (("smoke", 10, 1, "smoke10"), ("train", 8000, 400, "s0")):
                result = run(flag, MODE=mode)
                self.assertEqual(result.returncode, 0, result.stderr)
                dest, preset, *extra = result.stdout.splitlines()
                self.assertEqual(dest, f"logs/teacher_joint16_{name}")
                a = cli(shlex.split(preset) + extra)
                self.assertEqual((a.iterations, a.wm_only_iters), (it, warm))
                self.assertEqual(a.lr_decay_iters, 8000)
                self.assertEqual((a.num_envs, a.wm_batch, a.wm_window), (4096, 2048, 8))
                self.assertEqual((a.wm_lag_mode, a.wrist_sampling), ("layer2_structural", "joint_importance"))
                self.assertEqual((a.teacher_hold_scale, a.teacher_nonboth_add, a.teacher_pd_scale), (1.5, .6, 1.))
                self.assertTrue(a.wm_joint_contact_modes and a.wm_joint_wrist_contact)
                self.assertFalse(a.wm_wrist_contact_modes or a.freeze_teacher_backbones or a.teacher_warmup_gate
                                 or a.resume or a.warm_start_ckpt)
                self.assertEqual(run(flag, MODE=mode).returncode, 2)


if __name__ == "__main__":
    unittest.main()
