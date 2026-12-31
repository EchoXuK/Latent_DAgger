"""CPU checks for Route B. No checkpoint or training process is needed."""
import contextlib
import io
import os
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from g1_stand import STATIC_ANCHOR

from blinkmimic import online_cmd as online
from blinkmimic.alternating import cmd_domain_exit, imagined_dagger, teacher_domain_after_step
from blinkmimic.box_carry import DEFAULT_MOTIONS, task_motion, task_robot
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.carry_task import CarryStudentTask
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import CONTROL_DT
from blinkmimic.rotations import so3_exp
from blinkmimic.tri_latent import P2_VARIANT, ReconstructionHeads, TriLatentPolicy

if __package__:
    from .test_tri_latent import load_entrypoint_functions, stage3_update_fixture
else:
    from test_tri_latent import load_entrypoint_functions, stage3_update_fixture

ROOT = Path(__file__).resolve().parents[1]


def cli(argv):
    path = ROOT / "src/blinkmimic/train.py"
    scope = {"__file__": str(path)}
    source = path.read_text().split("if args.migrate_deploy_gate_teacher is not None")[0]
    with patch.object(sys, "argv", ["train", *argv]):
        exec(compile(source, str(path), "exec"), scope)
    return scope["args"]


def compiled(fn, *args, **kwargs):
    expected = fn(*args, **kwargs)
    actual = torch.compile(fn, backend="eager", fullgraph=True)(*args, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return actual


class Launch(unittest.TestCase):
    def test_scripts(self):
        flags = subprocess.check_output(["bash", "-c", 'source scripts/presets.sh; echo "${PRESET[alternating_p2_deploy]}"'],
                                        cwd=ROOT, text=True)
        base = cli(shlex.split(flags))
        self.assertTrue(base.student_track_term)
        self.assertEqual(cli([]).student_local_term_mask, (False,) * 5)
        for i in range(1, 5):
            path = ROOT / f"scripts/train_phase1_r{i}.sh"
            self.assertTrue(os.access(path, os.X_OK))
            subprocess.run(["bash", "-n", path], check=True)
            env = dict(os.environ, GPU_ID="1", TRAINREG_CONFIRMED="0")
            guard = subprocess.run([path], env=env, capture_output=True, text=True)
            self.assertEqual(guard.returncode, 2)
            self.assertIn("--confirm-registered", guard.stderr)
            src = path.read_text()
            self.assertIn(f"dest=logs/phase1_r{i}_s0", src)
            extra = shlex.split(src.split("--preset alternating_p2_deploy", 1)[1].replace(chr(92)+"\n", " "))
            args = cli(shlex.split(flags) + extra)
            self.assertEqual(args.iterations, 12500)
            self.assertEqual((args.wm_joint_wrist_contact, args.l05_dagger_scale == 0.,
                              args.place_tilt_mode == "directional", args.online_zero_cmd_prob > 0),
                             tuple(i == j for j in range(1, 5)))
            self.assertEqual(args.stage3_dagger_weight, base.stage3_dagger_weight)
            self.assertEqual(args.student_local_term_mask, (False, i == 3, False, i == 3, False))
            print(f"r{i} syntax, guard and preset + override parsing OK")

    def test_zero_preset(self):
        flags = subprocess.check_output(["bash", "-c", 'source scripts/presets.sh; echo "${PRESET[alternating_p2_deploy_v2]}"'],
                                        cwd=ROOT, text=True)
        args = cli(shlex.split(flags))
        self.assertEqual((args.zero_cmd_stab_weight, args.zero_cmd_cont_stab_weight, args.zero_cmd_rel_weight,
                          args.online_zero_hold_steps, args.stage2_loaded05_p_min), (0., 1.8, .05, 180, .75))
        self.assertEqual((args.zero_cmd_sym_weight, args.stage2_min_dagger_frac, args.stage3_min_iters), (.10, .35, 2500))
        self.assertEqual(args.teacher_ckpt, "logs/teacher_joint16_v2_sugar_v2_s0/best_teacher.pt")
        self.assertEqual((args.joint_replay_proposal, args.stage2_cmd_bptt_lr), ("support", 1e-5))
        defaults = cli([])
        scales = ("zero_cmd_empty_sym_mult", "stage3_zero_dagger_scale", "stage3_zero_fit_act_scale",
                  "stage3_zero_fit_latent_scale")
        self.assertEqual([getattr(args, k) for k in scales], [2.5, 0., 0., .2])
        self.assertEqual([getattr(defaults, k) for k in scales], [1.] * 4)
        self.assertEqual((defaults.zero_cmd_sym_weight, defaults.stage2_min_dagger_frac, defaults.stage3_min_iters),
                         (0., .20, 0))

    def test_validation(self):
        self.assertEqual(cli(["--student_local_term_stages", "01,02_carry_move,2,3,05_zero_stand"]).student_local_term_mask,
                         (True,) * 5)
        for flag in ("student_local_term_stages", "l05_dagger_scale", "l05_fit_act_scale", "l05_fit_latent_scale",
                     "place_tilt_margin", "online_zero_cmd_prob", "online_zero_hold_steps", "causal_ramp_aug_prob",
                     "zero_cmd_cont_stab_weight", "zero_cmd_rel_weight", "zero_cmd_sym_weight",
                     "zero_cmd_empty_sym_mult", "stage3_zero_dagger_scale", "stage3_zero_fit_act_scale",
                     "stage3_zero_fit_latent_scale", "stage2_min_dagger_frac", "stage3_min_iters"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli(["--"+flag, "-1"])
        for flag, value in (("stage2_min_dagger_frac", "1.1"), ("zero_cmd_sym_weight", "inf")):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli(["--"+flag, value])

    def test_dwell_resume(self):
        args = cli([])
        scope = load_entrypoint_functions("train", ("merge_resume", "validate_route_b", "parse_local_stages"))
        merge = scope["merge_resume"]
        merge(args, {}, set())
        self.assertEqual((args.zero_cmd_sym_weight, args.stage2_min_dagger_frac, args.stage3_min_iters), (0., .2, 0))
        saved = dict(zero_cmd_sym_weight=.1, stage2_min_dagger_frac=.35, stage3_min_iters=2500,
                     joint_replay_proposal="support", zero_cmd_empty_sym_mult=2.5, stage3_zero_dagger_scale=0.,
                     stage3_zero_fit_act_scale=0., stage3_zero_fit_latent_scale=.2)
        merge(args, saved, set())
        self.assertEqual({k: getattr(args, k) for k in saved}, saved)
        args.stage3_min_iters = 1500
        merge(args, saved, {"stage3_min_iters"})
        self.assertEqual(args.stage3_min_iters, 1500)
        args.student_mode = "alternating"
        merge(args, dict(student_mode="shadow", zero_cmd_sym_weight=0., stage2_min_dagger_frac=.2,
                         stage3_min_iters=0, zero_cmd_empty_sym_mult=1., stage3_zero_dagger_scale=1.,
                         stage3_zero_fit_act_scale=1., stage3_zero_fit_latent_scale=1.), set())
        self.assertEqual({k: getattr(args, k) for k in saved}, dict(saved, stage3_min_iters=1500))
        self.assertEqual((args.zero_cmd_sym_weight, args.stage2_min_dagger_frac, args.stage3_min_iters),
                         (.10, .35, 1500))


class RouteB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(41)
        cls.robot = r = task_robot("g1", "box_carry", dr_profile="deploy_v1")
        cls.kin, cls.layout = Kinematics(r, "cpu"), XiLayout(r, "cpu")
        cls.m = task_motion("box_carry", DEFAULT_MOTIONS.with_name("augmented_zero_stand_v2"),
                            r, cls.kin, "cpu", with_commands=True, cmd_dim=10)
        cls.mdp = MDP(cls.kin, cls.m, torch.tensor(r.default_joint_pos_list()), cls.layout.dim,
                      r.sensing, xi_slices=cls.layout.slices)
        cls.task = CarryStudentTask(cls.mdp, r.joint_names)

    def frames(self, *stages):
        m = self.m
        return torch.stack([m.clip_start[torch.where((m.clip_stage == i) &
                            (m.scenes[:, 0].bool() == (i != 3)))[0][0]] + 1 for i in stages])

    def test_directional(self):
        m = self.m
        clips = torch.where(m.clip_stage == 2)[0]
        self.assertEqual(len(clips), 343)
        f = torch.where(m.clip_stage[m.clip_id] == 2)[0]
        ids = m.clip_id[f]
        R = m.root_R[f]
        ref = R[:, 2, 2]
        mode = m.commands.mode_id[(f-1).maximum(m.clip_start[ids])]
        inputs = m.ref_state(f), m.scene(f), mode, m.is_recovery_stage[ids]
        opts = dict(stage=m.clip_stage[ids], ref_rzz=ref, approach_tilt_mode="ref_margin",
                    place_tilt_mode="directional")
        legacy = self.task.failure(*inputs)
        hard = self.task.failure(*inputs, **opts)
        survival = 1 - self.task.failure(*inputs, soft=True, **opts)
        windows = survival.unfold(0, 32, 1).prod(-1)
        windows = windows.masked_fill(ids[:-31] != ids[31:], 1.)
        worst = windows.argmin()
        print(f"03 {len(f)} frames, hard {len(ids[legacy].unique())} -> {len(ids[hard].unique())}/343, "
              f"worst 32-step survival {windows[worst]:.9f}, {m.names[ids[worst]]}, "
              f"start {f[worst]-m.clip_start[ids[worst]]}")
        for t in (2., .60, .35):
            row = R[ref < t, 2]
            print(f"rzz<{t} n={len(row)} rzz_min={row[:,2].min():.6f} max_r20={row[:,0].max():.6f} "
                  f"max_abs_r21={row[:,1].abs().max():.6f}")
        self.assertFalse(hard.any())
        self.assertGreaterEqual(windows.min(), .85)
        state = [x[:3].clone() for x in inputs[0]]
        state[1][:, 2] = torch.tensor([[-.70, .70, .1], [.98, 0., .1], [-.8, 0., -.6]])
        bad = state, inputs[1][:3], torch.full((3,), 3), torch.zeros(3, dtype=torch.bool)
        guard = dict(stage=torch.full((3,), 2), ref_rzz=torch.full((3,), -.29), place_tilt_mode="directional")
        self.assertTrue(self.task.failure(*bad, **guard).all())
        self.assertTrue((compiled(self.task.failure, *bad, **guard, soft=True) > .9).all())
        state[1][:] = torch.eye(3)
        self.assertFalse(self.task.failure(*bad, **guard).any())

    def test_local(self):
        m = self.m
        f = self.frames(0, 1, 2, 3)
        # Use upright references so physical tilt never hides the tracking result.
        for i in range(4):
            clip = m.clip_id[f[i]]
            rows = torch.arange(m.clip_start[clip]+1, m.clip_end[clip])
            f[i] = rows[m.root_R[rows, 2, 2].argmax()]
        state = list(m.ref_state(f))
        for i in (0, 6):
            state[i][:, 0] += 2.
        args = NS(student_track_term=True, student_local_term_mask=(False, True, False, True, False),
                  approach_tilt_mode="ref_margin", approach_tilt_margin=.25, place_tilt_mode="directional",
                  stage3_dagger_weight=.15, contact_reward=.6, zero_cmd_cont_stab_weight=1.)
        scope = load_entrypoint_functions("train", ("_student_score", "_causal_alternating_reward", "_p2_real_score"),
                                          torch=torch, args=args, student_task=self.task, motion=m, MDP=MDP,
                                          mdp=self.mdp, cmd_domain_exit=cmd_domain_exit)
        use = torch.ones(4, dtype=torch.bool)
        a = torch.zeros_like(state[4])
        inputs = state, f, a, a, m.commands.sample_cmd(f-1, train=False), torch.ones(4,4), use, .3, True
        _, db, da, outside, col_means = scope["_p2_real_score"](*inputs)
        self.assertIsNone(col_means)
        self.assertTrue(da.all() and outside.all())
        self.assertFalse(teacher_domain_after_step(use, use, da).any())
        self.assertEqual(db.tolist(), [True, False, True, False])
        reward = scope["_causal_alternating_reward"]
        _, soft, strict = compiled(reward, *inputs, stop_active=~use, ramp_active=~use)
        self.assertTrue((strict > .99).all())
        self.assertTrue((soft[[1,3]] < .05).all())
        self.assertTrue((soft[[0,2]] > .95).all())
        for key in ("stop_active", "ramp_active"):
            _, db, da, outside, col_means = scope["_p2_real_score"](*inputs, **{key: use})
            self.assertIsNone(col_means)
            self.assertTrue(da.all() and outside.all() and not db.any())
            self.assertTrue((reward(*inputs, **{key: use})[1] < .05).all())
        state[6][1, 1] += .35
        self.assertTrue(scope["_p2_real_score"](*inputs)[1][1])
        state[6][1, 1] -= .35
        state[7][1] = so3_exp(torch.tensor([0., 0., 1.1])) @ state[7][1]
        self.assertTrue(self.task.local_termination(state, f, soft=False)[1])

    def test_brake(self):
        f = self.frames(1).repeat(5)
        state = list(self.m.ref_state(f))
        a = torch.zeros_like(state[4])
        _, terms = self.mdp.reward(state, f, a, a, terms=True, kinematic_terms=True)
        cmd = torch.zeros(5, 10)
        cmd[:, 5] = 1.
        speed = torch.tensor([.02, .15, .24, .26, .5], requires_grad=True)
        state[2] = torch.nn.functional.pad(speed[:, None], (0, 2))
        contacts = torch.ones(5, 4)
        inputs = state, self.m.scene(f), cmd, contacts, terms, .6
        base = self.task.reward(*inputs)
        shaped = compiled(self.task.reward, *inputs, zero_cmd_cont_stab_weight=1.)
        penalty = (shaped - base) / CONTROL_DT
        grad = torch.autograd.grad(penalty.sum(), speed)[0]
        self.assertTrue((grad < 0).all() and (penalty.diff() < 0).all())
        self.assertLess(abs(grad[2]-grad[3]), .2)
        # A window anchor should affect a calm stop but never push against active braking.
        state[3] = torch.zeros_like(state[3])
        drift = torch.full_like(speed, .01, requires_grad=True)
        window = compiled(self.task.reward, *inputs, zero_cmd_cont_stab_weight=1.,
                          dwell_drift=(torch.zeros_like(speed), drift.square()))
        restore, = torch.autograd.grad(window.sum(), drift)
        self.assertLess(restore[0], 0.)
        self.assertFalse(restore[1:].any())
        contacts[:, 2:] = 0.
        state[8][:, 2] = -.5
        stop = torch.tensor([True, False, True, True, False])
        for key in ("loaded05_slip_weight", "loaded05_detach_weight", "loaded05_box_still_weight"):
            kw = dict(stage=torch.ones_like(f), **{key: 1.})
            delta = self.task.reward(*inputs, **kw) - self.task.reward(*inputs, stop_active=stop, **kw)
            self.assertTrue(torch.equal(delta > 0, stop))


    def fixture(self):
        from blinkmimic.tri_training import frozen_command_modules
        pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10)
        teacher = TriLatentPolicy(10, P2_VARIANT).eval().requires_grad_(False)
        heads = ReconstructionHeads(10, P2_VARIANT, with_commands=True, cmd_dim=10)
        for module in frozen_command_modules(pi, heads):
            module.requires_grad_(False)
        body = torch.randn(2, 10, 99)
        cmd = torch.tensor([[.2, 0., 0., 0., 0., 1., 0., .45, .8, .04]]).repeat(2, 1)
        scene = torch.tensor([[1., .15, .2, .18, 1., 0., .5, 2., 0., .5]]).repeat(2, 1)
        scope, fit = stage3_update_fixture("cpu", pi, teacher, heads, body, torch.rand(2, 1, 18, 32), cmd, scene)
        scope["online_cmd"] = online
        return scope, fit

    def test_actor_stop_and_padded_mirror(self):
        scope, fit = self.fixture()
        replay, pi, tri = scope["buffer"], scope["pi"], scope["tri"]
        tri.zero_command_symmetry_loss = fit.func.__self__.zero_command_symmetry_loss
        start, _ = replay.starts_at()
        start["cmd"][:, :3] = 0.
        start.update(stop_active=torch.ones(2, dtype=torch.bool), stop_remaining=torch.tensor([2, 0]),
                     stop_mode=torch.tensor([2, 2]), stop_cmd=start["cmd"][:, 7:])
        scope["args"].zero_cmd_sym_weight = .1
        scope["args"].zero_cmd_cont_stab_weight = .7
        scope["decode_state"] = lambda x: (x.expand(-1, 3), torch.eye(3).expand(len(x), -1, -1),
                                           torch.zeros(len(x), 3), torch.zeros(len(x), 3))
        scope["_critic_input"] = lambda state, *_: state[0][:, :1]
        original_step = tri.alternating_step_stage3
        def step(st, z, *args, policy_z=None, **kw):
            out, *rest = original_step(st, z if policy_z is None else policy_z, *args, **kw)
            return ((*out, *st[1:]), *rest)
        tri.alternating_step_stage3 = step
        original_reward = scope["causal_alternating_reward"]
        def reward(*args, dwell_drift, stop_active):
            xy, yaw = dwell_drift
            self.assertFalse(xy[1::2].any() or yaw.any())
            self.assertTrue(xy.requires_grad)
            return original_reward(*args)
        scope["causal_alternating_reward"] = reward
        for delayed, key in ((False, "mirror_depth"), (True, "policy_mirror_depth")):
            scope["args"].replay_policy_depth = delayed
            start["policy_depth"] = start["depth"] * .5
            pixels = torch.full_like(start["depth"], .4 if delayed else .7)
            pixels[1] = float("nan")
            replay.data[key] = pixels.unsqueeze(0)
            with patch.object(pi, "encode_depth", wraps=pi.encode_depth) as encode:
                metrics, rollout = scope["actor_update"]()
            mirror = encode.call_args_list[-1].args[0]
            self.assertTrue(torch.equal(mirror[0], pixels[0]) and not mirror[1].any())
            self.assertTrue(all(x.isfinite().all() for x in metrics))
            self.assertTrue(rollout[8][:, 0].all() and not rollout[8][:, 1].any())
            self.assertEqual(metrics[5], 0.)
            self.assertGreater(metrics[0], metrics[4])

    def test_dagger(self):
        act = torch.randn(3, 4, 29, requires_grad=True)
        valid = torch.ones(3, 4, dtype=torch.bool)
        inputs = act, torch.zeros_like(act), valid, torch.rand(3, 4), valid[0]
        def loss_grad(**kwargs):
            loss = imagined_dagger(*inputs, **kwargs)
            return loss, torch.autograd.grad(loss, act)[0]
        ref, grad = loss_grad()
        ones = loss_grad(step_scale=torch.ones(4))
        self.assertTrue(torch.equal(ref, ones[0]) and torch.equal(grad, ones[1]))
        motion = NS(clip_id=torch.arange(4), clip_stage=torch.tensor([4,4,4,1]),
                    scenes=torch.tensor([[1],[0],[1],[1]]), is_recovery_stage=torch.tensor([False,False,True,False]))
        scale = online.dagger_scale(dict(f=motion.clip_id), motion, 0.)
        for w in (scale, scale.expand(3, -1)):
            _, gated = loss_grad(step_scale=w)
            self.assertFalse(gated[:, 0].any())
            self.assertTrue(torch.equal(gated[:, 1:], grad[:, 1:]) and grad[:, 1:].abs().min() > 0)
        scope, _ = self.fixture()
        scope["args"].l05_dagger_scale = 0.
        m = scope["motion"]
        m.clip_stage, m.is_recovery_stage, m.scenes = motion.clip_stage, motion.is_recovery_stage, motion.scenes
        self.assertEqual(scope["actor_update"]()[0][5], 0.)
        m.clip_stage[0] = 1
        self.assertGreater(scope["actor_update"]()[0][5], 0.)

    def test_stage3_zero_dagger(self):
        scope, _ = self.fixture()
        scope["args"].stage3_zero_dagger_scale = 0.
        m = scope["motion"]
        m.clip_stage = torch.tensor([4])
        m.is_recovery_stage = torch.tensor([False])
        self.assertEqual(scope["actor_update"]()[0][5], 0.)
        # The first transition is a zero command on a recovery clip, the second resumes moving.
        m.is_recovery_stage[0] = True
        start, _ = scope["buffer"].starts_at()
        start["cmd"] = start["cmd"].clone()
        start["cmd"][:, :3] = 0.
        def check(actions, *args, **kw):
            scaled = imagined_dagger(actions, *args, **kw)
            ref = imagined_dagger(actions, *args, initial_in_domain=kw["initial_in_domain"])
            grad, = torch.autograd.grad(scaled, actions, retain_graph=True)
            base, = torch.autograd.grad(ref, actions, retain_graph=True)
            self.assertFalse(grad[0].any())
            self.assertTrue(base[0].any() and base[1].any())
            self.assertTrue(torch.equal(grad[1], base[1]))
            return scaled
        scope["imagined_dagger"] = check
        self.assertGreater(scope["actor_update"]()[0][5], 0.)

    def test_fit(self):
        scope, fit = self.fixture()
        tri = fit.func.__self__
        tri.motion.clip_stage = torch.tensor([4, 1])
        tri.motion.is_recovery_stage = torch.tensor([False, False])
        tri.motion.clip_id = torch.arange(2)
        tri.args.l05_fit_latent_scale = tri.args.l05_fit_act_scale = 0.
        original = tri.command_supervision
        observed = []
        def check(*args, **kw):
            for k in ("latent_scale", "act_scale"):
                self.assertEqual(kw[k].tolist(), [0., 1.])
            values = original(*args, **kw)
            reference = original(*args)
            masked = list(args)
            masked[8] = torch.tensor([False, True])
            other = original(*masked)
            for i in (0, 2):
                torch.testing.assert_close(values[i], other[i] / 2)
            for i in (3, 4):
                self.assertTrue(torch.equal(reference[i], values[i]))
            for mask in (None, torch.tensor([True, True])):
                masked[8] = mask
                zero = original(*masked, latent_scale=torch.zeros(2), act_scale=torch.zeros(2))
                self.assertEqual(zero[0], 0.)
                self.assertEqual(zero[2], 0.)
                masked[8] = torch.tensor([True, False])
                loaded = original(*masked, **kw)
                for i, module in ((3, tri.decoders.cmd_aux_head), (4, tri.policy.hat_rel)):
                    g = torch.autograd.grad(loaded[i], tuple(module.parameters()), retain_graph=True)
                    self.assertGreater(sum(x.abs().sum() for x in g), 0.)
            observed.append(True)
            return values
        sample = scope["buffer"].sample_commands()
        sample["f"] = torch.arange(2)
        scope["buffer"].sample_commands = lambda *a, **kw: sample
        tri.command_supervision = check
        fit()
        self.assertTrue(observed)

    def test_stage3_zero_fit(self):
        scope, fit = self.fixture()
        tri = fit.func.__self__
        tri.args.stage3_zero_fit_act_scale = 0.
        tri.args.stage3_zero_fit_latent_scale = .2
        tri.args.l05_fit_act_scale = tri.args.l05_fit_latent_scale = .5
        tri.motion.clip_id = torch.arange(2)
        tri.motion.clip_stage = torch.tensor([4, 1])
        tri.motion.is_recovery_stage = torch.tensor([False, False])
        sample = scope["buffer"].sample_commands()
        sample["f"] = torch.arange(2)
        scope["buffer"].sample_commands = lambda *a, **kw: {k: v.clone() for k, v in sample.items()}
        original = tri.command_supervision
        def check(*args, **kw):
            torch.testing.assert_close(kw["latent_scale"], torch.tensor(latent))
            torch.testing.assert_close(kw["act_scale"], torch.tensor(action))
            values = original(*args, **kw)
            reference = original(*args)
            for i in (1, 3, 4):
                self.assertTrue(torch.equal(values[i], reference[i]))
            for i, weights in ((0, latent), (2, action)):
                rows = [original(*args[:8], torch.arange(2) == j)[i] for j in range(2)]
                torch.testing.assert_close(values[i], sum(w * r for w, r in zip(weights, rows)) / 2)
            return values
        tri.command_supervision = check
        latent = action = [.5, 1.]
        fit()
        latent, action = [.1, 1.], [0., 1.]
        fit(specialize=True)
        sample["cmd"][1, :3] = 0.
        latent, action = [.1, .2], [0., 0.]
        fit(specialize=True)

    def test_dwell_supervision(self):
        scope, fit = self.fixture()
        tri = fit.func.__self__
        m = tri.motion
        m.clip_stage = torch.tensor([4, 4])
        m.clip_start = torch.tensor([0, 0])
        m.is_recovery_stage = torch.tensor([False, True])
        m.clip_id = torch.arange(100).clamp_max(1)
        m.clip_id[STATIC_ANCHOR] = 0
        m.commands.zero_start = torch.zeros(2, dtype=torch.long)
        m.scenes = torch.ones(2, 10)
        tri.args.zero_cmd_rel_weight = .05
        sample = scope["buffer"].sample_commands()
        sample["f"] = torch.tensor([STATIC_ANCHOR, STATIC_ANCHOR + 1])
        sample["cmd"][:, :3] = 0.
        scope["buffer"].sample_commands = lambda *a, **kw: sample
        original = tri.command_supervision
        observed = []
        def check(*args, **kw):
            self.assertEqual(kw["dwell"].tolist(), [True, False])
            body = args[0].clone()
            body[..., 93:] = tri.policy.rel_root_identity6 + .4
            bias = tri.policy.hat_rel[-1].bias
            def rel(mask, **options):
                return original(body, *args[1:8], mask, **options)[-1]
            dwell = kw["dwell"]
            # Identity is stationary even when the measured history is displaced.
            self.assertEqual(rel(dwell, **kw), 0.)
            self.assertFalse(torch.autograd.grad(rel(dwell, **kw), bias)[0].any())
            self.assertTrue((torch.autograd.grad(rel(~dwell, **kw), bias)[0] < 0).all())
            with torch.no_grad():
                bias.fill_(.2)
            self.assertAlmostEqual(rel(dwell, **kw).item(), 1.025 * .2 ** 2, places=6)
            self.assertTrue((torch.autograd.grad(rel(dwell, **kw), bias)[0] > 0).all())
            self.assertTrue(torch.equal(rel(~dwell, **kw), rel(~dwell)))
            with patch.object(tri.args, "zero_cmd_rel_weight", 0.):
                self.assertTrue(torch.equal(rel(None, **kw), rel(None)))
            shaped = original(*args, **kw)
            observed.append(True)
            return shaped
        tri.command_supervision = check
        fit()
        self.assertTrue(observed)

    def test_stop_replay(self):
        f = self.frames(0, 1, 2, 3)
        f = self.m.clip_end[self.m.clip_id[f]] - 1
        state = list(self.m.ref_state(f))
        state[6][:, 2] = state[0][:, 2] + .4
        env = NS(f=f, motion=self.m, state=lambda: tuple(state), max_episode_steps=500, ep_step=f*0)
        config = NS(online_zero_cmd_prob=1., online_zero_hold_steps=100, causal_ramp_aug_prob=0.)
        live = online.OnlineCommands(env, self.kin, config)
        contact = torch.zeros(4, 4, dtype=torch.bool)
        contact[[0,2], 2] = True
        cmd = torch.tensor([[1., .2, .3, 0., 1., 0., 0., .4, .9, -.14]]).repeat(4, 1)
        student = torch.ones(4, dtype=torch.bool)
        first = live.command(env, cmd, student, None, contact)
        self.assertFalse(first[:, :3].any())
        self.assertEqual(first[:, 3:7].argmax(-1).tolist(), [2,2,2,0])
        self.assertEqual(live.fields["stop_cmd"][:, 2].tolist(), [.25,.25,.25,0.])
        teacher, command = student.clone(), student.clone()
        live.mask_domains(teacher, command)
        self.assertFalse(teacher.any() or command.any())
        params = dict(tri_latent=True, tri_variant=P2_VARIANT, with_commands=True, with_student=True, cmd_dim=10)
        self.assertFalse(ReplayBuffer(2, 4, "cpu", 29, 1, **params).online_fields)
        buf = ReplayBuffer(2, 4, "cpu", 29, 1, **params, store_stop_state=True)
        row = {k: torch.zeros_like(x[0]) for k,x in buf.data.items()}
        row.update(f=f, cmd=first, in_teacher_domain=teacher, is_student=student)
        live.record(row)
        buf.add(row)
        buf.use_device_ptr(device_size=True)
        buf.add_device(row)
        buf.advance_host()
        for age in (0, 1):
            start, _ = buf.starts_at(torch.full_like(f, age), torch.arange(4), 1)
            for key in buf.online_fields:
                self.assertTrue(torch.equal(start[key], row[key]))
        self.assertFalse(buf.sample_commands(4, 1)["sample_mask"].any())
        self.assertTrue((online.remaining_steps(start, f*0+1) == 100).all())
        self.assertFalse(online.dagger_scale(start, self.m, 1.).any())
        contact.zero_()
        prev = first
        for _ in range(2):
            env.ep_step += 1
            real = live.command(env, cmd, student, None, contact)
            imagined = online.replay_command(cmd, prev, start, self.m, f)
            self.assertTrue(torch.equal(real, imagined))
            prev = real
            live.record({})
        compiled(online.apply_stop_command, cmd, prev, start["stop_active"], start["stop_mode"], start["stop_cmd"])
        scope, _ = self.fixture()
        s, _ = scope["buffer"].starts_at()
        s.update({k: start[k][:2] for k in (*buf.online_fields, "cmd")})
        scope["motion"].clip_end.fill_(1)
        reward = scope["causal_alternating_reward"]
        def guarded(*args, stop_active):
            self.assertTrue(stop_active.all())
            return reward(*args)
        scope["causal_alternating_reward"] = guarded
        boot = []
        with scope["critic"].register_forward_pre_hook(lambda mod, x: boot.append(x[2][:, -10:])):
            metrics, rollout = scope["actor_update"]()
        self.assertTrue(rollout[8].all())
        self.assertEqual(metrics[5], 0.)
        self.assertTrue(torch.equal(rollout[10][-1], prev[:2]) and torch.equal(boot[0], prev[:2]))

    def test_clip_hold(self):
        # Exercise the real TrackingSim timeout and cut logic with a no-op physics backend.
        f = self.frames(1).repeat(4)
        end = self.m.clip_end[self.m.clip_id[f]]
        action = torch.zeros(4,29)
        noop = lambda *a: None
        sim = NS(J=29, f=end-1, xi=torch.zeros(4,222), ep_step=torch.tensor([0,0,0,499]), max_episode_steps=500,
                 default_q=action, alpha=1., a_prev=action, motion=self.m, force_enabled=False, push_enabled=False,
                 delayed_action=False, eval_mode=False, pipe=NS(stateful=False), _obs_state=None, _obs=None,
                 state=lambda: self.m.ref_state(f), scene=NS(write_data_to_sim=noop, update=noop),
                 robot=NS(set_joint_position_target=noop), sim=NS(step=noop), gamma=.99,
                 ep_disc_ret=torch.zeros(4), ep_ret=torch.zeros(4))
        def score(state, frame, *args):
            self.assertTrue(torch.equal(frame, end))
            return torch.zeros(4), torch.tensor([False,False,True,False]), {}
        row = TrackingSim.step_core(sim, action, score=score, stop_remaining=torch.tensor([2,0,2,2]))
        self.assertEqual(row["done"].tolist(), [False,True,True,True])
        self.assertEqual(sim.f[0], end[0]-1)
        sim.f = end-1
        row = TrackingSim.step_core(sim, action, score=score, stop_remaining=f*0+1)
        self.assertTrue(row["cut"].all() and row["term"][2])
        sim.f = f
        row = TrackingSim.step_core(sim, action, score=lambda *a: (torch.zeros(4), f<0, {}), stop_remaining=f*0+1)
        self.assertTrue(row["done"].all())

    def test_ramp(self):
        f = self.frames(0, 2, 1, 3)
        env = NS(f=f, motion=self.m, state=lambda: self.m.ref_state(f), ep_step=f*0,
                 xi=self.layout.center.repeat(4,1), layout=self.layout)
        live = online.OnlineCommands(env, self.kin, NS(seed=42, causal_ramp_aug_prob=1.,
                                    online_zero_cmd_prob=0., online_zero_hold_steps=100))
        yes = torch.ones_like(f, dtype=torch.bool)
        targets = NS(visible=yes, table_visible=yes)
        raw = torch.zeros(4, 10)
        for _ in range(8):
            cmd = live.command(env, raw, yes, targets, torch.zeros(4, 4, dtype=torch.bool))
            env.ep_step += 1
        teacher, domain = yes.clone(), yes.clone()
        live.mask_domains(teacher, domain)
        self.assertEqual(teacher.tolist(), [False,False,True,True])
        self.assertTrue(torch.equal(domain, teacher))
        replay = ReplayBuffer(2, 4, "cpu", 29, 1, store_ramp_state=True)
        row = {k: torch.zeros_like(x[0]) for k,x in replay.data.items()}
        live.record(row)
        replay.add(row)
        start, _ = replay.starts_at(f*0, torch.arange(4), 1)
        self.assertTrue(torch.equal(online.dagger_scale(start, self.m, 1.), teacher.float()))
        next_cmd = online.replay_command(raw + 4, cmd, start, self.m, f)
        self.assertTrue(((next_cmd[:2, 7:] - cmd[:2, 7:]).abs() <= live.planner.limit+1e-6).all())
        self.assertTrue((next_cmd[2:] == 4).all())
        p = live.planner
        names = ("mode", "pose", "start", "target", "grip", "lifting", "age", "roi")
        saved = [getattr(p, name)[1].clone() for name in names]
        ring = p.ring[:, 1].clone()
        p.reset_envs(torch.arange(4) == 0)
        self.assertTrue(p.ring[:, 0].isnan().all() and p.roi[0].isnan().all())
        self.assertTrue(p.mode[0] == -1 and not p.pose[0].any())
        torch.testing.assert_close(ring, p.ring[:, 1], equal_nan=True)
        for name, value in zip(names, saved):
            torch.testing.assert_close(value, getattr(p, name)[1], equal_nan=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
