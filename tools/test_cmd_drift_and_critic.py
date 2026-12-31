"""CPU checks of command timing, local rewards, Stage 2 gating and critic persistence."""

import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from blinkmimic.alternating import cmd_domain_exit, soft_cmd_domain_exit
from blinkmimic.box_carry import task_robot
from blinkmimic.carry_task import CarryStudentTask, heading_yaw_rate
from blinkmimic.causal_planner import causal_velocity_mode
from blinkmimic.cmd_gen import CommandLib
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, RewardCfg
from blinkmimic.motion import CONTROL_DT
from blinkmimic.networks import Critic
from blinkmimic.optim import polyak_update_critic
from blinkmimic.rotations import mv3, safe_yaw_mat, so3_exp
from tools import test_phase1_routeb as route_b
from tools.test_tri_latent import load_entrypoint_functions

ROOT = Path(__file__).resolve().parents[1]


def rotation(angle, axis):
    return so3_exp(angle[..., None] * angle.new_tensor(axis))


class Commands(unittest.TestCase):
    def test_bent_turn_trailing_window_and_stand(self):
        # Two independent clips, including a short-arc crossing of pi and a discontinuous reset.
        f = torch.arange(40)
        t = f % 20
        psi = torch.where(f < 20, 3.05, -1.) + .9 * CONTROL_DT * t
        heading = rotation(psi, [0, 0, 1])
        R = heading @ rotation(torch.full_like(psi, math.radians(50)), [0, 1, 0])
        v = heading[..., 0] * (t >= 10)[:, None]
        m = NS(root_R=R, root_v=v, root_w=torch.zeros_like(v), root_p=v.cumsum(0) * CONTROL_DT,
               num_frames=len(f), clip_id=f // 20, clip_len=torch.tensor([20, 20]),
               clip_start=torch.tensor([0, 20]), clip_end=torch.tensor([19, 39]),
               names=["02_carry_move/a", "05_zero_stand/A_b"])
        lib = m.commands = CommandLib(m, f * 0, cmd_dim=10, cmd_causal_align=True)
        expected = (t - 9).clamp(0, 8) / 8
        torch.testing.assert_close(lib.smooth_vel[:, 0], expected)
        self.assertEqual(lib.smooth_vel[9, 0], 0.)
        self.assertAlmostEqual(lib.smooth_vel[10, 0].item(), .125, places=6)
        torch.testing.assert_close(lib.smooth_vel[:, 2], .9 * t.clamp_max(8) / (t + 1).clamp_max(8),
                                   atol=2e-5, rtol=0)
        for cached in (True, False):
            if not cached:
                del m.causal_yaw
            for flag in (True, None):
                planned, _ = causal_velocity_mode(m, f, cmd_causal_align=flag)
                torch.testing.assert_close(planned[:, 2], lib.smooth_vel[:, 2], atol=2e-6, rtol=0)
        for commands in (lib, CommandLib(m, f * 0, cmd_causal_align=True)):
            for train in (False, True):
                out = commands.sample_cmd(f[20:], commands.new_state(20), train=train)
                self.assertTrue(torch.equal(out[:, :3], torch.zeros(20, 3)))

    def test_heading_derivative(self):
        psi = torch.linspace(-2., 2., 21, dtype=torch.float64)
        yaw = rotation(psi, [0, 0, 1])
        omega = torch.stack((psi.sin(), psi.cos(), .7 + psi), -1)
        torch.testing.assert_close(heading_yaw_rate(yaw, omega), omega[:, 2], atol=1e-7, rtol=0)
        pitch = torch.deg2rad(torch.linspace(70., 90., 21, dtype=psi.dtype))
        R = yaw @ rotation(pitch, [0, 1, 0])
        # Pitch changes about the lateral axis. The projected yaw still advances at .7 rad/s.
        omega = .4 * R[..., 1] + psi.new_tensor([0., 0., .7])
        rate = heading_yaw_rate(R, omega)
        self.assertTrue(rate.isfinite().all())
        torch.testing.assert_close(rate, torch.full_like(rate, .7), atol=1e-7, rtol=0)
        # World angular velocity around X contributes to projected forward yaw before fallback.
        omega = yaw[..., 0]
        expected = torch.where(pitch.cos() >= .25, pitch.tan(), 0.)
        torch.testing.assert_close(heading_yaw_rate(R, omega), expected, atol=1e-7, rtol=0)


class LocalReward(unittest.TestCase):
    def test_se2_gradient_cap_and_teacher_parity(self):
        robot = task_robot("g1", "box_carry")
        kin = Kinematics(robot, "cpu")
        f = torch.arange(3)
        p = torch.tensor([[.1, -.3, .8]]).repeat(3, 1)
        R = rotation(torch.tensor([0., 1.49, .3]), [0, 1, 0])
        v = torch.tensor([[.35, -.11, .05]]).repeat(3, 1)
        w = torch.tensor([[.2, .13, -.5]]).repeat(3, 1)
        q = torch.tensor(robot.default_joint_pos_list()).repeat(3, 1)
        a = torch.zeros_like(q)
        box = p + torch.tensor([.26, .01, .04])
        box_R = rotation(torch.full((3,), math.pi / 2), [1, 0, 0])
        scene = torch.zeros(3, 10)
        scene[:2, 0], scene[:, 1:4] = 1., .12
        bp, bR, bv, bw = kin.forward(p, R, v, w, q, a)
        m = NS(object_state=True, root_p=p, root_R=R, body_p=bp, body_R=bR, body_v=bv, body_w=bw,
               box_state=lambda i: (box[i], box_R[i], v[i], w[i]), scene=lambda i: scene[i], scenes=scene,
               stages=("02_carry_move", "02_carry_move", "04_locomotion"))
        cfg = RewardCfg(w_foot_pos=.5, w_box_ori=1.2, local_ref_reward=True)
        mdp = MDP(kin, m, q[0], 33, cfg=cfg)
        task = CarryStudentTask(mdp, robot.joint_names)
        mdp.feet = task.feet
        cmd = torch.zeros(3, 10)
        cmd[:2, 5], cmd[2, 3], cmd[:, 7], cmd[:, 9] = 1., 1., .8, .04
        cap = task.track_cap(f)

        def scores(offset):
            G = rotation(offset[2], [0, 0, 1])
            d = offset * offset.new_tensor([1., 1., 0.])
            # Keep nonzero errors so invariance isn't just a stationary point at perfect tracking.
            state = (mv3(G, p) + d, G @ R, mv3(G, v * .8), mv3(G, w * 1.2), q, a,
                     mv3(G, box + .02) + d, G @ box_R, mv3(G, v * 1.1), mv3(G, w * .7))
            teacher, terms = mdp.reward(state, f, a, a, terms=True, kinematic_terms=True)
            student = task.reward(state, scene, cmd, torch.ones(3, 4), terms, .25, .4,
                                  local_ref_reward=True, track_cap=cap, causal_heading=safe_yaw_mat(state[1]))
            return state, teacher, terms, student

        _, _, aligned, original = scores(torch.zeros(3))
        for key in ("track", "box_track"):
            torch.testing.assert_close(aligned["local_" + key], aligned[key], atol=1e-7, rtol=0)
        delta = torch.tensor([5., -3., 1.2], requires_grad=True)
        state, teacher, shifted, student = scores(delta)
        self.assertTrue((shifted["local_track"] + shifted["local_box_track"] <= cap).all())
        self.assertEqual(shifted["local_box_track"][-1], 0.)
        for result, ref in [(student, original)] + [(shifted[k], aligned[k]) for k in ("local_track", "local_box_track")]:
            torch.testing.assert_close(result, ref, atol=1e-5, rtol=0)
            grad, = torch.autograd.grad(result.sum(), delta, retain_graph=True)
            torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-5, rtol=0)
        self.assertFalse(torch.allclose(shifted["track"], aligned["track"]))
        cfg.local_ref_reward = False
        legacy, detail = mdp.reward(state, f, a, a, terms=True, kinematic_terms=True)
        self.assertNotIn("local_track", detail)
        self.assertTrue(torch.equal(teacher, legacy))
        for key in ("track", "box_track"):
            self.assertTrue(torch.equal(shifted[key], detail[key]))


class DomainAndStages(unittest.TestCase):
    def test_soft_survival_and_vertical_pitch(self):
        f = torch.arange(41)
        e = f.float() * .01
        p = torch.zeros(len(f), 3)
        R = rotation(torch.full_like(e, math.pi/2), [0, 1, 0])
        m = NS(root_p=p, root_R=R, box_pos=p, object_state=True, scene=lambda i: torch.ones(len(i), 1))
        d = p.clone()
        d[:, 0] = e
        for root, rot, box in ((d, R, p), (p, rotation(e, [0, 0, 1]) @ R, p), (p, R, d)):
            state = (root, rot, None, None, None, None, box)
            survival = 1. - soft_cmd_domain_exit(state, f, m, torch.zeros_like(e))
            self.assertTrue(((survival >= 0) & (survival <= 1)).all())
            self.assertTrue((survival.diff() <= 1e-6).all())
            self.assertGreater(survival[0], .99)
            self.assertLess(survival[-1], .01)
            self.assertGreater(((survival > .05) & (survival < .95)).sum(), 2)
            hard = cmd_domain_exit(state, f, m, f < 0)
            self.assertFalse(hard[0])
            self.assertTrue(hard[-1])

    def test_stage2_fit_scales_only_zero_rows(self):
        scope, fit = route_b.RouteB().fixture()
        tri = fit.func.__self__
        tri.args.stage3_zero_fit_latent_scale = .2
        tri.args.stage3_zero_fit_act_scale = 0.
        tri.motion.clip_stage = torch.tensor([1])
        tri.motion.is_recovery_stage = torch.tensor([False])
        batch = scope["buffer"].sample_commands()
        batch["cmd"][0, :3] = 0.
        batch["cmd"][1, 0] = .4
        scope["buffer"].sample_commands = lambda *a, **kw: {k: v.clone() for k, v in batch.items()}
        original = tri.command_supervision

        def check(*args, **kw):
            torch.testing.assert_close(kw["latent_scale"], torch.tensor([.2, 1.]))
            torch.testing.assert_close(kw["act_scale"], torch.tensor([0., 1.]))
            values = original(*args, **kw)
            rows = [original(*args[:8], mask) for mask in torch.eye(2, dtype=torch.bool)]
            torch.testing.assert_close(values[0], (.2 * rows[0][0] + rows[1][0]) / 2)
            torch.testing.assert_close(values[2], rows[1][2] / 2)
            return values

        tri.command_supervision = check
        fit(specialize=False, zero_decouple=True)

    def test_crossing_rebuilds_graphs_without_regression(self):
        class Graph:
            def __init__(self, *args):
                self.closed = False

            def close(self):
                self.closed = True

        cases = [(2, 0, 1, 2, False), (2, 1, 2, 2, True), (2, 2, 3, 2, False), (2, 2, 1, 2, True),
                 (1.5, 0, 0, 0, True), (2, 1, 2, -1, False)]
        for stage, before, after, threshold, rebuild in cases:
            gate = NS(stage=2, rung=after, pi_warmup_step=37)
            graphs = [Graph() for _ in range(3)]
            scope = load_entrypoint_functions(
                "train", ("p2_stage_transition",), gate=gate, args=NS(stage2_zero_decouple_rung=threshold),
                MODEL_B_ALTERNATING=True, env=NS(), GRAPH=True, Graphed=Graph, full=None,
                torch=NS(cuda=Mock()), gc=Mock(), pi=Mock(), critic=Mock(), wm=Mock(),
                actor_update_g=graphs[0], critic_update_g=graphs[1], cmd_update_g=graphs[2],
                actor_graphs=lambda: (Graph(), Graph()), cmd_update=Mock())
            scope["p2_stage_transition"](stage, before, "rung")
            self.assertEqual([g.closed for g in graphs], [rebuild] * 3)
            self.assertEqual(scope["cmd_update_g"] is not graphs[2], rebuild)
            self.assertEqual(gate.pi_warmup_step, 37)


class CriticPersistence(unittest.TestCase):
    def test_masked_polyak_and_input_gradient(self):
        live = Critic(4)
        live.register_buffer("integer_count", torch.tensor(9, dtype=torch.long))
        target = copy.deepcopy(live).eval().requires_grad_(False)
        before = copy.deepcopy(target.state_dict())
        with torch.no_grad():
            for p in live.parameters():
                p.add_(.5)
            for b in live.buffers():
                b.add_(3)
        tau = torch.tensor(.25)
        polyak_update_critic(target, live, tau, torch.tensor(False))
        for k, tensor in target.state_dict().items():
            self.assertTrue(torch.equal(tensor, before[k]))
        polyak_update_critic(target, live, tau, torch.tensor(True))
        for k, p in target.named_parameters():
            torch.testing.assert_close(p, .75 * before[k] + .25 * live.state_dict()[k])
        for k, b in target.named_buffers():
            self.assertTrue(torch.equal(b, live.state_dict()[k]))
        x = torch.randn(5, 4, requires_grad=True)
        target(x).sum().backward()
        self.assertTrue(x.grad.isfinite().all() and x.grad.abs().sum() > 0)
        self.assertTrue(all(p.grad is None for p in target.parameters()))

    def test_checkpoint_and_anchor_fallback(self):
        live = Critic(4)
        target = copy.deepcopy(live).requires_grad_(False)
        scope = load_entrypoint_functions(
            "train", ("cpu_snapshot", "capture_train_anchor", "restore_train_anchor",
                      "sync_critic_target", "resume_critic_target", "load_opt_states"),
            torch=torch, copy=copy, critic=live, critic_target=target)
        saved = copy.deepcopy(target.state_dict())
        live.norm.mean.add_(1.)
        with torch.no_grad():
            next(live.parameters()).add_(1.)
        for legacy in ({}, {"critic_target": Critic(3).state_dict()}):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                scope["resume_critic_target"](legacy)
            self.assertIn("initialized critic_target from critic", output.getvalue())
            torch.testing.assert_close(target.state_dict(), live.state_dict())
        scope["resume_critic_target"]({"critic_target": saved})
        torch.testing.assert_close(target.state_dict(), saved)

        pi = torch.nn.Linear(2, 1)
        opt_pi, opt_cmd = (torch.optim.Adam(pi.parameters()) for _ in range(2))
        adam = torch.optim.Adam(live.parameters())
        live(torch.ones(2, 4)).sum().backward()
        adam.step()
        opt_v = torch.optim.AdamW(live.parameters(), weight_decay=1e-4)
        scope.update(optimizers=[opt_v, opt_pi], opt_pi=opt_pi, opt_v=opt_v, ALTERNATING=False,
                     MODEL_B_ALTERNATING=False, TRI=False, WITH_COMMANDS=False)
        scope["load_opt_states"](dict(opt_pi=opt_pi.state_dict(), opt_v=adam.state_dict()), upgrade_shadow=True)
        self.assertEqual(opt_v.param_groups[0]["weight_decay"], 1e-4)
        torch.testing.assert_close(opt_v.state_dict()["state"], adam.state_dict()["state"])
        modules = pi, None, None, opt_pi, opt_cmd, None
        kw = dict(critic=live, critic_target=target, opt_v=opt_v)
        anchor = scope["capture_train_anchor"](*modules, **kw, iteration=7, stage=2, rung=1,
                                                a_success=.8, b_score=.75, weight_source="live")
        target.norm.mean.add_(5.)
        live.norm.mean.add_(3.)
        scope["restore_train_anchor"](anchor, *modules, **kw)
        torch.testing.assert_close(target.state_dict(), saved)
        torch.testing.assert_close(live.state_dict(), anchor["critic_state"])
        del anchor["critic_target_state"]
        anchor["opt_v"] = adam.state_dict()
        scope["restore_train_anchor"](anchor, *modules, **kw)
        torch.testing.assert_close(target.state_dict(), live.state_dict())
        self.assertEqual(opt_v.param_groups[0]["weight_decay"], 1e-4)


class ResumeAndPreset(unittest.TestCase):
    flags = dict(critic_target_tau=.005, critic_weight_decay=1e-4, cmd_causal_align=True,
                 student_local_ref_reward=True, soft_dagger_domain_exit=True, stage2_zero_decouple_rung=2)

    def test_merge_and_validation(self):
        path = ROOT / "src/blinkmimic/train.py"
        scope = {"__file__": str(path)}
        exec(compile(path.read_text().split("args = parser.parse_args()")[0], str(path), "exec"), scope)
        parser, merge = scope["parser"], scope["merge_resume"]
        args = parser.parse_args([])
        defaults = dict(critic_target_tau=0., critic_weight_decay=0., cmd_causal_align=False,
                        student_local_ref_reward=False, soft_dagger_domain_exit=False, stage2_zero_decouple_rung=-1)
        self.assertEqual({k: getattr(args, k) for k in defaults}, defaults)
        merge(args, self.flags, set())
        self.assertEqual({k: getattr(args, k) for k in self.flags}, self.flags)
        argv = ["--no_" + k if v is False else f"--{k}={v}" for k, v in defaults.items()]
        args = parser.parse_args(argv)
        merge(args, self.flags, scope["explicit_options"](parser, argv))
        self.assertEqual({k: getattr(args, k) for k in defaults}, defaults)
        args.student_mode = "alternating"
        merge(args, dict(self.flags, student_mode="shadow"), set())
        self.assertEqual(args.stage2_zero_decouple_rung, -1)
        for key, value in (("critic_target_tau", -.1), ("critic_target_tau", 1.1),
                           ("critic_weight_decay", -.01), ("stage2_zero_decouple_rung", -2)):
            with self.subTest(key=key, value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    scope["validate_route_b"](parser.parse_args([f"--{key}={value}"]))
                with self.assertRaises(SystemExit):
                    merge(parser.parse_args([]), {key: value}, set())

    def test_v3_preset(self):
        argv = shlex.split(subprocess.check_output(
            ["bash", "-c", 'source scripts/presets.sh; echo "${PRESET[alternating_p2_deploy_v3]}"'],
            cwd=ROOT, text=True))
        args = route_b.cli(argv)
        for key, value in dict(self.flags, student_reward_blend=.40, anchor_weight=.35, tracking_gate_min=.70,
                               buffer_steps=160, ckpt_minutes=15,
                               teacher_ckpt="logs/teacher_joint16_v3_s1/full_I003500.pt").items():
            self.assertEqual(argv.count("--" + key), 1, key)
            self.assertEqual(getattr(args, key), value)

    def test_train_script_mock_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Execute the real -c checkpoint reader but replace the training subprocess with argv capture.
            wrapper = Path(tmp) / "capture.py"
            wrapper.write_text("""import json, os, sys
if sys.argv[1] == "-c":
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
assert sys.argv[1:4] == ["-u", "-m", "blinkmimic.train"]
print(json.dumps(sys.argv[4:]))
""")
            checkpoint = Path(tmp) / "resume.pt"
            saved = dict(self.flags, critic_target_tau=.01, critic_weight_decay=.002, stage2_zero_decouple_rung=4,
                         student_local_ref_reward=False, cmd_causal_align=False, soft_dagger_domain_exit=False)
            for mode in ("alternating", "shadow", "off"):
                args = dict(saved, task="box_carry", student_mode=mode, policy_mode="tri_latent",
                            tri_variant="direct_body_p2")
                torch.save(dict(args=args), checkpoint)
                preset = ["--preset", "alternating_p2_deploy_v3"] if mode == "alternating" else []
                out = subprocess.check_output(
                    ["bash", "scripts/train.sh", tmp, "--resume", str(checkpoint), *preset], cwd=ROOT, text=True,
                    env=dict(os.environ, PYTHON=f"{sys.executable} {wrapper}"))
                argv = json.loads(out)
                parsed = route_b.cli(argv)
                for k, v in saved.items():
                    if mode == "off" and not k.startswith("critic_"):
                        continue
                    self.assertIn("--no_" + k if v is False else f"--{k}={v}", argv)
                    self.assertEqual(getattr(parsed, k), v)

    def test_local_tracking_gate_uses_tb(self):
        from blinkmimic.alternating import GateController
        base = dict(a_drop=0.008, real_vs_imag_gap=0.006, b_survival_50=0.96, imag_survival_b=0.98,
                    physical_success=0.86, physical_survival=0.93, safety_survival=0.93,
                    nonfinite_failed=0, fast_subset=False, unified_loaded05_rollouts=16,
                    unified_loaded05_pass_rate=0.75, stage_3_rollouts=30, stage_3_task_failed=0,
                    stage_3_safety_failed=0, loaded05_rollouts=16, loaded05_acquire_failed=0,
                    loaded05_nonfinite_failed=0)
        base["05_empty_rollouts"] = 16
        base["05_empty_task_failed"] = 0
        kw = dict(model_b=True, deploy_gate=True, stage=2, rung=3, entered=0, rung_steps=300,
                  stage2_pass_windows=1, tracking_gate_min=0.70)
        g_local = GateController(**kw, local_tracking_gate=True)
        self.assertEqual(g_local.observe(300, dict(base, student_tracking_success=0.48, unified_T_B=0.76)),
                         "specialization_passed")
        g_local_low = GateController(**kw, local_tracking_gate=True)
        self.assertEqual(g_local_low.observe(300, dict(base, student_tracking_success=0.80, unified_T_B=0.65)),
                         "hold")
        g_legacy = GateController(**kw, local_tracking_gate=False)
        self.assertEqual(g_legacy.observe(300, dict(base, student_tracking_success=0.48, unified_T_B=0.76)),
                         "hold")
        g_legacy_pass = GateController(**kw, local_tracking_gate=False)
        self.assertEqual(g_legacy_pass.observe(300, dict(base, student_tracking_success=0.76, unified_T_B=0.48)),
                         "specialization_passed")
        # stage_3_safety_failed=1 passes; =2 holds; Rung 3 allows a_drop<=0.025; Rung 3 dwell cap promotes after 3 windows.
        g_s3 = GateController(**kw, local_tracking_gate=True)
        self.assertEqual(g_s3.observe(300, dict(base, student_tracking_success=0.48, unified_T_B=0.76,
                                                stage_3_safety_failed=1, a_drop=0.023)),
                         "specialization_passed")
        g_s3_bad = GateController(**kw, local_tracking_gate=True)
        self.assertEqual(g_s3_bad.observe(300, dict(base, student_tracking_success=0.48, unified_T_B=0.76,
                                                    stage_3_safety_failed=2)),
                         "hold")
        g_r2 = GateController(model_b=True, deploy_gate=True, stage=2, rung=2, entered=0, rung_steps=300,
                              stage2_pass_windows=1, tracking_gate_min=0.70)
        self.assertEqual(g_r2.observe(300, dict(base, a_drop=0.023)), "regression")
        g_dwell = GateController(**kw, local_tracking_gate=True, rung3_max_windows=3)
        self.assertEqual(g_dwell.observe(600, dict(base, student_tracking_success=0.40, unified_T_B=0.50)), "hold")
        self.assertEqual(g_dwell.observe(900, dict(base, student_tracking_success=0.40, unified_T_B=0.50)),
                         "rung3_dwell_passed")

    def test_recoverable_loaded05_slip_parity(self):
        from types import SimpleNamespace as NS
        from blinkmimic.carry_task import CarryPhysicalStats, CarryStudentTask, UnifiedFiveTaskStats
        n, steps = 7, 60
        scene = torch.zeros(n, 10)
        scene[:, 0] = 1.
        scene[:, 1:4] = torch.tensor([.2, .2, .15])
        motion = NS(
            object_state=True, stage_names=("01_approach_lift", "02_carry_move", "03_lower_place",
                                            "04_locomotion", "05_zero_stand"),
            stages=["05_zero_stand"] * n, clip_stage=torch.full((n,), 4, dtype=torch.long),
            clip_start=torch.zeros(n, dtype=torch.long), clip_end=torch.full((n,), steps, dtype=torch.long),
            scenes=scene, recovery_complete=torch.zeros(n, dtype=torch.bool),
            names=[f"05_zero_stand/B_{i}" for i in range(n)],
            box_pos=torch.tensor([0., 0., .80]).repeat(steps + 1, 1),
            box_rot=torch.eye(3).repeat(steps + 1, 1, 1),
            root_p=torch.tensor([0., 0., .76]).repeat(steps + 1, 1),
            root_R=torch.eye(3).repeat(steps + 1, 1, 1),
        )
        task = NS(mdp=NS(motion=motion), stages=motion.clip_stage,
                  recovery_clips=torch.zeros(n, dtype=torch.bool),
                  failure=lambda s, sc, m, rec: torch.zeros(n, dtype=torch.bool),
                  upright=lambda s: torch.ones(n, dtype=torch.bool),
                  box_bottom=CarryStudentTask.box_bottom,
                  physical_success=lambda s, sc, c, st, rc, lft, tm: torch.ones(n, dtype=torch.bool))
        clips = torch.arange(n)
        phys = CarryPhysicalStats(task, clips)
        uni = UnifiedFiveTaskStats(task, clips)
        cmd = torch.zeros(n, 10)
        cmd[:, 5] = 1.
        cmd[:, 9] = .04
        contacts = torch.ones(n, 4, dtype=torch.bool)
        p0 = torch.tensor([0., 0., .76]).repeat(n, 1)
        R0 = torch.eye(3).repeat(n, 1, 1)
        z0 = torch.zeros(n, 3)
        uni.begin((p0, R0, z0, z0, torch.zeros(n, 29), torch.zeros(n, 29),
                   torch.tensor([0., 0., .80]).repeat(n, 1), R0, z0, z0))
        for t in range(steps):
            p = torch.tensor([0., 0., .76]).repeat(n, 1)
            R = torch.eye(3).repeat(n, 1, 1)
            v = torch.zeros(n, 3)
            w = torch.zeros(n, 3)
            q = torch.zeros(n, 29)
            qd = torch.zeros(n, 29)
            box = torch.tensor([0., 0., .80]).repeat(n, 1)
            box_v = torch.zeros(n, 3)
            # 0: clean; 1: 6cm dip for 6 frames then recovers; 2: 5cm dip for 15 frames (fail);
            # 3: 8.5cm instant drop (fail); 4: terminal 25-frame mean 5cm dip (fail);
            # 5: 1-frame -0.45 m/s spike (pass); 6: 3-frame -0.36 m/s sustained fall (fail).
            if 20 <= t < 26:
                box[1, 2] -= .06
            if 20 <= t < 35:
                box[2, 2] -= .05
            if t == 25:
                box[3, 2] -= .085
            if t >= 35:
                box[4, 2] -= .05
            if t == 25:
                box_v[5, 2] = -.45
            if 25 <= t < 28:
                box_v[6, 2] = -.36
            st = (p, R, v, w, q, qd, box, R, box_v, w)
            f = torch.full((n,), t, dtype=torch.long)
            phys.add(st, contacts, cmd, f)
            uni.add(st, contacts, cmd, f)
        us = uni.scores()
        expected_ok = [True, True, False, False, False, True, False]
        self.assertEqual(phys.completed.tolist(), expected_ok)
        self.assertEqual(us["S2"].tolist(), expected_ok)
        self.assertEqual(phys.recovered_dip_count[1].item(), 1)
        self.assertEqual(us["recovered_dip_count"][1].item(), 1)


if __name__ == "__main__":
    unittest.main()
