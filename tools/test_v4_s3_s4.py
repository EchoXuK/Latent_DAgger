"""CPU regression coverage for V4 braking, command overrides and Stage 3 schedules."""

import contextlib
import io
import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from blinkmimic import online_cmd as online
from blinkmimic.alternating import GateController
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.carry_gate import FIVE_TASK_GROUPS, score_v4_deploy_snapshot
from blinkmimic.carry_task import CarryStudentTask, stop_stability, zero_move_command
from blinkmimic.cmd_gen import CommandLib, CommandMode as Mode, CommandState
from blinkmimic.motion import CONTROL_DT
from blinkmimic.objective import rollout_frames
from blinkmimic.tri_training import window_drift
from tools import test_v4_step0_s1 as wave1


def sample(modes):
    n = len(modes)
    root = torch.tensor([[0., 0., .8]]).repeat(n, 1)
    box = root.clone()
    box[:, 0] = .25
    rot = torch.eye(3).repeat(n, 1, 1)
    box_rot = rot[:, [0, 2, 1]].clone()
    box_rot[:, 1] *= -1
    state = (root, rot, *[torch.zeros(n, 3) for _ in range(4)], box, box_rot, torch.zeros(n, 3), torch.zeros(n, 3))
    scene = torch.zeros(n, 10)
    scene[:, 0] = torch.tensor(modes) != Mode.FREE_MOVE
    scene[:, 1:4] = .12
    cmd = torch.zeros(n, 10)
    cmd[torch.arange(n), 3 + torch.tensor(modes)] = 1.
    cmd[:, 7] = .8
    terms = {k: torch.zeros(n) for k in ("action_rate", "joint_limit", "track", "body_style", "box_track")}
    terms.update(body_v=torch.zeros(n, 4, 3), body_p=torch.zeros(n, 4, 3))
    task = CarryStudentTask.__new__(CarryStudentTask)
    task.mdp = NS(cfg=NS(w_action_rate=-1., w_joint_limit=0., term_height=.25), motion=NS(scene=lambda f: scene))
    task.feet, task.palms, task.arms = [0, 1], [2, 3], [0, 1]
    return task, (state, scene, cmd, torch.ones(n, 4), terms, 0.)


class Braking(unittest.TestCase):
    def test_stop_curve(self):
        v = torch.linspace(0., 1.5, 1501).requires_grad_()
        z = torch.zeros_like(v)

        def cost(foot=0., loaded=False, **kw):
            return stop_stability(v.square(), z, torch.full((len(v), 2), foot**2), z, z + 1,
                                  torch.full_like(z, loaded, dtype=torch.bool), **kw)

        legacy, new = cost(), cost(v4_zero_stop=True)
        self.assertTrue(torch.equal(legacy, cost(v4_zero_stop=False)))
        for curve in (new, cost(loaded=True, v4_zero_stop=True),
                      cost(v4_zero_stop=True, empty_pose_score=z + .6, empty_pose_weight=.35)):
            self.assertTrue((curve <= 0.).all() and (curve.diff() <= 0.).all())
        old_grad, = torch.autograd.grad(legacy[800], v)
        new_grad, = torch.autograd.grad(new[800], v)
        self.assertGreater(abs(new_grad[800]), 100 * abs(old_grad[800]))
        self.assertGreater(new[0] - cost(.03, v4_zero_stop=True)[0], legacy[0] - cost(.03)[0])

    def test_dual_anchors_and_gradients(self):
        h, b = 32, 4
        valid = torch.ones(h, b, dtype=torch.bool)
        valid[16, 3] = False
        calm = torch.tensor([True, False, False, False])
        zero = torch.tensor([True, True, False, True])
        start = torch.zeros(b, 3), torch.eye(3).repeat(b, 1, 1)
        x = torch.arange(1., h + 1)[:, None].repeat(1, b).requires_grad_()
        angle = (x.detach() * .01).requires_grad_()
        c, s, z = angle.cos(), angle.sin(), torch.zeros_like(x)
        pred = torch.stack((x, z, z), -1).reshape(-1, 3), torch.stack(
            (c, -s, z, s, c, z, z, z, z + 1), -1).reshape(-1, 3, 3)
        inputs = start, pred, calm, valid
        old = window_drift(*inputs)
        for a, v in zip(old, window_drift(*inputs, zero=None)):
            self.assertTrue(torch.equal(a, v))
        result = window_drift(*inputs, zero=zero)
        compiled = torch.compile(window_drift, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(*inputs, zero=zero), result, atol=0, rtol=0)
        for actual, baseline, source in zip(result, old, (x, angle)):
            rows = actual.view(h, b)
            self.assertTrue(torch.equal(rows[:, 0], baseline.view(h, b)[:, 0]))
            torch.testing.assert_close(rows[:, 0], source[:, 0].square())
            self.assertFalse(rows[:17, 1].any() or rows[:, 2:].any())
            torch.testing.assert_close(rows[17:, 1], (source[17:, 1] - source[16, 1]).square())
            grad, = torch.autograd.grad(actual.sum(), source)
            self.assertTrue(torch.isfinite(grad).all() and (grad[17:, 1] > 0).all())
            self.assertFalse(grad[:17, 1].any() or grad[:, 2:].any())

    def test_action_rate_and_legacy_reward(self):
        task, inputs = sample([0, 2, 0, 1, 3, 0])
        cmd, terms = inputs[2], inputs[4]
        cmd[[2, 5], 0] = .4
        terms["action_rate"].fill_(1.)
        stop = torch.arange(6) == 5
        options = dict(stop_active=stop, blend=.4, track_cap=torch.ones(6), zero_cmd_cont_stab_weight=1.)
        old = task.reward(*inputs, **options)
        self.assertTrue(torch.equal(old, task.reward(*inputs, **options, v4_zero_stop=False,
                                                    v4_cmd_decouple=False, zero_cmd_action_rate_mult=9.)))
        new = task.reward(*inputs, v4_zero_stop=True, stop_active=stop)
        # Subtract the same reference score, including the carried-box hold credit.
        no_rate = (*inputs[:4], dict(terms, action_rate=torch.zeros(6)), inputs[5])
        delta = new - task.reward(*no_rate, v4_zero_stop=True, stop_active=stop)
        torch.testing.assert_close(delta, -CONTROL_DT * torch.tensor([2.5, 2.5, 1., 1., 1., 2.5]))
        self.assertTrue(terms["action_rate"].eq(1.).all())
        self.assertTrue(torch.equal(task.reward(*inputs, v4_zero_stop=True, zero_cmd_action_rate_mult=1.),
                                    task.reward(*inputs)))

    def test_multiscale_cap_gradient_and_tracking(self):
        task, inputs = sample([0, 2, 0, 2])
        state, _, cmd = inputs[:3]
        state[2][2:, 0] = torch.tensor([.05, .60])
        state[3][2:, 2] = torch.tensor([.05, .60])
        state[2].requires_grad_()
        state[3].requires_grad_()
        active = torch.ones(4, dtype=torch.bool)
        kw = dict(vel_active=active, pure_cmd_override=True, track_cap=torch.ones(4), v4_cmd_decouple=True)
        value = task.reward(*inputs, **kw)
        compiled = torch.compile(task.reward, backend="eager", fullgraph=True)
        flags = dict(kw, v4_zero_stop=True, zero_cmd_cont_stab_weight=1.)
        self.assertTrue(torch.equal(compiled(*inputs, **flags), task.reward(*inputs, **flags)))
        self.assertTrue(torch.equal(value[:2], torch.ones(2)))  # 3.5 / 3.5 and 4 / 4
        dv, dw = torch.autograd.grad(value.sum(), state[2:4])
        for g in (dv[2:, 0], dw[2:, 2]):
            self.assertTrue(torch.isfinite(g).all() and (g < 0).all())
        cmd[:, 0] = .3
        move = task.reward(*inputs, **kw, v4_zero_stop=True, zero_cmd_cont_stab_weight=2.)
        self.assertTrue(torch.equal(move, task.reward(*inputs, **kw)))
        state[0][1, 2] = .3
        for soft in (False, True):
            strict = active.float() if soft else active
            tracking = task.student_tracking(state, torch.arange(4), strict, (), soft=soft, vel_active=active,
                                             keep_local_safety=True, cmd=cmd)
            torch.testing.assert_close(tracking, task.stop_safety(state, inputs[1], cmd, soft=soft))
            self.assertFalse(task.student_tracking(state, torch.arange(4), strict, (), soft=soft,
                                                    vel_active=active, cmd=cmd).any())


class Commands(unittest.TestCase):
    @staticmethod
    def lib(dim=10, **kw):
        n = 150
        motion = NS(num_frames=n, clip_len=torch.tensor([n]), clip_id=torch.zeros(n, dtype=torch.long),
                    clip_start=torch.tensor([0]), clip_end=torch.tensor([n-1]), root_R=torch.eye(3).repeat(n, 1, 1),
                    root_p=torch.linspace(.6, .8, n)[:, None].repeat(1, 3),
                    root_v=torch.full((n, 3), .3), root_w=torch.zeros(n, 3))
        return CommandLib(motion, torch.zeros(n), cmd_dim=dim, **kw)

    def test_hold_replay_and_quiet(self):
        f = torch.zeros(256, dtype=torch.long)
        for dim in (7, 10):
            outputs = []
            for flags in ({}, dict(v4_cmd_decouple=dim == 7)):
                lib = self.lib(dim, **flags)
                state = lib.new_state(len(f))
                torch.manual_seed(5)
                outputs.append(torch.stack([lib.sample_cmd(f + t, state) for t in range(4)]))
            self.assertTrue(torch.equal(*outputs))
        lib = self.lib(v4_cmd_decouple=True)
        self.assertEqual((lib._hold_prob, lib._short_hold), (.65, (10, 31)))
        torch.testing.assert_close(lib._noise_std, torch.tensor([.015, .015, .025, .025, .045, .025]))
        state = lib.new_state(len(f))
        first = lib.sample_cmd(f, state)
        params = state.replay_parameters()
        self.assertEqual((params.shape, params.dtype), ((len(f), 4), torch.int16))
        state = CommandState.from_replay(f, first, params)
        held = state.use_hold
        duration = state.hold_left.clone() + 1
        self.assertTrue(held.any() and ((duration[held] >= 25) & (duration[held] <= 100)).all())
        for tick in range(1, 100):
            curr = lib.sample_cmd(f + tick, state)
            mask = held & (tick < duration)
            self.assertTrue(torch.equal(curr[mask, :3], first[mask, :3]))
            if tick == 1:
                self.assertFalse(torch.equal(curr[mask, 7:], first[mask, 7:]))
        lib.zero_start.fill_(100)
        self.assertTrue(state.hold_left.any())
        quiet = lib.sample_cmd(f + 100, state)
        self.assertFalse(quiet[:, :3].any() or state.hold_left.any() or state.held_velocity[:, :3].any())

    @staticmethod
    def collector(stages, *, steps=120, stop=0., ramp=0.):
        n = len(stages)
        f = torch.arange(n)
        scene = torch.zeros(n, 10)
        scene[:, 0] = stages == 1
        motion = NS(clip_id=f, clip_stage=stages, clip_end=f + steps, scene=lambda _: scene)
        p = torch.tensor([[0., 0., .8]]).repeat(n, 1)
        state = (p, None, None, None, None, None, p + .4, torch.eye(3).repeat(n, 1, 1))
        env = NS(f=f, motion=motion, state=lambda: state, ep_step=f * 0, max_episode_steps=steps)
        args = NS(online_zero_cmd_prob=stop, online_zero_hold_steps=50, causal_ramp_aug_prob=ramp,
                  online_vel_cmd_prob=1., seed=0)
        cmd = torch.zeros(n, 10)
        cmd[:, 7] = .7
        planner = NS(target=cmd[:, 7:], reset_envs=lambda _: None, command=lambda *_: cmd)
        with patch.object(online, "SchemeBCausalPlanner", return_value=planner):
            collector = online.OnlineCommands(env, None, args)
        return collector, (env, cmd, f >= 0, None, torch.zeros(n, 4, dtype=torch.bool))

    def test_velocity_only_collection_and_replay(self):
        torch.manual_seed(8)
        stages = torch.tensor([1, 3, 4]).repeat(256)
        collector, inputs = self.collector(stages, steps=40)
        env, cmd = inputs[:2]
        command = torch.compile(collector.command, backend="eager", fullgraph=True)
        first = command(*inputs)
        out = {}
        collector.record(out)
        self.assertNotIn("stop_active", out)
        self.assertTrue(out["vel_active"].all() and online.override_mask(out).all())
        self.assertFalse(online.supervision_allowed(out, False).any() or zero_move_command(first).any())
        self.assertFalse(online.dagger_scale(out, None, 1.).any())
        self.assertTrue(out["vel_remaining"].eq(40).all() and collector.fields["vel_remaining"].eq(39).all())
        self.assertEqual(out["vel_remaining"].dtype, torch.int16)
        self.assertTrue(online.remaining_steps(out, env.f).eq(40).all())
        self.assertTrue(torch.equal(out["vel_mode"] == Mode.CARRY_MOVE, stages == 1))
        height, pitch, rel = out["vel_pose"].unbind(-1)
        self.assertTrue(((height >= .73) & (height <= .785)).all() and not pitch.any())
        torch.testing.assert_close(rel, .25 * (stages == 1))
        vx, vy, wz = out["vel_cmd"].unbind(-1)
        for carry in (True, False):
            mask = (stages == 1) == carry
            turn, step, omni = mask & (vx == 0) & (vy == 0), mask & (vy == 0) & (wz == 0), mask & (vy != 0)
            self.assertTrue(turn.any() and step.any() and omni.any())
            self.assertTrue((torch.hypot(vx[omni], vy[omni]) >= .12).all())
            self.assertTrue((vx[step].abs() >= .15).all())
            self.assertGreaterEqual(vx[mask].min(), -.25 if carry else -.35)
            self.assertLessEqual(vx[mask].max(), .55 if carry else .75)
            self.assertLessEqual(vy[mask].abs().max(), .20 if carry else .25)
            self.assertLessEqual(wz[omni].abs().max(), .55 if carry else .85)
            self.assertGreaterEqual(wz[turn].abs().min(), .30 if carry else .35)
            self.assertLessEqual(wz[turn].abs().max(), .65 if carry else .85)
        env.ep_step += 1
        second = command(*inputs)
        replay = torch.compile(online.replay_command, backend="eager", fullgraph=True)
        self.assertTrue(torch.equal(second, replay(cmd, first, out, None, None)))
        limit = torch.tensor([.02, .02, .04])
        torch.testing.assert_close(second[:, :3], out["vel_cmd"].clamp(-2 * limit, 2 * limit))
        torch.testing.assert_close(second[:, 7], torch.full_like(height, .73))
        buf = ReplayBuffer(2, len(stages), "cpu", 3, 1, store_vel_state=True)
        buf.add({k: out.get(k, torch.zeros_like(t[0])) for k, t in buf.data.items()})
        snapshot, _ = buf.starts_at(env.f * 0, env.f, 1)
        for k, v in out.items():
            self.assertEqual(snapshot[k].dtype, v.dtype)
            self.assertTrue(torch.equal(snapshot[k], v))

    def test_exclusive_claims_and_episode_budget(self):
        torch.manual_seed(42)
        stages = torch.arange(5).repeat(128)
        collector, inputs = self.collector(stages, stop=.5, ramp=1.)
        env = inputs[0]
        collector.command(*inputs)
        fields = collector.fields
        vel, stop, ramp = collector.vel_trigger >= 0, collector.trigger >= 0, fields["ramp_active"]
        self.assertTrue(vel.any() and stop.any() and ramp.any())
        self.assertFalse(((vel & stop) | (vel & ramp) | (stop & ramp)).any())
        self.assertTrue(torch.equal(ramp, (stages == 0) | (stages == 2)))
        self.assertTrue(((collector.vel_hold >= 50) & (collector.vel_hold <= 100)).all())
        self.assertTrue((collector.vel_trigger + collector.vel_hold <= env.max_episode_steps).all())
        env.ep_step = torch.maximum(collector.trigger, collector.vel_trigger).clamp_min(1)
        collector.command(*inputs)
        self.assertTrue(torch.equal(fields["vel_active"], vel))
        self.assertTrue(torch.equal(fields["stop_active"], stop))
        self.assertTrue(torch.equal(online.supervision_allowed(fields, True), ~(vel | stop)))
        self.assertTrue(torch.equal(online.supervision_allowed(fields, False), ~(vel | stop | ramp)))
        env.ep_step.zero_()
        inputs[2].zero_()
        collector.command(*inputs)
        self.assertFalse(online.override_mask(fields).any())

    def test_partial_fields_and_tail(self):
        f = torch.tensor([4, 4, 4])
        for keys in ((), ("ramp",), ("stop",), ("vel",), ("stop", "vel"), ("ramp", "stop", "vel")):
            start = dict(f=f)
            budget = torch.ones_like(f)
            for i, key in enumerate(("stop", "vel", "ramp")):
                if key in keys:
                    start[key + "_active"] = torch.arange(3) == i
                    if key != "ramp":
                        start[key + "_remaining"] = f - i
                        budget[i] = 4 - i
            self.assertTrue(torch.equal(online.remaining_steps(start, f - 3), budget))
            frames, dest, remaining = rollout_frames(start, f + 1, 5)
            self.assertTrue(torch.equal(remaining, budget))
            self.assertTrue((dest == 5).all())
            self.assertTrue(torch.equal(frames == 4, torch.arange(6)[:, None] < budget))
        self.assertIs(online.override_mask({}), False)


class SchedulesAndScore(unittest.TestCase):
    def test_cli_resume_and_validation(self):
        resolve = wave1.TrainingOptions.resolve
        defaults = vars(resolve([])["args"])
        self.assertFalse(defaults["v4_zero_stop"] or defaults["v4_cmd_decouple"] or defaults["online_vel_cmd_prob"])
        self.assertEqual(defaults["zero_cmd_action_rate_mult"], 2.5)
        for name in ("stage3_blend_end", "stage3_dagger_end", "stage3_action_noise_min"):
            self.assertIsNone(defaults[name])
        prior = dict(v4_zero_stop=True, v4_cmd_decouple=True, online_vel_cmd_prob=.4, stage3_action_noise_min=.01,
                     zero_cmd_action_rate_mult=3., stage3_blend_end=.85, stage3_dagger_end=0.)
        resumed = vars(resolve(["--resume", "old.pt"], prior)["args"])
        self.assertEqual({k: resumed[k] for k in prior}, prior)
        for noise in (.1, .01):
            args = resolve(["--v4_zero_stop", "--action_noise", str(noise)])["args"]
            self.assertEqual(args.stage3_action_noise_min, min(.02, noise))
        for flag, bad in (("stage3_action_noise_min", ".11"), ("stage3_action_noise_min", "-1"),
                          ("stage3_dagger_end", "-1"), ("stage3_blend_end", "1.01"),
                          ("online_vel_cmd_prob", "-.01"), ("zero_cmd_action_rate_mult", ".99")):
            for value in (bad, "nan", "inf"):
                with self.subTest(flag=flag, value=value), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    resolve(["--" + flag, value])

    def test_noise_blend_dagger(self):
        scope = wave1.TrainingOptions.resolve(["--v4_zero_stop"])
        args = scope["args"]
        gate = GateController(stage=3, entered=10, stage3_decay_iters=100, stage3_dagger_weight=.15,
                              student_reward_blend=.4)
        old = gate.state_dict()
        del old["stage3_dagger_end"], old["stage3_blend_end"]
        gate = GateController(**old)
        self.assertEqual((gate.reward_blend(110, True), gate.stage3_dagger_at(110)), (.4, .15))

        def noise(t, enabled=True):
            return scope["effective_action_noise"](t, gate, args, model_b_alternating=enabled)

        self.assertEqual(noise(110, False), .10)
        self.assertAlmostEqual(noise(110), .02)
        gate.stage3_decay_start = 20
        gate.stage3_blend_end, gate.stage3_dagger_end = .85, 0.
        for t, p in ((0, 0.), (20, 0.), (45, .25), (70, .5), (120, 1.), (200, 1.)):
            self.assertAlmostEqual(noise(t), .06 + .04 * math.cos(math.pi * p))
            self.assertAlmostEqual(gate.reward_blend(t, True), .4 + .45 * p)
            self.assertAlmostEqual(gate.stage3_dagger_at(t), .15 * (1. - p))
        gate.stage3_decay_iters = 0
        self.assertEqual((noise(1), gate.reward_blend(1, True), gate.stage3_dagger_at(1)), (.02, .85, 0.))
        args.stage3_action_noise_min = None
        self.assertEqual(noise(120), .10)
        gate.stage = 2
        args.stage3_action_noise_min = .02
        self.assertEqual((noise(120), gate.reward_blend(120, True), gate.stage3_dagger_at(120)), (.10, .4, .15))

    def test_external_penetration_rate(self):
        unified_tasks = dict(per_stage={k: dict(n=20, Y=18, unsafe=1, nonfinite=0) for k in FIVE_TASK_GROUPS},
                             per_world={}, stand_by_kind={})
        score = score_v4_deploy_snapshot(unified_tasks, table_pen_rate=.0716)
        self.assertFalse(score["safe"])
        self.assertEqual(score["table_pen_rate"], .0716)
        self.assertAlmostEqual(score["composite_score"], .9 - .5 * .0716)
        unified_tasks["per_stage"]["loaded05"]["table_pen_failed"] = 20
        self.assertTrue(score_v4_deploy_snapshot(unified_tasks, table_pen_rate=0.)["safe"])
        for bad in (-.01, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                score_v4_deploy_snapshot(unified_tasks, table_pen_rate=bad)


if __name__ == "__main__":
    unittest.main()
