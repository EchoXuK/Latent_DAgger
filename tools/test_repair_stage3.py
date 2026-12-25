"""CPU and optional --gpu regressions for causal P2 collection, imagination and distillation."""
from dataclasses import replace
from pathlib import Path
import contextlib
import copy
import io
import sys
import shlex
import subprocess
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from blinkmimic import online_cmd, teacher_route_a as route
from blinkmimic.alternating import action_mse
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.carry_task import UnifiedFiveTaskStats
from blinkmimic.cmd_gen import CommandLib, CommandMode as Mode
from blinkmimic.causal_planner import SchemeBCausalPlanner, causal_velocity_mode
from blinkmimic.dr import DeploySensorBuffer, ImaginedSensorQueue
from blinkmimic.mdp import flatten_state
from blinkmimic.networks import WorldModel
from blinkmimic.rotations import causal_clip_yaw_mat, causal_safe_yaw_step, init_causal_yaw_u, safe_yaw_mat, so3_exp, yaw_mat
from blinkmimic.tri_latent import command_alignment, init_depth_gate, P2_VARIANT, step_depth_gate
from blinkmimic.tri_training import UnifiedCommandGradients, command_parameters
if __package__:
    from . import test_phase1_routeb as fixture
    from .test_stage2_alignment_yaw import make_updates, max_jump
else:
    import test_phase1_routeb as fixture
    from test_stage2_alignment_yaw import make_updates, max_jump

ROOT = Path(__file__).resolve().parents[1]
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")

torch.set_num_threads(2)


class Stage3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.RouteB.setUpClass()
        cls.base = fixture.RouteB()
        cls.tri = make_updates(cls.base.robot, cls.base.kin)
        cls.tri.command_supervision = cls.tri._command_supervision

    def test_causal_velocity_and_commands(self):
        pitch = torch.linspace(0., 120., 20).deg2rad()
        R = so3_exp(pitch[:, None] * torch.tensor([0., 1., 0.]))
        yaw = so3_exp(torch.tensor([[0., 0., 0.], [0., 0., .0002]]))
        m = NS(root_R=torch.cat((R, yaw)), root_p=torch.zeros(22, 3), num_frames=22,
               clip_id=torch.arange(22) // 20, clip_start=torch.tensor([0, 20]),
               clip_end=torch.tensor([19, 21]), clip_len=torch.tensor([20, 2]),
               root_v=torch.tensor([[1., 0., 0.]]).expand(22, 3), root_w=torch.zeros(22, 3),
               commands=NS(mode_id=torch.ones(22, dtype=torch.long)))
        m.root_p[:20, 0] = torch.arange(20) * .02
        m.root_p[19, 0] += .08
        m.root_p[21, 0] = .0002
        frames = torch.tensor([0, 1, 15, 18, 19, 20, 21])
        expected = torch.zeros(len(frames), 3)
        expected[1:5, 0] = torch.tensor([1., 1., 1., 1.5])
        torch.testing.assert_close(causal_velocity_mode(m, frames)[0], expected)
        m.commands = CommandLib(m, m.commands.mode_id, cmd_dim=10, safe_yaw_cmd=True, causal_yaw_cmd=True)
        torch.testing.assert_close(m.commands.causal_yaw, torch.cat([causal_clip_yaw_mat(x) for x in (R, yaw)]))
        torch.testing.assert_close(m.commands.smooth_vel[:20, 0], torch.ones(20))
        velocity, _ = torch.compile(causal_velocity_mode, backend="eager", fullgraph=True)(m, frames)
        torch.testing.assert_close(velocity, expected)
        self.assertFalse(velocity[-2:].any())
        # In a deep bend, the lateral axis follows a turn that offline interpolation holds fixed.
        del m.causal_yaw
        m.root_R[19] = so3_exp(torch.tensor([0., 0., .5])) @ R[19]
        turned = CommandLib(m, m.commands.mode_id, cmd_dim=10, safe_yaw_cmd=True, causal_yaw_cmd=True)
        torch.testing.assert_close(turned.smooth_vel[19, :2], causal_clip_yaw_mat(m.root_R[:20])[-1, 0, :2])
        del m.causal_yaw
        m.root_p[16:20] = m.root_R[16:20] = torch.nan
        torch.testing.assert_close(causal_velocity_mode(m, frames[[2, 6]])[0], expected[[2, 6]])

    def test_replay_switches(self):
        modes = torch.tensor([Mode.CARRY_MOVE, Mode.FREE_MOVE, Mode.FREE_MOVE, Mode.CARRY_MOVE])
        m = NS(clip_start=torch.tensor([0]), clip_id=torch.zeros(4, dtype=torch.long),
               root_R=torch.eye(3).repeat(4, 1, 1), root_p=torch.zeros(4, 3), commands=NS(mode_id=modes))
        previous = torch.zeros(4, 10)
        previous[:, 7:] = torch.tensor([.6, .5, -.1])
        source = dict(ramp_mode=torch.tensor([Mode.APPROACH_LIFT, Mode.LOWER_PLACE, Mode.LOWER_PLACE, Mode.FREE_MOVE]),
                      ramp_active=torch.tensor([True, True, True, False]), ramp_released=torch.arange(4) == 2,
                      ramp_age=torch.full((4,), 12), ramp_duration=torch.full((4,), 60.),
                      ramp_target=torch.ones(4, 3), ramp_start=torch.full((4, 3), .4), ramp_pose=previous[:, 7:].clone())
        snapshot = copy.deepcopy(source)
        start = dict(source)
        cmd = torch.zeros_like(previous)
        replay = torch.compile(online_cmd.replay_command, backend="eager", fullgraph=True)
        first = replay(cmd, previous, start, m, torch.arange(4))
        torch.testing.assert_close(first[:2, 7:], previous[:2, 7:])
        torch.testing.assert_close(start["ramp_start"][:2], previous[:2, 7:])
        torch.testing.assert_close(start["ramp_start"][2], source["ramp_start"][2])
        torch.testing.assert_close(start["ramp_target"][:3], torch.tensor([[.76, 0., .05], [.76, 0., 0.], [.76, 0., 0.]]))
        self.assertEqual(start["ramp_age"].tolist(), [0, 0, 13, 12])
        self.assertEqual(start["ramp_mode"].tolist(), [2, 0, 0, 0])
        second = replay(cmd, first, start, m, torch.arange(4))
        self.assertEqual(start["ramp_age"].tolist(), [1, 1, 14, 12])
        self.assertTrue((second[:2, 7] > first[:2, 7]).all())
        self.assertTrue(torch.equal(second[3], cmd[3]))
        for key, value in source.items():
            self.assertTrue(torch.equal(start[key][3], value[3]))
        torch.testing.assert_close(source, snapshot)

    def test_prefix_and_quintic(self):
        R = torch.eye(3)[None]
        zero = torch.zeros(1, 3)
        q = torch.zeros(1, 29)
        state = (zero, R, zero, zero, q, q, zero + .44, R, zero, zero)
        f = torch.tensor([2])
        yes = torch.tensor([True])
        body, image = torch.randn(1, 10, 99), torch.rand(1, 1, 18, 32)
        pi = self.tri.policy
        results = []
        for future in (0., 100.):
            m = NS(clip_start=f*0, clip_id=torch.zeros(20, dtype=torch.long), root_R=R.repeat(20,1,1),
                   root_p=zero.repeat(20,1), commands=NS(mode_id=torch.ones(20, dtype=torch.long)),
                   scene=lambda _: torch.ones(1, 10))
            m.root_p[3:] = future
            m.root_R[3:] = so3_exp(torch.tensor([0., 0., future]))
            m.commands.mode_id[3:] = int(future > 0)
            p = SchemeBCausalPlanner(self.base.kin, 1, "cpu")
            env = NS(f=f, motion=m, state=lambda: state, layout=NS(slices={}))
            cmd = p.command(env, NS(visible=yes, table_visible=yes), torch.zeros(1,4,dtype=torch.bool))
            alpha = step_depth_gate(init_depth_gate(cmd), cmd)
            results.append((*causal_velocity_mode(m, f), cmd, alpha, pi.forward_deploy(body, image, cmd, alpha)))
        for a, b in zip(*results):
            self.assertTrue(torch.equal(a, b))
        p = SchemeBCausalPlanner(self.base.kin, 1, "cpu")
        p.pelvis_height = lambda *_: torch.tensor([.76])
        def tick():
            return p.step(zero, f-1, q, R, torch.full((1,2), .44), yes.expand(1,2), ~yes)
        prev = tick()
        self.assertAlmostEqual(p.target[0,0].item(), .56)
        m.root_R[3:] = R
        m.root_p.zero_()
        collector = online_cmd.OnlineCommands.__new__(online_cmd.OnlineCommands)
        collector.planner, collector.prob = p, 0.
        collector.fields = dict(ramp_active=yes)
        replay = ReplayBuffer(2, 1, "cpu", 29, 1, store_ramp_state=True)
        row = {k: torch.zeros_like(x[0]) for k, x in replay.data.items()}
        collector.record(row)
        replay.add(row)
        snapshot, _ = replay.starts_at(f*0, f*0, 1)
        for i in range(10):
            prev = online_cmd.replay_command(prev, prev, snapshot, m, f + i)
            self.assertTrue(torch.equal(prev, tick()))

    def test_eligibility_and_image_supervision(self):
        tri = self.tri
        b = ReplayBuffer(2, 4, "cpu", 29, 1, object_state=True, tri_latent=True, tri_variant=P2_VARIANT,
                         with_commands=True, with_student=True, cmd_dim=10, mirror_depth=True,
                         store_policy_depth=True, image_labels=True, store_stop_state=True, aligned_ramp=True)
        b.size = b.ptr = 1
        b.data["is_student"].fill_(True)
        b.data["in_teacher_domain"].fill_(True)
        b.data["stop_active"].fill_(True)
        mask = torch.ones(2,2,dtype=torch.bool)
        fields = dict(stop_active=mask[0].clone(), ramp_active=mask[0])
        fields["stop_active"][0] = False
        weight = online_cmd.dagger_scale(fields, None, 1., True)
        x = torch.ones(2,2,1)
        self.assertEqual(action_mse(x, x*0, mask, weight), 2.)
        params = command_parameters(tri.policy, tri.decoders)
        opt = torch.optim.AdamW(params)
        before = [p.detach().clone() for p in params]
        tri.fit_cmd(b, opt, params)
        self.assertTrue(all(torch.equal(p, v) for p, v in zip(params, before)))
        self.assertTrue(all(st["step"] == 0 for st in opt.state.values()))
        b.data["stop_active"].zero_()
        b.data["policy_depth_age"].fill_(1)
        b.data["visible_img"].fill_(True)
        b.data["approach_img"].fill_(True)
        b.data["contact0"].fill_(True)
        f = self.base.frames(1).repeat(4)
        state = list(self.base.m.ref_state(f))
        b.data["s"][0] = flatten_state(state)
        state[6] = state[6] + .3
        b.data["s_img"][0] = flatten_state(state)
        expected = tri._command_labels(dict(s=b.data["s_img"][0].clone(), f=f), slice(1,None,2))[0]
        with patch.object(tri.args, "aux_geom_at_img_time", True, create=True), patch.object(
                tri, "command_supervision", wraps=tri.command_supervision) as call:
            tri.fit_cmd(b, opt, params)
        torch.testing.assert_close(call.call_args.args[4], expected)
        self.assertEqual(call.call_args.args[5].tolist(), [True, False, True, False])
        self.assertTrue(call.call_args.args[6].all())
        self.assertTrue(call.call_args.kwargs["geom_cmd"][:, 4].all())
        self.assertFalse(call.call_args.args[2][:, 4].any())

    def test_sensor_time(self):
        cfg = replace(self.base.robot.dr, sensor_obs_delay_prob=1., sensor_drop_prob=0.,
                      depth_delay_max_steps=1, depth_hold_prob=.5)
        sensors = DeploySensorBuffer(cfg, 2, 1, "cpu", paired_depth=True)
        for t in (-2, -1, 0):
            reset = torch.full((2,), t == -2)
            obs = torch.full((2,1), float(t))
            body = sensors.body_step(obs, reset)
            depth = obs[:, :, None, None].expand(-1,1,18,32)
            sensors.depth_lag.fill_(1)
            with patch("torch.rand", return_value=torch.tensor([.8,.1])):
                actual, mirror = sensors.depth_step(depth, reset, -depth)
            label = sensors.image_labels(obs, reset)
            self.assertTrue(torch.equal(actual, -mirror))
            torch.testing.assert_close(actual[:,:,0,0], label)
        self.assertEqual(sensors.img_age.tolist(), [1,2])
        self.assertTrue((body == -1).all())
        queue = ImaginedSensorQueue(cfg, sensors.export_state(), lambda x: x[:,:,0,0])
        with patch("torch.rand", return_value=torch.tensor([.8,.1])):
            delivered, z = queue.step(obs + 1, obs + 1)
        self.assertTrue((delivered == 0).all())
        self.assertEqual(z.flatten().tolist(), [0., -2.])

    def test_heading(self):
        c = torch.linspace(.50, -.45, 191)
        c = torch.cat((c, c.flip(0)))
        yaw = so3_exp(torch.tensor([0., 0., 1e-4]))
        pitch = yaw @ so3_exp(torch.stack((c*0, c.acos(), c*0), -1)) @ so3_exp(torch.tensor([1e-4, 0., 0.]))
        self.assertGreater(max_jump(safe_yaw_mat(pitch)), 179.)
        angle = torch.cat((torch.linspace(0., -2., 201), torch.linspace(-2., 2., 401)))
        roll = so3_exp(torch.stack((angle, angle*0, angle*0), -1))
        for seq, truth in ((pitch, yaw), (pitch[175:], yaw), (roll, torch.eye(3))):
            u = init_causal_yaw_u(seq[0])
            values = []
            for r in seq:
                H, u = causal_safe_yaw_step(r, u)
                torch.testing.assert_close(u.norm(), torch.tensor(1.))
                values.append(H)
            H = torch.stack(values)
            self.assertLess(max_jump(H), 2.)
            relative = truth.T @ H
            self.assertLess(torch.atan2(relative[:,1,0], relative[:,0,0]).abs().rad2deg().max(), 2.)
            upright = seq[:,2,2] > .35
            torch.testing.assert_close(H[upright], yaw_mat(seq[upright]))
        inverted = pitch[c < -.15]
        y = torch.stack((inverted[:,1,1], -inverted[:,0,1]), -1)
        torch.testing.assert_close(init_causal_yaw_u(inverted), torch.nn.functional.normalize(y))
        c = torch.cat((torch.linspace(-.45, .45, 181), torch.tensor([0., .15, -.15, .30, -.30]))).requires_grad_()
        R = so3_exp(torch.stack((c*0, c.acos(), c*0), -1))
        H, u = causal_safe_yaw_step(R, init_causal_yaw_u(R))
        self.assertTrue(torch.autograd.grad(H.sum() + u.sum(), c)[0].isfinite().all())

    def test_tracking_deep_pitch(self):
        # Offset the robot by 1.1 degrees across both Rzz = -.15 and the single-frame cutoff.
        pitch = torch.tensor([0., 98., 104.])
        axis = torch.tensor([0., 1., 0.])
        ref_R = so3_exp(pitch.deg2rad()[:, None] * axis)
        R = so3_exp((pitch + 1.1).deg2rad()[:, None] * axis)
        f = torch.tensor([0])
        m = NS(clip_id=f.repeat(3), clip_start=f, clip_end=f + 2, root_R=ref_R, root_p=torch.zeros(3, 3),
               box_pos=torch.tensor([[.38, 0., 0.]]).repeat(3, 1), box_rot=torch.eye(3).repeat(3, 1, 1),
               scenes=torch.ones(1, 10), recovery_complete=f.bool(), scene=lambda _: torch.ones(1, 10))
        task = copy.copy(self.base.task)
        task.mdp = NS(motion=m, cfg=self.base.mdp.cfg)
        task.stages, task.recovery_clips = f + 1, f.bool()
        stats = UnifiedFiveTaskStats(task, f)
        zero = m.root_p[:1]
        for i in (1, 2):
            state = (zero, R[i:i+1], zero, zero, None, None, m.box_pos[:1], m.box_rot[:1])
            stats._track(state, torch.zeros(1, 10), f + i)
            self.assertLess(stats.position_errors[-1].item(), .05)
        self.assertTrue(task.local_termination(state, f + 2, soft=False))
        headings = dict(causal_heading=causal_clip_yaw_mat(R)[-1:], ref_heading=causal_clip_yaw_mat(m.root_R)[-1:])
        for soft in (True, False):
            self.assertLess(task.local_termination(state, f + 2, soft=soft, **headings).item(), .1)
            tracking = task.student_tracking(state, f + 2, torch.ones(1, dtype=torch.bool), (False, True),
                                             soft=soft, **headings)
            self.assertLess(tracking.item(), .1)
        memory = stats.yaw_u.clone()
        stats._track((zero, R[:1] * torch.nan, *state[2:]), torch.zeros(1, 10), f + 2)
        torch.testing.assert_close(stats.yaw_u, memory)

    def test_local(self):
        task = self.base.task
        f = self.base.frames(1).repeat(4)
        state = list(self.base.m.ref_state(f))
        for soft in (False, True):
            before = task.local_termination(state, f, soft=soft)
            self.assertFalse(before.bool().any() if not soft else (before > .1).any())
            for i in (0,6):
                state[i][:,:2] += 100
            torch.testing.assert_close(before, task.local_termination(state, f, soft=soft))
        state[0][0,2] += 1
        state[1][1] = so3_exp(torch.tensor([torch.pi, 0., 0.])) @ state[1][1]
        state[6][2,0] += 1
        yes = torch.ones(4,dtype=torch.bool)
        with patch.object(self.base.mdp, "_aligned_body_positions", wraps=self.base.mdp._aligned_body_positions) as aligned:
            ref, rot = aligned(*state[:2], self.base.m.root_p[f], self.base.m.root_R[f], f)
            ref[:,:,:2] -= state[0][:,None,:2]
            ref[3,self.base.mdp.term_bodies[0],0] += 2
            aligned.return_value = (ref, rot)
            for stages, ramp in (((False, True), None), ((), yes)):
                self.assertTrue(task.student_tracking(state, f, ~yes, stages, soft=False, keep_local_safety=True,
                                                      ramp_active=ramp).all())

        n = 8
        f = f[:1].repeat(n)
        state = list(self.base.m.ref_state(f))
        state[0] = torch.tensor([[0., 0., .76]]).repeat(n, 1)
        state[1] = torch.eye(3).repeat(n, 1, 1)
        state[6] = state[0] + torch.tensor([.25, 0., .04])
        state[7] = state[1].clone()
        cmd = torch.tensor([[0.,0.,0.,0.,0.,1.,0.,.76,0.,.04]]).repeat(n,1)
        state[0][1:3,2] = torch.tensor([1.2, .2])
        state[1][3] = torch.diag(torch.tensor([1., -1., -1.]))
        state[6][4,2] = .01
        state[6][5,0] = 1.
        state[6][6,2] += .5
        state[6][7] = torch.tensor([5.,0.,.65])
        cmd[7,3:7] = torch.tensor([1.,0.,0.,0.])
        active = torch.ones(n, dtype=torch.bool)
        expected = torch.tensor([False] + [True]*6 + [False])
        motion = self.base.m
        crouch = motion.root_p.clone()
        crouch[f,2] = .45
        rot = motion.root_R.clone()
        rot[f] = so3_exp(torch.tensor([0., torch.tensor(.35).acos(), 0.]))
        with patch.multiple(motion, root_p=crouch, root_R=rot, box_pos=motion.box_pos + 10):
            for soft in (False, True):
                def evaluate():
                    return task.student_tracking(state, f, active.float() if soft else active, (),
                                                 soft=soft, cmd=cmd, ramp_active=active, stop_active=active,
                                                 keep_local_safety=True)
                result = evaluate()
                if soft:
                    self.assertTrue((result[~expected] < .05).all() and (result[expected] > .95).all())
                else:
                    self.assertTrue(torch.equal(result, expected))
                for i in (0, 6):
                    state[i][:,:2] += 100
                torch.testing.assert_close(result, evaluate())

    def test_wrist_and_joint(self):
        flags = subprocess.check_output(["bash", "-c", 'source scripts/presets.sh; echo "${PRESET[alternating_p2_deploy_v2]}"'],
                                        cwd=ROOT, text=True)
        args = fixture.cli(shlex.split(flags))
        self.assertTrue(args.critic_mask_unboxed)
        self.assertTrue(args.cmd_norm_include_online)
        self.assertEqual((args.student_cmd_fit_weight, args.student_cmd_rl_weight), (1., 1.))
        self.assertEqual(fixture.cli(["--student_cmd_fit_weight", ".3"]).student_cmd_fit_weight, .3)
        for bad in ("-1", "inf"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                fixture.cli(["--student_cmd_fit_weight", bad])
        self.assertTrue(args.student_unified_cmd_opt and args.student_keep_local_safety)
        self.assertEqual((args.student_wrist_pd_scale, args.student_wrist_pd_tail_cap), (1.,8.))
        o = torch.ones(4)
        params = route.WristPDParams(torch.arange(4), o, o, o*0, o, o)
        layout = NS(slices={"action_lag": 0}, get=lambda xi, _: xi)
        cost = fixture.load_entrypoint_functions("train", ["student_pd_cost"], torch=torch, route_a=route,
                                                 layout=layout, wrist_pd=params, args=args)["student_pd_cost"]
        q = o[None]*0
        def penalty(lag, a, prev):
            return cost((q,q,torch.tensor([[lag]])), q, a, prev)
        torch.testing.assert_close(penalty(4,q,q+2), penalty(0,q+2,q))
        self.assertLess(penalty(4,q,q+2), penalty(4,q+2,q))
        logits = torch.full((2,16), -torch.inf)
        logits[0,[0,12]] = logits[1,[4,8]] = 0.
        feet, _, joint = WorldModel.contact_probabilities(NS(joint_contact_modes=True), logits, True)
        self.assertEqual(joint.tolist(), [.5,0.])
        self.assertEqual(feet[:,:2].prod(-1).tolist(), [.25,.25])

    def test_live_and_unified(self):
        tri = self.tri
        pi = tri.policy
        pi.zero_grad(set_to_none=True)
        args = (pi, tri.teacher, torch.randn(2,10,99), torch.rand(2,1,18,32), torch.randn(2,10),
                torch.randn(2,pi.priv_encoder[0].in_features), tri.command_scale)
        frozen = command_alignment(*args)[3]
        live = command_alignment(*args, live_actor_policy=pi)[3]
        self.assertFalse(torch.allclose(frozen, live))
        live.mean().backward()
        self.assertTrue(all(p.grad is None for p in pi.actor.parameters()))
        for module in (pi.cmd_encoder, pi.hat_rel):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))
        # Nonzero residual weights make an unintended latent path through hat_rel observable.
        actor_before = copy.deepcopy(pi.actor.state_dict())
        rel_before = copy.deepcopy(pi.hat_rel.state_dict())
        try:
            pi.actor.load_state_dict(tri.teacher.actor.state_dict())
            torch.nn.init.normal_(pi.hat_rel[-1].weight, std=.02)
            params = (*pi.cmd_encoder.parameters(), *pi.hat_rel.parameters())
            def aligned(actor):
                pi.zero_grad(set_to_none=True)
                mse = command_alignment(*args, live_actor_policy=actor)[3]
                mse.mean().backward()
                self.assertTrue(all(p.grad is None for p in pi.actor.parameters()))
                return mse.detach(), [p.grad.clone() for p in params]
            torch.testing.assert_close(aligned(None), aligned(pi), rtol=0, atol=0)
        finally:
            pi.actor.load_state_dict(actor_before)
            pi.hat_rel.load_state_dict(rel_before)
        head = tri.decoders.cmd_aux_head
        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.AdamW([p])
        aux = torch.optim.AdamW([p, *head.parameters()])
        merged = UnifiedCommandGradients([p])
        aux.zero_grad()
        (p*2 + head(torch.ones(1,head[0].in_features)).sum()).backward()
        merged.stage(torch.tensor(True))
        aux.step()
        saved = [x.detach().clone() for x in head.parameters()]
        (p*3).backward()
        merged.merge(.5, 2.)
        self.assertEqual(p.grad, 7.)
        opt.step()
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(saved, head.parameters())))
        self.assertNotIn(p, aux.state)
        self.assertEqual(opt.state[p]["step"], 1)

    def test_unified_adam_handoff(self):
        for weight in (.15, 0.):
            tri = make_updates(self.base.robot, self.base.kin)
            cmd = torch.zeros(2, 10)
            scope, _ = fixture.stage3_update_fixture("cpu", tri.policy, tri.teacher, tri.decoders,
                                                      torch.randn(2, 10, 99), torch.rand(2, 1, 18, 32),
                                                      cmd, tri.motion.scene(cmd))
            scope["args"].student_unified_cmd_opt = True
            scope["args"].stage3_dagger_weight = weight
            fit, rl = scope["opt_cmd"], scope["opt_cmd_rl"]
            lr = rl.param_groups[0]["lr"]
            for p in scope["cmd_params"]:
                p.grad = torch.ones_like(p)
            fit.step()
            original = dict(fit.state)
            with patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "empty_cache"):
                scope["p2_stage_transition"](2, 3, "specialization_passed")
            self.assertIs(rl.param_groups[0]["lr"], lr)
            self.assertEqual(bool(fit.state), weight > 0)
            for p in scope["cmd_bptt_params"]:
                self.assertNotIn(p, fit.state)
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    self.assertTrue(torch.equal(original[p][key], rl.state[p][key]))
                    self.assertNotEqual(original[p][key].data_ptr(), rl.state[p][key].data_ptr())

    def test_actor_queue_and_shared_update(self):
        tri = make_updates(self.base.robot, self.base.kin)
        pi, head = tri.policy, tri.decoders.cmd_aux_head
        body = torch.randn(2, 10, 99)
        depth = torch.rand(2, 1, 18, 32)
        cmd = torch.tensor([[.2, 0., 0., 0., 1., 0., 0., .75, 0., .04]]).repeat(2, 1)
        scope, fit = fixture.stage3_update_fixture("cpu", pi, tri.teacher, tri.decoders, body, depth, cmd,
                                                   tri.motion.scene(cmd))
        cfg = replace(self.base.robot.dr, sensor_drop_prob=0., depth_hold_prob=0.)
        start, _ = scope["buffer"].starts_at()
        start.update(body_lag=torch.ones(2, dtype=torch.bool), prev_body=body[:, -1]+1,
                     held_body=body[:, -1], depth_lag=torch.ones(2, dtype=torch.long),
                     depth_ring=torch.stack((depth, 1-depth), 1), held_depth=1-depth,
                     img_age=torch.ones(2, dtype=torch.long), elapsed=torch.ones(2, dtype=torch.long))
        scope["args"].imagine_sensor_delay = scope["args"].student_unified_cmd_opt = True
        scope["keep_stage3_teacher"] = True
        scope["args"].student_cmd_fit_weight = scope["args"].student_cmd_rl_weight = 1.
        merged = UnifiedCommandGradients(scope["cmd_bptt_params"])
        scope.update(robot=NS(dr=cfg), ImaginedSensorQueue=ImaginedSensorQueue,
                     unified_cmd=merged, opt_cmd_unified=scope["opt_cmd_rl"])
        step = scope["tri"].alternating_step_stage3
        seen = []

        def capture(state, z, history, *rest, policy_z, **kw):
            seen.append((z, history, policy_z))
            nxt, act, _, contacts, oracle = step(state, policy_z, history, *rest, **kw)
            return nxt, act, z + .2, contacts, oracle

        scope["tri"].alternating_step_stage3 = capture
        fit.func.__self__.args.cmd_align_live_actor = True
        saved = [x.detach().clone() for x in head.parameters()]
        shared = next(pi.cmd_encoder.parameters())
        with shared.register_hook(lambda grad: torch.full_like(grad, torch.nan)):
            fit(unified=merged)
        self.assertFalse(merged.ok)
        self.assertTrue(all((g == 0).all() for g in merged.fit))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(saved, head.parameters())))
        with shared.register_hook(lambda grad: torch.ones_like(grad)):
            fit(unified=merged)
        self.assertTrue(merged.ok)
        norm = fit.func.__self__.command_metrics[-1]
        self.assertGreater(norm, 2.)
        torch.testing.assert_close(merged.fit[0], torch.ones_like(shared) * (2 / (norm + 1e-6)))
        for param in merged.shared:
            param.grad = torch.full_like(param, .125)
        merged.merge(1., 1.)
        for param, g in zip(merged.shared, merged.fit):
            torch.testing.assert_close(param.grad, g + .125, rtol=0, atol=0)
        saved = [x.detach().clone() for x in head.parameters()]
        with patch.object(merged, "merge", wraps=merged.merge) as merge:
            scope["actor_update"]()
        merge.assert_called_once_with(1., 1.)
        torch.testing.assert_close(seen[0][2], pi.encode_depth(1-depth))
        torch.testing.assert_close(seen[1][2], seen[0][0])
        torch.testing.assert_close(seen[1][0], seen[0][0] + .2)
        torch.testing.assert_close(seen[1][1][:,-1], start["prev_body"])
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(saved, head.parameters())))
        self.assertEqual(set(scope["opt_cmd"].state), set(head.parameters()))
        for p in scope["cmd_bptt_params"]:
            self.assertEqual(scope["opt_cmd_rl"].state[p]["step"], 1.)

        # Isolate orthogonal fit and RL gradients and measure them before the final joint clip.
        def axis_grad(grad, index, size):
            result = torch.zeros_like(grad)
            result.flatten()[index] = size
            return result

        merge = merged.merge

        def check_balance(alpha, beta):
            merge(alpha, beta)
            torch.testing.assert_close(shared.grad.flatten()[:2], torch.tensor([2., 2.]))

        with contextlib.ExitStack() as hooks:
            for p in scope["cmd_params"]:
                if p is not shared and p.requires_grad:
                    hooks.enter_context(p.register_hook(torch.zeros_like))
            with shared.register_hook(lambda g: axis_grad(g, 0, 20.)):
                fit(unified=merged)
            hooks.enter_context(shared.register_hook(lambda g: axis_grad(g, 1, 20.)))
            spy = hooks.enter_context(patch.object(merged, "merge", side_effect=check_balance))
            scope["actor_update"]()
        spy.assert_called_once_with(1., 1.)

    def test_live_actor_target_fixed_point(self):
        tri = make_updates(self.base.robot, self.base.kin)
        pi, teacher = tri.policy, tri.teacher
        pi.eval()
        teacher.eval()
        actor_before = copy.deepcopy(pi.actor.state_dict())
        rel_before = copy.deepcopy(pi.hat_rel.state_dict())
        try:
            with torch.no_grad():
                # Simulate Stage 2 shared-actor drift away from the frozen teacher actor.
                for p in pi.actor.parameters():
                    p.add_(torch.randn_like(p) * .05)
            body = torch.randn(2, 10, 99)
            body[:, :5, 93:] = pi.rel_root_identity6
            depth = torch.rand(2, 1, 18, 32)
            cmd = torch.randn(2, 10)
            priv = torch.randn(2, pi.priv_encoder[0].in_features)
            priv[:, pi.presence_index] = 1.0  # box present so teacher.actor_depth keeps depth_a
            alpha = torch.ones(2, 1)
            scale = tri.command_scale
            with torch.no_grad():
                z_a = teacher.encode_priv(priv)
                rel_target = body[:, -5:, 93:].clone()
                pi.hat_rel[-1].weight.zero_()
                pi.hat_rel[-1].bias.zero_()
            # Force exact fixed point z_b == z_a and hat_rel == body[:, -5:, 93:].
            with patch.object(pi, "encode_cmd", side_effect=lambda *_: z_a.clone().requires_grad_(True)), \
                 patch.object(pi, "student_relative_root", side_effect=lambda *_: rel_target):
                mismatched = command_alignment(pi, teacher, body, depth, cmd, priv, scale,
                                               shared_depth=True, alpha_d=alpha,
                                               live_actor_policy=pi, live_actor_target=False)[3]
                self.assertTrue((mismatched > 1e-4).all())
                pi.zero_grad(set_to_none=True)
                z_b, _, _, matched, _ = command_alignment(pi, teacher, body, depth, cmd, priv, scale,
                                                          shared_depth=True, alpha_d=alpha,
                                                          live_actor_policy=pi, live_actor_target=True)
                torch.testing.assert_close(matched, torch.zeros_like(matched), atol=1e-10, rtol=0.)
                grad_z = torch.autograd.grad(matched.mean(), z_b)[0]
                torch.testing.assert_close(grad_z, torch.zeros_like(grad_z), atol=1e-10, rtol=0.)
            # Non-fixed-point: gradients flow to cmd_encoder only, never to pi.actor.
            pi.zero_grad(set_to_none=True)
            mse = command_alignment(pi, teacher, body, depth, cmd, priv, scale,
                                    shared_depth=True, alpha_d=alpha,
                                    live_actor_policy=pi, live_actor_target=True)[3]
            mse.mean().backward()
            self.assertTrue(all(p.grad is None for p in pi.actor.parameters()))
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in pi.cmd_encoder.parameters()))
            # Verify TriLatentUpdates._command_supervision wires live_actor_target=True iff cmd_align_live_actor.
            box = torch.zeros(2, 25)
            visible = torch.ones(2, dtype=torch.bool)
            contact = torch.zeros(2, 4)
            contact_valid = torch.ones(2, dtype=torch.bool)
            for flag in (True, False):
                tri.args.cmd_align_live_actor = flag
                with patch("blinkmimic.tri_training.command_alignment", wraps=command_alignment) as spy:
                    tri._command_supervision(body, depth, cmd, priv, box, visible, contact, contact_valid, alpha_d=alpha)
                kw = spy.call_args.kwargs
                self.assertIs(kw["live_actor_policy"], pi if flag else None)
                self.assertIs(kw["live_actor_target"], flag)
        finally:
            pi.actor.load_state_dict(actor_before)
            pi.hat_rel.load_state_dict(rel_before)

    def test_default_manifest_unchanged(self):
        from blinkmimic.parent_splits import build
        manifest = build(ROOT / "box_carry_three_stage_v2/augmented_zero_stand_v2")
        import json
        self.assertEqual(manifest, json.loads((ROOT / "scripts/parent_folds_v3.json").read_text()))


@unittest.skipUnless(GPU and torch.cuda.is_available(), "requires --gpu and CUDA")
class Stage3CUDA(unittest.TestCase):
    @staticmethod
    def warmup(*steps):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                for step in steps:
                    step()
        torch.cuda.current_stream().wait_stream(side)

    def test_live_alignment_graph(self):
        from blinkmimic import networks
        from blinkmimic.tri_latent import TriLatentPolicy

        pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10).cuda()
        teacher = TriLatentPolicy(10, P2_VARIANT).cuda().eval().requires_grad_(False)
        torch.nn.init.normal_(pi.hat_rel[-1].weight, std=.02)
        body = torch.randn(4, 10, 99, device="cuda")
        image = torch.rand(4, 1, 18, 32, device="cuda")
        cmd = torch.randn(4, 10, device="cuda")
        priv = torch.randn(4, pi.priv_encoder[0].in_features, device="cuda")
        scale = torch.ones(pi.latent_dims[-1], device="cuda")

        def step():
            pi.zero_grad(set_to_none=True)
            mse = command_alignment(pi, teacher, body, image, cmd, priv, scale,
                                    shared_depth=True, live_actor_policy=pi)[3]
            mse.mean().backward()
            return mse.detach(), tuple(tuple(p.grad for p in m.parameters()) for m in (pi.cmd_encoder, pi.hat_rel))

        old = networks.AMP_DTYPE
        try:
            networks.AMP_DTYPE = torch.bfloat16
            self.warmup(step)
            expected = step()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = step()
            for _ in range(3):
                graph.replay()
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-3)
                self.assertTrue(all(p.grad is None for p in pi.actor.parameters()))
                for grads in actual[1]:
                    self.assertTrue(all(g.isfinite().all() and g.abs().sum() > 0 for g in grads))
        finally:
            networks.AMP_DTYPE = old

    def test_live_target_alignment_graph(self):
        from blinkmimic import networks
        from blinkmimic.tri_latent import TriLatentPolicy

        pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10).cuda()
        teacher = TriLatentPolicy(10, P2_VARIANT).cuda().eval().requires_grad_(False)
        with torch.no_grad():
            for p in pi.actor.parameters():
                p.add_(torch.randn_like(p) * .05)
        torch.nn.init.normal_(pi.hat_rel[-1].weight, std=.02)
        body = torch.randn(4, 10, 99, device="cuda")
        image = torch.rand(4, 1, 18, 32, device="cuda")
        cmd = torch.randn(4, 10, device="cuda")
        priv = torch.randn(4, pi.priv_encoder[0].in_features, device="cuda")
        scale = torch.ones(pi.latent_dims[-1], device="cuda")

        def step():
            pi.zero_grad(set_to_none=True)
            mse = command_alignment(pi, teacher, body, image, cmd, priv, scale,
                                    shared_depth=True, live_actor_policy=pi, live_actor_target=True)[3]
            mse.mean().backward()
            return mse.detach(), tuple(tuple(p.grad for p in m.parameters()) for m in (pi.cmd_encoder, pi.hat_rel))

        old = networks.AMP_DTYPE
        try:
            networks.AMP_DTYPE = torch.bfloat16
            self.warmup(step)
            expected = step()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = step()
            for _ in range(3):
                graph.replay()
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-3)
                self.assertTrue(all(p.grad is None for p in pi.actor.parameters()))
                for grads in actual[1]:
                    self.assertTrue(all(g.isfinite().all() and g.abs().sum() > 0 for g in grads))
        finally:
            networks.AMP_DTYPE = old

    def test_unified_graphs(self):
        from blinkmimic.optim import masked_step

        shared = torch.nn.Parameter(torch.ones(8, device="cuda"))
        aux = torch.nn.Parameter(torch.ones_like(shared))
        opt_cmd = torch.optim.AdamW([shared, aux], fused=True, capturable=True)
        opt_unified = torch.optim.AdamW([shared], fused=True, capturable=True)
        unified = UnifiedCommandGradients([shared])
        valid = torch.ones((), dtype=torch.bool, device="cuda")

        def fit():
            opt_cmd.zero_grad(set_to_none=True)
            loss = shared.square().sum() * torch.where(valid, 1., torch.nan) + aux.square().sum()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_([shared, aux], 2.)
            ok = norm.isfinite() & loss.isfinite()
            unified.stage(ok)
            unified.ok.copy_(ok)
            masked_step(opt_cmd, ok)

        def actor():
            opt_unified.zero_grad(set_to_none=True)
            shared.square().mean().backward()
            unified.merge(1., 1.)
            norm = torch.nn.utils.clip_grad_norm_([shared], 1.)
            masked_step(opt_unified, unified.ok & norm.isfinite())

        self.warmup(fit, actor)
        cmd_graph, actor_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(cmd_graph):
            fit()
        self.assertIsNone(shared.grad)
        with torch.cuda.graph(actor_graph):
            actor()

        def snapshot():
            return (shared.detach(), aux.detach(), opt_cmd.state_dict()["state"], opt_unified.state_dict()["state"])

        for flag in (True, False, True, False):
            before = copy.deepcopy(snapshot())
            valid.fill_(flag)
            cmd_graph.replay()
            self.assertEqual(bool(unified.ok), flag)
            self.assertNotIn(shared, opt_cmd.state)
            self.assertTrue(torch.equal(shared, before[0]))
            self.assertEqual(torch.equal(aux, before[1]), not flag)
            after_fit = aux.detach().clone()
            actor_graph.replay()
            self.assertTrue(torch.equal(aux, after_fit))
            self.assertEqual(torch.equal(shared, before[0]), not flag)
            if not flag:
                self.assertFalse(unified.fit[0].any())
                torch.testing.assert_close(snapshot(), before, atol=0, rtol=0)

    def test_compiled_queue_heading_contacts(self):
        from blinkmimic.dr import DomainRandCfg

        cfg = DomainRandCfg(sensor_drop_prob=0., depth_hold_prob=0.)
        lag = torch.arange(4, device="cuda") % 2
        history = torch.randn(4, 2, 3, device="cuda")
        state = dict(body_lag=lag.bool(), prev_body=history[:,0], held_body=history[:,1],
                     depth_lag=lag, depth_ring=history, held_depth=history[:,1], img_age=lag, elapsed=lag+1)
        world = NS(joint_contact_modes=True)
        prev_u = torch.tensor([[1., 0.]], device="cuda").expand(4, 2)
        R = so3_exp(torch.tensor([[0., a, 0.] for a in (0., 1.36, 1.57, 1.94)], device="cuda"))
        inputs = [torch.randn(4, d, device="cuda") for d in (3, 3, 16)] + [R]
        inputs = tuple(x.requires_grad_() for x in inputs)

        def forward(body, depth, logits, rotation):
            queue = ImaginedSensorQueue(cfg, state, lambda x: x)
            b, z = queue.step(body, depth)
            H, u = causal_safe_yaw_step(rotation, prev_u)
            marginal, wrists, feet = WorldModel.contact_probabilities(world, logits, return_both_feet=True)
            return b, z, H, u, marginal, wrists, feet

        def evaluate(fn):
            outputs = fn(*inputs)
            loss = sum(x.sum() for x in outputs)
            grads = torch.autograd.grad(loss, inputs)
            self.assertTrue(all(g.isfinite().all() and g.abs().sum() > 0 for g in grads))
            return outputs, grads

        expected = evaluate(forward)
        actual = evaluate(torch.compile(forward, fullgraph=True))
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
