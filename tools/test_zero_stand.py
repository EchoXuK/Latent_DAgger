"""ABCD acceptance, zero-command augmentation and differentiable reward regression tests."""
import unittest
from types import SimpleNamespace as NS

import numpy as np
import torch

from g1_stand import STATIC_ANCHOR, TAIL, VERSION, measure, first_run
from blinkmimic.box_carry import task_robot
from blinkmimic.carry_task import CarryStudentTask, UnifiedFiveTaskStats, stop_stability
from blinkmimic.cmd_gen import CommandLib, CommandMode, CommandState
from blinkmimic.online_cmd import OnlineCommands, stop_target
from blinkmimic.mirror import Mirror
from blinkmimic.networks import mlp
from blinkmimic.tri_latent import P2_VARIANT, TriLatentPolicy
from blinkmimic.tri_training import TriLatentUpdates, static_dwell_mask, window_drift, zero_command_masks


class Windows(unittest.TestCase):
    def test_confirmation_and_deadlines(self):
        self.assertIsNone(first_run(np.ones(14, bool)))
        self.assertEqual(first_run(np.ones(15, bool)), 0)
        for kind, last in zip("ABCD", (40, 45, 60, 75)):
            a = np.zeros((181, 5))
            a[:last, 3] = .06
            result = measure(kind, a)
            self.assertTrue(result["passed"], result)
            self.assertEqual(result["stop_step"], last)
            self.assertEqual(result["confirm_step"], last + 14)
            a[last, 4] = .06
            self.assertIn("unsettled", measure(kind, a)["failures"])

    def test_static_brake_and_anchor_share_boundary(self):
        self.assertEqual((VERSION, STATIC_ANCHOR, TAIL), ("unified_v4", 60, 100))
        a = np.zeros((161, 5))
        a[:38, 3] = .06
        row = measure("A", a)
        self.assertTrue(row["passed"])
        self.assertEqual((row["stop_step"], row["confirm_step"], row["anchor_step"]), (38, 52, 60))
        self.assertEqual(measure("B", a[:-1])["failures"], ["incomplete"])
        a[45, 0] = .051
        self.assertEqual(measure("A", a)["failures"], ["brake_exceeded"])
        a[45, 0] = 0.
        a[60:, 0] = .051
        self.assertEqual(measure("A", a)["failures"], ["brake_exceeded"])
        a[61, 0] = 0.
        self.assertIn("drift_xy", measure("A", a)["failures"])

    def test_drift_is_peak_and_yaw_is_continuous(self):
        a = np.zeros((300, 5))
        a[:, 2] = np.pi - .01
        a[80:, 2] = -np.pi + .01
        self.assertTrue(measure("A", a)["passed"])
        a[81, 0] = .024
        a[82, 2] = -np.pi + .04
        self.assertTrue(measure("A", a)["passed"])
        # Under unified_v4, B allows 3.0 cm XY and 3.5 deg yaw drift (at least as permissive as A).
        self.assertTrue(measure("B", a)["passed"])
        a[81, 0] = .031
        a[82, 2] = -np.pi + .065
        self.assertEqual(measure("B", a)["failures"], ["drift_xy", "drift_yaw"])
        a[10, 1] = .055
        self.assertIn("brake_exceeded", measure("A", a)["failures"])
        a[15, 3] = np.nan
        self.assertIn("nonfinite", measure("A", a)["failures"])

    def test_slow_drift_and_short_windows(self):
        a = np.zeros((181, 5))
        a[:, 3] = .03
        self.assertIn("unsettled", measure("C", a)["failures"])
        a[75:, 3] = 0.
        self.assertIn("incomplete", measure("D", a[:150])["failures"])
        self.assertTrue(measure("D", a)["passed"])
        a[-100:, 3] = .016
        self.assertIn("rms_failed", measure("D", a)["failures"])
        a[:, 3] = .01
        a[:, 0] = np.arange(len(a)) * .0002
        self.assertEqual(measure("D", a)["failures"], ["drift_xy"])
        self.assertIn("unsafe", measure("C", a, safe=False)["failures"])


def motion_fixture(device):
    n = 300
    f = torch.arange(n, device=device)
    p = torch.zeros(n, 3, device=device)
    p[:, 2] = .778
    v = torch.zeros_like(p)
    v[:150, 0] = .30
    m = NS(names=["05_zero_stand/C_04"], clip_id=f * 0, clip_start=f[:1], clip_end=f[-1:],
           clip_len=f[-1:] + 1, num_frames=n, clip_stage=f[:1] + 4, is_recovery_stage=f[:1].bool(),
           root_p=p, root_R=torch.eye(3, device=device).expand(n, -1, -1), root_v=v, root_w=p * 0,
           scenes=torch.ones(1, 10, device=device))
    m.commands = CommandLib(m, f * 0 + int(CommandMode.CARRY_MOVE), cmd_dim=10)
    return m


def yaw_rotation(angle):
    c, s = angle.cos(), angle.sin()
    z, one = torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack((c, -s, z, s, c, z, z, z, one), -1).reshape(-1, 3, 3)


class Dwell(unittest.TestCase):
    def test_stability_gain_and_signed_gradients(self):
        w = torch.tensor([.016, .016], dtype=torch.float64, requires_grad=True)
        drift = torch.deg2rad(torch.tensor([2., -2.], dtype=w.dtype)).requires_grad_()
        loaded = torch.tensor([False, True])
        zero = torch.zeros_like(w)
        old_root = torch.exp((.003 - (w.square() + .003**2).sqrt()) / w.new_tensor([.06, .05]))
        old = .4 * (1 - torch.exp(-w.square() / .35**2)) + .6 * .25 * (1 - old_root)
        new = -stop_stability(zero, w.square(), zero[:, None], zero, zero + 1, loaded, zero, drift.square())
        old_grad, = torch.autograd.grad(old.sum(), w)
        rate_grad, drift_grad = torch.autograd.grad(new.sum(), (w, drift))
        self.assertTrue((new >= 4 * old).all())
        gain = rate_grad / old_grad
        torch.testing.assert_close(gain, w.new_tensor([1.35995667, 1.06412460]), rtol=1e-6, atol=0.)
        # At this offset the narrower kernel saturates earlier. Compare the effective preset gradients.
        self.assertTrue((1.8 * gain > .7 * w.new_tensor([1.43135, 1.25491])).all())
        self.assertTrue((drift_grad * drift > 0).all())
        ideal = stop_stability(zero, zero, zero[:, None], zero, zero + 1, loaded, zero, zero)
        torch.testing.assert_close(ideal, zero, atol=0, rtol=0)

    def test_window_drift_and_student_masks(self):
        cmd = torch.zeros(6, 10)
        cmd[:, 3] = 1.
        cmd[1, 0] = .2
        cmd[2, 3:7] = torch.tensor([0., 0., 1., 0.])
        cmd[5, 3:7] = torch.tensor([0., 1., 0., 0.])
        p = torch.randn(6, 3, requires_grad=True)
        yaw = torch.full((6,), torch.pi - .001, requires_grad=True)
        v, w = torch.zeros_like(p), torch.zeros_like(p)
        v[2, 0] = .04
        state = p, yaw_rotation(yaw), v, w
        ids = torch.arange(6)
        zero, calm = zero_command_masks(state, cmd, ids != 3, ids != 4, ids == 1)
        self.assertEqual(zero.tolist(), [True, True, True, False, False, False])
        self.assertEqual(calm.tolist(), [True, True, False, False, False, False])
        valid = torch.ones(32, 6, dtype=torch.bool)
        valid[17:, 1] = False
        t = torch.arange(1, 33)[:, None] * .02
        rate = torch.tensor([.016, -.016, .02, .01, .01, .01], requires_grad=True)
        angle = yaw.detach() + t * rate
        pos = (p.detach()[None] + t[..., None] * .01).requires_grad_()
        predicted = pos.flatten(0, 1), yaw_rotation(angle)
        xy, psi = window_drift(state, predicted, calm, valid)
        expected = (t * rate).square() * (valid & calm)
        torch.testing.assert_close(psi.view_as(valid), expected, atol=1e-8, rtol=1e-4)
        self.assertFalse(xy.view_as(valid)[~(valid & calm)].any())
        (xy + psi).sum().backward()
        self.assertTrue((pos.grad[..., :2][valid & calm] > 0).all())
        self.assertFalse(pos.grad[~(valid & calm)].any())
        self.assertTrue((rate.grad[:2] * rate[:2] > 0).all())
        self.assertFalse(rate.grad[2:].any())
        self.assertIsNone(yaw.grad)
        self.assertIsNone(p.grad)
        identical = window_drift(state, state, calm, valid[:1])
        self.assertTrue(all(torch.equal(x, torch.zeros_like(x)) for x in identical))
        compiled = torch.compile(window_drift, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(state, predicted, calm, valid), (xy, psi))

    def test_zero_command_equivariance(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(19)
            tri = TriLatentUpdates.__new__(TriLatentUpdates)
            tri.mirror = Mirror(task_robot("g1", "box_carry"), {}, "cpu")
            pi = tri.policy = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10)
            # Small asymmetric networks with the actual policy's input and output conventions.
            for key in ("actor", "cmd_encoder", "hat_rel"):
                net = getattr(pi, key)
                setattr(pi, key, mlp(net[0].in_features, [16], net[-1].out_features))
            body = torch.zeros(1, 10, 93)
            body[..., 63] = -1.
            self.assertTrue(torch.equal(body, tri.mirror.carry_body(body)))
            cmd = torch.tensor([[0., 0., 0., 1., 0., 0., 0., .76, 0., 0.]])
            z = torch.randn(1, pi.latent_dims[-2])
            alpha = torch.zeros(1, 1)
            active = torch.ones(1, dtype=torch.bool)
            loss = tri.zero_command_symmetry_loss
            args = body, z, -z, cmd, alpha, active, active
            sym, dwell = loss(*args)
            self.assertGreater(min(sym.item(), dwell.item()), 1e-3)
            body99 = torch.cat((body, torch.randn(1, 10, 6)), -1)
            torch.testing.assert_close(loss(body99, -z, z, *args[3:]), (sym, dwell))
            for value in loss(*args[:5], ~active, ~active):
                self.assertEqual(value.item(), 0.)
            # An identity loss alone must reach the live command encoder.
            self.assertGreater(torch.autograd.grad(dwell, pi.cmd_encoder[-1].weight)[0].norm().item(), 0.)
            # Each one-row batch isolates the multiplier from the masked mean denominator.
            for mode, factor in ((3, 2.5), (5, 1.)):
                command = cmd.clone()
                command[:, 3:7] = 0.
                command[:, mode] = 1.
                def gradients(mult):
                    tri.args = NS(zero_cmd_empty_sym_mult=mult)
                    values = loss(body, z, -z, command, alpha, active, active)
                    return [torch.autograd.grad(value, pi.cmd_encoder[-1].weight, retain_graph=True)[0]
                            for value in values]
                for base, boosted in zip(gradients(1.), gradients(2.5)):
                    self.assertGreater(base.norm(), 0.)
                    torch.testing.assert_close(boosted, base * factor)
            del tri.args
            opt = torch.optim.SGD([dict(params=[pi.actor[-1].bias], lr=.12),
                                   dict(params=[pi.hat_rel[-1].bias], lr=.25),
                                   dict(params=[p for net in (pi.cmd_encoder, pi.cmd_ln, pi.actor, pi.hat_rel)
                                                for p in net.parameters() if p is not pi.actor[-1].bias
                                                and p is not pi.hat_rel[-1].bias], lr=.0005)])
            for _ in range(30):
                opt.zero_grad()
                sym, dwell = loss(*args)
                (sym + .5 * dwell).backward()
                opt.step()
            action = pi.command_encoded(body, z, cmd, alpha)
            rel = pi.student_relative_root(body, pi.encode_cmd(body, z * 0., cmd))
            self.assertLess((action - tri.mirror.joints(action)).norm().item(), 1e-3)
            self.assertLess((rel - pi.rel_root_identity6).norm().item(), 1e-3)
            cmd[:, 3:7] = torch.tensor([0., 0., 1., 0.])
            alpha.fill_(1.)
            z.requires_grad_()
            zm = (-z).detach().requires_grad_()
            compiled = torch.compile(loss, backend="eager", fullgraph=True)
            sym, dwell = compiled(body, z, zm, cmd, alpha, active, active)
            self.assertTrue(all(g.norm() > 0 for g in torch.autograd.grad(sym, (z, zm))))


class Integration(unittest.TestCase):
    def test_extension_only_changes_tracking(self):
        m = motion_fixture("cpu")
        m.recovery_complete = torch.tensor([False])
        m.stage_names = ("01", "02", "03", "04", "05_zero_stand")
        m.scenes[:, 1:4] = .1
        m.box_pos, m.box_rot = m.root_p.clone(), m.root_R
        task = NS(mdp=NS(motion=m), recovery_clips=m.is_recovery_stage, stages=m.clip_stage,
                  upright=CarryStudentTask.upright, box_bottom=CarryStudentTask.box_bottom)
        stats = UnifiedFiveTaskStats(task, torch.tensor([0, 0]))
        xyz = torch.zeros(2, 3)
        p = m.root_p[:2].clone()
        R = m.root_R[:2]
        box = p.clone()
        state = (p, R, xyz, xyz, xyz, xyz, box, R, xyz, xyz)
        stats.begin(state)
        self.assertEqual(stats.stand_length, 330)
        for t in range(330):
            frame = torch.full((2,), min(t, 298))
            cmd = m.commands.sample_cmd(frame, train=False)
            contacts = torch.full((2, 4), t < 299)
            if t == 299:
                box[1, 2] = 0.
            stats.add(state, contacts, cmd, frame)
        result = stats.summary(torch.zeros(2, dtype=torch.bool))
        for key in ("S2", "P", "T_A"):
            self.assertEqual(result["per_world"][key], [True, True])
        self.assertEqual(result["per_world"]["post_acquire_steps"], [297, 297])
        self.assertEqual(result["per_world"]["Y"], [True, False])
        self.assertEqual(result["stand_by_kind"]["D"]["failures"], {"unsafe": 1})


class Training(unittest.TestCase):
    def test_quiet_overrides_hold_and_replay(self):
        m = motion_fixture("cpu")
        state = CommandState.from_replay(torch.tensor([149]), torch.ones(1, 10), torch.tensor([[8, 1, 1, 13]]))
        for f in range(150, 165):
            cmd = m.commands.sample_cmd(torch.tensor([f]), state)
            self.assertFalse(cmd[:, :3].any())
            self.assertEqual(state.hold_left.item(), 0)
            if f == 150:
                first = cmd
            torch.testing.assert_close(cmd, first, atol=0., rtol=0.)
            self.assertAlmostEqual(cmd[0, 7].item(), .778, places=5)
        self.assertFalse(m.commands.sample_cmd(torch.tensor([150]), train=False, eval_hold=True)[:, :3].any())
        frame = torch.tensor([224, 225, 240, 254])
        s = torch.zeros(4, 84)
        s[2, 7], s[3, 12] = .04, .08
        self.assertEqual(static_dwell_mask(m, frame, s, cmd.expand(4, -1)).tolist(), [False, True, False, False])
        m.commands.zero_start = m.clip_start
        self.assertEqual(static_dwell_mask(m, torch.tensor([59, 60, 61, 62]), s, cmd.expand(4, -1)).tolist(),
                         [False, True, False, False])

    def test_height_distribution_and_hold_budget(self):
        torch.manual_seed(8)
        n = 4096
        f = torch.zeros(n, dtype=torch.long)
        p = torch.zeros(n, 3)
        p[:, 2] = .778
        scene = torch.ones(n, 10)
        contacts = torch.zeros(n, 4, dtype=torch.bool)
        state = (p,) * 7 + (torch.eye(3).expand(n, 3, 3),)
        _, target = stop_target(state, scene, contacts, f)
        self.assertTrue(((.70 <= target[:, 0]) & (target[:, 0] <= .785)).all())
        self.assertAlmostEqual((target[:, 0] == .778).float().mean().item(), .50, delta=.03)
        motion = NS(clip_end=f + 499, clip_stage=f, clip_id=f, scene=lambda _: scene)
        env = NS(f=f, motion=motion, ep_step=f, max_episode_steps=500, state=lambda: state)
        args = NS(online_zero_cmd_prob=1., online_zero_hold_steps=180, causal_ramp_aug_prob=0.)
        live = OnlineCommands(env, None, args)
        live.command(env, torch.zeros(n, 10), ~f.bool(), None, contacts)
        self.assertTrue(((live.trigger >= 249) & (live.trigger <= 320)).all())

    def test_gradients(self):
        for load in (False, True):
            speed = torch.tensor([0., .002, .02, .079, .08, .09, .099, .10, .11, .25, .5], requires_grad=True)
            zero = torch.zeros_like(speed)
            value = stop_stability(speed.square(), zero, zero[:, None], zero, zero + 1, zero.bool() | load)
            grad, = torch.autograd.grad(value.sum(), speed)
            self.assertTrue((value <= 0.).all() and (value.diff() < 0).all())
            self.assertTrue(torch.isfinite(grad).all() and (grad[1:] < 0.).all())
            self.assertEqual(grad[0].item(), 0.)
            if not load:
                empty = value
            else:
                self.assertGreater(value[-1], empty[-1])
                self.assertLess(value[2], empty[2])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_dwell_and_symmetry_graph(self):
        device = "cuda"
        tri = TriLatentUpdates.__new__(TriLatentUpdates)
        tri.mirror = Mirror(task_robot("g1", "box_carry"), {}, device)
        pi = tri.policy = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10).to(device)
        cmd = torch.tensor([[0., 0., 0., 1., 0., 0., 0., .76, 0., 0.],
                            [0., 0., 0., 0., 0., 1., 0., .76, 0., .1]], device=device)
        alpha = 1. - cmd[:, 3:4]
        body = torch.randn(2, 10, 93, device=device)
        depth = torch.randn(2, pi.latent_dims[-2], device=device)
        p = torch.zeros(2, 3, device=device)
        s = p, torch.eye(3, device=device).expand(2, -1, -1), p, p
        rate = torch.tensor([.016, -.016], device=device, requires_grad=True)
        t = torch.arange(1, 33, device=device)[:, None] * .02
        valid = t <= torch.tensor([.64, .22], device=device)
        active = valid[0]

        def run():
            zero, calm = zero_command_masks(s, cmd, active, active)
            xy, yaw = window_drift(s, (p.repeat(32, 1), yaw_rotation(rate * t)), calm, valid)
            costs = stop_stability(xy, rate.repeat(32).square(), xy[:, None], xy, xy + 1, alpha.bool().flatten().repeat(32),
                                   xy, yaw)
            sym, rel = tri.zero_command_symmetry_loss(body, depth, -depth, cmd, alpha, zero, calm)
            loss = sym + .5 * rel - torch.where(valid.flatten(), costs, 0.).mean()
            return (loss, *torch.autograd.grad(loss, (rate, pi.actor[-1].bias, pi.hat_rel[-1].bias)))

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                expected = tuple(value.detach() for value in run())
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = run()
        graph.replay()
        torch.testing.assert_close(outputs, expected)
        self.assertTrue((outputs[1] * rate > 0).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph(self):
        m = motion_fixture("cuda")
        f = torch.full((8,), 150, device="cuda")
        state = m.commands.new_state(len(f))
        speed = torch.full((8,), .01, device="cuda", requires_grad=True)
        def step():
            cmd = m.commands.sample_cmd(f, state)
            zero = torch.zeros_like(speed)
            value = stop_stability(speed.square(), zero, zero[:, None], zero, zero + 1, f > 0)
            return cmd, torch.autograd.grad(value.sum(), speed)[0]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cmd, grad = step()
        graph.replay()
        self.assertFalse(cmd[:, :3].any())
        self.assertTrue((grad < 0.).all())


if __name__ == "__main__":
    unittest.main()
