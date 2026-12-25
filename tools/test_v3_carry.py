"""Tensor and control contracts for P3 and P4, including cold starts and partial resets."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import unittest

import torch
from torch import nn

from blinkmimic import carry_events as ev
from blinkmimic.carry_task import CarryStudentTask
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.mdp import flatten_state
from blinkmimic.online_cmd import OnlineCommands, dagger_scale, stop_target, replay_command, supervision_allowed
from tools.migrate_v3 import upgrade
from blinkmimic.teacher_route_a import bounded_hinge_tangent_tail
from blinkmimic.tri_latent import depth_geometry_errors, balanced_geometry
from blinkmimic.tri_training import TriLatentUpdates, event_loss, mode_anchor_loss, natural_calibration
from blinkmimic.wrist_schedule import WristSchedule


def setup(stages, support):
    n = len(stages)
    stage, support = torch.tensor(stages), torch.tensor(support, dtype=torch.double)
    v = torch.zeros(n, 3, dtype=torch.double)
    r = torch.eye(3, dtype=v.dtype).repeat(n, 1, 1)
    scene = v.new_zeros(n, 10)
    scene[:, 0], scene[:, 1:4], scene[:, 9] = 1., .1, .39
    p, b = v.clone(), v.clone()
    p[:, 2], b[:, 2] = .76, support+.1
    s = p, r, v, v, v, v, b, r, v, v
    no = torch.zeros_like(stage, dtype=torch.bool)
    return ev.initial(stage, scene, support, no), s, scene, stage, no


class Carry(unittest.TestCase):
    def test_relative_thresholds_and_sticky_failure(self):
        e, s, x, stage, no = setup([0]*4, [0., .05, .40, .40])
        s[6][:, 2] = torch.tensor([.1, .08, .45, .4499], dtype=torch.double)
        e = ev.advance(e, s, x, stage, no, no)
        self.assertEqual(e.prelift_drop_failed.tolist(), [False, False, False, True])
        s[6][:, 2] = e.support0 + .151
        e = ev.advance(e, s, x, stage, ~no, no)
        self.assertFalse(e.held.any())
        e = ev.advance(e, s, x, stage, ~no, no)
        self.assertEqual(e.held.tolist(), [True, True, True, False])
        self.assertTrue(e.prelift_drop_failed[3])
        e = ev.advance(e, s, x, stage, no, ~no)
        self.assertTrue(e.held[0])
        fresh = ev.initial(stage, x, e.support0, no)
        new = ev.select(torch.tensor([True, False, False, True]), fresh, e)
        self.assertEqual(new.held.tolist(), [False, True, True, False])
        self.assertFalse(new.prelift_drop_failed.any())

    def test_grip_stop_and_replay(self):
        e, s, x, stage, no = setup([0, 1, 2, 3, 4, 4], [.1]*6)
        recovery = no.clone()
        recovery[5] = True
        e = ev.initial(stage, x, e.support0, recovery)
        self.assertEqual(e.held.tolist(), [False, True, True, False, True, False])
        contacts = torch.zeros(6, 4, dtype=torch.bool)
        contacts[:, 2] = True
        mode, _ = stop_target(s, x, contacts, stage, event=e)
        self.assertEqual(mode.tolist(), [0, 2, 2, 0, 2, 0])
        self.assertEqual(ev.hold_mask(x, stage, recovery, no, e).tolist(), [False, True, False, False, True, False])
        self.assertTrue(ev.hold_mask(x, stage, recovery, ~no, e)[2])
        cmd = torch.zeros(6, 10)
        cmd[:, 5] = 1.
        frame = torch.arange(6)
        motion = SimpleNamespace(clip_stage=stage, clip_id=frame)
        row = e.snapshot()
        command = replay_command(cmd, cmd, row, motion, frame, event=ev.CarryEventState.read(row))
        self.assertEqual(command[:, 3:7].argmax(1).tolist(), [1, 2, 3, 2, 2, 2])
        pred = torch.tensor([[.51, .01, .01, .47]]*6)
        for i in range(3):
            e = ev.imagined(e, s, x, stage, pred, cmd, ~no)
            self.assertEqual(e.loss_failed[1].item(), i == 2)
        self.assertFalse(row["event_loss_failed"].any())

    def test_intentional_place(self):
        e, s, x, stage, no = setup([2, 2, 2], [.4]*3)
        s[6][1, 0] = .4
        s[8][2, 2] = -.2
        for i in range(4):
            e = ev.advance(e, s, x, stage, no, ~no)
            self.assertEqual(e.release_confirmed[0].item(), i == 3)
        self.assertEqual(e.loss_failed.tolist(), [False, True, True])
        self.assertFalse(e.held[0])
        before = ev.advance(e, s, x, stage, ~no, no, active=no)
        torch.testing.assert_close(before, e)

    def test_soft_failure_one_floor(self):
        e, s, x, stage, no = setup([0, 1], [.03, .03])
        t = CarryStudentTask.__new__(CarryStudentTask)
        t.mdp = SimpleNamespace(cfg=SimpleNamespace(term_height=.4))
        t.v3_events = True
        mode = torch.full_like(stage, 2)
        cmd = x.clone().zero_()
        cmd[:, 5], cmd[:, 7], cmd[:, 9] = 1., .76, -.63
        failure = t.failure(s, x, mode, no, soft=True, stage=stage, event=e)
        self.assertLess(failure[0].item(), 1e-5)
        stop = t.stop_safety(s, x, cmd, soft=True)
        self.assertAlmostEqual(float(((1-stop)*(1-failure))[1]), .50, places=4)
        t.v3_events = False
        stop = t.stop_safety(s, x, cmd, soft=True)
        self.assertAlmostEqual(float(((1-stop)*(1-failure))[1]), .25, places=4)

    def test_hold_union_and_joint_risk(self):
        e, state, scene, stage, no = setup([0, 1, 1, 2, 4, 4], [.6]*6)
        stop = torch.tensor([False, False, True, True, False, False])
        recovery = no.clone()
        recovery[-1] = True
        t = CarryStudentTask.__new__(CarryStudentTask)
        t.feet = [0, 1]
        t.mdp = SimpleNamespace(cfg=SimpleNamespace(w_action_rate=0., w_joint_limit=0.))
        terms = {k: scene[:, 0]*0 for k in ("action_rate", "joint_limit", "body_style", "track", "box_track")}
        terms["body_v"] = scene.new_zeros((6, 2, 3))
        cmd = torch.zeros_like(scene)
        cmd[:, 5] = 1
        wrist = scene.new_tensor([[.2, .1, .1, .6]]).repeat(6, 1)
        def reward(event, weight):
            return t.reward(state, scene, cmd, scene[:, :4], terms, 0., wrist_joint=wrist,
                            stage=stage, recovery=recovery, stop_active=stop, event=event,
                            loaded05_detach_weight=weight)
        cost = reward(None, 0.) - reward(e, .5)
        expected = (.90*.4 + .5*.2)*.02
        torch.testing.assert_close(cost, scene.new_tensor([0., expected, expected, expected, expected, 0.]))

    def test_geometry_labels(self):
        box = torch.zeros(4, 25)
        box[:, 0], box[:, 1], box[:, 3], box[:, 17], box[:, 22] = 1., .6, -.66, .1, .7
        box[1, 1], box[2, 3] = 1., -.3
        pose = torch.full((4,), .76)
        visible = torch.tensor([True, True, True, False])
        table = ~visible
        y = torch.zeros(4, 14, requires_grad=True)
        error, valid = depth_geometry_errors(y, box, visible, table, pose, pose-.7, table, .01)
        self.assertEqual(valid[:, 6].tolist(), table.tolist())
        self.assertEqual(valid[:, 1].tolist(), visible.tolist())
        metric = balanced_geometry(error, valid, box, visible, pose)
        metric.sum().backward()
        self.assertTrue(y.grad.isfinite().all())
        self.assertTrue(torch.equal(y.grad[:, 13] < 0, visible))
        self.assertTrue(torch.equal(y.grad[:, 10] < 0, table))
        other, _ = depth_geometry_errors(y, box, visible, table, pose, pose-.7, ~table, .01)
        torch.testing.assert_close(other, error)
        self.assertLess(y.grad[3, 11], 0.)
        self.assertEqual(y.grad[3, 1], 0.)

    def test_z_up_and_legacy_sizes(self):
        box = torch.zeros(4, 25)
        box[:, 4:10] = torch.tensor([[1, 0, 0, 0, 0, 1], [1, 0, 0, 1, 0, 0],
                                     [0, 1, 0, 0, 1, 0], [1, 0, 0, .8, 0, .6]])
        box[:, 16:19] = torch.tensor([[.15, .08, .12], [.15, .12, .08],
                                      [.08, .15, .12], [.15, .12, .08]])
        z = torch.zeros(4)
        for dim in (10, 14):
            pred = torch.zeros(4, dim)
            pred[:, 6:9] = box[:, 16:19]
            if dim == 14:
                pred[:, 6:9] = torch.tensor([.15, .12, .08])
                pred[3, 8] = .6*.12 + .8*.08
            errors, _ = depth_geometry_errors(pred, box, z == 0, z > 0, z, z, z > 0, .01)
            torch.testing.assert_close(errors[:, 3], z)

        # A quarter turn negates the double-angle yaw. Only a square footprint allows it.
        box[1, 16:19] = torch.tensor([.12, .12, .08])
        for dim, expected in ((14, 0.), (10, 1.)):
            pred = torch.zeros(4, dim)
            pred[:, 4] = -1.
            errors, _ = depth_geometry_errors(pred, box, z == 0, z > 0, z, z, z > 0, .01)
            self.assertEqual(errors[1, 2].item(), expected)
            self.assertEqual(errors[0, 2].item(), 1.)

    def test_event_ramp_and_supervision(self):
        event, _, _, stage, no = setup([0, 2, 0, 2], [0.]*4)
        frame = torch.arange(4)
        cmd = torch.zeros(4, 10)
        cmd[:, 7] = torch.tensor([.42, .76, .76, .42])
        commands = SimpleNamespace(causal_velocity=True, mode_id=stage, sample_cmd=lambda f, train: cmd)
        motion = SimpleNamespace(clip_id=frame, clip_stage=stage, commands=commands)
        env = SimpleNamespace(motion=motion, f=frame, ep_step=frame*0)
        args = SimpleNamespace(online_zero_cmd_prob=0., online_zero_hold_steps=10, causal_ramp_supervise=True,
                               causal_ramp_aug_prob=1., v3_carry=True, seed=0)
        kin = Mock()
        p = torch.zeros(4, 2, 3)
        p[:, :, 2] = torch.tensor([-.725, -.625])
        kin.forward.return_value = p, torch.eye(3).repeat(4, 2, 1, 1)
        online = OnlineCommands(env, kin, args)
        pelvis, ankle = online.planner.sole_and_ankle_height(torch.zeros(4, 29), torch.eye(3).repeat(4, 1, 1))
        kin.forward.assert_called_once()
        torch.testing.assert_close(ankle, torch.full((4,), .085))
        pred = torch.zeros(4, 14)
        pred[:, [0, 10, 13]] = 4.
        pred[:, 1], pred[:, 3], pred[:, 9], pred[:, 11] = .6, -.42, .31, .65
        pred[:, 6:9] = torch.tensor([.15, .12, .08])
        pred[1, 13], pred[1, 6], pred[2, 1], pred[3, 11] = 0., 0., -.6, -.65
        online.measurement = pred, pelvis, ankle
        online.event = event
        previous = online.command(env, cmd, frame != 3, None, None)
        row = {}
        online.record(row)
        self.assertEqual(row["ramp_crouching"].tolist(), [True, True, False, False])
        self.assertAlmostEqual(row["ramp_roi"][1, 1].item(), .475)
        self.assertEqual(row["ramp_unaligned"].tolist(), [True, False, False, False])
        teacher, command = ~no, ~no
        online.mask_domains(teacher, command)
        self.assertTrue(teacher.all() and command.all())
        lag = row["ramp_unaligned"]
        ref = cmd.clone()
        ref[:, 7] = .76
        replay_command(ref, previous, row, motion, frame, event=event, measurement=online.measurement)
        self.assertTrue(supervision_allowed(row, True).all())

        # The same student is eligible again on the next frame, without a domain reset.
        unaligned = torch.stack((lag, row["ramp_unaligned"]))
        expected = torch.ones(2, 4)
        expected[0, 0] = 0.
        weights = dagger_scale(dict(row, ramp_unaligned=unaligned), motion, 1., ramp_aligned=True)
        torch.testing.assert_close(weights, expected)
        buf = ReplayBuffer(2, 4, "cpu", 3, 1, tri_latent=True, tri_variant="direct_body_p2",
                           with_commands=True, with_student=True, store_ramp_state=True, aligned_ramp=True,
                           sensor_fields={"ramp_unaligned": ((), torch.bool), "in_cmd_domain": ((), torch.bool)})
        buf.size = buf.T
        buf.data["is_student"][:] = frame != 3
        buf.data["in_teacher_domain"][:] = teacher
        buf.data["in_cmd_domain"][:] = command
        buf.data["ramp_active"][:] = row["ramp_active"]
        buf.data["ramp_unaligned"].copy_(unaligned)
        buf.prepare_command_sampling(hist=1)
        torch.testing.assert_close(buf._cmd_cumulative, expected.flatten().cumsum(0, dtype=torch.int32))

    def test_migration(self):
        old = torch.arange(10, dtype=torch.float)
        w = old[:, None].repeat(1, 128)
        key = "depth_box_head.2."
        moments = {i: dict(step=torch.tensor(2.), exp_avg=x+1, exp_avg_sq=x+2)
                   for i, x in enumerate((w, old), 46)}
        ck = dict(args=dict(wm_joint_contact_modes=True), wm={"dynamics_head.weight": torch.zeros(16*82, 8)},
                  decoders={key+"weight": w, key+"bias": old},
                  opt_wm=dict(param_groups=[dict(params=list(range(48)))], state=moments))
        other = deepcopy(ck)
        upgrade(ck)
        upgrade(other)
        d = ck["decoders"]
        order = [0, 1, 2, 3, 4, 5, 6, 8, 7, 9]
        for i, name, x in ((46, "weight", w), (47, "bias", old)):
            torch.testing.assert_close(d[key+name][:10], x[order])
            for k, offset in (("exp_avg", 1), ("exp_avg_sq", 2)):
                torch.testing.assert_close(moments[i][k][:10], x[order]+offset)
                self.assertFalse(moments[i][k][10:].any())
        new = d[key+"weight"][10:]
        self.assertTrue((new.norm(dim=1) > 0).all())
        torch.testing.assert_close(new, other["decoders"][key+"weight"][10:])
        torch.testing.assert_close(d[key+"bias"][10:], torch.tensor([-1.5, 0., 0., -1.5]))

    def test_fit_perception(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        torch.manual_seed(17)
        buf = ReplayBuffer(4, 2, "cpu", 3, 1, object_state=True, tri_latent=True, tri_variant="direct_body_p2")
        _, state, scene, _, _ = setup([0, 0], [0., 0.])
        state[6][:, 0] = .6
        buf.data["s1"][:] = flatten_state(state)
        buf.data["visible1"].fill_(True)
        buf.data["depth1"][:, :, 0, 0, 0] = torch.arange(8).view(4, 2)
        seen = set()
        def encode(images):
            seen.update(images[:, 0, 0, 0].tolist())
            return torch.ones(len(images), 64)
        head = nn.Sequential(nn.Linear(64, 128), nn.ELU(), nn.Linear(128, 14))
        ck = dict(args=dict(wm_joint_contact_modes=True),
                  decoders={"depth_box_head.2.weight": head[2].weight[:10].detach(),
                            "depth_box_head.2.bias": head[2].bias[:10].detach()})
        upgrade(ck)
        head[2].load_state_dict({k.split(".")[-1]: v for k, v in ck["decoders"].items()})
        tri = TriLatentUpdates.__new__(TriLatentUpdates)
        tri.args = SimpleNamespace(wm_batch=32)
        tri.motion = SimpleNamespace(scene=lambda f: scene.float()[0].expand(len(f), -1),
                                     place_clips=torch.tensor([False]), clip_id=torch.zeros(2, dtype=torch.long))
        tri.policy = SimpleNamespace(encode_depth=encode)
        tri.decoders = SimpleNamespace(depth_box_head=head)
        tri.depth_metrics, tri.command_nonfinite = torch.zeros(17), torch.tensor(0)
        opt = torch.optim.Adam(head.parameters(), lr=.001)
        def confidence():
            return head(torch.ones(1, 64))[0, 13].sigmoid().item()
        before = confidence()
        self.assertLess(before, .8)
        for size in (0, torch.tensor(0)):
            buf.size = size
            tri.fit_perception(buf, opt, steps=1)
            self.assertEqual(confidence(), before)
        seen.clear()
        buf.ptr, buf.size = 1, 2
        tri.fit_perception(buf, opt)
        self.assertEqual(seen, {6, 7, 0, 1})
        self.assertEqual(opt.state[head[2].weight]["step"].item(), 4)
        buf.use_device_ptr(device_size=True)
        for _ in range(29):
            tri.fit_perception(buf, opt)
        self.assertGreaterEqual(confidence(), .8)


class TrainingLoop(unittest.TestCase):
    """Run isolated control-flow blocks without importing the simulator CLI."""

    @classmethod
    def setUpClass(cls):
        cls.path = Path(__file__).resolve().parents[1]/"src/blinkmimic/train.py"
        cls.tree = ast.parse(cls.path.read_text())

    def block(self, match):
        node, = [n for n in ast.walk(self.tree) if match(n)]
        return compile(ast.Module([node], type_ignores=[]), str(self.path), "exec")

    def test_native_reward(self):
        select = self.block(lambda n: isinstance(n, ast.Assign) and
                            getattr(n.targets[0], "id", "") == "causal_alternating_reward")
        for v3, split, solid in ((True, False, False), (False, True, False),
                                 (False, False, True), (False, False, False)):
            native = Mock()
            scope = dict(torch=Mock(), _causal_alternating_reward=native, v3_enabled=v3,
                         args=SimpleNamespace(parent_split=split, solid_tables=solid))
            exec(select, scope)
            self.assertEqual(scope["causal_alternating_reward"] is native, v3 or split or solid)

    def test_box_scale_waits_for_new_rows(self):
        change = self.block(lambda n: isinstance(n, ast.If) and ast.unparse(n.test).startswith("gate_changed and"))
        collect = self.block(lambda n: isinstance(n, ast.If) and ast.unparse(n.test) == "box_scale_pending_steps > 0")
        update = Mock()
        scope = dict(gate_changed=True, gate=SimpleNamespace(stage=2), buffer=SimpleNamespace(T=10),
                     args=SimpleNamespace(freeze_box_weight=True, box_calibration={"stage": 1}),
                     box_scale_pending_steps=0, update_box_scale=update)
        exec(change, scope)
        for n, remaining in ((4, 6), (5, 1), (3, 0), (2, 0)):
            scope["n"] = n
            exec(collect, scope)
            self.assertEqual(scope["box_scale_pending_steps"], remaining)
            self.assertEqual(update.call_count, int(remaining == 0))
        scope["args"].box_calibration["stage"] = 2
        exec(change, scope)
        self.assertEqual(scope["box_scale_pending_steps"], 0)

    def test_mirror_reward_inputs(self):
        reward = self.block(lambda n: isinstance(n, ast.FunctionDef) and n.name == "_causal_alternating_reward")
        event, state, scene, stage, no = setup([1, 2], [0., 0.])
        f = torch.arange(2)
        motion = SimpleNamespace(scene=lambda frame: scene, clip_id=f, clip_stage=stage, is_recovery_stage=no)
        task = Mock()
        task.soft_scale.return_value = 2.
        scope = dict(reflected_mdp=SimpleNamespace(motion=motion), reflected_task=task, carry_events=ev,
                     args=SimpleNamespace(contact_reward=0., student_soft_reg_mode="ratio", student_wrist_pd_scale=1.),
                     MDP=Mock(), _student_score=Mock(return_value=(0., no)), student_pd_cost=lambda *xs: xs[-1].float())
        scope["MDP"].reward.return_value = (0., {})
        exec(reward, scope)
        r, _, _ = scope["_causal_alternating_reward"](state, f, None, None, scene, None, ~no, 0., True,
                                                      pd_source=state, mirrored=True, event=event)
        torch.testing.assert_close(r, torch.tensor([2., 0.]))
        task.soft_scale.assert_called_once_with(scene, scene)


class Joint16(unittest.TestCase):
    def test_pd_leak(self):
        u = torch.tensor([0., 2., 8.-1e-8, 8., 8.+1e-8, 10.], dtype=torch.double, requires_grad=True)
        phi = bounded_hinge_tangent_tail(u, 8., .05)
        torch.testing.assert_close(phi, u.new_tensor([0, .8, 1.76, 1.76, 1.76, 1.78]), atol=2e-9, rtol=0.)
        phi.sum().backward()
        torch.testing.assert_close(u.grad*5, u.new_tensor([0., .8, .8, .05, .05, .05]))

    def test_modal_and_event_gradients(self):
        h = torch.randn(16, 8, requires_grad=True)
        d = nn.Linear(8, 16*3)
        world = SimpleNamespace(dynamics_head=d, out_dim=3, robot_out_dim=2,
                                normalize_targets=lambda x: x, targets=lambda s, nxt: nxt)
        w = torch.ones(16)
        w[4] = 0
        boxed = torch.arange(16) > 0
        loss = mode_anchor_loss(world, h, None, torch.ones(16, 3), torch.arange(16), boxed, w)
        loss.backward()
        grads = d.bias.grad.view(16, 3)
        self.assertTrue(torch.equal(grads.abs().sum(1) > 0, w.bool()))
        self.assertEqual(grads[0, 2], 0.)
        h.grad = None
        head = nn.Linear(8, 3)
        event_loss(head, h, torch.ones(16, 3), w, False).backward()
        self.assertTrue(h.grad.abs().sum() > 0)
        self.assertTrue((h.grad[4] == 0).all())
        info = natural_calibration(torch.zeros(2, 3, 16), torch.tensor([[0, 0, 1], [1, 2, 3]]),
                                   torch.ones(2, 3))
        self.assertEqual(info["switch_frames"], 1)
        self.assertAlmostEqual(info["switch_brier"].item(), 15/16)

    def test_schedule(self):
        world = SimpleNamespace(wrist_geom_eta=torch.tensor(0.))
        sched = WristSchedule(world)
        for k, (p99, lost, eta) in enumerate(((1., 90, 0.), (2.1, 85, 0.), (1., 80, .1),
                                              (1., 70, .25), (1., 60, 1.))):
            sched.state["updates"] = 200*(k+1)-1
            sched.stats[:] = torch.tensor([200., 0., 200*p99, lost, 1000.])
            sched.step()
            self.assertAlmostEqual(world.wrist_geom_eta.item(), eta)
            sched = WristSchedule(world, saved=sched.snapshot())
        self.assertEqual(sched.state["rejected"], 1)
        for rates, index in (((0, 0, 0, 0), 3), ((37, 38, 38, 38), 3), ((900, 1200), 0)):
            sched = WristSchedule(world, window=1)
            for lost in rates:
                sched.stats[:] = torch.tensor([1., 0., 1., lost, 10000.])
                sched.step()
            self.assertEqual(sched.state["index"], index)
            self.assertAlmostEqual(sched.state["baseline_rate"], rates[0]/10000)


if __name__ == "__main__":
    unittest.main()
