"""P5/P6 cross-module contracts. CPU and MuJoCo, no training."""
from collections import Counter
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import mujoco as mj
import numpy as np
import torch

from blinkmimic.carry_reset import student_stage_bounds, _wrist_tangent_overlap
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.dr import DeploySensorBuffer, DomainRandCfg
from blinkmimic.carry_task import CarryStudentTask
from blinkmimic.cmd_gen import CommandLib
from blinkmimic.joint_replay import JointReplay, proposals, mode_counts, window_events
from blinkmimic.mdp import RewardCfg
from blinkmimic.motion import CONTROL_DT
from blinkmimic.networks import Critic, migrate_critic_v1_to_v2
from blinkmimic.online_cmd import moving_step, supervision_allowed, MOVING_FIELDS
from blinkmimic.parent_splits import partition
from blinkmimic.release_gate import cohort, score, hold_pass
from blinkmimic.rotations import causal_safe_yaw_step
from blinkmimic.tri_latent import TriLatentPolicy, command_alignment
from blinkmimic.tri_training import TriLatentUpdates
from blinkmimic.v3_control import critic_context
from deploy.config import LEGACY_MODEL, MODEL, EFFORT, config
from deploy.controller.g1_deploy_onnx import StateWatchdog
from deploy.controller.onnx_runner import OnnxRunner
from deploy.controller.safety import SafetySupervisor
from deploy.sim.scene_builder import build_scene, reset


class Rewards(unittest.TestCase):
    def test_caps_and_bounds(self):
        task = CarryStudentTask.__new__(CarryStudentTask)
        task.feet = [0, 1]
        cfg = RewardCfg(w_foot_pos=.5, w_box_ori=1.2, w_action_rate=-.05)
        task.mdp = NS(cfg=cfg)
        scene, cmd = torch.zeros(3, 10), torch.zeros(3, 10)
        scene[1:, 0] = cmd[1, 5] = cmd[0, 3] = cmd[2, 4] = 1
        old, new = task.reward_caps(scene, cmd)
        torch.testing.assert_close(new/CONTROL_DT, torch.tensor([3.4, 5.88, 4.88]))
        self.assertEqual(task.soft_scale(scene, cmd), 1.)
        cfg.student_soft_reg_mode = "ratio"
        torch.testing.assert_close(task.soft_scale(scene, cmd)/new, old.reciprocal())
        a, b = student_stage_bounds(torch.ones(5), True)
        torch.testing.assert_close(a, torch.tensor([.16, .34, .22, .12, .08]))
        torch.testing.assert_close(b, torch.tensor([.24, .44, .30, .16, .10]))

    def test_causal_velocity(self):
        m = NS(num_frames=6, clip_id=torch.arange(2).repeat_interleave(3), clip_len=torch.tensor([3, 3]),
               clip_start=torch.tensor([0, 3]), clip_end=torch.tensor([2, 5]),
               root_p=torch.zeros(6, 3), root_R=torch.eye(3).repeat(6, 1, 1),
               root_v=torch.full((6, 3), float("nan")), root_w=torch.full((6, 3), float("nan")))
        m.root_p[:, 0] = torch.tensor([0., .02, .04, 50., 50., 50.])
        m.root_p[:, 2] = torch.tensor([.7, .8, .7, .6, .6, .6])
        m.box_z_rel = m.root_p[:, 2:3] - .8
        m.clip_stage, m.is_recovery_stage = torch.tensor([1, 4]), torch.tensor([False, False])
        def library():
            return CommandLib(m, torch.zeros(6), cmd_dim=10, causal_velocity=True)
        lib = library()
        v = lib.smooth_vel
        torch.testing.assert_close(v[:, 0], torch.tensor([1., 1., 1., 0., 0., 0.]))
        self.assertEqual(lib.sample_cmd(torch.tensor([0]), train=False)[0, 0], 1.)
        height = torch.tensor([.7, .74, .724, .6, .6, .6])
        torch.testing.assert_close(lib.causal[:, 3], height)
        torch.testing.assert_close(lib.causal[:, 5], height-.8)
        m.root_p[2, 0] = .06
        self.assertAlmostEqual(library().smooth_vel[2, 0].item(), 1.4, places=5)
        m.root_p[2:] += 100
        self.assertTrue(torch.equal(lib.causal[:2], library().causal[:2]))
        m.root_p[4:, 0] += 1.
        self.assertFalse(library().smooth_vel[3:].any())
        m.is_recovery_stage[1] = True
        self.assertGreater(library().smooth_vel[3, 0], 0.)
        m.root_p[4:, 0] -= 1.
        self.assertFalse(library().smooth_vel[3:].any())
        m.clip_len = torch.tensor([1, 5])
        m.clip_id[1:] = 1
        m.clip_start[1], m.clip_end[0] = 1, 0
        self.assertFalse(library().smooth_vel[0].any())

    def test_relative_root_gradients(self):
        torch.manual_seed(19)
        pi = TriLatentPolicy(variant="direct_body_p2", with_commands=True, predict_rel_root=True,
                             cmd_dim=10, detach_rel_latent=False)
        body = torch.randn(2, 10, pi.body_dim)
        image = torch.rand(2, 1, 18, 32)
        cmd, priv = torch.zeros(2, 10), torch.randn(2, pi.priv_norm.mean.numel())
        cmd[:, 4] = 1.
        priv[:, pi.presence_index] = 1.
        with torch.no_grad():
            pi.hat_rel[-1].weight.normal_(std=.1)
            # Isolate the path through the predicted relative root.
            pi.actor[0].weight[:, -pi.latent_dims[-1]:].zero_()
            z = pi.encode_depth(image)
            target = pi.actor_from_priv(body, z, pi.encode_priv(priv))
        param = pi.cmd_encoder[-1].weight
        def grad(loss):
            return torch.autograd.grad(loss, param)[0]
        direct = pi.command_encoded(body, z, cmd)
        expected = grad((direct-target).square().mean())
        self.assertGreater(expected.abs().sum(), 0.)
        dual = pi.act_dual(body, z, priv, cmd, torch.ones(2, dtype=torch.bool))
        aligned = command_alignment(pi, pi, body, image, cmd, priv, 1., shared_depth=True)[3]
        for actual in (grad((dual-target).square().mean()), grad(aligned.mean())):
            torch.testing.assert_close(actual, expected, atol=1e-15, rtol=1e-4)
        tri = TriLatentUpdates.__new__(TriLatentUpdates)
        tri.args, tri.policy, tri.teacher, tri.command_scale = NS(), pi, pi, 1.
        tri.decoders = NS(cmd_aux_head=torch.nn.Linear(pi.latent_dims[-1], 14))
        valid = torch.ones(2, dtype=torch.bool)
        rel = tri._command_supervision(body, image, cmd, priv, torch.zeros(2, 25), valid,
                                       torch.zeros(2, 4), valid)[-1]
        rel.backward()
        self.assertIsNone(param.grad)
        self.assertGreater(pi.hat_rel[-1].weight.grad.abs().sum(), 0.)
        pi.detach_rel_latent = True
        self.assertFalse(grad(pi.command_encoded(body, z, cmd).sum()).any())

    def test_only_moving(self):
        f = {k: torch.zeros((4, s) if isinstance(s, int) else (4, *s), dtype=d) for k, (s, d) in MOVING_FIELDS.items()}
        f["moving_selected"][:] = f["moving_hold"][:] = True
        f["moving_left"][:] = 1
        f["moving_velocity"][:] = .8
        f.update(stop_active=torch.tensor([False, True, False, False]),
                 ramp_active=torch.tensor([False, False, True, False]))
        cmd = torch.ones(4, 10)
        cmd[[1, 3], :3] = 0
        out = moving_step(cmd, f, NS(_noise_std=torch.ones(3), _quant_step=torch.ones(3)))
        self.assertEqual(f["moving_override"].tolist(), [True, False, False, False])
        self.assertEqual(supervision_allowed(f, True).tolist(), [False, False, True, True])
        self.assertTrue(torch.equal(out[1:], cmd[1:]))
        self.assertTrue(torch.all(out[0, :3] == .8))

    def test_moving_segments(self):
        torch.manual_seed(71)
        n = 1024
        f = {k: torch.zeros((n, s) if s else (n,), dtype=d) for k, (s, d) in MOVING_FIELDS.items()}
        cmd = torch.zeros(n, 10)
        cmd[:, 0] = .65
        lib = NS(_noise_std=torch.zeros(3), _quant_step=torch.tensor([.05, .05, .08]))
        active = torch.ones(n, dtype=torch.bool)
        out = moving_step(cmd, f, lib, active, active, active.long(), prob=1.)
        hold = f["moving_hold"]
        self.assertTrue(.70 < hold.float().mean() < .80)
        self.assertTrue(((f["moving_left"][hold] >= 19) & (f["moving_left"][hold] <= 59)).all())
        self.assertGreater(out[:, 0].std(), .14)
        self.assertGreater(out[:, 1].std(), .07)
        self.assertGreater(out[:, 2].std(), .12)
        self.assertTrue((out[:, :3].abs() <= torch.tensor([.8, .5, 1.])).all())
        for _ in range(19):
            nxt = moving_step(cmd, f, lib)
            self.assertTrue(torch.equal(out[hold], nxt[hold]))
        f["moving_left"].zero_()
        self.assertFalse(torch.equal(out[hold], moving_step(cmd, f, lib)[hold]))
        f["moving_override"].fill_(True)
        cmd[0, 0] = 0.
        self.assertIs(moving_step(cmd, f, lib, paired=True), cmd)
        self.assertFalse(f["moving_override"][0])

    def test_ctx_bootstrap(self):
        start = dict(yaw_u=torch.tensor([[1., 0.]]), stand_active=torch.tensor([False]),
                     stand_xy=torch.ones(1, 2), stand_turn=torch.zeros(1), stop_active=torch.tensor([True]),
                     stop_remaining=torch.tensor([2]))
        cmd = torch.zeros(3, 1, 10)
        cmd[..., 3] = 1
        ctx = critic_context(start, cmd, torch.ones(3, 1, 1), torch.zeros(3, 1, dtype=torch.bool),
                             torch.zeros(1, 2), torch.tensor([[[.05, 0.]], [[.1, 0.]]]),
                             torch.eye(3).expand(2, 1, 3, 3), 2)
        torch.testing.assert_close(ctx[:, 0, 1], torch.tensor([1., .5, 0.]))
        torch.testing.assert_close(ctx[:, 0, 6], torch.tensor([0., .5, 2/3]))
        self.assertTrue(ctx[:, 0, [0, 5]].bool().all())

    def test_critic_and_adam(self):
        for prev in (0, 29):
            def critic(n, p):
                return Critic(1279, conditional=True, student_in_dim=1289+n, student_cmd_dim=10,
                              student_ctx_dim=n, prev_action_dim=p)
            old, new = critic(0, prev), critic(8, 29)
            opt = torch.optim.Adam(old.parameters(), amsgrad=True)
            for p in old.parameters():
                p.grad = torch.ones_like(p)
            opt.step()
            state = opt.state_dict()
            new.load_state_dict(migrate_critic_v1_to_v2(old.state_dict(), new, opt_state=state))
            migrated = torch.optim.Adam(new.parameters(), amsgrad=True)
            migrated.load_state_dict(state)
            weight = new.student_net[0].weight
            self.assertEqual(weight.shape[1], 1326)
            for v in (weight, *(migrated.state[weight][k] for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"))):
                self.assertEqual(v.shape, weight.shape)
                self.assertFalse(v[:, -8:].count_nonzero())
            x, ctx, a = torch.randn(4, 1289), torch.randn(4, 8), torch.randn(4, 29)
            y = torch.cat((x, ctx), -1)
            torch.testing.assert_close(new.features(y, a, student=True)[:, -8:], ctx, atol=0, rtol=0)
            torch.testing.assert_close(new(None, student_x=y, a_prev=a), old(None, student_x=x, a_prev=a))


class Replay(unittest.TestCase):
    def test_teacher_depth_history(self):
        # Compare every possible start, including rows whose sensor history
        # precedes the oldest live transition, against full sensor snapshots.
        with torch.random.fork_rng(devices=[]):
            for device_ptr in (False, True):
                self._check_teacher_depth_history(device_ptr)

    def _check_teacher_depth_history(self, device_ptr):
        torch.manual_seed(123)
        n, capacity = 4, 7
        cfg = DomainRandCfg(depth_delay_max_steps=3, depth_hold_prob=.35)
        sensors = DeploySensorBuffer(cfg, n, 99, "cpu", paired_depth=True)

        def make_buffer(compact):
            state = sensors.export_state(paired=True, include_depth_history=not compact)
            fields = {k: (v.shape[1:], torch.float16 if v.ndim > 1 else v.dtype) for k, v in state.items()}
            b = ReplayBuffer(capacity, n, "cpu", 29, 1, tri_latent=True, tri_variant="direct_body_p2",
                             mirror_depth=True, store_policy_depth=True, sensor_fields=fields,
                             teacher_depth_history=sensors.ring.shape[1] if compact else 0)
            if device_ptr:
                b.use_device_ptr(device_size=True)
            return b

        full, compact = make_buffer(False), make_buffer(True)
        self.assertFalse({"depth_ring", "mirror_ring", "held_depth"} & compact.data.keys())
        tr = {k: torch.zeros_like(v[0]) for k, v in full.data.items()}
        for t in range(3 * capacity + 2):
            tr["ep_step"] = t % torch.tensor([100, 5, 2, 1])
            tr["depth"], tr["mirror_depth"] = torch.randn(2, n, 1, 18, 32)
            tr["policy_depth"], tr["policy_mirror_depth"] = sensors.depth_step(
                tr["depth"], tr["ep_step"] == 0, tr["mirror_depth"])
            for b in (full, compact):
                row = dict(tr, **sensors.export_state(paired=True, include_depth_history=b is full))
                if device_ptr:
                    b.add_device(row)
                    b.advance_host()
                else:
                    b.add(row)
            ages = torch.arange(full.size).repeat_interleave(n)
            envs = torch.arange(n).repeat(full.size)
            for with_depth in (True, False):
                ref = full.starts_at(ages, envs, 5, with_depth)
                got = compact.starts_at(ages, envs, 5, with_depth)
                torch.testing.assert_close(got, ref, atol=0, rtol=0)

    def test_strata(self):
        n = 20
        raw = torch.tensor([*range(16), 0, 4, 8, 12])
        contacts = (raw[:, None] & torch.tensor([8, 4, 2, 1])) > 0
        data = dict(cut=torch.zeros(1, n, dtype=torch.bool), ep_step=torch.zeros(1, n),
                    f=torch.arange(n)[None], contact=contacts[None])
        m = NS(scene=lambda f: (f < 16)[:, None])
        modes, events = window_events(NS(data=data, _row=lambda age: age), m, torch.zeros(n, dtype=torch.long),
                                      torch.arange(n), 1, twenty=True)
        self.assertEqual(modes.flatten().tolist(), list(range(20)))
        counts = mode_counts(modes, 20)
        counts[0] *= 8
        events[4, 3] = 1.
        a, b, q = proposals(counts, events, "support")
        loss = torch.arange(n).float().square()
        torch.testing.assert_close(((.5/n+.25*a+.25*b)*loss/(n*q)).sum(), loss.mean())

    def test_filter_before_dedup(self):
        replay = JointReplay(8, 2)
        replay.classes = 20
        for order in ([0, 1]*4, [1, 0]*4):
            replay.last = (torch.tensor([[0, -1], [19, 12]]), torch.zeros(2, 8),
                           torch.tensor(order), torch.ones(8), torch.tensor(order), torch.zeros(8, dtype=torch.long))
            d = replay.diagnostics(1)
            self.assertEqual(d["unique_modes"], [int(i in (0, 12, 19)) for i in range(20)])
            self.assertEqual(d["mode_ess"][19], 4)


class Physics(unittest.TestCase):
    def test_wrist_overlap(self):
        # The second wrist geom wins on the left, the first on the right.
        p = torch.tensor([[[[.16, .10, 0.], [.12, .09, 0.]],
                           [[-.12, 0., 0.], [-.16, .10, 0.]]]])
        rot = torch.eye(3).expand(1, 2, 2, 3, 3)
        gaps = torch.tensor([[.04, 0., 0., .04]])
        overlap = _wrist_tangent_overlap(p, rot, torch.full((2, 2, 3), .02),
                                          torch.zeros(1, 3), torch.eye(3)[None],
                                          torch.full((1, 3), .1), gaps)
        torch.testing.assert_close(overlap, torch.tensor([[.03, .04]]))

    def test_slab_distance(self):
        scene = torch.zeros(3, 10)
        scene[:, 6] = .75
        p = torch.tensor([[[0., 0., .4]], [[0., 0., .76]], [[0., 0., .755]]], requires_grad=True)
        loss = CarryStudentTask.slab_penalty(p, scene, torch.ones(3, dtype=torch.bool))
        self.assertTrue(loss[0] == 0 < loss[1] < loss[2])
        loss.sum().backward()
        self.assertLess(p.grad[2, 0, 2], 0.)

    def test_slab_contact(self):
        for solid in (False, True):
            m = build_scene(solid_tables=solid)
            d = mj.MjData(m)
            reset(m, d)
            mj.mj_forward(m, d)
            wrist = m.body("left_wrist_yaw_link").id
            g = np.flatnonzero((m.geom_bodyid == wrist) & (m.geom_contype == 2))[0]
            d.mocap_pos[0] = d.geom_xpos[g] - [0., 0., .015]
            mj.mj_forward(m, d)
            table = m.geom("pickup_table_geom").id
            force = np.zeros(6)
            total = 0.
            for i, c in enumerate(d.contact):
                if table in c.geom and g in c.geom:
                    mj.mj_contactForce(m, d, i, force)
                    total += force[0]
            self.assertEqual(total > 0, solid)

    def test_heading(self):
        prev = torch.tensor([[1., 0.]])
        r = torch.diag(torch.tensor([-1., 1., -1.]))[None]
        _, u = causal_safe_yaw_step(r, prev, recover=True)
        torch.testing.assert_close(u, prev)
        r = torch.diag(torch.tensor([-1., -1., 1.]))[None]
        _, u = causal_safe_yaw_step(r, prev, recover=True)
        self.assertTrue(0 < abs(u[0, 1]) < .101)


class Deployment(unittest.TestCase):
    def test_raw_and_commit(self):
        with self.assertRaises(ValueError):
            OnnxRunner(LEGACY_MODEL)
        runner = OnnxRunner(MODEL)
        feed = dict(body_history=np.ones_like(runner.history), alpha_d=np.array([[.7]]))
        runner.inputs = Mock(return_value=feed)
        safety = SafetySupervisor(config()["safety"])
        for finite, peak in [(False, np.inf), (True, 20.01), (True, 1.)]:
            runner.evaluate = Mock(return_value=(np.ones((1, 29)), np.zeros((1, 256)),
                                                np.array([[finite]]), np.array([[peak]])))
            _, *outputs = runner.candidate(None, None, None)
            self.assertFalse(runner.history.any() or runner.previous.any())
            if safety.outputs(*outputs) is None:
                self.assertEqual(peak, 1.)
                runner.commit()
        self.assertTrue(runner.history.all() and runner.previous.all())

    def test_watchdog(self):
        guard = StateWatchdog(.1)
        s = NS(time=.2, reset_id=0, sequence=1, depth=NS(timestamp=.2))
        self.assertTrue(guard.observe(0., s))
        for t, seq in ((.2, 2), (.3, 1), (.1, 3)):
            s.time, s.sequence = t, seq
            self.assertFalse(guard.observe(.08, s))
        self.assertEqual(guard.fault(.11), "state heartbeat")
        s.time = s.sequence = 0
        s.reset_id = 1
        self.assertTrue(guard.observe(.12, s))
        self.assertIsNone(s.depth)

    def test_torque(self):
        sup = SafetySupervisor(config()["safety"])
        s = NS(q=np.zeros(29), qd=np.zeros(29))
        cmd = NS(q_des=EFFORT*1.26, kp=1., kd=1., dq_des=0., tau_ff=0.)
        for _ in range(4):
            self.assertIsNone(sup.demand(s, cmd))
        self.assertEqual(sup.demand(s, cmd), "requested torque")
        self.assertTrue((sup.saturated == 5).all())

    def test_hold_clip_layout(self):
        import csv
        from pathlib import Path
        from blinkmimic.box_carry import parse_has_box
        from tools.eval_v3_stability import loaded_clip

        root = Path("box_carry_three_stage_v2/augmented_zero_stand_v2")
        with (root/"manifest.csv").open() as stream:
            clips = [row for row in csv.DictReader(stream) if row["stage"].startswith("05")]
        self.assertEqual(len(clips), 32)
        for row in clips:
            self.assertEqual(loaded_clip(root/row["clip_npz"]), parse_has_box(row), row["clip_npz"])

    def test_manifest(self):
        args = NS(motion_dir="box_carry_three_stage_v2/augmented_zero_stand_v2",
                  parent_split="scripts/parent_folds_v3.json")
        for args.fold in range(4):
            split, args.split_digest = partition(args.motion_dir, args.parent_split, args.fold)
            groups, holds = cohort(args)
            self.assertEqual(Counter(split.values())["val"], len(groups))
            self.assertEqual(len(holds), groups_count := sum(g.endswith("05") for g in groups.values()))
            self.assertGreater(groups_count, 2)
            if not args.fold:
                self.assertEqual(Counter(split.values()), {"train": 820, "val": 122, "test": 120})

    def test_fail_closed(self):
        groups = {str(i): k for i, k in enumerate(("01", "02", "03", "04", "empty05", "loaded05"))}
        rows = {k: [True]*6 for k in ("P", "T_B", "S2", "C_S2")}
        rows.update({k: [0]*6 for k in ("unsafe", "nonfinite", "max_cmd_comp_drop_m", "max_dual_streak",
                                       "vx_rmse", "vy_rmse", "wz_rmse")})
        r = dict(eval_split="val", eval_branch="student", solid_tables=True, eval_clutter=True, weights="deployed",
                 nonfinite_failed=0, eval_disturbance_audit=dict(clips=list(groups), common_seed=0, seed=0),
                 unified_tasks=dict(complete=[True]*6, per_world=rows))
        self.assertTrue(score(r, groups)["physics_pass"])
        rows["max_cmd_comp_drop_m"][1] = .041
        self.assertFalse(score(r, groups)["physics_pass"])
        r["eval_split"] = "test"
        with self.assertRaises(ValueError):
            score(r, groups)
        holds = ["A_03", "B_10"]
        cases = [dict(hz=hz, case=k, duration=180., pass_hold=True, projection=False, fault=None,
                      peak_m=.05, net_deg=-5, ds=.99, max_cmd_comp_drop_m=.04, max_dual_streak=2)
                 for k in [*holds, "forward", "fast", "reverse", "lateral", "turn"] for hz in (200, 500)]
        self.assertTrue(hold_pass(cases, holds))
        self.assertFalse(hold_pass(cases[:-1], holds))
        cases[-1]["projection"] = True
        self.assertFalse(hold_pass(cases, holds))


if __name__ == "__main__":
    unittest.main()
