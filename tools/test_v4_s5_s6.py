"""CPU regressions for stratified replay, Stage 3 resets and the causal student value head."""

import contextlib
import copy
import io
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from blinkmimic.box_carry import task_robot
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.dr import XiLayout
from blinkmimic.mdp import MDP, inv_dim
from blinkmimic.networks import Critic, RunningNorm, mlp
from blinkmimic.optim import StatsTransaction, clean_rows, clean_state, masked_step, polyak_update_critic
from blinkmimic.rotations import so3_exp
from blinkmimic.table_geom import scene_tables
from blinkmimic.tri_training import prepare_critic
from tools import test_phase1_routeb, test_v4_s3_s4, test_v4_step0_s1
from tools.test_tri_latent import load_entrypoint_functions


def train(*names, **bindings):
    return load_entrypoint_functions("train", names, torch=torch, **bindings)


class NoScalarReads(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            raise AssertionError("unexpected device scalar read")
        return func(*args, **(kwargs or {}))


class StratifiedReplay(unittest.TestCase):
    def test_device_writes_wrap_and_fullgraph(self):
        b = ReplayBuffer(6, 3, "cpu", 2, 1, tri_latent=True, tri_variant="direct_body_p2",
                         with_student=True, with_commands=True, stratified_starts=True)
        b.use_device_ptr(device_size=True)
        addresses = b._start_s34_cdf.data_ptr(), b._start_tr_cdf.data_ptr()
        row = {k: torch.zeros_like(v[0]) for k, v in b.data.items()}
        row["stage_id"][1] = 3
        row["is_transition"][2] = True
        self.assertEqual((row["cmd_state"].shape, row["cmd_state"].dtype), ((3, 4), torch.int16))

        def sample():
            b.prepare_start_sampling(3)
            return b.stratified_start_indices(40, 3)

        compiled = torch.compile(sample, backend="eager", fullgraph=True)
        for steps, first, count in ((3, 0, 3), (5, 2, 4)):
            for _ in range(steps):
                b.add_device(row)
                b.advance_host()
            with NoScalarReads():
                sample()
            age, env = compiled()
            self.assertEqual((age.shape, env.shape), ((40,), (40,)))
            self.assertTrue(((age >= first) & (age < b.size)).all())
            self.assertTrue((env[:6] == 1).all() and (env[6:16] == 2).all())
            self.assertEqual((b._start_s34_count, b._start_tr_count), (count, count))
            self.assertEqual(addresses, (b._start_s34_cdf.data_ptr(), b._start_tr_cdf.data_ptr()))
        b.prepare_start_sampling(99)
        self.assertTrue((b.stratified_start_indices(7, 99)[0] == 5).all())

    def test_empty_strata_and_zero_quotas(self):
        b = ReplayBuffer(5, 2, "cpu", 1, 1, stratified_starts=True)
        b.size = b.ptr = 3
        b.data["stage_id"][3:] = 4
        b.data["is_transition"][3:] = True
        for s34, tr in ((False, False), (False, True), (True, False)):
            b.data["stage_id"][1, 0] = 4 if s34 else 0
            b.data["is_transition"][2, 1] = tr
            b.prepare_start_sampling(2)
            torch.manual_seed(45)
            uniform = b.start_indices(20, 2)
            torch.manual_seed(45)
            actual = b.stratified_start_indices(20, 2)
            for x, u, a, t in zip(actual, uniform, (1, 0), (2, 1)):
                expected = u.clone()
                if s34:
                    expected[:3] = a
                if tr:
                    expected[3:8] = t
                self.assertTrue(torch.equal(x, expected))
            torch.manual_seed(45)
            zero = b.stratified_start_indices(20, 2, stage34_frac=0., trans_frac=0.)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(zero, uniform)))

    def test_clip_bounded_windows(self):
        f = torch.arange(300)
        mode = (f >= 97).long() + (f >= 100).long() + (f >= 200).long()
        m = NS(num_frames=300, clip_id=f // 100, clip_start=f[::100], clip_end=f[99::100],
               commands=NS(mode_id=mode, zero_start=torch.tensor([100, 150, 202])))
        mask = train("build_transition_frame_mask")["build_transition_frame_mask"]
        expected = ((f >= 72) & (f < 100)) | ((f - 150).abs() <= 25) | ((f >= 200) & (f <= 227))
        self.assertTrue(torch.equal(mask(m), expected))
        self.assertEqual(mask(m, 0).nonzero().flatten().tolist(), [97, 150, 202])


class StudentReset(unittest.TestCase):
    def test_real_and_soft_failure_local_safety_and_domain(self):
        task, (state, scene, cmd, contacts, _, _) = test_v4_s3_s4.sample([0] * 5)
        f = torch.arange(5)
        state[0][1, 2] = .01  # physical failure
        state[0][2:, 2] = .35  # stop posture violation, physically upright
        strict = f == 0
        motion = NS(clip_id=f, clip_stage=f * 0 + 3, scene=lambda _: scene, root_R=state[1])
        task.recovery_clips = torch.zeros_like(strict)
        task.reward = lambda *a, **kw: f.float()
        task.track_cap = lambda _: None
        task.local_termination = lambda *a, soft, **kw: (f == 4).float() if soft else f == 4
        args = NS(stage3_phys_reset=True, student_track_term=True, student_keep_local_safety=True,
                  approach_tilt_mode="fixed", approach_tilt_margin=.25, contact_reward=0., stage3_dagger_weight=.1)
        score = NS(reward=lambda *a, **kw: (f.float(), {}), termination=lambda *a, **kw: strict,
                   soft_termination=lambda *a, **kw: strict.float())
        scope = train("_student_score", "_p2_real_score", "_causal_alternating_reward",
                      MDP=score, mdp=score, motion=motion, student_task=task, args=args,
                      cmd_domain_exit=lambda s, f, m, d, terms: d)
        inputs = state, f, None, None, cmd, contacts, torch.ones_like(strict), .5
        overrides = dict(stop_active=f == 2, vel_active=f == 3, ramp_active=f == 4)
        for specialize, enabled, safety, expected in (
                (True, True, True, [0, 1, 1, 1, 1]), (True, True, False, [0, 1, 0, 0, 0]),
                (True, False, True, [1] * 5), (False, True, True, [1] * 5)):
            args.stage3_phys_reset, args.student_keep_local_safety = enabled, safety
            _, done, track, domain, _ = scope["_p2_real_score"](*inputs, specialize, **overrides)
            _, soft, strict_soft = scope["_causal_alternating_reward"](*inputs, specialize, **overrides)
            self.assertEqual(done.tolist(), expected)
            torch.testing.assert_close(soft, torch.tensor(expected).float(), atol=.001, rtol=0.)
            for value in (track, domain, strict_soft):
                self.assertTrue(torch.equal(value, strict))


class Options(unittest.TestCase):
    def test_dr_layout(self):
        original = task_robot("g1", "box_carry", dr_profile="deploy_v1")
        new = train("apply_v4_train_dr")["apply_v4_train_dr"](original)
        expected = dict(friction_range=(.40, 1.25), box_mass_range=(.8, 3.8), box_friction_range=(.55, 1.30),
                        effort_scale_range=(.88, 1.), sensor_imu_tilt=.02, sensor_gyro_bias=.005,
                        sensor_obs_delay_prob=.10, sensor_drop_prob=.01, push_velocity=(.35, .35, .06, .25, .25, .25),
                        torso_force_n=22., box_force_n=6.)
        self.assertEqual(vars(new.dr), dict(vars(original.dr), **expected))
        self.assertEqual(original.dr.box_mass_range, (.8, 4.5))
        a, b = XiLayout(original, "cpu"), XiLayout(new, "cpu")
        self.assertEqual((a.dim, a.slices), (b.dim, b.slices))

    def test_defaults_merge_and_validation(self):
        resolve = test_v4_step0_s1.TrainingOptions.resolve
        defaults = dict(v4_stratified_starts=False, v4_stage34_start_frac=.15, v4_trans_start_frac=.25,
                        stage3_phys_reset=False, v4_train_dr=False, v4_causal_critic=False, v4_critic_warmup_iters=50)
        values = dict(zip(defaults, (True, .4, .6, True, True, True, 0)))
        argv = ["--" + k if v is True else f"--{k}={v}" for k, v in values.items()]
        resume = ["--resume=last.pt"]
        fresh = ["--task=box_carry", "--tri_variant=direct_body_p2", "--student_mode=alternating",
                 "--policy_mode=tri_latent", "--dr_profile=deploy_v1", *argv]
        for opts, prior, want in (([], None, defaults), (fresh, None, values), (resume, values, values),
                                  (resume + argv, defaults, values)):
            scope = resolve(opts, prior)
            args = scope["args"]
            self.assertEqual({k: getattr(args, k) for k in want}, want)
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (["--v4_stage34_start_frac=.8"], ["--v4_trans_start_frac=nan"],
                        ["--v4_stage34_start_frac=-.1"], ["--v4_stage34_start_frac=inf"],
                        ["--v4_trans_start_frac=1.1"], ["--v4_critic_warmup_iters=-1"],
                        ["--v4_train_dr"], ["--v4_causal_critic"]):
                with self.assertRaises(SystemExit):
                    resolve(bad)
            with self.assertRaises(SystemExit):
                resolve(resume, dict(values, v4_trans_start_frac=.7))
            validate = scope["validate_v4_context"]
            for args.dr_profile, alternating, obj in (("base", True, True), ("deploy_v1", False, True),
                                                       ("deploy_v1", True, False)):
                with self.assertRaises(SystemExit):
                    validate(args, alternating, obj)
            validate(args, True, True)


class LocalFeatures(unittest.TestCase):
    def test_geometry_se2_padding_fullgraph_and_gradients(self):
        mdp = MDP.__new__(MDP)
        mdp.num_j, mdp.xi_dim = 3, 6
        _, (state, scene, _, contacts, _, _) = test_v4_s3_s4.sample([2, 0, 3])
        scene[:, 4:] = torch.tensor([.3, -.1, .2, .5, .15, .45])
        state[2][:] = torch.randn(3, 3)
        state[8][:] = torch.randn(3, 3)
        state = tuple(x.requires_grad_() for x in state)
        f, xi = torch.arange(3), torch.randn(3, 6)
        motion = mdp.motion = NS(object_state=True, clip_id=f, clip_stage=torch.tensor([-1, 2, 6]),
                                 scene=lambda frame: scene[frame])
        motion.table_meta = scene_tables(scene)
        motion.table_meta.yaw.fill_(.4)
        flags = dict(stop_active=f == 0, ramp_active=f == 2)
        features = mdp.student_critic_features
        with NoScalarReads():
            x = features(state, f, xi, contacts, **flags)
        self.assertEqual(x.shape, (3, mdp.student_critic_dim))
        offset = inv_dim(3) + 6
        self.assertFalse(x[1, offset:offset + 33].any())
        torch.testing.assert_close(x[0, offset + 25:offset + 29], torch.tensor([1., 0., -.25, -.15]))
        torch.testing.assert_close(x[:, -8:-5], torch.diag(torch.tensor([1., 0., 1.])))
        torch.testing.assert_close(x[:, -5:], torch.eye(5)[[0, 2, 4]])
        compiled = torch.compile(features, fullgraph=True, backend="eager")
        torch.testing.assert_close(compiled(state, f, xi, contacts, **flags), x)
        grads = torch.autograd.grad(x.square().sum(), state)
        self.assertTrue(all(g.isfinite().all() for g in grads))
        yaw = so3_exp(torch.tensor([0., 0., .85]))
        shift = torch.tensor([2., -1., 0.])
        rotated = list(state)
        for i in (0, 6):
            rotated[i] = state[i] @ yaw.T + shift
            rotated[i + 1] = yaw @ state[i + 1]
            for k in (2, 3):
                rotated[i + k] = state[i + k] @ yaw.T
        scene[:, 4:] = (scene[:, 4:].view(3, 2, 3) @ yaw.T + shift).flatten(1)
        motion.table_meta = scene_tables(scene)
        motion.table_meta.yaw.fill_(1.25)
        torch.testing.assert_close(features(rotated, f, xi, contacts, **flags), x, atol=1e-6, rtol=1e-6)
        del motion.table_meta
        torch.testing.assert_close(features(rotated, f, xi, contacts, **flags), x, atol=1e-6, rtol=1e-6)
        mdp.motion = NS(object_state=False)
        y = features(state[:6], f, xi, contacts)
        self.assertEqual(y.shape, (3, mdp.student_critic_dim))
        self.assertEqual(y.shape[-1], offset + 12)
        self.assertFalse(y[:, -8:].any())


def causal_head(prev=2):
    return Critic(20, conditional=True, student_base_dim=8, student_in_dim=18, student_cmd_dim=10,
                  prev_action_dim=prev, student_hidden=(512, 256, 128), student_layernorm=True,
                  mask_unboxed_payload=True, presence_indices=(0,), unboxed_payload_slices=((1, 4),))


class ValueHead(unittest.TestCase):
    def test_default_bitwise_parity(self):
        # Independently construct the original two ELU networks and split normalizers.
        torch.manual_seed(9)
        legacy = nn.Module()
        legacy.a_prev_norm = RunningNorm(2)
        legacy.net, legacy.norm = mlp(22, [256, 128], 1), RunningNorm(20)
        legacy.student_net, legacy.student_norm = mlp(32, [256, 128], 1), RunningNorm(20)
        legacy.student_cmd_norm = RunningNorm(6)
        torch.manual_seed(9)
        current = Critic(20, conditional=True, prev_action_dim=2, student_in_dim=30, student_cmd_dim=10)
        self.assertEqual(legacy.state_dict().keys(), current.state_dict().keys())
        for k, v in legacy.state_dict().items():
            self.assertTrue(torch.equal(v, current.state_dict()[k]))
        x, prev, cmd = torch.randn(4, 20), torch.randn(4, 2), torch.randn(4, 10)
        branch = torch.tensor([True, False, True, False])
        a = legacy.a_prev_norm(prev)
        c = legacy.student_cmd_norm(torch.cat((cmd[:, :3], cmd[:, 7:]), 1))
        va = legacy.net(torch.cat((legacy.norm(x), a), 1))
        vb = legacy.student_net(torch.cat((legacy.student_norm(x), a, c[:, :3], cmd[:, 3:7], c[:, 3:]), 1))
        result = current(x, branch, torch.cat((x, cmd), 1), prev)
        self.assertTrue(torch.equal(result, torch.where(branch, vb[:, 0], va[:, 0])))

    def test_separate_layout_and_gradients(self):
        with self.assertRaises(ValueError):
            Critic(20, conditional=True, student_base_dim=8, student_in_dim=30, student_cmd_dim=10)
        value = causal_head()
        for i, width in zip((0, 3, 6), (512, 256, 128)):
            self.assertEqual(value.student_net[i].out_features, width)
            self.assertIsInstance(value.student_net[i + 1], nn.LayerNorm)
            self.assertIsInstance(value.student_net[i + 2], nn.SiLU)
        x, stu, prev = torch.randn(4, 20), torch.randn(4, 18), torch.randn(4, 2)
        x[:, 0] = stu[:, 0] = 0.
        value.update_student_norm(stu)
        self.assertFalse(value.features(x, prev)[:, 1:4].any())
        z = value.features(stu, prev, student=True)
        self.assertTrue(torch.equal(z[:, :8], value.student_norm(stu[:, :8])))
        self.assertTrue(torch.equal(z[:, 8:10], value.a_prev_norm(prev)))
        self.assertTrue(torch.equal(z[:, 13:17], stu[:, 11:15]))
        v = value(None, student_x=stu.requires_grad_(), a_prev=prev.requires_grad_())
        v.sum().backward()
        for x in (stu, prev, *value.student_net.parameters()):
            self.assertTrue(x.grad.isfinite().all() and x.grad.abs().sum() > 0)

    def test_partial_migration_and_anchor(self):
        old = Critic(20, conditional=True, student_in_dim=30, student_cmd_dim=10, prev_action_dim=2)
        old.student_cmd_norm.count.fill_(22)
        value = causal_head()
        initial = copy.deepcopy(value.state_dict())
        ck = dict(critic=old.state_dict(), args=dict(critic_mask_unboxed=True), critic_input_version=2)
        anchor = dict(critic_state=ck["critic"], critic_target_state=ck["critic"], opt_v={}, pi_live={})
        migrate = train("migrate_student_critic", prepare_critic=prepare_critic)["migrate_student_critic"]
        self.assertTrue(migrate(value, ck, anchor))
        self.assertEqual(anchor, dict(pi_live={}))
        for k, v in value.state_dict().items():
            expected = initial if k.startswith("student_") else ck["critic"]
            self.assertTrue(torch.equal(v, expected[k]))
        ck["critic"] = value.state_dict()
        self.assertFalse(migrate(value, ck, None))
        del ck["critic"]["student_cmd_norm.count"]
        self.assertTrue(migrate(value, ck, None))
        del ck["critic"]["norm.mean"]
        with self.assertRaises(ValueError):
            migrate(value, ck, None)

    def test_stage3_actor_bootstrap_and_critic_warmup(self):
        scope, _ = test_phase1_routeb.RouteB().fixture()
        args, replay = scope["args"], scope["buffer"]
        args.v4_causal_critic = args.v4_stratified_starts = True
        args.v4_stage34_start_frac, args.v4_trans_start_frac = .15, .25
        args.critic_target_tau, args.lam, args.fused_adam = .2, .95, False
        args.critic_minibatches = args.critic_epochs = 1
        args.student_reward = "command"
        replay.prepare_start_sampling = Mock()
        replay.stratified_start_indices = lambda b, h, **kw: replay.start_indices(b, h)
        replay.data["contact0"] = torch.ones(1, 2, 4, dtype=torch.bool)
        start, _ = replay.starts_at()
        start.update(stop_active=torch.ones(2, dtype=torch.bool), stop_remaining=torch.tensor([2, 0]),
                     stop_mode=torch.tensor([2, 2]), stop_cmd=start["cmd"][:, 7:])
        reward = scope["causal_alternating_reward"]
        scope["causal_alternating_reward"] = lambda *a, **kw: reward(*a)
        critic = causal_head(prev=29)
        target = copy.deepcopy(critic).requires_grad_(False)
        opt = torch.optim.Adam(critic.parameters(), lr=torch.tensor(.001))
        forbidden = Mock(side_effect=AssertionError("teacher critic called during specialization"))

        def local(state, frame, xi, contact, stop, vel, ramp):
            self.assertTrue(contact.isfinite().all())
            self.assertIsNone(vel)
            self.assertIsNone(ramp)
            return torch.cat((state[0], xi, contact, stop[:, None], frame[:, None]), 1)

        scope.update(critic=critic, critic_target=target, opt_v=opt, student_critic_input_c=local,
                     _critic_input=forbidden, critic_input_c=forbidden)
        metrics, rollout = scope["actor_update"]()
        self.assertTrue(all(m.isfinite() for m in metrics))
        contacts = rollout[12]
        self.assertEqual(contacts.shape, (3, 2, 4))
        self.assertTrue((contacts[0, 0] == 1).all() and (contacts[1:, 0] > 0).all())
        self.assertFalse(contacts[:, 1].any())
        contacts[:, 1] = float("nan")
        bindings = {k: scope[k] for k in ("args", "actor_update", "gate", "dev", "HZ", "ALTERNATING", "buffer",
                                           "critic", "critic_target", "opt_v", "student_critic_input_c",
                                           "critic_input_c", "reward_blend", "Hh")}
        update = train("critic_update", "_gae_targets", "_critic_loss", "critic_warmup_rollout",
                       "warmup_causal_critic", "sync_critic_target", **bindings, nn=nn, StatsTransaction=StatsTransaction,
                       clean_rows=clean_rows, clean_state=clean_state, masked_step=masked_step,
                       polyak_update_critic=polyak_update_critic, critic_target_tau_t=torch.tensor(.2), start_it=10)
        self.assertTrue(update["critic_update"](*rollout)[0].isfinite())
        self.assertEqual(target.student_norm.count, 3)
        initial = target.student_net[0].weight.clone()
        args.stage3_dagger_weight = 0.
        scope["motion"].goal = forbidden
        scope["tri"].student_step = lambda st, z, h, cmd, prev, *a: (st, prev, z, prev[:, :4].sigmoid())
        with contextlib.redirect_stdout(io.StringIO()) as log:
            update["warmup_causal_critic"](2)
        self.assertIn("v_loss start=", log.getvalue())
        self.assertEqual(replay.prepare_start_sampling.call_count, 2)
        self.assertEqual(target.student_norm.count, 9)
        torch.testing.assert_close(target.state_dict(), scope["critic"].state_dict(), rtol=0, atol=0)
        self.assertFalse(torch.equal(initial, target.student_net[0].weight))
        self.assertAlmostEqual(float(opt.param_groups[0]["lr"]), .0003)
        forbidden.assert_not_called()


if __name__ == "__main__":
    unittest.main()
