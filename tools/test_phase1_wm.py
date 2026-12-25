"""CPU-only Stage 1A regressions. Real checkpoint tests load read-only CPU tensors."""

import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from blinkmimic.box_carry import BOX_FEATURE_DIM, DEFAULT_MOTIONS, task_robot
from blinkmimic.carry_task import CarryStudentTask, UnifiedFiveTaskStats
from blinkmimic.causal_planner import causal_velocity_mode
from blinkmimic.cmd_gen import CommandMode
from blinkmimic.dr import XiLayout
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import flatten_state
from blinkmimic.mirror import Mirror
from blinkmimic.motion import CONTROL_DT
from blinkmimic.networks import Critic, WorldModel, joint_wrist_loss
from blinkmimic.rotations import quat_to_mat, safe_yaw_mat, so3_exp, yaw_mat
from blinkmimic.tri_latent import GOAL_DIM, P2_VARIANT, ReconstructionHeads, TriLatentPolicy, tri_world_kwargs
from blinkmimic.tri_training import TriLatentUpdates, checkpoint_xi_slices, load_shadow_teacher, load_warm_start_teacher

if __package__:
    from .test_tri_latent import load_entrypoint_functions
else:
    from test_tri_latent import load_entrypoint_functions

ROOT = Path(__file__).resolve().parents[1]
LABELS = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])


def pitch(degrees):
    return so3_exp(torch.tensor([0., math.radians(degrees), 0.]))


class Heading(unittest.TestCase):
    def test_heading(self):
        yaw = torch.linspace(-math.pi, math.pi, 47)
        upright = so3_exp(F.pad(yaw[:, None], (2, 0)))
        for degrees in (-70, -30, 0, 30, 70):
            R = upright @ pitch(degrees)
            torch.testing.assert_close(safe_yaw_mat(R), yaw_mat(R), atol=1e-6, rtol=0)
        for degrees in range(80, 101):
            for sign in (-1, 1):
                actual = safe_yaw_mat(upright @ pitch(sign * degrees))
                torch.testing.assert_close(actual, upright, atol=1e-6, rtol=0)

    def test_recording(self):
        path = DEFAULT_MOTIONS.with_name("augmented_zero_stand_v2") / "03_lower_place/train"
        with np.load(path / "carry_box_20-25-30_404_5870903_000_03_000.npz") as data:
            R = quat_to_mat(torch.from_numpy(data["base_quat_w"]))

        def peak(Y):
            d = torch.atan2(Y[:, 1, 0], Y[:, 0, 0]).diff()
            return torch.atan2(d.sin(), d.cos()).abs().max().item()

        raw, safe = peak(yaw_mat(R)), peak(safe_yaw_mat(R))
        print(f"03_lower_place peak |dyaw| (rad)  raw={raw:.6f}  safe={safe:.6f}")
        self.assertGreater(raw, 1.7)
        self.assertLess(safe, .2)

    def test_lower_place(self):
        frames = torch.arange(11)
        root = torch.zeros(11, 3)
        root[:, 2] = .65
        root[:, 0] = frames * CONTROL_DT
        box = root + torch.tensor([.5, 0., -.55])
        scene = torch.tensor([[1., .1, .1, .1, 0., 0., 0., 0., 0., 0.]])
        motion = SimpleNamespace(root_p=root, root_R=pitch(89).repeat(11, 1, 1), scenes=scene,
                                 box_pos=box, box_rot=torch.eye(3).repeat(11, 1, 1),
                                 clip_id=frames * 0, clip_start=frames[:1], clip_end=frames[-1:],
                                 commands=SimpleNamespace(mode_id=frames * 0 + 3),
                                 recovery_complete=torch.tensor([False]))
        task = object.__new__(CarryStudentTask)
        task.mdp = SimpleNamespace(motion=motion)
        task.stages, task.recovery_clips = torch.tensor([2]), torch.tensor([False])
        score = UnifiedFiveTaskStats(task, frames[:1])
        v = torch.zeros(1, 3)
        for t in frames[1:]:
            state = (root[t:t+1], pitch(91)[None], v, v, v, v, box[t:t+1], torch.eye(3)[None], v, v)
            score.add(state, torch.zeros(1, 4, dtype=torch.bool), torch.zeros(1, 10), (t-1).view(1))
        result = score.scores()
        self.assertLess(result["box_pos_p95_m"].item(), .05)
        self.assertTrue(result["T_B"].item())
        motion.root_R[:] = pitch(91)
        velocity, _ = causal_velocity_mode(motion, frames[1:])
        torch.testing.assert_close(velocity[:, 0], torch.ones(10))


class WristTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
        cls.layout, cls.kin = XiLayout(cls.robot, "cpu"), Kinematics(cls.robot, "cpu")

    def setUp(self):
        torch.manual_seed(317)
        p = torch.zeros(4, 3)
        p[:, 2] = .76
        R = torch.eye(3).repeat(4, 1, 1)
        q = torch.tensor(self.robot.default_joint_pos_list()).repeat(4, 1)
        v = torch.zeros_like(p)
        self.state = (p, R, v, v, q, torch.zeros_like(q), p + torch.tensor([.25, 0., 0.]), pitch(0).repeat(4, 1, 1), v, v)
        self.scene = torch.zeros(4, 10)
        self.scene[:, 0], self.scene[:, 1:4] = 1., .12
        self.action, self.previous = torch.randn_like(q), torch.randn_like(q)
        self.xi = self.layout.center.repeat(4, 1)

    def model(self, joint, args=None, weights=None, *, wrist_modes=False):
        args = args or dict(wm_hidden="32,32", wm_structured=True, tri_variant=P2_VARIANT)
        options = tri_world_kwargs(args["tri_variant"], self.kin, wm_weights=weights)
        options["joint_wrist_contact"] = joint
        if wrist_modes:
            options["wrist_contact_modes"] = True
        return WorldModel(29, self.layout.dim, use_prev_action=True, hidden=tuple(map(int, args["wm_hidden"].split(","))),
                          object_state=True, structured=args["wm_structured"], **options)

    def test_wrist_modes_all_increments(self):
        model = self.model(True, wrist_modes=True)
        head = model.wrist_dynamics_head
        self.assertEqual(head.weight.shape, (4 * 82, 32))
        self.scene[-1, 0] = 0.
        inputs = self.state, self.action, self.previous, self.layout.normalize(self.xi), self.scene
        # The zero foot head predicts zero increments. Use distinct per-mode
        # residuals and a nonuniform distribution to test the entire 82D vector.
        modes = torch.randn(4, 82) * .03
        probs = torch.tensor([.1, .2, .3, .4])
        with torch.no_grad():
            model.wrist_head[-1].bias.copy_(probs.log())
            head.bias.copy_(modes.flatten())
        state, contacts = model.step_carry(*inputs)
        expected = model.integrate(self.state, self.scene[:, :1] * (probs @ modes), self.scene)
        torch.testing.assert_close(state, expected)
        torch.testing.assert_close(model.step_c(*inputs), (state, contacts[:, :2]))
        latent = torch.zeros(4, 64)
        torch.testing.assert_close(model.step_latent(*inputs, latent)[:2], (state, contacts))
        torch.testing.assert_close(torch.compile(model.step_carry, backend="eager", fullgraph=True)(*inputs),
                                   (state, contacts))
        # Only a physics loss, no wrist supervision or hold reward.
        (state[4].sum() + state[8].sum()).backward()
        grads = head.bias.grad.view(4, 82)
        self.assertTrue((grads[:, :70].abs().sum(1) > 0).all())
        self.assertTrue((grads[:, 70:].abs().sum(1) > 0).all())
        self.assertGreater(model.wrist_head[-1].bias.grad.abs().sum(), 0.)
        restored = self.model(True, weights=model.state_dict())
        restored.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(restored.step_carry(*inputs), (state, contacts))

    @unittest.skipIf(os.getenv("BLINKMIMIC_SKIP_PROTECTED") == "1", "protected production checkpoints excluded")
    @torch.no_grad()
    def test_wrist_modes_teacher_warm_start(self):
        path = Path(os.environ.get("BLINKMIMIC_TEST_LOGS", ROOT / "logs")) / "direct_body_p2_deploy_s0/last.pt"
        source = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
        cfg = source["args"]
        pi = TriLatentPolicy(cfg["hist"], P2_VARIANT)
        heads = ReconstructionHeads(cfg["hist"], P2_VARIANT)
        dim = source["critic"]["norm.mean"].numel()
        value, failure = Critic(dim), Critic(dim)
        rng = torch.get_rng_state()
        base = self.model(True, cfg)
        after = torch.get_rng_state()
        torch.set_rng_state(rng)
        candidate = self.model(True, cfg, wrist_modes=True)
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        for model in (base, candidate):
            load_warm_start_teacher(source, pi, heads, model, value, failure,
                                    checkpoint_xi_slices(source), self.layout.slices)
        inputs = self.state, self.action, self.previous, self.layout.normalize(self.xi), self.scene
        torch.testing.assert_close(candidate.step_carry(*inputs), base.step_carry(*inputs), rtol=0, atol=0)
        self.assertFalse(any(k.startswith("wrist_dynamics_head.") for k in source["wm"]))

    @torch.no_grad()
    def check_lift(self, old, new, tol):
        weights = old.state_dict()
        lifted = WorldModel.lift_independent_wrist_head_state(weights, new)
        self.assertIsNot(weights, lifted)
        self.assertIs(lifted, WorldModel.lift_independent_wrist_head_state(lifted, new))
        new.load_state_dict(lifted, strict=True)
        args = self.state, self.action, self.previous, self.layout.normalize(self.xi), self.scene
        s0, l0 = old.step_carry(*args)
        s1, l1 = new.step_carry(*args)
        for a, b in zip(s0, s1):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(l0.shape, (4, 4))
        self.assertEqual(l1.shape, (4, 6))
        c0, j0 = old.contact_probabilities(l0)
        self.assertIsNone(j0)
        c1, j1 = new.contact_probabilities(l1)
        L, R = c0[:, 2:].unbind(-1)
        expected = torch.stack(((1-L)*(1-R), (1-L)*R, L*(1-R), L*R), -1)
        self.assertTrue(torch.equal(c1[:, 2], j1[:, 2] + j1[:, 3]))
        self.assertTrue(torch.equal(c1[:, 3], j1[:, 1] + j1[:, 3]))
        prob_error = max((expected-j1).abs().max().item(), (c0-c1).abs().max().item())
        loss_error = 0.
        for label in LABELS:
            y = label.expand(4, 2)
            bce = F.binary_cross_entropy_with_logits(l0[:, 2:], y.float(), reduction="none").sum(-1)
            ce = joint_wrist_loss(l1[:, 2:], y).squeeze(-1)
            loss_error = max(loss_error, (ce-bce).abs().max().item())
        print(f"lift max |delta|  probability={prob_error:.3g}  loss={loss_error:.3g}")
        self.assertLess(prob_error, tol)
        self.assertLess(loss_error, tol)

    def test_lift(self):
        old, new = self.model(False), self.model(True)
        self.assertTrue((old.wrist_head[-1].bias == -3).all())
        self.assertEqual(new.wrist_head[-1].bias.tolist(), [0., -3., -3., -6.])
        self.assertFalse(new.wrist_head[-1].weight.any())
        torch.nn.init.normal_(old.wrist_head[-1].weight, std=.08)
        torch.nn.init.normal_(old.wrist_head[-1].bias)
        self.check_lift(old, new, 1e-6)

    def test_loaders_and_optimizer(self):
        old = self.model(False)
        torch.nn.init.normal_(old.wrist_head[-1].weight, std=.02)
        teacher = TriLatentPolicy(10, P2_VARIANT)
        heads = ReconstructionHeads(10, P2_VARIANT)
        value = Critic(3 + self.layout.dim + BOX_FEATURE_DIM + GOAL_DIM)
        source = dict(args=dict(task="box_carry", tri_variant=P2_VARIANT), pi=teacher.state_dict(),
                      decoders=heads.state_dict(), wm=old.state_dict(), critic=value.state_dict(),
                      fail_head=value.state_dict())
        warm, shadow = self.model(True), self.model(True)
        load_warm_start_teacher(source, teacher, heads, warm, value, value, self.layout.slices, self.layout.slices)
        load_shadow_teacher(source, TriLatentPolicy(10, P2_VARIANT, with_commands=True), teacher,
                            ReconstructionHeads(10, P2_VARIANT, with_commands=True), shadow, value, value)
        expected = WorldModel.lift_independent_wrist_head_state(source["wm"], warm)
        for model in (warm, shadow):
            torch.testing.assert_close(model.state_dict(), expected)
        self.assertEqual(source["wm"]["wrist_head.3.weight"].shape[0], 2)
        opt = torch.optim.Adam(warm.parameters())
        other = [torch.optim.Adam([torch.nn.Parameter(torch.ones(1))]) for _ in range(3)]
        for optimizer in other:
            optimizer.param_groups[0]["params"][0].grad = torch.ones(1)
            optimizer.step()
        saved = {k: o.state_dict() for k, o in zip(("opt_pi", "opt_v", "opt_fail"), other)}
        other = [torch.optim.Adam([torch.nn.Parameter(torch.ones(1))]) for _ in range(3)]
        restore = load_entrypoint_functions(
            "train", ("load_opt_states",), torch=torch, optimizers=[opt, *other], opt_wm=opt, opt_pi=other[0],
            opt_v=other[1], opt_fail=other[2], TRI=True, WITH_COMMANDS=False, ALTERNATING=False,
            MODEL_B_ALTERNATING=False)["load_opt_states"]
        restore(saved, reset_wm=True)
        self.assertFalse(opt.state)
        self.assertTrue(all(o.state for o in other))

    def test_deploy_gate(self):
        from blinkmimic import deploy_gate as dg

        old, new = self.model(False), self.model(True)
        config = dict(dr_profile="deploy_v1", tri_variant=P2_VARIANT, wm_hidden="32,32", wm_structured=True)
        source = dict(wm=old.state_dict(), pi=TriLatentPolicy(10, P2_VARIANT).state_dict(),
                      args=config, iteration=8000, xi_slices={k: [v.start, v.stop] for k,v in self.layout.slices.items()})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "teacher.pt"
            torch.save(source, path)
            args = SimpleNamespace(**config, teacher_ckpt=str(path), expected_student_sha256=None,
                                   expected_teacher_sha256=None, migrate_deploy_gate_teacher=None)
            floor = torch.full((70,), .001)
            ref = dg.resolve_teacher_wm_ref(args, None, self.robot, self.layout, new, floor, fresh_teacher=source)
            student = dict(source, teacher_wm_ref=ref, wm=new.state_dict())
            restored = dg.resolve_teacher_wm_ref(args, student, self.robot, self.layout, new, floor)
        self.assertEqual(restored["wm_tensor_sha256"], dg.wm_tensor_sha256(old.state_dict()))
        # Event Brier scores must use the actual joint mass even with identical marginals.
        target = LABELS[[0, 3, 0]].bool()[:, None]
        scores = dg._wrist_scores(torch.full((3, 1, 2), .5), torch.full((3, 1, 4), .5),
                                  target, dg.DEPLOY_GATE_V1_CFG, [], [])
        for event in ("establish", "release"):
            self.assertEqual(scores[event]["tea_pos_pred_mean"], .25)
            self.assertEqual(scores[event]["stu_pos_pred_mean"], .5)

    @unittest.skipIf(os.getenv("BLINKMIMIC_SKIP_PROTECTED") == "1", "protected production checkpoints excluded")
    def test_checkpoints(self):
        logs = Path(os.environ.get("BLINKMIMIC_TEST_LOGS", ROOT / "logs"))
        for name in ("alternating_p2_deploy_s0", "alternating_p2_deploy_b1b2_s0"):
            with self.subTest(name=name):
                ck = torch.load(logs / name / "last.pt", map_location="cpu", mmap=True, weights_only=False)
                old = self.model(False, ck["args"], ck["wm"])
                old.load_state_dict(ck["wm"], strict=True)
                print(name, "strict legacy load OK")
                if name == "alternating_p2_deploy_s0":
                    self.check_lift(old, self.model(True, ck["args"], ck["wm"]), 1e-5)
                del ck, old

    def test_correlated_reward(self):
        task = object.__new__(CarryStudentTask)
        task.mdp = SimpleNamespace(cfg=SimpleNamespace(w_action_rate=0., w_joint_limit=0.))
        task.feet = task.palms = task.arms = [0, 1]
        state = list(self.state)
        state[7] = so3_exp(torch.tensor([math.pi/2, 0., 0.])).repeat(4, 1, 1)
        z = torch.zeros(4)
        terms = dict(body_v=torch.zeros(4, 2, 3), body_p=torch.zeros(4, 2, 3), body_style=z,
                     action_rate=z, joint_limit=z, track=z, box_track=z)
        cmd = torch.zeros(4, 10)
        cmd[:, 3 + CommandMode.CARRY_MOVE] = 1
        logits = torch.tensor([[0., 0., 0., -torch.inf, -torch.inf, 0.]]).repeat(4, 1)
        contacts, joint = self.model(True).contact_probabilities(logits)
        self.assertTrue((contacts == .5).all())
        args = state, self.scene, cmd, contacts, terms, 0.
        for dist, mass in ((None, .25), (joint, .5)):
            hold = task.reward(*args, wrist_joint=dist)
            penalty = hold - task.reward(*args, wrist_joint=dist, stage=z+4, loaded05_detach_weight=1.)
            for value in (hold, penalty):
                torch.testing.assert_close(value / CONTROL_DT, z + mass)
        # Exercise both imagination reward wrappers with a differentiable correlated distribution.
        f = torch.arange(4)
        task.recovery_clips = torch.zeros_like(f, dtype=torch.bool)
        task.track_cap = lambda _: z + 1
        motion = SimpleNamespace(clip_id=f, clip_stage=f*0+4, scene=lambda _: self.scene, root_R=state[1])
        config = SimpleNamespace(contact_reward=0., approach_tilt_mode="fixed", approach_tilt_margin=.25)
        mdp = SimpleNamespace(reward=lambda *args, **kw: (z, terms))
        score = load_entrypoint_functions(
            "train", ("_student_score", "_causal_alternating_reward"), torch=torch, MDP=mdp,
            mdp=mdp, args=config, motion=motion, student_task=task)["_causal_alternating_reward"]
        reward, _, _ = score(state, f, self.action, self.previous, cmd, contacts, f.bool(), None, True,
                             wrist_joint=joint.requires_grad_())
        torch.testing.assert_close(reward / CONTROL_DT, z+.5)
        self.assertTrue((torch.autograd.grad(reward.sum(), joint)[0][:, 3] > 0).all())
        # Stable placement uses p00 independently of the marginal probabilities.
        cmd[:, 5], cmd[:, 6] = 0., 1.
        state[6][:, 2] = .12
        self.scene[:, 7:9] = state[6][:, :2]
        release = task.reward(*args, blend=1., track_cap=z+1, wrist_joint=joint)
        anti = torch.tensor([0., .5, .5, 0.]).expand_as(joint)
        held = task.reward(*args, blend=1., track_cap=z+1, wrist_joint=anti)
        self.assertTrue((release > held).all())

    def updates(self, mode="uniform", mirror=False):
        self.xi[:, self.layout.slices["action_lag"]] = torch.tensor([[4.], [0.], [2.], [2.]])
        world = self.model(True)
        torch.nn.init.normal_(world.dynamics_head.weight, std=.03)
        torch.nn.init.normal_(world.wrist_head[-1].weight, std=.03)
        args = SimpleNamespace(wm_lag_mode="layer2_structural", wm_window=1, wm_batch=4, depth_chunk=4,
                               wrist_sampling=mode, student_mode="alternating", tri_actor_input="residual")
        motion = SimpleNamespace(clip_id=torch.zeros(2, dtype=torch.long), stages=["02_carry_move"],
                                 scenes=self.scene[:1], scene=lambda f: self.scene[:len(f)])
        policy = TriLatentPolicy(10, P2_VARIANT, with_commands=True).requires_grad_(False)
        heads = ReconstructionHeads(10, P2_VARIANT, with_commands=True)
        with patch("torch.compile", side_effect=lambda fn: fn):
            tri = TriLatentUpdates(policy, world, heads, None, None, motion, self.layout.normalize, args,
                                   command_scale=torch.ones(29), xi_layout=self.layout)
        if mirror:
            tri.mirror = Mirror(self.robot, self.layout.slices, "cpu", self.layout.link_bodies)
        return tri

    def replay(self, actions, previous, *, fixed=False):
        """Two consecutive rows support real per-side replay labels, including onset and release."""
        indices = torch.arange(4)
        flat = flatten_state(self.state)[:, None]
        mask = torch.ones(4, 1, dtype=torch.bool)
        contact = F.pad(LABELS.bool(), (2, 0))
        images = torch.zeros(4, 1, 18, 32)
        data = dict(cut=torch.zeros(2, 4, dtype=torch.bool), ep_step=torch.ones(2, 4, dtype=torch.long),
                    contact=torch.stack((contact.flip(0), contact)), f=torch.zeros(2, 4, dtype=torch.long))

        def window(env):
            # Keep action leaves accessible for the Jacobian probes, including no-grad sampling.
            a, ap = (actions, previous) if fixed else (actions[env], previous[env])
            return dict(age=torch.ones_like(env), env=env, f=torch.zeros_like(env[:, None]), mask=mask,
                        s=flat[env], s1=flat[env], xi=self.xi[env, None], contact=contact[env, None],
                        a=a, a_prev=ap, depth0=images, depth1=images[:, None], is_student=mask, in_teacher_domain=mask)

        return SimpleNamespace(data=data, _row=lambda ages: ages,
                               window_indices=lambda n, *args: (torch.ones(n, dtype=torch.long), torch.arange(n) % 4),
                               windows_at=lambda age, env, *args, **kw: window(indices if fixed else env),
                               sample_windows=lambda *args, **kw: window(indices))

    def fit(self, tri, buffer, lr):
        def error(pred, *_):
            err = pred[5].square().mean((1, 2))
            return err.mean(), err
        opt = torch.optim.SGD(tri.world_params, lr=lr)
        return tri.fit(buffer, error, opt, tri.world_params, None)[0]

    def test_structural_paths(self):
        tri = self.updates()
        xi_n = self.layout.normalize(self.xi)
        depth = torch.zeros(4, tri.world.visual_dim)

        def run(a, ap):
            inputs = (a[:, None].clone().requires_grad_(), ap[:, None].clone().requires_grad_())
            results = []
            # Observe the actual raw step reached by fit, the extra replay window and imagination.
            step = tri.world.step_carry

            def observe(*args):
                state, logits = step(*args)
                values = torch.cat([s.flatten(1) for s in (*state, logits)], -1)
                grads = torch.autograd.grad(values.sum(), inputs, retain_graph=True)
                results.append((values.detach(), *(g[:, 0].detach() for g in grads)))
                return state, logits

            with patch.object(tri.world, "step_carry", observe), patch.object(tri, "world_contact_step", observe):
                self.fit(tri, self.replay(*inputs, fixed=True), 0.)
                _, returned, _, (contacts, joint) = tri._causal_transition(
                    self.state, inputs[0][:, 0], inputs[1][:, 0], xi_n, self.scene, depth)
                self.assertTrue(torch.equal(returned, a))
                self.assertTrue(torch.equal(contacts[:, 2], joint[:, 2]+joint[:, 3]))
            self.assertEqual(len(results), 3)
            return results

        base = run(self.action, self.previous)
        da = run(self.action + .37, self.previous)
        dap = run(self.action, self.previous - .37)
        for path, (logits, ga, gap), x, y in zip(("fit", "replay", "imagine"), base, da, dap):
            with self.subTest(path=path):
                for delta, grad, blocked in ((x[0]-logits, ga, 0), (y[0]-logits, gap, 1)):
                    self.assertEqual(delta[blocked].abs().max().item(), 0.)
                    self.assertEqual(grad[blocked].abs().max().item(), 0.)
                    self.assertTrue((delta[2:].norm(dim=-1) > 0).all())
                    self.assertTrue((grad[2:].norm(dim=-1) > 0).all())

    def test_mirrored_replay(self):
        for mode in ("uniform", "balanced"):
            with self.subTest(mode=mode):
                tri = self.updates(mode, mirror=True)
                buffer = self.replay(self.action[:, None], self.previous[:, None])
                weight = tri.world.wrist_head[-1].weight
                before = weight.detach().clone()
                with patch("blinkmimic.tri_training.joint_wrist_loss", wraps=joint_wrist_loss) as main, \
                     patch("blinkmimic.wrist_replay.joint_wrist_loss", wraps=joint_wrist_loss) as extra:
                    total = self.fit(tri, buffer, .01)
                self.assertTrue(total.isfinite())
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in tri.world_params))
                self.assertFalse(torch.equal(weight, before))
                _, _, _, pool, picks = tri.wrist.last_draw
                for call, labels in ((main, LABELS), (extra, LABELS[pool[picks]])):
                    logits, target = call.call_args.args
                    expected = labels.clone()
                    expected[1::2] = expected[1::2].flip(-1)
                    self.assertTrue(torch.equal(target[:, 0], expected))
                    mirrored = joint_wrist_loss(logits[..., [0, 2, 1, 3]], target.flip(-1))
                    torch.testing.assert_close(joint_wrist_loss(logits, target), mirrored, atol=1e-6, rtol=0)

    def test_compiled_transition(self):
        tri = self.updates()
        args = self.state, self.action, self.previous, self.layout.normalize(self.xi), self.scene, torch.zeros(4, 64)
        compiled = torch.compile(tri._causal_transition, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(*args), tri._causal_transition(*args))


if __name__ == "__main__":
    unittest.main(verbosity=2)
