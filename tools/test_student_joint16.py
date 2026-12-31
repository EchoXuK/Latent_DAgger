"""CPU regression tests for distilling a full P2 teacher into a command policy."""
import argparse
import ast
import contextlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from blinkmimic import deploy_gate as dg, teacher_route_a as route_a
from blinkmimic.box_carry import task_robot
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.dr import XiLayout
from blinkmimic.joint_replay import JointReplay
from blinkmimic.kinematics import Kinematics
from blinkmimic.networks import Critic, WorldModel
from blinkmimic.optim import adam_state_with_added_params
from blinkmimic.tri_latent import P2_VARIANT, ReconstructionHeads, TriLatentPolicy, tri_world_kwargs
from blinkmimic.tri_training import (
    TriLatentUpdates, carry_state, frozen_command_modules, inherit_p2_world, load_shadow_teacher, wm8_batch_stats,
)
if __package__:
    from .test_phase1_routeb import cli
    from .test_tri_latent import check_p2_stage3_compile_gradients, load_entrypoint_functions, preset_flags
else:
    from test_phase1_routeb import cli
    from test_tri_latent import check_p2_stage3_compile_gradients, load_entrypoint_functions, preset_flags

ROOT = Path(__file__).resolve().parents[1]


def student_args(*extra):
    flags = subprocess.check_output(["bash", "-c", 'source scripts/presets.sh; echo "${PRESET[alternating_p2_deploy]}"'],
                                    text=True, cwd=ROOT)
    return cli(shlex.split(flags) + list(extra))


class StudentWorld(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
        cls.layout = XiLayout(cls.robot, "cpu")
        cls.kin = Kinematics(cls.robot, "cpu")

    def world(self, weights=None, **opts):
        cfg = tri_world_kwargs(P2_VARIANT, self.kin, wm_weights=weights)
        return WorldModel(29, self.layout.dim, use_prev_action=True, hidden=(32, 32),
                          object_state=True, structured=True, **(cfg | opts))

    def source(self, **opts):
        return dict(args=dict(tri_variant=P2_VARIANT, wm_hidden="32,32", wm_structured=True),
                    wm=self.world(**opts).state_dict())

    def test_inherit_heads(self):
        for opts in ({}, dict(legacy_wrist_geometry=True), dict(joint_wrist_contact=True),
                     dict(wrist_contact_modes=True), dict(joint_contact_modes=True)):
            with self.subTest(**opts):
                source = self.source(**opts)
                a = SimpleNamespace(wm_hidden="512", wm_structured=False)
                inherit_p2_world(a, source)
                model = self.world(source["wm"])
                model.load_state_dict(source["wm"], strict=True)
                self.assertEqual((a.wm_hidden, a.wm_structured), ("32,32", True))
                self.assertEqual(a.wm_joint_contact_modes, model.joint_contact_modes)
                self.assertEqual(a.wm_joint_wrist_contact, model.joint_wrist_contact)
                self.assertEqual(a.wm_wrist_contact_modes, model.wrist_dynamics_head is not None)
                self.assertEqual(a.wm_legacy_wrist_geometry, model.legacy_wrist_geometry)

    def test_resume_legacy_head_without_repeated_migration(self):
        migrate = load_entrypoint_functions("train", ["migrate_wrist_layernorm"],
                          adam_state_with_added_params=adam_state_with_added_params)["migrate_wrist_layernorm"]
        old = self.world(legacy_wrist_geometry=True)
        adam = torch.optim.Adam(old.parameters())
        old.wrist_head[-1].weight.sum().backward()
        adam.step()
        for legacy in (True, False):
            ck = dict(wm=old.state_dict(), opt_wm=adam.state_dict())
            target = self.world(legacy_wrist_geometry=legacy)
            opt = torch.optim.Adam(target.parameters())
            for _ in range(2):
                migrate(target, opt, ck, muon=False)
            target.load_state_dict(ck["wm"], strict=True)
            opt.load_state_dict(ck["opt_wm"])
            torch.testing.assert_close(target.wrist_head[-1].weight, old.wrist_head[-1].weight)
            torch.testing.assert_close(opt.state[target.wrist_head[-1].weight], adam.state[old.wrist_head[-1].weight])

    def test_mismatched_or_partial_heads(self):
        a = SimpleNamespace(wm_hidden="512", wm_structured=False)
        for key in ("wrist_head.3.bias", "dynamics_head.bias", "dynamics_head.weight"):
            source = self.source(joint_contact_modes=True)
            source["wm"][key] = source["wm"][key][:-1]
            with self.assertRaisesRegex(ValueError, "incompatible P2 WM"):
                inherit_p2_world(a, source)
        source = self.source(joint_contact_modes=True)
        source["args"]["wm_joint_contact_modes"] = False
        with self.assertRaisesRegex(ValueError, "contradicts"):
            inherit_p2_world(a, source)

    def test_student_contract(self):
        explicit = "--wm_joint_contact_modes --wrist_sampling joint_importance".split()
        for mode in ("shadow", "alternating"):
            a = student_args(*explicit, "--student_mode", mode)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                inherit_p2_world(a, self.source())
            for flags in ([], explicit):
                a = student_args(*flags, "--student_mode", mode)
                inherit_p2_world(a, self.source(joint_contact_modes=True))
                self.assertTrue(a.wm_joint_contact_modes and a.wm_joint_wrist_contact)
                self.assertEqual(a.wrist_sampling, "joint_importance")
        for bad in ("--teacher_hold_scale 1", "--teacher_pd_scale 1", "--teacher_warmup_gate",
                    "--freeze_teacher_backbones", "--wm_wrist_contact_modes", "--wm_batch 7"):
            with self.subTest(bad=bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                student_args(*explicit, *bad.split())

    def test_joint_replay_requires_inherited_joint16(self):
        scope = load_entrypoint_functions("train", ["validate_teacher_options"], math=math,
                                          parser=argparse.ArgumentParser())
        validate = scope["validate_teacher_options"]
        for flags in (["--joint_replay_proposal", "support"], ["--joint_replay_mode_score", "inv_freq"]):
            with self.subTest(flags=flags):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cli(flags)
                for joint in (False, True):
                    args = student_args(*flags)
                    inherit_p2_world(args, self.source(joint_contact_modes=joint))
                    if joint:
                        validate(args, restored=True)
                    else:
                        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                            validate(args, restored=True)
                        self.assertIn("Joint16 options", err.getvalue())

    def test_new_preset_and_legacy_resume(self):
        a = student_args()
        self.assertTrue(a.safe_yaw_cmd)
        self.assertEqual(a.motion_dir, "box_carry_three_stage_v2/augmented_zero_stand_v2")
        self.assertEqual(a.teacher_ckpt, "logs/teacher_joint16_2h_s0/last.pt")
        self.assertEqual((a.cmd_dim, a.gate_interval, a.zero_cmd_stab_weight), (10, 150, .15))
        self.assertEqual(student_args("--teacher_ckpt", "old.pt").teacher_ckpt, "old.pt")
        with tempfile.TemporaryDirectory() as tmp:
            flags = preset_flags(ROOT, tmp)
            p = Path(tmp) / "resume.pt"
            for safe in (True, False):
                cfg = vars(a) | dict(safe_yaw_cmd=safe, motion_dir="saved/path", teacher_ckpt=None)
                torch.save(dict(args=cfg), p)
                restored = flags("--preset", "alternating_p2_deploy", "--resume", str(p), "--iterations", "3")
                self.assertEqual("safe_yaw_cmd" in restored, safe)
                self.assertEqual(restored["motion_dir"], cfg["motion_dir"])
                self.assertNotIn("teacher_ckpt", restored)

    def test_weighted_domain_metrics(self):
        valid = torch.tensor([[1., 1.], [1., 1.], [1., 0.]])
        student = torch.tensor([[False, False], [True, True], [True, True]])
        domain = torch.zeros_like(student)
        errors = torch.tensor([2., 6., float("nan")])
        weights = torch.tensor([[.25], [.75], [2.]])
        result = wm8_batch_stats(errors, valid, student, domain, weights)
        torch.testing.assert_close(result, torch.tensor([5., 1., 2., 1.]))
        torch.testing.assert_close(wm8_batch_stats(errors, valid, ~domain, domain, weights),
                                   torch.tensor([5., 1., 0., 0.]))

    def test_paired_lag_is_independent(self):
        resolve = load_entrypoint_functions("train", ["resolve_wm_lag_mode"])["resolve_wm_lag_mode"]
        deploy = dict(model_b_alternating=True, dr_profile="deploy_v1", m3_test=False)
        self.assertEqual(resolve("auto", {}, **deploy), "layer1_stopgrad")
        self.assertEqual(resolve("auto", dict(wm_lag_mode="layer2_structural"), **deploy), "layer2_structural")
        current = torch.tensor([[1.], [2.], [3.]])
        previous = -current
        actions = dg._routed_actions(current, previous, torch.tensor([0., 2., 4.]), "layer2_structural")
        torch.testing.assert_close(actions[0], torch.tensor([[1.], [2.], [-3.]]))
        torch.testing.assert_close(actions[1], torch.tensor([[1.], [-2.], [-3.]]))
        alive = torch.ones(32, 3, dtype=torch.bool)
        cohort = dict(alive=alive, cut=~alive, force_active=~alive, wm_lag_mode="layer1_stopgrad")
        # A nonfinite endpoint terminates the comparison immediately after both rollouts.
        bad = ({8: torch.tensor(float("nan"))}, torch.zeros(1))
        with patch.object(dg, "_paired_rollout", return_value=bad) as paired:
            result = dg.evaluate_wm_paired_cohort(None, None, cohort, None, None, None,
                                                  source_name="student", teacher_lag_mode="layer2_structural")
            self.assertTrue(result["hard"])
            self.assertEqual([x.args[-1] for x in paired.call_args_list], ["layer2_structural", "layer1_stopgrad"])

    @torch.no_grad()
    def test_joint16_paired_rollout_contact_events(self):
        n = 12
        start = torch.zeros(n, 84)
        start[:, [3, 74]] = 1
        start[:, 2], start[:, 73] = .8, .9
        scene = torch.zeros(n, 10)
        scene[:, 0], scene[:, 1:4] = 1., .12
        scene[-1, 0] = 0.
        valid = torch.ones(n, dtype=torch.bool)
        cohort = dict(s=start, s1=start.expand(32, -1, -1), scene=scene,
                      a=torch.zeros(32, n, 29), a_prev=torch.ones(32, n, 29),
                      xi_n=torch.zeros(n, self.layout.dim), lag=torch.arange(n) % 5)
        wm = self.world(joint_contact_modes=True)
        def rollout(prob):
            # Unequal foot masses exercise the LF,RF,LW,RW axis order.
            feet = torch.tensor([.1, .2, .3, .4])
            wm.wrist_head[-1].bias.copy_(torch.outer(feet, torch.tensor(prob)).log().flatten())
            errors, estimates = dg._paired_rollout(wm, cohort, valid, valid, "layer2_structural")
            self.assertEqual(set(errors), {8, 32})
            self.assertTrue(all(x.isfinite().all() for x in errors.values()))
            torch.testing.assert_close(estimates[:, -1, :], torch.tensor([0., 0., 0., 1.]).expand(8, 4))
            return estimates[:, :-1]
        ref = rollout([.45, .05, .05, .45])
        other = rollout([.05, .45, .45, .05])
        torch.testing.assert_close(ref[..., :2], other[..., :2])
        truth = (torch.arange(8) % 2).bool()[:, None, None].expand_as(ref[..., :2])
        hard = []
        scores = dg._wrist_scores(ref, other, truth, dg.DEPLOY_GATE_V1_CFG, hard, [])
        for name in ("establish", "release"):
            self.assertAlmostEqual(scores[name]["tea_pos_pred_mean"], .45, places=5)
            self.assertAlmostEqual(scores[name]["stu_pos_pred_mean"], .05, places=5)
            self.assertIn(name + "_pos_pred_mean", hard)
        with self.assertRaisesRegex(ValueError, "marginals"):
            dg._wrist_scores(ref, torch.ones(8, n-1, 16), truth, dg.DEPLOY_GATE_V1_CFG, [], [])

    def test_wrist_transition_cap(self):
        truth = torch.zeros(8, 1, 2, dtype=torch.bool)
        truth[-1] = True
        def score(teacher, student):
            def pred(error):
                return truth.float() * (1 - error)
            hard = []
            result = dg._wrist_scores(pred(teacher), pred(student), truth, dg.DEPLOY_GATE_V1_CFG, hard, [])
            return result["wrist_trans"], hard
        above, hard = score(.6, .6)
        self.assertTrue(above["tea_above_cap"])
        self.assertEqual(above["limit"], above["tea_brier"])
        self.assertNotIn("wrist_trans_brier", hard)
        self.assertIn("wrist_trans_brier", score(.6, .601)[1])
        below, hard = score(.49, .501)
        self.assertFalse(below["tea_above_cap"])
        self.assertEqual(below["limit"], .25)
        self.assertIn("wrist_trans_brier", hard)
        self.assertIn("wrist_trans_brier", score(.1, .21)[1])

    def test_compiled_stage_gradients(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            check_p2_stage3_compile_gradients("cpu", joint16=True)

    def test_joint_wm_update_and_optimizer_resume(self):
        a = student_args("--wm_batch", "16", "--depth_chunk", "64")
        inherit_p2_world(a, self.source(joint_contact_modes=True))
        a.wm_lag_mode = "layer2_structural"
        wm = self.world(joint_contact_modes=True)
        pi = TriLatentPolicy(a.hist, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=a.cmd_dim)
        teacher = TriLatentPolicy(a.hist, P2_VARIANT).eval().requires_grad_(False)
        heads = ReconstructionHeads(a.hist, P2_VARIANT, with_commands=True, cmd_dim=a.cmd_dim)
        for module in frozen_command_modules(pi, heads):
            module.requires_grad_(False)
        motion = SimpleNamespace(scene=lambda f: torch.tensor([1., .12, .12, .12] + [0.] * 6).expand(len(f), -1))
        b = ReplayBuffer(12, 4, "cpu", 29, self.layout.dim, object_state=True, tri_latent=True,
                         tri_variant=P2_VARIANT, mirror_depth=True, with_commands=True, with_student=True, cmd_dim=10)
        b.size, b.ptr = 12, 3
        b.use_device_ptr(device_size=True)
        for key in ("s", "s1"):
            b.data[key][..., [3, 74]] = 1.
            b.data[key][..., 2] = b.data[key][..., 73] = .8
        # A static zero-delta target is already solved by the freshly initialized dynamics.
        b.data["s1"][..., 7] = .08
        b.data["s1"][..., 78] = .06
        b.data["a"].normal_()
        b.data["contact"].random_(2)
        b.data["is_student"][:, 2:] = True
        b.data["in_teacher_domain"][:, 2] = True
        b.data["ep_step"].fill_(4)
        error = load_entrypoint_functions("train", ["_wm_err"], torch=torch, wm=wm,
                                          ERR_FLOOR=torch.full((70,), .001), OBJECT_STATE=True,
                                          decode_state=carry_state)["_wm_err"]
        with patch.object(torch, "compile", side_effect=lambda fn: fn):
            tri = TriLatentUpdates(pi, wm, heads, None, None, motion, lambda x: x, a,
                                   teacher=teacher, command_scale=torch.ones(29), xi_layout=self.layout)
        opt = torch.optim.Adam(wm.parameters(), lr=.0001)
        for step in (1, 2):
            before = [p.detach().clone() for p in (wm.wrist_head[-1].weight, wm.dynamics_head.weight)]
            loss, e8 = tri.fit(b, error, opt, list(wm.parameters()), None)
            self.assertTrue(torch.isfinite(torch.stack((loss, e8, *tri.wm8_stats))).all())
            for old, p in zip(before, (wm.wrist_head[-1].weight, wm.dynamics_head.weight)):
                self.assertFalse(torch.equal(old, p))
                self.assertEqual(int(opt.state[p]["step"]), step)
            for module in (pi, teacher, heads):
                self.assertTrue(all(p.grad is None for p in module.parameters()))
            if step == 1:
                saved = dict(args=vars(a), wm=wm.state_dict(), opt_wm=opt.state_dict())
                restored = student_args()
                inherit_p2_world(restored, saved)
                self.assertEqual(restored.wrist_sampling, "joint_importance")
                opt = torch.optim.Adam(wm.parameters())
                opt.load_state_dict(saved["opt_wm"])

    def test_joint_student_windows_and_latent_mask(self):
        b = ReplayBuffer(12, 2, "cpu", 29, self.layout.dim, object_state=True, tri_latent=True,
                         tri_variant=P2_VARIANT, mirror_depth=True, with_commands=True, with_student=True, cmd_dim=10)
        b.size, b.ptr = 12, 4
        b.use_device_ptr(device_size=True)
        b.data["is_student"][:, 1] = True
        b.data["in_teacher_domain"][:, 0] = True
        b.data["ep_step"].fill_(5)
        motion = SimpleNamespace(scene=lambda f: torch.ones(len(f), 10))
        replay = JointReplay(32, 8)
        w = replay.sample(b, motion)
        env = replay.last[-1]
        self.assertTrue(w["importance"].isfinite().all())
        self.assertTrue((w["is_student"] == env[:, None].bool()).all())
        self.assertTrue((w["in_teacher_domain"] == ~w["is_student"]).all())
        # The natural half contains a teacher and one in-domain student. Neither
        # out-of-domain transitions nor the targeted half may enter the EMA.
        w["is_student"].fill_(True)
        w["is_student"][0] = False
        w["in_teacher_domain"].zero_()
        w["in_teacher_domain"][1] = True
        w["in_teacher_domain"][16:] = True
        w["depth1"].fill_(100.)
        w["depth1"][0].fill_(1.)
        w["depth1"][1].fill_(3.)
        wm = self.world(joint_contact_modes=True)
        wm.z_mean.zero_()
        policy = SimpleNamespace(causal_carry=True, encode_depth=lambda x: x[:, 0, 0, :1].float().expand(-1, 64))
        tri = SimpleNamespace(motion=motion, args=SimpleNamespace(depth_chunk=32), mirror=None, world=wm,
                              policy=policy, model_b_alternating=True)
        TriLatentUpdates.direct_window(tri, w, targets=True)
        torch.testing.assert_close(wm.z_mean, torch.full_like(wm.z_mean, .02))

    def test_branch_a_reward_inheritance_and_parity(self):
        tree = ast.parse((ROOT / "src" / "blinkmimic" / "train.py").read_text())
        assigns = [n for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "BRANCH_A_REWARD_MAP" for t in n.targets)]
        ns = {}
        exec(compile(ast.Module(body=assigns, type_ignores=[]), "train.py", "exec"), ns)
        bmap = ns["BRANCH_A_REWARD_MAP"]
        scope = load_entrypoint_functions(
            "train", ["resolve_branch_a_reward_args"], BRANCH_A_REWARD_MAP=bmap, math=math, os=os, json=json,
        )
        resolve = scope["resolve_branch_a_reward_args"]
        parser = SimpleNamespace(error=lambda msg: (_ for _ in ()).throw(ValueError(msg)))
        teacher_cfg = dict(
            teacher_hold_scale=1.5, teacher_nonboth_add=0.6,
            teacher_pd_scale=1.0, teacher_pd_u0=0.8, teacher_pd_vel_scale=3.0,
            teacher_pd_tail_cap=8.0, teacher_pd_agg="lse",
        )
        fresh = lambda **kw: SimpleNamespace(wm_joint_wrist_contact=True, **{k: kw.get(k) for k, _, _ in bmap})
        # 1. Fresh teacher_source inheritance.
        a = fresh()
        resolve(a, parser, model_b_alternating=True, teacher_source=dict(args=teacher_cfg))
        self.assertEqual(
            (a.branch_a_hold_scale, a.branch_a_nonboth_add, a.branch_a_pd_scale, a.branch_a_pd_u0,
             a.branch_a_pd_vel_scale, a.branch_a_pd_tail_cap, a.branch_a_pd_agg),
            (1.5, 0.6, 1.0, 0.8, 3.0, 8.0, "lse"),
        )
        # 2. Legacy pre-fix student checkpoint inheritance via teacher_wm_ref sibling args.json.
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "args.json").write_text(json.dumps(teacher_cfg))
            ck = dict(args={}, teacher_wm_ref=dict(teacher_path=str(Path(tmp) / "full_I008000.pt")))
            a = fresh()
            resolve(a, parser, model_b_alternating=True, student_ck=ck)
            self.assertEqual((a.branch_a_hold_scale, a.branch_a_pd_scale, a.branch_a_pd_tail_cap), (1.5, 1.0, 8.0))
        # 3. Post-fix student checkpoint inheritance directly from student_ck["args"]["branch_a_*"].
        saved_branch = {b_k: v for (b_k, t_k, _) in bmap for v in (teacher_cfg[t_k],)}
        saved_branch["branch_a_hold_scale"] = 0.75
        a = fresh()
        resolve(a, parser, model_b_alternating=True, student_ck=dict(args=saved_branch))
        self.assertEqual((a.branch_a_hold_scale, a.branch_a_pd_scale), (0.75, 1.0))
        # 4. Explicit CLI override zeroing hold scale also zeros inherited nonboth_add.
        a = fresh(branch_a_hold_scale=0.)
        resolve(a, parser, model_b_alternating=True, teacher_source=dict(args=teacher_cfg),
                explicit={"branch_a_hold_scale"})
        self.assertEqual((a.branch_a_hold_scale, a.branch_a_nonboth_add, a.branch_a_pd_scale), (0., 0., 1.0))
        # 5. Rejection when model_b_alternating=False and a branch_a option is explicitly passed.
        with self.assertRaises(ValueError):
            resolve(fresh(branch_a_hold_scale=1.0), parser, model_b_alternating=False, explicit={"branch_a_hold_scale"})

        # Exact parity between _reward_term and Branch-A _causal_alternating_reward (eager + torch.compile).
        B = 4
        f = torch.arange(B)
        q = torch.zeros(B, 29)
        qd = torch.zeros(B, 29)
        qd_next = torch.full((B, 29), 1.5)
        p = torch.zeros(B, 3)
        R = torch.eye(3).expand(B, 3, 3).clone()
        v = torch.zeros(B, 3)
        w = torch.zeros(B, 3)
        bp = torch.tensor([[0., 0., 0.8], [0., 0., 0.9], [0., 0., 0.85], [0., 0., 0.82]])
        bv = torch.tensor([[0., 0., -0.3], [0., 0., -0.1], [0., 0., 0.0], [0., 0., -0.2]])
        S = (p, R, v, w, q, qd_next, bp, R.clone(), bv, w.clone())
        a_cur = torch.full((B, 29), 2.5, requires_grad=True)
        a_prev = torch.full((B, 29), 1.0)
        xi_raw = self.layout.center.expand(B, -1).clone()
        xi_raw[:, self.layout.slices["action_lag"]] = 2.0
        wrist_joint = torch.softmax(torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 2.], [0.5, 0.5, 0., 0.]]), -1)
        wrist_joint = wrist_joint.requires_grad_(True)
        scene = torch.zeros(B, 10)
        scene[:, 0] = 1.0
        motion = SimpleNamespace(
            clip_id=f,
            clip_stage=torch.tensor([1, 4, 1, 4]),
            is_recovery_stage=torch.tensor([False, False, False, True]),
            scene=lambda idx: scene[idx],
            box_pos=torch.zeros(B, 3),
            root_p=torch.zeros(B, 3),
            root_R=R.clone(),
            box_lin_vel=torch.zeros(B, 3),
            root_v=torch.zeros(B, 3),
        )
        base_r = torch.full((B,), 0.05)
        fake_terms = {}
        class FakeMDP:
            @staticmethod
            def reward(*_a, **_kw):
                return base_r, fake_terms
            @staticmethod
            def soft_termination(*_a, **_kw):
                return torch.zeros(B)
        mdp = FakeMDP()
        student_r = torch.full((B,), 0.42)
        student_d = torch.full((B,), 0.07)
        student_task = SimpleNamespace(
            recovery_clips=torch.zeros(B, dtype=torch.bool),
            track_cap=lambda idx: torch.ones(len(idx)),
            reward=lambda *_a, **_kw: student_r,
            failure=lambda *_a, **_kw: student_d,
        )
        reward_args = SimpleNamespace(
            contact_reward=0.6,
            teacher_hold_scale=1.5, teacher_nonboth_add=0.6,
            teacher_pd_scale=1.0, teacher_pd_u0=0.8, teacher_pd_vel_scale=3.0,
            teacher_pd_tail_cap=8.0, teacher_pd_agg="lse",
            branch_a_hold_scale=1.5, branch_a_nonboth_add=0.6,
            branch_a_pd_scale=1.0, branch_a_pd_u0=0.8, branch_a_pd_vel_scale=3.0,
            branch_a_pd_tail_cap=8.0, branch_a_pd_agg="lse",
            student_wrist_pd_scale=1.0, student_wrist_pd_tail_cap=8.0,
            student_wrist_pd_u0=0.8, student_wrist_pd_agg="lse",
            approach_tilt_mode="fixed", approach_tilt_margin=0.25,
            student_track_term=False, stage3_dagger_weight=0.0,
        )
        wrist_pd = route_a.extract_wrist_pd_params(self.robot, "cpu")
        r_scope = load_entrypoint_functions(
            "train",
            ("_reward_term", "student_pd_cost", "branch_a_pd_cost", "_student_score", "_causal_alternating_reward"),
            torch=torch, OBJECT_STATE=True, MDP=FakeMDP, mdp=mdp, motion=motion, route_a=route_a,
            layout=self.layout, wrist_pd=wrist_pd, args=reward_args, student_task=student_task,
        )
        r_teacher, _ = r_scope["_reward_term"](
            S, f, a_cur, a_prev, wrist_joint=wrist_joint, q_src=q, qd_src=qd, xi_raw=xi_raw,
        )
        cmd = torch.zeros(B, 10)
        contacts = torch.zeros(B, 4)
        use_a = torch.zeros(B, dtype=torch.bool)
        for fn in (r_scope["_causal_alternating_reward"],
                   torch.compile(r_scope["_causal_alternating_reward"], backend="eager", fullgraph=True)):
            r_out, _, _ = fn(S, f, a_cur, a_prev, cmd, contacts, use_a, 0.15, False,
                             wrist_joint=wrist_joint, pd_source=(q, qd, xi_raw))
            torch.testing.assert_close(r_out, r_teacher, rtol=1e-6, atol=1e-7)
            g_w_t, g_a_t = torch.autograd.grad(r_teacher.sum(), (wrist_joint, a_cur), retain_graph=True)
            g_w_s, g_a_s = torch.autograd.grad(r_out.sum(), (wrist_joint, a_cur), retain_graph=True)
            torch.testing.assert_close(g_w_s, g_w_t, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(g_a_s, g_a_t, rtol=1e-6, atol=1e-7)
            # Student branch (use_student=True) and specialize=True remain unchanged (student_r + student_pd_cost).
            expected_b = student_r + r_scope["student_pd_cost"]((q, qd, xi_raw), S[5], a_cur, a_prev)
            r_b_out, _, _ = fn(S, f, a_cur, a_prev, cmd, contacts, ~use_a, 0.15, False,
                               wrist_joint=wrist_joint, pd_source=(q, qd, xi_raw))
            torch.testing.assert_close(r_b_out, expected_b, rtol=1e-6, atol=1e-7)
            r_spec, _, _ = fn(S, f, a_cur, a_prev, cmd, contacts, ~use_a, 0.15, True,
                              wrist_joint=wrist_joint, pd_source=(q, qd, xi_raw))
            torch.testing.assert_close(r_spec, expected_b, rtol=1e-6, atol=1e-7)

    @unittest.skipUnless(os.getenv("P2_REAL_CHECKPOINTS"), "set P2_REAL_CHECKPOINTS=1 to exercise local teachers")
    def test_real_distillation(self):
        for rel, width in (("direct_body_p2_deploy_s0/last.pt", 2),
                           ("stage2a_teacher_s0_v3a/full_I003500.pt", 4),
                           ("teacher_joint16_s0/full_I008000.pt", 16), ("teacher_joint16_2h_s0/last.pt", 16)):
            with self.subTest(teacher=rel):
                path = ROOT / "logs" / rel
                source = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
                a = student_args("--teacher_ckpt", str(path))
                inherit_p2_world(a, source)
                wm = WorldModel(29, self.layout.dim, use_prev_action=True, hidden=tuple(map(int, a.wm_hidden.split(","))),
                                structured=a.wm_structured, object_state=True,
                                joint_wrist_contact=a.wm_joint_wrist_contact, wrist_contact_modes=a.wm_wrist_contact_modes,
                                joint_contact_modes=a.wm_joint_contact_modes, legacy_wrist_geometry=a.wm_legacy_wrist_geometry,
                                **tri_world_kwargs(a.tri_variant, self.kin))
                self.assertEqual(wm.wrist_head[-1].out_features, width)
                floor = torch.full((70,), .001)
                ref = dg.resolve_teacher_wm_ref(a, None, self.robot, self.layout, wm, floor, fresh_teacher=source)
                expected = "legacy" if width == 2 else "layer2_structural"
                self.assertEqual(ref["wm_input_semantics"], expected)
                saved = dict(source, alternating_gate_version=6, teacher_wm_ref=ref)
                a.teacher_ckpt = None
                restored = dg.resolve_teacher_wm_ref(a, saved, self.robot, self.layout, wm, floor)
                self.assertEqual(restored["wm_input_semantics"], expected)
                self.assertEqual(restored["wm_tensor_sha256"], ref["wm_tensor_sha256"])
                n = source["critic"]["norm.mean"].numel()
                pi = TriLatentPolicy(a.hist, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=a.cmd_dim)
                teacher = TriLatentPolicy(a.hist, P2_VARIANT)
                dec = ReconstructionHeads(a.hist, P2_VARIANT, with_commands=True, cmd_dim=a.cmd_dim)
                critic = Critic(n, conditional=True, student_in_dim=n + a.cmd_dim, student_cmd_dim=a.cmd_dim)
                load_shadow_teacher(source, pi, teacher, dec, wm, critic, Critic(n), conditional_critic=True)
                for model, key in ((teacher, "pi"), (wm, "wm")):
                    torch.testing.assert_close(model.state_dict(), source[key], rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
