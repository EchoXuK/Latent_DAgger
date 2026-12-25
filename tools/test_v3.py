"""P1/P2 regression checks on the G1 model. Run with PYTHONPATH=src:. python -m unittest tools.test_v3."""
import csv
import math
import tempfile
from pathlib import Path
import shlex
import subprocess
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import mujoco as mj
import numpy as np
import torch

from blinkmimic import v3_control as ctrl, v3_mirror as eq
from blinkmimic.box_carry import task_motion, task_robot
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.carry_reset import ANKLES, sole_collision_spheres
from blinkmimic.carry_task import CarryStudentTask
from blinkmimic.dr import DeploySensorBuffer, XiLayout
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, RewardCfg
from blinkmimic.mirror import Mirror
from blinkmimic.motion import CONTROL_DT, MotionLib
from blinkmimic.rotations import so3_exp
from blinkmimic.sole import sole_motion, sphere_gaps, straight_through_min, velocity_errors
from blinkmimic.tri_latent import TriLatentPolicy
from tools.eval_v3_stability import ProjectionProbe, metrics, mirror_inputs
from tools.test_phase1_routeb import cli
from tools.test_tri_latent import load_entrypoint_functions


def commands(n):
    x = torch.zeros(n, 10)
    x[:, 3] = 1
    x[:, 7] = .76
    return x


def heading(angle):
    return torch.stack((angle.cos(), angle.sin()), -1)


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
        cls.kin = Kinematics(cls.robot, "cpu")
        cls.feet = [cls.robot.tracked_bodies.index(name) for name in ANKLES]
        cls.model = mj.MjModel.from_xml_path(str(cls.robot.mjcf_path))
        cls.spheres = sole_collision_spheres(cls.model, cls.kin)
        cls.layout = XiLayout(cls.robot, "cpu")
        cls.mirror = Mirror(cls.robot, cls.layout.slices, "cpu", link_bodies=cls.layout.link_bodies)

    def setUp(self):
        torch.manual_seed(1212)

    def test_straight_through(self):
        gaps = torch.tensor([[0., 0., 0., 0.], [.001, .001, .018, .04], [-.002, .03, .03, .03]],
                            requires_grad=True)
        result = straight_through_min(gaps)
        self.assertTrue(torch.equal(result, gaps.amin(-1)))
        grad, = torch.autograd.grad(result.sum(), gaps)
        torch.testing.assert_close(grad, torch.softmax(-gaps/.003, -1))
        torch.testing.assert_close(grad.sum(-1), torch.ones(3))
        torch.testing.assert_close(grad[0], torch.full((4,), .25))

    def test_toe_and_surface_velocity(self):
        p = torch.zeros(1, 2, 3)
        rot = so3_exp(torch.tensor([[[0., .13, 0.], [0., 0., 0.]]]))
        p[..., 2] -= sphere_gaps(p, rot, *self.spheres)[0].amin(-1)
        omega = torch.zeros_like(p)
        omega[..., 1] = 1.
        g, vv = sole_motion(p, rot, torch.zeros_like(p), omega, self.spheres, smooth=True)
        torch.testing.assert_close(g, torch.zeros_like(g))
        self.assertGreater(p[0, 0, 2], .05)
        self.assertLess(p[0, 1, 2], .045)
        torch.testing.assert_close(vv[..., 0], p[..., 2].square())
        self.assertGreater(vv[..., 2].min(), 0)
        m = NS(body_p=p, body_R=rot, body_v=torch.zeros_like(p), body_w=omega,
               clip_len=torch.tensor([1]))
        MotionLib.set_ref_contact(m, [0, 1], calibrated=True, exact_soles=True, sole_spheres=self.spheres)
        self.assertTrue(m.ref_contact.all())

    def test_fk_mujoco(self):
        d = mj.MjData(self.model)
        for _ in range(4):
            p = torch.tensor([[.03, -.04, .77]])
            q = torch.tensor(self.robot.default_joint_pos_list())[None] + .15*torch.randn(1, 29)
            for name, a in zip(self.robot.joint_names, q[0]):
                d.joint(name).qpos[0] = float(a)
            d.qpos[:3], d.qpos[3:7] = p[0], [1, 0, 0, 0]
            mj.mj_forward(self.model, d)
            zeros = torch.zeros_like(p)
            bp, br, *_ = self.kin.forward(p, torch.eye(3)[None], zeros, zeros, q, 0*q)
            gaps, _ = sphere_gaps(bp[:, self.feet], br[:, self.feet], *self.spheres)
            for i, name in enumerate(ANKLES):
                geoms = ((self.model.geom_bodyid == self.model.body(name).id)
                         & ((self.model.geom_contype | self.model.geom_conaffinity) != 0))
                self.assertEqual(geoms.sum(), 4)
                np.testing.assert_allclose(gaps[0, i], d.geom_xpos[geoms, 2]-self.model.geom_size[geoms, 0],
                                           atol=3e-7, rtol=0)

    def test_velocity_transform(self):
        v, w = torch.randn(2, 3, 3), torch.randn(2, 3, 3)
        root = torch.randn(2, 3)
        dR = so3_exp(torch.tensor([[0., 0., 1.2], [0., 0., -1.57]]))
        shift = torch.randn_like(root)
        rot = lambda x: x @ dR.transpose(1, 2)
        lv, av = velocity_errors(dR, v, w, root, rot(v-root[:, None])+shift[:, None], rot(w), shift)
        self.assertLess(float((lv+av).max()), 1e-11)

    def test_anisotropic_reward_and_standing_speed(self):
        robot = self.robot
        q = torch.tensor(robot.default_joint_pos_list())[None]
        p, R = torch.tensor([[0., 0., .76]]), torch.eye(3)[None]
        state = (p, R, 0*p, 0*p, q, 0*q)
        bp, bR, bv, bw = self.kin.forward(*state)
        m = NS(object_state=False, root_p=p, root_R=R, root_v=0*p, body_p=bp, body_R=bR, body_v=bv, body_w=bw,
               scenes=torch.zeros(1, 10), stages=["04_locomotion"], ref_foot_offset=torch.zeros(1, 2))
        cfg = RewardCfg(anisotropic_feet=True, foot_xy_std=.09, foot_z_std=.045,
                        w_foot_pos=.5, exact_soles=True, local_velocity=True, sole_stability=True)
        mdp = MDP(self.kin, m, q[0], self.layout.dim, cfg=cfg)
        mdp.feet, mdp.sole_spheres = self.feet, self.spheres
        frame = torch.tensor([0])
        def reward():
            return mdp.reward(state, frame, q, q, terms=True, kinematic_terms=True)
        _, terms = reward()
        cap = mdp.step_reward_limit(frame)
        cfg.anisotropic_feet = False
        torch.testing.assert_close(terms["track"], reward()[1]["track"])
        self.assertEqual(cap, mdp.step_reward_limit(frame))
        cfg.anisotropic_feet = True
        delta = torch.tensor([.01, 0., .01], requires_grad=True)
        m.body_p = bp.clone()
        m.body_p[:, self.feet] += delta
        enhanced = reward()[1]["track"]
        cfg.w_foot_pos = 0.
        isolated = enhanced - reward()[1]["track"]
        gradient, = torch.autograd.grad(isolated.sum(), delta)
        self.assertAlmostEqual(float(gradient[2]/gradient[0]), 4., places=4)
        self.assertLessEqual(float(isolated.detach()), .5*CONTROL_DT)
        cfg.w_foot_pos = .5
        terms.update(box_track=torch.zeros(1), sole_speed_sq=torch.zeros(1, 2, 3))
        task = CarryStudentTask(mdp, robot.joint_names)
        def stand():
            return task.reward(state+state[:4], m.scenes, commands(1), torch.ones(1, 4), terms, .25, .15,
                               zero_cmd_cont_stab_weight=.25)
        fixed = stand()
        terms["sole_speed_sq"][..., 2] = .10
        self.assertLess(stand(), fixed)

    def test_replay_and_reflection(self):
        n = 3
        sensors = DeploySensorBuffer(self.robot.dr, n, 99, "cpu", paired_depth=True)
        reset = torch.ones(n, dtype=torch.bool)
        sensors.body_step(torch.randn(n, 99), reset)
        left, right = sensors.depth_step(torch.rand(n, 1, 18, 32), reset, torch.rand(n, 1, 18, 32))
        fields = sensors.export_state(paired=True)
        for key in ("held_depth", "depth_ring", "mirror_ring"):
            fields[key] = fields[key].half()  # same storage precision as the live replay
        self.assertIn("mirror_ring", fields)
        buf = ReplayBuffer(5, n, "cpu", 29, self.layout.dim, object_state=True, tri_latent=True,
                           tri_variant="direct_body_p2", mirror_depth=True, with_commands=True,
                           with_student=True, cmd_dim=10, store_policy_depth=True, causal_heading=True,
                           sensor_fields={**ctrl.FIELDS, **{k: (tuple(x.shape[1:]), x.dtype) for k, x in fields.items()}})
        for t in range(7):
            row = {k: torch.zeros_like(v[0]) for k,v in buf.data.items()}
            for x in row.values():
                if x.is_floating_point():
                    x.normal_()
            row.update(fields, policy_depth=left, policy_mirror_depth=right, cmd=commands(n))
            row["ep_step"].fill_(t)
            row["a_prev"].fill_(t)
            buf.add(row)
        s, h = buf.starts_at(torch.tensor([2, 3, 4]), torch.arange(n), 3)
        torch.testing.assert_close(s["policy_mirror_depth"], right.half())
        torch.testing.assert_close(h["a_prev"][:, -2], s["a_prev"]-1)
        motion = NS(scene=lambda f: torch.ones(*f.shape, 10))
        a, b = eq.mirror_start(s, h, self.mirror, motion, n)
        torch.testing.assert_close(a["policy_depth"], s["policy_mirror_depth"])
        torch.testing.assert_close(a["depth_ring"], s["mirror_ring"])
        aa, bb = eq.mirror_start(a, b, self.mirror, motion, n)
        torch.testing.assert_close(aa, s)
        torch.testing.assert_close(bb, h)

    def test_equivariance_mask_and_gradients(self):
        pi = TriLatentPolicy(10, "direct_body_p2", with_commands=True, predict_rel_root=True, cmd_dim=10)
        h = torch.randn(5, 10, 99)
        cmd = commands(5)
        cmd[1:3, 3:5] = torch.tensor([0., 1.])
        gate = torch.tensor([0., 1., 1., .1, 0.])
        valid = torch.tensor([True, True, True, True, False])
        z = pi.encode_depth(torch.randn(5, 1, 18, 32)).detach()
        other = torch.randn_like(z)
        other[2] = torch.nan
        h[4] = torch.nan
        error, mask = eq.equivariant_error(pi, self.mirror, h, cmd, gate, z, other, valid)
        self.assertEqual(mask.tolist(), [True, True, False, True, False])
        self.assertTrue(error.isfinite().all())
        _, later = eq.equivariant_error(pi, self.mirror, h, cmd, gate, z, None, valid)
        self.assertEqual(later.tolist(), [True, False, False, False, False])
        weight = torch.ones(5, requires_grad=True)
        loss = eq.reduce_eq(error, mask, weight)
        torch.testing.assert_close(loss, error[mask].mean())
        loss.backward()
        self.assertIsNone(weight.grad)
        for module in (pi.cmd_encoder, pi.actor, pi.hat_rel):
            self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters()))
        self.assertTrue(all(p.grad is None for p in pi.depth_encoder.parameters()))
        self.assertEqual(eq.reduce_eq(error, ~valid & valid, weight), 0.)

    def test_mirrored_reference(self):
        root = Path("box_carry_three_stage_v2/augmented_zero_stand_v2").resolve()
        with (root / "manifest.csv").open() as src:
            rows = list(csv.DictReader(src))
        with tempfile.TemporaryDirectory() as name:
            subset = Path(name)
            with (subset / "manifest.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                for i in range(1, 6):
                    row = next(r for r in rows if r["stage"].startswith(f"{i:02d}_") and r["split"]=="train")
                    (subset / row["stage"]).symlink_to(root / row["stage"], target_is_directory=True)
                    writer.writerow(row)
            m = task_motion("box_carry", subset, self.robot, self.kin, "cpu", with_commands=True, cmd_dim=10)
        m.set_ref_contact(self.feet, calibrated=True, exact_soles=True, sole_spheres=self.spheres)
        mdp = MDP(self.kin, m, torch.tensor(self.robot.default_joint_pos_list()), self.layout.dim,
                  cfg=RewardCfg(exact_soles=True, anisotropic_feet=True, w_foot_pos=.5, local_velocity=True))
        mdp.feet, mdp.sole_spheres = self.feet, self.spheres
        other = eq.mirrored_mdp(mdp, self.mirror)
        f = m.clip_start + 2
        state = m.ref_state(f)
        a = torch.randn(5, 29)
        reflected = self.mirror.state(state, m.scene(f)[:, 0].bool())
        torch.testing.assert_close(other.motion.ref_state(f), reflected)
        torch.testing.assert_close(other.motion.goal(f, 10), self.mirror.goal(m.goal(f, 10)))
        torch.testing.assert_close(other.motion.ref_contact, m.ref_contact.flip(-1))
        self.assertTrue(torch.equal(eq.mirrored_mdp(other, self.mirror).motion.scenes, m.scenes))
        reward = mdp.reward(state, f, a, 0*a, w_contact=.25)
        r_mirror = other.reward(reflected, f, self.mirror.joints(a), 0*a, w_contact=.25)
        torch.testing.assert_close(reward, r_mirror, atol=1e-5, rtol=1e-5)

    def test_paired_value_targets(self):
        scope = load_entrypoint_functions("train", ("_gae_targets", "_critic_input"), torch=torch, HZ=2,
                args=NS(gamma=.9, lam=1.), mdp=NS(critic_features=lambda s,f,x: s[0]+x),
                reflected_mdp=NS(critic_features=lambda s,f,x: s[0]+x+10))
        def rollout(n, value):
            x = torch.full((n,1), float(value))
            seq = x.expand(3,n,1)
            return ((x,), seq[:-1].flatten(0,1), x[:, 0], seq[:-1,:,0].flatten(), seq, x,
                    seq[:-1,:,0], seq[:-1,:,0]*0, seq[:-1,:,0].bool(), None, None, seq)
        pair = eq.pair_rollouts(rollout(4,1), rollout(2,2))
        target = scope["_gae_targets"](torch.zeros(3,4), *pair[6:9])
        torch.testing.assert_close(target[0], torch.tensor([1.9,1.9,3.8,3.8]))
        x = pair[4].flatten(0,1)
        inputs = scope["_critic_input"]((x,), x[:,0], x, x, paired_batch=4)
        torch.testing.assert_close(inputs[:,0], torch.tensor([2.,2.,14.,14.]).repeat(3))


class Control(unittest.TestCase):
    def test_height_and_mode(self):
        cmd = commands(3)
        cmd[:, 7] = torch.tensor([.72, .74, .76])
        p = torch.zeros(3, 3)
        p[:, 2] = cmd[:, 7]
        R = torch.eye(3).expand(3, 3, 3)
        up = ctrl.posture_up(p, R, cmd)
        torch.testing.assert_close(up, torch.ones(3))
        torch.testing.assert_close(ctrl.posture_up(p, R, cmd[:, :7]), (p[:, 2]-.18)/.60)
        cmd[1, 3:7], cmd[2, 3:7] = torch.eye(4)[2], torch.eye(4)[1]
        self.assertEqual(ctrl.zero_mask(cmd).tolist(), [True, True, False])
        cmd[0, 2] = .6
        self.assertFalse(ctrl.zero_mask(cmd)[0])

    def test_anchor_across_windows_and_reset(self):
        u = heading(torch.arange(12)[:, None]*1.1 + 3.)
        xy = torch.arange(12)[:, None, None].expand(12, 1, 2)*.01
        active = torch.ones(11, 1, dtype=torch.bool)
        mem = ctrl.new_memory(1, 'cpu')
        def advance(i, j):
            return ctrl.anchor_sequence(mem, xy[i], u[i], xy[i+1:j+1], u[i+1:j+1], active[i:j])
        cost, distance, turn, _ = advance(0, 11)
        self.assertGreater(float(turn[-1]), 2*math.pi)
        self.assertLess(float(cost.max()), 2.)
        self.assertAlmostEqual(float(turn[-1]), 12.1, places=5)
        _, _, first, origin = advance(0, 6)
        mem.update(stand_active=active[5], stand_xy=origin, stand_turn=first[-1])
        for x, y in zip(advance(6, 11)[:3], (cost, distance, turn)):
            torch.testing.assert_close(x, y[6:])
        active[8] = False
        _, distance, turn, origin = advance(6, 11)
        torch.testing.assert_close(origin, xy[9])
        self.assertAlmostEqual(float(distance[-1]), .0008)
        self.assertAlmostEqual(float(turn[-1]), 2.2, places=5)
        reset = ctrl.reset_memory(mem, active[0])
        self.assertEqual(reset["stand_active"].dtype, torch.bool)
        self.assertFalse(any(v.any() for v in reset.values()))

    def test_emitted_actions(self):
        actual = torch.tensor([3., 4., 7., 8.]).view(-1, 1, 1)
        older = torch.tensor([[1.]])
        previous = torch.cat((older[None]+1, actual[:-1]), 0)
        step = torch.arange(4)[:, None]
        result = ctrl.acceleration(actual, previous, older, .25, step)
        torch.testing.assert_close(result[:, 0], torch.tensor([0., 0., .25, .25]))

    def test_gait(self):
        n = 80
        cmd = commands(n)[:, None]
        cmd[..., 0] = .35
        vel = cmd[..., :3].clone()
        gap = torch.tensor([0., .055])[None, None].expand(n, 1, 2).clone()
        gap[torch.arange(n) % 40 >= 20] = gap[0].flip(-1)
        speed = torch.zeros(n, 1, 2, 3)
        history = ctrl.new_memory(1, 'cpu')['swing_history']
        def quality(g=gap, s=speed, v=vel):
            return ctrl.swing_quality(g, s, cmd, v, history)[1][-1].item()
        normal = quality()
        self.assertGreater(normal, .85)
        for bad in (gap*0, gap*0+.07, gap[0:1].expand_as(gap), gap*6):
            self.assertLess(quality(bad), .02)
        self.assertLess(quality(s=speed+1), .02)
        self.assertEqual(quality(v=-vel), 0.)
        self.assertEqual(quality(v=vel*0), 0.)
        # Isolated one-frame kicks cannot earn full credit.
        spikes = gap.clone()
        spikes[torch.arange(n)%10 != 0] = 0.
        self.assertLess(quality(spikes), .25)
        for mode in range(4):
            cmd[..., 3:7] = torch.eye(4)[mode]
            self.assertAlmostEqual(quality(), normal)
        cmd[40, :, 0] = 0
        cmd[41, :, 7] = .62
        cmd[42, :, 8] = .65
        cmd[43, :, :3] = torch.tensor([0., 0., 1.])
        gate, scores, _ = ctrl.swing_quality(gap, speed, cmd, vel, history)
        self.assertFalse(gate[40:44].any())
        self.assertFalse(scores[44:48].any())
        for t in range(n):
            _, one, history = ctrl.swing_quality(gap[t:t+1], speed[t:t+1], cmd[t:t+1], vel[t:t+1], history)
            torch.testing.assert_close(one[0], scores[t])

    def test_rollout_vs_collection(self):
        for seed in range(32):
            with self.subTest(seed=seed):
                torch.manual_seed(seed)
                self.compare_control_paths()

    def compare_control_paths(self):
        T, B = 19, 2
        cmd = commands(T*B).reshape(T,B,10)
        cmd[4:9, :, 0] = .3
        cmd[12:18, 1, 0] = .25
        theta = torch.linspace(2.5, 4., T+1)
        headings = so3_exp(torch.stack([theta*0, theta*0, theta], -1))[:,None].expand(-1,B,-1,-1)
        p = torch.randn(T+1,B,3) * .04
        v = torch.randn(T,B,3)
        gap = torch.rand(T,B,2) * .06
        speed = torch.rand(T,B,2,3)*.01
        a = torch.randn(T+2,B,29, requires_grad=True)
        cfg = NS(action_scale=.1, acceleration_weight=1., position_weight=.25, swing_weight=.2)
        def call(mem, i, j):
            flatten = lambda x: x[i:j].flatten(0,1)
            valid = torch.ones(j-i, B, dtype=torch.bool)
            ctx = (mem, p[i,:,:2], headings[i,:,:2,0], torch.full((B,),i), a[i], flatten(a[2:]), flatten(a[1:]), valid)
            state = (flatten(p[1:]), flatten(headings[1:]), flatten(v))
            return ctrl.control_cost(state, flatten(cmd), state[1],
                                     dict(sole_gap=flatten(gap), sole_speed_sq=flatten(speed)), ctx, cfg)
        mem = ctrl.new_memory(B, 'cpu')
        costs, tail, _ = call(mem, 0, T)
        steps = []
        for i in range(T):
            step, mem, _ = call(mem, i, i+1)
            steps.append(step)
        torch.testing.assert_close(mem, tail)
        torch.testing.assert_close(costs, torch.cat(steps))
        costs.sum().backward()
        self.assertTrue(a.grad.isfinite().all() and a.grad.norm() > 0)

    def test_projection_and_unwrap(self):
        runner = ProjectionProbe.__new__(ProjectionProbe)
        cmd = commands(1).numpy()
        cmd[0, 1:3] = [.1, .2]
        inputs = dict(command=cmd, body_history=np.random.default_rng(0).normal(size=(1,10,93)))
        np.testing.assert_array_equal(mirror_inputs(mirror_inputs(inputs))["body_history"], inputs["body_history"])
        other = mirror_inputs(inputs)
        np.testing.assert_allclose(other["command"][0, 1:3], [-.1, -.2])
        runner.inputs = Mock(return_value=inputs)
        runner.alpha_d = 0.
        outputs = np.ones((1,29), dtype=np.float32)
        runner.session = Mock()
        inputs["alpha_d"] = np.zeros((1, 1))
        runner.history = np.zeros_like(inputs["body_history"])
        runner.session.run.return_value = (outputs, np.zeros((1, 1)), np.ones((1, 1), bool), np.ones((1, 1)))
        runner.step(None,None,cmd[0])
        runner.inputs.assert_called_once()
        self.assertEqual(runner.session.run.call_count, 2)
        samples = np.zeros((501,19))
        samples[:, 2] = np.angle(np.exp(1j*np.linspace(0., 4*np.pi, 501)))
        samples[:, 3:5] = 1.
        result = metrics(samples, 500)
        self.assertAlmostEqual(result["net_deg"], 720.)
        self.assertEqual(result["ds"], 1.)

    def test_presets(self):
        def parse(key):
            raw = subprocess.check_output(["bash", "-c", 'source scripts/presets.sh; echo "${PRESET['+key+']}"'],
                                          text=True)
            extra = []
            if key == "alternating_p2_deploy_v3":
                self.assertNotIn("--teacher_ckpt", raw)
                extra = ["--teacher_ckpt", "explicitly_migrated.pt"]
            return cli(["--task", "box_carry", *shlex.split(raw), *extra])
        old = parse('alternating_p2_deploy_v2')
        self.assertFalse(old.paired_critic or old.exact_soles or old.eq_weight)
        new = parse('alternating_p2_deploy_v3')
        self.assertTrue(new.paired_critic and new.exact_soles and new.sole_stability and new.eq_weight)
        self.assertEqual(new.zero_cmd_stab_weight, 0.)
        self.assertEqual(new.teacher_ckpt, "explicitly_migrated.pt")
        self.assertTrue(new.v3_carry and new.wm_joint_prior_head and not new.wm_aux_event_detach)
        comparison = parse("alternating_p2_deploy_v3_p12")
        self.assertFalse(comparison.v3_carry or comparison.wm_joint_prior_head)
        self.assertIsNone(comparison.teacher_ckpt)
        teacher = parse('direct_body_p2_deploy_v3')
        self.assertTrue(teacher.paired_critic and teacher.local_velocity and teacher.anisotropic_feet)


if __name__ == "__main__":
    unittest.main()
