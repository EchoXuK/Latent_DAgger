"""Stage 2 CPU regressions for policy timestamps and clip-local reference headings."""

import unittest
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from blinkmimic.box_carry import task_motion, task_robot
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.cmd_gen import CommandLib
from blinkmimic.dr import DeploySensorBuffer, XiLayout
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import flatten_state, unflatten_state
from blinkmimic.mirror import Mirror
from blinkmimic.networks import WorldModel
from blinkmimic.rotations import continuous_clip_yaw_mat, so3_exp, yaw_mat
from blinkmimic.tri_latent import BODY_WITH_ROOT, P2_VARIANT, ReconstructionHeads, TriLatentPolicy, tri_world_kwargs
from blinkmimic.tri_training import TriLatentUpdates, command_parameters

if __package__:
    from .test_tri_latent import stage3_update_fixture
else:
    from test_tri_latent import stage3_update_fixture


LIBRARY = Path(__file__).resolve().parents[1] / "box_carry_three_stage_v2/augmented_zero_stand"
if not LIBRARY.is_dir():
    LIBRARY = LIBRARY.with_name("augmented_zero_stand_v2")


def make_updates(robot, kin):
    pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, cmd_dim=10, predict_rel_root=True)
    teacher = TriLatentPolicy(10, P2_VARIANT).eval().requires_grad_(False)
    heads = ReconstructionHeads(10, P2_VARIANT, with_commands=True, cmd_dim=10)
    layout = XiLayout(robot, "cpu")
    world = WorldModel(29, layout.dim, hidden=(32, 32), object_state=True, use_prev_action=True,
                       **tri_world_kwargs(P2_VARIANT, kin))
    args = SimpleNamespace(tri_actor_input="residual", student_mode="alternating", wm_batch=4, hist=10,
                           goal_frames=10, cmd_action_weight=8.)
    scene = torch.tensor([[1., .15, .15, .15, 0., 0., 0., 0., 0., 0.]])
    motion = SimpleNamespace(scene=lambda f: scene.repeat(len(f), 1), goal=lambda f, k: torch.zeros(len(f), 881))
    tri = TriLatentUpdates(pi, world, heads, None, None, motion, layout.normalize, args, teacher=teacher,
                           command_scale=torch.ones(pi.latent_dims[-1]), xi_layout=layout)
    tri.mirror = Mirror(robot, layout.slices, "cpu", link_bodies=layout.link_bodies)
    return tri


def max_jump(heading):
    delta = torch.atan2(heading[:, 1, 0], heading[:, 0, 0]).diff()
    return torch.atan2(delta.sin(), delta.cos()).rad2deg().abs().max().item()


class Stage2AlignmentYaw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
        cls.kin = Kinematics(cls.robot, "cpu")

    def test_policy_depth_queue_and_replay_q15(self):
        cfg = replace(self.robot.dr, depth_delay_max_steps=3, depth_hold_prob=.5)
        sensors = DeploySensorBuffer(cfg, 2, BODY_WITH_ROOT, "cpu", paired_depth=True)
        legacy = DeploySensorBuffer(cfg, 2, BODY_WITH_ROOT, "cpu")
        self.assertFalse(hasattr(legacy, "mirror_ring"))
        options = dict(T=7, N=2, device="cpu", num_j=29, xi_dim=222, object_state=True,
                       tri_latent=True, tri_variant=P2_VARIANT, mirror_depth=True, with_commands=True, cmd_dim=10)
        default = ReplayBuffer(**options)
        replay = ReplayBuffer(**options, store_policy_depth=True)
        self.assertEqual(replay.fields.keys() - default.fields.keys(), {"policy_depth", "policy_mirror_depth"})
        self.assertFalse({"policy_depth", "policy_mirror_depth"} & default.data.keys())
        single = ReplayBuffer(**(options | dict(mirror_depth=False)), store_policy_depth=True)
        self.assertNotIn("policy_mirror_depth", single.data)
        replay.use_device_ptr(device_size=True)
        addresses = [x.data_ptr() for x in (*replay.data.values(), sensors.ring, sensors.mirror_ring,
                                              sensors.held_depth, sensors.held_mirror_depth)]
        expected = {}
        for t in range(1, 16):
            # Env 1 resets in the middle of a burst of held frames.
            reset = torch.tensor([t == 1, t in (1, 10)])
            hold = torch.tensor([t in (9, 10, 11), t in (9, 10, 11, 12)])
            ids = torch.tensor([t, t + 100])
            depth = ids.float()[:, None, None, None].expand(-1, 1, 18, 32)
            with patch("torch.randint", return_value=torch.full((2,), 3)) as lag_draw, \
                 patch("torch.rand", return_value=(~hold).float()) as hold_draw:
                policy, mirrored = sensors.depth_step(depth, reset, -depth)
                lag_draw.assert_called_once()
                hold_draw.assert_called_once()
                self.assertTrue(torch.equal(legacy.depth_step(depth, reset), policy))
            for i, frame in enumerate(ids.tolist()):
                start = 1 if i == 0 or t < 10 else 10
                expected[frame] = (expected[frame - 1] if hold[i] and not reset[i]
                                   else 100 * i + max(start, t - 3))
                self.assertTrue(policy[i].eq(expected[frame]).all())
            self.assertTrue(torch.equal(mirrored, -policy))
            tr = {key: torch.zeros_like(value[0]) for key, value in replay.data.items()}
            tr["s"][:, 3] = tr["s"][:, -10] = 1.
            tr["cmd"][:, 4] = 1.
            tr.update(f=ids, depth=depth, mirror_depth=-depth, depth1=depth + 1, mirror_depth1=-depth - 1,
                      clean1=depth + 201, policy_depth=policy, policy_mirror_depth=mirrored)
            replay.add_device(tr)
            replay.advance_host()
        self.assertEqual(addresses, [x.data_ptr() for x in (*replay.data.values(), sensors.ring, sensors.mirror_ring,
                                                            sensors.held_depth, sensors.held_mirror_depth)])
        age, env = torch.tensor([0, 1, 2, 3]), torch.tensor([0, 1, 1, 0])
        current = torch.tensor([9, 110, 111, 12])
        consumed = torch.tensor([expected[i] for i in current.tolist()])
        start, _ = replay.starts_at(age, env, 3)
        self.assertTrue(torch.equal(start["depth"][:, 0, 0, 0], current))
        self.assertTrue(torch.equal(start["policy_depth"][:, 0, 0, 0], consumed))
        self.assertNotIn("policy_depth", replay.starts_at(age, env, 3, with_depth=False)[0])
        with patch.object(replay, "window_indices", return_value=(age, env)):
            batch = replay.sample_commands(4, 10)
            window = replay.sample_windows(4, 3)
        self.assertTrue(torch.equal(batch["policy_depth"][:, 0, 0, 0], consumed))
        self.assertTrue(torch.equal(batch["policy_mirror_depth"][:, 0, 0, 0], -consumed))
        sign = torch.tensor([1, -1, 1, -1])
        self.assertTrue(torch.equal(window["depth0"][:, 0, 0, 0], sign * current))
        self.assertTrue(torch.equal(window["depth1"][:, :, 0, 0, 0],
                                    sign[:, None] * (current[:, None] + torch.arange(1, 4))))
        self.assertTrue(torch.equal(window["clean1"][:, 0, 0, 0], current + 201))
        self.assertTrue(torch.equal(window["recon_depth"][:, 0, 0, 0], current + 1))
        self.assertNotIn("policy_depth", window)
        tri = make_updates(self.robot, self.kin)
        params = command_parameters(tri.policy, tri.decoders)
        with patch.object(replay, "sample_commands", return_value=batch), \
             patch.object(tri, "command_supervision", wraps=tri.command_supervision) as supervise:
            tri.fit_cmd(replay, torch.optim.Adam(params), params)
        self.assertTrue(torch.equal(supervise.call_args.args[1][:, 0, 0, 0], sign * consumed))
        self.assertTrue(torch.equal(batch["depth"][:, 0, 0, 0], current))
        self.assertTrue(torch.equal(batch["mirror_depth"][:, 0, 0, 0], -current))

    def test_actor_imagination_z_sync_vs_z_policy_q15(self):
        torch.manual_seed(15)
        tri = make_updates(self.robot, self.kin)
        pi, teacher, world = tri.policy, tri.teacher, tri.world
        # The untrained residual head is zero. Make a stale second input observable.
        torch.nn.init.constant_(world.depth_dynamics[-1].bias, .2)
        body = torch.randn(2, 10, BODY_WITH_ROOT)
        image = torch.rand(2, 1, 18, 32)
        cmd = torch.tensor([[.2, 0., 0., 0., 1., 0., 0., .75, 0., .04]]).repeat(2, 1)
        scene = tri.motion.scene(cmd)
        scope, _ = stage3_update_fixture("cpu", pi, teacher, tri.decoders, body, image, cmd, scene)
        start, _ = scope["buffer"].starts_at()
        p, rot = torch.zeros(2, 3), torch.eye(3).repeat(2, 1, 1)
        q = torch.tensor(self.robot.default_joint_pos_list()).repeat(2, 1)
        state = (p, rot, p, p, q, q * 0, p + .2, rot, p, p)
        start.update(s=flatten_state(state), xi=torch.zeros(2, 222), policy_depth=1 - image)
        scope["args"].replay_policy_depth = True
        tri.alternating_observation = scope["tri"].alternating_observation
        tri.alternating_step_stage3 = tri._causal_alternating_step_stage3
        scope.update(tri=tri, wm=world, decode_state=partial(unflatten_state, object_state=True),
                     _critic_input=lambda s, *_: s[0][:, :1])
        z_sync, z_policy = pi.encode_depth(image), pi.encode_depth(start["policy_depth"])
        self.assertFalse(torch.allclose(z_sync, z_policy))
        # All rows use the student. Teacher dropout cannot affect these actions.
        with torch.no_grad():
            alpha = torch.ones(2, 1)
            expected = pi.command_encoded(body, z_policy, cmd, alpha).clamp(-20, 20)
            self.assertFalse(torch.allclose(expected, pi.command_encoded(body, z_sync, cmd, alpha)))
            inputs = (state, z_sync, body, cmd, start["a_prev"], start["xi"], scene, alpha)
            actual = tri._causal_student_step(*inputs, policy_z=z_policy)[1]
            torch.testing.assert_close(actual, expected)
            priv = torch.zeros(2, pi.priv_encoder[0].in_features)
            for step in (tri._causal_alternating_step, tri._causal_alternating_step_stage2_bptt):
                _, actual, _, _, oracle = step(state, z_sync, body, priv, cmd, start["a_prev"], start["xi"],
                                                scene, torch.ones(2, dtype=torch.bool), alpha,
                                                with_oracle=True, policy_z=z_policy)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(oracle, teacher.act_encoded(body, z_policy, priv).clamp(-20, 20))

        # Exercise the real actor_update loop, including both encodes and the second residual step.
        with patch.object(world, "step_depth", wraps=world.step_depth) as dynamics, \
             patch.object(world, "step_carry", wraps=world.step_carry) as carry, \
             patch.object(pi, "act_dual", wraps=pi.act_dual) as policy, \
             patch.object(teacher, "act_encoded", wraps=teacher.act_encoded) as oracle:
            scope["actor_update"]()
        self.assertEqual(dynamics.call_count, 2)
        self.assertTrue(torch.equal(dynamics.call_args_list[0].args[-1], z_sync))
        torch.testing.assert_close(carry.call_args_list[0].args[1], expected)
        with torch.no_grad():
            z_next = world.step_depth(*dynamics.call_args_list[0].args)
        self.assertFalse(torch.equal(z_next, z_sync))
        self.assertTrue(torch.equal(dynamics.call_args_list[1].args[-1], z_next))
        for fn in (policy, oracle):
            self.assertEqual(fn.call_count, 2)
            self.assertTrue(torch.equal(fn.call_args_list[0].args[1], z_policy))
            self.assertTrue(torch.equal(fn.call_args_list[1].args[1], z_next))

    def test_continuous_clip_yaw_mat_q13(self):
        # Inverted forward projections must not become new yaw anchors.
        pitch = torch.linspace(0., 120., 2401).deg2rad()
        rotations = so3_exp(pitch[:, None] * torch.tensor([0., 1., 0.]))
        self.assertGreater(max_jump(yaw_mat(rotations)), 179.9)
        smooth = continuous_clip_yaw_mat(rotations)
        self.assertLess(max_jump(smooth), 1.)
        self.assertGreater(smooth[-1, 0, 0], .99999)

        # Wrap through +/-pi, with an unanchored prefix and suffix.
        z = torch.tensor([0., 0., 1.])
        y = torch.tensor([0., 1., 0.])
        yaw = torch.tensor([7., 170., 60., -170., 20.])
        tilt = torch.tensor([90., 0., 90., 0., 90.])
        path = so3_exp(yaw[:, None].deg2rad() * z) @ so3_exp(tilt[:, None].deg2rad() * y)
        target = torch.tensor([170., 170., 180., -170., -170.])
        safe = continuous_clip_yaw_mat(path)
        torch.testing.assert_close(safe, so3_exp(target[:, None].deg2rad() * z), rtol=0, atol=1e-6)
        sign = torch.tensor([1., -1., 1.])
        torch.testing.assert_close(continuous_clip_yaw_mat(sign[:, None] * path * sign),
                                   sign[:, None] * safe * sign, rtol=0, atol=1e-6)
        torch.testing.assert_close(continuous_clip_yaw_mat(path[::2]), so3_exp(yaw[::2, None].deg2rad() * z),
                                   rtol=0, atol=1e-6)

        motion = task_motion("box_carry", LIBRARY, self.robot, self.kin, "cpu", with_commands=True,
                             cmd_dim=10, safe_yaw_cmd=True)
        frames = torch.cat((motion.clip_start, motion.clip_end, (motion.root_R[:, 2, 2] < .35).nonzero().flatten()))
        goal = motion.goal(frames, 10)
        original = yaw_mat(motion.root_R)
        clips = motion.root_R.split(motion.clip_len.tolist())
        headings = [continuous_clip_yaw_mat(clip) for clip in clips]
        fixed = torch.cat(headings)
        self.assertTrue(torch.isfinite(fixed).all())
        orth_error = (fixed.mT @ fixed - torch.eye(3)).abs().max().item()
        self.assertLess(orth_error, 1e-6)
        self.assertLess((torch.linalg.det(fixed) - 1).abs().max().item(), 1e-6)
        reliable = (motion.root_R[:, 2, 2] >= .15) & (motion.root_R[:, :2, 0].norm(dim=-1) >= .15)
        error = (fixed[reliable] - original[reliable]).abs().max().item()
        self.assertLess(error, 1e-6)
        self.assertEqual(set(motion.clip_stage.tolist()), set(range(5)))
        jumps = [(max_jump(yaw_mat(clip)), max_jump(heading))
                 for stage, clip, heading in zip(motion.stages, clips, headings) if stage == "01_approach_lift"]
        self.assertEqual(len(jumps), 156)
        before, after = zip(*jumps)
        self.assertAlmostEqual(max(before), 101.78, delta=.02)
        self.assertLessEqual(max(after), 21.)
        self.assertEqual(sum(v > 30 for v in after), 0)
        print(f"Q13: {len(clips)} clips, orthogonality {orth_error:.2g}, reliable error {error:.2g}, "
              f"01 peak {max(before):.4f} -> {max(after):.4f} deg, >30 deg {sum(v > 30 for v in before)} -> 0, "
              f"synthetic peak {max_jump(smooth):.4f} deg")

        modes = motion.commands.mode_id
        default = CommandLib(motion, modes, cmd_dim=10)
        legacy = CommandLib(motion, modes, cmd_dim=10, safe_yaw_cmd=False)
        self.assertTrue(torch.equal(default.smooth_continuous, legacy.smooth_continuous))
        self.assertTrue(torch.equal(legacy.smooth_continuous[:, 2:], motion.commands.smooth_continuous[:, 2:]))
        self.assertFalse(torch.equal(legacy.smooth_vel, motion.commands.smooth_vel))
        for lib, heading in ((legacy, original), (motion.commands, fixed)):
            local = (heading[:, :2, :2] * motion.root_v[:, :2, None]).sum(-2)
            prefix = torch.cat([torch.cat((xy.new_zeros(1, 2), xy.cumsum(0, dtype=torch.float64).float()))
                                for xy in local.split(motion.clip_len.tolist())])
            self.assertTrue(torch.equal(lib._velocity_prefix[:, :2], prefix))
        self.assertTrue(torch.equal(goal, motion.goal(frames, 10)))
        self.assertTrue(torch.equal(original, yaw_mat(motion.root_R)))


if __name__ == "__main__":
    unittest.main()
