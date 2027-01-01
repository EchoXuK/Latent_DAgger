"""Shared closed-loop deployment runner for the zero-command and wrist probes."""

from pathlib import Path

import mujoco_warp as mjw
import torch
import warp as wp

from .box_carry import DEFAULT_MOTIONS, task_robot, task_motion
from .carry_camera import CarryCamera
from .causal_planner import SchemeBCausalPlanner
from .dr import DeploySensorBuffer, XiLayout
from .env import TrackingSim, make_sim
from .kinematics import Kinematics
from .mdp import MDP
from .tri_latent import TriLatentPolicy, init_depth_gate, policy_arch_options, step_depth_gate


def add_probe_arguments(parser):
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--motion_dir", type=Path, default=DEFAULT_MOTIONS.with_name("augmented_zero_stand_v2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--steps", type=int, help="short smoke-test horizon in control ticks")


class BoxSupport:
    """Reduce real contact forces on device, including signed vertical contributions from all robot links."""

    def __init__(self, env):
        self.env = env
        sim = env.sim
        self.ids = wp.from_torch(torch.arange(sim.wp_data.contact.geom.shape[0], device=env.device, dtype=torch.int32))
        self.forces = wp.zeros(self.ids.size, dtype=wp.spatial_vector, device=sim.wp_device)
        self.robot = torch.zeros(sim.mj_model.ngeom, dtype=torch.bool, device=env.device)
        self.robot[env.robot.indexing.geom_ids] = True
        names = [sim.mj_model.body(b).name for b in sim.mj_model.geom_bodyid]
        self.palm = torch.tensor([s.endswith(("_wrist_yaw_link", "_palm_link")) for s in names], device=env.device)

    def sample(self):
        env = self.env
        sim, box = env.sim, env.box_geom
        d = sim.wp_data
        with (wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)))
              if sim.wp_device.is_cuda else wp.ScopedDevice(sim.wp_device)):
            mjw.contact_force(sim.wp_model, d, self.ids, False, self.forces)
        pair = wp.to_torch(d.contact.geom).long()
        a, b = pair.unbind(1)
        other = torch.where(a == box, b, a).clamp(0, len(self.robot) - 1)
        mask = (wp.to_torch(self.ids) < wp.to_torch(d.nacon)[0]) & ((a == box) | (b == box)) & self.robot[other]
        force = wp.to_torch(self.forces)[:, :3]
        fz = (force * wp.to_torch(d.contact.frame)[:, :, 2]).sum(-1)
        normal = torch.where(self.palm[other], force[:, 0].clamp_min(0.), 0.)
        signal = torch.stack((torch.where(a == box, -fz, fz), normal), 1)
        world = wp.to_torch(d.contact.worldid).long().clamp(0, env.N - 1)
        return force.new_zeros((env.N, 2)).index_add_(0, world, torch.where(mask[:, None], signal, 0.))


class Deployment:
    def __init__(self, args, *, pushes):
        self.args = args
        dev = args.device
        ck = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False)
        cfg = ck["args"]
        arch = dict(v4_depth_encoder=bool(cfg.get("v4_depth_encoder", False)),
                    v4_actor_layernorm=bool(cfg.get("v4_actor_layernorm", False)))
        for key, enabled in policy_arch_options(ck["pi"]).items():
            if arch[key] != enabled:
                raise ValueError(f"checkpoint {key} contradicts its policy weights")
        self.is_teacher = cfg.get("student_mode", "off") == "off" and cfg.get("policy_mode") == "tri_latent"
        if self.is_teacher:
            self.goal_frames = cfg["goal_frames"]
            self.policy = TriLatentPolicy(cfg["hist"], cfg["tri_variant"], with_commands=False, **arch)
        else:
            if cfg.get("cmd_dim") != 10 or cfg.get("student_mode") not in ("shadow", "alternating"):
                raise ValueError("expected a 10D student or standalone teacher checkpoint")
            self.policy = TriLatentPolicy(cfg["hist"], cfg["tri_variant"], with_commands=True,
                                          predict_rel_root=cfg.get("predict_rel_root", False), cmd_dim=10, **arch)
        self.policy.load_state_dict(ck["pi"])
        self.policy.to(dev).eval()
        robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
        self.pushes = pushes
        self.robot = robot
        kin = Kinematics(robot, dev)
        self.motion = task_motion("box_carry", args.motion_dir, robot, kin, dev, with_commands=True, cmd_dim=10,
                                  safe_yaw_cmd=True)
        layout = XiLayout(robot, dev)
        self.mdp = MDP(kin, self.motion, torch.tensor(robot.default_joint_pos_list(), device=dev),
                       layout.dim, robot.sensing, xi_slices=layout.slices)

    def reset(self, clips, lengths, *, causal):
        args, robot = self.args, self.robot
        n, dev = len(clips), args.device
        env = self.env = TrackingSim(make_sim(robot), n, robot, self.motion, self.mdp, dev, eval_mode=True,
                                     randomize=True, eval_box_mass_range=(1., 3.))
        self.camera = CarryCamera(env, deduplicate_meshes=True)
        env.reset_eval_disturbances(args.seed, frames=self.motion.clip_start[clips], common_seed=args.seed,
                                    schedule_lengths=lengths.tolist())
        # Draw the identical startup and reset DR before disabling periodic disturbances.
        env.push_enabled &= self.pushes
        env.force_enabled &= self.pushes
        self.camera.reset_extrinsics()
        self.ends = self.motion.clip_end[clips]
        self.sensors = DeploySensorBuffer(robot.dr, n, self.policy.body_dim, dev)
        self.planner = (SchemeBCausalPlanner(self.mdp.kin, n, dev, noise=True, seed=args.seed)
                        if causal and not self.is_teacher else None)
        self.history = self.alpha = None
        self.support = BoxSupport(env)
        self.contacts = torch.zeros((n, 4), device=dev, dtype=torch.bool)

    @staticmethod
    def _no_tracking(state, frame, action, previous):
        return torch.zeros_like(frame, dtype=torch.float), torch.zeros_like(frame, dtype=torch.bool), None

    def step(self, **planner_args):
        env = self.env
        fresh = env.ep_step == 0
        full_obs = env.observe()
        obs = self.sensors.body_step(full_obs[:, :self.policy.body_dim], fresh)
        images = self.camera.images(with_targets=self.planner is not None)
        depth = self.sensors.depth_step(images[0], fresh)
        if self.history is None:
            self.history = obs[:, None].expand(-1, self.policy.hist, -1)
        self.history = torch.cat((self.history[:, 1:], obs[:, None]), 1)
        if self.is_teacher:
            cmd = None
            priv = self.policy.privileged(full_obs, self.motion.goal(env.f, self.goal_frames))
            action, finite = self.policy.eval_action(self.history, depth, priv, ~env.done_eval, None,
                                                     slice(None), False, return_raw_finite=True)
        else:
            cmd = (self.planner.command(env, images[-1], self.contacts, **planner_args) if self.planner is not None
                   else self.motion.commands.sample_cmd(env.f, train=False))
            if self.alpha is None:
                self.alpha = init_depth_gate(cmd)
            self.alpha = step_depth_gate(self.alpha, cmd)
            action, finite = self.policy.forward_deploy(self.history, depth, cmd, self.alpha, return_raw_finite=True)
        out = env.step_core(torch.where(finite[:, None], action, 0.), score=self._no_tracking)
        self.force_active = out.get("force_active")
        env.f = env.f.minimum(self.ends - 1)
        self.contacts = self.camera.contacts()
        return cmd, finite & torch.isfinite(out["s1"]).all(-1)
