"""Record real carry evaluation poses and time-aligned, action-conditioned WM forecasts."""
import argparse
from pathlib import Path

import numpy as np
import torch

import blinkmimic.networks as networks
from blinkmimic.box_carry import task_motion, task_robot
from blinkmimic.carry_camera import CarryCamera
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, flatten_state, state_dim, unflatten_state
from blinkmimic.motion import CONTROL_DT
from blinkmimic.networks import Policy, WorldModel, policy_kwargs
from blinkmimic.rotations import mat_to_quat
from blinkmimic.tri_latent import CAUSAL_VARIANTS, TriLatentPolicy, tri_world_kwargs


def widths(args, key):
    return tuple(map(int, args[key].split(",")))


def pose(flat, joints):
    return torch.cat((flat[:, :7], flat[:, 13:13 + joints], flat[:, -13:-6]), 1)


def forecasts(wm, raw, actions, previous, z, xi, motion, steps, horizon, reference_at=None):
    """Start in the observed state at t-h. Only past commands enter the h simulated steps."""
    indices = torch.arange(motion.num_frames, device=raw.device)
    clip = motion.clip_id
    local = indices - motion.clip_start[clip]
    valid = local <= steps[clip]
    result = torch.full((len(raw), 14 + wm.num_j), float("nan"), device=raw.device)
    for h in range(horizon + 1):
        targets = indices[valid & (local.clamp_max(horizon) == h)]
        for end in targets.split(4096):
            if not len(end):
                continue
            start = end - h
            state = unflatten_state(raw[start], object_state=True)
            scene = motion.scenes[clip[start]]
            context = xi[clip[start]]
            latent = z[start] if z is not None else None
            for j in range(h):
                k = start + j
                if latent is None:
                    state = wm.step(state, actions[k], previous[k], context, scene)
                else:
                    reference = reference_at(k + 1) if reference_at is not None else None
                    state, _, latent = wm.step_latent(state, actions[k], previous[k], context, scene, latent, reference)
            result[end] = pose(flatten_state(state), wm.num_j)
    if not result[valid].isfinite().all():
        raise ValueError("Non-finite WM pose in a live rollout")
    return result


@torch.inference_mode()
def record(a):
    dev = "cuda:0"
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    actor_ck = load(a.actor)
    world_ck = actor_ck if a.actor == a.world else load(a.world)
    cfg, wc = actor_ck["args"], world_ck["args"]
    tri = cfg.get("policy_mode") == "tri_latent"
    if tri != (wc.get("policy_mode") == "tri_latent") or "wm" not in world_ck:
        raise ValueError("A compatible saved world model is required")
    networks.AMP_DTYPE = torch.bfloat16 if cfg.get("amp") == "bf16" else None
    robot = task_robot("g1", "box_carry")
    kin, layout = Kinematics(robot, dev), XiLayout(robot, dev)
    motion = task_motion("box_carry", cfg.get("motion_dir"), robot, kin, dev)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing)
    n, j, hist, goals = len(motion.names), robot.num_joints, cfg["hist"], cfg["goal_frames"]
    env = TrackingSim(make_sim(robot), n, robot, motion, mdp, dev, eval_mode=True)
    camera = CarryCamera(env, deduplicate_meshes=cfg.get("render_mesh_dedup") == "on") if tri else None
    world_variant = wc.get("tri_variant", "original")
    latent_world = tri and world_variant not in CAUSAL_VARIANTS
    expanded = latent_world and world_variant in ("expanded", "direct_body")
    if tri:
        pi = TriLatentPolicy(hist, cfg.get("tri_variant", "original"))
        if latent_world:
            # A separately saved WM uses its own encoders and running statistics.
            encoder = TriLatentPolicy(wc["hist"], world_variant).to(dev).eval()
            encoder.load_state_dict(world_ck["pi_live"] if "pi_live" in world_ck else world_ck["pi"])
    else:
        pi = Policy(mdp.obs_dim, motion.goal_dim(goals), j, hist=hist,
                    enc_hidden=widths(cfg, "enc_hidden"), dec_hidden=widths(cfg, "dec_hidden"),
                    **policy_kwargs(cfg, robot))
    pi.load_state_dict(actor_ck["pi"])
    pi = pi.to(dev).eval()
    wm = WorldModel(j, layout.dim, use_prev_action=robot.has_action_delay, hidden=widths(wc, "wm_hidden"),
                    structured=wc["wm_structured"], dt=CONTROL_DT, object_state=True,
                    **(tri_world_kwargs(world_variant, kin, wm_weights=world_ck["wm"]) if tri else {})).to(dev).eval()
    wm.load_state_dict(world_ck["wm"])
    ids = torch.arange(n, device=dev)
    env.reset(ids, motion.clip_start.clone())
    context = layout.normalize(env.xi).clone()
    frames = motion.num_frames
    raw = torch.full((frames, state_dim(j, True)), float("nan"), device=dev)
    raw[motion.clip_start] = flatten_state(env.state())
    commands = torch.empty((frames, j), device=dev)
    previous = torch.empty_like(commands)
    latent = torch.zeros((frames, wm.z_mean.numel()), device=dev) if latent_world else None
    steps = torch.zeros(n, dtype=torch.long, device=dev)
    history = None
    history_len = max(hist, wc["hist"]) if expanded else hist
    history_width = pi.body_dim if tri else mdp.obs_dim
    if expanded:
        history_width = max(history_width, encoder.body_dim)
    print(f"Recording actor {actor_ck['iteration']} / WM {world_ck['iteration']} on {n} motions", flush=True)
    while not env.done_eval.all():
        alive = ~env.done_eval.clone()
        obs, goal = env.observe(), motion.goal(env.f, goals)
        body = obs[:, :history_width]
        history = body[:, None].expand(-1, history_len, -1) if history is None else torch.cat((history[:, 1:], body[:, None]), 1)
        idx = env.f[alive]
        if tri:
            depth = camera.images()[0]
            x = pi.privileged(obs, goal)
            action = pi(history[:, -hist:, :pi.body_dim], depth, x).clamp(-20, 20)
            if expanded:
                wx = encoder.privileged(obs[alive], goal[alive])
                latent[idx] = encoder.encode_all(history[alive, -wc["hist"]:, :encoder.body_dim], depth[alive], wx)
            elif latent_world:
                latent[idx] = encoder.encode_depth(depth[alive])
        else:
            action = pi(history, goal)
        commands[idx] = action[alive]
        previous[idx] = env.a_prev[alive]
        out = env.step(action)
        raw[idx + 1] = out["s1"][alive]
        steps += alive.long()
        env.f = torch.minimum(env.f, motion.clip_end - 1)
    if not torch.equal(steps[~env.failed_eval], (motion.clip_len - 1)[~env.failed_eval]):
        raise ValueError("Incomplete successful rollout")
    reference_at = (lambda f: encoder.normalize_goal(motion.goal(f, wc["goal_frames"]))) if expanded else None
    prediction = forecasts(wm, raw, commands, previous, latent, context, motion, steps, a.horizon, reference_at)
    live = torch.arange(frames, device=dev) - motion.clip_start[motion.clip_id] <= steps[motion.clip_id]
    real = pose(raw, j)
    if not real[live].isfinite().all():
        raise ValueError("Non-finite observed pose")
    print(f"{int((~env.failed_eval).sum())}/{n} complete, {int(live.sum())} observed frames", flush=True)
    destination = Path(a.output)
    destination.mkdir(parents=True, exist_ok=True)
    data = dict(real=real, forecast=prediction, steps=steps, failed=env.failed_eval)
    for key, value in data.items():
        np.save(destination / (key + ".npy"), value.cpu().numpy())
    reference = torch.cat((motion.root_p, mat_to_quat(motion.root_R), motion.q,
                           motion.box_pos, mat_to_quat(motion.box_rot)), 1)
    np.save(destination / "reference.npy", reference.cpu().numpy())
    np.savez(destination / "clips.npz", names=motion.names, stages=motion.stages,
             starts=motion.clip_start.cpu(), lengths=motion.clip_len.cpu(), scenes=motion.scenes.cpu(),
             **motion.table_meta.arrays(),
             actor_iteration=actor_ck["iteration"], world_iteration=world_ck["iteration"], horizon=a.horizon)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor", type=Path)
    p.add_argument("world", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--horizon", type=int, default=8)
    args = p.parse_args()
    if args.horizon <= 0:
        p.error("--horizon must be positive")
    record(args)
