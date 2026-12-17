"""Regression checks for the observation split, gradients, vision and episode boundaries."""

import argparse
import ast
import contextlib
import gc
import io
import json
import math
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from mjlab.scene import Scene

from blinkmimic import networks
from blinkmimic.alternating import (
    RUNGS, RUNG_STEPS, GateController, action_mse, cmd_domain_exit, command_lr, imagined_dagger,
    legacy_imagined_dagger, m3_result, passes_m3, soft_cmd_domain_exit, teacher_domain_after_step, track_survival,
)
from blinkmimic.box_carry import STAGES, box_features, task_robot
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.carry_gate import CarryGateProbe, stratified_gate_clips
from blinkmimic.carry_reset import (
    CarryResetNoise, _box_gap, apply_stage_reset_floor, cap_stage_focus, clamp_stage_reset_probs,
    inverse_sweep_weights, manipulation_bin_prior, stage_floor_targets, student_stage_bounds,
)
from blinkmimic.carry_task import CarryPhysicalStats, CarryStudentTask
from blinkmimic.cmd_gen import CommandMode, CommandState, mirror_cmd
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_scene_cfg
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MAX_STEP_REWARD, MDP, RewardCfg, flatten_state, unflatten_state
from blinkmimic.mirror import Mirror
from blinkmimic.motion import CONTROL_DT, MotionLib
from blinkmimic.networks import Critic, WorldModel, run_mlp
from blinkmimic.objective import actor_objective
from blinkmimic.optim import MuonAdam, adam_state_with_added_params, cosine_lr, slow_adam_group
from blinkmimic.rotations import mat_to_6d, mv3, so3_exp, yaw_mat
from blinkmimic.tri_latent import (
    BODY, BODY_WITH_ROOT, DEPTH_GEOMETRY_METRICS, P0_VARIANT, P1_VARIANT, P2_VARIANT, PRESENCE, PRIV,
    ReconstructionHeads, TriLatentPolicy, active_support_table, command_alignment, command_aux_loss, command_aux_target,
    depth_geometry_errors, expand_rel_root_rows, init_depth_gate, masked_mean, privileged, step_depth_gate, strip_rel_root,
    student_depth, tri_world_kwargs,
)
from blinkmimic.tri_training import (
    COMMAND_METRICS, TriLatentUpdates, command_parameters, frozen_command_modules, load_shadow_teacher,
    scaled_latent_losses, validate_command_optimizers, wm8_batch_stats,
)


def load_entrypoint_functions(module, names, **bindings):
    """Call the CLI's real functions without starting a simulator at import time."""
    path = Path(__file__).resolve().parents[1] / "src" / "blinkmimic" / f"{module}.py"
    functions = [node for node in ast.parse(path.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(functions) == len(names)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), bindings)
    return bindings


def check_networks(device, variant="original"):
    n = 4
    policy = TriLatentPolicy(10, variant).to(device)
    dec = ReconstructionHeads(10, variant).to(device)
    body = torch.randn(n, 10, BODY, device=device)
    image = torch.rand(n, 1, 18, 32, device=device)
    obs = torch.randn(n, 124, device=device)
    goal = torch.randn(n, 881, device=device)
    goal[:, 730] = torch.tensor([0, 1, 0, 1], device=device)
    priv = privileged(obs, goal)
    assert priv.shape[-1] == PRIV
    torch.testing.assert_close(priv[:, :6], obs[:, 93:99])
    torch.testing.assert_close(priv[:, 6:30], obs[:, 100:])
    torch.testing.assert_close(priv[:, 30:], goal)
    no_box = priv.clone()
    no_box[:, PRESENCE] = 0
    altered = no_box.clone()
    altered[:, 6:30] += 33
    altered[:, PRESENCE + 1:] -= 17
    torch.testing.assert_close(policy(body, image, no_box), policy(body, image, altered))
    for loss, encoder, decoder in zip(dec.losses(policy, body, body, priv, priv, image, image),
            (policy.body_encoder, policy.priv_encoder, policy.depth_encoder), (dec.body, dec.priv, dec.depth)):
        policy.zero_grad(set_to_none=True)
        dec.zero_grad(set_to_none=True)
        loss.backward()
        for module in (encoder, decoder):
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
            assert sum(p.grad.abs().sum() for p in module.parameters()) > 0
        assert all(p.grad is None for p in policy.actor.parameters())
    policy.zero_grad(set_to_none=True)
    assert all(t.isfinite() for t in dec.losses(policy, body, body, no_box, altered, image, image))
    if variant == "expanded":
        assert sum(p.numel() for p in policy.parameters()) == 10_956_173
        check_expanded(policy, body, image, obs, goal)
        return

    # Exercise the actual imagination step. A nonzero last layer gives both recurrent paths a Jacobian at initialization.
    wm = WorldModel(29, 30, hidden=(64,), object_state=True, visual_dim=32, structured=True).to(device)
    torch.nn.init.normal_(wm.net[-1].weight, std=.015)
    for module in (policy.body_encoder, policy.priv_encoder, wm):
        module.requires_grad_(False)
    scene = torch.zeros(n, 10, device=device)
    scene[:, 0] = goal[:, 730]
    scene[:, 1:4] = .15
    class Motion:
        def scene(self, f):
            return scene
    class MDP:
        def obs(self, S, a, xi, f):
            return torch.cat((S[4], S[5], S[2], S[3], a, obs[:, BODY:]), -1)
        def add_noise(self, x):
            return x
    tri = object.__new__(TriLatentUpdates)
    tri.policy, tri.world, tri.motion, tri.mdp = policy, wm, Motion(), MDP()
    vec = torch.zeros(n, 3, device=device)
    R = torch.eye(3, device=device).expand(n, -1, -1)
    q = body[:, -1, :29]
    S = (vec, R, vec, vec, q, q * 0, vec, R, vec, vec)
    hist = body.detach().requires_grad_()
    current = obs.detach().requires_grad_()
    xi = torch.zeros(n, 30, device=device)
    f = torch.zeros(n, dtype=torch.long, device=device)
    z = policy.encode_depth(image).detach().requires_grad_()
    S1, a1, h1, o1, z1, f1 = tri._imagine_step(S, hist, current, z, q, f, xi, xi, goal)
    g = torch.autograd.grad(a1.sum(), (hist, current, z), allow_unused=True, retain_graph=True)
    assert g[0].abs().sum() > 0 and g[1][:, BODY:].abs().sum() > 0 and g[2] is None
    S2, a2, *_ = tri._imagine_step(S1, h1, o1, z1, a1, f1, xi, xi, goal)
    assert torch.autograd.grad(a2.sum(), z1, allow_unused=True, retain_graph=True)[0] is None
    through_z = torch.autograd.grad(S2[4].sum(), z1, retain_graph=True)[0]
    through_a = torch.autograd.grad(a2.sum(), a1, retain_graph=True)[0]
    assert through_z.abs().sum() > 0 and through_a.abs().sum() > 0
    S2[4].mean().backward()
    assert all(p.grad is None for m in (policy.body_encoder, policy.priv_encoder, policy.depth_encoder, wm) for p in m.parameters())
    assert sum(p.grad.abs().sum() for p in policy.actor.parameters()) > 0
    if device.startswith("cuda"):
        with torch.no_grad():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = policy(body, image, priv)
            image.mul_(.5)
            graph.replay()
            torch.testing.assert_close(captured, policy(body, image, priv))
    print("OK: 93+911 split, no-box mask, three reconstructions, actor and recurrent dynamics gradients")


def check_expanded(policy, body, image, obs, goal):
    n, hist, _ = body.shape
    device, k = body.device, 3
    wm = WorldModel(29, 30, hidden=(64,), object_state=True, structured=True, **tri_world_kwargs("expanded")).to(device)
    vec, q = body[:, 0, :3] * 0, body[:, 0, :29]
    R = torch.eye(3, device=device).expand(n, -1, -1)
    state = (vec, R, vec, vec, q, q * 0, vec, R, vec, vec)
    flat = flatten_state(state)[:, None].expand(-1, k, -1)
    xi = torch.zeros(n, 30, device=device)
    scenes = torch.zeros(n, 10, device=device)
    f = torch.arange(n * k, device=device).view(n, k) + 20
    valid = torch.ones(n, k, device=device)
    valid[0, 1:] = 0
    goal_at = lambda frame, _: goal[frame % n]
    # Preserve the true six measured relative-orientation values before appending the 25 box features.
    append_box = lambda measured, S, frame: torch.cat((measured, obs[frame % n, 99:]), -1)
    tri = object.__new__(TriLatentUpdates)
    tri.expanded, tri.policy, tri.world = True, policy, wm
    tri.motion = SimpleNamespace(goal=goal_at, scene=lambda frame: scenes)
    tri.mdp = SimpleNamespace(with_box_features=append_box)
    tri.args = SimpleNamespace(hist=hist, depth_chunk=3, goal_frames=10)
    history = torch.cat((body, obs[:, None, BODY:99].expand(-1, hist, -1)), -1)
    next_measured = torch.randn(n, k, 99, device=device)
    images = torch.rand(n, k, *image.shape[1:], device=device)
    w = dict(s=flat, s1=flat, f=f, mask=valid, depth0=image, depth1=images,
             measured_history=history, measured1=next_measured)
    z, targets, var, refs = tri._latent_targets(w)
    assert not targets.requires_grad and not z.requires_grad
    torch.testing.assert_close(var, targets[valid.bool()].var(0, unbiased=False))
    for j in range(k):
        f1 = f[:, j] + 1
        history = torch.cat((history[:, 1:], next_measured[:, j:j + 1]), 1)
        goal1 = goal_at(f1, 10)
        obs1 = append_box(next_measured[:, j], state, f1)
        expected = policy.encode_all(history[..., :BODY], images[:, j], privileged(obs1, goal1))
        torch.testing.assert_close(targets[:, j], expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(refs[:, j], policy.normalize_priv(privileged(obs1, goal1))[:, 30:])

    altered = targets.clone()
    altered[~valid.bool()] += 100
    torch.testing.assert_close(var, wm.update_latent_stats(altered, z, valid))
    _, _, predicted = wm.step_latent(state, q, q, xi, scenes, z, refs[:, 0])
    torch.testing.assert_close(predicted, z)
    dims = policy.latent_dims
    losses = scaled_latent_losses(predicted[:, None].expand_as(targets), targets, var, valid, dims)
    torch.testing.assert_close(losses, scaled_latent_losses(predicted[:, None].expand_as(targets), altered, var, valid, dims))
    for i, loss in enumerate(losses):
        wm.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        grad = wm.dynamics_head.weight.grad[wm.out_dim + 4:]
        branches = [grad[:dims[0]], grad[dims[0]:], wm.priv_delta[-1].weight.grad]
        assert [bool(g.abs().sum() > 0) for g in branches] == [j == i for j in range(3)]
    assert all(p.grad is None for p in policy.parameters())

    wm.zero_grad(set_to_none=True)
    torch.nn.init.normal_(wm.dynamics_head.weight, std=.02)
    torch.nn.init.normal_(wm.priv_delta[-1].weight, std=.02)
    wm.requires_grad_(False)
    z = z.requires_grad_()
    s1, a1, z1 = tri._imagine_expanded(state, z, z.detach(), q, xi, scenes, refs[:, 0])
    _, _, alternative = wm.step_latent(state, a1, q, xi, scenes, z, refs[:, 0] + 1)
    torch.testing.assert_close(alternative[:, :sum(dims[:2])], z1[:, :sum(dims[:2])])
    assert (alternative[:, -dims[2]:] - z1[:, -dims[2]:]).abs().sum() > 0
    s2, a2, _ = tri._imagine_expanded(s1, z1, z1.detach(), a1, xi, scenes, refs[:, 1])
    assert torch.autograd.grad(a2.sum(), z1, allow_unused=True, retain_graph=True)[0] is None
    assert torch.autograd.grad(s2[4].sum(), z1, retain_graph=True)[0].abs().sum() > 0
    s2[4].mean().backward()
    assert sum(p.grad.abs().sum() for p in policy.actor.parameters()) > 0
    for m in (wm, policy.body_encoder, policy.depth_encoder, policy.priv_encoder):
        assert all(p.grad is None for p in m.parameters())

    for encoder in (policy.body_encoder, policy.priv_encoder):
        encoder.requires_grad_(False)
    policy.zero_grad(set_to_none=True)
    # Keep robot, object and previous-action contributions differentiable in the test sensor.
    def observation(S, a, xi, frame):
        return torch.cat((S[4], S[5], S[2], S[3], a, S[0], S[6], obs[:, 99:]), -1)

    tri.mdp = SimpleNamespace(obs=observation, add_noise=lambda value: value)
    s1, a1, z1 = tri._imagine_expanded(state, z, z.detach(), q, xi, scenes, refs[:, 0])
    f1 = f[:, 0] + 1
    goal1 = goal_at(f1, 10)
    next_hist, actor_input = tri._reencode_actor_input(s1, body, a1, xi, f1, goal1, z1)
    sensor = observation(s1, a1, xi, f1)
    torch.testing.assert_close(next_hist, torch.cat((body[:, 1:], sensor[:, None, :BODY]), 1))
    b, d, p = actor_input.split(dims, -1)
    expected_b, expected_p = policy.vectors(next_hist, privileged(sensor, goal1))
    for actual, expected in zip((b, d, p), (expected_b, z1[:, dims[0]:sum(dims[:2])], expected_p)):
        torch.testing.assert_close(actual, expected)
    assert torch.autograd.grad(b.sum(), a1, retain_graph=True)[0].abs().sum() > 0
    assert torch.autograd.grad(p.sum(), s1[0], retain_graph=True)[0].abs().sum() > 0
    s2, a2, _ = tri._imagine_expanded(s1, z1, actor_input, a1, xi, scenes, refs[:, 1])
    assert torch.autograd.grad(a2.sum(), z1, allow_unused=True, retain_graph=True)[0] is None
    assert torch.autograd.grad(a2.sum(), a1, retain_graph=True)[0].abs().sum() > 0
    recurrent_grad = torch.autograd.grad(s2[4].sum(), z1, retain_graph=True)[0]
    assert all(part.abs().sum() > 0 for part in recurrent_grad.split(dims, -1))
    a2.mean().backward()
    assert sum(p.grad.abs().sum() for p in policy.actor.parameters()) > 0
    for m in (wm, policy.body_encoder, policy.depth_encoder, policy.priv_encoder):
        assert all(p.grad is None for p in m.parameters())
    print("OK: three residual targets, independent WM recurrence, reencoded actor feedback and frozen-encoder gradients")


def check_replay(device):
    buf = ReplayBuffer(5, 2, device, 29, 30, object_state=True, tri_latent=True)
    buf.use_device_ptr(device_size=True)
    for i in range(8):
        row = {k: torch.zeros_like(v[0]) for k, v in buf.data.items()}
        for key in ("f", "measured", "depth"):
            row[key].fill_(i)
        row["ep_step"].fill_(i if i < 5 else i - 5)
        row["cut"].fill_(i == 4)
        row["eligible"][:] = i == 6
        row["depth1"].fill_(i + .5)
        row["clean1"].fill_(i + .25)
        buf.add(row)
    s, h = buf.eligible_starts(32, 4)
    assert (s["f"] == 6).all() and (s["depth"] == 6).all()
    torch.testing.assert_close(h["measured"][0, :, 0], torch.tensor([5, 5, 5, 6], device=device).float())
    _, h = buf.starts_at(torch.tensor([0], device=device), torch.tensor([1], device=device), 4)
    assert (h["f"] == 3).all()
    w = buf.sample_windows(384, 3)
    torch.testing.assert_close(w["depth0"][:, 0, 0, 0].long(), w["f"][:, 0])
    torch.testing.assert_close(w["depth1"][:, :, 0, 0, 0].float(), w["f"] + .5)
    torch.testing.assert_close(w["clean1"][:, 0, 0, 0].float(), w["f"].flatten()[:512] + .25)
    crossed = w["f"][:, 0] == 4
    assert crossed.any() and (w["mask"][crossed, 1:] == 0).all()
    print("OK: ring wrap, replay eligibility, reset history, terminal image pairs and rollout masks")

    buf = ReplayBuffer(9, 1, device, 29, 30, object_state=True, tri_latent=True, tri_variant="expanded")
    buf.use_device_ptr(device_size=True)
    for i in range(13):
        row = {k: torch.zeros_like(v[0]) for k, v in buf.data.items()}
        for key in ("f", "measured", "ep_step"):
            row[key].fill_(i if key != "ep_step" or i < 9 else i - 9)
        row["measured1"].fill_(i + .5)
        row["cut"].fill_(i == 8)
        row["eligible"].fill_(True)
        buf.add(row)
    w = buf.sample_windows(128, 3, hist=4)
    start = w["f"][:, 0]
    expected = start[:, None] - torch.arange(3, -1, -1, device=device)
    expected = torch.where(start[:, None] >= 9, expected.clamp_min(9), expected)
    torch.testing.assert_close(w["measured_history"][..., 0], expected.float())
    torch.testing.assert_close(w["measured1"][..., 0], w["f"].float() + .5)
    assert (w["mask"][start == 8] == torch.tensor([1, 0, 0], device=device)).all()
    s, _ = buf.eligible_starts(128, 4)
    assert (s["f"] >= 7).all()
    print("OK: expanded windows preserve terminal measurements and exclude overwritten body history")


def check_direct_body(device):
    from blinkmimic.box_carry import box_features
    from blinkmimic.mirror import Mirror
    from blinkmimic.robot import get_robot
    from blinkmimic.optim import MuonAdam

    n, k = 6, 3
    pi = TriLatentPolicy(10, "direct_body").to(device)
    wm = WorldModel(29, 30, hidden=(64, 64, 64), object_state=True, structured=True,
                    **tri_world_kwargs("direct_body")).to(device)
    dec = ReconstructionHeads(10, "direct_body").to(device)
    assert not hasattr(pi, "body_encoder") and not hasattr(dec, "body")
    assert pi.actor[0].in_features == 1250 and wm.z_mean.numel() == 320
    mirror = Mirror(get_robot("g1"), {"joint_offset": slice(1,30), "com": slice(30,33)}, device)
    goal = torch.randn(n, 881, device=device)
    goal[:, 730] = torch.arange(n, device=device) % 2
    torch.testing.assert_close(mirror.goal(mirror.goal(goal)), goal)
    scenes = torch.randn(n, 10, device=device)
    scenes[:, 0] = goal[:, 730]
    hist = torch.randn(n, 10, 93, device=device) * .1
    obs = torch.randn(n, 124, device=device)
    priv = privileged(obs, goal)
    image = torch.rand(n, 1, 18, 32, device=device)
    features = torch.cat((pi.body_norm(hist).flatten(1), pi.encode_all(None, image, priv)), -1)
    torch.testing.assert_close(pi(hist, image, priv), pi.command(features, hist[:, -1]))
    torch.testing.assert_close(pi(hist, image, priv) - networks.run_mlp(pi.actor, features), hist[:, -1, :29] / pi.action_scale)

    v = torch.randn(n, 3, device=device)
    rot = torch.eye(3, device=device).expand(n, -1, -1)
    q = hist[:, -1, :29].clone()
    roll = torch.linspace(1.4, 1.8, n, device=device)
    c, s = roll.cos(), roll.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    box_rot = torch.stack((one, zero, zero, zero, c, -s, zero, s, c), -1).reshape(n, 3, 3)
    state = (v, rot, v, v, q, q, v, box_rot, v, v)
    flat = flatten_state(state)
    reflected = mirror.state(state)
    reflected_flat = mirror.flat_state(flat)
    torch.testing.assert_close(reflected[7][:, 2, 1], box_rot[:, 2, 1], atol=0, rtol=0)
    torch.testing.assert_close(unflatten_state(reflected_flat, object_state=True)[7], reflected[7])
    torch.testing.assert_close(mirror.flat_state(reflected_flat), flat, atol=0, rtol=0)
    absent = torch.zeros(n, dtype=torch.bool, device=device)
    torch.testing.assert_close(mirror.flat_state(flat, absent)[..., -10:-6], flat[..., -10:-6])
    box_goal = goal[:, 731:].unflatten(-1, (10, 15))
    box_goal[..., 3:9] = mat_to_6d(box_rot)[:, None, :]
    goal_rotation = mirror.goal(goal)[:, 731:].unflatten(-1, (10, 15))[..., 3:9]
    torch.testing.assert_close(goal_rotation, mat_to_6d(reflected[7])[:, None].expand_as(goal_rotation))
    tri = object.__new__(TriLatentUpdates)
    tri.policy, tri.world, tri.mirror = pi, wm, mirror
    tri.args = SimpleNamespace(depth_chunk=4, goal_frames=10)
    f = torch.arange(n*k, device=device).view(n,k)
    goal_at = lambda frame, _: goal[frame % n].clone()
    tri.motion = SimpleNamespace(goal=goal_at, scene=lambda frame: scenes.clone())
    xi = torch.randn(n,k,33,device=device)
    images = torch.rand(n,k,1,18,32,device=device)
    relative = torch.randn(n,k,6,device=device)
    w = dict(s=flat[:,None].expand(-1,k,-1).clone(), f=f, xi=xi, a=q[:,None].expand(-1,k,-1).clone(),
             a_prev=q[:,None].expand(-1,k,-1).clone(), s1=flat[:,None].expand(-1,k,-1).clone(),
             contact=torch.zeros(n,k,4,device=device,dtype=torch.bool),
             relative0=relative[:,0].clone(), relative1=relative.clone(), mask=torch.ones(n,k,device=device),
             depth0=image, depth1=images)
    w["mask"][0,-1] = 0
    _, oriented, z, refs, targets, var = tri.direct_window(w, True)
    assert not targets.requires_grad and not z.requires_grad
    for i in range(n):
        st = tuple(t[i:i+1] for t in state)
        sc = scenes[i:i+1]
        if i % 2:
            st, sc = mirror.state(st, sc[:, 0].bool()), mirror.box_scene(sc)
        for j in range(k):
            g = goal_at(f[i:i+1,j]+1, 10)
            rel = relative[i:i+1,j]
            if i % 2:
                g, rel = mirror.goal(g), rel*mirror.rotation6
            x = torch.cat((rel, box_features(st, sc)[:,1:], g), -1)
            torch.testing.assert_close(targets[i:i+1,j], pi.encode_all(None,images[i:i+1,j],x), atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(refs[i:i+1,j], pi.normalize_goal(g))
    torch.testing.assert_close(var, targets[w["mask"].bool()].var(0,unbiased=False))
    if torch.device(device).type == "cuda":
        # Include gathering, both transforms and the detached sensor targets in a real captured graph.
        graph = torch.cuda.CUDAGraph()
        static = {name: value.clone() for name, value in w.items()}
        with torch.cuda.graph(graph):
            _, _, _, captured_ref, captured_target, _ = tri.direct_window(static, targets=True)
        graph.replay()
        expected = {name: value.clone() for name, value in w.items()}
        _, _, _, eager_ref, eager_target, _ = tri.direct_window(expected, targets=True)
        torch.testing.assert_close(captured_target, eager_target)
        torch.testing.assert_close(captured_ref, eager_ref)
    opt_wm = MuonAdam(torch.nn.ModuleList((wm,pi.priv_encoder,pi.depth_encoder,dec)),
                      [torch.nn.Sequential(wm.net,wm.dynamics_head)], lr=.0004, fused=False)
    opt_pi = MuonAdam(pi.actor, [pi.actor], lr=.0004, fused=False)
    params = lambda opt: {id(p) for group in opt.param_groups for p in group["params"]}
    assert params(opt_pi) == {id(p) for p in pi.actor.parameters()} and not params(opt_pi) & params(opt_wm)
    assert len(opt_wm.muon.param_groups[0]["params"]) == 2
    loss_p, loss_d = dec.sensor_losses(pi, priv, priv, image, image)
    (loss_p + loss_d).backward()
    assert all(p.grad is not None for m in (pi.priv_encoder, pi.depth_encoder) for p in m.parameters())
    assert all(p.grad is None for p in pi.actor.parameters())
    pi.zero_grad(set_to_none=True)
    for head in (wm.dynamics_head, wm.priv_delta[-1]):
        torch.nn.init.normal_(head.weight, std=.01)
    for module in (wm, pi.priv_encoder, pi.depth_encoder):
        module.requires_grad_(False)
    tri.mdp = SimpleNamespace(add_noise=lambda o:o, obs=lambda s,a,xi,f: torch.cat(
        (s[4],s[5],s[2],s[3],a,obs[:,93:]),-1))
    context = torch.zeros(n,30,device=device)
    st1,a1,z1,_ = tri._direct_step(state,z,features.detach(),hist[:,-1],q,context,oriented,refs[:,0])
    history, x1 = tri._reencode_actor_input(st1,hist,a1,context,f[:,0]+1,goal,z1)
    st2,a2,_,_ = tri._direct_step(st1,z1,x1,history[:,-1],a1,context,oriented,refs[:,1])
    assert torch.autograd.grad(a2.sum(),z1,allow_unused=True,retain_graph=True)[0] is None
    assert torch.autograd.grad(a2.sum(),a1,retain_graph=True)[0].abs().sum() > 0
    gz = torch.autograd.grad(st2[4].sum(),z1,retain_graph=True)[0]
    assert all(g.abs().sum() > 0 for g in gz.split((64,256),-1))
    a2.sum().backward()
    assert all(p.grad is None for m in (wm,pi.depth_encoder,pi.priv_encoder) for p in m.parameters())
    assert any(p.grad is not None for p in pi.actor.parameters())
    print("OK: direct-body targets, box local up through state and goal mirroring, parameter ownership and recurrent gradients")


def check_shadow_gradients(device):
    teacher = TriLatentPolicy(10, "direct_body").to(device).eval()
    base = TriLatentPolicy(10, "direct_body").to(device)
    base.load_state_dict(teacher.state_dict(), strict=True)
    student = TriLatentPolicy(10, "direct_body", with_commands=True).to(device)
    missing, unexpected = student.load_state_dict(teacher.state_dict(), strict=False)
    assert not unexpected and set(missing) == {key for key in student.state_dict() if key.startswith("cmd_")}
    teacher.requires_grad_(False)
    for module in (student.actor, student.priv_encoder, student.depth_encoder):
        module.requires_grad_(False)
    heads = ReconstructionHeads(10, "direct_body", with_commands=True).to(device)
    body = torch.randn(4, 10, BODY, device=device, requires_grad=True)
    depth = torch.rand(4, 1, 18, 32, device=device)
    cmd = torch.cat((torch.randn(4, 3, device=device), torch.eye(4, device=device)), -1)
    priv = torch.randn(4, PRIV, device=device)
    priv[:, PRESENCE] = 1
    _, _, _, _, depth_cosine = command_alignment(student, teacher, body, depth, cmd, priv, 1.0)
    torch.testing.assert_close(depth_cosine, torch.ones_like(depth_cosine))
    with torch.no_grad():
        student.depth_encoder[-1].bias.add_(2)
        student.body_norm.mean.add_(0.5)
    depth_latent = student.encode_depth(depth).requires_grad_()
    z_b, latent, cosine, action, depth_cosine = command_alignment(student, teacher, body, depth, cmd, priv, 1.0)
    with torch.no_grad():
        teacher_action = teacher(body, depth, priv).clamp(-20, 20)
        student_action = student.forward_deploy(body, depth, cmd)
        incorrect_teacher = teacher.act_encoded(body, depth_latent, priv).clamp(-20, 20)
        torch.testing.assert_close(action, (student_action - teacher_action).square().mean(-1))
        assert (action - (student_action - incorrect_teacher).square().mean(-1)).abs().max() > 1e-4
        assert (depth_cosine < 0.5).all()
    box = torch.zeros(4, 25, device=device)
    box[:3, 0] = 1
    box[:, 4] = 1
    box[:, 22] = torch.tensor([0.7, -0.3, 1.6, 0.75], device=device)
    visible = torch.tensor([True, False, False, False], device=device)
    no_valid = torch.zeros_like(visible)
    contact = torch.zeros(4, 4, device=device)
    auxiliary = command_aux_loss(run_mlp(heads.cmd_aux_head, z_b), box, visible, contact, no_valid)
    (latent.mean() + 8 * action.mean() + .3 * auxiliary).backward()
    assert all(p.grad is not None for module in (student.cmd_encoder, heads.cmd_aux_head) for p in module.parameters())
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for module in (student.depth_encoder, student.actor, student.priv_encoder, heads.depth_box_head)
               for p in module.parameters())
    assert body.grad is None and cosine.shape == (4,)
    body_grad, depth_grad = torch.autograd.grad(student.encode_cmd(body, depth_latent, cmd).sum(),
                                              (body, depth_latent), allow_unused=True)
    assert body_grad.abs().sum() > 0 and depth_grad is None
    command_grads = [p.grad.clone() for p in student.cmd_encoder.parameters()]
    heights = torch.zeros(4, device=device)
    pred = run_mlp(heads.depth_box_head, depth_latent.detach())
    errors, valid = depth_geometry_errors(pred, box, visible, ~no_valid, heights, heights, ~no_valid, .01)
    assert valid.sum(0).tolist() == [4, 1, 1, 1, 1]
    assert torch.isfinite(errors).all()
    all_masked, valid_masked = depth_geometry_errors(pred, box, no_valid, no_valid, heights, heights, ~no_valid, .01)
    assert masked_mean(all_masked, valid_masked)[1:].eq(0).all()
    tri = object.__new__(TriLatentUpdates)
    tri.policy, tri.decoders, tri.teacher = student, heads, teacher
    tri.depth_cosine = depth.new_zeros(())
    tri.depth_metrics = depth.new_zeros(2 * len(DEPTH_GEOMETRY_METRICS) + 1)
    foreground = torch.zeros_like(depth, dtype=torch.uint8)
    _, geometry = tri._depth_supervision(depth, depth, box, visible, foreground, ~no_valid, heights, heights, ~no_valid)
    torch.testing.assert_close(tri.depth_cosine, depth_cosine.mean())
    geometry.backward()
    assert all(p.grad is not None for p in heads.depth_box_head.parameters())
    assert all(p.grad is None for module in (student.depth_encoder, heads.priv, heads.depth) for p in module.parameters())
    for p, reference in zip(student.cmd_encoder.parameters(), command_grads):
        torch.testing.assert_close(p.grad, reference, atol=0, rtol=0)
    with torch.no_grad(), patch.object(student, "encode_priv", side_effect=AssertionError("privileged input in inference")):
        taken = student.forward_deploy(body, depth, cmd)
        assert taken.shape == (4, 29) and taken.isfinite().all() and taken.abs().max() <= 20
    print("OK: true teacher action, depth cosine, independent probe gradients and privileged-free deployment")


def check_teacher_only_command_updates(device):
    teacher = TriLatentPolicy(10, "direct_body").to(device).eval().requires_grad_(False)
    policy = TriLatentPolicy(10, "direct_body", with_commands=True).to(device).requires_grad_(False)
    policy.cmd_encoder.requires_grad_(True)
    decoders = ReconstructionHeads(10, "direct_body", with_commands=True).to(device)
    tri = object.__new__(TriLatentUpdates)
    tri.policy, tri.teacher, tri.decoders = policy, teacher, decoders
    tri.command_scale = torch.ones(256, device=device)
    tri.command_metrics = tri.command_scale.new_zeros(len(COMMAND_METRICS))
    tri.args = SimpleNamespace(wm_batch=2, hist=10)
    tri.command_supervision = tri._command_supervision
    tri._command_labels = lambda sample: (sample["box"], sample["priv"])
    body = torch.randn(2, 10, BODY, device=device)
    depth = torch.rand(2, 1, 18, 32, device=device)
    cmd = torch.rand(2, 7, device=device)
    priv = torch.randn(2, PRIV, device=device)
    box = torch.zeros(2, 25, device=device)
    box[:, 0] = 1.
    visible = torch.ones(2, dtype=torch.bool, device=device)
    contact = torch.ones(2, 4, dtype=torch.bool, device=device)
    teacher_rows = torch.tensor([True, False], device=device)
    tensors = (body, depth, cmd, priv, box, visible, contact, visible)
    expected = tri._command_supervision(*(x[:1] for x in tensors))
    for tensor in (body, depth, cmd, priv, box):
        tensor[1] = float("nan")
    actual = tri._command_supervision(*tensors, sample_mask=teacher_rows)
    torch.testing.assert_close(actual, expected)
    sample = dict(body=body, depth=depth, cmd=cmd, priv=priv, box=box, visible=visible,
                  contact0=contact, ep_step=visible.long(), is_student=~teacher_rows)
    replay = SimpleNamespace(sample_commands=lambda *_, **__: sample)
    params = list(policy.cmd_encoder.parameters()) + list(decoders.cmd_aux_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0., fused=torch.device(device).type == "cuda")
    tri.fit_cmd(replay, optimizer, params)
    before = [p.detach().clone() for p in params]
    sample["is_student"].fill_(True)
    tri.fit_cmd(replay, optimizer, params)
    torch.testing.assert_close(params, before, rtol=0, atol=0)
    assert tri.command_metrics.count_nonzero() == 0
    assert all(state["step"].item() == 1 for state in optimizer.state.values())
    print("OK: command supervision excludes B observations and all-B batches preserve optimizer state")


def check_geometry_symmetry(device):
    box = torch.zeros(5, 25, device=device)
    box[:, 0] = 1
    box[:, 4] = box.new_tensor([1, -1, 0, 0, 1])
    box[2:4, 6] = 1
    box[:, 16], box[:, 18] = .15, .20
    box[2, 18] = .154
    box[:, 22] = .5
    box[:, 24] = .3
    pred = box.new_zeros((5, 10))
    pred[:, 4] = 1
    pred[:, 9] = .61
    visible = torch.tensor([True, True, True, True, False], device=device)
    table_visible = torch.tensor([True, False, True, True, True], device=device)
    placing = torch.tensor([True, True, False, True, True], device=device)
    errors, valid = depth_geometry_errors(pred, box, visible, table_visible, box.new_full((5,), .5),
                                          box.new_full((5,), .2), placing, .01)
    torch.testing.assert_close(errors[:, 2], box.new_tensor([0., 0., 0., 1., 0.]))
    assert valid[:, 2].tolist() == [True, True, True, True, False]
    assert valid[:, 4].tolist() == [True, False, False, True, True]
    torch.testing.assert_close(errors[:, 4], box.new_zeros(5))
    print("OK: box yaw symmetry and support height gated by phase and table sight")


@torch.no_grad()
def check_model_b_body_and_depth(device):
    device = torch.device(device)
    policy = TriLatentPolicy(10, P2_VARIANT).to(device)
    mirror = Mirror(task_robot("g1", "box_carry"), {}, device)
    body = torch.randn(3, 10, BODY, device=device)
    rotation = so3_exp(torch.randn(3, 10, 3, device=device))
    body_with_root = torch.cat((body, mat_to_6d(rotation)), -1)
    expected_identity = body.new_tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    torch.testing.assert_close(policy.rel_root_identity6, expected_identity, atol=0, rtol=0)
    assert "rel_root_identity6" not in policy.state_dict()
    torch.testing.assert_close(expected_identity * mirror.rotation6, expected_identity, atol=0, rtol=0)

    student_body = policy.student_body_with_identity(body)
    assert student_body.shape == (3, 10, BODY_WITH_ROOT)
    assert policy.body_norm(student_body).flatten(1).shape[-1] + 64 + 256 == policy.actor[0].in_features == 1310
    torch.testing.assert_close(student_body[..., BODY:], expected_identity.expand(3, 10, -1), atol=0, rtol=0)
    poisoned_body = body_with_root.clone()
    poisoned_body[..., BODY:].fill_(float("nan"))
    torch.testing.assert_close(strip_rel_root(poisoned_body), body, atol=0, rtol=0)
    torch.testing.assert_close(policy.student_body_with_identity(poisoned_body), student_body, atol=0, rtol=0)

    for history in (body, body_with_root):
        torch.testing.assert_close(mirror.carry_body(mirror.carry_body(history)), history, atol=0, rtol=0)
    reflected = mirror.carry_body(body_with_root)
    torch.testing.assert_close(strip_rel_root(reflected), mirror.carry_body(body), atol=0, rtol=0)
    torch.testing.assert_close(reflected[..., BODY:], mat_to_6d(mirror.M @ rotation @ mirror.M), atol=0, rtol=0)
    torch.testing.assert_close(mirror.carry_body(student_body), policy.student_body_with_identity(reflected),
                               atol=0, rtol=0)

    cmd = body.new_tensor([[0.5, 0.2, -0.3, 1, 0, 0, 0],
                           [0.2, -0.3, 0.4, 0, 1, 0, 0],
                           [0.0, 0.1, -0.2, 0, 0, 0, 1]])
    depth = torch.randn(3, 64, device=device)
    alpha = body.new_tensor([[0.3], [0.8], [1.0]])
    reflected_cmd = mirror_cmd(cmd)
    torch.testing.assert_close(mirror_cmd(reflected_cmd), cmd, atol=0, rtol=0)
    torch.testing.assert_close(init_depth_gate(reflected_cmd), init_depth_gate(cmd), atol=0, rtol=0)
    torch.testing.assert_close(student_depth(depth, reflected_cmd), student_depth(depth, cmd), atol=0, rtol=0)
    next_alpha = step_depth_gate(alpha, cmd)
    torch.testing.assert_close(next_alpha, alpha.new_tensor([[0.2], [0.9], [1.0]]))
    torch.testing.assert_close(step_depth_gate(alpha, reflected_cmd), next_alpha, atol=0, rtol=0)
    torch.testing.assert_close(student_depth(depth, reflected_cmd, next_alpha), depth * next_alpha, atol=0, rtol=0)

    def primitives(history, latent, command, gate, aux):
        command = mirror_cmd(command)
        next_gate = step_depth_gate(gate, command)
        return (mirror.carry_body(policy.student_body_with_identity(history)), mirror.carry_body(history),
                init_depth_gate(command), next_gate, student_depth(latent, command),
                student_depth(latent, command, next_gate), mirror.cmd_aux_14d(aux))

    aux = torch.randn(3, 14, device=device)
    inputs = (body_with_root, depth, cmd, alpha, aux)
    compiled = torch.compile(primitives, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(*inputs), primitives(*inputs), atol=0, rtol=0)
    if device.type == "cuda":
        with torch.cuda.device(device):
            current = torch.cuda.current_stream()
            warmup = torch.cuda.Stream()
            warmup.wait_stream(current)
            with torch.cuda.stream(warmup):
                primitives(*inputs)
            current.wait_stream(warmup)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = primitives(*inputs)
            cmd.copy_(cmd.roll(1, 0))
            alpha.fill_(0.5)
            graph.replay()
            torch.testing.assert_close(captured, primitives(*inputs), atol=0, rtol=0)
    print("OK: deployable body, relative-root mirror, depth parity and fixed-shape tensor graphs")


def check_model_b_aux_geometry(device):
    mirror = Mirror(task_robot("g1", "box_carry"), {}, device)
    root = torch.tensor([[0.2, 0.1, 0.84], [0.5, -0.3, 0.7]], device=device)
    root_rot = so3_exp(root.new_tensor([[0.2, -0.1, 0.6], [-0.1, 0.3, -0.7]]))
    upright = root.new_tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    box_rot = so3_exp(root.new_tensor([[-0.2, 0.4, -0.3], [0.3, 0.2, 0.8]])) @ upright
    box_pos = root + root.new_tensor([[0.4, 0.2, -0.2], [0.5, -0.1, 0.1]])
    v, q = root.new_zeros((2, 3)), root.new_zeros((2, 29))
    state = (root, root_rot, v, v, q, q, box_pos, box_rot, v, v)
    scene = root.new_zeros((2, 10))
    scene[:, 0] = 1.0
    scene[:, 1:4] = root.new_tensor([0.15, 0.20, 0.22])
    contacts = torch.tensor([[True, False, False, True], [False, True, True, False]], device=device)
    target = command_aux_target(box_features(state, scene), contacts)
    assert target.shape == (2, 14)

    heading_t = yaw_mat(root_rot).transpose(-1, -2)
    forward = mv3(heading_t, box_rot[..., 0])
    theta = torch.atan2(forward[:, 1], forward[:, 0])
    expected_yaw = torch.stack(((2 * theta).cos(), (2 * theta).sin()), -1)
    torch.testing.assert_close(target[:, :1], scene[:, :1], atol=0, rtol=0)
    torch.testing.assert_close(target[:, 1:4], mv3(heading_t, box_pos - root))
    torch.testing.assert_close(target[:, 4:6], expected_yaw, atol=1e-6, rtol=0)
    torch.testing.assert_close(target[:, 6], box_rot[:, 2, 1], atol=1e-6, rtol=0)
    torch.testing.assert_close(target[:, 7:10], scene[:, 1:4], atol=0, rtol=0)
    torch.testing.assert_close(target[:, 10:], contacts.float(), atol=0, rtol=0)

    half_turn = torch.diag(root.new_tensor([-1., 1., -1.]))
    turned_state = (*state[:7], box_rot @ half_turn, *state[8:])
    turned_target = command_aux_target(box_features(turned_state, scene), contacts)
    assert (turned_target - target).abs().max() < 1e-5

    reflected_state = mirror.state(state, scene[:, 0].bool())
    reflected_scene = mirror.box_scene(scene)
    reflected_target = command_aux_target(box_features(reflected_state, reflected_scene), contacts[:, [1, 0, 3, 2]])
    torch.testing.assert_close(mirror.cmd_aux_14d(target), reflected_target, atol=1e-5, rtol=0)
    torch.testing.assert_close(mirror.cmd_aux_14d(mirror.cmd_aux_14d(target)), target, atol=0, rtol=0)
    print("OK: heading-frame 14D targets agree with physical mirroring and a box-local half turn")


def check_model_b_aux_loss(device):
    box = torch.zeros(3, 25, device=device)
    box[0, [0, 4, 9]] = box.new_tensor([1.0, 1.0, 0.8])
    box[0, 16:19] = box.new_tensor([0.2, 0.3, 0.25])
    box[1, 1:].fill_(float("nan"))
    box[2].fill_(float("nan"))
    contacts = box.new_full((3, 4), float("nan"))
    contacts[1] = box.new_tensor([0., 1., 0., 1.])
    visible = torch.tensor([True, False, True], device=device)
    contact_valid = torch.tensor([False, True, True], device=device)
    samples = torch.tensor([True, True, False], device=device)
    pred = command_aux_target(box, contacts)
    pred[:2, 0] = box.new_tensor([0.8, -0.4])
    pred[0, 1:10] += box.new_tensor([0.5, 0., 0., 0.25, -0.5, 2.0, 0., 0.1, 0.2])
    pred[1, 10:] = box.new_tensor([-1.0, 0.5, 0.25, -0.3])
    pred.requires_grad_()

    loss = command_aux_loss(pred, box, visible, contacts, contact_valid, samples)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    expected_geom = 0.5 * 0.5**2 / 3 + 0.5 * (0.25**2 + 0.5**2) / 2 + 1.5 + 0.5 * (0.1**2 + 0.2**2) / 3
    expected = bce(pred[:2, 0], box[:2, 0]) + expected_geom + bce(pred[1, 10:], contacts[1])
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(command_aux_loss(pred[:2], box[:2], visible[:2], contacts[:2], contact_valid[:2]), loss)
    loss.backward()
    assert pred.grad.isfinite().all()
    assert pred.grad[0, 10:].eq(0).all() and pred.grad[1, 1:10].eq(0).all() and pred.grad[2].eq(0).all()
    empty = command_aux_loss(pred, box, visible, contacts, contact_valid, torch.zeros_like(samples))
    assert empty.eq(0) and torch.autograd.grad(empty, pred)[0].eq(0).all()

    heads = ReconstructionHeads(10, P2_VARIANT, with_commands=True).to(device)
    z_b = torch.randn(3, 256, device=device, requires_grad=True)
    output = run_mlp(heads.cmd_aux_head, z_b)
    assert output.shape == (3, 14)
    command_aux_loss(output, box, visible, contacts, contact_valid, samples).backward()
    assert z_b.grad.isfinite().all() and z_b.grad[:2].abs().sum() > 0 and z_b.grad[2].eq(0).all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in heads.cmd_aux_head.parameters())
    print("OK: 14D head trains with independent presence, visibility and contact masks")


def check_model_b_command_updates(device):
    policy = TriLatentPolicy(10, P2_VARIANT, with_commands=True).to(device)
    teacher = TriLatentPolicy(10, P2_VARIANT).to(device).eval().requires_grad_(False)
    policy.load_state_dict(teacher.state_dict(), strict=False)
    heads = ReconstructionHeads(10, P2_VARIANT, with_commands=True).to(device)
    for module in frozen_command_modules(policy, heads):
        module.requires_grad_(False)
    kin = Kinematics(task_robot("g1", "box_carry"), device)
    world = WorldModel(29, 33, hidden=(32,), object_state=True, **tri_world_kwargs(P2_VARIANT, kin)).to(device)
    critic, failure = Critic(32).to(device), Critic(32).to(device)
    mirror = Mirror(task_robot("g1", "box_carry"), {}, device)
    n = 4
    f = torch.arange(n, device=device)
    body = torch.randn(n, 10, BODY_WITH_ROOT, device=device)
    cmd = torch.cat((torch.randn(n, 3, device=device), torch.eye(4, device=device)), -1)
    depth = torch.rand(n, 1, 18, 32, device=device)
    scene = torch.tensor([1., .1, .2, .3, 1., .2, 0., 2., 1., 0.], device=device).repeat(n, 1)
    scene[-1].zero_()
    goal = torch.randn(n, 881, device=device)
    goal[:, 730] = scene[:, 0]
    state = torch.randn(n, 84, device=device) * .2
    state[:, 3:7] = state.new_tensor([1., 0., 0., 0.])
    state[:, -10:-6] = state[:, 3:7]
    contact = (torch.rand(n, 4, device=device) > .5)
    visible = torch.tensor([True, True, True, False], device=device)
    mirror_visible = torch.tensor([False, False, True, False], device=device)
    mirror_depth = torch.rand_like(depth)
    sample = dict(s=state, f=f, body=body, depth=depth, cmd=cmd, contact0=contact, visible=visible,
                  ep_step=torch.ones_like(f), mirror_depth=mirror_depth, mirror_visible=mirror_visible)
    args = SimpleNamespace(tri_actor_input="residual", wm_batch=n, hist=10, goal_frames=10, cmd_action_weight=8.0)
    motion = SimpleNamespace(scene=lambda f: scene[f], goal=lambda f, _: goal[f])
    tri = TriLatentUpdates(policy, world, heads, failure, None, motion, None, args,
                           teacher=teacher, command_scale=torch.full((256,), .1, device=device))
    tri.mirror = mirror
    box, priv = tri._command_labels(sample)
    with torch.no_grad():
        encoded = policy.encode_depth(depth)
        gated = student_depth(encoded, cmd)
        z_b = policy.encode_cmd(body, gated, cmd)
        assert policy.cmd_encoder[0].in_features == 1001 and policy.actor[0].in_features == 1310
        assert z_b.shape == (n, 256) and z_b.abs().le(1.).all()
        torch.testing.assert_close(z_b, policy.encode_cmd(body[..., :BODY], gated, cmd), rtol=0, atol=0)
        use_b = f % 2 == 0
        alpha = torch.full((n, 1), .3, device=device)
        expected = torch.where(use_b[:, None], policy.command_encoded(body, encoded, cmd, alpha),
                               policy.act_encoded(body, encoded, priv))
        torch.testing.assert_close(policy.act_dual(body, encoded, priv, cmd, use_b, alpha), expected)
        expected_deploy = policy.command_encoded(body, encoded, cmd).clamp(-20, 20)
        with patch.object(policy, "encode_priv", side_effect=AssertionError("privileged deployment")):
            torch.testing.assert_close(policy.forward_deploy(body[..., :BODY], depth, cmd), expected_deploy)
        tri.measure_depth_cosine(depth)
        assert tri.depth_cosine == 1.0

    params = command_parameters(policy, heads)
    enc_params = tuple(policy.cmd_encoder.parameters()) + tuple(policy.cmd_ln.parameters())
    opt = torch.optim.AdamW(params, lr=0.)
    opt_wm, opt_pi, opt_v, opt_fail = (
        torch.optim.Adam(module.parameters()) for module in (world, policy.actor, critic, failure)
    )
    validate_command_optimizers(policy, teacher, heads, opt_cmd=opt, opt_wm=opt_wm, opt_pi=opt_pi,
                                opt_v=opt_v, opt_fail=opt_fail)
    with torch.no_grad():
        z_b_grad_input = gated.detach().requires_grad_()
    z_b = policy.encode_cmd(body, z_b_grad_input, cmd)
    assert torch.autograd.grad(z_b.sum(), z_b_grad_input, allow_unused=True)[0] is None

    observed = []
    odd = slice(1, None, 2)

    def supervised(hist, image, commands, x, box_target, seen, contacts, contact_valid, sample_mask):
        torch.testing.assert_close(hist[odd], mirror.carry_body(body[odd]))
        torch.testing.assert_close(commands[odd], mirror_cmd(cmd[odd]))
        torch.testing.assert_close(image[odd], mirror_depth[odd])
        torch.testing.assert_close(image[::2], depth[::2])
        torch.testing.assert_close(seen[odd], mirror_visible[odd] & box[odd, 0].bool())
        torch.testing.assert_close(x[odd, 24:], mirror.goal(goal[odd]))
        torch.testing.assert_close(command_aux_target(box_target[odd], contacts[odd]),
                                   mirror.cmd_aux_14d(command_aux_target(box[odd], contact[odd])))
        terms = tri._command_supervision(hist, image, commands, x, box_target, seen, contacts, contact_valid, sample_mask)
        action_grad = torch.autograd.grad(terms[2], enc_params, retain_graph=True)
        observed.append((terms[2].detach(), action_grad))
        return terms

    tri.command_supervision = supervised
    replay = SimpleNamespace(sample_commands=lambda *_, **__: {key: value.clone() for key, value in sample.items()})
    with patch.object(policy, "command", side_effect=AssertionError("alignment used the live Actor")):
        tri.fit_cmd(replay, opt, params)
        with torch.no_grad():
            policy.actor[0].weight.add_(.5)
        tri.fit_cmd(replay, opt, params)
    torch.testing.assert_close(observed[0], observed[1], rtol=0, atol=0)
    assert any(g.abs().sum() > 0 for g in observed[0][1])
    assert all(p.grad is not None and p.grad.isfinite().all() for p in params)
    other_modules = (policy.actor, world, teacher, *frozen_command_modules(policy, heads))
    assert all(p.grad is None for module in other_modules for p in module.parameters())
    assert tri.command_nonfinite == 0
    assert all(not optimizer.state for optimizer in (opt_wm, opt_pi, opt_v, opt_fail))

    ablation = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True).to(device)
    tri.policy = ablation
    ablation_params = command_parameters(ablation, heads)
    assert {id(p) for p in ablation.hat_rel.parameters()}.issubset({id(p) for p in ablation_params})
    with torch.no_grad():
        prediction = ablation.student_actor_body(body, z_b)
        torch.testing.assert_close(prediction, ablation.student_body_with_identity(body), rtol=0, atol=0)
        offsets = torch.arange(30, device=device).float().view(5, 6) / 100.
        ablation.hat_rel[-1].bias.copy_(offsets.flatten())
        prediction = ablation.student_actor_body(body, z_b)
        torch.testing.assert_close(prediction[:, :-5], ablation.student_body_with_identity(body)[:, :-5])
        torch.testing.assert_close(prediction[:, -5:, BODY:], (ablation.rel_root_identity6 + offsets).expand(n, -1, -1))
        torch.testing.assert_close(prediction[..., :BODY], body[..., :BODY])
        ablation.hat_rel[-1].weight.normal_(0., .02)
    assert torch.autograd.grad(ablation.student_actor_body(body, z_b).sum(), z_b, allow_unused=True)[0] is None
    terms = tri._command_supervision(body, depth, cmd, priv, box, visible, contact, visible)
    assert terms[-1] > 0
    cmd_weights = tuple(ablation.cmd_encoder.parameters()) + tuple(ablation.cmd_ln.parameters())
    rel_weights = tuple(ablation.hat_rel.parameters())
    grads = torch.autograd.grad(terms[-1], rel_weights + cmd_weights, allow_unused=True)
    assert all(g is not None and g.isfinite().all() for g in grads[:len(rel_weights)])
    assert all(g is None for g in grads[len(rel_weights):])
    assert any(g.abs().sum() > 0 for g in torch.autograd.grad(terms[2], cmd_weights))
    legacy = ablation.state_dict()
    for k in ("hat_rel.2.weight", "hat_rel.2.bias"):
        legacy[k] = legacy[k][-6:].clone()
    ablation.load_state_dict(legacy)
    assert ablation.hat_rel[-1].weight[:-6].count_nonzero() == 0
    torch.testing.assert_close(ablation.hat_rel[-1].bias[-6:], legacy["hat_rel.2.bias"])
    avg = torch.optim.swa_utils.AveragedModel(ablation)
    avg.load_state_dict({"n_averaged": avg.n_averaged, **{"module." + k: v for k, v in legacy.items()}})
    torch.testing.assert_close(avg.module.state_dict(), ablation.state_dict())
    print("OK: bounded Model B, dual routing, full mirror, stationary action gradients and optimizer firewall")


def check_model_b_command_scale(device):
    policy = TriLatentPolicy(10, P2_VARIANT, with_commands=True).to(device)
    teacher = TriLatentPolicy(10, P2_VARIANT).to(device).eval().requires_grad_(False)
    replay = ReplayBuffer(2, 5000, device, 29, 33, object_state=True, tri_latent=True,
                          tri_variant=P2_VARIANT, with_commands=True, with_student=True)
    tr = {key: torch.zeros_like(value[0]) for key, value in replay.data.items()}
    tr["f"][:] = torch.arange(replay.N, device=device) % 5
    tr["is_student"][-50:] = True
    tr["in_teacher_domain"][:] = True
    tr["s"][:, 3] = tr["s"][:, -10] = 1.
    replay.add(tr)
    tri = object.__new__(TriLatentUpdates)
    tri.policy, tri.teacher = policy, teacher
    tri.args = SimpleNamespace(wm_batch=512, goal_frames=10)
    frames = torch.arange(5, device=device)
    goal = torch.randn(5, 881, device=device)
    goal[:, 730] = 0.
    tri.motion = SimpleNamespace(clip_id=frames, clip_stage=frames, scene=lambda f: goal.new_zeros((len(f), 10)),
                                 goal=lambda f, _: goal[f])
    tri.command_scale = torch.ones(256, device=device)
    with patch.object(replay, "starts_at", wraps=replay.starts_at) as starts:
        assert tri.calibrate_command_scale(replay) == 4096
    ages, ids = starts.call_args.args[:2]
    assert ages.eq(0).all() and len(ids.unique()) == 4096 and not tr["is_student"][ids].any()
    assert torch.bincount(tr["f"][ids], minlength=5).tolist() == [820, 819, 819, 819, 819]
    with torch.no_grad():
        expected = teacher.encode_priv(torch.cat((goal.new_zeros(5, 24), goal), -1))
        repeats = frames.new_tensor([820, 819, 819, 819, 819])
        expected = expected.repeat_interleave(repeats, dim=0).std(0, unbiased=False).clamp_min(.05)
    torch.testing.assert_close(tri.command_scale, expected)
    saved = tri.command_scale.clone()
    tri.command_scale.zero_()
    tri.restore_command_scale(saved)
    torch.testing.assert_close(tri.command_scale, saved, rtol=0, atol=0)
    print("OK: five-stage command calibration samples 4,096 distinct teacher frames and restores sigma_A")


@torch.inference_mode()
def check_model_b_checkpoint(device, path):
    from blinkmimic.box_carry import DEFAULT_MOTIONS, STAGES, task_motion
    from blinkmimic.carry_camera import CarryCamera
    from blinkmimic.env import make_sim

    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = checkpoint["args"]
    assert cfg["tri_variant"] == P2_VARIANT
    robot = task_robot("g1", "box_carry")
    kin = Kinematics(robot, device)
    layout = XiLayout(robot, device)
    policy = TriLatentPolicy(cfg["hist"], P2_VARIANT).to(device).eval().requires_grad_(False)
    student = TriLatentPolicy(cfg["hist"], P2_VARIANT, with_commands=True).to(device)
    heads = ReconstructionHeads(cfg["hist"], P2_VARIANT, with_commands=True).to(device)
    world = WorldModel(29, layout.dim, use_prev_action=robot.has_action_delay, dt=CONTROL_DT,
                       hidden=tuple(map(int, cfg["wm_hidden"].split(","))), structured=cfg["wm_structured"],
                       object_state=True, **tri_world_kwargs(P2_VARIANT, kin)).to(device)
    value_dim = checkpoint["critic"]["net.0.weight"].shape[1]
    load_shadow_teacher(checkpoint, student, policy, heads, world, Critic(value_dim).to(device), Critic(value_dim).to(device))
    student10 = TriLatentPolicy(cfg["hist"], P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10).to(device)
    heads10 = ReconstructionHeads(cfg["hist"], P2_VARIANT, with_commands=True, cmd_dim=10).to(device)
    critic10 = Critic(value_dim, conditional=True, student_in_dim=value_dim + 10).to(device)
    load_shadow_teacher(checkpoint, student10, policy, heads10, world, critic10, Critic(value_dim).to(device),
                        conditional_critic=True)
    assert student10.cmd_encoder[0].in_features == 1004 and heads10.cmd_aux_head[-1].out_features == 18
    for module in frozen_command_modules(student, heads):
        module.requires_grad_(False)
    for prefix in ("depth_encoder", "depth_ln", "depth_norm"):
        state = getattr(student, prefix).state_dict()
        reference = getattr(policy, prefix).state_dict()
        torch.testing.assert_close(state, reference, rtol=0, atol=0)
    for key, value in heads.depth_box_head.state_dict().items():
        torch.testing.assert_close(value.cpu(), checkpoint["decoders"]["depth_box_head." + key], rtol=0, atol=0)
    assert policy.actor[0].in_features == 1310
    assert all(not p.requires_grad for p in heads.depth_box_head.parameters())
    motion = task_motion("box_carry", cfg.get("motion_dir") or DEFAULT_MOTIONS, robot, kin, device, with_commands=True)
    frames_by_stage = {}
    for stage in STAGES[3:]:
        clips = torch.tensor([i for i, name in enumerate(motion.stages) if name == stage], device=device)
        assert clips.numel(), f"Missing reference clips for {stage}"
        start, end = motion.clip_start[clips], motion.clip_end[clips]
        frames_by_stage[stage] = torch.stack((start, (start + end) // 2, end), -1).flatten()
    frames = torch.cat(tuple(frames_by_stage.values()))

    default_q = torch.tensor(robot.default_joint_pos_list(), device=device)
    mdp = MDP(kin, motion, default_q, layout.dim, robot.sensing)
    env = TrackingSim(make_sim(robot), len(frames), robot, motion, mdp, device, eval_mode=True)
    env.reset(torch.arange(len(frames), device=device), frames)
    env.refresh()
    _, image = CarryCamera(env, deduplicate_meshes=True).images()
    obs = env.observe()
    body = obs[:, None, :BODY_WITH_ROOT].expand(-1, policy.hist, -1)
    priv = policy.privileged(obs, motion.goal(frames, cfg["goal_frames"]))
    cmd = motion.commands.sample_cmd(frames, train=False)
    assert cmd[:, 3 + CommandMode.FREE_MOVE].eq(1).all()
    assert priv[:, policy.presence_index].eq(0).all()

    amp_dtype = torch.bfloat16 if cfg.get("amp") == "bf16" else None
    with patch.object(networks, "AMP_DTYPE", amp_dtype):
        depth = policy.encode_depth(image)
        z_b, _, _, _, depth_cosine = command_alignment(student, policy, body, image, cmd, priv, 1.0)
        assert depth_cosine.eq(1.0).all() and z_b.isfinite().all() and z_b.abs().le(1.0).all()
        print("OK: full P2 shadow warm-start, exact frozen depth cosine and bounded command latent")
        teacher = policy.act_encoded(body, depth, priv)
        normalized_body, z_a = policy.vectors(body, priv)

        def action(z_d):
            return policy.command(torch.cat((normalized_body, z_d, z_a), -1), body[:, -1])

        hard = student_depth(depth, cmd)
        alpha = init_depth_gate(cmd)
        soft = student_depth(depth, cmd, alpha)
        assert hard.eq(0).all() and soft.eq(0).all()
        errors = tuple(a - teacher for a in (action(depth), action(hard), action(soft)))

    offset = 0
    for stage, stage_frames in frames_by_stage.items():
        count = len(stage_frames)
        raw, hard, soft = (delta[offset:offset + count] for delta in errors)
        rms = [delta.square().mean().sqrt().item() for delta in (raw, hard, soft)]
        print(f"M2 {stage} n={count} raw_rms={rms[0]:.4f} hard_rms={rms[1]:.4f} soft_rms={rms[2]:.4f}")
        assert math.isfinite(rms[0]) and rms[0] > 0
        assert hard.eq(0).all() and soft.eq(0).all()
        offset += count


def check_shadow_replay(device):
    replay = ReplayBuffer(4, 2, device, 29, 33, object_state=True, tri_latent=True,
                          tri_variant="direct_body", mirror_depth=True, with_commands=True)
    for i in range(6):
        transition = {key: torch.zeros_like(value[0]) for key, value in replay.data.items()}
        transition["body"].fill_(i)
        transition["cmd"].fill_(i)
        transition["f"].fill_(i)
        transition["ep_step"][:] = torch.tensor([i, max(0, i - 4)], device=device)
        transition["mirror_depth"].fill_(-i)
        transition["depth"].fill_(i)
        transition["visible"].fill_(True)
        transition["foreground1"].fill_(i)
        transition["depth1"][0].fill_(i)
        transition["depth1"][1].fill_(i + 10)
        transition["clean1"].copy_(transition["depth1"] + 1)
        transition["mirror_depth1"].fill_(-i)
        transition["table_visible1"][1] = i == 4
        replay.add(transition)
    ages = torch.tensor([3, 3], device=device)
    envs = torch.tensor([0, 1], device=device)
    with patch.object(replay, "window_indices", return_value=(ages, envs)):
        batch = replay.sample_commands(2, 3)
    assert batch["body"][:, :, 0].tolist() == [[3., 4., 5.], [4., 4., 5.]]
    assert batch["cmd"][:, 0].tolist() == [5., 5.]
    assert batch["depth"][:, 0, 0, 0].tolist() == [5., 5.]
    assert batch["visible"].tolist() == [True, True]
    windows = replay.windows_at(torch.tensor([1, 2], device=device), envs, 2)
    assert windows["foreground1"][:, 0, 0, 0].tolist() == [3, 4]
    assert windows["recon_depth"][:, 0, 0, 0].tolist() == [3., 14.]
    assert windows["clean1"][:, 0, 0, 0].tolist() == [4., 15.]
    assert windows["depth1"][:, :, 0, 0, 0].tolist() == [[3., 4.], [-4., -5.]]
    assert windows["table_visible1"].tolist() == [False, True]
    print("OK: natural command replay, aligned geometry across windows and mirrored dynamics through replay wrap")


def check_model_b_replay_domain(device):
    replay = ReplayBuffer(3, 4, device, 29, 33, object_state=True, tri_latent=True,
                          tri_variant=P2_VARIANT, with_commands=True, with_student=True, mirror_depth=True)
    tr = {key: torch.zeros_like(value[0]) for key, value in replay.data.items() if key != "in_teacher_domain"}
    tr["is_student"][1:] = True
    replay.use_device_ptr(device_size=True)
    replay.add(tr)
    assert replay.data["in_teacher_domain"][0].tolist() == [True, False, False, False]
    tr["in_teacher_domain"] = torch.tensor([0, 1, 0, 0], dtype=torch.uint8, device=device)
    graph = None
    if torch.device(device).type == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay.add_device(tr)
    for step in range(1, 5):
        tr["f"][:] = step * replay.N + torch.arange(replay.N, device=device)
        tr["ep_step"].fill_(step)
        tr["body"].fill_(step)
        tr["relative"].fill_(-step)
        tr["depth"].fill_(step)
        tr["mirror_depth"].fill_(-step)
        tr["visible"].fill_(True)
        tr["mirror_visible"].fill_(False)
        if graph is None:
            replay.add_device(tr)
        else:
            graph.replay()
        replay.advance_host()
    torch.manual_seed(91)
    batch = replay.sample_commands(512, 2)
    assert batch["sample_mask"].all()
    assert (~batch["is_student"] | batch["in_teacher_domain"]).all()
    assert set(batch["f"].tolist()) == {12, 13, 16, 17}
    replay.prepare_command_sampling(2)
    addresses = replay._cmd_cumulative.data_ptr(), replay._cmd_count.data_ptr()
    torch.manual_seed(91)
    cached = replay.sample_commands(512, 2, prepared=True)
    torch.testing.assert_close(batch, cached, atol=0, rtol=0)
    sample_graph = None
    if graph is not None:
        sample_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(sample_graph):
            captured = replay.sample_commands(512, 2, prepared=True)
        sample_graph.replay()
        assert set(captured["f"].tolist()) == {12, 13, 16, 17}
    steps = batch["f"] // replay.N
    history = torch.stack((steps - 1, steps), -1).float()
    torch.testing.assert_close(batch["body"][..., 0], history)
    torch.testing.assert_close(batch["body"][..., BODY], -history)
    torch.testing.assert_close(batch["depth"][:, 0, 0, 0], steps.half())
    torch.testing.assert_close(batch["mirror_depth"][:, 0, 0, 0], -steps.half())
    assert batch["visible"].all() and not batch["mirror_visible"].any()
    time = torch.tensor([1], device=device)
    world = torch.tensor([1], device=device)
    assert replay.windows_at(time, world, 2)["in_teacher_domain"].all()
    replay.data["is_student"].fill_(True)
    replay.data["in_teacher_domain"].fill_(False)
    assert not replay.sample_commands(16, 2)["sample_mask"].any()
    if sample_graph is not None:
        sample_graph.replay()
        assert not captured["sample_mask"].any()
        replay.data["in_teacher_domain"][0, 2] = True
        replay.prepare_command_sampling(2)
        for _ in range(5):
            sample_graph.replay()
            assert captured["sample_mask"].all() and (captured["f"] == 14).all()
        assert addresses == (replay._cmd_cumulative.data_ptr(), replay._cmd_count.data_ptr())
    replay.data["is_student"].zero_()
    replay.data["in_teacher_domain"].fill_(True)
    with patch.object(replay, "window_indices", wraps=replay.window_indices) as uniform:
        batch = replay.sample_commands(512, 2, teacher_only=True)
    uniform.assert_called_once_with(512, 1, 2)
    assert batch["sample_mask"].all() and not batch["is_student"].any()
    assert set(batch["f"].tolist()) == set(range(12, 20))
    print("OK: domain latch, replay wrap, empty filtered sample and uniform teacher-only sampling")


def check_gate_controller():
    alignment = dict(latent_loss=.5594, cosine=.78, action_rms=.20, survival_50=.75, depth_cosine=.995)
    healthy = dict(imag_survival_b=.85, term_b=.19, a_drop=.019)
    migrated = GateController(model_b=False)
    assert migrated.observe(1500, dict(alignment, depth_cosine=.994), shadow_migration=True) == "hold"
    assert migrated.observe(1500, alignment, shadow_migration=True) == "shadow_alignment_passed"
    assert migrated.entered == 1500 and migrated.due(2000, 100)
    assert command_lr(4e-4, 1501, 1500) == 1e-4
    assert command_lr(4e-4, 1501, 6000, joint=True) == 1e-4
    gate = GateController(model_b=False)
    assert gate.due(100, 100) and not gate.due(99, 100)
    assert gate.observe(100, alignment) == "hold"
    gate = GateController(**gate.state_dict())
    assert gate.observe(200, alignment) == "shadow_alignment_passed"
    assert gate.schedule == (.15, .05, 1.)
    assert gate.due(700, 100) and not gate.due(699, 100)
    assert gate.observe(700, dict(healthy, term_b=.20)) == "hold"
    assert gate.observe(1200, dict(healthy, term_b=.25, a_drop=.02)) == "hold"
    assert gate.observe(1700, healthy) == "rung_passed"
    assert gate.schedule == (.30, .15, .8)
    assert gate.observe(2200, dict(healthy, a_drop=.021)) == "regression"
    assert gate.schedule == (.15, .05, 1.)
    assert gate.observe(2700, dict(healthy, term_b=.251)) == "regression"
    assert gate.stage == 1 and gate.schedule == (0., 0., 0.)
    gate = GateController(stage=2, rung=3, model_b=False)
    ready = dict(healthy, physical_success=.85, physical_survival=.92, student_tracking_success=.66)
    assert gate.observe(500, ready) == "hold"
    assert gate.observe(1000, dict(ready, physical_survival=.919)) == "hold"
    assert gate.observe(1500, ready) == "hold"
    assert gate.observe(2000, ready) == "specialization_passed"
    assert gate.schedule == (1., 1., .1) and gate.reward_blend(2250, True) == .5
    assert gate.reward_blend(2600, True) == 1. and gate.reward_blend(2600, False) == 0.
    print("OK: two-window entry, rung thresholds, regression, specialization and resume")


def check_p2_gate_controller():
    alignment = dict(cosine=.82, action_rms=.19, survival_50=.80, physical_survival=.92)
    migrated = GateController()
    assert migrated.observe(100, dict(alignment, physical_survival=.919), shadow_migration=True) == "hold"
    assert migrated.observe(200, alignment, shadow_migration=True) == "hold"
    assert migrated.observe(300, alignment) == "shadow_alignment_passed"
    gate = GateController()
    assert gate.schedule == (0., 0., 0.) and gate.learning_rates(0, 3000, 8e-5) == (0., 0.)
    assert gate.observe(100, alignment) == "hold"
    assert gate.observe(200, dict(alignment, cosine=.819)) == "hold"
    assert gate.observe(300, alignment) == "hold"
    assert gate.observe(400, alignment) == "shadow_alignment_passed"
    assert gate.stage == 1.5 and gate.schedule == (.15, .05, 0.)
    for step in range(100):
        assert not gate.due(400 + step, 100)
        pi_lr, wm_lr = gate.learning_rates(400 + step, 3000, 8e-5)
        assert pi_lr == 0. and math.isclose(wm_lr, 6e-5 * min(1., step / 24))
        assert gate.collect_wm8 == (step >= 75)
        gate.advance()
        if step == 49:
            gate = GateController(**gate.state_dict())
            assert gate.stage == 1.5 and gate.stage1_5_step == 50
    assert gate.due(500, 100)
    ready = dict(wm_err8=.65, wm_err8_in_domain=.50, v_loss=.1)
    for bad in (dict(wm_err8=None), dict(wm_err8_in_domain=float("nan")), dict(v_loss=float("inf")),
                dict(wm_err8_in_domain=.55, wm_err8=.75), dict(wm_err8_in_domain=.601, wm_err8=.66)):
        failed = GateController(**gate.state_dict())
        assert failed.observe(500, ready | bad) == "critic_warmup_failed"
        assert failed.stage == 1 and failed.stage1_5_step == 0 and failed.passed_windows == 0
        assert failed.observe(600, alignment) == "hold"
    extended = GateController(**gate.state_dict())
    assert extended.observe(500, dict(ready, wm_err8=.72, wm_err8_in_domain=.60)) == "critic_warmup_extended"
    extended = GateController(**extended.state_dict())
    for i in range(500, 550):
        assert not extended.due(i, 100)
        assert extended.collect_wm8 == (i >= 525)
        extended.advance()
    assert extended.due(550, 100)
    assert GateController(**extended.state_dict()).observe(550, dict(ready, wm_err8_in_domain=.501)) == "critic_warmup_failed"
    assert extended.observe(550, ready) == "critic_warmup_passed"
    assert gate.observe(500, ready) == "critic_warmup_passed"
    assert gate.stage == 2 and gate.schedule == (.15, .05, .25)
    pi_lr, wm_lr = gate.learning_rates(500, 3000, 8e-5)
    assert pi_lr == 0. and math.isclose(wm_lr, 6e-5)
    for step in range(100):
        assert math.isclose(gate.learning_rates(500 + step, 3000, 8e-5)[0], 8e-5 * step / 99)
        gate.advance()
        if step == 49:
            gate = GateController(**gate.state_dict())
            assert gate.pi_warmup_step == 50
    assert gate.learning_rates(2999, 3000, 8e-5) == (2e-5, 2e-5)
    healthy = dict(a_drop=.015, real_vs_imag_gap=.15, b_survival_50=.85, imag_survival_b=.85,
                   physical_success=.85, physical_survival=.92)
    assert gate.due(600, 100) and gate.observe(600, healthy) == "hold"
    for iteration, schedule in [(1000, (.30, .15)), (1500, (.50, .30)), (2000, (.80, .60))]:
        assert gate.observe(iteration, healthy) == "rung_passed"
        assert gate.schedule[:2] == schedule and gate.pi_warmup_step == 100
    assert math.isclose(gate.schedule[2], .05)
    rollback = GateController(**gate.state_dict())
    assert rollback.observe(2100, dict(healthy, real_vs_imag_gap=-.151)) == "regression"
    assert rollback.rung == 2 and rollback.pi_warmup_step == 100
    for step in (2200, 2300, 2400):
        assert rollback.observe(step, dict(healthy, a_drop=.016)) == "regression"
    assert rollback.stage == 1 and rollback.pi_warmup_step == 0
    assert gate.observe(2500, healthy) == "hold"
    assert gate.observe(3000, healthy) == "specialization_passed"
    assert gate.schedule == (1., 1., 0.) and gate.learning_rates(3000, 3000, 8e-5) == (2e-5, 2e-5)
    print("OK: P2 alignment, 100-step Critic and Actor schedules, rollover, rollback and specialization")


def check_p2_wm8_and_m3(device):
    helpers = load_entrypoint_functions("train", ("batch_single_reset", "iteration_rate"), torch=torch)
    assert helpers["iteration_rate"](1800, 1725, 50.) == 1.5
    assert helpers["iteration_rate"](1900, 1800, 68.5 - 6.) == 1.6
    def perturb(state, scene, shift, angles, joints):
        assert len(scene) >= 2
        return state[0] + shift, state[1] + joints
    inputs = torch.ones(1, 3, device=device)
    reset = helpers["batch_single_reset"](perturb)
    torch.testing.assert_close(reset((inputs, inputs), inputs, inputs, inputs, inputs), (2 * inputs, 2 * inputs))
    valid = torch.ones(4, 8, device=device)
    valid[-1, -1] = 0
    student = torch.zeros_like(valid, dtype=torch.bool)
    student[1:3, -1] = True
    domain = torch.ones_like(student)
    domain[2, -1] = False
    errors = valid.new_tensor([.2, .4, .9, float("nan")])
    stats = wm8_batch_stats(errors, valid, student, domain)
    torch.testing.assert_close(stats, errors.new_tensor([.5, 1., .3, 1.]))
    empty = wm8_batch_stats(errors, valid, torch.ones_like(student), torch.zeros_like(domain))
    torch.testing.assert_close(empty, errors.new_tensor([.5, 1., 0., 0.]))
    metrics = load_entrypoint_functions("train", ("wm8_metrics",))["wm8_metrics"]
    assert metrics(empty)["wm_err8_in_domain"] is None
    gate = GateController(stage=1.5)
    accumulator = torch.zeros(4, dtype=torch.float64, device=device)
    enabled = torch.zeros((), dtype=torch.bool, device=device)
    graph = None
    def update():
        accumulator.add_(torch.where(enabled, stats, 0.))
    if torch.device(device).type == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            update()
    for step in range(100):
        enabled.fill_(gate.collect_wm8)
        stats[0] = 100. if step < 75 else .5
        for _ in range(5):
            graph.replay() if graph is not None else update()
        gate.advance()
    measured = metrics(accumulator)
    assert measured["wm_err8_batches"] == measured["wm_err8_in_domain_batches"] == 125
    assert measured["wm_err8"] == .5 and math.isclose(measured["wm_err8_in_domain"], .3, abs_tol=1e-6)
    windows = [dict(stage=1, iteration=1600, reason="shadow_alignment_passed"),
               dict(stage=1.5, iteration=1700, reason="critic_warmup_passed", v_loss=.2, **measured)]
    for i in range(1, 6):
        windows.append(dict(stage=2, iteration=1700+100*i, reason="hold" if i < 5 else "rung_passed",
                            fast_subset=i < 5, actor_updates=100, actor_rl_loss=-10., weighted_dagger_loss=2.,
                            weighted_anchor_loss=.1, steady_it_per_s=1.55, b_survival_50=.82 if i < 5 else .85,
                            cosine=.80, action_rms=.218, a_drop=.015, real_vs_imag_gap=-.15,
                            physical_survival=.92, **measured))
    assert m3_result(windows)["passed"] and not m3_result(windows[1:])["passed"]
    assert not m3_result(windows[:3] + windows[4:])["passed"]
    for key, value in dict(reason="regression", action_rms=.251, cosine=.799, physical_survival=.919,
                           b_survival_50=.8499, wm_err8=.651, wm_err8_in_domain=.501,
                           a_drop=.016, real_vs_imag_gap=-.151, steady_it_per_s=1.549).items():
        assert not passes_m3(windows[-1] | {key: value}, final=True)
    print("OK: dual WM errors, empty masks, captured warmup tail and complete M3 evidence")


def check_p2_imagined_dagger(device):
    done = torch.tensor([[.25], [.5], [1.], [.2]], device=device, requires_grad=True)
    expected = done.new_tensor([[.75], [.375], [0.], [0.]])
    torch.testing.assert_close(track_survival(done), expected)
    student = torch.tensor([True], device=device)
    valid = torch.tensor([[True], [True], [False], [True]], device=device)
    actions = torch.ones(4, 1, 29, device=device, requires_grad=True)
    targets = torch.zeros_like(actions, requires_grad=True)
    loss = imagined_dagger(actions, targets, valid, done, student)
    torch.testing.assert_close(loss, loss.new_tensor(1.125))
    (grad,) = torch.autograd.grad(loss, (actions,), retain_graph=True)
    expected_grad = (2 / 29 * expected * valid).unsqueeze(-1).expand_as(actions)
    torch.testing.assert_close(grad, expected_grad)
    loss.backward()
    assert targets.grad is None and done.grad is None

    # A changing teacher fraction must not dilute a fixed B slice or the gradient of shared B outputs.
    fraction = torch.tensor([True, False, False, False, False, False], device=device)
    mask = valid.expand(-1, len(fraction))
    for n in (1, 2, 5, 6):
        fraction.zero_()
        fraction[:n] = True
        mixed = imagined_dagger(actions.expand(-1, 6, -1), targets.expand(-1, 6, -1),
                                mask, done.expand(-1, 6), fraction)
        torch.testing.assert_close(mixed, loss)
        torch.testing.assert_close(torch.autograd.grad(mixed, actions)[0], grad)
    empty = imagined_dagger(actions, targets, valid, done, ~student)
    assert empty.item() == 0 and not torch.autograd.grad(empty, actions)[0].any()
    anchor_actions = torch.ones(4, 2, 29, device=device, requires_grad=True)
    anchor_mask = valid & torch.tensor([True, False], device=device)
    anchor = .2 * action_mse(anchor_actions, torch.zeros_like(anchor_actions), anchor_mask)
    torch.testing.assert_close(anchor, anchor.new_tensor(.6))
    assert not torch.autograd.grad(anchor, anchor_actions)[0][:, 1].any()

    actions32 = torch.ones(32, 3, 29, device=device, requires_grad=True)
    targets32 = torch.zeros_like(actions32)
    valid32 = torch.ones(32, 3, device=device, dtype=torch.bool)
    done32 = torch.zeros_like(valid32, dtype=torch.float32)
    student3 = valid32[0].clone()
    torch.testing.assert_close(action_mse(actions32, targets32, valid32), actions32.new_tensor(32.))
    torch.testing.assert_close(imagined_dagger(actions32, targets32, valid32, done32, student3),
                               actions32.new_tensor(32.))
    valid32[8:, 1] = False
    valid32[:, 2] = False
    torch.testing.assert_close(action_mse(actions32, targets32, valid32), actions32.new_tensor(20.))
    valid32.fill_(True)
    done32[0, 1] = 1.
    targets32[:, 2] = float("nan")
    domain = torch.tensor([True, True, False], device=device)
    gated = imagined_dagger(actions32, targets32, valid32, done32, student3, initial_in_domain=domain)
    torch.testing.assert_close(gated, actions32.new_tensor(32. / 3))
    assert not torch.autograd.grad(gated, actions32)[0][:, 1:].any()

    in_domain = torch.ones(3, dtype=torch.bool, device=device)
    is_student = torch.tensor([True, True, False], device=device)
    first = teacher_domain_after_step(in_domain, is_student, torch.tensor([True, False, True], device=device))
    assert first.tolist() == [False, True, True]
    assert teacher_domain_after_step(first, is_student, ~in_domain).tolist() == [False, True, True]
    assert teacher_domain_after_step(in_domain, is_student, ~in_domain).all()
    print("OK: detached reference survival, 29-joint mean, independent masked losses and monotone teacher-domain latch")


def check_p2_causal_alternation(device):
    class TestWorld:
        def step_carry(self, state, action, previous, xi, scene, *, detach_wrist_state=True):
            assert detach_wrist_state
            next_state = (state[0] + action[..., :1],)
            return next_state, action[..., :4]

        def step_depth(self, state, next_state, scene, depth):
            assert not state[0].requires_grad and not next_state[0].requires_grad
            return depth + next_state[0]

    tri = TriLatentUpdates.__new__(TriLatentUpdates)
    tri.world = TestWorld()
    pi = tri.policy = TriLatentPolicy(10, P2_VARIANT, with_commands=True).to(device)
    teacher = tri.teacher = TriLatentPolicy(10, P2_VARIANT).to(device).requires_grad_(False)
    for module in (pi.cmd_encoder, pi.cmd_ln, pi.priv_encoder, pi.priv_ln):
        module.requires_grad_(False)
    with torch.no_grad():
        # Leave h93 -> E_B -> Actor as the only student history gradient path.
        pi.actor[0].weight[:, :-pi.latent_dims[-1]].zero_()
    body = torch.randn(2, 10, BODY_WITH_ROOT, device=device, requires_grad=True)
    depth = torch.randn(2, pi.latent_dims[-2], device=device, requires_grad=True)
    priv = torch.randn(2, pi.priv_encoder[0].in_features, device=device, requires_grad=True)
    cmd = body.new_tensor([[.1, 0., 0., 0., 0., 1., 0.], [.2, 0., 0., 1., 0., 0., 0.]])
    use_student = torch.tensor([False, True], device=device)
    alpha = init_depth_gate(cmd)
    initial = body.new_zeros(2, 1, requires_grad=True)
    previous, xi, scene = body.new_zeros(2, 29), body.new_zeros(2, 1), body.new_zeros(2, 10)
    next_state, action, next_depth, _, oracle = tri._causal_alternating_step(
        (initial,), depth, body, priv, cmd, previous, xi, scene, use_student, alpha, with_oracle=True,
    )
    assert oracle is not None and not oracle.requires_grad and not next_depth.requires_grad
    torch.testing.assert_close(oracle, teacher.act_encoded(body, depth, priv).clamp(-20, 20))
    torch.testing.assert_close(action[1], pi.command_encoded(body, depth, cmd, alpha)[1].clamp(-20, 20))
    next_state[0][1].sum().backward()
    assert body.grad[1, :, :BODY].norm() > 0 and not body.grad[1, :, BODY:].any()
    assert not body.grad[0].any() and not priv.grad.any() and depth.grad is None
    assert all(p.grad is None for module in (pi.cmd_encoder, pi.cmd_ln, teacher) for p in module.parameters())
    print("OK: causal physics and detached depth transition, closed Oracle and student history gradient through frozen E_B")


def check_p2_teacher_dropout(device):
    pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True).to(device)
    body = torch.randn(4, 10, BODY_WITH_ROOT, device=device)
    depth = torch.randn(4, pi.latent_dims[-2], device=device)
    priv = torch.randn(4, pi.priv_encoder[0].in_features, device=device)
    priv[:, pi.presence_index] = 1.
    cmd = torch.zeros(4, 7, device=device)
    cmd[:, 4] = 1.
    use_b = torch.tensor([False, False, True, True], device=device)
    undropped = pi.act_dual(body, depth, priv, cmd, use_b)
    with patch("torch.rand", return_value=depth.new_tensor([[.09], [.10], [.0], [.99]])) as draw:
        actual = pi.act_dual(body, depth, priv, cmd, use_b, depth_dropout=True)
    draw.assert_called_once()
    torch.testing.assert_close(actual[0], pi.act_encoded(body, torch.zeros_like(depth), priv)[0])
    torch.testing.assert_close(actual[1:], undropped[1:])
    print("OK: teacher depth dropout uses the 10% threshold and leaves student depth intact")


def check_p2_actor_update_rel_root(device):
    pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True).to(device)
    n = 2
    f = torch.zeros(n, device=device, dtype=torch.long)
    cmd = torch.zeros(n, 7, device=device)
    cmd[:, 4] = 1.
    start = dict(s=torch.ones(n, 1, device=device), xi=torch.zeros(n, 1, device=device), f=f, ep_step=f,
                 cmd=cmd, cmd_state=f[:, None].expand(n, 4), a_prev=torch.zeros(n, 29, device=device),
                 depth=torch.rand(n, 1, 18, 32, device=device))
    history = dict(body=torch.rand(n, 10, BODY, device=device), relative=torch.zeros(n, 10, 6, device=device))
    replay = SimpleNamespace(size_t=1, N=n, _randint=lambda _, n: torch.zeros(n, device=device, dtype=torch.long),
                             _row=lambda age: age, starts_at=lambda *_: (start, history),
                             data=dict(depth_gate=torch.ones(1, n, device=device),
                                       in_teacher_domain=torch.ones(1, n, device=device, dtype=torch.bool)))
    motion = SimpleNamespace(clip_id=f, clip_end=torch.full_like(f, 10), goal=lambda frames, _: frames[:, None].float(),
                             scene=lambda f: None)
    wm = torch.nn.Linear(1, 1).to(device)
    critic = Critic(1, conditional=True).to(device)
    optimizer = torch.optim.AdamW(pi.actor.parameters(), lr=1e-4)
    for param in pi.hat_rel.parameters():
        param.grad = torch.ones_like(param)

    def alternating_step(state, depth, body, priv, cmd, previous, xi, scene, use_b, alpha, *, with_oracle):
        assert all(not p.requires_grad and p.grad is None for p in pi.hat_rel.parameters())
        action = pi.act_dual(body, depth, priv, cmd, use_b, alpha)
        return (state[0] + action[:, :1],), action, depth, action[:, :4], torch.zeros_like(action)

    def reward(state, f, action, *_):
        term = torch.zeros_like(f, dtype=torch.float32)
        return action.square().mean(-1), term, term

    with patch.object(pi, "privileged", return_value=torch.zeros(n, pi.priv_encoder[0].in_features, device=device)):
        scope = load_entrypoint_functions(
            "train", ("actor_update", "set_requires_grad", "set_command_bptt_grad"),
            torch=torch, nn=torch.nn, pi=pi, wm=wm, critic=critic, opt_pi=optimizer, pi_avg=None,
            ALTERNATING=True, MODEL_B_ALTERNATING=True, TRI=True, DIRECT=True, EXPANDED=True,
            OBJECT_STATE=True, GRAPH=False, gate=GateController(stage=2), Hh=10, HZ=1, K=1, dev=device,
            actor_params=list(pi.actor.parameters()), specialization_params=[], buffer=replay,
            args=SimpleNamespace(pi_batch=n, compile_more=False, full_at_updates=False, gamma=.99,
                                 pi_clip_value=0., contact_reward=0., no_sync=False),
            vector_encoders=(pi.priv_encoder, pi.priv_ln),
            gate_actor_losses=torch.zeros(4, device=device), CONTROL_DT=CONTROL_DT,
            tri=SimpleNamespace(alternating_step=alternating_step), motion=motion,
            mdp=SimpleNamespace(with_box_features=lambda ob, *_: ob, soft_termination=lambda s, f: f.float(),
                                step_reward_limit=lambda f: torch.ones_like(f, dtype=torch.float32)),
            env=SimpleNamespace(max_episode_steps=20), decode_state=lambda s: (s,), normalize_xi=lambda xi: xi,
            p_imag=1., reward_blend=1., dagger_weight=.25, anchor_weight=.2, CommandState=CommandState,
            causal_alternating_reward=reward, _critic_input=lambda s, *_: s[0],
            actor_objective=actor_objective, imagined_dagger=imagined_dagger, action_mse=action_mse,
        )
        scope["actor_update"]()
        assert all(p.requires_grad and p.grad is None for p in pi.hat_rel.parameters())
        assert any(p.grad is not None for p in pi.actor.parameters())

        def student_step(state, depth, body, cmd, previous, xi, scene, alpha):
            action = pi.command_encoded(body, depth, cmd, alpha)
            return (state[0] + action[:, :1],), action, depth, action[:, :4]

        scope["tri"].student_step = student_step
        scope["gate"].stage = 3
        scope["args"].stage3_unfreeze_depth = False
        scope["args"].no_sync = True
        cmd_params = [*pi.cmd_encoder.parameters(), *pi.cmd_ln.parameters(), *pi.hat_rel.parameters()]
        opt_cmd = torch.optim.AdamW(cmd_params, lr=1e-4, fused=False)
        scope.update(cmd_params=cmd_params, opt_cmd=opt_cmd, NONFINITE=f.new_zeros(()))
        # A Python bool on the gradient norm would synchronize a CUDA training stream.
        with patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host read")):
            scope["actor_update"]()
        assert opt_cmd.state[cmd_params[0]]["step"] == 1 and scope["NONFINITE"] == 0
    print("OK: Stage 2 freezes the relative head and Stage 3 steps unfused commands without a host read")


def check_p2_stage_transition(device):
    pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True).to(device)
    teacher = TriLatentPolicy(10, P2_VARIANT).to(device)
    avg = torch.optim.swa_utils.AveragedModel(pi, use_buffers=True)
    avg.n_averaged.fill_(6)
    heads = ReconstructionHeads(10, P2_VARIANT, with_commands=True).to(device)
    for module in frozen_command_modules(pi, heads):
        module.requires_grad_(False)
    opt_pi = MuonAdam(pi.actor, [pi.actor], lr=1e-4, fused=False)
    cmd_params = command_parameters(pi, heads)
    opt_cmd = torch.optim.AdamW(cmd_params, lr=1e-4)
    wm, critic, failure = (torch.nn.Linear(1, 1).to(device) for _ in range(3))
    opt_wm, opt_v, opt_fail = (torch.optim.Adam(m.parameters()) for m in (wm, critic, failure))
    for optimizer in (opt_pi.muon, opt_pi.adam, opt_cmd):
        param = optimizer.param_groups[0]["params"][0]
        param.grad = torch.ones_like(param)
        optimizer.state[param]["step"] = param.new_tensor(1.)
    with torch.no_grad():
        pi.cmd_ln.bias.fill_(.5)
    best_weights = {name: value.clone() for name, value in teacher.actor.state_dict().items()}
    best_weights["0.bias"].fill_(.3)
    tri = SimpleNamespace(teacher=teacher)
    gate = GateController(stage=2, rung=1, pi_warmup_step=100)
    reset = []
    scope = load_entrypoint_functions(
        "train", ("p2_stage_transition", "add_specialization_params", "retire_command_auxiliary", "load_opt_states"),
        torch=torch, gc=gc, pi=pi, teacher=teacher, pi_avg=avg, best_actor={"weights": best_weights},
        gate=gate, args=SimpleNamespace(stage3_unfreeze_depth=True), tri=tri, decoders=heads,
        wm=wm, critic=critic, opt_pi=opt_pi, opt_wm=opt_wm, opt_v=opt_v, opt_cmd=opt_cmd, opt_fail=opt_fail,
        optimizers=[opt_wm, opt_pi, opt_v, opt_cmd, opt_fail], cmd_params=cmd_params,
        specialization_params=[], specialization_depth_modules=(pi.depth_encoder, pi.depth_ln),
        adam_kw=lambda: {"lr": 1e-4}, adam_state_with_added_params=adam_state_with_added_params,
        expand_rel_root_rows=expand_rel_root_rows,
        GRAPH=False, MODEL_B_ALTERNATING=True, ALTERNATING=True, WITH_COMMANDS=True, TRI=True,
        Graphed=type("Graphed", (), {}), actor_update_g=None, critic_update_g=None, wm_update_g=None, cmd_update_g=None,
        actor_graphs=lambda: (None, None), reset_p2_mode_worlds=reset.append, wm_update=lambda: None, cmd_update=lambda: None,
        gate_probe=SimpleNamespace(close=lambda: None), env_use_student=torch.tensor([True, False], device=device),
        env=SimpleNamespace(sim=SimpleNamespace(create_graph=lambda: None)),
    )
    with patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "empty_cache"):
        scope["p2_stage_transition"](2, 2, "regression")
        assert not reset and gate.pi_warmup_step == 0 and gate.pi_warmup_total == 50
        for step in range(50):
            rate = gate.learning_rates(1200 + step, 3000, 8e-5)[0]
            reference = replace(gate, pi_warmup_step=100, pi_warmup_total=100)
            decayed = reference.learning_rates(1200 + step, 3000, 8e-5)[0]
            assert math.isclose(rate, decayed * step / 49)
            if step == 25:
                assert GateController(**gate.state_dict()).learning_rates(1225, 3000, 8e-5)[0] == rate
            gate.advance()
        assert gate.pi_warmup_step == 50
        assert not opt_pi.muon.state and not opt_pi.adam.state and avg.n_averaged == 0
        assert all(p.grad is None for p in pi.actor.parameters())
        torch.testing.assert_close(pi.actor.state_dict(), best_weights)
        torch.testing.assert_close(avg.module.state_dict(), pi.state_dict())

        gate.stage = 1
        scope["best_actor"] = None
        scope["p2_stage_transition"](2, 0, "regression")
        assert len(reset) == 1 and not scope["env_use_student"].any()
        torch.testing.assert_close(pi.actor.state_dict(), teacher.actor.state_dict())
        torch.testing.assert_close(avg.module.state_dict(), pi.state_dict())

        gate.stage, gate.rung = 3, 3
        scope["p2_stage_transition"](2, 3, "specialization_passed")
    depth_params = list(pi.depth_encoder.parameters()) + list(pi.depth_ln.parameters())
    group = opt_pi.adam.param_groups[-1]
    assert group["lr_scale"] == .25 and [id(p) for p in group["params"]] == [id(p) for p in depth_params]
    assert all(p.requires_grad for p in depth_params)
    assert not opt_cmd.state and heads.cmd_aux_head is None and tri.teacher is None

    saved = {key: opt.state_dict() for key, opt in (("opt_wm", opt_wm), ("opt_pi", opt_pi),
             ("opt_v", opt_v), ("opt_cmd", opt_cmd), ("opt_fail", opt_fail))}
    # v4 AdamW moments correspond to t only. Exercise the first real optimizer step after migration.
    for index, param in enumerate(opt_cmd.param_groups[0]["params"]):
        if any(param is p for p in pi.hat_rel[-1].parameters()):
            saved["opt_cmd"]["state"][index] = dict(step=torch.tensor(1.), exp_avg=torch.ones_like(param[-6:]),
                                                    exp_avg_sq=torch.ones_like(param[-6:]))
    group = saved["opt_pi"]["adam"]["param_groups"][-1]
    group["params"] = group["params"][:len(list(pi.depth_encoder.parameters()))]
    scope["load_opt_states"](saved)
    assert [id(p) for p in opt_pi.adam.param_groups[-1]["params"]] == [id(p) for p in depth_params]
    assert all(p not in opt_pi.adam.state for p in pi.depth_ln.parameters())
    for param in pi.hat_rel[-1].parameters():
        for key in ("exp_avg", "exp_avg_sq"):
            state = opt_cmd.state[param][key]
            assert state.shape == param.shape and state[:-6].eq(0).all() and state[-6:].eq(1).all()
        param.grad = torch.ones_like(param)
    opt_cmd.step()
    assert opt_cmd.state[pi.hat_rel[-1].bias]["step"] == 2
    print("OK: Rung rollback restores Actor, optimizer and full EMA; Stage 3 unfreezes depth and clears opt_cmd")


def check_p2_clip_end(device):
    # Two adjacent clips, with the final row already at its last action frame.
    probe = object.__new__(CarryGateProbe)
    f = torch.tensor([1, 5], device=device)
    probe.ends = torch.tensor([3, 6], device=device)
    seen = []
    def sample(frame, train):
        seen.append(frame)
        return torch.zeros(2, 7, device=device)
    def obs(state, action, xi, frame):
        assert (frame < probe.ends).all()
        assert (frame >= f).all()
        return torch.zeros(2, 93, device=device)
    probe.motion = SimpleNamespace(scene=lambda x: None, commands=SimpleNamespace(sample_cmd=sample))
    probe.env = SimpleNamespace(f=f, state=lambda: (), xi=None, a_prev=None)
    probe.mdp = SimpleNamespace(obs=obs)
    probe.camera = SimpleNamespace(eval_depth=lambda: None)
    probe.physical = SimpleNamespace(stages=f)
    probe.task = SimpleNamespace(failure=lambda *args, **kwargs: torch.zeros_like(f))
    probe.history = torch.zeros(2, 10, 93, device=device)
    probe.alpha = torch.zeros(2, 1, device=device)
    policy = SimpleNamespace(body_dim=93, encode_depth=lambda x: x, command_encoded=lambda *args: probe.alpha)
    world = SimpleNamespace(step_carry=lambda *args: ((), None), step_depth=lambda *args: None)
    assert probe._imagined_survival(policy, world, 32, lambda x: x).eq(1).all()
    assert torch.stack(seen[1:]).eq(probe.ends - 1).all()
    print("OK: imagined action frames stay inside adjacent clips through the last clip")


def check_p2_fast_probe():
    stages = [stage for stage, count in zip(STAGES, (156, 501, 343, 30, 6)) for _ in range(count)]
    order = list(reversed(range(len(stages))))
    fast = stratified_gate_clips(stages, order, 256)
    assert len(set(fast)) == 256 and set(range(1000, 1036)).issubset(fast)
    assert [sum(stages[i] == stage for i in fast) for stage in STAGES] == [74, 73, 73, 30, 6]
    assert fast == stratified_gate_clips(stages, order, 256)
    assert len(set(stratified_gate_clips(stages, order, 512))) == 512
    assert stratified_gate_clips(stages, order, 35) is None
    gate = GateController(stage=2, rung=1)
    calls = []
    def probe(stage, *, full_student, fast_subset):
        calls.append((full_student, fast_subset))
        return dict(a_success=.990, a_drop=.01, real_vs_imag_gap=-.05, b_survival_50=.87,
                    imag_survival_b=.92, a_rollouts=512 if fast_subset else 1036)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        actor = torch.nn.Linear(2, 1)
        scope = load_entrypoint_functions("train", ("check_alternating_gate",),
            gate=gate, MODEL_B_ALTERNATING=True, os=os, json=json, math=math, args=SimpleNamespace(log_dir=tmp),
            RUNGS=RUNGS, RUNG_STEPS=RUNG_STEPS, motion=SimpleNamespace(names=range(1036)),
            p2_gate_scores=probe, training_weights=lambda: SimpleNamespace(actor=actor),
            best_actor=dict(success=.992, rung=0), p2_stage_transition=lambda *args: None,
            p_imag=torch.zeros(()), p_collect=torch.zeros(()), dagger_weight=torch.zeros(()),
            alternating_window=torch.zeros(4))
        check = scope["check_alternating_gate"]
        check(100)
        assert calls[-1] == (False, True) and scope["best_actor"]["success"] == .992
        check(500)
        assert calls[-1] == (False, False) and scope["best_actor"]["rung"] == 1 and gate.rung == 2
        torch.testing.assert_close(scope["best_actor"]["weights"], actor.state_dict())
        check(1000)
        assert gate.rung == 3 and not calls[-1][0]
        check(1500)
        assert calls[-1] == (True, False)
    helpers = load_entrypoint_functions("train", ("shadow_depth_values", "check_depth_resume"))
    tri = SimpleNamespace(depth_cosine=torch.ones(()), depth_metrics=torch.zeros(11))
    depth = helpers["shadow_depth_values"]
    assert depth(tri, object(), 5, True) == (1., [""] * 11)
    assert depth(tri, None, 5, True) == ("", [""] * 11)
    assert depth(tri, object(), 5, False) == (1., [0.] * 11)
    def reject(message):
        raise ValueError(message)
    for stage, enabled in ((2, True), (3, False), (3, True)):
        try:
            helpers["check_depth_resume"](SimpleNamespace(error=reject), stage, enabled, {})
        except ValueError as exc:
            assert stage == 3 and enabled and "stage3_unfreeze_depth" in str(exc)
        else:
            assert stage == 2 or not enabled
    print("OK: single-chunk deterministic gate sample covers both no-box stages and spans carry clip lengths")


def check_p2_student_evaluation(device):
    pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True).to(device)
    checkpoint = dict(args=dict(goal_frames=10, hist=10, student_mode="alternating", tri_variant=P2_VARIANT,
                                predict_rel_root=True), pi=pi.state_dict(), iteration=5000)
    branches = SimpleNamespace(eval_branch="student", eval_steps=11, online=False, pair_details=False,
                               eval_hold=False, repeats=1)
    parser = argparse.ArgumentParser()
    stages = (STAGES[2], STAGES[3])
    clips = torch.arange(2, device=device)
    starts = 100 * clips

    def sample_cmd(frame, **_):
        command = torch.zeros(2, 7, device=device)
        command[:, 3] = frame != 0
        command[:, 6] = frame == 0
        return command

    motion = SimpleNamespace(stages=stages, names=list(stages), object_state=True, clip_start=starts, clip_end=starts + 20,
                             clip_len=torch.full_like(starts, 21), commands=SimpleNamespace(sample_cmd=sample_cmd))
    done = torch.zeros(2, device=device, dtype=torch.bool)
    env = SimpleNamespace(done_eval=done, failed_eval=done.clone(), a_prev=torch.zeros(2, 29, device=device))
    actions = []

    def reset(_, frames):
        env.f = frames.clone()

    def step(action):
        actions.append(action[:, 0].clone())
        frame = env.f
        env.f = frame + 1
        return dict(s1=None, r=torch.ones(2, device=device), f=frame)

    env.reset, env.step = reset, step
    env.observe = lambda: torch.zeros(2, pi.body_dim, device=device)
    stage_stats = SimpleNamespace(add=lambda *_: None, add_depth_swap=lambda *_: None,
                                  summary=lambda **_: {stage: {} for stage in stages})
    physical = SimpleNamespace(add=lambda *_: None, active=~done, failed=done)
    camera = SimpleNamespace(images=lambda **_: (torch.zeros(2, 1, 18, 32, device=device),), contacts=lambda: None)
    policy_factory = lambda *_, **kw: pi if kw["with_commands"] and kw["predict_rel_root"] else None  # noqa: E731
    scope = load_entrypoint_functions(
        "evaluate", ("validate_eval_branch", "evaluate"),
        torch=torch, TrackingSim=TrackingSim, args=branches, parser=parser, networks=networks,
        TriLatentPolicy=policy_factory, device=device, dev=device, evaluation_weights=lambda ck, online: ck["pi"],
        student_branch=True, camera=camera, motion=motion, mdp=SimpleNamespace(step_reward_limit=lambda f: f.new_ones(2)),
        robot=SimpleNamespace(joint_names=()), CarryStudentTask=lambda *_: None, CarryPhysicalStats=lambda *_: physical,
        CarryStageStats=lambda *_, **__: stage_stats, CommandMode=CommandMode, STAGES=STAGES, N=2, C=2,
        clip_of=clips, selected_clips=clips, clip_names=list(stages), init_depth_gate=init_depth_gate,
        step_depth_gate=step_depth_gate, unflatten_state=lambda *_, **__: None,
    )
    for branch in ("teacher", "live_a"):
        branches.eval_branch = branch
        with patch.object(parser, "error", side_effect=SystemExit(2)) as error:
            try:
                scope["validate_eval_branch"](checkpoint)
            except SystemExit as exc:
                assert exc.code == 2
            error.assert_called_once()
            assert "--eval_branch student" in error.call_args.args[0]
    branches.eval_branch = "student"
    scope["validate_eval_branch"](checkpoint)
    with patch.object(pi, "command_encoded", side_effect=lambda body, z, cmd, alpha: alpha.expand(-1, 29)):
        result = scope["evaluate"](env, checkpoint)
    assert result["eval_branch"] == "student" and result["n_rollouts"] == 2
    assert result["reward_cfg"] == "eval_default"
    ramp = torch.stack(actions)
    torch.testing.assert_close(ramp[:, 0], torch.linspace(1., 0., 11, device=device))
    assert not ramp[:, 1].any()
    print("OK: pure student checkpoint runs the ten-tick evaluation ramp and rejects teacher/live_a")


def check_alternating_gradients(device):
    policy = TriLatentPolicy(10, "direct_body", with_commands=True).to(device)
    policy.priv_encoder.requires_grad_(False)
    policy.cmd_encoder.requires_grad_(False)
    body = torch.randn(2, 10, BODY, device=device, requires_grad=True)
    depth = torch.randn(2, 64, device=device)
    priv = torch.randn(2, PRIV, device=device)
    cmd = torch.randn(2, 7, device=device)
    use_student = torch.tensor([False, True], device=device)
    actual = policy.act_dual(body, depth, priv, cmd, use_student)
    expected_a = policy.act_encoded(body, depth, priv)
    expected_b = policy.command_encoded(body, depth, cmd)
    torch.testing.assert_close(actual, torch.stack((expected_a[0], expected_b[1])))
    torch.testing.assert_close(policy.act_dual(body, depth, priv * float("nan"), cmd, ~torch.zeros_like(use_student)),
                               expected_b)
    actual[1].sum().backward()
    assert body.grad[1, :-1].norm() > 0 and body.grad[0].norm() == 0
    assert all(p.grad is None for p in policy.cmd_encoder.parameters())
    policy.cmd_encoder.requires_grad_(True)
    policy.depth_encoder.requires_grad_(False)
    image = torch.rand(2, 1, 18, 32, device=device)
    student_depth = policy.encode_depth(image)
    policy.act_dual(body, student_depth, priv, cmd, use_student).sum().backward()
    assert any(p.grad is not None for p in policy.cmd_encoder.parameters())
    assert all(p.grad is None for p in policy.depth_encoder.parameters())
    assert all(p.grad is None for p in policy.priv_encoder.parameters())

    actions = torch.ones(3, 2, 29, device=device, requires_grad=True)
    targets = torch.zeros_like(actions, requires_grad=True)
    survival = torch.full((3, 2), .5, device=device, requires_grad=True)
    valid = torch.tensor([[True, True], [True, True], [True, False]], device=device)
    loss = legacy_imagined_dagger(actions, targets, valid, survival, use_student)
    torch.testing.assert_close(loss, loss.new_tensor(29 / 6))
    loss.backward()
    assert targets.grad is None and survival.grad is None
    assert actions.grad[:, 0].count_nonzero() == 0 and actions.grad[-1, 1].count_nonzero() == 0
    torch.testing.assert_close(actions.grad[:2, 1], torch.full_like(actions.grad[:2, 1], 1 / 6))

    critic_a = Critic(8).to(device)
    critic = Critic(8, conditional=True).to(device)
    inputs = torch.randn(2, 8, device=device)
    critic_a.norm.update(inputs)
    critic.load_unconditional(critic_a.state_dict())
    torch.testing.assert_close(critic(inputs, use_student), critic_a(inputs))
    with torch.no_grad():
        critic.net[0].weight[:, -1].fill_(1.)
    torch.testing.assert_close(critic(inputs, torch.zeros_like(use_student)), critic_a(inputs))
    assert (critic(inputs, use_student)[1] - critic_a(inputs)[1]).abs() > 1e-4
    if torch.device(device).type == "cuda":
        p_student = torch.zeros((), device=device)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            selected = torch.rand(2, device=device) < p_student
            captured = policy.act_dual(body, depth, priv, cmd, selected)
        for ratio, expected in ((0., expected_a), (1., expected_b), (0., expected_a)):
            p_student.fill_(ratio)
            graph.replay()
            torch.testing.assert_close(captured, expected)
    print("OK: hard switch, conditional critic migration and Stage 2/3 gradients")


def check_alternating_reward_and_replay(device):
    student_task = CarryStudentTask.__new__(CarryStudentTask)
    student_task.mdp = SimpleNamespace(cfg=RewardCfg())
    student_task.feet, student_task.palms, student_task.arms = [0, 1], [2, 3], [0, 1]
    zeros = torch.zeros(4, 3, device=device)
    root = zeros.clone()
    root[:, 2] = torch.tensor([.78, .1, .78, .1], device=device)
    box = zeros.clone()
    box[:, 2] = torch.tensor([.8, .8, .15, 0.], device=device)
    rotation = torch.eye(3, device=device).expand(4, -1, -1)
    state = (root, rotation, zeros, zeros, zeros, zeros, box, rotation, zeros, zeros)
    scene = torch.zeros(4, 10, device=device)
    scene[:3, :4] = scene.new_tensor([1., .15, .15, .15])
    modes = torch.tensor([CommandMode.CARRY_MOVE] * 3 + [CommandMode.FREE_MOVE], device=device)
    cmd = torch.cat((zeros, torch.eye(4, device=device)[modes]), -1)
    recovery = torch.tensor([False, False, False, True], device=device)
    assert student_task.failure(state, scene, modes, recovery).tolist() == [False, True, True, False]
    assert (student_task.failure(state, scene, modes, recovery, soft=True) > .5).tolist() == [False, True, True, False]
    terms = dict(track=torch.full_like(scene[:, 0], MAX_STEP_REWARD),
                 body_style=torch.full_like(scene[:, 0], 2 * CONTROL_DT),
                 box_track=scene[..., 0] * 3 * CONTROL_DT,
                 action_rate=torch.zeros(4, device=device), joint_limit=torch.zeros(4, device=device),
                 body_p=torch.zeros(4, 4, 3, device=device), body_v=torch.zeros(4, 4, 3, device=device))
    contacts = torch.ones(4, 4, device=device)
    assert torch.isfinite(student_task.reward(state, scene, cmd, contacts, terms, .25, 1.)).all()
    soft = student_task.reward(state, scene, cmd, contacts, terms, .25)
    moved = student_task.reward(state, scene, cmd, contacts, dict(terms, box_track=terms["box_track"] + 1), .25)
    torch.testing.assert_close(moved - soft, torch.full_like(soft, .4))
    local_y_up = rotation.new_tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).expand_as(rotation)
    held_box = root + root.new_tensor([.25, 0, .04])
    held = (*state[:6], held_box, local_y_up, zeros, zeros)
    turned = (*state[:6], held_box, rotation, zeros, zeros)
    near = student_task.reward(held, scene, cmd, contacts, terms, .25)
    sideways = student_task.reward(turned, scene, cmd, contacts, terms, .25)
    farther = (*held[:6], held_box + root.new_tensor([.10, 0., 0.]), *held[7:])
    assert near[0] > sideways[0] + .49 * CONTROL_DT
    assert near[0] > student_task.reward(farther, scene, cmd, contacts, terms, .25)[0]
    command_reward = student_task.reward(held, scene, cmd, contacts, terms, .25, 1.)
    torch.testing.assert_close(command_reward[0], near[0])
    torch.testing.assert_close(command_reward, student_task.reward(
        held, scene, cmd, contacts, dict(terms, track=terms["track"] + 1., box_track=terms["box_track"] + 1.), .25, 1.,
    ))

    place = state[6].new_tensor([0., 0., .81]).expand_as(box).clone().requires_grad_()
    placing = (*state[:6], place, local_y_up, zeros, zeros)
    place_cmd = torch.cat((zeros, torch.eye(4, device=device)[torch.full_like(modes, CommandMode.LOWER_PLACE)]), -1)
    place_reward = student_task.reward(placing, scene, place_cmd, contacts, terms, .25, 1.)
    assert torch.autograd.grad(place_reward.sum(), place)[0][0, 2] < -.001

    stage = torch.tensor([0, 0, 2, 2], device=device)
    evaluations = torch.arange(4, device=device)
    student_task.stages = stage
    student_task.mdp.motion = SimpleNamespace(scenes=scene, clip_end=evaluations * 3 + 2,
                                              recovery_complete=stage.new_tensor([0, 0, 0, 1]).bool())
    physical = CarryPhysicalStats(student_task, evaluations)
    release = contacts.bool().clone()
    release[1:, 2:] = False
    endpoint_root, endpoint_box = root.clone(), held_box.clone()
    endpoint_root[:, 2] = .50
    endpoint_box[:2, 2] = .78
    endpoint_box[2:, 2] = .16
    end_scene = physical.scenes
    end_scene[:, :4] = scene.new_tensor([1., .15, .15, .15])
    endpoint_box[2:, :2] = 0.
    final = (endpoint_root, *state[1:6], endpoint_box, local_y_up, zeros, zeros)
    physical.add(final, contacts.bool(), place_cmd, physical.ends - 2)
    assert not physical.completed.any()
    final_box = endpoint_box.clone()
    final_box[:2, 2] = .64
    physical.add((*final[:6], final_box, *final[7:]), release, place_cmd, physical.ends - 1)
    assert physical.completed.tolist() == [True, False, True, False]
    assert not physical.active.any() and not physical.failed.any()

    replay = ReplayBuffer(4, 2, device, 29, 33, object_state=True, tri_latent=True, tri_variant="direct_body",
                          with_commands=True, with_student=True)
    for i in range(6):
        transition = {key: torch.zeros_like(value[0]) for key, value in replay.data.items()}
        transition["body"].fill_(i)
        transition["cmd"].fill_(i)
        transition["cmd_state"][:] = torch.tensor([36, 1, 0, 14], device=device)
        transition["f"].fill_(i)
        transition["is_student"][:] = torch.tensor([False, i >= 4], device=device)
        transition["ep_step"][:] = torch.tensor([i, max(0, i - 4)], device=device)
        replay.add(transition)
    start, hist = replay.starts_at(torch.tensor([3, 3], device=device), torch.arange(2, device=device), 3)
    cs = CommandState.from_replay(start["f"], start["cmd"], start["cmd_state"])
    assert cs.hold_left.tolist() == [14, 14] and cs.last_frame.tolist() == [5, 5]
    assert cs.held_velocity[:, 0].tolist() == [5., 5.] and start["is_student"].tolist() == [False, True]
    assert hist["body"][:, :, 0].tolist() == [[3., 4., 5.], [4., 4., 5.]]
    print("OK: carry box axis and hold pose, place shaping, physical endpoints and replay command holds")


def check_p2_reward_cap_and_floor_place(device):
    task = CarryStudentTask.__new__(CarryStudentTask)
    mdp = MDP.__new__(MDP)
    mdp.cfg = RewardCfg(w_foot_pos=.5, w_box_ori=1.2, w_action_rate=-.05)
    mdp.feet = [0, 1]
    scene = torch.zeros(4, 10, device=device)
    scene[:3, :4] = scene.new_tensor([1., .15, .15, .15])
    mdp.motion = SimpleNamespace(object_state=True, scene=lambda frames: scene[frames])
    task.mdp = mdp
    frames = torch.arange(4, device=device)
    cap = task.track_cap(frames)
    torch.testing.assert_close(cap, mdp.step_reward_limit(frames))
    torch.testing.assert_close(cap, MAX_STEP_REWARD + (.5 + 3.7 * scene[:, 0]) * CONTROL_DT)

    root = scene.new_tensor([0., 0., .8]).expand(4, -1)
    box = scene.new_tensor([[0., 0., .18], [0., 0., .18], [0., 0., .20], [0., 0., .18]])
    velocity = torch.zeros_like(root)
    box_velocity = velocity.clone()
    box_velocity[1, 2] = -.16
    rotation = torch.eye(3, device=device).expand(4, -1, -1)
    state = (root, rotation, velocity, velocity, velocity, velocity, box, rotation, box_velocity, velocity)
    torch.testing.assert_close(task.box_bottom(state, scene)[0], box.new_tensor(.03))
    contacts = torch.zeros(4, 4, dtype=torch.bool, device=device)
    missing = torch.zeros(4, dtype=torch.bool, device=device)
    success = task.physical_success(state, scene, contacts, frames.new_full((4,), 2), missing, missing)
    assert success.tolist() == [True, False, False, False]
    print("OK: Model B positive tracking cap, ground box bottom and release velocity")


def check_p0_policy_and_world(device):
    policy = TriLatentPolicy(10, P0_VARIANT).to(device)
    world = WorldModel(29, 33, hidden=(32, 32), object_state=True, **tri_world_kwargs(P0_VARIANT)).to(device)
    assert policy.actor[0].in_features == 1310 and world.net[0].in_features == 158
    assert world.dynamics_head.out_features == 4 * 82 + 2 and not hasattr(world, "priv_delta")
    assert policy.actor[-1].weight.abs().max() <= .01 / 16 and not policy.actor[-1].bias.any()

    obs = torch.randn(4, 124, device=device)
    body = obs[:, None, :99].expand(-1, 10, -1)
    goal = torch.randn(4, 881, device=device)
    goal[:, 730] = goal.new_tensor([0, 1, 0, 1])
    priv = policy.privileged(obs, goal)
    assert priv.shape == (4, 905)
    torch.testing.assert_close(priv[:, :24], obs[:, 100:])
    torch.testing.assert_close(priv[:, 24:], goal)
    image = torch.rand(4, 1, 18, 32, device=device)
    depth = policy.encode_depth(image)
    assert depth.shape[-1] == 64 and depth.abs().max() <= 1
    assert policy.encode_priv(priv).abs().max() <= 1
    features = policy.actor_features(body, depth, priv)
    command = policy.command(features, body[:, -1])
    torch.testing.assert_close(command, policy.command(features, body[:, -1] + 100), atol=0, rtol=0)
    torch.testing.assert_close(command[::2], policy(body, 1 - image, priv)[::2], atol=0, rtol=0)
    with patch("torch.rand", return_value=depth.new_tensor([[.9], [.09], [.2], [.11]])):
        changed = policy.actor_depth(depth, priv, depth_dropout=True)
    assert not changed[:3].any()
    torch.testing.assert_close(changed[3], depth[3])
    heads = ReconstructionHeads(10, P0_VARIANT).to(device)
    sum(heads.sensor_losses(policy, priv, priv, image, image)).backward()
    for module in (policy.depth_ln, policy.priv_ln):
        assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())

    replay = ReplayBuffer(4, 1, device, 29, 33, object_state=True, tri_latent=True, tri_variant=P0_VARIANT)
    replay.size = 4
    replay.data["ep_step"][:, 0] = torch.arange(4, device=device)
    replay.data["relative"][:, 0, 0] = torch.arange(4, device=device).float()
    start, history = replay.starts_at(torch.tensor([2], device=device), torch.tensor([0], device=device), 4)
    assert history["relative"][0, :, 0].tolist() == [0., 0., 1., 2.]
    torch.testing.assert_close(start["relative"], history["relative"][:, -1])

    v = torch.zeros(4, 3, device=device)
    R = torch.eye(3, device=device).expand(4, -1, -1)
    q = torch.zeros(4, 29, device=device, requires_grad=True)
    state = v, R, v, v, q, q * 0, v, R, v, v
    action = torch.randn_like(q, requires_grad=True)
    xi = torch.randn(4, 33, device=device)
    scene = torch.zeros(4, 10, device=device)
    scene[:, 0] = goal[:, 730]
    scene[:, 1:4] = .15
    y = torch.zeros(4, world.dynamics_head.out_features, device=device)
    y[:, :4 * world.out_dim:world.out_dim] = torch.arange(1, 5, device=device).float()
    y[:, -2:] = y.new_tensor([[-80, -80], [80, -80], [-80, 80], [80, 80]])
    modes, _ = world._step_physics(state, y, scene)
    torch.testing.assert_close(modes[0][:, 0], y.new_tensor([1., 2., 3., 4.]))

    torch.nn.init.normal_(world.dynamics_head.weight, std=.015)
    torch.nn.init.normal_(world.depth_dynamics[-1].weight, std=.01)
    z = depth.detach().requires_grad_()
    next_state, contacts, next_depth = world.step_latent(state, action, action, xi, scene, z)
    other_state, other_contacts, other_depth = world.step_latent(state, action, action, xi, scene, -z)
    for a, b, expected in zip(next_state, other_state, world.step(state, action, action, xi, scene)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(a, expected, atol=0, rtol=0)
    assert contacts.shape[-1] == 4
    torch.testing.assert_close(contacts, other_contacts, atol=0, rtol=0)
    assert (next_depth - other_depth).abs().max() > 0
    z_grad, q_grad, a_grad, phys_grad, depth_grad = torch.autograd.grad(next_depth.square().sum(),
        (z, q, action, world.dynamics_head.weight, world.depth_dynamics[-1].weight), allow_unused=True)
    assert q_grad is None and a_grad is None and phys_grad is None
    assert z_grad.abs().sum() > 0 and depth_grad.abs().sum() > 0
    print("OK: P0 actor control, modality masking, replay history, mixed contact modes and visual gradient isolation")


def check_p0_contact_and_reward(device):
    motion = object.__new__(MotionLib)
    motion.clip_len = torch.tensor([8, 8, 96, 96], device=device)
    motion.body_p = torch.zeros(208, 2, 3, device=device)
    motion.body_v = torch.zeros_like(motion.body_p)
    motion.body_p[..., 2] = .035
    motion.body_p[8:16, :, 2] = .09
    motion.body_p[8:16, 1, 2] = .11
    motion.body_p[46:92, :, 2] = .09
    motion.body_p[142:188, :, 2] = .09
    motion.body_p[5, 0, 2] = .10
    motion.body_v[[1, 2, 7], 0, 0] = 1.0
    motion.body_v[2, 1, 0] = .7
    motion.set_ref_contact([0, 1], calibrated=True, local_floor_clips=(2,))
    assert motion.ref_contact[[1, 2, 8], 0].all()
    assert not motion.ref_contact[[5, 7], 0].any()
    assert motion.ref_contact[2, 1] == 1
    assert motion.ref_contact[68].all() and not motion.ref_contact[164].any()
    torch.testing.assert_close(motion.ref_foot_offset[8], motion.body_p.new_full((2,), .048))
    assert torch.equal(*motion.ref_foot_offset.unbind(-1))

    frames = torch.arange(2, device=device)
    plane = torch.zeros(2, 3, device=device)
    rotation = torch.eye(3, device=device).expand(2, -1, -1)
    bp = torch.zeros(2, 2, 3, device=device)
    bp[..., 2] = .035
    bp[1, 0, 2] += .0473
    bR = rotation[:, None].expand(-1, 2, -1, -1)
    bv = torch.zeros_like(bp)
    target = torch.zeros_like(bp)
    target[..., 2] = .09
    scene = plane.clone()
    scene[1, 0] = 1
    cfg = RewardCfg(w_foot_pos=.5, w_box_ori=1.2, w_action_rate=-.05, term_body_pos=.05)
    mdp = object.__new__(MDP)
    mdp.cfg, mdp.feet = cfg, [0, 1]
    mdp.term_bodies = frames
    mdp.kin = SimpleNamespace(forward=lambda *_: (bp, bR, bv, bv))
    mdp.motion = SimpleNamespace(object_state=True, root_p=plane, root_R=rotation, body_p=target, body_R=bR,
        body_v=bv, body_w=bv, box_pos=plane, box_rot=rotation, ref_foot_offset=target[..., 2] - .035, scene=lambda f: scene[f],
        box_state=lambda f: (plane[f], rotation[f], plane[f], plane[f]))
    q = torch.zeros(2, 29, device=device)
    mdp.soft_lo, mdp.soft_hi = q[0] - 1, q[0] + 1
    state = plane, rotation, plane, plane, q, q, plane, rotation, plane, plane
    torch.testing.assert_close(mdp.step_reward_limit(frames), plane.new_tensor([.110, .184]))
    upgraded, calibrated = mdp.reward(state, frames, q, q, terms=True)
    corrected = plane.new_tensor([0., .0473**2 / 2])
    torch.testing.assert_close(calibrated["e_body_pos"], corrected)
    torch.testing.assert_close(calibrated["e_key_body_pos"], plane.new_full((2,), .055**2))
    term = mdp.termination(state, frames, terms=calibrated)
    assert term.all() and torch.equal(term, mdp.termination(state, frames))
    offset = mdp.motion.ref_foot_offset
    mdp.motion.ref_foot_offset = None
    _, uncalibrated = mdp.reward(state, frames, q, q, terms=True)
    torch.testing.assert_close(calibrated["e_key_body_pos"], uncalibrated["e_key_body_pos"], atol=0, rtol=0)
    assert torch.equal(term, mdp.termination(state, frames, terms=uncalibrated))
    mdp.motion.ref_foot_offset = offset
    mdp.cfg = replace(cfg, w_foot_pos=0., w_box_ori=.5)
    baseline, details = mdp.reward(state, frames, q, q, terms=True)
    torch.testing.assert_close(details["e_body_pos"], uncalibrated["e_body_pos"], atol=0, rtol=0)
    expected = .5 * torch.exp(-corrected / cfg.foot_pos_std**2)
    expected += torch.exp(-corrected / cfg.body_pos_std**2) - torch.exp(-details["e_body_pos"] / cfg.body_pos_std**2)
    expected[1] += .7
    torch.testing.assert_close(upgraded - baseline, expected * CONTROL_DT)
    print("OK: P0 clip-local contact calibration, low-foot gap filling and calibrated foot/box reward increments")


def check_p1_supervision(device):
    policy = TriLatentPolicy(10, P1_VARIANT).to(device)
    heads = ReconstructionHeads(10, P1_VARIANT).to(device)
    assert (heads.priv[0].out_features, heads.priv[2].out_features) == (512, 1024)

    tri = object.__new__(TriLatentUpdates)
    tri.policy, tri.decoders, tri.teacher = policy, heads, None
    image = torch.rand(2, 1, 18, 32, device=device)
    tri.depth_metrics = image.new_zeros(2 * len(DEPTH_GEOMETRY_METRICS) + 1)
    with torch.no_grad():
        clean = heads.reconstruct_depth(policy.encode_depth(image))
        clean[..., 0, 0] += .25
        clean[..., 1, 1] += .1
    foreground = torch.zeros_like(image, dtype=torch.uint8)
    foreground[..., 0, 0] = 255
    box = image.new_zeros(2, 25)
    box[0, [0, 4, 22]] = 1.
    visible = torch.tensor([True, False], device=device)
    height = image.new_zeros(2)
    depth, geometry = tri._depth_supervision(image, clean, box, visible, foreground, visible, height, height, visible)
    torch.testing.assert_close(depth, depth.new_tensor((5 * .25 + .1) / (18 * 32 + 4)))
    torch.testing.assert_close(tri.depth_metrics[5:10], image.new_tensor([2, 1, 1, 1, 1]))
    geometry.backward()
    for module in (policy.depth_encoder, policy.depth_ln, heads.depth_box_head):
        assert sum(p.grad.abs().sum() for p in module.parameters()) > 0
    assert all(p.grad is None for p in policy.actor.parameters())

    priv = image.new_zeros(4, 905)
    priv[:, policy.presence_index] = 1.
    priv[0, 3] = priv[1, 0] = priv[2, 24 + 44] = priv[3, 24 + 15] = 1.
    with torch.no_grad():
        for param in heads.priv.parameters():
            param.zero_()
        losses = torch.stack([heads.priv_loss(policy, x, x) for x in priv.split(1)])
    base = torch.nn.functional.binary_cross_entropy_with_logits(image.new_zeros(()), image.new_ones(())) / 4
    losses = losses - base
    torch.testing.assert_close(losses[::2], 3 * losses[1::2], atol=1e-7, rtol=1e-5)

    replay = ReplayBuffer(3, 2, device, 29, 33, object_state=True, tri_latent=True, tri_variant=P1_VARIANT, mirror_depth=True)
    for step in range(5):
        tr = {key: torch.zeros_like(value[0]) for key, value in replay.data.items()}
        tr["f"].fill_(step)
        tr["depth1"].fill_(step)
        tr["clean1"].fill_(step + 1)
        tr["foreground1"].fill_(step + 10)
        tr["s1"][:, 0] = step + 20
        tr["mirror_depth1"].fill_(-step)
        tr["cut"][1] = True
        replay.add(tr)
    indices = torch.tensor([0, 1], device=device)
    w = replay.windows_at(indices, indices, 2)
    assert w["mask"].tolist() == [[1., 1.], [1., 0.]]
    assert w["depth1"][:, 0, 0, 0, 0].tolist() == [2., -3.]
    assert w["recon_depth"][:, 0, 0, 0].tolist() == [2., 3.]
    assert w["clean1"][:, 0, 0, 0].tolist() == [3., 4.]
    assert w["foreground1"][:, 0, 0, 0].tolist() == [12, 13]
    assert w["s1"][:, 0, 0].tolist() == [22., 23.]
    print("OK: P1 geometry gradients, 5x foreground and 3x privileged errors, aligned terminal replay labels")


def check_p1_rates_and_sampling(device):
    assert cosine_lr(4e-4, .05, 16_000, 0) == 4e-4
    assert math.isclose(cosine_lr(4e-4, .05, 16_000, 8000), 2.1e-4)
    assert math.isclose(cosine_lr(4e-4, .05, 16_000, 16_000), 2e-5)
    assert math.isclose(cosine_lr(4e-4, .05, 30_000, 32_000), 2e-5)
    model = torch.nn.ModuleList([networks.mlp(4, [8, 8], 3), torch.nn.Linear(4, 3)]).to(device)
    optimizer = MuonAdam(model, [model[0]], lr=4e-4, fused=False)
    slow_adam_group(optimizer.adam, model[1].parameters(), .25)
    base, slow = optimizer.adam.param_groups
    assert {id(p) for p in slow["params"]} == {id(p) for p in model[1].parameters()}
    assert not ({id(p) for p in slow["params"]} & {id(p) for p in base["params"]})
    optimizer.load_state_dict(optimizer.state_dict())
    assert optimizer.adam.param_groups[1]["lr_scale"] == .25

    stages = torch.tensor([0, 1, 2, 3, 3, 4], device=device)
    counts = stages.bincount(minlength=5)
    floor = stage_floor_targets(counts)
    torch.testing.assert_close(floor, floor.new_tensor([0., 0., 0., .08, .08]))
    assert stage_floor_targets(stages[:-1].bincount(minlength=5))[-1] == 0.
    probs = floor.new_tensor([.45, .22, .14, .01, .02, .16])
    adjusted = apply_stage_reset_floor(probs, stages, counts, floor)
    torch.testing.assert_close(adjusted.sum(), floor.new_ones(()), atol=1e-6, rtol=0)
    torch.testing.assert_close(adjusted[3:5], floor.new_tensor([.035, .045]))
    assert floor[-1] <= adjusted[-1] <= probs[-1]
    above = floor.new_tensor([.38, .22, .14, .04, .06, .16])
    assert torch.equal(apply_stage_reset_floor(above, stages, counts, floor), above)

    sweep = [(torch.arange(size, device=device), count) for size, count in ((100, 10), (10, 5), (20, 4))]
    expected = floor.new_tensor([10.] * 10 + [2.] * 5 + [5.] * 4)
    torch.testing.assert_close(inverse_sweep_weights(sweep), expected / expected.mean())
    focus = cap_stage_focus(floor.new_tensor([0., .08, .15, .02, .05, .70]), stages, counts)
    torch.testing.assert_close(focus.sum(), floor.new_ones(()))
    torch.testing.assert_close(focus[-1], floor.new_tensor(.35))
    assert (torch.zeros_like(floor).index_add_(0, stages, focus) <= .35 + 1e-6).all()
    sparse = cap_stage_focus(floor.new_tensor([1., 0.]), stages[:2], stages[:2].bincount(minlength=5))
    torch.testing.assert_close(sparse, floor.new_tensor([.5, .5]))
    sim = object.__new__(TrackingSim)
    sim.motion = SimpleNamespace(num_bins=len(stages))
    sim.bin_G = sim.bin_fail = torch.zeros_like(probs)
    sim.G_max = torch.ones_like(probs)
    sim.bin_w_avg = torch.full_like(probs, 1 / len(stages))
    sim.fail_reset, sim.focus_static, sim.focus_share = 0., False, 1.
    sim.focus_q = floor.new_tensor([1., 0., 0., 0., 0., 0.])
    sim.bin_stage, sim.stage_counts, sim.stage_reset_floor = stages, counts, floor
    sim.student_curriculum, sim.bin_prior = False, None
    sim.stage_reset_cap = torch.ones_like(floor)
    torch.testing.assert_close(sim.reset_probabilities(), floor.new_tensor([.84, 0., 0., .04, .04, .08]))
    rotation = torch.eye(3, device=device)
    half = floor.new_tensor([.5, .5, .5])
    pos = floor.new_tensor([[.8, 0., 0.], [1.02, 0., 0.]])
    torch.testing.assert_close(_box_gap(torch.zeros_like(pos), rotation, half, pos, rotation, half),
                               floor.new_tensor([-.2, .02]))
    print("OK: P1 Adam groups, cosine schedule, reset floors after probe mixing and signed collision clearance")


def check_carry_reset_fallback(device):
    robot = task_robot("g1", "box_carry")
    kin = Kinematics(robot, device)
    sim_model = Scene(make_scene_cfg(robot, 1, True), device=device).compile()
    reset = CarryResetNoise(sim_model, kin)
    p = torch.zeros(4, 3, device=device)
    p[:, 2] = 1.4
    zero = torch.zeros_like(p)
    R = torch.eye(3, device=device).expand(4, -1, -1)
    q = p.new_tensor(robot.default_joint_pos_list()).expand(4, -1).clone()
    box_p = p.new_tensor([2., 0., 1.]).expand_as(p)
    scene = p.new_zeros(4, 10)
    scene[:, 0] = scene.new_tensor([1., 1., 1., 0.])
    scene[:, 1:4] = .15
    scene[:, 4] = scene.new_tensor([3., 2.396, 2.374, 3.])
    scene[:, 6] = 1.
    state = (p, R, zero, zero, q, torch.zeros_like(q), box_p, R, zero, zero)
    shift = torch.zeros_like(p)
    shift[:, 0] = .06
    result = reset.perturb(state, scene, shift, zero, torch.zeros_like(q))
    expected_shift = p.new_tensor([.06, .03, 0., 0.])
    torch.testing.assert_close(result[0][:, 0] - p[:, 0], expected_shift)
    torch.testing.assert_close(result[6] - result[0], box_p - p)
    assert (reset.clearances(result, scene) >= reset.clearances(state, scene).clamp_max(0.) - .004).all()

    # Place the real G1 soles on the ground and the box on a table one meter ahead.
    p[:, 2] -= reset._clearance_parts(state, scene)[0].amin(-1)
    box_p = p.new_tensor((1., 0., .81)).expand_as(p)
    scene[:, 0] = 1.
    scene[:, 4:7] = p.new_tensor((1., 0., .65))
    box_v, box_w = zero + p.new_tensor((.01, 0., 0.)), zero + p.new_tensor((0., 0., .01))
    state = (p, R, zero, zero, q, torch.zeros_like(q), box_p, R, box_v, box_w)
    base_foot, _, _, table = reset._clearance_parts(state, scene)
    torch.testing.assert_close(base_foot.amin(-1), zero[:, 0], atol=1e-6, rtol=0)
    torch.testing.assert_close(table[:, 0], zero[:, 0], atol=1e-6, rtol=0)
    angles = p.new_tensor([[.04, .04, 0.], [-.04, .04, 0.], [.04, -.04, 0.], [-.04, -.04, 0.]])
    delta = torch.where(torch.arange(q.shape[-1], device=device) % 2 == 0, .04, -.04).type_as(q).expand_as(q)
    result = reset.perturb(state, scene, zero, angles, delta)
    assert ((result[4] - q).abs().mean(-1) > .015).all()
    assert (result[0][:, 2] > p[:, 2]).any()
    for actual, original in zip(result[6:], state[6:]):
        torch.testing.assert_close(actual, original, atol=0, rtol=0)
    assert (reset.clearances(result, scene) >= reset.clearances(state, scene).clamp_max(0.) - .004).all()
    print("OK: carry reset uses collider geometry for full, half and reference perturbation fallbacks")


def check_p2_wrist_geometry(device):
    robot = task_robot("g1", "box_carry")
    kin = Kinematics(robot, device)
    layout = XiLayout(robot, device)
    world = WorldModel(29, layout.dim, hidden=(32, 32), object_state=True, **tri_world_kwargs(P2_VARIANT, kin)).to(device)
    p = torch.zeros(3, 3, device=device)
    R = torch.eye(3, device=device).expand(3, -1, -1)
    q = p.new_tensor(robot.default_joint_pos_list()).expand(3, -1).clone().requires_grad_()
    v, w, qd = torch.randn_like(p), .3 * torch.randn_like(p), torch.randn_like(q)
    box_p = p + p.new_tensor((.2, .1, .2))
    scene = p.new_zeros(3, 10)
    scene[:, 0] = scene.new_tensor([1., 0., 1.])
    scene[:, 1:4] = scene.new_tensor((.12, .25, .23))
    state = (p, R, v, w, q, qd, box_p, R, v, w)
    features = world.wrist_geometry(state, scene).unflatten(-1, (2, 9))
    idx = [kin.body_names.index(name) for name in ("left_palm_link", "right_palm_link")]
    palm_p, _, palm_v, _ = kin.forward(*state[:6], all_bodies=True)
    delta = palm_p[:, idx] - box_p[:, None]
    valid = scene[:, 0].bool()
    half = scene[:, None, 1:4]
    torch.testing.assert_close(features[valid, :, :3], ((delta - half) / .15).tanh()[valid])
    torch.testing.assert_close(features[valid, :, 3:6], ((-delta - half) / .15).tanh()[valid])
    expected_v = palm_v[:, idx] - v[:, None] - torch.cross(w[:, None].expand_as(delta), delta, dim=-1)
    torch.testing.assert_close(features[valid, :, 6:], (expected_v / .5).tanh()[valid])
    assert features.abs().max() <= 1 and not features[~valid].any() and not features.requires_grad
    assert isinstance(world.wrist_head[1], torch.nn.LayerNorm)
    basis = so3_exp(p.new_tensor((.2, -.4, .5)))
    translate = p.new_tensor((.53, -.4, .6))
    transformed = (mv3(basis, p) + translate, basis @ R, mv3(basis, v), mv3(basis, w), q, qd,
                   mv3(basis, box_p) + translate, basis @ R, mv3(basis, v), mv3(basis, w))
    torch.testing.assert_close(world.wrist_geometry(transformed, scene), features.flatten(1), atol=2e-6, rtol=1e-5)
    mirror = Mirror(robot, layout.slices, device)
    expected = features.flip(1)[..., [0, 1, 5, 3, 4, 2, 6, 7, 8]].clone()
    expected[..., 8] *= -1
    torch.testing.assert_close(world.wrist_geometry(mirror.state(state), mirror.box_scene(scene)).unflatten(-1, (2, 9)),
                               expected, atol=8e-5, rtol=1e-4)
    torch.nn.init.normal_(world.wrist_head[-1].weight, std=.01)
    action, xi = torch.zeros_like(q), p.new_zeros(3, layout.dim)
    predicted, logits = world.step_carry(state, action, action, xi, scene)
    for actual, expected_state in zip(predicted, world.step(state, action, action, xi, scene)):
        torch.testing.assert_close(actual, expected_state, atol=0, rtol=0)
    contact_grads = torch.autograd.grad(logits[..., 2:].sum(), (world.dynamics_head.weight, world.wrist_head[0].weight),
                                        allow_unused=True)
    assert contact_grads[0] is None or not contact_grads[0].any()
    assert contact_grads[1][..., -18:].abs().sum() > 0
    print("OK: P2 rotating box-frame wrist features, rigid motion and mirror consistency, isolated dynamics output")


def check_causal_gradient_groups(device):
    kin = Kinematics(task_robot("g1", "box_carry"), device)
    for variant in (P0_VARIANT, P1_VARIANT, P2_VARIANT):
        policy, heads = TriLatentPolicy(10, variant).to(device), ReconstructionHeads(10, variant).to(device)
        world = WorldModel(29, 33, hidden=(32,), object_state=True, **tri_world_kwargs(variant, kin)).to(device)
        tri = TriLatentUpdates(policy, world, heads, None, None, None, None, SimpleNamespace(tri_actor_input="residual"))
        modules = (world, heads, policy.priv_encoder, policy.priv_ln, policy.depth_encoder, policy.depth_ln)
        params = [p for module in modules for p in module.parameters()]
        tri.validate_wm_clip_params(params)
        with torch.no_grad():
            groups = tuple(next(iter(module.parameters())) for module in (world, policy.priv_encoder, policy.depth_encoder))
            for p, magnitude in zip(groups, (200., .25, .75)):
                p.grad = torch.zeros_like(p)
                p.grad.flatten()[0] = magnitude
            tri._clip_wm_gradients(params)
            for p, magnitude in zip(groups, (1., .25, .75)):
                torch.testing.assert_close(p.grad.norm(), p.new_tensor(magnitude), atol=0, rtol=0)
    print("OK: independent physics, privileged and depth gradient clipping for P0, P1 and P2")


def check_p2_rung3_fixes(device):
    robot = task_robot("g1", "box_carry")
    kin = Kinematics(robot, device)
    layout = XiLayout(robot, device)

    # 1. Differentiable vs detached wrist contact geometry in WorldModel.step_carry.
    world = WorldModel(29, layout.dim, hidden=(32, 32), object_state=True, **tri_world_kwargs(P2_VARIANT, kin)).to(device)
    torch.nn.init.normal_(world.dynamics_head.weight, std=.02)
    torch.nn.init.normal_(world.wrist_head[-1].weight, std=.02)
    p = torch.zeros(2, 3, device=device)
    R = torch.eye(3, device=device).expand(2, -1, -1)
    q = p.new_tensor(robot.default_joint_pos_list()).expand(2, -1).clone().requires_grad_()
    action = torch.zeros_like(q, requires_grad=True)
    xi = torch.zeros(2, layout.dim, device=device)
    scene = p.new_zeros(2, 10)
    scene[:, 0] = 1.
    scene[:, 1:4] = .15
    box_p = p + p.new_tensor([.35, 0., .10])
    state = (p, R, p, p, q, q * 0, box_p, R, p, p)
    _, logits_det = world.step_carry(state, action, action, xi, scene, detach_wrist_state=True)
    g_dyn_det = torch.autograd.grad(logits_det[..., 2:].sum(), world.dynamics_head.weight, allow_unused=True)[0]
    assert g_dyn_det is None or not g_dyn_det.any()
    _, logits_diff = world.step_carry(state, action, action, xi, scene, detach_wrist_state=False)
    g_q, g_a, g_dyn = torch.autograd.grad(logits_diff[..., 2:].sum(), (q, action, world.dynamics_head.weight))
    assert g_q.abs().sum() > 0 and g_a.abs().sum() > 0 and g_dyn.abs().sum() > 0

    # 2. Five-stage student reset floors/caps and within-stage manipulation bin prior.
    bin_stages = torch.tensor([0, 0, 1, 1, 2, 2, 3, 4], device=device)
    counts = bin_stages.bincount(minlength=5)
    floors, caps = student_stage_bounds(counts)
    skewed = floors.new_tensor([.01, .01, .04, .04, .02, .02, .01, .85])
    clamped = clamp_stage_reset_probs(skewed, bin_stages, counts, floors, caps)
    stage_mass = torch.zeros_like(floors).index_add_(0, bin_stages, clamped)
    torch.testing.assert_close(clamped.sum(), floors.new_ones(()), atol=1e-6, rtol=0)
    assert (stage_mass >= floors - 1e-6).all() and (stage_mass <= caps + 1e-6).all()
    assert float(stage_mass[4]) <= .08 + 1e-6 and float(stage_mass[0]) >= .17 - 1e-6 and float(stage_mass[2]) >= .24 - 1e-6

    mock_motion = SimpleNamespace(
        num_bins=6, bin_clip=torch.tensor([0, 0, 1, 1, 1, 2], device=device),
        clip_stage=torch.tensor([0, 2, 3], device=device),
        bin_start=torch.tensor([0, 50, 100, 150, 200, 250], device=device),
        clip_start=torch.tensor([0, 100, 250], device=device), clip_end=torch.tensor([99, 249, 299], device=device),
        commands=SimpleNamespace(mode_id=torch.cat((
            torch.full((50,), int(CommandMode.APPROACH_LIFT), dtype=torch.uint8, device=device),
            torch.full((50,), int(CommandMode.CARRY_MOVE), dtype=torch.uint8, device=device),
            torch.full((120,), int(CommandMode.LOWER_PLACE), dtype=torch.uint8, device=device),
            torch.full((30,), int(CommandMode.FREE_MOVE), dtype=torch.uint8, device=device),
            torch.full((50,), int(CommandMode.FREE_MOVE), dtype=torch.uint8, device=device),
        ))),
    )
    prior = manipulation_bin_prior(mock_motion)
    torch.testing.assert_close(prior, prior.new_tensor([4. / 3., 2. / 3., 1.2, 1.2, 0.6, 1.0]))

    # 3. Multi-scale lift reach, elevated-table place clearance (zero box-push grad), and 03 tail free gate.
    task = CarryStudentTask.__new__(CarryStudentTask)
    task.mdp = SimpleNamespace(cfg=RewardCfg())
    task.feet, task.palms, task.arms = [0, 1], [2, 3], [0, 1]
    n = 2
    zeros = torch.zeros(n, 3, device=device)
    root = zeros.clone()
    root[:, 2] = .78
    rot = torch.eye(3, device=device).expand(n, -1, -1)
    far_box = root.new_tensor([[1.50, 0., .20], [1.50, 0., .20]])
    far_palms = torch.zeros(n, 4, 3, device=device, requires_grad=True)
    lift_scene = root.new_zeros(n, 10)
    lift_scene[:, :4] = root.new_tensor([1., .15, .15, .15])
    lift_cmd = torch.cat((zeros, torch.eye(4, device=device)[torch.full((n,), CommandMode.APPROACH_LIFT, device=device)]), -1)
    base_terms = dict(track=torch.zeros(n, device=device), body_style=torch.full((n,), 2 * CONTROL_DT, device=device),
                      box_track=torch.zeros(n, device=device), action_rate=torch.zeros(n, device=device),
                      joint_limit=torch.zeros(n, device=device), body_p=far_palms,
                      body_v=torch.zeros(n, 4, 3, device=device))
    lift_state = (root, rot, zeros, zeros, zeros, zeros, far_box, rot, zeros, zeros)
    lift_rew = task.reward(lift_state, lift_scene, lift_cmd, torch.zeros(n, 4, device=device), base_terms, .25, 1.)
    palm_grad = torch.autograd.grad(lift_rew.sum(), far_palms)[0]
    assert (palm_grad[:, 2:, 0] > 1e-4).all()

    table_scene = lift_scene.clone()
    table_scene[:, 7:10] = root.new_tensor([.60, 0., .60])  # table2 top at z = 0.62
    place_box = root.new_tensor([[.60, 0., .77], [.79, 0., .77]], requires_grad=True)
    local_y_up = rot.new_tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).expand_as(rot)
    place_palms = torch.zeros(n, 4, 3, device=device)
    place_palms[0, 2] = root.new_tensor([.60, .28, .77])
    place_palms[0, 3] = root.new_tensor([.60, -.28, .77])
    place_palms[1, 2] = root.new_tensor([.79, .28, .77])
    place_palms[1, 3] = root.new_tensor([.79, -.28, .77])
    place_terms = dict(base_terms, body_p=place_palms)
    place_cmd = torch.cat((zeros, torch.eye(4, device=device)[torch.full((n,), CommandMode.LOWER_PLACE, device=device)]), -1)
    released_contacts = root.new_tensor([[1., 1., 0., 0.], [1., 1., 0., 0.]])
    held_contacts = root.new_tensor([[1., 1., 1., 1.], [1., 1., 1., 1.]])
    place_state = (root, rot, zeros, zeros, zeros, zeros, place_box, local_y_up, zeros, zeros)
    rew_released = task.reward(place_state, table_scene, place_cmd, released_contacts, place_terms, .25, 1.)
    rew_held = task.reward(place_state, table_scene, place_cmd, held_contacts, place_terms, .25, 1.)
    assert rew_released[0] > rew_released[1]  # centered on table > overhanging edge
    assert rew_released[0] > rew_held[0]
    # Verify hand_clear contributes zero box-pushing gradient when palm distance changes.
    near_palms = place_palms.clone()
    near_palms[:, 2, 1] = .17
    near_palms[:, 3, 1] = -.17
    rew_near = task.reward(place_state, table_scene, place_cmd, released_contacts,
                           dict(place_terms, body_p=near_palms), .25, 1.)
    assert rew_released[0] > rew_near[0]
    g_far = torch.autograd.grad(rew_released[0], place_box, retain_graph=True)[0][0]
    g_near = torch.autograd.grad(rew_near[0], place_box)[0][0]
    torch.testing.assert_close(g_far, g_near)

    free_cmd = torch.cat((zeros, torch.eye(4, device=device)[torch.full((n,), CommandMode.FREE_MOVE, device=device)]), -1)
    dropped_box = root.new_tensor([[.60, 0., .77], [.60, 0., .25]])
    free_state = (root, rot, zeros, zeros, zeros, zeros, dropped_box, local_y_up, zeros, zeros)
    rew_free_tail = task.reward(free_state, table_scene, free_cmd, released_contacts, place_terms, .25, 1.)
    assert rew_free_tail[0] > rew_free_tail[1]

    # 4. Tight cmd_domain_exit, alpha_d-aligned command_alignment, and Stage 2 Rung >= 2 opt_cmd_rl BPTT.
    ref_motion = SimpleNamespace(object_state=True, root_p=root, root_R=rot, box_pos=far_box,
                                 scene=lambda f: lift_scene[f])
    drifted_root = root.clone()
    drifted_root[1, 0] = .34  # > 0.30m cmd_domain_exit, < 0.50m MDP.termination
    drifted_state = (drifted_root, *lift_state[1:])
    frames2 = torch.arange(n, device=device)
    assert cmd_domain_exit(drifted_state, frames2, ref_motion, torch.zeros(n, dtype=torch.bool, device=device)).tolist() == [False, True]
    soft_exit = soft_cmd_domain_exit(drifted_state, frames2, ref_motion, torch.zeros(n, device=device))
    assert float(soft_exit[0]) < .05 and float(soft_exit[1]) > .5

    stu_pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True).to(device)
    tea_pi = TriLatentPolicy(10, P2_VARIANT).to(device).eval().requires_grad_(False)
    stu_pi.load_state_dict(tea_pi.state_dict(), strict=False)
    body10 = torch.randn(n, 10, BODY_WITH_ROOT, device=device)
    img = torch.rand(n, 1, 18, 32, device=device)
    priv905 = torch.randn(n, stu_pi.priv_encoder[0].in_features, device=device)
    alpha_ramp = root.new_tensor([.4, .0])
    _, _, _, act_err_ramp, _ = command_alignment(stu_pi, tea_pi, body10, img, free_cmd, priv905, 1., alpha_d=alpha_ramp)
    with torch.no_grad():
        expected_stu = stu_pi.command_encoded(body10, stu_pi.encode_depth(img), free_cmd, alpha_ramp).clamp(-20, 20)
        expected_tea = tea_pi(body10, img, priv905).clamp(-20, 20)
        torch.testing.assert_close(act_err_ramp, (expected_stu - expected_tea).square().mean(-1))

    # Verify p2_stage_transition closes/recreates actor & critic graphs across the Rung 1 -> 2 BPTT boundary.
    closed_graphs = []
    class DummyGraph:
        def close(self):
            closed_graphs.append(True)
    bptt_gate = GateController(stage=2, rung=1)
    cmd_bptt_params = tuple(stu_pi.cmd_encoder.parameters()) + tuple(stu_pi.cmd_ln.parameters())
    opt_cmd_rl = torch.optim.AdamW(cmd_bptt_params, lr=1.5e-5)
    t_scope = load_entrypoint_functions(
        "train", ("p2_stage_transition",),
        torch=torch, gc=gc, pi=stu_pi, teacher=tea_pi, pi_avg=None, best_actor=None,
        gate=bptt_gate, args=SimpleNamespace(stage2_cmd_bptt_lr=1.5e-5, stage3_unfreeze_depth=False),
        tri=SimpleNamespace(teacher=tea_pi), decoders=None, wm=world, critic=Critic(1).to(device),
        opt_pi=torch.optim.AdamW(stu_pi.actor.parameters(), lr=1e-4),
        opt_wm=torch.optim.Adam(world.parameters()), opt_v=torch.optim.Adam(world.parameters()),
        opt_cmd=torch.optim.AdamW(cmd_bptt_params), opt_cmd_rl=opt_cmd_rl,
        specialization_params=[], specialization_depth_modules=(), GRAPH=False,
        Graphed=DummyGraph, actor_update_g=DummyGraph(), critic_update_g=DummyGraph(),
        wm_update_g=None, cmd_update_g=None, actor_graphs=lambda: ("new_a", "new_c"),
        reset_p2_mode_worlds=lambda *_: None, wm_update=None, cmd_update=None,
        gate_probe=SimpleNamespace(close=lambda: None), env_use_student=torch.zeros(2, dtype=torch.bool, device=device),
        env=SimpleNamespace(sim=SimpleNamespace(create_graph=lambda: None)),
    )
    with patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "empty_cache"):
        t_scope["p2_stage_transition"](2, 0, "rung_passed")
        assert not closed_graphs  # Rung 0 -> 1 does not cross Rung 2 BPTT boundary
        bptt_gate.rung = 2
        t_scope["p2_stage_transition"](2, 1, "rung_passed")
        assert len(closed_graphs) == 2 and t_scope["actor_update_g"] == "new_a"

    # 5. Dual-head conditional Critic isolation and CUDA Graph consistency.
    critic_uncond = Critic(10).to(device)
    dual_critic = Critic(10, conditional=True, student_in_dim=6).to(device)
    x_a = torch.randn(4, 10, device=device)
    x_b = torch.randn(4, 6, device=device)
    is_stu = torch.tensor([False, True, False, True], device=device)
    critic_uncond.norm.update(x_a)
    dual_critic.load_unconditional(critic_uncond.state_dict())
    torch.testing.assert_close(dual_critic(x_a, torch.zeros_like(is_stu), x_b), critic_uncond(x_a))
    warm_dual = Critic(10, conditional=True, student_in_dim=17).to(device)
    warm_dual.load_unconditional(critic_uncond.state_dict())
    torch.testing.assert_close(warm_dual(x_a, is_stu, torch.cat((x_a, x_a.new_zeros(4, 7)), -1)), critic_uncond(x_a))
    poisoned_a = x_a.clone()
    poisoned_a[is_stu] = 1e6
    dual_critic.norm.update(poisoned_a, ~is_stu)
    dual_critic.student_norm.update(x_b, is_stu)
    clean_out = dual_critic(x_a, is_stu, x_b)
    torch.testing.assert_close(dual_critic(poisoned_a, is_stu, x_b), clean_out)
    torch.testing.assert_close(dual_critic(None, is_stu, x_b)[is_stu], clean_out[is_stu])
    if torch.device(device).type == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            captured = dual_critic(poisoned_a, is_stu, x_b)
        x_b.mul_(.5)
        graph.replay()
        torch.testing.assert_close(captured, dual_critic(poisoned_a, is_stu, x_b))
    print("OK: differentiable wrist FK, 5-stage student bounds, anti-cheat place/lift rewards, tight domain and dual Critic")


def check_p2_10d_scheme_b(device):
    n = 4
    pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10).to(device)
    teacher = TriLatentPolicy(10, P2_VARIANT).to(device).eval().requires_grad_(False)
    heads = ReconstructionHeads(10, P2_VARIANT, with_commands=True, cmd_dim=10).to(device)
    assert pi.cmd_norm.mean.shape == (6,) and pi.cmd_encoder[0].in_features == 10 + 10 * BODY + 64 == 1004
    assert heads.cmd_aux_head[-1].out_features == 18
    for module in frozen_command_modules(pi, heads):
        module.requires_grad_(False)

    body = torch.randn(n, 10, BODY_WITH_ROOT, device=device)
    depth_img = torch.rand(n, 1, 18, 32, device=device)
    cmd10 = torch.zeros(n, 10, device=device)
    cmd10[:, :3] = torch.tensor([[.3, -.1, .2], [.1, .2, -.1], [.4, 0., 0.], [0., 0., 0.]], device=device)
    cmd10[:, 3:7] = torch.eye(4, device=device)[[1, 2, 3, 0]]  # LIFT, CARRY, PLACE, FREE
    cmd10[:, 7:10] = torch.tensor([[.62, .25, -.10], [.76, .05, .08], [.68, .20, .02], [.78, 0., 0.]], device=device)
    with torch.no_grad(), patch.object(pi, "encode_priv", side_effect=AssertionError("privileged leak")):
        out = pi.forward_deploy(body[..., :BODY], depth_img, cmd10)
        assert out.shape == (n, 29) and torch.isfinite(out).all()
        poisoned = body.clone()
        poisoned[..., BODY:] = float("nan")
        torch.testing.assert_close(pi.forward_deploy(poisoned, depth_img, cmd10), out, atol=0, rtol=0)

    # Verify 18D active support table target, sagittal mirror equivariance, and masked loss gradients.
    mirror = Mirror(task_robot("g1", "box_carry"), {}, device)
    root = torch.tensor([[0.1, -0.2, 0.72], [0.3, 0.1, 0.76], [-0.2, 0.4, 0.70], [0.0, 0.0, 0.78]], device=device)
    root_rot = so3_exp(root.new_tensor([[0.1, 0.2, 0.4], [-0.1, 0.05, -0.5], [0.0, 0.25, 0.2], [0.0, 0.0, 0.1]]))
    upright = root.new_tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    box_rot = so3_exp(root.new_tensor([[0.1, -0.2, 0.3], [-0.2, 0.1, -0.4], [0.05, 0.1, 0.2], [0., 0., 0.]])) @ upright
    box_pos = root + root.new_tensor([[0.5, 0.1, -0.1], [0.25, -0.05, 0.08], [0.45, 0.15, 0.02], [0., 0., 0.]])
    zeros3 = torch.zeros_like(root)
    zeros29 = root.new_zeros((n, 29))
    state = (root, root_rot, zeros3, zeros3, zeros29, zeros29, box_pos, box_rot, zeros3, zeros3)
    scene = root.new_zeros((n, 10))
    scene[:3, 0] = 1.0
    scene[:3, 1:4] = root.new_tensor([0.15, 0.20, 0.18])
    # Put table1 in front for row 0 (LIFT), table2 in front for row 1 (CARRY), table2 behind for row 2 (PLACE).
    heading = yaw_mat(root_rot)
    scene[0, 4:7] = root[0] + mv3(heading[0], root.new_tensor([0.85, 0.20, -0.25]))
    scene[0, 7:10] = root[0] + mv3(heading[0], root.new_tensor([1.40, -0.50, -0.10]))
    scene[1, 4:7] = root[1] + mv3(heading[1], root.new_tensor([-0.80, 0.10, -0.20]))
    scene[1, 7:10] = root[1] + mv3(heading[1], root.new_tensor([1.10, -0.30, -0.15]))
    scene[2, 7:10] = root[2] + mv3(heading[2], root.new_tensor([-0.60, 0.20, -0.15]))
    contacts = torch.tensor([[True, True, False, False], [True, False, True, True],
                             [False, True, True, True], [True, True, False, False]], device=device)
    bf = box_features(state, scene)
    tbl, cone = active_support_table(bf, cmd10)
    assert cone.tolist() == [True, True, False, False]
    torch.testing.assert_close(tbl[0], root.new_tensor([0.85, 0.20, -0.25]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(tbl[1], root.new_tensor([1.10, -0.30, -0.15]), atol=1e-5, rtol=1e-5)

    tgt18 = command_aux_target(bf, contacts, cmd10, with_table=True)
    assert tgt18.shape == (n, 18)
    ref_state = mirror.state(state, scene[:, 0].bool())
    ref_scene = mirror.box_scene(scene)
    ref_contacts = contacts[:, [1, 0, 3, 2]]
    ref_cmd10 = mirror_cmd(cmd10)
    ref_tgt18 = command_aux_target(box_features(ref_state, ref_scene), ref_contacts, ref_cmd10, with_table=True)
    torch.testing.assert_close(mirror.cmd_aux_18d(tgt18), ref_tgt18, atol=1e-5, rtol=0)
    torch.testing.assert_close(mirror.cmd_aux_18d(mirror.cmd_aux_18d(tgt18)), tgt18, atol=0, rtol=0)

    z_b = torch.randn(n, 256, device=device, requires_grad=True)
    pred18 = run_mlp(heads.cmd_aux_head, z_b)
    vis = torch.tensor([True, True, False, False], device=device)
    loss18 = command_aux_loss(pred18, bf, vis, contacts.float(), torch.ones(n, dtype=torch.bool, device=device), cmd=cmd10)
    loss18.backward()
    assert z_b.grad is not None and torch.isfinite(z_b.grad).all() and z_b.grad.abs().sum() > 0
    assert heads.cmd_aux_head[-1].weight.grad[14:].abs().sum() > 0
    del pred18, loss18, z_b

    # Verify 10D CarryStudentTask reward cap matching and posture gradient direction.
    task = CarryStudentTask.__new__(CarryStudentTask)
    task.mdp = SimpleNamespace(cfg=RewardCfg(w_foot_pos=.5, w_box_ori=1.2, w_action_rate=-.05))
    task.feet, task.palms, task.arms = [0, 1], [2, 3], [0, 1]
    carry_root = torch.tensor([[0., 0., .74]], device=device, requires_grad=True)
    carry_rot = torch.eye(3, device=device).unsqueeze(0)
    carry_box = torch.tensor([[.25, 0., .83]], device=device, requires_grad=True)
    local_y_up = carry_rot.new_tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]).unsqueeze(0)
    z1 = torch.zeros(1, 3, device=device)
    carry_state_1 = (carry_root, carry_rot, z1, z1, torch.zeros(1, 29, device=device), torch.zeros(1, 29, device=device),
                     carry_box, local_y_up, z1, z1)
    carry_sc = scene[:1].clone()
    carry_cmd_exact = torch.tensor([[0., 0., 0., 0., 0., 1., 0., .74, 0., .09]], device=device)
    terms1 = dict(track=torch.full((1,), MAX_STEP_REWARD + .5 * CONTROL_DT, device=device),
                  body_style=torch.full((1,), 2. * CONTROL_DT, device=device),
                  box_track=torch.full((1,), 3.7 * CONTROL_DT, device=device),
                  action_rate=torch.zeros(1, device=device), joint_limit=torch.zeros(1, device=device),
                  body_p=torch.zeros(1, 4, 3, device=device), body_v=torch.zeros(1, 4, 3, device=device))
    c_ones = torch.ones(1, 4, device=device)
    ref_rew = task.reward(carry_state_1, carry_sc, carry_cmd_exact, c_ones, terms1, .25, 0.)
    cmd_rew = task.reward(carry_state_1, carry_sc, carry_cmd_exact, c_ones, terms1, .25, 1.)
    blend_rew = task.reward(carry_state_1, carry_sc, carry_cmd_exact, c_ones, terms1, .25, .15)
    torch.testing.assert_close(cmd_rew, ref_rew)
    torch.testing.assert_close(blend_rew, ref_rew)
    carry_cmd_high = torch.tensor([[0., 0., 0., 0., 0., 1., 0., .80, 0., .14]], device=device)
    rew_high = task.reward(carry_state_1, carry_sc, carry_cmd_high, c_ones, terms1, .25, 1.)
    g_root, g_box = torch.autograd.grad(rew_high.sum(), (carry_root, carry_box))
    assert rew_high.item() < cmd_rew.item() and g_box[0, 2] > 1e-4 and (g_root[0, 2] + g_box[0, 2]) > 1e-4

    # Verify dual-metric GateController (tracking_gate_min + stage3_dagger_weight + student_reward_blend).
    gate = GateController(stage=2, rung=3, stage3_dagger_weight=.15, student_reward_blend=.15, tracking_gate_min=.70)
    assert math.isclose(gate.reward_blend(1000, True), .15)
    base_m = dict(a_drop=.005, real_vs_imag_gap=.02, b_survival_50=.92, imag_survival_b=.93,
                  physical_success=.88, physical_survival=.96)
    assert gate.observe(500, dict(base_m, student_tracking_success=.69)) == "hold" and gate.passed_windows == 0
    assert gate.observe(1000, dict(base_m, student_tracking_success=.72)) == "hold" and gate.passed_windows == 1
    assert gate.observe(1500, dict(base_m, student_tracking_success=.75)) == "specialization_passed"
    assert gate.stage == 3 and gate.schedule == (1., 1., .15)

    # Verify Stage 3 retention of teacher & cmd_aux_head + Stage 3 imagined_dagger joint BPTT.
    heads.zero_grad(set_to_none=True)
    cmd_params = command_parameters(pi, heads)
    fused = torch.device(device).type == "cuda"
    opt_cmd = torch.optim.AdamW(cmd_params, lr=2e-5, weight_decay=0., fused=fused, capturable=fused)
    opt_pi = torch.optim.AdamW(pi.actor.parameters(), lr=2e-5, weight_decay=0., fused=fused, capturable=fused)
    wm_lin = torch.nn.Linear(1, 1).to(device)
    critic10 = Critic(1, conditional=True, student_in_dim=11).to(device)
    f = torch.zeros(2, device=device, dtype=torch.long)
    start = dict(s=torch.ones(2, 1, device=device), xi=torch.zeros(2, 1, device=device), f=f, ep_step=f,
                 cmd=cmd10[:2], cmd_state=f[:, None].expand(2, 4), a_prev=torch.zeros(2, 29, device=device),
                 depth=depth_img[:2])
    history = dict(body=body[:2, :, :BODY].clone(), relative=body[:2, :, BODY:].clone())
    replay = SimpleNamespace(size_t=1, N=2, _randint=lambda _, k: torch.zeros(k, device=device, dtype=torch.long),
                             _row=lambda age: age, starts_at=lambda *_: (start, history),
                             data=dict(depth_gate=torch.ones(1, 2, device=device),
                                       in_teacher_domain=torch.ones(1, 2, device=device, dtype=torch.bool)))
    motion_stub = SimpleNamespace(clip_id=f, clip_end=torch.full_like(f, 10),
                                  goal=lambda frames, _: torch.zeros(len(frames), 881, device=device),
                                  scene=lambda f_: scene[:len(f_)],
                                  commands=SimpleNamespace(sample_cmd=lambda f_, *_: cmd10[:len(f_)].clone()))

    def alt_step(st, z, h_in, pr, cm, prev, xi, sc, use_b, alpha, *, with_oracle):
        assert with_oracle and pr is not None and h_in.shape[-1] == BODY_WITH_ROOT
        act = pi.act_dual(h_in, z, pr, cm, use_b, alpha)
        with torch.no_grad():
            ora = teacher.act_encoded(h_in.detach(), z.detach(), pr.detach()) + 0.5
        return (st[0] + act[:, :1] * 0.01,), act, z, act[:, :4].sigmoid(), ora

    def causal_rew(st, f_, act, *_):
        d = torch.full((len(f_),), 0.1, device=device)
        return -act.square().mean(-1), d, d.detach()

    tri_stub = SimpleNamespace(
        teacher=teacher, alternating_step=alt_step,
        alternating_observation=lambda st, h_in, act, xi, f_, g_: (h_in, torch.zeros(len(f_), 905, device=device)),
    )
    t_args = SimpleNamespace(pi_batch=2, compile_more=False, full_at_updates=False, gamma=.99,
                             pi_clip_value=.1, contact_reward=0., no_sync=True, stage3_unfreeze_depth=False,
                             stage3_dagger_weight=.15, student_track_term=True)
    t_scope = load_entrypoint_functions(
        "train", ("p2_stage_transition", "add_specialization_params", "retire_command_auxiliary",
                  "actor_update", "set_requires_grad", "set_command_bptt_grad"),
        torch=torch, nn=torch.nn, gc=gc, pi=pi, teacher=teacher, pi_avg=None, best_actor=None,
        gate=GateController(stage=3, rung=3, stage3_dagger_weight=.15), args=t_args,
        tri=tri_stub, decoders=heads, wm=wm_lin, critic=critic10,
        opt_pi=opt_pi, opt_wm=torch.optim.Adam(wm_lin.parameters()), opt_v=torch.optim.Adam(critic10.parameters()),
        opt_cmd=opt_cmd, cmd_params=cmd_params, actor_params=list(pi.actor.parameters()),
        specialization_params=[], specialization_depth_modules=(pi.depth_encoder, pi.depth_ln),
        GRAPH=False, MODEL_B_ALTERNATING=True, ALTERNATING=True, WITH_COMMANDS=True, TRI=True,
        DIRECT=True, EXPANDED=True, OBJECT_STATE=True, Hh=10, HZ=2, K=10, dev=device,
        buffer=replay, vector_encoders=(pi.priv_encoder, pi.priv_ln),
        gate_actor_losses=torch.zeros(4, device=device), NONFINITE=torch.zeros((), dtype=torch.long, device=device),
        CONTROL_DT=CONTROL_DT, motion=motion_stub,
        mdp=SimpleNamespace(with_box_features=lambda ob, *_: torch.cat((ob, torch.zeros(len(ob), 25, device=device)), -1),
                            soft_termination=lambda s, f_: torch.zeros(len(f_), device=device),
                            step_reward_limit=lambda f_: torch.ones(len(f_), device=device)),
        env=SimpleNamespace(max_episode_steps=20, sim=SimpleNamespace(create_graph=lambda: None)),
        decode_state=lambda s: (s,), normalize_xi=lambda xi: xi, step_depth_gate=step_depth_gate,
        p_imag=torch.ones((), device=device), reward_blend=torch.tensor(.15, device=device),
        dagger_weight=torch.tensor(.15, device=device), anchor_weight=torch.tensor(.2, device=device),
        CommandState=CommandState, causal_alternating_reward=causal_rew, _critic_input=lambda s, *_: s[0],
        actor_objective=actor_objective, imagined_dagger=imagined_dagger, action_mse=action_mse,
        Graphed=type("Graphed", (), {}), actor_update_g=None, critic_update_g=None, wm_update_g=None, cmd_update_g=None,
        actor_graphs=lambda: (None, None), reset_p2_mode_worlds=lambda *_: None, wm_update=None, cmd_update=None,
        gate_probe=SimpleNamespace(close=lambda: None), env_use_student=torch.ones(2, dtype=torch.bool, device=device),
    )
    with patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "empty_cache"):
        t_scope["p2_stage_transition"](2, 3, "specialization_passed")
    assert tri_stub.teacher is teacher and heads.cmd_aux_head is not None
    # Initialize all cmd_params states (as Stage 1-2 fit_cmd does), then run Stage 3 actor_update (+ CUDA Graph on GPU).
    def aux_cmd_step():
        z_cmd = pi.encode_cmd(body[:2], torch.zeros(2, 64, device=device), cmd10[:2])
        step_loss = run_mlp(heads.cmd_aux_head, z_cmd).square().mean()
        step_loss = step_loss + pi.student_relative_root(body[:2], z_cmd.detach()).square().mean()
        opt_cmd.zero_grad(set_to_none=True)
        step_loss.backward()
        opt_cmd.step()

    if fused:
        with torch.cuda.device(device):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    aux_cmd_step()
                    metrics, _ = t_scope["actor_update"]()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            del side
            g_cmd = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_cmd):
                aux_cmd_step()
            g_actor = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_actor):
                g_metrics, _ = t_scope["actor_update"]()
            g_cmd.replay()
            g_actor.replay()
            assert float(g_metrics[5]) > 0.01 and int(t_scope["NONFINITE"]) == 0
            assert opt_cmd.state[pi.cmd_encoder[0].weight]["step"].item() == 8
            assert opt_cmd.state[heads.cmd_aux_head[0].weight]["step"].item() == 4
    else:
        aux_cmd_step()
        metrics, _ = t_scope["actor_update"]()
        assert float(metrics[5]) > 0.01  # Stage 3 dagger_loss > 0
        assert opt_cmd.state[pi.cmd_encoder[0].weight]["step"].item() == 2
        assert opt_cmd.state[heads.cmd_aux_head[0].weight]["step"].item() == 1
    print("OK: 10D policy, 18D active-table mirror & loss, 10D posture reward, dual gate and Stage 3 DAgger CUDA graph")


def test_model_b_body_and_depth():
    check_model_b_body_and_depth("cpu")


def test_model_b_aux_geometry():
    check_model_b_aux_geometry("cpu")


def test_model_b_aux_loss():
    check_model_b_aux_loss("cpu")


def test_model_b_command_updates():
    check_model_b_command_updates("cpu")


def test_model_b_command_scale():
    check_model_b_command_scale("cpu")


def test_model_b_replay_domain():
    check_model_b_replay_domain("cpu")


def test_p2_gate_controller():
    check_p2_gate_controller()
    check_p2_wm8_and_m3("cpu")


def test_p2_imagined_dagger():
    check_p2_imagined_dagger("cpu")


def test_p2_causal_alternation():
    check_p2_causal_alternation("cpu")


def test_p2_reward_cap_and_floor_place():
    check_p2_reward_cap_and_floor_place("cpu")


def test_p2_training_and_evaluation_regressions():
    check_p2_teacher_dropout("cpu")
    check_p2_actor_update_rel_root("cpu")
    check_p2_stage_transition("cpu")
    check_p2_fast_probe()
    check_p2_clip_end("cpu")
    check_p2_student_evaluation("cpu")
    check_p2_rung3_fixes("cpu")
    check_p2_10d_scheme_b("cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-b-checkpoint", type=Path, help="run the P2 shadow warm-start and M2 checks on CUDA")
    args = parser.parse_args()
    if args.model_b_checkpoint is not None:
        if torch.device(args.device).type != "cuda":
            parser.error("--model-b-checkpoint requires a CUDA --device")
        check_model_b_checkpoint(args.device, args.model_b_checkpoint)
        raise SystemExit(0)
    torch.manual_seed(7)
    networks.RunningNorm.no_sync = True
    check_networks(args.device)
    check_networks(args.device, "expanded")
    check_replay(args.device)
    check_direct_body(args.device)
    check_shadow_gradients(args.device)
    check_teacher_only_command_updates(args.device)
    check_geometry_symmetry(args.device)
    check_model_b_body_and_depth(args.device)
    check_model_b_aux_geometry(args.device)
    check_model_b_aux_loss(args.device)
    check_model_b_command_updates(args.device)
    check_model_b_command_scale(args.device)
    check_model_b_replay_domain(args.device)
    check_shadow_replay(args.device)
    check_gate_controller()
    check_p2_gate_controller()
    check_p2_wm8_and_m3(args.device)
    check_p2_imagined_dagger(args.device)
    check_p2_causal_alternation(args.device)
    check_p2_teacher_dropout(args.device)
    check_p2_actor_update_rel_root(args.device)
    check_p2_stage_transition(args.device)
    check_p2_fast_probe()
    check_p2_clip_end(args.device)
    check_p2_student_evaluation(args.device)
    check_alternating_gradients(args.device)
    check_alternating_reward_and_replay(args.device)
    check_p2_reward_cap_and_floor_place(args.device)
    check_p0_policy_and_world(args.device)
    check_p0_contact_and_reward(args.device)
    check_p1_supervision(args.device)
    check_p1_rates_and_sampling(args.device)
    check_carry_reset_fallback(args.device)
    check_p2_wrist_geometry(args.device)
    check_causal_gradient_groups(args.device)
    check_p2_rung3_fixes(args.device)
    check_p2_10d_scheme_b(args.device)
