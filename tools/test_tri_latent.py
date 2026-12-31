"""Regression checks for the observation split, gradients, vision and episode boundaries."""

import argparse
import ast
import contextlib
import copy
import csv
import gc
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import warp as wp
from mjlab.scene import Scene

from blinkmimic import networks
from blinkmimic.alternating import (
    RUNGS, RUNG_STEPS, GateController, action_mse, cmd_domain_exit, command_lr, imagined_dagger,
    legacy_imagined_dagger, m3_result, passes_m3, soft_cmd_domain_exit, teacher_domain_after_step, track_survival,
)
from blinkmimic.box_carry import (
    BOX_FEATURE_DIM, BOX_MASS, DEFAULT_MOTIONS, DR_PROFILES, STAGES, TABLE_HALF_SIZE, ZERO_STAND_STAGE, box_features, stage_index,
    task_motion, task_robot,
)
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.carry_camera import (
    CarryCamera, HEIGHT, WIDTH, MOUNT_POS, SENSOR_NEAR, _binomial_cdf, _crop_resize, camera_rays, clean_depth, noisy_depth,
)
from blinkmimic.carry_gate import CarryGateProbe, stratified_gate_clips
from blinkmimic.carry_metrics import CarryStageStats
from blinkmimic.carry_reset import (
    CarryResetNoise, _box_gap, apply_stage_reset_floor, cap_stage_focus, clamp_stage_reset_probs,
    inverse_sweep_weights, manipulation_bin_prior, stage_floor_targets, student_stage_bounds,
)
from blinkmimic.carry_task import CarryPhysicalStats, CarryStudentTask
from blinkmimic.cmd_gen import CommandMode, CommandState, mirror_cmd
from blinkmimic.dr import DeploySensorBuffer, XiLayout
from blinkmimic.env import TrackingSim, make_scene_cfg, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MAX_STEP_REWARD, MDP, RewardCfg, flatten_state, unflatten_state
from blinkmimic.mirror import Mirror
from blinkmimic.motion import CONTROL_DT, MotionLib
from blinkmimic.networks import Critic, WorldModel, run_mlp
from blinkmimic.objective import actor_objective
from blinkmimic.optim import MuonAdam, adam_state_with_added_params, cosine_lr, slow_adam_group
from blinkmimic.rotations import mat_to_6d, mv3, so3_exp, yaw_mat
from blinkmimic.tri_latent import (
    BODY, BODY_WITH_ROOT, DEPTH_GEOMETRY_METRICS, GOAL_DIM, P0_VARIANT, P1_VARIANT, P2_VARIANT, PRESENCE, PRIV,
    ReconstructionHeads, TriLatentPolicy, active_support_table, command_alignment, command_aux_loss, command_aux_target,
    depth_geometry_errors, expand_rel_root_rows, init_depth_gate, masked_mean, privileged, step_depth_gate, strip_rel_root,
    student_depth, tri_world_kwargs,
)
from blinkmimic.tri_training import (
    COMMAND_METRICS, TriLatentUpdates, checkpoint_xi_slices, command_parameters, frozen_command_modules,
    load_shadow_teacher, load_warm_start_teacher,
    scaled_latent_losses, validate_command_optimizers, wm8_batch_stats,
)


def load_tests(loader, tests, pattern):
    """Include the module's standalone regression checks in python -m unittest."""
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            tests.addTest(unittest.FunctionTestCase(fn))
    return tests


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


def _deploy_fixture():
    robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
    layout = XiLayout(robot, "cpu")
    model = WorldModel(29, layout.dim, use_prev_action=True, hidden=(16,), structured=True, object_state=True,
                       **tri_world_kwargs(P2_VARIANT, Kinematics(robot, "cpu")))
    floor = torch.tensor([.003] * 3 + [.005] * 3 + [.02] * 3 + [.05] * 3 + [.003] * 29 + [.05] * 29)
    return robot, layout, model, floor


@torch.no_grad()
def check_p2_deploy_gate_v1_negative_controls():
    from blinkmimic import deploy_gate as dg

    torch.manual_seed(17)
    _, layout, student, floor = _deploy_fixture()
    # Opposite feature pairs isolate current wrist command and previous motor target through LayerNorm.
    first = student.net[0]
    first.weight.zero_()
    first.bias.zero_()
    first.weight[:2, 71] = torch.tensor([1., -1.])
    first.weight[2:4, 101] = torch.tensor([1., -1.])
    wrist = student.wrist_head
    for layer in (wrist[0], wrist[-1]):
        layer.weight.zero_()
        layer.bias.zero_()
        layer.weight[:2, :2] = torch.tensor([[1., -1.], [-1., 1.]])
    wrist[-1].weight[1].copy_(wrist[-1].weight[0])
    student.out_norm.var.fill_(1.e-4)
    student.inc_norm.var.fill_(1.e-4)
    student.box_inc_norm.var.fill_(1.e-5)
    # A fixed offset in the output normalization makes small *relative* perturbations measurable.
    student.out_norm.mean[12:41] = -25 * student.out_norm.std()[12:41]
    for offset in range(0, 4 * 82, 82):
        joints = slice(offset + 12, offset + 41)
        student.dynamics_head.weight[joints, 2:4] = torch.tensor([.27, -.27])
        student.dynamics_head.bias[joints] = 25.
    teacher = copy.deepcopy(student)
    for offset in range(0, 4 * 82, 82):
        teacher.dynamics_head.bias[offset + 12:offset + 41] += .08
    ref = dict(wm=copy.deepcopy(teacher.state_dict()), inc_std=teacher.inc_norm.std(),
               box_inc_std=teacher.box_inc_norm.std(), err_floor=floor)
    n = 320
    ids = torch.arange(n)
    lag, stage = ids % 5, ids // 5 % 5
    xi = layout.center.expand(n, -1).clone()
    xi[:, 216] = lag.float()
    scene = torch.zeros(n, 10)
    scene[:, 0] = (stage != 3).float()
    scene[:, 1:4] = .12
    start = torch.zeros(n, 84)
    start[:, [3, 74]] = 1
    start[:, 2] = .8
    start[:, 73] = .9
    a = torch.zeros(32, n, 29)
    grip = ((torch.arange(32)[:, None] + ids) % 8) < (5 + (ids % 12 == 0))
    a[:, :, 0] = 2 * grip.float() - 1
    a[:, :, 1] = 1.
    ap = a.roll(1, 0)
    ap[0, :, 1] = -1.
    alive = torch.ones(32, n, dtype=torch.bool)
    cut, force = ~alive, ~alive
    cut[7, 0], force[7, 1], cut[6, 2], cut[31, 3], force[31, 4] = True, True, True, True, True
    cut |= force
    assert dg.valid_window_mask(alive[0], cut, force, 8)[:3].tolist() == [True, False, False]
    assert dg.valid_window_mask(alive[0], cut, force, 32)[:5].tolist() == [False, False, False, True, False]
    truth = torch.zeros(32, n, 4, dtype=torch.bool)
    truth[:, :, 2:] = grip[..., None]
    data = dict(s=start, scene=scene, xi_n=layout.normalize(xi), lag=lag, stage=stage, ep_step=ids % 2,
                cluster=ids, clip=ids // 2, a=a, a_prev=ap, cut=cut, force_active=force, alive=alive, contact=truth)
    state = unflatten_state(start, object_state=True)
    frames = []
    for action, prev in zip(a, ap):
        state = student.step(state, action, prev, data["xi_n"], scene)
        frames.append(flatten_state(state))
    data["s1"] = torch.stack(frames)

    def evaluate(model, source="student"):
        return dg.evaluate_wm_paired_cohort(model, teacher, data, ref["inc_std"], ref["box_inc_std"], floor,
                                            source_name=source)

    real = (torch.arange(10000) >= 414).float()
    good = dict(dg.paired_survival_scores(real, real * .9 + .05), nonfinite_failed=0)
    base, fixed = evaluate(student), evaluate(student, "teacher")

    def summary(online=base, clean=good, deploy=good):
        return dg.summarize_deploy_eval("test", fixed, online, clean, deploy)

    assert summary()["status"] == "pass", summary()["reasons"]
    assert base["groups"]["all"]["q99_checked"] and not base["groups"]["lag_4"]["q99_checked"]
    assert base["groups"]["all"]["physical_32"]["n_windows"] == n - 4
    assert all(base["wrist"][k]["n_pos"] >= 20 for k in ("establish", "release"))
    # NC1. Misroute only full-delay rows. The global improvement must not hide the endpoint failure.
    step = student.step_carry

    def wrong_lag(s, action, prev, xi_n, scene):
        return step(s, action, torch.where(xi_n[:, 216:217] == 1., action, prev), xi_n, scene)

    with patch.object(student, "step_carry", wrong_lag):
        bad = evaluate(student)
    assert bad["groups"]["all"]["delta_mean"] < 0
    assert bad["groups"]["lag_4"]["delta_ucb975"] > .20
    assert "student.lag_4.delta_ucb975" in summary(bad)["reasons"] and summary(bad)["status"] == "hard_fail"
    # NC2/NC3. Multiplicative noise on every parameter vs. just the dynamics output.
    for scope, scale in (("", .02), ("dynamics_head", .05)):
        noisy = copy.deepcopy(student)
        for key, param in noisy.named_parameters():
            if key.startswith(scope):
                param.mul_(1 + scale * torch.randn_like(param))
        rejected = summary(evaluate(noisy))
        assert rejected["status"] == "hard_fail" and "student.all.delta_mean" in rejected["reasons"], rejected["reasons"]
    # NC4. Dead wrist logits leave every physical endpoint intact.
    dead = copy.deepcopy(student)
    dead.wrist_head[-1].weight.zero_()
    dead.wrist_head[-1].bias.fill_(-80.)
    state = unflatten_state(start, object_state=True)
    for tick in range(32):
        state, _ = dead.step_carry(state, a[tick], ap[tick], data["xi_n"], scene)
        assert torch.equal(flatten_state(state), frames[tick])
    bad = evaluate(dead)
    assert bad["groups"] == base["groups"]
    assert abs(bad["wrist"]["wrist"]["stu_brier"] - .6347) < .01
    assert "student.wrist_brier" in summary(bad)["reasons"] and "student.establish_pos_pred_mean" in summary(bad)["reasons"]
    # NC5/NC6. A small raw Brier loss does not imply skill. No failures means no estimable BSS.
    ones = torch.ones_like(real)
    constant = dict(dg.paired_survival_scores(real, ones), nonfinite_failed=0)
    assert math.isclose(constant["paired_brier"], .0414) and constant["paired_bss"] < 0
    assert "deploy.paired_bss" in summary(deploy=constant)["reasons"]
    zero = dict(dg.paired_survival_scores(ones, ones), nonfinite_failed=0)
    assert zero["paired_bss"] is None and zero["paired_bss_status"] == "INSUFFICIENT_FAILURES"
    assert summary(clean=zero)["status"] == "pass"
    insufficient = summary(clean=zero, deploy=zero)
    assert insufficient["status"] == "marginal" and "INSUFFICIENT_FAILURES" in insufficient["reasons"]
    json.dumps(insufficient, allow_nan=False)
    # Execute the snapshot entry point with deterministic stand-ins for physical collection.
    args = SimpleNamespace(seed=5, wm_lag_mode="layer1_stopgrad", deploy_teacher_tapes=None,
                           deploy_gate_only=False, deploy_eval_envs=n, deploy_eval_steps=32)
    aligned = dict(cosine=.82, action_rms=.19)
    probe = SimpleNamespace(device="cpu", run=lambda _, branch, **kw: aligned if branch == "teacher" else good)
    gate = GateController(deploy_gate=True)
    rng = torch.random.get_rng_state()
    with patch.object(dg, "collect_deploy_block", return_value=(data, good)) as collect:
        def snapshot():
            return dg.evaluate_deploy_snapshot(args, gate, probe, None, student, None, student, ref, layout)

        with patch.dict(aligned, cosine=.819):
            assert snapshot()["status"] == "cmd_regressed"
            collect.assert_not_called()
        first = snapshot()
        assert first["status"] == "pass", first["reasons"]
        args.deploy_gate_only = True
        assert snapshot()["block_id"] != first["block_id"]
        args.deploy_gate_only = False
        assert torch.equal(torch.random.get_rng_state(), rng)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(aligned, action_rms=float("nan")):
            args.log_dir = tmp
            error = snapshot()
            assert error["status"] == "hard_fail" and error["block_id"] is None
            provenance = dict(wm_tensor_sha256="a"*64, teacher_iteration=1, teacher_file_sha256="b"*64)
            info = dg.write_deploy_evidence(args, 123, provenance, error)
            assert json.loads((Path(tmp) / info["evidence"]).read_text())["metrics"]["alignment"]["action_rms"] is None
    print("OK: deploy_gate_v1 paired E8/32, wrist risks, survival skills, valid windows and NC1-NC6")


def check_p2_deploy_gate_controller_budgets_and_migration():
    from blinkmimic import deploy_gate as dg

    def rejects(message, call):
        try:
            call()
        except ValueError as exc:
            assert message in str(exc), str(exc)
        else:
            raise AssertionError(f"accepted invalid {message}")

    def evidence(status, block=None):
        return dict(deploy_eval=dict(status=status, block_id=block, reasons=["test reason"], metrics={}),
                    loaded05_task_failed=16, physical_success=0.)

    def restore(gate):
        state = gate.state_dict()
        restored = GateController(**state)
        restored.enable_deploy_gate(state, 6)
        assert restored == gate
        return restored

    g = GateController(stage=1.5, deploy_gate=True)
    for i in range(2):
        g.stage1_5_step = 100
        assert g.observe(i, evidence("cmd_regressed", "unused")) == "deploy_cmd_regressed"
        assert g.stage == 1 and g.deploy_cmd_bounces_used == i + 1 and not g.deploy_consumed_eval_blocks
        g._move(1.5, 0, i, "test")
        g = restore(g)
    g.stage1_5_step = 100
    exhausted = restore(g)
    assert exhausted.observe(2, evidence("cmd_regressed")) == "deploy_halt"
    assert exhausted.deploy_stop_reason == "deploy_cmd_bounces_exhausted"
    failed = restore(g)
    assert failed.observe(2, evidence("hard_fail", "a")) == "deploy_halt"
    assert restore(failed).deploy_stop_reason == "deploy_hard_fail / test reason"
    assert g.observe(3, evidence("marginal", "a")) == "deploy_warmup_extended"
    assert g.stage == 1.5 and g.stage1_5_extra_iters == 50 and g.stage1_5_step == 100
    g = restore(g)
    for i in range(50):
        assert not g.due(4 + i, 100)
        g.advance()
    rejects("duplicate", lambda: g.observe(54, evidence("pass", "a")))
    passed = restore(g)
    assert passed.observe(54, evidence("pass", "b")) == "deploy_warmup_passed" and passed.stage == 2
    assert g.observe(54, evidence("marginal", "b")) == "deploy_halt"
    g._move(1.5, 0, 55, "test")
    g = restore(g)
    assert (g.deploy_formal_evals_used, g.deploy_cmd_bounces_used, g.deploy_extension_used) == (2, 2, 1)
    assert g.deploy_consumed_eval_blocks == ["a", "b"] and "test reason" in g.deploy_stop_reason
    g.stage1_5_step = 100
    assert g.observe(56, evidence("pass", "c")) == "deploy_halt" and g.deploy_formal_evals_used == 2
    rejects("budget", lambda: g.enable_deploy_gate({}, 6))
    ready = dict(a_drop=.01, real_vs_imag_gap=.1, b_survival_50=.90, imag_survival_b=.90, physical_success=.85,
                 physical_survival=.92, student_tracking_success=.70, safety_survival=.90, nonfinite_failed=0,
                 stage_3_rollouts=30, stage_3_task_failed=2, stage_3_safety_failed=1,
                 loaded05_rollouts=16, loaded05_acquire_failed=0, loaded05_nonfinite_failed=0,
                 unified_loaded05_rollouts=16, unified_loaded05_pass_rate=.75,
                 **{"05_empty_rollouts": 16, "05_empty_task_failed": 0})
    final = GateController(deploy_gate=True, stage=2, rung=len(RUNGS)-1, stage2_pass_windows=1, tracking_gate_min=.70)
    assert restore(final).observe(500, ready | {"nonfinite_failed": 1}) == "regression"
    for key, bad in (("stage_3_task_failed", 3), ("stage_3_safety_failed", 2),
                     ("loaded05_acquire_failed", 1), ("loaded05_nonfinite_failed", 1),
                     ("05_empty_task_failed", 1), ("safety_survival", .89), ("loaded05_rollouts", 15)):
        assert restore(final).observe(500, ready | {key: bad}) == "hold", key
    assert final.observe(500, ready) == "specialization_passed"

    robot, layout, wm, floor = _deploy_fixture()
    pi = TriLatentPolicy(10, P2_VARIANT).state_dict()
    config = dict(dr_profile="deploy_v1", tri_variant=P2_VARIANT, wm_hidden="16", wm_structured=True,
                  task="box_carry", policy_mode="tri_latent")
    teacher = dict(wm=wm.state_dict(), pi=pi, args=config, iteration=8000,
                   xi_slices={k: [s.start, s.stop] for k, s in layout.slices.items()})
    gate = GateController(stage=1.5)
    gate.enable_deploy_gate({}, 5)
    assert gate.deploy_gate and gate.deploy_formal_evals_used == 0
    legacy = dict(teacher, teacher_pi=copy.deepcopy(pi), iteration=5200, alternating_gate_version=5,
                  args=dict(config, student_mode="alternating"), joint_decay_end=8500)
    endpoint = load_entrypoint_functions("train", ("resolve_joint_decay_end",))["resolve_joint_decay_end"]
    assert endpoint(None, 12000, legacy) == 8500 and endpoint(9500, 12000, legacy) == 9500
    assert endpoint(None, 12000, None) == 12000
    with tempfile.TemporaryDirectory() as tmp:
        # A legacy tape may omit force flags only through control tick 299 inclusive.
        tape = Path(tmp) / "tape.pt"
        (Path(tmp) / "manifest.csv").write_text("stage,clip_npz,split\n01,test.npz,train\n")
        motion = SimpleNamespace(clip_id=torch.zeros(1, dtype=torch.long), clip_stage=torch.zeros(1),
                                 scenes=torch.zeros(1, 10), names=["01/test"])
        segment = dict(f=motion.clip_id, stage=motion.clip_stage, scene=motion.scenes, xi=layout.center[None],
                       s=torch.zeros(1, 84), s1=torch.zeros(32, 1, 84), a=torch.zeros(32, 1, 29),
                       a_prev=torch.zeros(32, 1, 29), cut=torch.zeros(32, 1, dtype=torch.bool),
                       alive=torch.ones(32, 1, dtype=torch.bool), contact=torch.zeros(32, 1, 4, dtype=torch.bool))
        torch.save(dict(segment, t0=268), tape)
        assert not dg.teacher_tape_cohort([tape], tmp, motion, layout, "legacy")["force_active"].any()
        torch.save(dict(segment, t0=269), tape)
        rejects("force_active", lambda: dg.teacher_tape_cohort([tape], tmp, motion, layout, "legacy"))
        t, s = Path(tmp) / "teacher.pt", Path(tmp) / "student.pt"
        torch.save(teacher, t)
        torch.save(legacy, s)
        args = SimpleNamespace(**config, resume=str(s), migrate_deploy_gate_teacher=str(t), teacher_ckpt=str(t),
                               expected_teacher_sha256=dg.file_sha256(t), expected_student_sha256=dg.file_sha256(s))

        def migrate():
            return dg.resolve_teacher_wm_ref(args, legacy, robot, layout, wm, floor)

        ref = migrate()
        assert ref["wm_in_dim"] == 351 and ref["wm_first_width"] == 376
        assert ref["wm_tensor_sha256"] == dg.wm_tensor_sha256(wm.state_dict())
        with patch.object(args, "expected_student_sha256", None):
            def fresh():
                return dg.resolve_teacher_wm_ref(args, None, robot, layout, wm, floor, fresh_teacher=teacher)
            rejects("legacy", fresh)
            with patch.object(args, "migrate_deploy_gate_teacher", None):
                assert fresh()["wm_tensor_sha256"] == ref["wm_tensor_sha256"]
        flags = preset_flags(Path(__file__).resolve().parents[1], tmp)
        assert flags("--preset", "alternating_p2_deploy")["teacher_ckpt"] == "logs/teacher_joint16_2h_s0/last.pt"
        assert flags("--preset", "alternating_p2")["teacher_ckpt"] == "logs/direct_body_p2_2h_s0/last.pt"
        forwarded = flags("--preset", "alternating_p2_deploy", "--resume", str(s), "--migrate_deploy_gate_teacher",
                          str(t), "--expected_teacher_sha256", args.expected_teacher_sha256, "--joint_decay_end", "9123",
                          "--expected_student_sha256", args.expected_student_sha256, "--deploy_teacher_tapes", "a b", "c")
        assert "teacher_ckpt" not in forwarded and forwarded["joint_decay_end"] == "9123"
        assert forwarded["deploy_teacher_tapes"] == "a b"
        for key in ("migrate_deploy_gate_teacher", "expected_teacher_sha256", "expected_student_sha256"):
            assert forwarded[key] == getattr(args, key)
        for key in ("expected_teacher_sha256", "expected_student_sha256"):
            with patch.object(args, key, "0"*64):
                rejects("SHA-256", migrate)
        with patch.object(args, "migrate_deploy_gate_teacher", None):
            rejects("one-time", migrate)
        with patch.dict(legacy, alternating_gate_version=6):
            rejects("missing teacher_wm_ref", migrate)
        first = next(iter(legacy["teacher_pi"].values()))
        original = first.clone()
        first.view(-1)[0] += 1
        rejects("teacher_pi", migrate)
        first.copy_(original)
        with patch.dict(legacy, xi_slices={}):
            rejects("xi_slices", migrate)
        with patch.dict(legacy["wm"], {"net.0.weight": wm.net[0].weight[:, :-1]}):
            rejects("net.0.weight", migrate)
        with patch.dict(legacy["args"], dr_profile="base"):
            rejects("dr_profile", migrate)
        legacy.update(alternating_gate_version=6, teacher_wm_ref=ref, gate=gate.state_dict())
        torch.save(legacy, s)
        args.expected_student_sha256 = dg.file_sha256(s)
        legacy = torch.load(s, map_location="cpu", weights_only=True)
        rejects("already embedded", migrate)
        args.migrate_deploy_gate_teacher = None
        t.rename(t.with_suffix(".moved"))
        assert migrate()["wm_tensor_sha256"] == ref["wm_tensor_sha256"]
        for key, changed in (("wm_tensor_sha256", "0"*64), ("xi_slices", {}), ("inc_std", floor),
                             ("box_inc_std", floor[:12]), ("err_floor", floor + 1), ("wm_input_semantics", "other"),
                             ("wm_in_dim", 350), ("wm_first_width", 375), ("deploy_gate_version", 2)):
            with patch.dict(legacy["teacher_wm_ref"], {key: changed}):
                rejects("", migrate)
        legacy["teacher_wm_ref"]["wm"]["net.0.weight"][0, 0] += 1
        rejects("wm_tensor_sha256", migrate)
    print("OK: deploy gate budgets, rare groups, script forwarding and one-time v5 migration")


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
    deploy = replace(gate, initial_dagger_weight=.30, stage2_min_dagger_frac=.35)
    for rung, expected in enumerate((.30, .235, .17, .105)):
        assert math.isclose(replace(deploy, rung=rung).schedule[2], expected)
    for drop, fast, expected in ((.020, True, "hold"), (.025, True, "hold"), (.026, True, "regression"),
                                 (.025, False, "hold"), (.026, False, "regression")):
        candidate = GateController(**deploy.state_dict())
        assert candidate.observe(2100 if fast else 2500, dict(healthy, fast_subset=fast, a_drop=drop)) == expected
    rollback = GateController(**gate.state_dict())
    assert rollback.observe(2100, dict(healthy, real_vs_imag_gap=-.151)) == "regression"
    assert rollback.rung == 2 and rollback.pi_warmup_step == 100
    for step in (2200, 2300, 2400):
        assert rollback.observe(step, dict(healthy, a_drop=.021)) == "regression"
    assert rollback.stage == 1 and rollback.pi_warmup_step == 0
    assert gate.observe(2500, healthy) == "hold"
    assert gate.observe(3000, healthy) == "specialization_passed"
    assert gate.schedule == (1., 1., 0.) and gate.learning_rates(3000, 3000, 8e-5) == (2e-5, 2e-5)
    print("OK: P2 alignment, 100-step Critic and Actor schedules, rollover, rollback and specialization")


def check_p2_wm8_and_m3(device):
    helpers = load_entrypoint_functions("train", ("batch_single_reset", "iteration_rate"), torch=torch)
    assert helpers["iteration_rate"](1800, 1725, 50.) == 1.5
    assert helpers["iteration_rate"](1900, 1800, 68.5 - 6.) == 1.6
    from blinkmimic.table_geom import TableSpec, scene_tables
    def perturb(state, scene, shift, angles, joints, table_meta=None):
        assert len(scene) >= 2
        if table_meta is not None:
            assert isinstance(table_meta, TableSpec)
            for key in table_meta.__annotations__:
                assert len(getattr(table_meta, key)) == len(scene)
            return (table_meta.center,)
        return state[0] + shift, state[1] + joints
    inputs = torch.ones(1, 3, device=device)
    reset = helpers["batch_single_reset"](perturb)
    for count in (1, 3):
        scene = torch.ones(count, 10, device=device)
        meta = scene_tables(scene)
        torch.testing.assert_close(reset((scene,), scene, scene, scene, scene, meta)[0], meta.center)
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


def check_p2_wm_lag_layer1_jacobian(device):
    resolve = load_entrypoint_functions("train", ("resolve_wm_lag_mode",))["resolve_wm_lag_mode"]
    deploy = dict(model_b_alternating=True, dr_profile="deploy_v1", m3_test=False)
    assert resolve("auto", {}, **deploy) == "layer1_stopgrad"
    for other in (dict(model_b_alternating=False), dict(dr_profile="base"), dict(m3_test=True)):
        assert resolve("auto", {}, **(deploy | other)) == "legacy"
    for mode in ("legacy", "layer1_stopgrad", "layer2_structural"):
        assert resolve("auto", dict(wm_lag_mode=mode), **deploy) == mode
        assert resolve(mode, dict(wm_lag_mode="layer2_structural"), **deploy) == mode

    robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
    layout, kin = XiLayout(robot, device), Kinematics(robot, device)
    n = robot.dr.action_delay_substeps + 1
    xi = layout.center.repeat(n, 1)
    xi[:, layout.slices["action_lag"]] = torch.arange(n, device=device)[:, None]
    xi_n = layout.normalize(xi)
    assert layout.get(xi_n, "action_lag").flatten().tolist() == [-1., -.5, 0., .5, 1.]
    p = xi.new_zeros(n, 3)
    R = torch.eye(3, device=device).expand(n, -1, -1)
    q = xi.new_tensor(robot.default_joint_pos_list()).expand(n, -1)
    state = (p, R, p, p, q, torch.zeros_like(q), p + p.new_tensor([.3, 0., .1]), R, p, p)
    scene = xi.new_zeros(n, 10)
    scene[:, 0], scene[:, 1:4] = 1., .15
    with torch.random.fork_rng(devices=[] if torch.device(device).type == "cpu" else [device]):
        torch.manual_seed(11)
        pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True).to(device)
        heads = ReconstructionHeads(10, P2_VARIANT, with_commands=True).to(device)
        world = WorldModel(29, layout.dim, use_prev_action=True, hidden=(32, 32), structured=True,
                           object_state=True, **tri_world_kwargs(P2_VARIANT, kin)).to(device).requires_grad_(False)
        # Both output heads start at zero. Make both input paths observable.
        torch.nn.init.normal_(world.dynamics_head.weight, std=.02)
        torch.nn.init.normal_(world.wrist_head[-1].weight, std=.02)
        action = torch.randn_like(q, requires_grad=True)
        previous = torch.randn_like(q, requires_grad=True)
    depth = xi.new_zeros(n, world.visual_dim)
    args = SimpleNamespace(tri_actor_input="residual", student_mode="alternating", wm_lag_mode="layer1_stopgrad",
                           wm_batch=n, wm_window=1, depth_chunk=n)
    motion = SimpleNamespace(scene=lambda _: scene)

    def updates(layout):
        return TriLatentUpdates(pi, world, heads, None, None, motion, layout.normalize, args,
                                command_scale=xi.new_ones(29), xi_layout=layout)

    tri = updates(layout)
    assert tri.action_lag_zero == -1. and tri.action_lag_full == 1.

    def jacobians():
        # Observe the real logits before _causal_transition applies sigmoid.
        wrist = []
        with world.wrist_head.register_forward_hook(lambda module, inputs, out: wrist.append(out)):
            s1, returned, d1, contact = tri._causal_transition(state, action, previous, xi_n, scene, depth)
        assert returned is action
        values = torch.cat((s1[5], wrist[0]), -1)
        basis = torch.eye(values.numel(), device=device).view(-1, *values.shape)
        grads = torch.autograd.grad(values, (action, previous), basis, is_grads_batched=True)
        return (*s1, d1, contact, wrist[0]), [g.view(n, 31, n, 29) for g in grads]

    guarded, jac = jacobians()
    tri.wm_lag_mode = "legacy"
    legacy, baseline = jacobians()
    for actual, expected in zip(guarded, legacy):
        assert torch.equal(actual, expected)
    for actual, expected, blocked in zip(jac, baseline, (4, 0)):
        for lag in range(n):
            ref = expected[lag, :, lag]
            assert ref[:29].norm() > 0 and ref[29:].norm() > 0
            if lag == blocked:
                assert not actual[:, :, lag].any()
            else:
                assert torch.equal(actual[:, :, lag], expected[:, :, lag])

    tri.wm_lag_mode = "layer1_stopgrad"
    s1, a0, d1, _ = tri._causal_transition(state, action, previous, xi_n, scene, depth)
    s2, *_ = tri._causal_transition(s1, torch.zeros_like(action), a0, xi_n, scene, d1)
    assert torch.autograd.grad(s2[5][4].sum(), action)[0][4].norm() > 0

    tri.wm_lag_mode = "layer2_structural"
    a, ap = tri._dynamics_actions(action, previous, xi_n)
    assert torch.equal(a[:4], action[:4]) and torch.equal(a[4], previous[4])
    assert torch.equal(ap[1:], previous[1:]) and torch.equal(ap[0], action[0])
    da, dap = torch.autograd.grad((a + ap).sum(), (action, previous))
    assert (da[0] == 2).all() and (dap[4] == 2).all() and not da[4].any() and not dap[0].any()

    # Only structural routing changes the action slots supplied to WM fitting.
    mask = torch.ones(n, 1, device=device, dtype=torch.bool)
    frames = torch.zeros_like(mask, dtype=torch.long)
    images = xi.new_zeros(n, 1, 18, 32)
    flat = flatten_state(state)[:, None]
    window = dict(f=frames, mask=mask, xi=xi[:, None], a=action.detach()[:, None], a_prev=previous.detach()[:, None],
                  s=flat, s1=flat, depth0=images, depth1=images[:, None], contact=xi.new_zeros(n, 1, 4),
                  is_student=mask, in_teacher_domain=mask)
    replay = SimpleNamespace(sample_windows=lambda *args, **kwargs: window)
    world.wrist_head[-1].requires_grad_(True)
    opt = torch.optim.SGD(world.parameters(), lr=0.)
    for mode in ("legacy", "layer1_stopgrad", "layer2_structural"):
        tri.wm_lag_mode = mode
        with patch.object(tri, "world_step", wraps=world.step_latent) as step:
            tri.fit(replay, lambda *_: (xi.new_zeros(()), xi.new_zeros(n)), opt, tri.world_params, None)
        actual = step.call_args.args[1:3]
        expected = (a, ap) if mode == "layer2_structural" else (action, previous)
        assert all(torch.equal(x, y) for x, y in zip(actual, expected))

    short = XiLayout(replace(robot, dr=replace(robot.dr, action_delay_substeps=2)), device)
    tri = updates(short)
    partial_lag = short.normalize(xi[2:3])
    assert short.get(partial_lag, "action_lag") == 1. and tri.action_lag_full == 3.
    a, ap = tri._dynamics_actions(action[2:3], previous[2:3], partial_lag)
    da, dap = torch.autograd.grad((a + ap).sum(), (action, previous))
    assert (da[2] == 1).all() and (dap[2] == 1).all()
    base = XiLayout(task_robot("g1", "box_carry"), device)
    tri = updates(base)
    for mode in ("layer1_stopgrad", "layer2_structural"):
        tri.wm_lag_mode = mode
        a, ap = tri._dynamics_actions(action, previous, base.normalize(base.center.repeat(n, 1)))
        assert a is action and ap is previous
    print("OK: normalized 0..4 lag, exact qd/wrist Jacobians, delayed second step, structural and base routing")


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
    tri.wm_lag_mode = "legacy"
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
    replay = SimpleNamespace(start_indices=lambda batch, hist: (f, torch.arange(batch, device=device)),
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

    def alternating_step(state, depth, body, priv, cmd, previous, xi, scene, use_b, alpha, *, with_oracle,
                         encoder_grad=False):
        assert all(p.requires_grad == encoder_grad for p in pi.cmd_encoder.parameters())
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
            tri=SimpleNamespace(alternating_step=alternating_step,
                                alternating_step_stage2_bptt=partial(alternating_step, encoder_grad=True),
                                alternating_step_stage3=alternating_step), motion=motion,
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

        # Rung 1 already enables encoder gradients even though the RL optimizer starts at rung 2.
        scope["gate"].rung = 1
        scope["args"].stage2_cmd_bptt_lr = 1.5e-5
        encoder = (*pi.cmd_encoder.parameters(), *pi.cmd_ln.parameters())
        bptt = (*encoder, *pi.hat_rel.parameters())
        opt_cmd_rl = torch.optim.AdamW(bptt, weight_decay=0., fused=False)
        scope.update(opt_cmd_rl=opt_cmd_rl, cmd_stage2_bptt_params=encoder, cmd_bptt_params=bptt)
        scope["actor_update"]()
        assert all(p.grad is not None for p in encoder) and not opt_cmd_rl.state
        scope["gate"].rung = 2
        scope["actor_update"]()
        assert all(opt_cmd_rl.state[p]["step"] == 1 for p in encoder)
        assert all(p.grad is None and p not in opt_cmd_rl.state for p in pi.hat_rel.parameters())
        opt_cmd_rl.state.clear()

        def student_step(state, depth, body, cmd, previous, xi, scene, alpha):
            action = pi.command_encoded(body, depth, cmd, alpha)
            return (state[0] + action[:, :1],), action, depth, action[:, :4]

        scope["tri"].student_step = student_step
        scope["gate"].stage = 3
        scope["args"].stage3_unfreeze_depth = False
        scope["args"].no_sync = True
        opt_cmd = torch.optim.AdamW(bptt, lr=1e-4, fused=False)
        scope.update(opt_cmd=opt_cmd, NONFINITE=f.new_zeros(()))
        # A Python bool on the gradient norm would synchronize a CUDA training stream.
        with patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host read")):
            scope["actor_update"]()
        assert not opt_cmd.state and scope["NONFINITE"] == 0
        assert all(opt_cmd_rl.state[p]["step"] == 1 for p in bptt)
        scope["opt_cmd_rl"] = None
        try:
            scope["actor_update"]()
        except ValueError as exc:
            assert "requires opt_cmd_rl" in str(exc)
        else:
            raise AssertionError("Stage 3 silently reused the supervision optimizer")
    print("OK: Stage 2 freezes the relative head and Stage 3 gates initially unfused AdamW without a host read")


def check_p2_atomic_train_rollback_and_cmd_aux_head():
    helpers = load_entrypoint_functions(
        "train", ("cpu_snapshot", "capture_deploy_policy_snapshot", "capture_train_anchor", "restore_train_anchor",
                  "_save_atomic"), torch=torch, copy=copy, os=os)
    capture = helpers["capture_deploy_policy_snapshot"]
    restore = helpers["restore_train_anchor"]

    def exact(actual, expected):
        if torch.is_tensor(expected):
            assert actual.dtype == expected.dtype and actual.device == expected.device and actual.shape == expected.shape
            assert torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8))
        elif isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for key in expected:
                exact(actual[key], expected[key])
        elif isinstance(expected, (tuple, list)):
            for x, y in zip(actual, expected, strict=True):
                exact(x, y)
        else:
            assert actual == expected

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(313)
        pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10)
        heads = ReconstructionHeads(10, P2_VARIANT, with_commands=True, cmd_dim=10)
        teacher = TriLatentPolicy(10, P2_VARIANT).eval().requires_grad_(False)
        for module in frozen_command_modules(pi, heads):
            module.requires_grad_(False)
        avg = torch.optim.swa_utils.AveragedModel(
            pi, use_buffers=True, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.9))
        body, depth = torch.randn(2, 10, BODY_WITH_ROOT), torch.rand(2, 1, 18, 32)
        cmd = torch.tensor([[.1, .2, .0, 0., 1., 0., 0., .75, .05, -.1],
                            [.2, .0, .1, 0., 0., 1., 0., .72, .01, .1]])
        scene = torch.zeros(2, 10)
        scene[:, :4] = torch.tensor([1., .15, .2, .18])
        # Real TriLatentUpdates.fit_cmd with fixed samples, mirrored labels, 0.25 * auxiliary and relative root.
        scope, fit_cmd = stage3_update_fixture("cpu", pi, teacher, heads, body, depth, cmd, scene)
        opt_cmd, cmd_rl = scope["opt_cmd"], scope["opt_cmd_rl"]
        opt_pi = MuonAdam(pi.actor, [pi.actor], lr=8e-5, capturable=True)
        slow_adam_group(opt_pi.adam, pi.actor[-1].parameters(), .5)
        parts = (pi, avg, heads, opt_pi, opt_cmd, cmd_rl)
        meta = dict(iteration=100, stage=1.5, rung=0, a_success=None, b_score=None)
        live = capture(pi, avg, safety_survival=.96, **meta)
        assert live["weight_source"] == "live" and "cmd_norm.mean" in live["weights"]
        exact(live["weights"], pi.state_dict())
        pi.cmd_norm.mean.add_(.01)
        assert live["weights"]["cmd_norm.mean"].eq(0).all()
        meta.update(iteration=400, stage=2, a_success=.99)

        def policy_step(with_rl):
            opt_pi.zero_grad(set_to_none=True)
            cmd_rl.zero_grad(set_to_none=True)
            (pi.forward_deploy(body[..., :BODY], depth, cmd) - .1).square().mean().backward()
            opt_pi.step()
            if with_rl:
                cmd_rl.step()
            avg.update_parameters(pi)

        def lr_tensors():
            return [g["lr"] for opt in parts[3:] for g in opt.param_groups]

        for _ in range(2):
            fit_cmd()
            policy_step(False)
        assert opt_pi.muon.state and opt_pi.adam.state and not cmd_rl.state
        assert len(opt_cmd.state) == len(command_parameters(pi, heads))
        assert all(st["step"] == 2 for st in opt_cmd.state.values())
        for mod in (pi.cmd_encoder, pi.cmd_ln, pi.hat_rel, heads.cmd_aux_head):
            assert any(opt_cmd.state[p]["exp_avg"].abs().sum() > 0 for p in mod.parameters())

        for with_rl in (False, True):
            if with_rl:
                policy_step(True)
            assert bool(cmd_rl.state) == with_rl
            deploy = capture(avg.module, avg, safety_survival=.96, **meta)
            assert deploy["weight_source"] == "ema" and "n_averaged" not in deploy["weights"]
            exact(deploy["weights"], avg.module.state_dict())
            anchor = helpers["capture_train_anchor"](*parts, weight_source=deploy["weight_source"], **meta)
            assert anchor["meta"] == dict(meta, weight_source="ema")
            assert set(anchor) == {"meta", "pi_live", "pi_avg", "cmd_aux_head", "opt_pi", "opt_cmd", "opt_cmd_rl"}
            assert anchor["pi_avg"]["n_averaged"] == avg.n_averaged
            assert anchor["pi_avg"]["module.cmd_norm.mean"].data_ptr() != deploy["weights"]["cmd_norm.mean"].data_ptr()
            if with_rl:
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, "last.pt")
                    helpers["_save_atomic"](dict(best_deploy_policy=deploy, best_train_anchor=anchor), path)
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    exact(saved["best_train_anchor"], anchor)
                    exact(saved["best_deploy_policy"], deploy)
                    anchor = saved["best_train_anchor"]
                    del saved
            ref = copy.deepcopy((*parts, fit_cmd))
            original_lrs = lr_tensors()
            rng = torch.get_rng_state()
            # C13 negative control. Only the auxiliary head is changed, with identical data, moments and RNG.
            with torch.no_grad():
                heads.cmd_aux_head[-1].weight[0].zero_()
            restore(dict(anchor, cmd_aux_head=None), *parts)
            torch.set_rng_state(rng)
            fit_cmd()
            broken = pi.cmd_encoder[0].weight.detach().clone()
            restore(anchor, *parts)
            exact(heads.cmd_aux_head.state_dict(), ref[2].cmd_aux_head.state_dict())
            if not with_rl:
                # A previously empty RL optimizer may have been stepped since the snapshot.
                policy_step(True)
                assert cmd_rl.state
                restore(anchor, *parts)
                assert not cmd_rl.state
            with torch.no_grad():
                heads.cmd_aux_head[-1].weight[0].zero_()
                if with_rl:
                    pi.actor[0].weight.add_(1.)
                    pi.cmd_encoder[0].weight.zero_()
                    pi.cmd_norm.var.fill_(4.)
                    avg.n_averaged.add_(20)
                    avg.module.cmd_norm.mean.add_(2.)
                    for opt in (opt_cmd, cmd_rl, opt_pi.muon, opt_pi.adam):
                        for state in opt.state.values():
                            for value in state.values():
                                value.zero_()
                    for lr in original_lrs:
                        lr.fill_(.123)
            gate = GateController(stage=2, rung=1, deploy_gate=True, deploy_formal_evals_used=2,
                                  deploy_extension_used=1, deploy_cmd_bounces_used=2,
                                  deploy_consumed_eval_blocks=["first", "second"])
            ledger = {k: v for k, v in gate.state_dict().items() if k.startswith("deploy_")}
            assert gate.observe(150, dict(nonfinite_failed=1)) == "regression"
            events = []

            class Graph:
                def __init__(self, fn, ready=None):
                    self.fn = fn

                def close(self):
                    events.append(self.fn)

            def restore_after_close(*args, **kwargs):
                assert events == ["sync", "actor", "critic", "cmd"]
                assert kwargs == dict(critic=scope["critic"], opt_v=scope["opt_v"])
                restore(*args, **kwargs)
                events.append("restored")

            scope.update(gate=gate, pi_avg=avg, opt_pi=opt_pi, best_train_anchor=anchor, restore_train_anchor=restore_after_close,
                         GRAPH=True, Graphed=Graph, full=lambda: True, cmd_update=fit_cmd,
                         actor_update_g=Graph("actor"), critic_update_g=Graph("critic"), cmd_update_g=Graph("cmd"),
                         actor_graphs=lambda: (Graph("new_actor"), Graph("new_critic")))
            with patch.object(torch.cuda, "synchronize", side_effect=lambda: events.append("sync")), \
                    patch.object(torch.cuda, "empty_cache"):
                scope["p2_stage_transition"](2, 1, "regression")
            assert events[-1] == "restored" and scope["cmd_update_g"].fn is fit_cmd
            assert scope["actor_update_g"].fn == "new_actor" and scope["critic_update_g"].fn == "new_critic"
            assert ledger == {k: v for k, v in gate.state_dict().items() if k.startswith("deploy_")}
            assert all(p.grad is None for opt in parts[3:] for group in opt.param_groups for p in group["params"])
            for current, expected in zip(parts, ref[:6], strict=True):
                exact(current.state_dict(), expected.state_dict())
            exact(deploy["weights"], ref[1].module.state_dict())
            torch.set_rng_state(rng)
            fit_cmd()
            torch.set_rng_state(rng)
            ref[-1]()
            assert not torch.equal(broken, ref[0].cmd_encoder[0].weight)
            for current, expected in zip(parts, ref[:6], strict=True):
                exact(current.state_dict(), expected.state_dict())
            assert all(torch.is_tensor(lr) and lr is original for lr, original in zip(lr_tensors(), original_lrs, strict=True))
            # Another update must not mutate the saved Adam moments or step tensors on CPU.
            assert all(st["step"] + 1 == opt_cmd.state[p]["step"] for st, p in
                       zip(anchor["opt_cmd"]["state"].values(), scope["cmd_params"], strict=True))
            del ref
    print("OK: bitwise P2 rollback including auxiliary gradients, EMA, MuonAdam, empty/populated command RL and LR identity")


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
        torch=torch, gc=gc, pi=pi, teacher=teacher, pi_avg=avg, best_actor={"weights": best_weights}, best_train_anchor=None,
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
    probe.physical = SimpleNamespace(stages=f, recovery=f == 4)
    probe.task = SimpleNamespace(failure=lambda *args, **kwargs: torch.zeros_like(f))
    probe.history = torch.zeros(2, 10, 93, device=device)
    probe.alpha = torch.zeros(2, 1, device=device)
    policy = SimpleNamespace(body_dim=93, encode_depth=lambda x: x, command_encoded=lambda *args: probe.alpha)
    world = SimpleNamespace(step_carry=lambda *args: ((), None), step_depth=lambda *args: None)
    assert probe._imagined_survival(policy, world, 32, lambda x: x).eq(1).all()
    assert torch.stack(seen[1:]).eq(probe.ends - 1).all()
    print("OK: imagined action frames stay inside adjacent clips through the last clip")


def p2_gate_fixture(tmp, gate, scores):
    """Exercise the trainer's admission, snapshots and JSONL without a simulator."""
    pi = torch.nn.Module()
    pi.actor = torch.nn.Linear(2, 1)
    pi.cmd_encoder = torch.nn.Linear(1, 2)
    critic = torch.nn.Linear(2, 1)
    return load_entrypoint_functions(
        "train", ("check_alternating_gate", "record_p2_pass", "log_alternating_gate", "training_weights",
                  "cpu_snapshot", "capture_deploy_policy_snapshot", "capture_train_anchor", "restore_train_anchor",
                  "stage3_safety_due", "check_stage3_safety", "resolve_stage3_safety_every"),
        gate=gate, MODEL_B_ALTERNATING=True, ALTERNATING=True, os=os, json=json, math=math, torch=torch, copy=copy,
        gc=gc, args=SimpleNamespace(log_dir=tmp, seed=17, gate_chunk_envs=512), dev="cpu", K=10, Hh=10,
        RUNGS=RUNGS, motion=SimpleNamespace(names=range(1036)), robot=None, mdp=None, p2_gate_scores=scores,
        pi=pi, pi_avg=None, decoders=None, opt_pi=torch.optim.Adam(pi.actor.parameters()),
        critic=critic, opt_v=torch.optim.Adam(critic.parameters()),
        opt_cmd=torch.optim.AdamW(pi.cmd_encoder.parameters()), opt_cmd_rl=torch.optim.AdamW(pi.cmd_encoder.parameters()),
        best_actor=None, best_train_anchor=None, best_deploy_policy=None, p2_stage_transition=lambda *args: None,
        p_imag=torch.zeros(()), p_collect=torch.zeros(()), dagger_weight=torch.zeros(()), alternating_window=torch.zeros(4))


def check_p2_stage2_midrung_safety_and_stage3_periodic():
    calls, injected = [], {}

    def scores(stage, *, full_student, fast_subset):
        calls.append((stage, full_student, fast_subset))
        return dict(fast_subset=fast_subset, a_rollouts=512 if fast_subset else 1036, a_success=.99,
                    a_drop=0., real_vs_imag_gap=.01, b_survival_50=.92, imag_survival_b=.91,
                    safety_survival=.95, nonfinite_failed=0) | injected

    gate = GateController(model_b=True, deploy_gate=True, stage=1.5, stage1_5_step=100,
                          rung_steps=300, gate_interval=150, stage2_pass_windows=1)
    root = Path(__file__).resolve().parents[1]
    output = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]), contextlib.redirect_stdout(output):
        torch.random.default_generator.manual_seed(73)
        scope = p2_gate_fixture(tmp, gate, scores)
        scope.update(gate_probe=None, teacher=None, command_scale=None, wm=None, teacher_wm_ref=None, layout=None,
                     finite_evidence=lambda stats: stats, write_deploy_evidence=lambda *args: args[-1],
                     evaluate_deploy_snapshot=lambda *args, **kw: dict(
                         status="pass", block_id="block1", metrics=dict(deploy=dict(safety_survival=.97))))
        check = scope["check_alternating_gate"]
        assert check(117)[0] == "deploy_warmup_passed" and (gate.stage, gate.rung) == (2, 0)
        anchor, deploy, actor = (scope[k] for k in ("best_train_anchor", "best_deploy_policy", "best_actor"))
        assert anchor["meta"]["iteration"] == deploy["iteration"] == 117 and deploy["safety_survival"] == .97
        assert gate.deploy_formal_evals_used == 1 and gate.deploy_consumed_eval_blocks == ["block1"]
        assert not any(gate.due(117 + i, 50) for i in range(150)) and gate.due(267, 50)
        for elapsed in (150, 300):
            for bad in (dict(safety_survival=.80), dict(safety_survival=float("nan")),
                        dict(safety_survival=float("inf")), dict(nonfinite_failed=1)):
                scope["gate"] = trial = GateController(**gate.state_dict())
                injected.clear()
                injected.update(bad)
                assert check(117 + elapsed)[0] == "regression" and trial.stage == 1
                assert calls[-1] == (2, False, elapsed == 150)
                assert trial.deploy_formal_evals_used == 1 and trial.deploy_consumed_eval_blocks == ["block1"]
                assert scope["best_train_anchor"] is anchor and scope["best_deploy_policy"] is deploy
                assert scope["best_actor"] is actor
                base = replace(gate, deploy_gate=False)
                assert base.observe(117 + elapsed, scores(2, full_student=False, fast_subset=elapsed == 150)) == (
                    "hold" if elapsed == 150 else "rung_passed")
        scope["gate"] = gate
        injected.clear()
        assert check(267)[0] == "hold" and calls[-1] == (2, False, True)
        assert scope["best_train_anchor"] is anchor and scope["best_deploy_policy"] is deploy
        scope["gate"] = GateController(**gate.state_dict())
        injected["b_survival_50"] = .84
        assert check(417)[0] == "hold" and scope["best_train_anchor"] is anchor and scope["best_actor"] is actor
        scope["gate"] = gate
        injected.clear()
        assert gate.due(417, 50) and check(417)[0] == "rung_passed" and calls[-1] == (2, False, False)
        assert gate.rung == 1 and gate.deploy_formal_evals_used == 1
        assert scope["best_train_anchor"]["meta"]["rung"] == 0 and scope["best_deploy_policy"]["iteration"] == 417
        assert scope["best_train_anchor"] is not anchor and scope["best_actor"] is not actor
        # A successful full final window is recorded before Stage 3 changes the trainable modules.
        assert check(717)[0] == "rung_passed" and check(1017)[0] == "rung_passed"
        injected.update(physical_success=.90, physical_survival=.96, student_tracking_success=.71,
                        stage_3_rollouts=30, stage_3_tracking_failed=25, stage_3_task_failed=0, stage_3_safety_failed=0,
                        loaded05_rollouts=16, loaded05_task_failed=14,
                        loaded05_acquire_failed=0, loaded05_nonfinite_failed=0,
                        unified_loaded05_rollouts=16, unified_loaded05_pass_rate=.75,
                        **{"05_empty_rollouts": 16, "05_empty_task_failed": 0})
        legacy = p2_gate_fixture(tmp, GateController(**gate.state_dict()), scores)
        legacy["best_actor"] = dict(rung=3, b_score=1.99)  # pre-fix actor could be from a rejected window
        assert legacy["check_alternating_gate"](1317)[0] == "specialization_passed"
        assert legacy["best_train_anchor"]["meta"]["iteration"] == legacy["best_deploy_policy"]["iteration"] == 1317
        assert check(1317)[0] == "specialization_passed" and calls[-1] == (2, True, False)
        anchor = scope["best_train_anchor"]
        assert anchor["meta"]["stage"] == 2 and anchor["meta"]["rung"] == 3 and gate.stage == 3
        due = scope["stage3_safety_due"]
        assert [i for i in range(1317, 2318) if due(gate, i, 500)] == [1817, 2317]
        assert not due(gate, 1817, 0) and not due(replace(gate, stage=2), 1817, 500)

        counts = dict(physical_survival=.93, safety_failed=2, loaded05_acquire_failed=1, stage_3_tracking_failed=1,
                      **{"05_empty_safety_failed": 0})
        closed = []

        class Probe:
            def __init__(self, *args, chunk_envs, use_graph, dynamics_actions):
                assert chunk_envs == 512 and not use_graph
                assert dynamics_actions is scope["_wm_actions"]

            def run(self, weights, branch, *, steps, fast_subset):
                assert weights is scope["pi"] and branch == "student" and steps == 50 and fast_subset
                torch.rand(1)
                return counts | injected

            def run_loaded05_full(self, weights):
                assert weights is scope["pi"]
                torch.rand(1)
                return dict(n_clips=16, full_rollout=True, completed=0, task_failed_union=16)

            def close(self):
                closed.append(True)

        scope["CarryGateProbe"] = Probe
        scope["_wm_actions"] = object()
        rng = torch.get_rng_state()
        ledger = gate.state_dict()
        with patch.object(gc, "collect") as collect, patch.object(torch.cuda, "empty_cache") as empty:
            for i, (safety, survival, nonfinite, refresh) in enumerate((
                    (.89, .95, 0, False), (.95, .84, 0, False), (.95, .93, 1, False),
                    (.90, .85, 0, True), (.95, .94, 0, True), (.98, .90, 0, False), (.95, .94, 0, True))):
                injected.clear()
                injected.update(safety_survival=safety, survival_50=survival, nonfinite_failed=nonfinite)
                previous = scope["best_deploy_policy"]
                it = 1817 + i * 500
                assert scope["check_stage3_safety"](it) is refresh
                best = scope["best_deploy_policy"]
                if refresh:
                    assert best["stage"] == 3 and best["iteration"] == it and best["b_score"] == survival
                else:
                    assert best is previous
                assert scope["best_train_anchor"] is anchor and gate.state_dict() == ledger
                assert len(closed) == collect.call_count == empty.call_count == i + 1
        assert torch.equal(rng, torch.get_rng_state()) and output.getvalue().count("WARNING Stage 3") == 4
        rows = [json.loads(line) for line in (Path(tmp) / "alternating_gate.jsonl").read_text().splitlines()]
        json.dumps(rows, allow_nan=False)
        periodic = [row for row in rows if row["reason"] == "stage3_safety_check"]
        assert len(periodic) == 7 and all(counts.items() <= row["metrics"].items() for row in periodic)
        assert all(row["metrics"]["loaded05_full_299"]["task_failed_union"] == 16 for row in periodic)
        assert periodic[-1]["metrics"].items() >= injected.items()
        injected.clear()
        trial = GateController(stage=1.5, stage1_5_step=100, rung_steps=300)
        base = p2_gate_fixture(tmp, trial, scores)
        check = base["check_alternating_gate"]
        warmup = dict(v_loss=.1, wm_err8_in_domain=.45, wm_err8=.6)
        assert check(120, update_metrics=warmup)[0] == "critic_warmup_passed"
        assert base["best_train_anchor"]["meta"]["iteration"] == base["best_deploy_policy"]["iteration"] == 120
        assert check(420)[0] == "rung_passed" and check(720)[0] == "rung_passed"
        deploy = base["best_deploy_policy"]
        assert (deploy["stage"], deploy["rung"]) == (2, 1)
        # Regress twice from Rung 2, then twice from Rung 1. Only the recovery snapshots move back.
        for start, stage in ((720, 2), (1220, 1.5)):
            injected.update(a_drop=4 / 192)  # First resolvable fast drop above the 2% limit.
            assert check(start + 100)[0] == check(start + 200)[0] == "regression"
            injected.clear()
            if stage == 1.5:
                injected.update(cosine=.95, action_rms=.1, physical_survival=.95, survival_50=.9)
                assert check(1520)[0] == "hold" and check(1620)[0] == "shadow_alignment_passed"
                trial.stage1_5_step = 100
            it = start + 500
            assert check(it, update_metrics=warmup)[0] == ("rung_passed" if stage == 2 else "critic_warmup_passed")
            meta = base["best_train_anchor"]["meta"]
            assert (meta["stage"], meta["rung"], meta["iteration"]) == (stage, 0, it)
            assert base["best_actor"]["iteration"] == it and base["best_deploy_policy"] is deploy

        parts = (base["pi"], None, None, base["opt_pi"], base["opt_cmd"])
        no_rl = base["capture_train_anchor"](*parts, None, **meta)
        assert no_rl["opt_cmd_rl"] is None
        base["restore_train_anchor"](base["best_train_anchor"], *parts, None)
        base["restore_train_anchor"](no_rl, *parts, base["opt_cmd_rl"])

        flags = preset_flags(root, tmp)
        deploy_flags = flags("--preset", "alternating_p2_deploy")
        fast_flags = flags("--preset", "alternating_p2_fast")
        base_flags = flags("--preset", "alternating_p2")
        assert (deploy_flags["gate_interval"], deploy_flags["rung_steps"]) == ("150", "300")
        assert (fast_flags["gate_interval"], fast_flags["rung_steps"]) == ("300", "300")
        assert "gate_interval" not in base_flags and "rung_steps" not in base_flags
        # Use the actual parser and activation conditions, without importing the CUDA training entry point.
        path = root / "src/blinkmimic/train.py"
        nodes = ast.parse(path.read_text()).body
        cli = nodes[:next(i for i, n in enumerate(nodes)
                          if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "args") + 1]
        cli.extend(n for n in nodes if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) in
                   ("M3_TEST", "DEPLOY_GATE_ACTIVE", "args.stage3_safety_every"))
        program = compile(ast.Module(body=cli, type_ignores=[]), str(path), "exec")
        for profile, options, expected in (("base", [], 0), ("deploy_v1", [], 500),
                                           ("deploy_v1", ["--alternating_test", "m3"], 0),
                                           ("deploy_v1", ["--alternating_test", "m3_smoke"], 0),
                                           ("deploy_v1", ["--stage3_safety_every", "0"], 0),
                                           ("base", ["--stage3_safety_every=7"], 7)):
            namespace = dict(__file__=str(path), MODEL_B_ALTERNATING=True,
                             resolve_stage3_safety_every=scope["resolve_stage3_safety_every"])
            with patch.object(sys, "argv", ["train", "--dr_profile", profile, *options]):
                exec(program, namespace)
            assert namespace["args"].stage3_safety_every == expected
        saved = Path(tmp) / "deploy.pt"
        torch.save(dict(args=dict(deploy_flags, stage3_safety_every=73)), saved)
        assert flags("--resume", str(saved))["stage3_safety_every"] == "73"
        assert flags("--resume", str(saved), "--stage3_safety_every", "0")["stage3_safety_every"] == "0"
    print("OK: P2 warmup and full-pass anchors, deploy mid-rung safety, periodic Stage 3 checks and presets")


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
        scope = p2_gate_fixture(tmp, gate, probe)
        actor = scope["pi"].actor
        scope["best_actor"] = dict(success=.992, rung=0)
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


def _loaded05_fixture(device, n, steps):
    ids = torch.arange(n, device=device)
    scenes = torch.zeros(n, 10, device=device)
    scenes[:, :4] = scenes.new_tensor([1., .15, .15, .15])
    task = object.__new__(CarryStudentTask)
    task.stages = torch.full_like(ids, 4)
    task.recovery_clips = ids < 0
    task.mdp = SimpleNamespace(motion=SimpleNamespace(scenes=scenes, clip_end=torch.full_like(ids, steps),
                                                     recovery_complete=ids < 0))
    root = scenes.new_zeros(n, 3)
    root[:, 2] = .8
    box = root + root.new_tensor([.25, 0., .1])
    R = torch.eye(3, device=device).expand(n, -1, -1)
    v = torch.zeros_like(root)
    q = scenes.new_zeros(n, 29)
    state = (root, R, v, v, q, q, box, R, v, v)
    contacts = torch.ones(n, 4, dtype=torch.bool, device=device)
    cmd = scenes.new_zeros(n, 10)
    cmd[:, 3 + CommandMode.CARRY_MOVE] = 1.
    return CarryPhysicalStats(task, ids), state, contacts, cmd


@torch.no_grad()
def _check_raw_action_and_probe(device):
    n, steps = 5, 6
    ids = torch.arange(n, device=device)
    physical, state, contacts, cmd = _loaded05_fixture(device, n, steps)
    raw = cmd.new_ones(n, 29)
    raw[:, 7] = cmd.new_tensor([21., float("inf"), -float("inf"), float("nan"), 0.])
    finite = ids.eq(0) | ids.eq(4)
    alive = torch.ones_like(finite)
    pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, cmd_dim=10).to(device).eval()
    hist, image = raw.new_zeros(n, 10, pi.body_dim), raw.new_zeros(n, 1, 18, 32)
    obs, goal = raw.new_zeros(n, 124), raw.new_zeros(n, GOAL_DIM)
    args = (alive, None, slice(None), False)
    with patch.object(pi, "command", return_value=raw):
        for predict in (partial(pi.forward_deploy, hist, image, cmd),
                        partial(pi.eval_command_action, hist, image, cmd, *args),
                        partial(pi.eval_action, hist, image, pi.privileged(obs, goal), *args)):
            action, valid = predict(return_raw_finite=True)
            assert torch.equal(valid, finite) and action[0, 7] == 20. and action[4, 7] == 0.
            torch.testing.assert_close(action, raw.clamp(-20, 20), equal_nan=True)
            torch.testing.assert_close(predict(), action, equal_nan=True)

    # Exercise both policy branches, the fixed-address buffers and the actual chunk reducer.
    probe = object.__new__(CarryGateProbe)
    probe.physical, probe.task, probe.motion = physical, physical.task, physical.task.mdp.motion
    motion = probe.motion
    motion.names = [f"05_zero_stand/B_{i}" if i != 2 else "04_locomotion/test" for i in range(n)]
    motion.clip_start, motion.clip_len, motion.clip_id = ids * 0, motion.clip_end + 1, torch.zeros(steps, device=device, dtype=torch.long)
    motion.commands = SimpleNamespace(sample_cmd=lambda *_args, **_kwargs: cmd)
    probe.goal, probe.goal_frames = lambda *_: goal, 10
    probe.worlds, probe.ends, probe.valid = ids, ids.clone(), alive.clone()
    probe.history, probe.actions, probe.commands = hist, torch.zeros_like(raw), torch.zeros_like(cmd)
    probe.raw_action_finite, probe.alpha = alive.clone(), cmd.new_zeros(n, 1)
    probe.tracking_failed, probe.physical_failed = ids.clone(), ids.clone()
    probe.camera = SimpleNamespace(eval_depth=lambda: image, contacts=lambda: contacts)
    probe.use_graph = False
    env = probe.env = SimpleNamespace(done_eval=~alive, failed_eval=~alive, ep_ret=cmd.new_zeros(n),
                                      ep_disc_ret=cmd.new_zeros(n), f=ids * 0, ep_step=ids * 0,
                                      a_prev=torch.zeros_like(raw), observe=lambda: obs)
    probe.live_state = env.f, env.ep_step, env.a_prev
    executed = []

    def reset(worlds, frames):
        env.f.copy_(frames)
        env.ep_step.zero_()

    def step(action, score):
        executed.append(action.clone())
        frame = env.f.clone()
        env.f, env.ep_step, env.a_prev = frame + 1, env.ep_step + 1, action
        contacts[0, 2:] = frame[0] != 2
        contacts[1, 2:] = False
        return dict(s1=flatten_state(state), f=frame, done=env.f >= probe.ends, term=~alive)

    env.reset, env.step_core = reset, step
    env.state = lambda rows: tuple(x[rows] for x in state)
    motion.stage_names = ("01_approach_lift", "02_carry_move", "03_lower_place", "04_locomotion", "05_zero_stand")
    motion.root_p, motion.box_pos = (x[:1].expand(steps + 1, -1) for x in (state[0], state[6]))
    motion.root_R = motion.box_rot = state[1][:1].expand(steps + 1, -1, -1)
    ptr = probe.raw_action_finite.data_ptr()
    with patch.object(pi, "command", return_value=raw):
        for deploy in (False, True):
            probe._reset(ids, deploy)
            assert probe.raw_action_finite.all() and probe.raw_action_finite.data_ptr() == ptr
            probe._predict(pi, deploy=deploy, alignment=False)
            assert torch.equal(probe.raw_action_finite, finite)
            probe._simulate()
            assert torch.equal(executed[-1], torch.where(finite[:, None], raw.clamp(-20, 20), 0.))
            assert torch.equal(env.failed_eval, ~finite)
            assert torch.equal(physical.nonfinite_failed, ~finite & deploy)

    # Two loaded failures in each chunk. Only the first chunk has a third loaded clip and two empty clips.
    motion.scenes[2:4, 0] = 0.
    probe.task.stages[2] = 3
    probe._imagined_survival = lambda *_: cmd.new_full((n,), .75)
    counts = defaultdict(float)
    with patch.object(pi, "command", return_value=torch.zeros_like(raw)):
        probe._run_chunks([(ids, steps), (ids[:2], steps)], counts, pi, True, False, None, object(), 4, None)
    scores = probe._scores(7, counts, True, False, None, object())
    assert scores["physical_survival"] == scores["real_survival_b"] == 1. and scores["imag_survival_b"] == .75
    assert scores["paired_bss_status"] == "INSUFFICIENT_FAILURES" and scores["paired_failed_count"] == 0
    assert scores["paired_brier"] == .0625 and scores["paired_failed_mae"] is scores["paired_bss"] is None
    assert scores["safety_failed"] == 2 and scores["safety_survival"] == 1. - 2 / 7
    assert scores["physical_completed_legacy_strict"] == 3 and scores["physical_success"] == 3 / 7
    assert scores["loaded05_rollouts"] == 5 and scores["loaded05_task_failed"] == 4
    assert scores["loaded05_acquire_failed"] == scores["loaded05_safety_failed"] == 2
    assert scores["loaded05_completed"] == 1 and scores["nonfinite_failed"] == 0
    for group in ("stage_3", "05_empty"):
        assert scores[f"{group}_rollouts"] == scores[f"{group}_completed"] == 1
        assert scores[f"{group}_task_failed"] == scores[f"{group}_tracking_failed"] == 0
    assert physical.loaded05_summary()["n_clips"] == 2
    assert "loaded05_task_failed" not in probe._physical_counts(full_rollout=False)


def check_p2_raw_action_finite_and_loaded05_safety(device):
    _check_raw_action_and_probe(device)
    n, steps = 16, 8
    p, state, contacts, cmd = _loaded05_fixture(device, n, steps)
    assert (p.GRASP_ACQUIRE_WINDOW, p.GRASP_ACQUIRE_CONSEC, p.SUSTAINED_LOST_GRIP_STREAK) == (5, 2, 3)
    assert (p.MAX_RELATIVE_BOX_DROP_M, p.MAX_RELATIVE_BOX_FALL_VEL_MPS) == (.04, .35)
    initial = {k: (v.data_ptr(), v.clone()) for k, v in vars(p).items() if isinstance(v, torch.Tensor)}

    def add(t, current=state, finite=None):
        p.add(current, contacts, cmd, torch.full_like(p.ends, t), action_finite=finite)

    # Even a plausible final pose on all 16 clips cannot recover a missed deadline.
    for t in range(steps):
        contacts[:, 2:] = t in (0, 2) or t >= 5
        add(t)
    assert p.acquire_failed.all() and not (p.grasp_established | p.completed | p.safety_failed).any()
    assert p.task_failed_loaded05().all() and (p.step_count == 5).all() and not p.post_grasp_steps.any()
    summary = p.loaded05_summary()
    assert summary["n_clips"] == summary["acquire_failed"] == summary["task_failed_union"] == 16
    assert summary["completed"] == summary["safety_failed"] == 0

    p.reset_inplace()
    for t in range(steps):
        contacts[:, 2:] = True
        contacts[0, 2:] = t > 0                 # confirms on step 3
        contacts[1, 2:] = t >= 3                # confirms on step 5
        contacts[2, 2] = t not in (2, 3)
        contacts[3, 2] = t not in (2, 3, 4)
        contacts[4, 2:] = t != 2
        contacts[8, 2:] = t >= 4                # steps 5 and 6 are too late
        contacts[9, 2:] = t != steps - 1
        box, box_v = state[6].clone(), state[8].clone()
        if t == 2:
            box[5, 2] -= .041
            box_v[6, 2] = -.351
            box[7, 2] -= .039
            box_v[7, 2] = -.35
        if t == steps - 1:
            box[10, 2] -= .085                  # hard drop (>8cm) fails even on the terminal step
        add(t, (*state[:6], box, state[7], box_v, state[9]))
        if t == 2:
            # Under recoverable slip-drop, a single-step 4.1 cm dip or -0.351 m/s spike is tolerated if it recovers.
            assert p.safety_failed[4] and not p.safety_failed[5:7].any() and not p.failed.any() and p.active.all()
        if t == 3:
            assert not p.sustained_lost_grip.any() and not p.safety_failed[2:4].any()
        if t == 4:
            assert p.sustained_lost_grip[3] and p.safety_failed[3] and p.grasp_established[1]
    assert p.step_count[:2].tolist() == [3, 5] and p.post_grasp_steps[:2].tolist() == [5, 3]
    # Row 5 (1-frame 4.1cm dip) and Row 6 (1-frame -0.351 m/s spike) now recover cleanly!
    assert p.completed[:11].tolist() == [True, True, True, False, False, True, True, True, False, False, False]
    assert not p.completed_legacy_strict[:3].any() and p.completed_legacy_strict[10]
    assert p.single_hand_loss_steps[2:4].tolist() == p.max_non_both_streak[2:4].tolist() == [2, 3]
    assert p.dual_hand_detach_steps[4] == 1 and p.re_grasp_count[2:5].tolist() == [1, 1, 1]
    assert p.safety_failed[3:5].all() and not p.box_slip_drop_failed[5:7].any() and p.acquire_failed[8]
    assert p.recovered_dip_count[5].item() == 1
    assert p.loaded05_summary().items() >= dict(n_clips=16, completed=11, completed_legacy_strict=9, task_failed_union=5,
                                        acquire_failed=1, safety_failed=4, sustained_lost_grip=1,
                                        dual_hand_detach_failed=2, box_slip_drop_failed=1, nonfinite_failed=0,
                                        legacy_lost_grip=7, phys_failed=0, cmd_comp_slip_failed=1,
                                        vel_slip_failed=0).items()

    # Inject both failure sources on the first, post-grasp and final steps. Inactive rows must freeze.
    p.reset_inplace()
    for t in range(steps):
        contacts[:, 2:] = True
        contacts[6, 2:] = False
        contacts[7, 2:] = t < 2
        valid = torch.ones_like(p.active)
        joints, omega, box = state[4].clone(), state[9].clone(), state[6].clone()
        if t in (0, 2, steps - 1):
            row = (0, 2, steps - 1).index(t)
            valid[row] = False
            (joints if row == 1 else omega)[row + 3, 0] = float("nan")
        if t == 3:
            box[7, 2] -= .085
        add(t, (*state[:4], joints, state[5], box, state[7], state[8], omega), valid)
    assert p.nonfinite_failed[:6].all() and p.failed[:6].all() and p.safety_failed[:6].all()
    assert not p.completed[:8].any() and not p.active.any() and p.step_count[0] == p.step_count[3] == 1
    assert p.acquire_failed[6] and p.sustained_lost_grip[7] and p.dual_hand_detach_failed[7] and p.box_slip_drop_failed[7]
    assert p.task_failed_loaded05().sum() == 8
    add(steps, finite=torch.zeros_like(p.active))
    assert p.nonfinite_failed.sum() == 6
    p.reset_inplace()
    for name, (ptr, value) in initial.items():
        actual = getattr(p, name)
        assert ptr == actual.data_ptr() and torch.equal(actual, value), name
    contacts[:, 2:] = True
    for t in range(steps):
        add(t)
    assert p.completed.all() and p.completed_legacy_strict.all() and not p.task_failed_loaded05().any()

    # Empty stand, locomotion and a settled floor placement all finish without ever grasping.
    p, state, contacts, cmd = _loaded05_fixture(device, 3, 1)
    p.stages[:] = p.stages.new_tensor([4, 3, 2])
    p.scenes[:2, 0] = 0.
    state[6][2, 2] = .15
    cmd[2, 3:] = 0.
    cmd[2, 3 + CommandMode.LOWER_PLACE] = 1.
    contacts[:, 2:] = False
    p.add(state, contacts, cmd, p.ends - 1)
    assert p.completed.all() and p.completed_legacy_strict.all() and not p.step_count.any()
    assert p.loaded05_summary()["n_clips"] == 0
    p, state, contacts, cmd = _loaded05_fixture(device, 1, 1)
    p.recovery.fill_(True)
    p.add(state, contacts, cmd, p.ends - 1)
    assert p.completed.all() and not p.step_count.any() and p.loaded05_summary()["n_clips"] == 0
    print("OK: raw action safety, acquisition deadline, contact and slip latches, chunk reset and gate counts")


def check_p2_student_evaluation(device):
    pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True).to(device)
    checkpoint = dict(args=dict(goal_frames=10, hist=10, student_mode="alternating", tri_variant=P2_VARIANT,
                                predict_rel_root=True), pi=pi.state_dict(), iteration=5000)
    branches = SimpleNamespace(eval_branch="student", eval_steps=11, online=False, pair_details=False, zero_stands_only=False,
                               eval_hold=False, eval_clutter=False, repeats=1,
                               eval_sensor_profile="default", eval_hand_box_friction=None)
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
        env.done_eval |= env.f >= motion.clip_end
        terms = {key: action.new_zeros(2) for key in ("box_track", "e_root_pos", "e_key_body_pos",
                                                       *CarryStageStats.errors.values())}
        return dict(s1=flatten_state(state), r=torch.ones(2, device=device), f=frame, terms=terms,
                    term=torch.zeros_like(done))

    env.reset, env.step = reset, step
    env.observe = lambda: torch.zeros(2, pi.body_dim, device=device)
    physical, state, contacts, _ = _loaded05_fixture(device, 2, 20)
    env.state = lambda: state
    motion.root_p, motion.root_R = state[0][:1].expand(121, -1), state[1][:1].expand(121, -1, -1)
    motion.q = state[4][:1].expand(121, -1)
    motion.scene = lambda _: physical.scenes
    physical.ends.copy_(motion.clip_end)
    physical.stages.copy_(clips + 2)
    physical.scenes[:, 0] = 0.
    physical.audit_safety = True
    physical._audit_frame = lambda *_: None
    physical.safety_summary = lambda: {"carry_clips": 0}

    def physical_factory(*_, audit_safety=False):
        assert audit_safety
        return physical

    camera = SimpleNamespace(reset_extrinsics=lambda ids: None, images=lambda **_: (torch.zeros(2, 1, 18, 32, device=device),),
                             contacts=lambda: contacts)
    policy_factory = lambda *_, **kw: pi if kw["with_commands"] and kw["predict_rel_root"] else None  # noqa: E731
    scope = load_entrypoint_functions(
        "evaluate", ("validate_eval_branch", "evaluate"),
        torch=torch, TrackingSim=TrackingSim, args=branches, parser=parser, networks=networks,
        TriLatentPolicy=policy_factory, device=device, dev=device, evaluation_weights=lambda ck, online: ck["pi"],
        student_branch=True, camera=camera, motion=motion, sensor_calibration={},
        mdp=SimpleNamespace(step_reward_limit=lambda f: f.new_ones(2), cfg=RewardCfg()),
        robot=SimpleNamespace(joint_names=()), CarryStudentTask=lambda *_: None, CarryPhysicalStats=physical_factory,
        CarryStageStats=CarryStageStats, CommandMode=CommandMode, STAGES=STAGES, N=2, C=2,
        clip_of=clips, selected_clips=clips, clip_names=list(stages), init_depth_gate=init_depth_gate,
        step_depth_gate=step_depth_gate, unflatten_state=lambda *_, **__: state,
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
    assert result["safety_audit"] == {"carry_clips": 0}
    assert result["reward_cfg"] == "eval_default"
    ramp = torch.stack(actions)
    torch.testing.assert_close(ramp[:, 0], torch.linspace(1., 0., 11, device=device))
    assert not ramp[:, 1].any()
    assert result["safety_survival"] == 1. and "task_failed_union" not in result["loaded05"]
    branches.eval_steps, branches.pair_details, branches.seed = None, True, 7
    checkpoint["wall_time"] = 0.
    actions.clear()
    raw = env.a_prev.new_tensor([float("-inf"), 21.])[:, None].expand(-1, 29)
    with patch.object(pi, "command_encoded", return_value=raw):
        result = scope["evaluate"](env, checkpoint)
    assert torch.equal(torch.stack(actions), raw.new_tensor([0., 20.]).expand(20, -1))
    assert env.failed_eval.tolist() == [True, False] and result["n_failed"] == 1
    assert result["first_failure_frames"] == {stages[0]: [1], stages[1]: [-1]}
    assert result["first_failure_bits"] == {stages[0]: [64], stages[1]: [0]}
    assert [result["per_stage"][stage]["n_failed"] for stage in stages] == [1, 0]
    assert result["safety_failed"] == result["nonfinite_failed"] == result["physical_completed_legacy_strict"] == 1
    assert result["physical_survival_rate"] == result["safety_survival"] == result["physical_success_rate"] == .5
    assert result["loaded05"]["n_clips"] == result["loaded05"]["task_failed_union"] == 0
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
    student_task.recovery_clips = stage == 4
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
    mdp.cfg = RewardCfg(w_foot_pos=.5, w_box_ori=1.2, w_action_rate=-.05, sugar_gait=True)
    mdp.feet = [0, 1]
    scene = torch.zeros(4, 10, device=device)
    scene[:3, :4] = scene.new_tensor([1., .15, .15, .15])
    mdp.motion = SimpleNamespace(object_state=True, scene=lambda frames: scene[frames])
    task.mdp = mdp
    frames = torch.arange(4, device=device)
    cap = task.track_cap(frames)
    torch.testing.assert_close(cap, mdp.step_reward_limit(frames))
    torch.testing.assert_close(cap, scene.new_tensor([.174, .174, .174, .110]))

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
    mdp.cfg = replace(cfg, sugar_gait=True)
    torch.testing.assert_close(mdp.step_reward_limit(frames), plane.new_tensor([.110, .174]))
    mdp.cfg = cfg  # P0 keeps the calibrated foot target on both frames.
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
    scene[:, 4:7] = p.new_tensor((1., 0., .66 - TABLE_HALF_SIZE[2]))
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
    torch.testing.assert_close(floors, floors.new_tensor([.16, .32, .22, .12, .08]))
    torch.testing.assert_close(caps, caps.new_tensor([.23, .42, .28, .16, .11]))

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


def check_p2_stage3_compile_gradients(device, *, joint16=False):
    args = SimpleNamespace(student_mode="alternating", tri_actor_input="residual",
                           stage3_dagger_weight=.15, stage3_unfreeze_depth=True)
    scope = load_entrypoint_functions(
        "train", ("actor_update", "set_command_bptt_grad"), MODEL_B_ALTERNATING=True, ALTERNATING=True,
        gate=GateController(stage=3), args=args,
    )
    try:
        scope["actor_update"]()
    except ValueError as exc:
        assert "--stage3_unfreeze_depth" in str(exc) and "--stage3_dagger_weight" in str(exc)
    else:
        raise AssertionError("Stage 3 DAgger must reject unfrozen depth before sampling replay")
    args.stage3_unfreeze_depth = False

    n, horizon = 4, 3
    robot = task_robot("g1", "box_carry", dr_profile="deploy_v1" if joint16 else "base")
    kin, layout = Kinematics(robot, device), XiLayout(robot, device)
    pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10).to(device)
    scope["pi"] = pi
    set_command_bptt_grad = scope["set_command_bptt_grad"]
    teacher = TriLatentPolicy(10, P2_VARIANT).to(device).eval().requires_grad_(False)
    heads = ReconstructionHeads(10, P2_VARIANT, with_commands=True, cmd_dim=10).to(device)
    for module in frozen_command_modules(pi, heads):
        module.requires_grad_(False)
    world = WorldModel(29, layout.dim, hidden=(32, 32), object_state=True, joint_contact_modes=joint16,
                       use_prev_action=joint16, structured=joint16,
                       **tri_world_kwargs(P2_VARIANT, kin)).to(device).requires_grad_(False)
    torch.nn.init.normal_(world.dynamics_head.weight, std=.02)
    if joint16:
        args.wm_lag_mode = "layer2_structural"
        torch.nn.init.normal_(world.wrist_head[-1].weight, std=.02)

    p = torch.zeros(n, 3, device=device)
    R = torch.eye(3, device=device).expand(n, -1, -1)
    q = p.new_tensor(robot.default_joint_pos_list())
    scene = p.new_zeros(n, 10)
    scene[:, 0], scene[:, 1:4] = 1., .15
    motion = SimpleNamespace(object_state=True, root_R=R, scene=lambda f: scene[f])
    mdp = MDP(kin, motion, q, layout.dim)
    mdp.obs_noise.zero_()
    cuda = torch.device(device).type == "cuda"
    # Keep the production compiler on CUDA. Only override the backend on CPU.
    compiler = contextlib.nullcontext() if cuda else patch.object(
        torch, "compile", partial(torch.compile, backend="aot_eager"))
    with compiler:
        tri = TriLatentUpdates(pi, world, heads, None, mdp, motion, None, args,
                               teacher=teacher, command_scale=p.new_ones(29), xi_layout=layout)
    assert len({tri._causal_alternating_step.__code__, tri._causal_alternating_step_stage2_bptt.__code__,
                tri._causal_alternating_step_stage3.__code__}) == 3

    # Replay inputs at t=0 must be gradient-free. Artificial leaf gradients can force a different
    # compiler specialization and hide the bug. Only later states and histories carry BPTT gradients.
    S0 = (p, R, p, p, q.expand(n, -1), p.new_zeros(n, 29), p + p.new_tensor([.35, 0., .1]), R, p, p)
    xi, frame = p.new_zeros(n, layout.dim), torch.arange(n, device=device)
    if joint16:
        lag = layout.slices["action_lag"]
        xi[:, lag] = (p.new_tensor([0., 1., 2., 4.])[:, None] - layout.center[lag]) / layout.scale[lag]
    hist0 = torch.randn(n, 10, BODY_WITH_ROOT, device=device)
    goal = torch.randn(n, 881, device=device)
    goal[:, 730] = 1.
    priv0 = pi.privileged(mdp.with_box_features(hist0[:, -1], S0, frame), goal)
    z0 = pi.encode_depth(torch.rand(n, 1, 18, 32, device=device))
    cmd0 = p.new_tensor([.3, -.1, .2, 0., 0., 1., 0., .76, .05, .08]).repeat(n, 1)
    a_prev0, alpha = p.new_zeros(n, 29), init_depth_gate(cmd0)
    assert not any(x.requires_grad for x in (*S0, z0, hist0, priv0, cmd0, a_prev0, xi, scene, alpha))
    # All-student selection masks teacher-branch depth dropout in both Eager and Inductor.
    student = torch.ones(n, dtype=torch.bool, device=device)
    valid = student.expand(horizon, -1)

    encoder = [*pi.cmd_encoder.parameters(), *pi.cmd_ln.parameters()]
    relative, auxiliary = list(pi.hat_rel.parameters()), list(heads.cmd_aux_head.parameters())
    assert (len(encoder), len(relative), len(auxiliary)) == (8, 4, 4)
    command = encoder + relative
    opt_cmd = torch.optim.AdamW(command_parameters(pi, heads), lr=3e-4, weight_decay=0.)
    # Simulate a prior fit_cmd update so AdamW has state and the zero-initialized hat_rel output
    # weights can transmit gradients to the first layer.
    latent = pi.encode_cmd(hist0, z0, cmd0)
    (run_mlp(heads.cmd_aux_head, latent).square().mean()
     + pi.student_relative_root(hist0, latent.detach()).square().mean()).backward()
    opt_cmd.step()
    opt_cmd.zero_grad(set_to_none=True)

    def steps():
        return [int(opt_cmd.state[param]["step"]) for param in command + auxiliary]

    def rollout(step_fn, *, with_oracle=True):
        state, depth, hist, priv, previous = S0, z0, hist0, priv0, a_prev0
        actions, targets = [], []
        for t in range(horizon):
            state, previous, depth, contact, oracle = step_fn(
                state, depth, hist, priv, cmd0, previous, xi, scene, student, alpha, with_oracle=with_oracle,
            )
            actions.append(previous)
            if with_oracle:
                assert not oracle.requires_grad
                targets.append(oracle)
            if t + 1 < horizon:
                hist, priv = tri._alternating_observation(state, hist, previous, xi, frame, goal)
                assert hist.requires_grad == torch.is_grad_enabled()
        if with_oracle:
            dagger = imagined_dagger(torch.stack(actions), torch.stack(targets), valid,
                                     torch.zeros_like(valid), student, initial_in_domain=student)
            if joint16:
                marginal, wrist = contact
                assert marginal.shape == wrist.shape == (n, 4) and wrist.requires_grad
                torch.testing.assert_close(marginal[:, 2:], wrist[:, [2, 1]] + wrist[:, 3:])
                contact = wrist[:, 3]
            return state[5].square().mean() + contact.mean() + args.stage3_dagger_weight * dagger

    before = steps()
    with torch.no_grad():
        set_command_bptt_grad(False)
        rollout(tri.alternating_step, with_oracle=False)
    set_command_bptt_grad(False)
    rollout(tri.alternating_step).backward()
    assert all(param.grad is None for param in command + auxiliary)
    assert any(param.grad is not None for param in pi.actor.parameters())
    opt_cmd.step()
    assert steps() == before

    pi.zero_grad(set_to_none=True)
    set_command_bptt_grad(False, keep_encoder_grad=True)
    rollout(tri.alternating_step_stage2_bptt).backward()
    for param in encoder:
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.norm() > 0
    assert all(param.grad is None for param in relative + auxiliary)

    # Compare both passes before changing any parameter or optimizer state.
    set_command_bptt_grad(True)
    compared = {name: param for name, param in pi.named_parameters()
                if name.startswith(("cmd_encoder.", "cmd_ln.", "hat_rel.", "actor."))}
    assert set(compared.values()) == set(command) | set(pi.actor.parameters())
    pi.zero_grad(set_to_none=True)
    rollout(tri._causal_alternating_step).backward()
    eager = {name: param.grad.detach().clone() for name, param in compared.items()}
    pi.zero_grad(set_to_none=True)
    rollout(tri.alternating_step_stage3).backward()
    min_cos, max_err = (.995, 1e-2) if cuda and networks.AMP_DTYPE == torch.bfloat16 else (.999, 1e-4)
    cosines, errors = [], []
    for name, param in compared.items():
        grad, ref = param.grad, eager[name]
        assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0, name
        cosine = torch.nn.functional.cosine_similarity(grad.flatten(), ref.flatten(), dim=0, eps=1e-30)
        error = (grad - ref).abs().max()
        assert cosine > min_cos and error < max_err, (name, cosine, error)
        cosines.append(cosine)
        errors.append(error)
    assert all(param.grad is None for param in auxiliary)
    for module in (world, teacher, *frozen_command_modules(pi, heads)):
        assert all(param.grad is None for param in module.parameters())
    weights = [param.detach().clone() for param in command]
    opt_cmd.step()
    assert steps() == [step + 1 for step in before[:12]] + before[12:]
    assert all((param.detach() - old).abs().max() > 0 for param, old in zip(command, weights))
    print(f"OK: P2 Stage 1.5/2/2 BPTT/3 compiled gradients, AdamW steps and DAgger depth guard "
          f"({len(compared)} tensors vs Eager, min cosine={torch.stack(cosines).min():.7f}, "
          f"max abs error={torch.stack(errors).max():.3g})")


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

    scope, fit_cmd = stage3_update_fixture(device, pi, teacher, heads, body, depth_img, cmd10, scene)
    check_stage3_optimizer_steps(scope, fit_cmd)
    print("OK: 10D policy, 18D active-table mirror & loss, posture reward, dual gate and separate Stage 3 optimizers")


def check_stage3_optimizer_steps(scope, fit_cmd):
    pi, heads, device = scope["pi"], scope["decoders"], scope["dev"]
    opt_cmd, cmd_rl = scope["opt_cmd"], scope["opt_cmd_rl"]
    cuda = torch.device(device).type == "cuda"
    if cuda:
        with torch.cuda.device(device):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    fit_cmd()
                    scope["actor_update"]()
            torch.cuda.current_stream().wait_stream(side)
            g_cmd, g_actor = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_cmd):
                fit_cmd()
            with torch.cuda.graph(g_actor):
                metrics, _ = scope["actor_update"]()
            # Both captured steps must read the current device LR, including a zero-LR replay.
            shared = pi.cmd_ln.bias
            before = shared.detach().clone()
            opt_cmd.param_groups[0]["lr"].zero_()
            cmd_rl.param_groups[0]["lr"].zero_()
            g_cmd.replay()
            torch.testing.assert_close(shared, before, rtol=0, atol=0)
            g_actor.replay()
            torch.testing.assert_close(shared, before, rtol=0, atol=0)
    else:
        fit_cmd()
        metrics, _ = scope["actor_update"]()
    assert float(metrics[5]) > 0.01 and int(scope["NONFINITE"]) == 0
    steps = 4 if cuda else 1
    assert len(opt_cmd.state) == 16 and len(cmd_rl.state) == 12
    assert all(opt_cmd.state[p]["step"] == steps for p in scope["cmd_params"])
    assert all(cmd_rl.state[p]["step"] == steps for p in scope["cmd_bptt_params"])
    assert all(p not in cmd_rl.state for p in heads.cmd_aux_head.parameters())


def stage3_update_fixture(device, pi, teacher, heads, body, depth_img, cmd10, scene):
    heads.zero_grad(set_to_none=True)
    cmd_params = command_parameters(pi, heads)
    encoder = (*pi.cmd_encoder.parameters(), *pi.cmd_ln.parameters())
    bptt = (*encoder, *pi.hat_rel.parameters())
    cuda = torch.device(device).type == "cuda"

    def adam(params):
        return torch.optim.AdamW(params, lr=body.new_tensor(2e-5), weight_decay=0., fused=True, capturable=cuda)

    opt_cmd, opt_cmd_rl, opt_pi = adam(cmd_params), adam(bptt), adam(pi.actor.parameters())
    wm_lin = torch.nn.Linear(1, 1).to(device)
    critic10 = Critic(1, conditional=True, student_in_dim=11).to(device)
    f = torch.zeros(2, device=device, dtype=torch.long)
    start = dict(s=torch.ones(2, 1, device=device), xi=torch.zeros(2, 1, device=device), f=f, ep_step=f,
                 cmd=cmd10[:2], cmd_state=f[:, None].expand(2, 4), a_prev=torch.zeros(2, 29, device=device),
                 depth=depth_img[:2])
    history = dict(body=body[:2, :, :BODY].clone(), relative=body[:2, :, BODY:].clone())
    replay = SimpleNamespace(start_indices=lambda batch, hist: (f, torch.arange(batch, device=device)),
                             _row=lambda age: age, starts_at=lambda *_: (start, history),
                             data=dict(depth_gate=torch.ones(1, 2, device=device),
                                       in_teacher_domain=torch.ones(1, 2, device=device, dtype=torch.bool)))
    motion_stub = SimpleNamespace(clip_id=f, clip_end=torch.full_like(f, 10),
                                  goal=lambda frames, _: torch.zeros(len(frames), 881, device=device),
                                  scene=lambda f_: scene[:len(f_)].clone(),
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

    def wrong_stage(*args, **kwargs):
        raise AssertionError("Stage 3 DAgger selected a Stage 2 entry")

    tri_stub = SimpleNamespace(
        teacher=teacher, alternating_step=wrong_stage, alternating_step_stage2_bptt=wrong_stage,
        alternating_step_stage3=alt_step,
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
        opt_cmd_rl=opt_cmd_rl, cmd_bptt_params=bptt, cmd_stage2_bptt_params=encoder,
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
    # Run the real supervised update with a fixed two-row replay batch, including mirroring.
    flat = body.new_zeros(2, 84)
    flat[:, 3] = flat[:, -10] = 1.
    batch = dict(s=flat, f=f, body=body[:2], depth=depth_img[:2], cmd=cmd10[:2], ep_step=f + 1,
                 contact0=cmd10[:2, 3:7].bool(), visible=f == 0, mirror_depth=depth_img[:2], mirror_visible=f == 0)
    replay.sample_commands = lambda *_, **kw: {key: value.clone() for key, value in batch.items()}
    tri = TriLatentUpdates.__new__(TriLatentUpdates)
    tri.policy, tri.teacher, tri.decoders, tri.motion = pi, teacher, heads, motion_stub
    tri.args = SimpleNamespace(wm_batch=2, hist=10, goal_frames=10, cmd_action_weight=8.)
    tri.mirror = Mirror(task_robot("g1", "box_carry"), {}, device)
    tri.command_supervision = tri._command_supervision
    tri.command_scale = body.new_ones(pi.latent_dims[-1])
    tri.command_metrics, tri.command_nonfinite = body.new_zeros(len(COMMAND_METRICS)), f.new_zeros(())
    return t_scope, partial(tri.fit_cmd, replay, opt_cmd, cmd_params)


def check_p2_command_resume(scope):
    pi, cmd_rl = scope["pi"], scope["opt_cmd_rl"]
    encoder, bptt = scope["cmd_stage2_bptt_params"], scope["cmd_bptt_params"]
    lr = cmd_rl.param_groups[0]["lr"]
    opts = {key: scope[key] for key in ("opt_pi", "opt_wm", "opt_v", "opt_cmd")}
    load = load_entrypoint_functions(
        "train", ("load_opt_states",), torch=torch, MODEL_B_ALTERNATING=True, ALTERNATING=True, TRI=False,
        WITH_COMMANDS=True, gate=scope["gate"], specialization_params=[], pi=pi, opt_cmd_rl=cmd_rl,
        optimizers=[*opts.values(), cmd_rl], adam_state_with_added_params=adam_state_with_added_params,
        expand_rel_root_rows=expand_rel_root_rows, **opts,
    )["load_opt_states"]
    saved = {key: opt.state_dict() for key, opt in opts.items()}

    def migrate(old, populated):
        load(dict(saved, opt_cmd_rl=old))
        group = cmd_rl.param_groups[0]
        assert group["lr"] is lr and len(group["params"]) == 12
        assert len(old["param_groups"][0]["params"]) == 8
        assert set(cmd_rl.state) == (set(encoder) if populated else set())
        if populated:
            for i, p in enumerate(encoder):
                torch.testing.assert_close(cmd_rl.state[p]["exp_avg"], torch.full_like(p, (i + 1) * .1))
        lr.fill_(2e-5)
        for p in bptt:
            p.grad = torch.ones_like(p)
        cmd_rl.step()
        assert all(cmd_rl.state[p]["step"] == (2 if populated else 1) for p in encoder)
        assert all(cmd_rl.state[p]["step"] == 1 for p in pi.hat_rel.parameters())

    legacy = torch.optim.AdamW(encoder, lr=lr.clone(), fused=True, capturable=lr.is_cuda)
    migrate(legacy.state_dict(), False)
    for i, p in enumerate(encoder):
        p.grad = torch.full_like(p, i + 1.)
    legacy.step()
    migrate(legacy.state_dict(), True)

    # Earlier relative-root projections predicted only the current frame.
    packed = cmd_rl.state_dict()
    for i in (-2, -1):
        moments = packed["state"][packed["param_groups"][0]["params"][i]]
        for key in ("exp_avg", "exp_avg_sq"):
            moments[key] = moments[key][-6:].clone()
    load(dict(saved, opt_cmd_rl=packed))
    for p in pi.hat_rel[-1].parameters():
        for key in ("exp_avg", "exp_avg_sq"):
            value = cmd_rl.state[p][key]
            assert value.shape == p.shape and not value[:-6].any() and value[-6:].all()

    path = Path(__file__).resolve().parents[1] / "logs/model_b_alternating_10d_fix_2h_s0_20261218/last.pt"
    if path.is_file():
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        assert ck["iteration"] == 7071 and ck["gate"]["stage"] == 3 and not ck["opt_cmd_rl"]["state"]
        saved["opt_cmd"] = ck["opt_cmd"]
        migrate(ck["opt_cmd_rl"], False)
        assert len(opts["opt_cmd"].state) == 16
        print("OK: iteration 7071 checkpoint retained 16 supervised states and migrated empty 8 -> 12 BPTT parameters")
    else:
        print("SKIP: local iteration 7071 checkpoint unavailable")


def check_p2_stage3_lr_and_momentum_isolation(device):
    gate = GateController(stage=3, entered=4100, stage3_lr_min=3e-6, stage3_decay_iters=3000)
    for start in (4100, 7071):
        if start != gate.entered:
            gate.stage3_decay_start = start
        restored = GateController(**gate.state_dict())
        assert restored == gate
        for offset, expected in ((-1, 2e-5), (0, 2e-5), (1500, 1.15e-5), (3000, 3e-6), (4000, 3e-6)):
            rates = restored.learning_rates(start + offset, 12000, 8e-5)
            assert all(math.isclose(rate, expected) for rate in rates)
        for offset, factor in ((0, .02), (1, .04), (49, 1.), (1500, 1.), (3000, 1.)):
            rate, _ = restored.learning_rates(start + offset, 12000, 8e-5)
            assert math.isclose(restored.stage3_cmd_bptt_lr(start + offset, rate), rate * factor)
    assert replace(gate, stage3_decay_iters=0).learning_rates(12000, 12000, 8e-5) == (2e-5, 2e-5)
    assert replace(gate, stage=2).stage3_cmd_bptt_lr(7071, 2e-5) == 0.

    pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10).to(device)
    teacher = TriLatentPolicy(10, P2_VARIANT).to(device).eval().requires_grad_(False)
    heads = ReconstructionHeads(10, P2_VARIANT, with_commands=True, cmd_dim=10).to(device)
    for module in frozen_command_modules(pi, heads):
        module.requires_grad_(False)
    body = torch.randn(2, 10, BODY_WITH_ROOT, device=device)
    cmd = body.new_tensor([.2, 0., 0., 0., 0., 1., 0., .75, 0., .04]).repeat(2, 1)
    scene = body.new_tensor([1., .15, .2, .18, 1., 0., .5, 2., 0., .5]).repeat(2, 1)
    scope, fit_cmd = stage3_update_fixture(device, pi, teacher, heads, body,
                                          torch.rand(2, 1, 18, 32, device=device), cmd, scene)
    scope["args"].pi_clip_value = 0.
    opt_cmd, cmd_rl, opt_pi = scope["opt_cmd"], scope["opt_cmd_rl"], scope["opt_pi"]
    shared, actor = pi.cmd_ln.bias, pi.actor[-1].bias
    # Control the two gradient directions at the leaves while exercising both real update functions.
    actor_grad, cmd_grad = torch.zeros_like(actor), torch.zeros_like(shared)
    actor_grad[0] = 100.
    with contextlib.ExitStack() as hooks:
        for p in (*scope["actor_params"], *scope["cmd_params"]):
            grad = actor_grad if p is actor else cmd_grad if p is shared else torch.zeros_like(p)
            hooks.enter_context(p.register_hook(lambda _, grad=grad: grad.clone()))
        for step in (1, 2):
            cmd_grad[0] = .5
            fit_cmd()
            assert opt_cmd.state[shared]["exp_avg"][0] > 0
            cmd_grad[0] = -.5
            with patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host read")):
                metrics, _ = scope["actor_update"]()
            assert metrics[2] == 100. and shared.grad[0] == -.5
            assert opt_cmd.state[shared]["step"] == cmd_rl.state[shared]["step"] == step
            expected = .5 * (1 - .9 ** step)
            torch.testing.assert_close(opt_cmd.state[shared]["exp_avg"][0], shared.new_tensor(expected))
            torch.testing.assert_close(cmd_rl.state[shared]["exp_avg"][0], shared.new_tensor(-expected))
        for bad in (actor_grad, cmd_grad):
            original = bad[0].clone()
            bad[0] = float("inf")
            saved = [(p, p.detach().clone(), {k: v.clone() for k, v in opt.state[p].items()})
                     for opt, p in ((opt_pi, actor), (cmd_rl, shared))]
            with patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host read")):
                scope["actor_update"]()
            for opt, (p, value, moments) in zip((opt_pi, cmd_rl), saved):
                assert not p.grad.any()
                torch.testing.assert_close(p, value, rtol=0, atol=0)
                torch.testing.assert_close(opt.state[p], moments, rtol=0, atol=0)
            bad[0] = original
        assert scope["NONFINITE"] == 2
    check_p2_command_resume(scope)
    if torch.device(device).type == "cuda":
        # Also exercise both captures when this regression is run on its own.
        scope, fit_cmd = stage3_update_fixture(device, pi, teacher, heads, body,
                                              torch.rand(2, 1, 18, 32, device=device), cmd, scene)
        check_stage3_optimizer_steps(scope, fit_cmd)
    print("OK: Stage 3 cosine, 50-step BPTT warmup, opposite moments, independent clipping and joint nonfinite skip")


@torch.no_grad()
def check_phase1_teacher(device, source=None, *, deploy_layout=None):
    robot = task_robot("g1", "box_carry")
    kin = Kinematics(robot, device)
    real = source is not None
    cfg = source["args"] if real else dict(task="box_carry", tri_variant=P2_VARIANT, student_mode=None,
                                             hist=10, wm_hidden="64,64", wm_structured=True)
    n = 16
    v = torch.zeros(n, 3, device=device)
    root = v + v.new_tensor([0., 0., .8])
    rot = torch.eye(3, device=device).expand(n, -1, -1)
    q = v.new_tensor(robot.default_joint_pos_list()).expand(n, -1)
    state = root, rot, v, v, q, torch.randn_like(q), root + v.new_tensor([.3, 0., 0.]), rot, v, v
    scene = v.new_zeros(n, 10)
    scene[:, 0] = torch.arange(n, device=device) % 2
    scene[:, 1:4] = .15
    motion = SimpleNamespace(object_state=True, root_p=root, root_R=rot, q=q, scene=lambda f: scene[f],
                             body_p=kin.forward(*state[:6])[0])
    mdp = MDP(kin, motion, q[0], 33, robot.sensing)
    critic_input = load_entrypoint_functions("train", ("_critic_input",), torch=torch, mdp=mdp)["_critic_input"]
    frames = torch.arange(n, device=device)
    goal = torch.randn(n, GOAL_DIM, device=device)
    goal[:, 730] = scene[:, 0]
    xi = v.new_empty(n, 33).uniform_(-1., 1.)
    x = critic_input(state, frames, xi, goal)

    def models(dim, prev):
        world = WorldModel(29, dim, use_prev_action=prev, hidden=tuple(map(int, cfg["wm_hidden"].split(","))),
                           object_state=True, structured=cfg["wm_structured"], dt=CONTROL_DT,
                           **tri_world_kwargs(P2_VARIANT, kin))
        width = x.shape[-1] - 33 + dim
        return tuple(m.to(device).eval() for m in (TriLatentPolicy(cfg["hist"], P2_VARIANT),
                     ReconstructionHeads(cfg["hist"], P2_VARIANT), world, Critic(width), Critic(width)))

    old = models(33, False)
    pi, heads, wm, critic, failure = old
    keys = ("pi", "decoders", "wm", "critic", "fail_head")
    if source is None:
        for norm in (wm.in_norm, wm.box_in_norm, critic.norm, failure.norm):
            norm.mean.uniform_(-.2, .2)
            norm.var.uniform_(.5, 1.5)
            norm.count.fill_(123)
        wm.dynamics_head.weight.normal_(std=.02)
        wm.wrist_head[-1].weight.normal_(std=.02)
        source = dict(args=cfg, xi_slices={k: [sl.start, sl.stop] for k, sl in XiLayout(robot, device).slices.items()})
        source.update({k: m.state_dict() for k, m in zip(keys, old)})
    else:
        for key, module in zip(keys, old):
            module.load_state_dict(source[key])
    slices = checkpoint_xi_slices(source)
    same = models(33, False)
    load_warm_start_teacher(source, *same, slices, slices)
    for src, dst in zip(old, same):
        torch.testing.assert_close(dst.state_dict(), src.state_dict(), atol=0, rtol=0)
    del same

    # Insert a field before com so appending zeros alone cannot pass.
    expanded = dict(friction=slice(0, 1), joint_offset=slice(1, 30), com_mass=slice(30, 31),
                    com=slice(31, 34), link_mass=slice(34, 63), box_mass=slice(63, 64), action_lag=slice(64, 65))
    if deploy_layout is not None:
        expanded = deploy_layout.slices
    dim = max(sl.stop for sl in expanded.values())
    xi_new = v.new_zeros(n, dim)
    for key, sl in slices.items():
        xi_new[:, expanded[key]] = xi[:, sl]
    x_new = critic_input(state, frames, xi_new, goal)
    new = models(dim, True)
    load_warm_start_teacher(source, *new, slices, expanded)
    pi2, heads2, wm2, critic2, failure2 = new
    torch.testing.assert_close(heads2.state_dict(), heads.state_dict(), atol=0, rtol=0)
    for before, after, norm, norm2, start in (
            (wm, wm2, wm.in_norm, wm2.in_norm, wm2.robot_in_dim - dim),
            (critic, critic2, critic.norm, critic2.norm, critic2.in_dim - GOAL_DIM - BOX_FEATURE_DIM - dim),
            (failure, failure2, failure.norm, failure2.norm, failure2.in_dim - GOAL_DIM - BOX_FEATURE_DIM - dim)):
        added = [start + col for name, sl in expanded.items() if name not in slices for col in range(sl.start, sl.stop)]
        if before is wm:
            added.extend(range(start - 29, start))
        assert not after.net[0].weight[:, added].any()
        assert not norm2.mean[added].any() and norm2.var[added].eq(1).all()
        assert norm2.count == norm.count
        keep = [i for i in range(after.net[0].in_features) if i not in added]
        assert torch.equal(after.net[0].weight[:, keep], before.net[0].weight)
        assert torch.equal(norm2.mean[keep[:norm.mean.numel()]], norm.mean)
        assert torch.equal(norm2.var[keep[:norm.var.numel()]], norm.var)

    body = torch.randn(n, cfg["hist"], BODY_WITH_ROOT, device=device)
    image = torch.rand(n, 1, 18, 32, device=device)
    priv = pi.privileged(torch.randn(n, 124, device=device), goal)
    if not real:
        def dual(width):
            return Critic(width, conditional=True, student_in_dim=width + 10, student_cmd_dim=10).to(device)

        first, second = dual(critic.in_dim), dual(critic2.in_dim)
        load_warm_start_teacher(source, pi, heads, wm, first, failure, slices, slices)
        assert torch.equal(first.student_net[0].weight[:, :-10], critic.net[0].weight)
        first.student_net[0].weight.normal_(std=.01)
        first.student_norm.mean.uniform_(-.1, .1)
        first.student_cmd_norm.count.fill_(42)
        load_warm_start_teacher(dict(source, critic=first.state_dict()), pi2, heads2, wm2, second, failure2, slices, expanded)
        assert torch.equal(first.student_net[0].weight[:, -10:], second.student_net[0].weight[:, -10:])
        torch.testing.assert_close(first.student_cmd_norm.state_dict(), second.student_cmd_norm.state_dict(), rtol=0, atol=0)
        cmd = v.new_empty(n, 10).normal_()
        before = first.double()(None, student_x=torch.cat((x, cmd), -1).double())
        after = second.double()(None, student_x=torch.cat((x_new, cmd), -1).double())
        assert (before - after).abs().max() < 1e-10

    a, prev = torch.randn_like(q), torch.randn_like(q)

    def compare(label, *, limit=None, relative=False, bf16=False):
        def error(reference, actual):
            if bf16:
                assert torch.isfinite(reference).all() and torch.isfinite(actual).all()
                torch.testing.assert_close(actual, reference, rtol=5e-2, atol=.5)
            diff = (reference - actual).abs()
            if relative:
                diff = diff / reference.abs().clamp_min(1.)
            return diff.max()

        s1, logits = wm.step_carry(state, a, prev, xi, scene)
        s2, logits2 = wm2.step_carry(state, a, prev, xi_new, scene)
        diffs = [error(u, w) for u, w in zip((*s1, logits), (*s2, logits2), strict=True)]
        measured = dict(world=torch.stack(diffs).max().item(),
                        critic=error(critic(x), critic2(x_new)).item(),
                        failure=error(failure(x), failure2(x_new)).item(),
                        policy=error(pi(body, image, priv), pi2(body, image, priv)).item())
        if not bf16:
            assert all(e < limit for e in measured.values()), measured
        print(f"OK: P2 teacher {source.get('iteration', 'synthetic')} 33 -> {dim} + previous action, {label} {measured}")

    if real:
        compare("FP32 relative errors, random goals", limit=1e-4, relative=True)
    else:
        compare("FP32 random goals", limit=1e-6)
    if real and cfg.get("amp") == "bf16":
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(networks, "AMP_DTYPE", torch.bfloat16))
            if torch.device(device).type == "cpu":
                # run_mlp hardcodes CUDA autocast. Apply the checkpoint's BF16 MLP
                # precision on CPU, keeping state integration and normalization FP32.
                def cpu_mlp(net, inputs):
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        return net(inputs).float()

                stack.enter_context(patch.object(networks, "run_mlp", cpu_mlp))
                stack.enter_context(patch("blinkmimic.tri_latent.run_mlp", cpu_mlp))
            compare("BF16 autocast, random goals", bf16=True)

    # Wider GEMMs can regroup FP32 sums. Check mathematical equivalence for arbitrary
    # nonzero suffixes in double precision, independently of the exact column assertions above.
    for module in (wm, wm2, critic, critic2, failure, failure2):
        module.double()
    kin.axes, kin.off_p, kin.off_R = kin.axes.double(), kin.off_p.double(), kin.off_R.double()
    state = tuple(t.double() for t in state)
    a, prev, xi, xi_new, scene = (t.double() for t in (a, prev, xi, xi_new, scene))
    x, x_new = x.double(), x_new.double()
    compare("FP64 dynamics/values, random goals", limit=1e-10)


def preset_flags(root, tmp):
    # Allow the checkpoint metadata reader only. Echo the final argv without importing train.py.
    wrapper = Path(tmp) / "argv.sh"
    wrapper.write_text('if [[ "$1" == -c ]]; then exec "$TEST_PYTHON" "$@"; fi\nprintf "%s\\n" "$@"\n')

    def flags(*args):
        output = subprocess.check_output(["bash", "scripts/train.sh", tmp, *args], cwd=root, text=True,
                                         env=dict(os.environ, PYTHON=f"bash {wrapper}", TEST_PYTHON=sys.executable))
        argv = output.splitlines()
        return {arg.split("=")[0][2:]: arg.split("=", 1)[1] if "=" in arg else argv[i + 1]
                for i, arg in enumerate(argv) if arg.startswith("--") and i + 1 < len(argv)}

    return flags


def check_phase1_speed_and_warm_start(device):
    ready = dict(a_drop=0., real_vs_imag_gap=0., b_survival_50=.9, imag_survival_b=.9,
                 physical_success=.9, physical_survival=.95)
    gate = GateController(stage=2, entered=37, rung_steps=300, gate_interval=300, stage2_pass_windows=1)
    for rung in range(4):
        start = gate.entered
        assert gate.rung == rung and not any(gate.due(start + i, 100) for i in range(300))
        assert gate.observe(start + 299, ready) == "hold" and gate.due(start + 300, 100)
        restored = GateController(**gate.state_dict())
        assert restored == gate
        gate = restored
        assert gate.observe(start + 300, ready) == ("rung_passed" if rung < 3 else "specialization_passed")
    assert gate.stage == 3
    legacy = GateController(stage=2, rung=3)
    assert (legacy.rung_steps, legacy.gate_interval, legacy.stage2_pass_windows) == (500, 100, 2)
    assert legacy.due(100, 100) and legacy.observe(100, ready) == "hold" and legacy.passed_windows == 0
    assert legacy.observe(500, ready) == "hold" and legacy.passed_windows == 1
    assert GateController(**legacy.state_dict()).observe(1000, ready) == "specialization_passed"

    root = Path(__file__).resolve().parents[1]
    check_phase1_teacher(device)
    path = root / "logs/direct_body_p2_2h_s0/last.pt"
    if path.is_file():
        check_phase1_teacher(device, torch.load(path, map_location="cpu", weights_only=True, mmap=True))

    with tempfile.TemporaryDirectory() as tmp:
        flags = preset_flags(root, tmp)
        for preset, expected in (
                ("direct_body_p2_fast", dict(pi_lr_mult="3.0", iterations="8000")),
                ("alternating_p2_fast", dict(rung_steps="300", gate_interval="300", stage2_pass_windows="1",
                                             stage3_decay_iters="2500", iterations="8500"))):
            expected.update(utd="0.8", render_reset_subset="on")
            expanded = flags("--preset", preset)
            assert expected.items() <= expanded.items()
            expected["dr_profile"] = "deploy_v1"
            student = expanded.get("student_mode", "off")
            args = dict(task="box_carry", policy_mode="tri_latent", tri_variant=P2_VARIANT,
                        student_mode=student, cmd_dim=10, **expected)
            saved = Path(tmp) / "resume.pt"
            torch.save(dict(args=args), saved)
            resumed = flags("--resume", str(saved))
            assert expected.items() <= resumed.items() and "teacher_ckpt" not in resumed
    print("OK: Phase 1 Stage 2 windows, fast teacher/student presets and resume")


def check_phase2_zero_stand(device):
    robot = task_robot("g1", "box_carry")
    kin = Kinematics(robot, device)
    assert stage_index(STAGES[4]) == stage_index(ZERO_STAND_STAGE) == 4
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "manifest.csv").write_text("stage,split\n05_stand_up,train\n05_zero_stand,train\n")
        try:
            task_motion("box_carry", tmp, robot, kin, device)
        except ValueError as exc:
            assert str(exc) == "manifest cannot mix 05_stand_up and 05_zero_stand"
        else:
            raise AssertionError("mixed fifth stage accepted")

    # Check the same physical defaults for both fifth-slot labels, including
    # an out-of-order subset with a loaded and an empty-hand rollout.
    clips = torch.arange(2, device=device)
    v = torch.zeros(2, 3, device=device)
    pos = v + v.new_tensor([0., 0., .78])
    R = torch.eye(3, device=device).expand(2, -1, -1)
    q = v.new_zeros(2, 29)
    state = pos, R, v, v, q, q, pos, R, v, v
    fallen = (v, *state[1:])
    for label in (STAGES[4], ZERO_STAND_STAGE):
        zero = label == ZERO_STAND_STAGE
        scenes = v.new_zeros(2, 10)
        scenes[:, 6::3] = -5.
        if zero:
            scenes[1, :4] = v.new_tensor([1., .15, .15, .15])
        motion = SimpleNamespace(stages=[label] * 2, stage_names=(*STAGES[:4], label), scenes=scenes,
                                 clip_end=clips + 2, clip_len=clips + 3, recovery_complete=clips < 0,
                                 is_recovery_stage=torch.full_like(clips, not zero, dtype=torch.bool))
        task = CarryStudentTask(SimpleNamespace(kin=kin, motion=motion, cfg=RewardCfg()), robot.joint_names)
        assert stratified_gate_clips(motion.stages, [1, 0], 2) == [1, 0]
        stats = CarryStageStats(motion, 2, device)
        stats.totals[:, 1] = 1
        stats.totals[:, 3] = v.new_tensor([4., 81.])
        summary = stats.summary(clip_ids=clips.flip(0))[label]
        assert ("box_rmse" in summary) == zero
        if zero:
            assert summary["box_steps"] == 1 and summary["box_rmse"]["position_m"] == 2.
        cmd = v.new_zeros(2, 10)
        cmd[:, 3] = 1.
        if zero:
            cmd[1, 3], cmd[1, 5] = 0., 1.
        contacts = torch.ones(2, 4, device=device, dtype=torch.bool)
        physical = CarryPhysicalStats(task, clips, audit_safety=True)
        assert (task.failure(fallen, scenes, cmd[:, 3:7].argmax(-1), task.recovery_clips) == zero).all()
        physical.add(fallen, contacts, cmd, clips)
        assert (physical.failed == zero).all()
        assert label in physical.safety_summary()["per_stage"] and not physical._valid_tables.any()
    physical = CarryPhysicalStats(task, clips)
    assert task.physical_success(state, scenes, contacts, task.stages, clips < 0, clips < 0).all()
    contacts[:, 2] = False
    assert task.physical_success(state, scenes, contacts, task.stages, clips < 0, clips < 0).tolist() == [True, False]
    physical.add(state, contacts, cmd, clips)
    contacts[:, 2] = True
    physical.add(state, contacts, cmd, clips + 1)
    assert physical.completed_legacy_strict.tolist() == [True, False]
    assert physical.completed.tolist() == [True, False]

    # The new term is strictly nonpositive and releases the feet on impact.
    terms = dict(body_style=v[:, 0], track=v[:, 0], box_track=v[:, 0], action_rate=v[:, 0], joint_limit=v[:, 0],
                 body_p=v.new_zeros(2, len(kin.tracked_idx), 3), body_v=v.new_zeros(2, len(kin.tracked_idx), 3))

    def check_reward(s=state, command=cmd, *, penalize=False, blend=.15):
        args = s, scenes, command, contacts.float(), terms, .25, blend
        original = task.reward(*args)
        assert torch.equal(original, task.reward(*args, zero_cmd_stab_weight=0.))
        actual = task.reward(*args, zero_cmd_stab_weight=.15)
        if penalize:
            assert (actual < original).all()
        else:
            assert torch.equal(actual, original)

    check_reward()
    terms["body_v"][:, task.feet, 0] = .2
    check_reward(penalize=True)
    terms["body_v"].zero_()
    check_reward((*state[:5], q + .5, *state[6:]), penalize=True)
    contacts[:, 0] = False
    check_reward(penalize=True)
    check_reward(blend=None)
    check_reward((pos, R, v + v.new_tensor([.40, 0., 0.]), *state[3:]))
    check_reward((pos, so3_exp(v + v.new_tensor([0., .6, 0.])), *state[2:]))
    for channel in (0, 2):
        moving = cmd.clone()
        moving[:, channel] = .2
        check_reward(command=moving)
    other = cmd.clone()
    other[:, 3:7] = torch.eye(4, device=device)[[1, 3]]
    check_reward(command=other)
    print("OK: zero-command penalty, impact release, recovery exemption, sustained grip and fifth-stage metrics")

    path = DEFAULT_MOTIONS.with_name("augmented_zero_stand")
    if path.is_dir():
        motion = task_motion("box_carry", path, robot, kin, device, with_commands=True, cmd_dim=10)
        assert len(motion.names) == 1062 and motion.stage_names[-1] == ZERO_STAND_STAGE
        assert not motion.is_recovery_stage.any()
        zero = motion.clip_stage == 4
        assert zero.sum() == 32 and motion.scenes[zero, 0].sum() == 16
        ids = motion.clip_id
        mask = zero[ids]
        expected = torch.where(motion.scenes[ids[mask], 0].bool(), int(CommandMode.CARRY_MOVE), int(CommandMode.FREE_MOVE))
        assert torch.equal(motion.commands.mode_id[mask], expected)
        tail = mask & (motion.clip_end[ids] - torch.arange(len(ids), device=device) < 150)
        assert not motion.commands.smooth_vel[tail].any()
        fast = stratified_gate_clips(motion.stages, motion.clip_len.argsort().tolist(), 256)
        assert set((motion.clip_stage >= 3).nonzero().flatten().tolist()) <= set(fast)
        print("OK: 1,062 clips, 16 loaded and 16 free zero stands, all 62 final-slot clips in fast probe")


def check_sensor_buffer(device, cfg):
    reset = torch.ones(2, dtype=torch.bool, device=device)
    body = torch.ones(2, BODY_WITH_ROOT, device=device)
    depth = body.new_ones(2, 1, 18, 32)
    base = DeploySensorBuffer(task_robot("g1", "box_carry").dr, 2, body.shape[1], device)
    assert base.body_step(body, reset) is body and base.depth_step(depth, reset) is depth
    buf = DeploySensorBuffer(replace(cfg, sensor_obs_delay_prob=1., sensor_drop_prob=0., depth_hold_prob=0.),
                             2, body.shape[1], device)
    partial_reset = torch.tensor([True, False], device=device)
    with patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host read")):
        first = buf.body_step(body, reset), buf.depth_step(depth, reset)
        buf.depth_lag.fill_(2)
        second = buf.body_step(body * 2, ~reset), buf.depth_step(depth * 2, ~reset)
        third = buf.body_step(body * 3, ~reset), buf.depth_step(depth * 3, ~reset)
        fourth = buf.body_step(body * 4, ~reset), buf.depth_step(depth * 4, ~reset)
        buf.cfg = replace(cfg, sensor_drop_prob=1., depth_hold_prob=1.)
        held = buf.body_step(body * 5, partial_reset), buf.depth_step(depth * 5, partial_reset)
    for pair, b, d in ((first, 1, 1), (second, 1, 1), (third, 2, 1), (fourth, 3, 2)):
        assert torch.equal(pair[0], body * b) and torch.equal(pair[1], depth * d)
    assert held[0][0].eq(5).all() and held[0][1].eq(3).all()
    assert held[1][0].eq(5).all() and held[1][1].eq(2).all() and buf.ring[0].eq(5).all()


def deploy_actor_graph(device, robot, layout, mdp, env):
    pi = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10).to(device)
    teacher = TriLatentPolicy(10, P2_VARIANT).to(device).eval().requires_grad_(False)
    teacher.actor[-1].bias.add_(.5)  # keep the DAgger target distinct from the initial student
    heads = ReconstructionHeads(10, P2_VARIANT, with_commands=True, cmd_dim=10).to(device)
    for module in frozen_command_modules(pi, heads):
        module.requires_grad_(False)
    world = WorldModel(29, layout.dim, use_prev_action=robot.has_action_delay, hidden=(64, 64), structured=True,
                       object_state=True, **tri_world_kwargs(P2_VARIANT, mdp.kin)).to(device)
    state = env.state(slice(0, 2))
    scene, prev, xi = env.motion.scene(env.f[:2]), env.a_prev[:2], env.xi[:2]
    body = env.observe()[:2, :BODY_WITH_ROOT, None].transpose(1, 2).expand(-1, 10, -1)
    depth = torch.rand(2, 1, 18, 32, device=device)
    cmd = body.new_tensor([.2, 0., 0., 0., 0., 1., 0., .75, 0., .04]).repeat(2, 1)
    priv = teacher.privileged(env.observe()[:2], body.new_zeros(2, GOAL_DIM))

    @torch.no_grad()
    def teacher_step():
        a = teacher(body, depth, priv)
        next_state, contact = world.step_carry(state, a, prev, layout.normalize(xi), scene)
        return torch.cat((flatten_state(next_state), contact), -1)

    expected = teacher_step()
    assert expected.isfinite().all()
    if torch.device(device).type == "cuda":
        with torch.cuda.device(device):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    teacher_step()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = teacher_step()
            graph.replay()
            torch.testing.assert_close(actual, expected)

    # Exercise the real Stage 3 differentiable P2 transition and IMU observations
    # with the optimizer/graph fixture's small replay and scalar bootstrap critic.
    scope, fit = stage3_update_fixture(device, pi, teacher, heads, body, depth, cmd, scene)
    start, _ = scope["buffer"].starts_at()
    start.update(s=flatten_state(state), xi=xi, a_prev=prev)
    args = SimpleNamespace(tri_actor_input="residual", student_mode="alternating", wm_lag_mode="layer1_stopgrad")
    tri = TriLatentUpdates(pi, world, heads, None, mdp, env.motion, layout.normalize, args, teacher=teacher,
                           command_scale=xi.new_ones(29), xi_layout=layout)
    tri.alternating_step_stage3 = tri._causal_alternating_step_stage3
    tri.alternating_observation = tri._alternating_observation
    scope.update(tri=tri, wm=world, normalize_xi=layout.normalize,
                 decode_state=partial(unflatten_state, object_state=True), _critic_input=lambda s, *_: s[0][:, :1],
                 GRAPH=torch.device(device).type == "cuda")
    check_stage3_optimizer_steps(scope, fit)


def small_carry_motion(robot, kin, device):
    # One real clip per task mode is sufficient for dynamics and support checks.
    with (DEFAULT_MOTIONS / "manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with tempfile.TemporaryDirectory() as tmp:
        with (Path(tmp) / "manifest.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            for stage in STAGES[:4]:
                row = next(r for r in rows if r["stage"] == stage and r["split"] == "train")
                writer.writerow(dict(row, clip_npz=str(DEFAULT_MOTIONS / row["clip_npz"])))
        motion = task_motion("box_carry", tmp, robot, kin, device)
    return motion


def check_phase3_deploy_dr(device):
    resolve = load_entrypoint_functions("train", ("resolve_dr_profile",), DR_PROFILES=DR_PROFILES,
                                        parser=argparse.ArgumentParser())["resolve_dr_profile"]
    assert resolve(None, None) == resolve(None, {"args": {}}) == "base"
    assert resolve("deploy_v1", None) == "deploy_v1"
    for saved, other in (("deploy_v1", "base"), ("base", "deploy_v1")):
        checkpoint = {"args": {"dr_profile": saved}}
        assert resolve(None, checkpoint) == resolve(saved, checkpoint) == saved
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                resolve(other, checkpoint)
            except SystemExit as exc:
                assert exc.code == 2
            else:
                raise AssertionError("accepted a mismatched teacher/resume profile")

    base = task_robot("g1", "box_carry")
    robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
    layout, kin = XiLayout(robot, device), Kinematics(robot, device)
    assert XiLayout(base, device).dim == 33 and not base.has_action_delay and robot.has_action_delay
    assert not base.sensing.stateful and not robot.sensing.stateful
    assert layout.dim == 222 and layout.center.isfinite().all() and layout.scale.isfinite().all() and (layout.scale > 0).all()
    assert [i for sl in layout.slices.values() for i in range(sl.start, sl.stop)] == list(range(layout.dim))
    assert not any("palm_link" in name or "mid360_link" in name for name in layout.link_bodies)
    check_sensor_buffer(device, robot.dr)
    check_phase1_teacher(device, deploy_layout=layout)

    motion = small_carry_motion(robot, kin, device)
    ids = torch.arange(8, device=device)
    frames = motion.clip_start.repeat(2)
    default = torch.tensor(robot.default_joint_pos_list(), device=device)
    mdp = MDP(kin, motion, default, layout.dim, robot.sensing, xi_slices=layout.slices)
    clean = TrackingSim(make_sim(robot), 8, robot, motion, mdp, device, eval_mode=True)
    clean.reset(ids, frames)
    assert not clean.pipe.stateful and not clean.push_enabled and not clean.force_enabled and not clean.delayed_action
    for key, sl in layout.slices.items():
        if key == "solref":
            value = clean.sim.get_default_field("geom_solref")[clean.randomizer.solref_geoms[:1]]
        elif key == "box_mass":
            value = BOX_MASS
        elif key in ("joint_offset", "com", "box_com", "action_lag", "imu_tilt", "gyro_bias"):
            value = 0.
        else:
            value = 1.
        assert (clean.xi[:, sl] == value).all(), key
    simple = MDP(kin, motion, default, 33, base.sensing)
    assert torch.equal(clean.observe(), simple.obs(clean.state(), clean.a_prev, clean.xi[:, :33], frames))
    del clean

    env = TrackingSim(make_sim(robot), 8, robot, motion, mdp, device, eval_mode=True, randomize=True)
    env.reset(ids, frames)
    sim, dr = env.sim, env.randomizer
    model, nominal = sim.model, sim.get_default_field
    assert not env.pipe.stateful and env.xi.isfinite().all()
    assert len(dr.solref_geoms) == 8
    assert {sim.mj_model.body(sim.mj_model.geom_bodyid[g]).name.split("/")[-1] for g in dr.solref_geoms.tolist()} == {
        "left_ankle_roll_link", "right_ankle_roll_link"}
    xi = env.xi
    get = lambda name: layout.get(xi, name)
    for key, bounds in (
            ("friction", (.25, 1.35)), ("joint_offset", (-.02, .02)), ("com_mass", (.85, 1.20)),
            ("link_mass", (.85, 1.15)), ("kp", (.85, 1.15)), ("kd", (.80, 1.25)),
            ("armature", (.90, 1.15)), ("damping", (.75, 1.35)), ("effort_scale", (.80, 1.00)),
            ("box_mass", (.8, 4.5)), ("box_friction", (.45, 1.35)), ("table_friction", (.40, 1.20)),
            ("box_com", (-.15, .15)), ("action_lag", (0, 4)), ("imu_tilt", (-.03, .03)), ("gyro_bias", (-.015, .015))):
        assert (get(key) >= bounds[0]).all() and (get(key) <= bounds[1]).all(), key
    assert ((get("solref") >= xi.new_tensor([.01, .8])) & (get("solref") <= xi.new_tensor([.03, 1.2]))).all()
    assert (model.geom_solref[:, dr.solref_geoms] == get("solref")[:, None]).all()
    assert (model.geom_friction[:, dr.friction_geoms, 0] == get("friction")).all()
    assert (model.geom_friction[:, env.box_geom, 0] == get("box_friction")[:, 0]).all()
    assert (model.geom_friction[:, env.table_geoms, 0] == get("table_friction")).all()
    assert torch.equal(env.action_lag.float(), get("action_lag")[:, 0])
    ctrl = dr.ctrl_ids
    close = torch.testing.assert_close
    close(model.actuator_forcerange[:, ctrl], nominal("actuator_forcerange")[ctrl] * get("effort_scale")[..., None])
    close(model.actuator_gainprm[:, ctrl, 0], nominal("actuator_gainprm")[ctrl, 0] * get("kp"))
    close(model.actuator_biasprm[:, ctrl, 2], nominal("actuator_biasprm")[ctrl, 2] * get("kd"))
    for key in ("armature", "damping"):
        name = "dof_" + key
        close(getattr(model, name)[:, dr.dof_ids], nominal(name)[dr.dof_ids] * get(key))
    close(model.body_mass[:, dr.link_body_ids], nominal("body_mass")[dr.link_body_ids] * get("link_mass"))
    close(model.body_mass[:, dr.com_body_id], nominal("body_mass")[dr.com_body_id] * get("com_mass")[:, 0])
    close(model.body_ipos[:, dr.com_body_id], nominal("body_ipos")[dr.com_body_id] + get("com"))
    scene = motion.scene(frames)
    half = torch.where(scene[:, :1].bool(), scene[:, 1:4], .15)
    close(model.body_mass[:, env.box_body], get("box_mass")[:, 0])
    close(model.body_ipos[:, env.box_body], half * get("box_com"))
    close(model.body_inertia[:, env.box_body], get("box_mass") / 3 * (half.square().sum(-1, True) - half.square()))
    assert get("box_mass")[3::4].eq(BOX_MASS).all() and get("box_com")[3::4].eq(0).all()

    mirror = Mirror(robot, layout.slices, device, layout.link_bodies)
    reflected = mirror.xi(xi)
    assert torch.equal(mirror.xi(reflected), xi)
    for key in ("kp", "kd", "armature", "damping", "effort_scale"):
        assert torch.equal(layout.get(reflected, key), get(key)[:, mirror.perm])
    left = layout.link_bodies.index("left_ankle_roll_link")
    right = layout.link_bodies.index("right_ankle_roll_link")
    assert torch.equal(layout.get(reflected, "link_mass")[:, left], get("link_mass")[:, right])
    for key, signs in (("box_com", [1, 1, -1]), ("gyro_bias", [-1, 1, -1]), ("imu_tilt", [-1, 1])):
        assert torch.equal(layout.get(reflected, key), get(key) * xi.new_tensor(signs))
    state = env.state()
    ref = motion.root_R[frames]
    mirrored_motion = SimpleNamespace(object_state=False, root_R=mirror.M @ ref @ mirror.M)
    mirrored_mdp = MDP(kin, mirrored_motion, default, layout.dim, robot.sensing, xi_slices=layout.slices)
    obs = mdp.obs(state, env.a_prev, xi, frames)
    flipped = mirrored_mdp.obs(mirror.state(state), mirror.joints(env.a_prev), reflected, ids)
    close(flipped, mirror.carry_body(obs[:, :BODY_WITH_ROOT]), atol=1e-6, rtol=0)

    # Same episode samples and targets. Only the four substep switches differ.
    def trajectory(lag):
        torch.manual_seed(17)
        env.reset(ids, frames)
        env.action_lag.fill_(lag)
        return env.step_core(env.a_prev + .5)["s1"]

    delayed, immediate = trajectory(4), trajectory(0)
    assert (delayed - immediate).abs().max() > 1e-4
    env.reset(ids, frames)
    scales = xi.new_tensor([.30, .55, .30, 1.]).repeat(2)
    close(env._disturbance_scale(ids), scales)
    # Replay the exact kick draw and compare the velocity change in world coordinates.
    before = env.state()
    torch.manual_seed(11)
    expected = (torch.rand(8, 6, device=device) * 2 - 1) * env.push_limit * scales[:, None]
    torch.manual_seed(11)
    env.push_timer.zero_()
    assert env._push(torch.zeros_like(ids, dtype=torch.bool)).all()
    after = env.state()
    close(torch.cat((after[2] - before[2], after[3] - before[3]), -1), expected, atol=1e-6, rtol=1e-5)
    env.reset(ids, frames)
    env.force_timer.zero_()
    transition = env.step_core(env.a_prev)
    assert transition["force_active"].all() and transition["cut"].all()
    forces = sim.data.xfrc_applied
    close(forces[:, env.torso_body, :3].norm(dim=-1), 30 * scales)
    close(forces[:, env.box_body, :3].norm(dim=-1), 8 * scales * scene[:, 0])
    env.force_remaining.fill_(CONTROL_DT)
    assert env._external_force().all()
    env.push_timer.zero_()
    transition = env.step_core(env.a_prev)
    assert not transition["force_active"].any() and not forces[:, [env.torso_body, env.box_body]].any()
    assert transition["cut"].all() and (~transition["done"]).any()
    assert (env.push_timer[~transition["done"]] >= 4.).all()
    replay = ReplayBuffer(8, 1, device, 29, layout.dim)
    replay.data["force_active"] = torch.zeros_like(replay.data["cut"])
    replay.data["cut"].zero_()
    replay.data["cut"][1] = replay.data["force_active"][1] = True
    replay.size = 8
    mask = replay.windows_at(ids[:2], ids[:2] * 0, 7)["mask"]
    assert mask.sum() == 1 and mask[0, 0] == 1
    env.reset(ids, frames)
    deploy_actor_graph(device, robot, layout, mdp, env)
    print("OK: Phase 3 deploy_v1 222D, mirror/IMU, sensor queues, MuJoCo physics, lag, force cuts and P2 actor")


def check_deploy_cli():
    root = Path(__file__).resolve().parents[1]
    common = dict(dr_profile="deploy_v1", motion_dir="box_carry_three_stage_v2/augmented_zero_stand_v2",
                  utd="0.8", render_reset_subset="on", render_mesh_dedup="on")
    with tempfile.TemporaryDirectory() as tmp:
        flags = preset_flags(root, tmp)
        for preset, expected in (
                ("direct_body_p2_deploy", dict(pi_lr_mult="3.0", iterations="8000", depth_chunk="512")),
                ("alternating_p2_deploy", dict(rung_steps="300", gate_interval="150", stage2_pass_windows="1",
                                               stage3_decay_iters="2500", iterations="8500", zero_cmd_stab_weight="0.15"))):
            expected.update(common)
            argv = flags("--preset", preset)
            assert ("safe_yaw_cmd" in argv) == (preset == "alternating_p2_deploy")
            assert expected.items() <= argv.items(), argv
            saved = Path(tmp) / "resume.pt"
            cfg = dict(task="box_carry", policy_mode="tri_latent", tri_variant=P2_VARIANT,
                       student_mode=argv.get("student_mode", "off"), cmd_dim=10, **expected)
            collision = dict(self_col_weight_h=2., self_col_weight_r=1., table_pen_weight=1.5,
                             teacher_pd_u0=.72, teacher_pd_tail_cap=8., carry_nconmax=512)
            cfg.update(collision, sugar_gait=cfg["student_mode"] == "off")
            torch.save(dict(args=cfg), saved)
            resumed = flags("--resume", str(saved))
            assert expected.items() <= resumed.items() and "teacher_ckpt" not in resumed
            assert all(resumed[k] == str(v) for k, v in collision.items())
            assert ("sugar_gait" if cfg["sugar_gait"] else "no_sugar_gait") in resumed
            if cfg["student_mode"] == "alternating":
                v2 = flags("--resume", str(saved), "--preset", "alternating_p2_deploy_v2")
                updates = dict(zero_cmd_sym_weight="0.10", stage2_min_dagger_frac="0.35", stage3_min_iters="2500")
                assert updates.items() <= v2.items() and not (updates.keys() & resumed.keys())
                torch.save(dict(args=dict(cfg, **updates)), saved)
                restored = flags("--resume", str(saved), "--stage3_min_iters", "1800")
                assert dict(updates, stage3_min_iters="1800").items() <= restored.items()
                torch.save(dict(args=dict(cfg, student_mode="shadow", utd=1.)), saved)
                migrated = flags("--resume", str(saved), "--preset", preset)
                assert migrated["utd"] == "0.8" and migrated["student_mode"] == "alternating"

        # Exercise the actual parser and task check without constructing the evaluation simulator.
        path = root / "src/blinkmimic/evaluate.py"
        tree = ast.parse(path.read_text())
        cli = tree.body[:next(i for i, node in enumerate(tree.body)
                              if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "args") + 1]
        guard = next(node for node in tree.body if isinstance(node, ast.If)
                     and ast.unparse(node.test).startswith("args.eval_clutter and"))
        program = compile(ast.Module(body=[*cli, guard], type_ignores=[]), str(path), "exec")
        with patch.object(sys, "argv", ["evaluate", "--run_dir", tmp, "--eval_clutter"]):
            scope = dict(task="box_carry")
            exec(program, scope)
            assert scope["args"].eval_clutter
            with contextlib.redirect_stderr(io.StringIO()) as err:
                try:
                    exec(program, dict(task="tracking"))
                except SystemExit as exc:
                    assert exc.code == 2 and "--eval_clutter requires box_carry" in err.getvalue()
                else:
                    raise AssertionError("tracking accepted --eval_clutter")


def check_clutter_placement(env):
    model = env.sim.mj_model
    assert not model.geom_contype[env.clutter_geoms].any() and not model.geom_conaffinity[env.clutter_geoms].any()
    assert not model.geom_group[env.clutter_geoms].any()
    pos = env.sim.data.mocap_pos[:, env.clutter_mocap] - env.scene.env_origins[:, None]
    keep = pos[..., 2] > 0
    size = env.sim.model.geom_size[:, env.clutter_geoms]
    bounds = env.sim.model.geom_aabb[:, env.clutter_geoms, 1]
    assert keep[:, ::2].any() and keep[:, 1::2].any()
    torch.testing.assert_close(bounds[:, ::2], size[:, ::2])
    torch.testing.assert_close(bounds[:, 1::2], size[:, 1::2][..., [0, 0, 1]])
    torch.testing.assert_close(pos[..., 2][keep], bounds[..., 2][keep])
    torch.testing.assert_close(env.sim.model.geom_rbound[:, env.clutter_geoms], size.norm(dim=-1))
    state = env.state()
    scene = env.motion.scene(env.f)
    a, b, p = state[0][:, None, :2], state[6][:, None, :2], pos[..., :2]
    ab = b - a
    t = (((p - a) * ab).sum(-1) / ab.square().sum(-1).clamp_min(1e-6)).clamp(0., 1.)
    r = bounds[..., :2].norm(dim=-1)
    r[:, 1::2] = size[:, 1::2, 0]
    assert ((p - a).norm(dim=-1)[keep] >= r[keep] + .40 - 1e-5).all()
    guarded = keep & scene[:, :1].bool()
    r += scene[:, 1:3].norm(dim=-1, keepdim=True)
    assert ((p - b).norm(dim=-1)[guarded] >= r[guarded] + .25 - 1e-5).all()
    assert ((p - a - t[..., None]*ab).norm(dim=-1)[guarded] >= r[guarded] + .10 - 1e-5).all()


@torch.no_grad()
def check_clutter_rendering(device):
    robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
    layout, kin = XiLayout(robot, device), Kinematics(robot, device)
    motion = small_carry_motion(robot, kin, device)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=device),
              layout.dim, robot.sensing, xi_slices=layout.slices)
    n = 16
    ids = torch.arange(n, device=device)
    frames = motion.clip_start.repeat(n // 4)

    def setup(enabled, randomize=False):
        env = TrackingSim(make_sim(robot), n, robot, motion, mdp, device, eval_mode=True,
                          randomize=randomize, clutter_enabled=enabled)
        env.reset(ids, frames)
        camera = CarryCamera(env, compile_noise=randomize, deduplicate_meshes=True, render_reset_subset=True)
        return env, camera

    parked, clean_camera = setup(False)
    active, camera = setup(True)
    check_clutter_placement(active)
    assert (parked.sim.data.mocap_pos[:, parked.clutter_mocap, 2] == -5).all()
    baseline, target = clean_camera.raw(with_targets=True)
    depth, labels = camera.raw(with_targets=True)
    changed = (depth.clamp_max(2.) - baseline.clamp_max(2.)).abs()
    assert (changed.flatten(1).amax(-1) > .05).sum() >= 2
    assert target.visible.any() and (labels.visible | ~target.visible).all()
    assert (labels.foreground <= target.foreground).all()
    assert (labels.table_visible <= target.table_visible).all()
    assert not labels.foreground[3::4].any() and not labels.table_visible[3::4].any()
    # Exercise both lateral extremes for every clip at maximum inward/downward offset and pitch.
    dp = depth.new_tensor([-.015, .015, -.015]).repeat(n, 1)
    dp[n // 2:, 1].neg_()
    delta = so3_exp(depth.new_tensor([0., math.radians(2.), 0.])).expand(n, -1, -1)
    for cam in (clean_camera, camera):
        cam._set_extrinsics(slice(None), dp, delta)
        extreme = cam.raw()
        assert not (extreme < SENSOR_NEAR).any(), extreme.min()
        cam.reset_extrinsics()

    cuda = torch.device(device).type == "cuda"
    active_data, parked_data = active.sim.wp_data, parked.sim.wp_data
    clutter_ids = torch.tensor(active.clutter_geoms, device=device, dtype=torch.int32)
    for step in range(20):
        action = torch.randn_like(active.a_prev) * .1
        parked.step(action)
        active.step(action)
        count = int(wp.to_torch(active_data.nacon).item())
        reference_count = int(wp.to_torch(parked_data.nacon).item())
        pairs = wp.to_torch(active_data.contact.geom)[:count]
        assert not torch.isin(pairs, clutter_ids).any(), f"clutter contact at step {step}"
        # CUDA contact ordering can vary even between identical scenes. Compare
        # the first transition tightly and bound subsequent contact-count drift.
        if not cuda or step == 0:
            assert count == reference_count
            assert torch.equal(camera.contacts(), clean_camera.contacts())
        else:
            assert max(count, reference_count) <= 10 * min(count, reference_count), (step, count, reference_count)
        for field in ("qpos", "qvel"):
            actual = getattr(active.sim.data, field)[:]
            expected = getattr(parked.sim.data, field)[:]
            assert actual.isfinite().all() and expected.isfinite().all(), (step, field)
            if not cuda or step == 0:
                torch.testing.assert_close(actual, expected, atol=1e-5 if cuda else 0, rtol=1e-4 if cuda else 0)

    env, cam = setup(True, True)
    cam.prepare_mirror(Mirror(robot, layout.slices, device, layout.link_bodies))
    cam._set_extrinsics(slice(None))
    nominal = cam.raw()
    cam.reset_extrinsics()
    meters = cam.raw()
    assert (meters.clamp_max(2.) - nominal.clamp_max(2.)).abs().max() > .01
    subset = ids[[11, 1, 14, 4]]
    for mirrored in (False, True):
        full, labels = cam.raw(mirrored=mirrored, with_targets=True)
        selected, selected_labels = cam.raw(subset, mirrored=mirrored, with_targets=True)
        assert cam.subsets and torch.equal(full[subset], selected)
        for field in ("visible", "foreground", "ankle_height", "table_visible"):
            assert torch.equal(getattr(labels, field)[subset], getattr(selected_labels, field))
    noisy, clean, other, visible, targets = cam.images(paired=True, with_targets=True, mirror_targets=True)
    assert noisy.isfinite().all() and other.isfinite().all()
    assert torch.equal(clean, clean_depth(meters)) and torch.equal(visible, labels.visible)
    assert torch.equal(targets.foreground, cam.raw(with_targets=True)[1].foreground)
    print("OK: no extreme-mount self-clipping, zero clutter contacts over 20 steps, jittered paired/subset renders")


def check_phase4_clutter_camera_and_deploy_presets(device):
    base = task_robot("g1", "box_carry")
    robot = task_robot("g1", "box_carry", dr_profile="deploy_v1")
    for spec, dim, settings in ((base, 33, (0, 0., 0., 0.)), (robot, 222, (6, .015, 2., .25))):
        dr = spec.dr
        assert XiLayout(spec, device).dim == dim
        assert (dr.clutter_count, dr.cam_pos_jitter_m, dr.cam_rot_jitter_deg, dr.depth_bg_clutter_prob) == settings
    check_deploy_cli()
    n = 32
    meters = torch.full((n, HEIGHT, WIDTH), 1.95, device=device)
    eligible = torch.ones_like(meters, dtype=torch.bool)
    eligible[:, 7:19, 15:32] = False
    meters[~eligible] = 1.3
    original = meters.clone()
    params = (_binomial_cdf(.0001, device), _binomial_cdf(.008, device), meters.new_tensor([0., .25, .5, 1., 3.]))
    torch.manual_seed(41)
    nominal = noisy_depth(meters, *params)
    next_draw = torch.rand(8, device=device)
    torch.manual_seed(41)
    disabled = noisy_depth(meters, *params, bg_clutter_prob=0., bg_mask=eligible)
    assert torch.equal(nominal, disabled) and torch.equal(next_draw, torch.rand_like(next_draw))
    torch.manual_seed(41)
    patched = noisy_depth(meters, *params, bg_clutter_prob=1., bg_mask=eligible)
    protected = _crop_resize((~eligible).float()) > 0
    assert torch.equal(patched[protected], nominal[protected]) and torch.equal(meters, original)
    assert (patched < nominal).any() and (patched <= nominal).all() and patched.min() >= 0 and patched.max() <= 1

    wp.init()
    cam = CarryCamera.__new__(CarryCamera)
    cam.env = SimpleNamespace(N=n, spec=robot, randomize=False)
    cam.mount_pos = meters.new_tensor(MOUNT_POS)
    cam.mount_rotation = meters.new_tensor(camera_rays()[1])
    cam._init_extrinsics()
    cam.reset_extrinsics()
    assert torch.equal(cam.cam_offset, cam.mount_pos.expand(n, 3))
    assert torch.equal(cam.cam_rot, cam.mount_rotation.expand(n, 3, 3))
    cam.env.randomize = True
    subset = torch.arange(1, n, 2, device=device)
    with patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host read")):
        cam.reset_extrinsics(subset)
    delta = cam.cam_rot @ cam.mount_rotation.T
    dp = cam.cam_offset - cam.mount_pos
    assert dp[subset].abs().max() > .001 and dp.abs().max() <= .015001 and not dp[::2].any()
    sign = cam.pos_sign
    torch.testing.assert_close(cam.mirror_cam_offset, cam.mount_pos + dp * sign)
    torch.testing.assert_close(cam.mirror_cam_rot, (sign[:, None] * delta * sign) @ cam.mount_rotation)
    torch.testing.assert_close(cam.reflected_cam_offset, cam.cam_offset * sign)
    torch.testing.assert_close(cam.reflected_cam_rot, sign[:, None] * cam.cam_rot)
    angles = meters.new_tensor([.01, -.02, .03])
    torch.testing.assert_close(sign[:, None] * so3_exp(angles) * sign, so3_exp(-sign * angles))
    cam.env.spec = base
    cam.reset_extrinsics()
    assert torch.equal(cam.cam_rot, cam.mount_rotation.expand(n, 3, 3))
    check_clutter_rendering(device)
    print("OK: Phase 4 deployment presets/resume, eval_clutter CLI, background masks and per-world mount symmetry")


def test_phase4_clutter_camera_and_deploy_presets():
    check_phase4_clutter_camera_and_deploy_presets("cpu")


def test_phase3_deploy_dr():
    check_phase3_deploy_dr("cpu")


def test_phase2_zero_stand():
    check_phase2_zero_stand("cpu")


def test_phase1_speed_and_warm_start():
    check_phase1_speed_and_warm_start("cpu")


def test_p2_stage3_lr_and_momentum_isolation():
    check_p2_stage3_lr_and_momentum_isolation("cpu")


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
    check_p2_deploy_gate_v1_negative_controls()
    check_p2_deploy_gate_controller_budgets_and_migration()
    check_p2_gate_controller()
    check_p2_wm8_and_m3("cpu")


def test_p2_atomic_train_rollback_and_cmd_aux_head():
    check_p2_atomic_train_rollback_and_cmd_aux_head()


def test_critic_train_anchor():
    fns = load_entrypoint_functions("train", ("cpu_snapshot", "capture_train_anchor", "restore_train_anchor"),
                                    torch=torch, copy=copy)
    pi, critic = torch.nn.Linear(2, 1), torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    lr = torch.tensor(.01)
    opt_v = torch.optim.Adam(critic.parameters(), lr=lr)
    args = (pi, None, None, torch.optim.Adam(pi.parameters()), torch.optim.Adam(pi.parameters()), None)
    meta = dict(iteration=500, stage=2, rung=0, a_success=.99, b_score=1., weight_source="live")

    def step():
        opt_v.zero_grad()
        critic(torch.randn(8, 2)).square().sum().backward()
        opt_v.step()

    step()
    anchor = fns["capture_train_anchor"](*args, **meta, critic=critic, opt_v=opt_v)
    expected = copy.deepcopy((critic.state_dict(), opt_v.state_dict()))
    for _ in range(2):
        step()
        lr.fill_(.2)
        fns["restore_train_anchor"](anchor, *args, critic=critic, opt_v=opt_v)
        torch.testing.assert_close((critic.state_dict(), opt_v.state_dict()), expected, rtol=0, atol=0)
        assert opt_v.param_groups[0]["lr"] is lr and all(p.grad is None for p in critic.parameters())
    old = fns["capture_train_anchor"](*args, **meta)
    step()
    before = copy.deepcopy((critic.state_dict(), opt_v.state_dict()))
    fns["restore_train_anchor"](old, *args, critic=critic, opt_v=opt_v)
    torch.testing.assert_close((critic.state_dict(), opt_v.state_dict()), before, rtol=0, atol=0)


def test_stage3_training_limit_and_final_probe():
    fns = load_entrypoint_functions("train", ("stage3_safety_due", "extend_stage3_iterations", "training_iterations"))
    due, extend = fns["stage3_safety_due"], fns["extend_stage3_iterations"]
    gate = GateController(stage=3, entered=6750)
    for minimum, end, probes in ((0, 8500, [7250, 7750, 8250, 8500]),
                                 (2500, 9250, [7250, 7750, 8250, 8750, 9250])):
        args = SimpleNamespace(iterations=8500, stage3_min_iters=minimum)
        extend(args, gate)
        assert args.iterations == end
        assert [i for i in range(6750, end + 1) if due(gate, i, 500, args.iterations)] == probes
        assert not due(gate, end, 0, end) and not due(replace(gate, stage=2), end, 500, end)
        # Re-entry from a checkpoint never adds a second full specialization period.
        extend(args, GateController(**gate.state_dict()))
        assert args.iterations == end
    args = SimpleNamespace(iterations=8500, stage3_min_iters=2500)
    extend(args, replace(gate, stage=2))
    assert args.iterations == 8500
    loop = fns["training_iterations"](8499, args)
    assert next(loop) == 8499
    extend(args, replace(gate, entered=8500))
    assert list(loop) == list(range(8500, 11000))
    extend(args, gate)
    assert args.iterations == 11000


def test_p2_stage2_midrung_safety_and_stage3_periodic():
    check_p2_stage2_midrung_safety_and_stage3_periodic()


def test_p2_imagined_dagger():
    check_p2_imagined_dagger("cpu")


def test_p2_causal_alternation():
    check_p2_causal_alternation("cpu")


def test_p2_wm_lag_layer1_jacobian():
    check_p2_wm_lag_layer1_jacobian("cpu")


def test_p2_raw_action_finite_and_loaded05_safety():
    check_p2_raw_action_finite_and_loaded05_safety("cpu")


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


@torch.no_grad()
def check_p2_student_critic_norm(device):
    teacher = Critic(10).to(device)
    teacher.norm.mean.copy_(torch.linspace(-1., 1., 10, device=device))
    teacher.norm.var.copy_(torch.linspace(.5, 2., 10, device=device))
    teacher.norm.count.fill_(200_047_776.)
    base = torch.randn(8, 10, device=device)
    cmd = torch.arange(80, device=device, dtype=torch.float32).reshape(8, 10) / 10
    cmd[:, 3:7] = torch.eye(4, device=device).repeat(2, 1)
    mask = torch.tensor([True, False, True, True, False, False, True, False], device=device)
    for dim in (7, 10):
        dual = Critic(10, conditional=True, student_in_dim=10 + dim, student_cmd_dim=dim).to(device)
        dual.load_unconditional(teacher.state_dict())
        norm = dual.student_cmd_norm
        student = torch.cat((base, cmd[:, :dim]), -1)
        assert norm.count == 0 and (norm.mean == 0).all() and (norm.var == 1).all()
        assert (dual.student_net[0].weight[:, 10:] == 0).all()
        torch.testing.assert_close(dual(None, None, student), teacher(base), atol=0, rtol=0)
        with patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host read")):
            dual.update_student_norm(student, mask)
        columns = [0, 1, 2, 7, 8, 9] if dim == 10 else [0, 1, 2]
        cont = cmd[:, columns]
        assert norm.count == mask.sum()
        torch.testing.assert_close(norm.mean, cont[mask].mean(0))
        torch.testing.assert_close(norm.var, cont[mask].var(0, unbiased=False))
        torch.testing.assert_close(dual.student_norm.state_dict(), teacher.norm.state_dict(), atol=0, rtol=0)
        normalized = dual.normalize_student(student)
        torch.testing.assert_close(normalized[:, :10], teacher.norm(base), atol=0, rtol=0)
        torch.testing.assert_close(normalized[:, 10:][:, columns], norm(cont))
        torch.testing.assert_close(normalized[:, 13:17], cmd[:, 3:7], atol=0, rtol=0)

        if torch.device(device).type == "cuda":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                dual.update_student_norm(student, mask)
                captured = dual(None, None, student)
            student[:, 10] += 2.
            graph.replay()
            assert norm.count == 2 * mask.sum()
            torch.testing.assert_close(norm.mean[0], cont[mask, 0].mean() + 1.)
            torch.testing.assert_close(captured, dual(None, None, student))

        # Resume a full-width, already trained student. Old mode bits used mean 0 and variance 1.
        legacy = Critic(1090, conditional=True, student_in_dim=1090 + dim).to(device)
        legacy.student_norm.count.copy_(teacher.norm.count)
        legacy.student_norm.mean[1090:] = cmd[0, :dim]
        legacy.student_norm.var[1090:] = cmd[1, :dim] + 1.
        legacy.student_norm.mean[1093:1097] = 0.
        legacy.student_norm.var[1093:1097] = 1.
        resumed = Critic(1090, conditional=True, student_in_dim=1090 + dim, student_cmd_dim=dim).to(device)
        resumed.load_state_dict(legacy.state_dict())
        inputs = torch.cat((torch.randn(8, 1090, device=device), cmd[:, :dim]), -1)
        resumed.update_student_norm(inputs, mask)
        assert resumed.student_cmd_norm.count == resumed.student_norm.count == teacher.norm.count
        for key in ("mean", "var"):
            old = getattr(legacy.student_norm, key)
            torch.testing.assert_close(getattr(resumed.student_norm, key), old[:1090], rtol=0, atol=0)
            torch.testing.assert_close(getattr(resumed.student_cmd_norm, key), old[1090:][columns], rtol=0, atol=0)
        assert (resumed(None, None, inputs) - legacy(None, None, inputs)).abs().max() < 1e-3
    print("OK: frozen teacher, fresh masked 7D/10D command stats, raw modes and 1097D/1100D Critic resume")


def check_p2_curriculum_mask(device):
    # Execute the collector's actual mask and step_tail call without initializing a simulator.
    path = Path(__file__).resolve().parents[1] / "src/blinkmimic/train.py"
    collector = next(node for node in ast.parse(path.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name == "collect_tri_step")
    i = next(i for i, node in enumerate(collector.body)
             if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "curriculum_mask")
    tail = compile(ast.Module(body=collector.body[i:i + 2], type_ignores=[]), str(path), "exec")
    sim = object.__new__(TrackingSim)
    bins = torch.arange(2, device=device)
    sim.motion = SimpleNamespace(frame_bin=bins, num_frames=2)
    sim.mdp = SimpleNamespace(step_reward_limit=lambda f: torch.ones_like(f))
    sim.reset = lambda ids: None
    sim.start_bin, sim.ep_step = bins, torch.ones_like(bins)
    sim.ep_ret = sim.ep_disc_ret = torch.tensor([5., 10.], device=device)
    sim.gamma, sim.fail_reset, sim.bin_fix = .99, 1., True
    ended = torch.ones(2, dtype=torch.bool, device=device)
    for stage in (1, 2, 3):
        sim.bin_G, sim.bin_fail = torch.zeros_like(sim.ep_ret), torch.zeros_like(sim.ep_ret)
        students = ended if stage == 3 else bins.bool()
        exec(tail, dict(env=sim, ALTERNATING=True, gate=GateController(stage=stage), env_use_student=students,
                        out=dict(f=bins, done=ended, term=ended)))
        torch.testing.assert_close(sim.bin_G, sim.ep_ret.new_tensor([1., 2. if stage == 3 else 0.]))
        torch.testing.assert_close(sim.bin_fail, sim.ep_ret.new_tensor([.1, .1 if stage == 3 else 0.]))
    print("OK: teacher-only curriculum through Stage 2 and all-student Stage 3 bin_G/bin_fail updates")


def check_p2_start_indices(device):
    replay = ReplayBuffer(20, 4, device, 29, 33, object_state=True, tri_latent=True, tri_variant=P2_VARIANT,
                          with_commands=True, with_student=True, cmd_dim=10)
    replay.use_device_ptr(device_size=True)
    tr = {k: torch.zeros_like(v[0]) for k, v in replay.data.items()}
    for t in range(35):
        for key in ("f", "ep_step", "body"):
            tr[key].fill_(t)
        replay.add_device(tr)
        if t == 11:
            age, _ = replay.start_indices(2000, hist=10)
            assert torch.equal(age.unique(), torch.arange(12, device=device))
            if torch.device(device).type == "cuda":
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured_age, _ = replay.start_indices(2000, hist=10)
    # The device write head alone advances, ensuring sampling does not rely on stale host bounds.
    with patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host read")):
        age, env = replay.start_indices(2000, hist=10)
        start, history = replay.sample_starts(2000, hist=10)
    assert age.min() >= 9 and age.max() < 20 and env.min() >= 0 and env.max() < 4
    assert (start["f"] - 15 >= 9).all() and (start["ep_step"] >= 9).all()
    expected = start["f"][:, None] - torch.arange(9, -1, -1, device=device)
    assert torch.equal(history["f"], expected) and torch.equal(history["body"][..., 0], expected.float())
    if torch.device(device).type == "cuda":
        graph.replay()
        assert captured_age.min() >= 9 and captured_age.max() < 20
    assert (replay.start_indices(16, hist=25)[0] == 19).all()
    print("OK: replay starts cover all 12 unfilled ages and retain 10 distinct frames after ring wrap")


def check_p2_phase2_fixes(device):
    with patch.object(networks.RunningNorm, "no_sync", True):
        check_p2_student_critic_norm(device)
    check_p2_curriculum_mask(device)
    check_p2_start_indices(device)


@torch.no_grad()
def check_p2_alignment_ramp(device):
    teacher = TriLatentPolicy(10, P2_VARIANT).to(device).eval()
    student = TriLatentPolicy(10, P2_VARIANT, with_commands=True, predict_rel_root=True, cmd_dim=10).to(device).eval()
    obs = torch.randn(2, 124, device=device)
    depth = torch.rand(2, 1, 18, 32, device=device)
    goal = torch.randn(2, 881, device=device)
    goal[:, 730] = 1.
    clips = torch.arange(2, device=device)
    starts = clips * 20
    initial = obs.new_zeros(2, 10)
    initial[0, 3 + CommandMode.FREE_MOVE] = initial[1, 3 + CommandMode.CARRY_MOVE] = 1.
    switched = obs.new_zeros(2, 10)
    switched[0, 3 + CommandMode.APPROACH_LIFT] = switched[1, 3 + CommandMode.FREE_MOVE] = 1.

    def sample_cmd(f, **_):
        return torch.where((f == starts)[:, None], initial, switched)

    motion = SimpleNamespace(commands=SimpleNamespace(sample_cmd=sample_cmd), goal=lambda *_: goal,
                             clip_start=starts, clip_end=starts + 15, clip_len=torch.full_like(starts, 16),
                             stages=STAGES[:2], names=STAGES[:2], object_state=True)
    done = torch.zeros_like(clips, dtype=torch.bool)
    env = SimpleNamespace(observe=lambda: obs, f=starts.clone(), a_prev=obs.new_zeros(2, 29),
                          done_eval=done, failed_eval=done.clone())
    probe = object.__new__(CarryGateProbe)
    probe.env, probe.motion, probe.goal, probe.goal_frames = env, motion, motion.goal, 10
    probe.camera = SimpleNamespace(eval_depth=lambda: depth)
    probe.history = obs[:, None, :teacher.body_dim].repeat(1, 10, 1)
    probe.actions, probe.commands = torch.empty_like(env.a_prev), torch.empty_like(initial)
    probe.raw_action_finite = torch.ones_like(done)
    probe.totals = obs.new_zeros(5, dtype=torch.float64)
    probe.models, probe.scale = {True: student}, obs.new_ones(teacher.latent_dims[-1])
    ramps = []
    for deploy in (False, True):
        probe.alpha = init_depth_gate(initial)
        ramp = []
        graph = None
        for tick in range(11):
            env.f.copy_(starts + tick)
            before = probe.totals.clone()
            policy = student if deploy else teacher
            if tick == 3 and torch.device(device).type == "cuda":
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    probe._predict(policy, deploy=deploy, alignment=not deploy)
            if graph is None:
                with patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host read")):
                    probe._predict(policy, deploy=deploy, alignment=not deploy)
            else:
                graph.replay()
            ramp.append(probe.alpha.clone())
            if not deploy and tick == 5:
                inputs = (student, teacher, probe.history, depth, switched, teacher.privileged(obs, goal), probe.scale)
                soft = command_alignment(*inputs, shared_depth=True, alpha_d=probe.alpha)
                hard = command_alignment(*inputs, shared_depth=True, alpha_d=None)
                for index in (1, 3):  # latent loss and action MSE
                    expected = soft[index].double().sum()
                    torch.testing.assert_close((probe.totals - before)[index - 1], expected, atol=1e-14, rtol=1e-5)
                    assert (expected - hard[index].double().sum()).abs() > 1e-12
        ramps.append(torch.stack(ramp))
    torch.testing.assert_close(ramps[0], ramps[1], atol=0, rtol=0)
    ticks = torch.linspace(0., 1., 11, device=device)
    torch.testing.assert_close(ramps[0][..., 0], torch.stack((ticks, 1. - ticks), -1))

    # Run the offline teacher branch on the same two mode switches.
    offline = []

    def alignment(*args, **kwargs):
        offline.append(kwargs["alpha_d"].clone())
        return command_alignment(*args, **kwargs)

    def step(action):
        frame = env.f
        env.f = frame + 1
        return dict(f=frame, r=obs.new_ones(2), term=torch.zeros_like(done))

    env.reset, env.step = lambda ids, f: env.f.copy_(f), step
    stats = SimpleNamespace(add=lambda *_: None, add_depth_swap=lambda *_: None,
                            summary=lambda **_: {stage: {} for stage in motion.stages})
    ck = dict(args=dict(hist=10, goal_frames=10, student_mode="alternating", tri_variant=P2_VARIANT,
                        predict_rel_root=True, cmd_dim=10), teacher_pi=teacher.state_dict(), pi=student.state_dict(),
              iteration=1, command_scale=probe.scale)
    scope = load_entrypoint_functions(
        "evaluate", ("evaluate",), torch=torch, networks=networks, dev=device, TrackingSim=TrackingSim,
        args=SimpleNamespace(eval_branch="teacher", eval_hold=False, eval_clutter=False, eval_steps=11, repeats=1, pair_details=False,
                             online=False, eval_sensor_profile="default", eval_hand_box_friction=None),
        sensor_calibration={}, student_branch=False, C=2, N=2, clip_of=clips, selected_clips=clips,
        clip_names=motion.names, motion=motion, mdp=SimpleNamespace(step_reward_limit=lambda f: obs.new_ones(2)),
        camera=SimpleNamespace(reset_extrinsics=lambda ids: None, images=lambda **_: (depth,)), CarryStageStats=lambda *_, **__: stats,
        TriLatentPolicy=lambda *_, with_commands, **kw: student if with_commands else teacher,
        evaluation_weights=lambda ck, online: ck["pi"], STAGES=STAGES, CommandMode=CommandMode,
        init_depth_gate=init_depth_gate, step_depth_gate=step_depth_gate, command_alignment=alignment,
    )
    result = scope["evaluate"](env, ck)
    assert result["open_loop"]["samples"] == 22 and "safety_audit" not in result
    torch.testing.assert_close(torch.stack(offline), ramps[0], atol=0, rtol=0)
    raw = obs.new_tensor([float("inf"), float("nan")])[:, None].expand(-1, 29)
    with patch.object(teacher, "command", return_value=raw):
        result = scope["evaluate"](env, ck)
    assert env.failed_eval.all() and env.done_eval.all() and result["n_failed"] == 2
    assert torch.equal(env.f, starts + 1)
    print("OK: offline teacher alignment, gate alignment and deployment share both ten-tick depth ramps")


def check_p2_safety_audit(device):
    clips = torch.arange(3, device=device)
    scenes = torch.zeros(3, 10, device=device)
    scenes[:, :4] = scenes.new_tensor([1., .15, .15, .15])
    table_top = .75
    scenes[:, 4:7] = scenes.new_tensor([1., 0., table_top - TABLE_HALF_SIZE[2]])
    scenes[:, 7:10] = scenes.new_tensor([2., 0., table_top - TABLE_HALF_SIZE[2]])
    bodies = scenes.new_zeros(3, 2, 3)
    task = object.__new__(CarryStudentTask)
    task.stages = clips.new_tensor([1, 0, 1])
    task.recovery_clips = task.stages == 4
    task.mdp = SimpleNamespace(motion=SimpleNamespace(scenes=scenes, clip_end=clips.new_full((3,), 4),
                                                     recovery_complete=torch.zeros_like(clips, dtype=torch.bool)),
                               kin=SimpleNamespace(forward=lambda *_: (bodies,)))
    p = scenes.new_zeros(3, 3)
    p[:, 2] = .8
    R = torch.eye(3, device=device).expand(3, -1, -1)
    v = torch.zeros_like(p)
    state = (p, R, v, v, v, v, p, R, v, v)
    cmd = scenes.new_zeros(3, 10)
    cmd[:, 5] = 1.
    cmd[1, 4:6] = cmd.new_tensor([1., 0.])
    contacts = torch.ones(3, 4, device=device, dtype=torch.bool)
    baseline = CarryPhysicalStats(task, clips)
    assert baseline.safety_summary() == {} and not hasattr(baseline, "carry_steps")

    # At pedestal mid-height only the valid support should register, limited by its horizontal half-width.
    scenes[0, 0] = 0.  # absent object
    scenes[2, 6] = .04 - TABLE_HALF_SIZE[2]  # floor support at the exclusion boundary
    filtered = CarryPhysicalStats(task, clips, audit_safety=True)
    bodies[:, 1, :2] = scenes[:, 4:6]
    bodies[:, 1, 2] = scenes.new_tensor([table_top / 2, table_top / 2, .02])
    filtered.add(state, contacts, cmd, torch.zeros_like(clips))
    torch.testing.assert_close(filtered.max_table_penetration_m, scenes.new_tensor([0., .055, 0.]))
    scenes[0, 0], scenes[2, 6] = 1., table_top - TABLE_HALF_SIZE[2]

    audited = CarryPhysicalStats(task, clips, audit_safety=True)
    for t in range(5):
        bodies.zero_()
        if t in (1, 2):  # 5 cm into each pedestal, outside the thin collision slab
            bodies[1, 1, :2] = scenes[1, 4:6] if t == 1 else scenes[1, 7:9]
            bodies[1, 1, 2] = table_top - .08
        if t == 4:  # inactive rows must not accumulate contact losses or deeper penetration
            bodies[:, 0, :2] = scenes[:, 4:6]
            bodies[:, 0, 2] = table_top / 2
        contacts[:, 2:] = t < 4
        contacts[2, 2:] = t in (0, 3)
        for stats in (baseline, audited):
            stats.add(state, contacts, cmd, torch.full_like(clips, t))
        for key in ("active", "failed", "completed", "lifted"):
            assert torch.equal(getattr(audited, key), getattr(baseline, key))
    report = audited.safety_summary()
    assert report["table_volume_mode"] == "oriented_slab_pedestal"
    torch.testing.assert_close(audited.max_table_penetration_m, scenes.new_tensor([0., .05, 0.]))
    assert baseline.completed.all() and audited.table_penetration_steps.tolist() == [0, 2, 0]
    assert audited.carry_steps.tolist() == [4, 0, 4] and audited.carry_both_steps.tolist() == [4, 0, 2]
    assert report["carry_clips"] == 2 and report["carry_continuous_contact_rate"] == .75
    assert report["carry_drop_clip_count"] == 1 and report["table_penetration_clip_count"] == 1
    assert report["table_penetration_rate"] == 1 / 3 and report["table_penetration_threshold_m"] == .01
    assert abs(report["max_table_penetration_m"] - .05) < 1e-4
    assert abs(report["p95_table_penetration_m"] - .045) < 1e-4
    assert report["per_stage"][STAGES[0]]["table_penetration_clip_count"] == 1
    assert report["per_stage"][STAGES[1]]["carry_drop_clip_count"] == 1
    assert CarryPhysicalStats(task, clips[1:2], audit_safety=True).safety_summary()["carry_continuous_contact_rate"] is None
    json.dumps(report, allow_nan=False)
    print("OK: pedestals detect 5 cm intrusion under both tabletops, 75% dual contact, unchanged completion")


def check_p2_phase3_fixes(device):
    check_p2_alignment_ramp(device)
    check_p2_safety_audit(device)


def test_p2_phase3_fixes():
    check_p2_phase3_fixes("cpu")


def test_p2_phase2_fixes():
    check_p2_phase2_fixes("cpu")


def test_p2_10d_scheme_b():
    check_p2_10d_scheme_b("cpu")
    check_p2_stage3_compile_gradients("cpu")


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
    check_p2_deploy_gate_v1_negative_controls()
    check_p2_deploy_gate_controller_budgets_and_migration()
    check_p2_atomic_train_rollback_and_cmd_aux_head()
    check_p2_stage2_midrung_safety_and_stage3_periodic()
    check_p2_gate_controller()
    check_p2_wm8_and_m3(args.device)
    check_p2_imagined_dagger(args.device)
    check_p2_causal_alternation(args.device)
    check_p2_wm_lag_layer1_jacobian(args.device)
    check_p2_raw_action_finite_and_loaded05_safety(args.device)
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
    check_p2_stage3_compile_gradients(args.device)
    check_p2_phase2_fixes(args.device)
    check_p2_phase3_fixes(args.device)
    check_p2_stage3_lr_and_momentum_isolation(args.device)
    check_phase1_speed_and_warm_start(args.device)
    check_phase2_zero_stand(args.device)
    check_phase3_deploy_dr(args.device)
    check_phase4_clutter_camera_and_deploy_presets(args.device)
