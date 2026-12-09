"""Regression checks for the observation split, gradients, vision and episode boundaries."""

import argparse
from types import SimpleNamespace

import torch

from blinkmimic import networks
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.mdp import flatten_state
from blinkmimic.networks import WorldModel
from blinkmimic.tri_latent import BODY, PRESENCE, PRIV, ReconstructionHeads, TriLatentPolicy, privileged, tri_world_kwargs
from blinkmimic.tri_training import TriLatentUpdates, scaled_latent_losses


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
    state = (v, rot, v, v, q, q, v, rot, v, v)
    flat = flatten_state(state)
    torch.testing.assert_close(mirror.flat_state(flat), flatten_state(mirror.state(state)))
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
            st, sc = mirror.state(st), mirror.box_scene(sc)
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
    print("OK: direct-body command, two natural/mirrored targets, parameter ownership and recurrent control gradients")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(7)
    networks.RunningNorm.no_sync = True
    check_networks(args.device)
    check_networks(args.device, "expanded")
    check_replay(args.device)
    check_direct_body(args.device)
