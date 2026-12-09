"""Real-image supervision and differentiable imagination for the three-latent carry task."""

import torch
from torch import nn
from torch.nn import functional as F

from .box_carry import box_features
from .mdp import unflatten_state
from .networks import run_mlp
from .tri_latent import BODY, privileged


def carry_state(flat):
    return unflatten_state(flat, object_state=True)


def scaled_latent_losses(prediction, targets, variance, valid, dims):
    """One variance-scaled, masked rollout loss per modality, summed over time per start."""
    errors = torch.where(valid[..., None].bool(), prediction - targets, 0.).square().split(dims, -1)
    losses = []
    for error, var in zip(errors, variance.split(dims)):
        scaled = error.mean(-1) / var.mean().clamp_min(1e-6)
        losses.append(scaled.sum() / valid.shape[0])
    return torch.stack(losses)


class TriLatentUpdates:
    def __init__(self, policy, world, decoders, failure, mdp, motion, normalize_xi, args):
        self.policy, self.world, self.decoders, self.failure = policy, world, decoders, failure
        self.mdp, self.motion, self.normalize_xi, self.args = mdp, motion, normalize_xi, args
        self.world_step = torch.compile(world.step_latent)
        self.direct = policy.direct_body
        self.expanded = policy.variant != "original"
        self.mirror = None
        self.imagine_step = torch.compile(self._imagine_expanded if self.expanded else self._imagine_step)
        if self.expanded and args.tri_actor_input == "reencoded":
            self.reencode_actor_input = torch.compile(self._reencode_actor_input)
        self.diagnostic_features = torch.compile(self._diagnostic_features)
        self.reconstruction = torch.compile(decoders.sensor_losses if self.direct else decoders.losses)
        if self.direct:
            self.direct_step = torch.compile(self._direct_step)
        self.metrics = torch.zeros(7 if self.direct else 9 if self.expanded else 6, device=next(world.parameters()).device)
        self.wrist = None
        if getattr(args, "wrist_sampling", "native") != "native":
            from .wrist_replay import WristReplay
            self.wrist = WristReplay(self)

    def _imagine_step(self, S, history, current, z, previous, frame, xi, xi_n, goal):
        a = self.policy.act_encoded(history, z.detach(), privileged(current, goal)).clamp(-20, 20)
        S1, _, z1 = self.world.step_latent(S, a, previous, xi_n, self.motion.scene(frame), z)
        frame1 = frame + 1
        o1 = self.mdp.add_noise(self.mdp.obs(S1, a, xi, frame1))
        return S1, a, torch.cat((history[:, 1:], o1[:, None, :BODY]), 1), o1, z1, frame1

    def _imagine_expanded(self, S, wm_latent, actor_input, previous, xi_n, scene, next_reference):
        a = run_mlp(self.policy.actor, actor_input).clamp(-20, 20)
        S1, _, z1 = self.world.step_latent(S, a, previous, xi_n, scene, wm_latent, next_reference)
        return S1, a, z1

    def _direct_step(self, S, z, features, latest, previous, xi_n, scene, reference):
        raw = self.policy.command(features, latest)
        action = raw.clamp(-20, 20)
        state, _, next_z = self.world.step_latent(S, action, previous, xi_n, scene, z, reference)
        return state, action, next_z, raw.detach()

    def _reencode_actor_input(self, S, history, action, xi, frame, goal, wm_latent):
        observation = self.mdp.add_noise(self.mdp.obs(S, action, xi, frame))
        history = torch.cat((history[:, 1:], observation[:, None, :BODY]), 1)
        body, priv = self.policy.vectors(history, privileged(observation, goal))
        depth_dim = self.policy.latent_dims[-2]
        offset = 0 if self.policy.direct_body else self.policy.latent_dims[0]
        depth = wm_latent[:, offset:offset + depth_dim].detach()
        return history, torch.cat((body, depth, priv), -1)

    @torch.no_grad()
    def direct_window(self, w, targets):
        """Apply the same orientation to every field before encoding. Odd image rows arrive pre-rendered."""
        a, pi = self.args, self.policy
        f, mirror = w["f"], self.mirror
        scene = self.motion.scene(f[:, 0])
        g0 = self.motion.goal(f[:, 0], a.goal_frames)
        goals = self.motion.goal((f + 1).flatten(), a.goal_frames).view(*f.shape, -1)
        if mirror is not None:
            for key, transform in (("s", mirror.flat_state), ("a", mirror.joints), ("a_prev", mirror.joints),
                                   ("xi", mirror.xi), ("contact", lambda x: x.index_select(-1, mirror.contact_perm))):
                w[key][1::2] = transform(w[key][1::2])
            w["relative0"][1::2] *= mirror.rotation6
            scene = scene.clone()
            scene[1::2] = mirror.box_scene(scene[1::2])
            g0[1::2] = mirror.goal(g0[1::2])
            goals[1::2] = mirror.goal(goals[1::2])
            if targets:
                w["s1"][1::2] = mirror.flat_state(w["s1"][1::2])
                w["relative1"][1::2] *= mirror.rotation6
        state = carry_state(w["s"][:, 0])
        priv0 = torch.cat((w["relative0"], box_features(state, scene)[:, 1:], g0), -1)
        z = pi.encode_all(None, w["depth0"], priv0)
        ref = pi.normalize_goal(goals)
        if not targets:
            return state, scene, z, ref
        scenes = scene[:, None].expand(-1, f.shape[1], -1)
        box = box_features(carry_state(w["s1"]), scenes)[..., 1:]
        priv = torch.cat((w["relative1"], box, goals), -1).flatten(0, 1)
        images = w["depth1"].flatten(0, 1)
        target = torch.cat([pi.encode_all(None, d, x) for d, x in
                            zip(images.split(a.depth_chunk), priv.split(a.depth_chunk))]).view(*f.shape, -1)
        variance = self.world.update_latent_stats(target, z, w["mask"])
        return state, scene, z, ref, target, variance

    @torch.no_grad()
    def _latent_targets(self, w):
        a, policy = self.args, self.policy
        images = w["depth1"].flatten(0, 1)
        if not self.expanded:
            z = policy.encode_depth(w["depth0"])
            targets = torch.cat([policy.encode_depth(x) for x in images.split(a.depth_chunk)])
            targets = targets.reshape(*w["f"].shape, -1)
            self.world.update_visual_stats(targets, z, w["mask"])
            return z, targets, targets.var((0, 1), unbiased=False), None

        f0, f1 = w["f"][:, 0], w["f"].flatten() + 1
        history = w["measured_history"]
        obs0 = self.mdp.with_box_features(history[:, -1], carry_state(w["s"][:, 0]), f0)
        x0 = privileged(obs0, self.motion.goal(f0, a.goal_frames))
        z = policy.encode_all(history[..., :BODY], w["depth0"], x0)

        # Slide the actual collected history, appending the pre-reset measurement of each transition.
        samples = torch.cat((history[:, 1:, :BODY], w["measured1"][..., :BODY]), 1)
        bodies = samples.unfold(1, a.hist, 1).transpose(-1, -2).flatten(0, 1)
        goals = self.motion.goal(f1, a.goal_frames)
        obs1 = self.mdp.with_box_features(w["measured1"].flatten(0, 1), carry_state(w["s1"].flatten(0, 1)), f1)
        priv = privileged(obs1, goals)
        chunks = zip(bodies.split(a.depth_chunk), images.split(a.depth_chunk), priv.split(a.depth_chunk))
        targets = torch.cat([policy.encode_all(body, depth, x) for body, depth, x in chunks])
        targets = targets.reshape(*w["f"].shape, -1)
        variance = self.world.update_latent_stats(targets, z, w["mask"])
        return z, targets, variance, policy.normalize_goal(goals).reshape(*w["f"].shape, -1)

    def _diagnostic_features(self, S, frames, xi_n, goal):
        return torch.cat((self.mdp.critic_features(S, frames, xi_n), goal), -1)

    def _failure_update(self, w, preds, optimizer):
        with torch.no_grad():
            stride = 2 if self.mirror is not None else 1
            select = slice(0, min(512 * stride, len(w["f"])), stride)
            frame = w["f"][select].flatten() + 1
            goal = self.motion.goal(frame, self.args.goal_frames)
            xi = self.normalize_xi(w["xi"][select].flatten(0, 1))
            predicted = tuple(t[select].detach().flatten(0, 1) for t in preds)
            x = self.diagnostic_features(carry_state(w["s1"][select].flatten(0, 1)), frame, xi, goal)
            xhat = self.diagnostic_features(predicted, frame, xi, goal)
            self.failure.norm.update(x)
            label = w["term"][select].flatten().float()
            weight = w["mask"][select].flatten()
        loss = F.binary_cross_entropy_with_logits(self.failure(x), label, reduction="none")
        loss = loss + F.binary_cross_entropy_with_logits(self.failure(xhat), label, reduction="none")
        loss = (loss * weight).sum() / weight.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.failure.parameters(), 1.)
        optimizer.step()
        return loss.detach() * .5

    def fit(self, buffer, wm_error, optimizer, wm_params, fail_optimizer):
        a = self.args
        w = buffer.sample_windows(a.wm_batch, a.wm_window, a.hist if self.expanded and not self.direct else 0, include_indices=self.wrist is not None)
        scene = self.motion.scene(w["f"][:, 0])
        valid = w["mask"]
        images = w["depth1"].flatten(0, 1)
        if self.direct:
            S, scene, z, references, targets, variance = self.direct_window(w, targets=True)
        else:
            S = carry_state(w["s"][:, 0])
            z, targets, variance, references = self._latent_targets(w)
        with torch.no_grad():
            xi_windows = self.normalize_xi(w["xi"])
        states, logits, latents = [], [], []
        for j in range(a.wm_window):
            ref = references[:, j] if self.expanded else None
            S, contact, z = self.world_step(S, w["a"][:, j], w["a_prev"][:, j], xi_windows[:, j], scene, z, ref)
            states.append(S)
            logits.append(contact)
            latents.append(z)
        preds = tuple(torch.stack(xs, 1) for xs in zip(*states))
        phys, err_last = wm_error(preds, w["s1"], valid, scene)
        logit = torch.stack(logits, 1)
        bce = F.binary_cross_entropy_with_logits(logit, w["contact"].float(), reduction="none")
        if self.wrist is not None:
            contact_loss = self.wrist.loss(buffer, w["age"], w["env"], bce, valid, scene)
        else:
            contact_loss = ((bce[..., :2].sum(-1) + bce[..., 2:].sum(-1) * scene[:, :1]) * valid).sum() / a.wm_batch
        dims = self.policy.latent_dims if self.expanded else (z.shape[-1],)
        losses = scaled_latent_losses(torch.stack(latents, 1), targets, variance, valid, dims)
        z_loss = losses.sum() / 3 if self.direct else losses.mean()
        if self.direct:
            n = len(w["clean1"])
            with torch.no_grad():
                real, _ = buffer.sample_starts(n, 1, with_depth=False)
                clean = self.mdp.obs(carry_state(real["s"]), real["a_prev"], real["xi"], real["f"])
                goal = self.motion.goal(real["f"], a.goal_frames)
                clean_priv = privileged(clean, goal)
                noisy_priv = torch.cat((real["relative"], clean_priv[:, 6:]), -1)
            priv, depth = self.reconstruction(self.policy, noisy_priv, clean_priv,
                                              w.get("recon_depth", images[:n]), w["clean1"])
            recon = priv + depth
        else:
            with torch.no_grad():
                n = w["clean1"].shape[0]
                s, h = buffer.sample_starts(n, a.hist, with_depth=False)
                clean_hist = self.mdp.obs(carry_state(h["s"]), h["a_prev"], h["xi"], h["f"])
                measured = torch.cat((h["measured"][:, -1], clean_hist[:, -1, 99:]), -1)
                goal = self.motion.goal(s["f"], a.goal_frames)
            body, priv, depth = self.reconstruction(self.policy, h["measured"][..., :BODY], clean_hist[..., :BODY],
                privileged(measured, goal), privileged(clean_hist[:, -1], goal), images[:n], w["clean1"])
            recon = body + priv + depth
        total = phys + .1 * contact_loss + z_loss + recon
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        nn.utils.clip_grad_norm_(wm_params, 1.)
        optimizer.step()
        failure = self._failure_update(w, preds, fail_optimizer)
        logged = losses.detach() * a.wm_batch / valid.sum().clamp_min(1) if self.expanded else losses.detach() / a.wm_window
        metrics = torch.stack((priv.detach(), depth.detach(), logged.mean(), contact_loss.detach() / a.wm_window, failure))
        if not self.direct:
            metrics = torch.cat((body.detach().view(1), metrics))
        if self.expanded:
            metrics = torch.cat((metrics, logged))
        self.metrics.copy_(metrics)
        mask = valid[:, -1]
        return total.detach() / a.wm_window, (err_last.detach() * mask).sum() / mask.sum().clamp_min(1)
