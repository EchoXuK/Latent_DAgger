"""Real-image supervision and differentiable imagination for the three-latent carry task."""

import torch
from torch import nn
from torch.nn import functional as F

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
        self.expanded = policy.variant == "expanded"
        self.imagine_step = torch.compile(self._imagine_expanded if self.expanded else self._imagine_step)
        if self.expanded and args.tri_actor_input == "reencoded":
            self.reencode_actor_input = torch.compile(self._reencode_actor_input)
        self.diagnostic_features = torch.compile(self._diagnostic_features)
        self.reconstruction = torch.compile(decoders.losses)
        self.metrics = torch.zeros(9 if self.expanded else 6, device=next(world.parameters()).device)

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

    def _reencode_actor_input(self, S, history, action, xi, frame, goal, wm_latent):
        observation = self.mdp.add_noise(self.mdp.obs(S, action, xi, frame))
        history = torch.cat((history[:, 1:], observation[:, None, :BODY]), 1)
        body, priv = self.policy.vectors(history, privileged(observation, goal))
        body_dim, depth_dim, _ = self.policy.latent_dims
        depth = wm_latent[:, body_dim:body_dim + depth_dim].detach()
        return history, torch.cat((body, depth, priv), -1)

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
            n = min(512, len(w["f"]))
            frame = w["f"][:n].flatten() + 1
            goal = self.motion.goal(frame, self.args.goal_frames)
            xi = self.normalize_xi(w["xi"][:n].flatten(0, 1))
            predicted = tuple(t[:n].detach().flatten(0, 1) for t in preds)
            x = self.diagnostic_features(carry_state(w["s1"][:n].flatten(0, 1)), frame, xi, goal)
            xhat = self.diagnostic_features(predicted, frame, xi, goal)
            self.failure.norm.update(x)
            label = w["term"][:n].flatten().float()
            weight = w["mask"][:n].flatten()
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
        w = buffer.sample_windows(a.wm_batch, a.wm_window, a.hist if self.expanded else 0)
        scene = self.motion.scene(w["f"][:, 0])
        valid = w["mask"]
        images = w["depth1"].flatten(0, 1)
        z, targets, variance, references = self._latent_targets(w)
        with torch.no_grad():
            xi_windows = self.normalize_xi(w["xi"])
        S = carry_state(w["s"][:, 0])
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
        contact_loss = ((bce[..., :2].sum(-1) + bce[..., 2:].sum(-1) * scene[:, :1]) * valid).sum() / a.wm_batch
        dims = self.policy.latent_dims if self.expanded else (z.shape[-1],)
        losses = scaled_latent_losses(torch.stack(latents, 1), targets, variance, valid, dims)
        z_loss = losses.mean()
        with torch.no_grad():
            n = w["clean1"].shape[0]
            s, h = buffer.sample_starts(n, a.hist, with_depth=False)
            clean_hist = self.mdp.obs(carry_state(h["s"]), h["a_prev"], h["xi"], h["f"])
            measured = torch.cat((h["measured"][:, -1], clean_hist[:, -1, 99:]), -1)
            goal = self.motion.goal(s["f"], a.goal_frames)
        body, priv, depth = self.reconstruction(self.policy, h["measured"][..., :BODY], clean_hist[..., :BODY],
            privileged(measured, goal), privileged(clean_hist[:, -1], goal), images[:n], w["clean1"])
        total = phys + .1 * contact_loss + z_loss + body + priv + depth
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        nn.utils.clip_grad_norm_(wm_params, 1.)
        optimizer.step()
        failure = self._failure_update(w, preds, fail_optimizer)
        logged = losses.detach() * a.wm_batch / valid.sum().clamp_min(1) if self.expanded else losses.detach() / a.wm_window
        metrics = torch.stack((body.detach(), priv.detach(), depth.detach(), logged.mean(),
                               contact_loss.detach() / a.wm_window, failure))
        if self.expanded:
            metrics = torch.cat((metrics, logged))
        self.metrics.copy_(metrics)
        mask = valid[:, -1]
        return total.detach() / a.wm_window, (err_last.detach() * mask).sum() / mask.sum().clamp_min(1)
