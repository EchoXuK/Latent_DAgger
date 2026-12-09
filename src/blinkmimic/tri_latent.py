"""Three-input carry policy and training-only reconstruction heads."""

import torch
from torch import nn
from torch.nn import functional as F

from . import networks
from .networks import RunningNorm, mlp, run_mlp


BODY = 93
PRIV = 911
GOAL_PRESENCE = 730
PRESENCE = 30 + GOAL_PRESENCE
DEPTH_DIM = 32
GOAL_DIM = PRIV - 30
LATENT_DIMS = {"original": (64, DEPTH_DIM, 128), "expanded": (128, 64, 256), "direct_body": (64, 256)}


def tri_world_kwargs(variant):
    if variant == "direct_body":
        depth, priv = LATENT_DIMS[variant]
        return dict(visual_dim=depth, vector_dims=(0, priv), reference_dim=GOAL_DIM)
    body, depth, priv = LATENT_DIMS[variant]
    if variant == "expanded":
        return dict(visual_dim=depth, vector_dims=(body, priv), reference_dim=GOAL_DIM)
    return dict(visual_dim=depth)


def privileged(obs, goal):
    # The presence flag at obs[99] also appears at goal[730].
    return torch.cat((obs[..., BODY:99], obs[..., 100:], goal), -1)


class TriLatentPolicy(nn.Module):
    def __init__(self, hist=10, variant="original"):
        super().__init__()
        self.hist = hist
        self.variant = variant
        self.latent_dims = LATENT_DIMS[variant]
        self.direct_body = variant == "direct_body"
        depth_dim, priv_dim = self.latent_dims[-2:]
        expanded = variant != "original"
        vector_hidden = [1536, 768] if expanded else [512, 256]
        channels, projection = (48, 64) if expanded else (32, 32)
        self.body_norm = RunningNorm(BODY)
        self.priv_norm = RunningNorm(PRIV)
        self.depth_norm = RunningNorm(18 * 32)
        if self.direct_body:
            from .robot import get_robot
            self.register_buffer("action_scale", torch.tensor(get_robot("g1").action_scale_list()))
        else:
            self.body_encoder = mlp(hist * BODY, vector_hidden, self.latent_dims[0])
        self.priv_encoder = mlp(PRIV, vector_hidden, priv_dim)
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, channels, 3, padding=1), nn.ReLU(), nn.Flatten(),
            nn.Linear(channels * 18 * 32, projection), nn.ReLU(), nn.Linear(projection, depth_dim),
        ).to(memory_format=torch.channels_last)
        actor_hidden = [2048, 1024, 512, 256] if expanded else [512, 256, 128]
        actor_dim = sum(self.latent_dims) + (hist * BODY if self.direct_body else 0)
        self.actor = mlp(actor_dim, actor_hidden, 29)

    @staticmethod
    def _masked_goal(normalized, present):
        return torch.cat((normalized[..., :GOAL_PRESENCE], present, normalized[..., GOAL_PRESENCE + 1:] * present), -1)

    def normalize_goal(self, goal):
        normalized = (goal - self.priv_norm.mean[30:]) / self.priv_norm.std()[30:]
        return self._masked_goal(normalized, goal[..., GOAL_PRESENCE:GOAL_PRESENCE + 1])

    def normalize_priv(self, x):
        y = self.priv_norm(x)
        present = x[..., PRESENCE:PRESENCE + 1]
        return torch.cat((y[..., :6], y[..., 6:30] * present, self._masked_goal(y[..., 30:], present)), -1)

    def encode_depth(self, image):
        d = self.depth_norm(image.float().flatten(1)).view(-1, 1, 18, 32)
        with torch.autocast(d.device.type, dtype=networks.AMP_DTYPE, enabled=networks.AMP_DTYPE is not None):
            return self.depth_encoder(d.contiguous(memory_format=torch.channels_last)).float()

    def encode_priv(self, priv):
        return run_mlp(self.priv_encoder, self.normalize_priv(priv))

    def vectors(self, body, priv):
        history = self.body_norm(body).flatten(1)
        body_features = history if self.direct_body else run_mlp(self.body_encoder, history)
        return body_features, self.encode_priv(priv)

    def command(self, features, latest_body):
        output = run_mlp(self.actor, features)
        if self.direct_body:
            output = output + latest_body[..., :29] / self.action_scale
        return output

    def act_encoded(self, body, depth_latent, priv):
        p, x = self.vectors(body, priv)
        return self.command(torch.cat((p, depth_latent, x), -1), body[:, -1])

    def encode_all(self, body, depth, priv):
        if self.direct_body:
            return torch.cat((self.encode_depth(depth), self.encode_priv(priv)), -1)
        p, x = self.vectors(body, priv)
        return torch.cat((p, self.encode_depth(depth), x), -1)

    def forward(self, body, depth, priv):
        return self.act_encoded(body, self.encode_depth(depth), priv)

    def eval_action(self, body, depth, priv, alive, stats, worlds, check_swap):
        p, x = self.vectors(body, priv)
        z = self.encode_depth(depth)
        raw = self.command(torch.cat((p, z, x), -1), body[:, -1])
        if getattr(stats, "commands", None) is not None:
            stats.add_commands(worlds, raw, alive)
        action = raw.clamp(-20, 20)
        if check_swap:
            # Rotate the live worlds. An ended rollout cannot donate a stale image.
            rank = alive.long().cumsum(0)
            count = rank[-1]
            donor_rank = (rank - 1 + (count // 3).clamp_min(1)) % count.clamp_min(1)
            donor = torch.searchsorted(rank, donor_rank, right=True).clamp_max(len(rank) - 1)
            swapped = self.command(torch.cat((p, z[donor], x), -1), body[:, -1]).clamp(-20, 20)
            stats.add_depth_swap(worlds, (swapped - action).square().mean(-1), alive & (count > 1))
        return action

    @torch.no_grad()
    def update_norms(self, body, depth, priv):
        self.body_norm.update(body)
        self.priv_norm.update(priv)
        self.depth_norm.update(depth.flatten(1))


class ReconstructionHeads(nn.Module):
    def __init__(self, hist, variant="original"):
        super().__init__()
        dims = LATENT_DIMS[variant]
        depth_dim, priv_dim = dims[-2:]
        if variant != "direct_body":
            self.body = mlp(dims[0], [256, 512], hist * BODY)
        self.priv = mlp(priv_dim, [256, 512], PRIV)
        self.depth = nn.Sequential(
            nn.Linear(depth_dim, 32 * 5 * 8), nn.ELU(), nn.Unflatten(1, (32, 5, 8)),
            nn.ConvTranspose2d(32, 32, 3, stride=2, padding=1, output_padding=(0, 1)), nn.ELU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=(1, 1)), nn.ELU(),
            nn.Conv2d(16, 1, 3, padding=1), nn.Sigmoid(),
        ).to(memory_format=torch.channels_last)

    def losses(self, policy, body, clean_body, priv, clean_priv, depth, clean_depth):
        p = run_mlp(policy.body_encoder, policy.body_norm(body).flatten(1))
        body_loss = F.l1_loss(run_mlp(self.body, p), policy.body_norm(clean_body).flatten(1))
        return (body_loss, *self.sensor_losses(policy, priv, clean_priv, depth, clean_depth))

    def sensor_losses(self, policy, priv, clean_priv, depth, clean_depth):
        x = policy.encode_priv(priv)
        pred = run_mlp(self.priv, x)
        tgt = policy.normalize_priv(clean_priv)
        err = (pred - tgt).abs()
        present = clean_priv[:, PRESENCE]
        masked = lambda group: (group.mean(-1) * present).sum() / present.sum().clamp_min(1)
        priv_loss = (err[:, :6].mean() + masked(err[:, 6:30]) + err[:, 30:PRESENCE].mean()
                     + F.binary_cross_entropy_with_logits(pred[:, PRESENCE], present)
                     + masked(err[:, PRESENCE + 1:])) / 5
        z = policy.encode_depth(depth)
        with torch.autocast(z.device.type, dtype=networks.AMP_DTYPE, enabled=networks.AMP_DTYPE is not None):
            image = self.depth(z)
        return priv_loss, F.l1_loss(image.float(), clean_depth.float())
