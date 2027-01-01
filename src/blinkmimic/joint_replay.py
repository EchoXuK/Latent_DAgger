"""Window-level multiple importance sampling for 16-mode P2 teachers and students."""
import torch

from .networks import contact_mode_id


def window_events(buffer, motion, age, env, k, *, with_aux=False):
    """Use only contacts observed before a reset/cut and exclude externally forced steps."""
    ages = age[:, None] + torch.arange(k, device=age.device)
    rows, prev = buffer._row(ages), buffer._row((ages - 1).clamp_min(0))
    data, col = buffer.data, env[:, None]
    cut = data["cut"][rows, col]
    valid = torch.cat((torch.ones_like(cut[:, :1]), ~cut[:, :-1]), 1).cumprod(1).bool()
    continuous = (ages > 0) & ~data["cut"][prev, col] & (data["ep_step"][rows, col] > 0)
    if "force_active" in data:
        valid &= ~data["force_active"][rows, col]
        continuous &= ~data["force_active"][prev, col]
    boxed = motion.scene(data["f"][rows[:, 0], env])[:, :1].bool()
    contact = data["contact"][rows, col]
    # The mode proposal targets manipulation. Unboxed locomotion still trains via the
    # natural and transition strata, with wrists constrained to 00.
    mode = contact_mode_id(contact, boxed).masked_fill(~(boxed & valid), -1)
    previous = data["contact"][prev, col]
    changed = (contact != previous) & (valid & continuous)[..., None]
    changed[..., 2:] &= boxed[..., None]
    # Eight counts: onset then release, each ordered LF, RF, LW, RW.
    events = torch.cat((changed & contact, changed & ~contact), -1).sum(1).float()
    if with_aux:
        # These targets are invariant to the left/right mirror in direct_window.
        before, after = previous[..., 2:], contact[..., 2:]
        targets = torch.stack((before.any(-1) & ~after.any(-1), (before & ~after).any(-1),
                               ~before.all(-1) & after.all(-1)), -1)
        return mode, events, targets, valid & continuous & boxed
    return mode, events


def mode_counts(mode):
    return (mode[..., None] == torch.arange(16, device=mode.device)).sum(1).float()


def bounded_proposal(scores, cap=8.):
    """Redistribute excess mass over the remaining capacity. Empty strata fall back to uniform."""
    q = scores / scores.sum().clamp_min(1e-12)
    limit = cap / len(q)
    q = q.clamp_max(limit)
    mass = q.sum()
    return q + (limit - q) * ((1. - mass).clamp_min(0.) / (cap - mass))


def bounded_proposal_support(scores, kappa=4.):
    """Cap mass only over positive entries, with a uniform empty fallback."""
    if scores.ndim != 1 or not scores.numel() or not 1 <= kappa < float("inf"):
        raise ValueError("expected a nonempty vector and finite kappa >= 1")
    active = scores > 0
    n = active.sum()
    positive = torch.where(active, scores, 0.)
    p = positive / positive.sum().clamp_min(1e-12)
    limit = torch.where(active, kappa / n.clamp_min(1).to(scores.dtype), 0.)
    v = torch.minimum(p, limit)
    capacity = (limit - v).clamp_min(0.)
    remaining = capacity.sum()
    q = torch.where(remaining > 1e-12,
                    v + (1. - v.sum()).clamp_min(0.) * capacity / remaining.clamp_min(1e-12), v)
    return torch.where(n > 0, q / q.sum().clamp_min(1e-12), torch.full_like(scores, 1. / len(scores)))


def proposals(counts, events, proposal_mode="legacy", proposal_kappa=4., mode_score_mode="rsqrt"):
    # Smooth inverse frequency for occupied modes, equal mass per observed event type.
    freq = counts.sum(0).clamp_min(1)
    score = counts / freq if mode_score_mode == "inv_freq" else counts * freq.rsqrt()
    def bound(x):
        return bounded_proposal_support(x, proposal_kappa) if proposal_mode == "support" else bounded_proposal(x)
    modes = bound(score.sum(-1))
    changes = bound((events / events.sum(0).clamp_min(1)).sum(-1))
    mixture = .5 / len(counts) + .25 * (modes + changes)
    return modes, changes, mixture


def draw(q, n):
    cdf = q.cumsum(0)
    u = torch.rand(n, device=q.device) * cdf[-1]
    return torch.searchsorted(cdf, u, right=True).clamp_max(len(q) - 1)


class JointReplay:
    def __init__(self, batch, k, proposal_mode="legacy", proposal_kappa=4., mode_score_mode="rsqrt",
                 stage34_floor: float = 0.0):
        if (proposal_mode not in ("legacy", "support") or mode_score_mode not in ("rsqrt", "inv_freq")
                or not 1 <= proposal_kappa < float("inf")):
            raise ValueError("invalid JointReplay proposal")
        self.options = proposal_mode, proposal_kappa, mode_score_mode
        if not 0. <= stage34_floor <= .30:
            raise ValueError("stage34_floor must be finite and in [0, 0.30]")
        self.stage34_floor = float(stage34_floor)
        if batch < 8 or batch % 8:
            raise ValueError("joint_importance needs a positive multiple of 8 for even mirror strata")
        self.batch, self.k = batch, k

    @torch.no_grad()
    def sample(self, buffer, motion, *, with_aux=False):
        b = self.batch
        age, env = buffer.window_indices(4 * b, self.k, 0)
        pool = window_events(buffer, motion, age, env, self.k, with_aux=with_aux)
        mode, events = pool[:2]
        modes, changes, mixture = proposals(mode_counts(mode), events, *self.options)
        # Conditional on the unordered IID pool, the prefix is a uniform sample without replacement.
        # Keep it first: depth reconstruction and failure diagnostics use natural starts.
        if self.stage34_floor == 0.:
            picks = torch.cat((torch.arange(b // 2, device=age.device), draw(modes, b // 4), draw(changes, b // 4)))
        else:
            n_nat = b // 2
            n_s34 = min(b // 2, 2 * int(round(b * self.stage34_floor / 2)))
            rem = b - n_nat - n_s34
            n_mode = (rem // 4) * 2
            n_chg = rem - n_mode
            if hasattr(motion, "clip_stage"):
                frames = buffer.data["f"][buffer._row(age), env]
                is_s34 = (motion.clip_stage[motion.clip_id[frames]] >= 3).float()
            else:
                is_s34 = torch.zeros(len(age), device=age.device, dtype=torch.float32)
            s34_q = bounded_proposal_support(is_s34, self.options[1])
            # Weight the mixture by actual draw counts after rounding each stratum to mirror pairs.
            mixture = ((n_nat / b) / len(age) + (n_mode / b) * modes
                       + (n_chg / b) * changes + (n_s34 / b) * s34_q)
            picks = torch.cat((torch.arange(n_nat, device=age.device), draw(modes, n_mode),
                               draw(changes, n_chg), draw(s34_q, n_s34)))
        weights = (len(age) * mixture[picks]).reciprocal()
        selected_age, selected_env = age[picks], env[picks]
        # Materialize only the selected images. These tensors also track the latest CUDA graph replay.
        w = buffer.windows_at(selected_age, selected_env, self.k, natural_count=b // 2)
        w["importance"] = weights[:, None]
        if with_aux:
            w["event_targets"], w["event_valid"] = pool[2][picks], pool[3][picks]
        self.last = mode, events, picks, weights, selected_age, selected_env
        return w

    @torch.no_grad()
    def diagnostics(self, n_envs):
        """Unmirrored counts for the last update. Deduplicate overlapping draws by simulator step."""
        mode, events, picks, weights, age, env = self.last
        selected = mode[picks]
        keys = ((age[:, None] + torch.arange(self.k, device=age.device)) * n_envs + env[:, None]).flatten()
        keys, order = keys.sort()
        unique = torch.cat((torch.ones_like(keys[:1], dtype=torch.bool), keys[1:] != keys[:-1]))
        distinct = selected.flatten()[order].masked_fill(~unique, -1)
        starts = (age * n_envs + env).sort().values
        ratio = (1 + (starts[1:] != starts[:-1]).sum()) / self.batch
        return dict(sampled_wm_updates=1, unique_window_ratio=float(ratio), pool_modes=mode_counts(mode).sum(0).tolist(),
                    drawn_modes=mode_counts(selected).sum(0).tolist(),
                    unique_modes=mode_counts(distinct[None]).sum(0).tolist(),
                    pool_events=events.sum(0).tolist(), drawn_events=events[picks].sum(0).tolist(),
                    weight_min=weights.min().item(), weight_max=weights.max().item(),
                    ess=(weights.sum().square() / weights.square().sum()).item())
