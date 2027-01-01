"""Window proposals for the optional wrist-contact auxiliary loss. All drawing is GPU-graph compatible."""
import torch
from torch.nn import functional as F

from .mdp import unflatten_state
from .networks import joint_wrist_loss
from .tri_latent import BODY, privileged


def contact_pairs(contact, previous, continuous, valid, boxed):
    """Classes 0=onset, 1=release, 2=holding, 3=free. A negative ID has no observed pair."""
    kind = torch.where(contact, torch.where(previous, 2, 0), torch.where(previous, 1, 3))
    return torch.where((continuous & valid & boxed[:, None])[:, :, None], kind, -1)


def proposal(counts):
    """Conditional law on a uniformly drawn candidate pool, including repeated windows as separate draws."""
    totals = counts.sum(0)
    supported = (totals > 0).float()
    natural = torch.full_like(counts[:, 0], 1.0 / len(counts))
    balanced = (counts / totals.clamp_min(1)).sum(-1) / supported.sum().clamp_min(1)
    q = torch.where(supported.any(), .5 * (natural + balanced), natural)
    frequencies = totals / totals.sum().clamp_min(1)
    tilt = .5 + .5 * supported / (supported.sum().clamp_min(1) * frequencies.clamp_min(1e-12))
    return q, tilt


def wrist_labels(buffer, motion, age, env, k):
    ages = age[:, None] + torch.arange(k, device=age.device)
    rows = buffer._row(ages)
    prev = buffer._row((ages - 1).clamp_min(0))
    envs = env[:, None]
    data = buffer.data
    cut = data["cut"][rows, envs]
    valid = torch.cat((torch.ones_like(cut[:, :1]), ~cut[:, :-1]), 1).cumprod(1).bool()
    if "force_active" in data:
        valid &= ~data["force_active"][rows, envs]
    continuous = (ages > 0) & ~data["cut"][prev, envs] & (data["ep_step"][rows, envs] > 0)
    real = data["contact"][rows, envs, 2:]
    previous = data["contact"][prev, envs, 2:]
    clip = motion.clip_id[data["f"][rows[:, 0], env]]
    boxed = motion.scenes[clip, 0].bool()
    return contact_pairs(real, previous, continuous, valid, boxed), valid, boxed, clip


def occurrences(classes):
    return torch.stack([(classes == k).sum((1, 2)) for k in range(4)], -1).float()


class WristReplay:
    def __init__(self, fit):
        self.fit = fit
        self.mode = fit.args.wrist_sampling
        self.stage = torch.tensor([int(s[:2]) - 1 for s in fit.motion.stages], device=fit.metrics.device)
        # Per-stage/side/category population and drawn counts, crossings prior to overlap deduplication.
        self.tally = torch.zeros(2, 5, 2, 4, device=fit.metrics.device)
        self.diagnostics = torch.zeros(12, device=fit.metrics.device)
        self.last_draw = None
        self.timers = None
        if fit.direct and fit.metrics.is_cuda:
            self.timers = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]

    def _record(self, classes, clips, target):
        stage = self.stage[clips]
        per_side = torch.stack([(classes == c).sum(1) for c in range(4)], -1).float()
        target.index_add_(0, stage, per_side)

    def _record_draw(self, buffer, age, env, pool_age, pool_env, picks, classes, counts, clips,
                     base_class, importance, extra_weight, extra_valid, valid):
        n, k = len(picks), self.fit.args.wm_window
        extra_classes = classes[picks]
        self._record(classes, clips, self.tally[0])
        self._record(extra_classes, clips[picks], self.tally[1])
        # Deduplicate in the recorded hand's coordinates before mirroring or overlapping windows.
        all_age = torch.cat((age[:len(age)-n], pool_age[picks]))
        all_env = torch.cat((env[:len(env)-n], pool_env[picks]))
        all_class = torch.cat((base_class[:len(age)-n], extra_classes))
        changes = (all_class == 0) | (all_class == 1)
        steps = all_age[:, None] + torch.arange(k, device=age.device)
        ids = (steps * buffer.N + all_env[:, None])[:, :, None] * 2 + torch.arange(2, device=age.device)
        sorted_ids = torch.where(changes, ids, -1).flatten().sort().values
        previous = torch.cat((sorted_ids.new_full((1,), -1), sorted_ids[:-1]))
        unique = ((sorted_ids >= 0) & (sorted_ids != previous)).sum()
        self.diagnostics.add_(torch.stack((
            importance.sum(), importance.square().sum(), importance.max(), unique.float(), changes.sum().float(),
            (counts[:, :2].sum(-1) > 0).float().mean(), (counts[picks, :2].sum(-1) > 0).float().mean(),
            extra_valid.float().mean(), valid.float().mean(), importance.new_ones(()),
            (base_class >= 0).sum().float(), (extra_weight * (extra_classes >= 0)).sum(),
        )))

    @torch.no_grad()
    def record_last(self, buffer):
        age, env, pool_age, pool_env, picks = self.last_draw
        k = self.fit.args.wm_window
        base, valid, _, _ = wrist_labels(buffer, self.fit.motion, age, env, k)
        classes, pool_valid, _, clips = wrist_labels(buffer, self.fit.motion, pool_age, pool_env, k)
        counts = occurrences(classes)
        q, tilt = proposal(counts)
        importance = torch.ones_like(q[picks]) if self.mode == "uniform" else 1 / (len(q) * q[picks])
        extra_weight = importance[:, None, None]
        if self.mode == "balanced":
            extra_weight = extra_weight * torch.cat((tilt, tilt.new_ones(1)))[classes[picks]]
        self._record_draw(buffer, age, env, pool_age, pool_env, picks, classes, counts, clips, base,
                          importance, extra_weight, pool_valid[picks], valid)

    def loss(self, buffer, age, env, base_bce, valid, scene):
        fit = self.fit
        args, motion = fit.args, fit.motion
        device = age.device
        k, batch = args.wm_window, len(age)
        n = min(512, batch)
        if self.timers:
            self.timers[0].record()
        with torch.no_grad():
            # Indices only: image/depth histories are materialized exclusively for selected windows.
            pool_age, pool_env = buffer.window_indices(4 * batch, k, 0 if fit.direct else args.hist)
            classes, pool_valid, _, clips = wrist_labels(buffer, motion, pool_age, pool_env, k)
            counts = occurrences(classes)
            q, tilt = proposal(counts)
            natural = torch.full_like(q, 1 / len(q))
            if self.mode == "uniform":
                q = natural
            cumulative = q.cumsum(0)
            picks = torch.searchsorted(cumulative, torch.rand(n, device=device)*cumulative[-1]).clamp_max(len(q)-1)
            importance = natural[picks] / q[picks]
            extra_age, extra_env = pool_age[picks], pool_env[picks]
            extra_classes = classes[picks]
            extra_valid = pool_valid[picks]
            base_class = None
            if not fit.direct or self.mode == "balanced":
                base_class, _, _, _ = wrist_labels(buffer, motion, age, env, k)
            class_weights = torch.cat((tilt, torch.ones(1, device=device)))
            if self.mode != "balanced":
                class_weights = torch.ones_like(class_weights)
            base_weight = class_weights[base_class] if base_class is not None else base_bce.new_ones(())
            extra_weight = importance[:, None, None]
            if self.mode == "balanced":
                extra_weight = extra_weight * class_weights[extra_classes]
            if fit.direct:
                # These graph buffers retain the last actual draw through the log boundary.
                self.last_draw = (age, env, pool_age, pool_env, picks)
            else:
                self._record_draw(buffer, age, env, pool_age, pool_env, picks, classes, counts, clips,
                                  base_class, importance, extra_weight, extra_valid, valid)
            if fit.direct:
                w = buffer.windows_at(extra_age, extra_env, k, wrist_only=True)
                state, scene_aux, z, ref = fit.direct_window(w, targets=False)
                actions, prev = w["a"], w["a_prev"]
                xi = fit.normalize_xi(w["xi"])
                target = w["contact"][..., 2:].float()
                if fit.mirror is not None and self.mode == "balanced":
                    base_weight[1::2] = base_weight[1::2].flip(-1)
                    extra_weight[1::2] = extra_weight[1::2].flip(-1)
            else:
                data = buffer.data
                rows = buffer._row(extra_age[:, None] + torch.arange(k, device=device))
                rows0 = rows[:, 0]
                f = data["f"][rows, extra_env[:, None]]
                scene_aux = motion.scene(f[:, 0])
                history_rows = buffer._history_rows(extra_age, extra_env, args.hist)
                history = data["measured"][history_rows, extra_env[:, None]]
                state = unflatten_state(data["s"][rows0, extra_env], object_state=True)
                current = fit.mdp.with_box_features(history[:, -1], state, f[:, 0])
                z = fit.policy.encode_all(history[..., :BODY], data["depth"][rows0, extra_env],
                                          privileged(current, motion.goal(f[:, 0], args.goal_frames)))
                ref = fit.policy.normalize_goal(motion.goal((f+1).flatten(), args.goal_frames)).reshape(n,k,-1)
                actions = data["a"][rows, extra_env[:, None]]
                prev = data["a_prev"][rows, extra_env[:, None]]
                xi = fit.normalize_xi(data["xi"][rows, extra_env[:, None]])
                target = data["contact"][rows, extra_env[:, None], 2:].float()
        table_args = {}
        if getattr(fit.world, "use_table_meta", False):
            table_args["table_meta"] = fit.window_table_meta(w["f"][:, 0] if fit.direct else f[:, 0])
        outputs = []
        for j in range(k):
            if fit.policy.causal_carry:
                state, contact = fit.step_carry_dynamics(
                    state, actions[:, j], prev[:, j], xi[:, j], scene_aux, compiled=True, **table_args)
            else:
                state, contact, z = fit.step_world_dynamics(
                    state, actions[:, j], prev[:, j], xi[:, j], scene_aux, z, ref[:, j], compiled=True, **table_args)
            outputs.append(contact[:, 2:])
        if fit.world.joint_wrist_contact:
            aux = joint_wrist_loss(torch.stack(outputs, 1), target)
            # Joint CE already covers both wrists. Average their sampling weights once.
            if base_weight.ndim:
                base_weight = base_weight.mean(-1, keepdim=True)
            extra_weight = extra_weight.mean(-1, keepdim=True)
        else:
            aux = F.binary_cross_entropy_with_logits(torch.stack(outputs, 1), target, reduction="none")
        feet = (base_bce[..., :2].sum(-1) * valid).sum()
        main_wrist = (base_bce[..., 2:] * base_weight).sum(-1) * valid * scene[:, :1]
        extra_wrist = (aux * extra_weight).sum(-1) * extra_valid * scene_aux[:, :1]
        loss = (feet + main_wrist[:batch-n].sum() + extra_wrist.sum()) / batch
        if self.timers:
            self.timers[1].record()
        return loss

