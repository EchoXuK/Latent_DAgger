"""Real-image supervision and differentiable imagination for the three-latent carry task."""

import torch
from torch import nn
from torch.nn import functional as F

from .box_carry import STAGES, TABLE_HALF_SIZE, box_features
from .cmd_gen import mirror_cmd
from .mdp import unflatten_state
from .networks import run_mlp
from .tri_latent import (
    BODY, DEPTH_GEOMETRY_METRICS, P2_VARIANT, REL_ROOT_FRAMES, command_alignment, command_aux_loss,
    depth_geometry_errors, depth_latent_cosine, masked_mean, privileged,
)

COMMAND_METRICS = ("cmd_loss", "latent_loss", "cosine", "action_rms", "cmd_aux_loss", "cmd_grad_norm")


def command_parameters(policy, decoders):
    modules = (policy.cmd_encoder, decoders.cmd_aux_head)
    if policy.causal_carry:
        modules += (policy.cmd_ln,)
    if policy.predict_rel_root:
        modules += (policy.hat_rel,)
    return tuple(p for module in modules for p in module.parameters())


def frozen_command_modules(policy, decoders):
    modules = (policy.depth_encoder, policy.priv_encoder, decoders.priv, decoders.depth)
    if policy.causal_carry:
        modules += (policy.depth_ln, policy.priv_ln, decoders.depth_box_head)
    return modules


def validate_command_optimizers(policy, teacher, decoders, *, opt_cmd, opt_wm, opt_pi, opt_v, opt_fail):
    frozen = tuple(p for module in (teacher, *frozen_command_modules(policy, decoders)) for p in module.parameters())
    if teacher.training or any(p.requires_grad for p in frozen):
        raise ValueError("Command distillation requires a frozen teacher and frozen backbone")
    seen = {id(p) for p in frozen}
    for name, optimizer in (("cmd", opt_cmd), ("wm", opt_wm), ("pi", opt_pi), ("v", opt_v), ("fail", opt_fail)):
        params = [p for group in optimizer.param_groups for p in group["params"]]
        ids = {id(p) for p in params}
        if len(ids) != len(params) or seen.intersection(ids):
            raise ValueError(f"Optimizer {name} overlaps a frozen module or another parameter group")
        if name == "cmd" and ids != {id(p) for p in command_parameters(policy, decoders)}:
            raise ValueError("The command optimizer must own exactly the command modules")
        seen.update(ids)


def load_with_added_modules(module, weights, new_prefixes):
    expected = {key for key in module.state_dict() if key.startswith(new_prefixes)}
    missing, unexpected = module.load_state_dict(weights, strict=False)
    if set(missing) != expected or unexpected:
        raise ValueError(f"Invalid teacher weights for {type(module).__name__}: missing {missing}, unexpected {unexpected}")


def load_shadow_teacher(source, policy, teacher, decoders, world, critic, failure, *, conditional_critic=False):
    # A full P2 teacher optimizes encoders and decoders alongside the WM (two Adam
    # groups). Command training owns only WM parameters. Keep its fresh optimizer.
    args = source["args"]
    if (args.get("task"), args.get("tri_variant"), args.get("student_mode", "off")) != ("box_carry", policy.variant, "off"):
        raise ValueError(f"--teacher_ckpt must use pretrained {policy.variant} box-carry weights")
    if not {"wm", "decoders", "fail_head", "critic"}.issubset(source):
        raise ValueError("--teacher_ckpt needs a full teacher checkpoint")
    teacher.load_state_dict(source["pi"])
    load_with_added_modules(policy, source["pi"], ("cmd_encoder.", "cmd_norm.", "cmd_ln.", "hat_rel."))
    new_heads = ("cmd_aux_head.",) if policy.causal_carry else ("cmd_aux_head.", "depth_box_head.")
    load_with_added_modules(decoders, source["decoders"], new_heads)
    world.load_state_dict(source["wm"])
    if conditional_critic:
        critic.load_unconditional(source["critic"])
    else:
        critic.load_state_dict(source["critic"])
    failure.load_state_dict(source["fail_head"])


def wm8_batch_stats(err_last, valid, student, in_domain):
    """Mean and nonempty indicator per domain, using the same last transition."""
    mask = valid[:, -1].bool()
    inside = mask & (~student[:, -1] | in_domain[:, -1])
    masks = torch.stack((mask, inside))
    counts = masks.sum(1)
    totals = torch.where(masks, err_last.detach(), 0.).sum(1)
    return torch.stack((totals / counts.clamp_min(1), counts > 0), 1).flatten()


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
    def __init__(self, policy, world, decoders, failure, mdp, motion, normalize_xi, args, *, teacher=None, command_scale=None):
        self.policy, self.world, self.decoders, self.failure = policy, world, decoders, failure
        self.mdp, self.motion, self.normalize_xi, self.args = mdp, motion, normalize_xi, args
        self.world_step = torch.compile(world.step_latent)
        if policy.causal_carry:
            self.world_contact_step = torch.compile(world.step_carry)
        self.direct = policy.direct_body
        self.expanded = policy.variant != "original"
        self.mirror = None
        self.imagine_step = torch.compile(self._imagine_expanded if self.expanded else self._imagine_step)
        if self.expanded and args.tri_actor_input == "reencoded":
            self.reencode_actor_input = torch.compile(self._reencode_actor_input)
        self.diagnostic_features = torch.compile(self._diagnostic_features)
        self.reconstruction = torch.compile(decoders.sensor_losses if self.direct else decoders.losses)
        self.priv_reconstruction = torch.compile(decoders.priv_loss) if decoders.geometry_supervision else None
        self.teacher = teacher
        self.model_b_alternating = policy.variant == P2_VARIANT and getattr(args, "student_mode", None) == "alternating"
        self.command_scale = command_scale
        if teacher is not None or decoders.geometry_supervision:
            self.depth_supervision = torch.compile(self._depth_supervision)
            self.depth_metrics = next(world.parameters()).new_zeros(2 * len(DEPTH_GEOMETRY_METRICS) + 1)
        if teacher is not None or self.model_b_alternating:
            # P2 uses the outer update CUDA graph. Keep CNN and MLP kernels separate from Inductor fusion.
            self.command_supervision = self._command_supervision if policy.causal_carry else torch.compile(self._command_supervision)
            self.world_params = tuple(world.parameters())
            self.geometry_params = () if policy.causal_carry else tuple(decoders.depth_box_head.parameters())
            self.command_metrics = command_scale.new_zeros(len(COMMAND_METRICS))
            self.command_nonfinite = command_scale.new_zeros((), dtype=torch.long)
            self.depth_cosine = command_scale.new_zeros(())
        elif policy.causal_carry:
            self.world_clip_params = tuple(world.parameters())
            self.priv_clip_params = tuple(
                p for module in (policy.priv_encoder, policy.priv_ln, decoders.priv) for p in module.parameters()
            )
            depth_modules = (policy.depth_encoder, policy.depth_ln, decoders.depth)
            if decoders.geometry_supervision:
                depth_modules += (decoders.depth_box_head,)
            self.depth_clip_params = tuple(p for module in depth_modules for p in module.parameters())
        if self.direct:
            self.direct_step = torch.compile(self._direct_step)
            if getattr(args, "student_mode", None) == "alternating":
                if self.model_b_alternating:
                    self.alternating_step = torch.compile(self._causal_alternating_step)
                    self.student_step = torch.compile(self._causal_student_step)
                else:
                    self.alternating_step = torch.compile(self._alternating_step)
                self.alternating_observation = torch.compile(self._alternating_observation)
        metric_count = 6 if policy.causal_carry else 7 if self.direct else 9 if self.expanded else 6
        self.metrics = torch.zeros(metric_count, device=next(world.parameters()).device)
        if self.model_b_alternating:
            self.wm8_stats = self.metrics.new_zeros(4)
        self.wrist = None
        if getattr(args, "wrist_sampling", "native") != "native":
            from .wrist_replay import WristReplay
            self.wrist = WristReplay(self)

    def validate_wm_clip_params(self, wm_params):
        if self.teacher is None and self.policy.causal_carry and not self.model_b_alternating:
            grouped = self.world_clip_params + self.priv_clip_params + self.depth_clip_params
            grouped_ids = {id(p) for p in grouped}
            if len(grouped_ids) != len(grouped) or len(wm_params) != len(grouped) or grouped_ids != {id(p) for p in wm_params}:
                raise ValueError("Causal world-model gradient groups must cover the optimizer parameters exactly once")

    def _clip_wm_gradients(self, wm_params):
        if self.teacher is not None or self.model_b_alternating:
            nn.utils.clip_grad_norm_(self.world_params, 1.)
            if self.geometry_params:
                nn.utils.clip_grad_norm_(self.geometry_params, 1.)
        elif self.policy.causal_carry:
            nn.utils.clip_grad_norm_(self.world_clip_params, 1.)
            nn.utils.clip_grad_norm_(self.priv_clip_params, 1.)
            nn.utils.clip_grad_norm_(self.depth_clip_params, 1.)
        else:
            nn.utils.clip_grad_norm_(wm_params, 1.)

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
        if self.policy.causal_carry:
            state = self.world.step(S, action, previous, xi_n, scene)
            with torch.no_grad():
                next_z = self.world.step_depth(S, state, scene, z)
        else:
            state, _, next_z = self.world.step_latent(S, action, previous, xi_n, scene, z, reference)
        return state, action, next_z, raw.detach()

    def _alternating_step(self, S, z, history, priv, cmd, previous, xi_n, scene, reference, use_student):
        # The world model predicts depth in the shared, frozen Model A encoder's coordinates.
        depth = z[:, :self.policy.latent_dims[-2]].detach()
        raw = self.policy.act_dual(history, depth, priv, cmd, use_student)
        action = raw.clamp(-20, 20)
        with torch.no_grad():
            oracle = self.teacher.act_encoded(history, depth, priv).clamp(-20, 20)
        state, contact, next_z = self.world.step_latent(S, action, previous, xi_n, scene, z, reference)
        return state, action, next_z, contact.sigmoid(), oracle

    def _causal_transition(self, state, action, previous, xi_n, scene, depth):
        next_state, contact = self.world.step_carry(state, action, previous, xi_n, scene)
        next_depth = self.world.step_depth(tuple(s.detach() for s in state),
                                           tuple(s.detach() for s in next_state), scene, depth)
        return next_state, action, next_depth, contact.sigmoid()

    def _causal_alternating_step(self, S, z, history, priv, cmd, previous, xi_n, scene, use_student, alpha_d,
                                 *, with_oracle):
        depth = z.detach()
        action = self.policy.act_dual(history, depth, priv, cmd, use_student, alpha_d, depth_dropout=True).clamp(-20, 20)
        oracle = None
        if with_oracle:
            with torch.no_grad():
                oracle = self.teacher.act_encoded(history.detach(), depth, priv.detach()).clamp(-20, 20)
        return (*self._causal_transition(S, action, previous, xi_n, scene, depth), oracle)

    def _causal_student_step(self, S, depth, history, cmd, previous, xi_n, scene, alpha_d):
        action = self.policy.command_encoded(history, depth, cmd, alpha_d).clamp(-20, 20)
        return self._causal_transition(S, action, previous, xi_n, scene, depth)

    def _alternating_observation(self, state, history, action, xi, frame, goal):
        observation = self.mdp.add_noise(self.mdp.obs(state, action, xi, frame))
        history = torch.cat((history[:, 1:], observation[:, None, :history.shape[-1]]), 1)
        return history, self.policy.privileged(observation, goal) if goal is not None else None

    def _reencode_actor_input(self, S, history, action, xi, frame, goal, wm_latent):
        observation = self.mdp.add_noise(self.mdp.obs(S, action, xi, frame))
        pi = self.policy
        history = torch.cat((history[:, 1:], observation[:, None, :pi.body_dim]), 1)
        depth_dim = pi.latent_dims[-2]
        offset = 0 if pi.direct_body else pi.latent_dims[0]
        depth = wm_latent[:, offset:offset + depth_dim].detach()
        return history, pi.actor_features(history, depth, pi.privileged(observation, goal), depth_dropout=True)

    @torch.no_grad()
    def direct_window(self, w, targets):
        """Apply the same orientation to every field before encoding. Odd image rows arrive pre-rendered."""
        a, pi = self.args, self.policy
        f, mirror = w["f"], self.mirror
        scene = self.motion.scene(f[:, 0])
        if not pi.causal_carry:
            g0 = self.motion.goal(f[:, 0], a.goal_frames)
            goals = self.motion.goal((f + 1).flatten(), a.goal_frames).view(*f.shape, -1)
        if mirror is not None:
            present = scene[1::2, :1].bool()
            w["s"][1::2] = mirror.flat_state(w["s"][1::2], present)
            for key, transform in (("a", mirror.joints), ("a_prev", mirror.joints), ("xi", mirror.xi),
                                   ("contact", lambda x: x.index_select(-1, mirror.contact_perm))):
                w[key][1::2] = transform(w[key][1::2])
            scene = scene.clone()
            scene[1::2] = mirror.box_scene(scene[1::2])
            if not pi.causal_carry:
                g0[1::2] = mirror.goal(g0[1::2])
                goals[1::2] = mirror.goal(goals[1::2])
                w["relative0"][1::2] *= mirror.rotation6
            if targets:
                w["s1"][1::2] = mirror.flat_state(w["s1"][1::2], present)
                if not pi.causal_carry:
                    w["relative1"][1::2] *= mirror.rotation6
        state = carry_state(w["s"][:, 0])
        if pi.causal_carry:
            if not targets:
                return state, scene, None, None
            z = pi.encode_depth(w["depth0"])
            images = w["depth1"].flatten(0, 1)
            target = torch.cat([pi.encode_depth(chunk) for chunk in images.split(a.depth_chunk)]).view(*f.shape, -1)
            norm_mask = (~w["is_student"] | w["in_teacher_domain"]) if self.model_b_alternating else None
            variance = self.world.update_latent_stats(target, z, w["mask"], norm_mask)
            return state, scene, z, None, target, variance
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
        norm_mask = ~w["is_student"] if "is_student" in w else None
        variance = self.world.update_latent_stats(target, z, w["mask"], norm_mask)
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
            norm_mask = ~w["is_student"][select].flatten() if "is_student" in w else None
            self.failure.norm.update(x, norm_mask)
            label = w.get("track_term", w["term"])[select].flatten().float()
            weight = w["mask"][select].flatten()
        loss = F.binary_cross_entropy_with_logits(self.failure(x), label, reduction="none")
        loss = loss + F.binary_cross_entropy_with_logits(self.failure(xhat), label, reduction="none")
        loss = (loss * weight).sum() / weight.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.failure.parameters(), 1.)
        optimizer.step()
        return loss.detach() * .5

    def _depth_supervision(self, depth, clean_depth, box, visible, foreground, table_visible, pelvis_z, ankle_z, is_place):
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.teacher is None):
            z = self.policy.encode_depth(depth)
            if self.teacher is not None:
                self.depth_cosine.copy_(F.cosine_similarity(z, self.teacher.encode_depth(depth)).mean())
            pixels = (self.decoders.reconstruct_depth(z) - clean_depth.float()).abs()
            weight = 1 + foreground.float() * (4.0 / 255)
            weighted_pixels = (weight * pixels).sum() / weight.sum()
        pred = run_mlp(self.decoders.depth_box_head, z)
        errors, valid = depth_geometry_errors(
            pred, box, visible, table_visible, pelvis_z, ankle_z, is_place, TABLE_HALF_SIZE[2],
        )
        geometry = masked_mean(errors, valid)
        weights = geometry.new_tensor((1., 1., .1, 1., 1.))
        self.depth_metrics.copy_(torch.cat((geometry.detach(), valid.sum(0).float(), weighted_pixels.detach()[None])))
        depth_l1 = pixels.mean() if self.teacher is not None else weighted_pixels
        return depth_l1, (geometry * weights).sum()

    def _command_supervision(self, body, depth, cmd, priv, box, visible, contact, contact_valid, sample_mask=None,
                             alpha_d=None):
        if sample_mask is not None:
            # Use fixed shapes for capture and keep invalid student inputs out of the teacher and its gradients.
            body, depth, cmd, priv, box = (
                torch.where(sample_mask.view(-1, *([1] * (x.ndim - 1))), x, 0.)
                for x in (body, depth, cmd, priv, box)
            )
            if alpha_d is not None:
                alpha_d = torch.where(sample_mask.view(-1, *([1] * (alpha_d.ndim - 1))), alpha_d, 0.)
        z_b, latent, cosine, action_mse, _ = command_alignment(
            self.policy, self.teacher, body, depth, cmd, priv, self.command_scale,
            shared_depth=self.policy.causal_carry, alpha_d=alpha_d,
        )
        aux = command_aux_loss(run_mlp(self.decoders.cmd_aux_head, z_b), box, visible, contact, contact_valid,
                               sample_mask, cmd=cmd)
        reduce = torch.mean if sample_mask is None else lambda x: masked_mean(x, sample_mask)
        rel = latent.new_zeros(())
        if self.policy.predict_rel_root:
            target = body[:, -REL_ROOT_FRAMES:, BODY:]
            estimate = self.policy.student_relative_root(body, z_b.detach())
            rel = reduce((estimate - target).square().mean((-2, -1)))
        return reduce(latent), reduce(cosine), reduce(action_mse), aux, rel

    def _command_labels(self, sample, mirrored=None):
        f = sample["f"]
        scene = self.motion.scene(f)
        state = sample["s"]
        goal = self.motion.goal(f, self.args.goal_frames)
        if mirrored is not None:
            present = scene[mirrored, 0].bool()
            state[mirrored] = self.mirror.flat_state(state[mirrored], present)
            scene[mirrored] = self.mirror.box_scene(scene[mirrored])
            goal[mirrored] = self.mirror.goal(goal[mirrored])
        box = box_features(carry_state(state), scene)
        if self.policy.causal_carry:
            return box, torch.cat((box[:, 1:], goal), -1)
        return box, torch.cat((sample["relative"], box[:, 1:], goal), -1)

    @torch.no_grad()
    def calibrate_command_scale(self, buffer):
        if self.policy.causal_carry:
            count = 4096
            ages = torch.arange(buffer.size, device=buffer.device)
            rows = buffer._row(ages)
            frame = buffer.data["f"][rows]
            stage = self.motion.clip_stage[self.motion.clip_id[frame]].flatten()
            natural = ~buffer.data["is_student"][rows].flatten() if buffer.with_student else torch.ones_like(stage, dtype=torch.bool)
            strata = [(natural & (stage == i)).nonzero(as_tuple=True)[0] for i in range(len(STAGES))]
            n, extra = divmod(count, len(STAGES))
            quota = [n + (i < extra) for i in range(len(STAGES))]
            counts = [len(ids) for ids in strata]
            if any(available < required for available, required in zip(counts, quota)):
                raise ValueError(f"Insufficient teacher replay for command calibration: {dict(zip(STAGES, counts))}; need {quota}")
            flat = torch.cat([ids[torch.randperm(len(ids), device=buffer.device)[:size]] for ids, size in zip(strata, quota)])
            sample, _ = buffer.starts_at(flat // buffer.N, flat % buffer.N, 1, with_depth=False)
            floor = 0.05
        else:
            count = min(16_384, buffer.size * buffer.N)
            sample, _ = buffer.sample_starts(count, 1, with_depth=False)
            floor = 0.01
        _, priv = self._command_labels(sample)
        z_a = torch.cat([self.teacher.encode_priv(batch) for batch in priv.split(self.args.wm_batch)])
        self.restore_command_scale(z_a.float().std(dim=0, unbiased=False).clamp_min(floor))
        return count

    @torch.no_grad()
    def restore_command_scale(self, scale):
        floor = 0.05 if self.policy.causal_carry else 0.01
        if scale.shape != self.command_scale.shape or not bool((scale.isfinite() & scale.ge(floor)).all()):
            raise ValueError("Invalid command scale in the calibration or checkpoint")
        self.command_scale.copy_(scale)

    @torch.no_grad()
    def measure_depth_cosine(self, depth):
        z_b = self.policy.encode_depth(depth)
        z_a = self.teacher.encode_depth(depth)
        self.depth_cosine.copy_(depth_latent_cosine(z_b, z_a).mean())

    def fit_cmd(self, buffer, optimizer, params, *, teacher_only=False, prepared=False):
        causal = self.policy.causal_carry
        with torch.no_grad():
            w = buffer.sample_commands(self.args.wm_batch, self.args.hist, teacher_only=teacher_only, prepared=prepared)
            if causal:
                # Samples are IID. Assigning odd rows to the mirror keeps tensor shapes fixed for capture.
                mirrored = slice(1, None, 2)
                w["body"][mirrored] = self.mirror.carry_body(w["body"][mirrored])
                w["cmd"][mirrored] = mirror_cmd(w["cmd"][mirrored])
                w["contact0"][mirrored] = w["contact0"][mirrored][..., self.mirror.contact_perm]
                w["depth"][mirrored] = w["mirror_depth"][mirrored]
                w["visible"][mirrored] = w["mirror_visible"][mirrored]
                box, priv = self._command_labels(w, mirrored)
            else:
                box, priv = self._command_labels(w)
            sample_mask = w.get("sample_mask")
            if sample_mask is None and "is_student" in w:
                sample_mask = ~w["is_student"] | w.get("in_teacher_domain", False)
        alpha_d = w.get("depth_gate")
        extra = (alpha_d,) if alpha_d is not None else ()
        latent, cosine, action, auxiliary, rel = self.command_supervision(
            w["body"], w["depth"], w["cmd"], priv, box, w["visible"] & box[:, 0].bool(), w["contact0"], w["ep_step"] > 0,
            sample_mask, *extra,
        )
        if causal:
            loss = latent + self.args.cmd_action_weight * action + 0.25 * auxiliary + 2.0 * rel
        else:
            loss = latent + 8 * action + 0.3 * auxiliary
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(params, 2.0 if causal else 1.0)
        metrics = torch.stack((loss.detach(), latent.detach(), cosine.detach(), action.detach().sqrt(), auxiliary.detach(), grad_norm))
        valid = sample_mask.any() if sample_mask is not None else None
        if causal:
            finite = metrics.isfinite().all()
            self.command_nonfinite.add_((~finite).long())
            valid = finite if valid is None else valid & finite
        if valid is not None and optimizer.defaults.get("fused"):
            # Keep Adam's moments and step counters intact for an empty or non-finite batch.
            optimizer.found_inf = (~valid).float()
            try:
                optimizer.step()
            finally:
                optimizer.found_inf = None
        elif valid is None or bool(valid):
            optimizer.step()
        self.command_metrics.copy_(metrics)
        return ()

    def fit(self, buffer, wm_error, optimizer, wm_params, fail_optimizer):
        a = self.args
        w = buffer.sample_windows(a.wm_batch, a.wm_window, a.hist if self.expanded and not self.direct else 0, include_indices=self.wrist is not None)
        scene = self.motion.scene(w["f"][:, 0])
        valid = w["mask"]
        images = w["depth1"].flatten(0, 1)
        if (self.teacher is not None or self.decoders.geometry_supervision) and not self.model_b_alternating:
            # Match each natural image to its pre-reset next state before mirroring the dynamics batch.
            n = len(w["clean1"])
            f1 = w["f"][:n, 0] + 1
            state = carry_state(w["s1"][:n, 0])
            box = box_features(state, self.motion.scene(f1))
            visible = w["visible1"] & box[:, 0].bool()
            depth_labels = (box, visible, w["foreground1"], w["table_visible1"], state[0][:, 2], w["ankle_height1"],
                            self.motion.place_clips[self.motion.clip_id[f1]])
        if self.direct:
            S, scene, z, references, targets, variance = self.direct_window(w, targets=True)
        else:
            S = carry_state(w["s"][:, 0])
            z, targets, variance, references = self._latent_targets(w)
        with torch.no_grad():
            xi_windows = self.normalize_xi(w["xi"])
        states, logits, latents = [], [], []
        for j in range(a.wm_window):
            ref = references[:, j] if references is not None else None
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
        dims = self.policy.latent_dims if self.expanded and not self.policy.causal_carry else (z.shape[-1],)
        losses = scaled_latent_losses(torch.stack(latents, 1), targets, variance, valid, dims)
        z_loss = losses.sum() / 3 if self.direct and not self.policy.causal_carry else losses.mean()
        if self.model_b_alternating:
            priv = depth = recon = phys.new_zeros(())
        elif self.teacher is not None:
            depth, recon = self.depth_supervision(w["recon_depth"], w["clean1"], *depth_labels)
            priv = depth.new_zeros(())
        elif self.direct:
            n = len(w["clean1"])
            with torch.no_grad():
                real, _ = buffer.sample_starts(n, 1, with_depth=False)
                clean = self.mdp.obs(carry_state(real["s"]), real["a_prev"], real["xi"], real["f"])
                goal = self.motion.goal(real["f"], a.goal_frames)
                clean_priv = self.policy.privileged(clean, goal)
                noisy_priv = clean_priv if self.policy.causal_carry else torch.cat((real["relative"], clean_priv[:, 6:]), -1)
            reconstruction_images = w.get("recon_depth", images[:n])
            if self.decoders.geometry_supervision:
                priv = self.priv_reconstruction(self.policy, noisy_priv, clean_priv)
                depth, geometry = self.depth_supervision(reconstruction_images, w["clean1"], *depth_labels)
                recon = priv + depth + .25 * geometry
            else:
                priv, depth = self.reconstruction(self.policy, noisy_priv, clean_priv, reconstruction_images, w["clean1"])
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
        contact_weight = .3 if self.policy.variant == P2_VARIANT else .1
        total = phys + contact_weight * contact_loss + z_loss + recon
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        self._clip_wm_gradients(wm_params)
        optimizer.step()
        failure = self._failure_update(w, preds, fail_optimizer) if not self.model_b_alternating else total.new_zeros(())
        logged = losses.detach() * a.wm_batch / valid.sum().clamp_min(1) if self.expanded else losses.detach() / a.wm_window
        metrics = torch.stack((priv.detach(), depth.detach(), logged.mean(), contact_loss.detach() / a.wm_window, failure))
        if not self.direct:
            metrics = torch.cat((body.detach().view(1), metrics))
        if self.expanded:
            metrics = torch.cat((metrics, logged))
        self.metrics.copy_(metrics)
        mask = valid[:, -1]
        if self.model_b_alternating:
            self.wm8_stats.copy_(wm8_batch_stats(err_last, valid, w["is_student"], w["in_teacher_domain"]))
            return total.detach() / a.wm_window, self.wm8_stats[0]
        return total.detach() / a.wm_window, (err_last.detach() * mask).sum() / mask.sum().clamp_min(1)
