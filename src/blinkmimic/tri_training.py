"""Real-image supervision and differentiable imagination for the three-latent carry task."""

import torch
from torch import nn
from torch.nn import functional as F

from g1_stand import STATIC_ANCHOR

from .table_geom import SLAB_HZ, mirror_packed_table_meta, pack_table_meta
from .box_carry import BOX_FEATURE_DIM, STAGES, box_features
from .carry_task import zero_move_command
from .cmd_gen import mirror_cmd
from .env import DECIMATION
from .mdp import inv_dim, unflatten_state
from .optim import masked_step, clean_rows, clean_state, StatsTransaction
from .rotations import safe_yaw_mat
from .networks import migrate_critic_v1_to_v2, WorldModel, contact_mode_id, joint_wrist_loss, route_dynamics_actions, run_mlp
from .tri_latent import (
    BODY, DEPTH_GEOMETRY_METRICS, GOAL_DIM, P2_VARIANT, REL_ROOT_FRAMES, command_alignment, command_aux_loss,
    depth_geometry_errors, depth_latent_cosine, masked_mean, p2_contact_options, privileged, strip_rel_root, student_depth,
    corrupt_student_depth, perturb_depth_v4, policy_arch_options, roi_geometry_errors,
)

COMMAND_METRICS = ("cmd_loss", "latent_loss", "cosine", "action_rms", "cmd_aux_loss", "cmd_grad_norm")


class UnifiedCommandGradients:
    """Fixed storage between the captured fit and rollout graphs."""

    def __init__(self, shared):
        self.shared = tuple(shared)
        self.fit = tuple(torch.zeros_like(p) for p in self.shared)
        self.ok = torch.ones((), dtype=torch.bool, device=self.shared[0].device)

    @torch.no_grad()
    def stage(self, valid):
        for p, buf in zip(self.shared, self.fit):
            buf.copy_(torch.where(valid, p.grad, 0.))
            # AdamW skips these parameters entirely in the auxiliary optimizer.
            p.grad = None

    @torch.no_grad()
    def merge(self, alpha, beta):
        for p, buf in zip(self.shared, self.fit):
            if p.grad is None:
                p.grad = buf.mul(alpha)
            else:
                p.grad.mul_(beta).add_(buf, alpha=alpha)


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
    if hasattr(policy, "roi_head"):
        modules += (policy.roi_head,)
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


def checkpoint_xi_slices(source):
    """Pre-layout G1 carry checkpoints used 33 channels. The loader checks both input widths."""
    if "xi_slices" not in source:
        return {"friction": slice(0, 1), "joint_offset": slice(1, 30), "com": slice(30, 33)}
    return {key: slice(start, stop) for key, (start, stop) in source["xi_slices"].items()}


def _xi_dim(slices):
    end = 0
    for sl in sorted(slices.values(), key=lambda sl: sl.start):
        if sl.start != end or sl.stop <= end or sl.step not in (None, 1):
            raise ValueError("xi slices must cover contiguous, non-overlapping columns")
        end = sl.stop
    return end


def remap_xi_input_layer(old_weight: torch.Tensor, target_in: int, prefix_dim: int,
                         old_xi_slices: dict[str, slice], new_xi_slices: dict[str, slice],
                         *, extra_mid_zeros: int = 0, fill: float = 0.) -> torch.Tensor:
    """Map the last axis of a linear weight or norm buffer. Keep the entire suffix after xi."""
    old_end = prefix_dim + _xi_dim(old_xi_slices)
    new_start = prefix_dim + extra_mid_zeros
    new_end = new_start + _xi_dim(new_xi_slices)
    if (min(prefix_dim, extra_mid_zeros) < 0 or old_weight.shape[-1] < old_end
            or old_weight.shape[-1] - old_end != target_in - new_end):
        raise ValueError("incompatible teacher input widths or xi layout")
    if not extra_mid_zeros and old_xi_slices == new_xi_slices:
        return old_weight
    result = old_weight.new_full((*old_weight.shape[:-1], target_in), fill)
    result[..., :prefix_dim] = old_weight[..., :prefix_dim]
    for key, old in old_xi_slices.items():
        new = new_xi_slices.get(key)
        if new is None or new.stop - new.start != old.stop - old.start:
            raise ValueError(f"cannot drop or resize teacher xi field {key}")
        src = slice(prefix_dim + old.start, prefix_dim + old.stop)
        result[..., new_start + new.start:new_start + new.stop] = old_weight[..., src]
    result[..., new_end:] = old_weight[..., old_end:]
    return result


def remap_xi_norm(weights, norm_key, target_in, *layout, extra_mid_zeros=0):
    """Replace mean/variance in a shallow state copy, preserving the scalar count."""
    for name, fill in (("mean", 0.), ("var", 1.)):
        key = f"{norm_key}.{name}"
        weights[key] = remap_xi_input_layer(weights[key], target_in, *layout, extra_mid_zeros=extra_mid_zeros, fill=fill)


def load_warm_start_teacher(source, policy, decoders, world, critic, failure, old_xi_slices, new_xi_slices):
    """Initialize only the teacher networks, leaving optimizers and training counters fresh."""
    args = source.get("args", {})
    if (args.get("task"), args.get("tri_variant"), args.get("student_mode") or "off") != ("box_carry", policy.variant, "off"):
        raise ValueError(f"--warm_start_ckpt requires a {policy.variant} box_carry teacher with student_mode off")
    if not {"pi", "decoders", "wm", "critic", "fail_head"}.issubset(source):
        raise ValueError("--warm_start_ckpt needs a full teacher checkpoint")

    old_dim, new_dim = _xi_dim(old_xi_slices), _xi_dim(new_xi_slices)
    # WM: invariant state, action, [previous action], xi. Only the linear layer
    # also sees the separately normalized box features and any latent suffix.
    wm = dict(source["wm"])
    prefix = wm["in_norm.mean"].numel() - old_dim
    base = inv_dim(world.num_j) + world.num_j
    if (prefix not in (base, base + world.num_j)
            or world.robot_in_dim != base + world.num_j * world.use_prev_action + new_dim):
        raise ValueError("WM action or xi dimensions do not match the teacher layout")
    extra = world.robot_in_dim - new_dim - prefix
    layout = prefix, old_xi_slices, new_xi_slices
    wm["net.0.weight"] = remap_xi_input_layer(wm["net.0.weight"], world.net[0].in_features, *layout,
                                              extra_mid_zeros=extra)
    remap_xi_norm(wm, "in_norm", world.robot_in_dim, *layout, extra_mid_zeros=extra)

    def load_value(module, state):
        # MDP.critic_features + goal: invariant state, joint/body/root errors,
        # relative rotation, xi, box, goal. Student commands follow the goal.
        prefix = module.in_dim - GOAL_DIM - BOX_FEATURE_DIM - new_dim
        layout = prefix, old_xi_slices, new_xi_slices
        weights = dict(state)
        remap_xi_norm(weights, "norm", module.in_dim, *layout)
        weight = weights["net.0.weight"]
        unconditional = (module.conditional and "student_net.0.weight" not in weights
                         and weight.shape[1] == state["norm.mean"].numel())
        width = weight.shape[1] + new_dim - old_dim
        weights["net.0.weight"] = remap_xi_input_layer(weight, width, *layout)
        if "student_net.0.weight" in weights:
            # Leave any legacy command suffix intact for Critic._load_from_state_dict
            # to split into the separate continuous-command normalizer.
            norm_width = weights["student_norm.mean"].numel() + new_dim - old_dim
            remap_xi_norm(weights, "student_norm", norm_width, *layout)
            weights["student_net.0.weight"] = remap_xi_input_layer(
                weights["student_net.0.weight"], weights["student_net.0.weight"].shape[1] + new_dim - old_dim, *layout)
        if module is critic:
            weights = prepare_critic(source, critic, weights)
        if unconditional:
            module.load_unconditional(weights)
        else:
            module.load_state_dict(weights)

    policy.load_state_dict(source["pi"])
    weights = source["decoders"]
    if not hasattr(decoders, "contact_event_head"):
        decoders.load_state_dict({k: v for k, v in weights.items() if not k.startswith("contact_event_head.")})
    elif any(k.startswith("contact_event_head.") for k in weights):
        decoders.load_state_dict(weights)
    else:
        load_with_added_modules(decoders, weights, ("contact_event_head.",))
    # A fresh warm start may add the wrist mixture to an older teacher. Keep
    # strict loading for resumes, partial heads, and checkpoints already using it.
    if (world.wrist_dynamics_head is not None and not args.get("wm_wrist_contact_modes")
            and not any(k.startswith("wrist_dynamics_head.") for k in wm)):
        for key, value in world.wrist_dynamics_head.state_dict().items():
            wm["wrist_dynamics_head." + key] = torch.zeros_like(value)
    lifted = WorldModel.lift_independent_wrist_head_state(wm, world)
    if getattr(world, "prior_head", None) is not None and not any(k.startswith("prior_head.") for k in lifted):
        load_with_added_modules(world, lifted, ("prior_head.",))
    else:
        world.load_state_dict(lifted)
    load_value(critic, source["critic"])
    load_value(failure, source["fail_head"])


def inherit_p2_policy(args, source):
    saved = source.get("args", {})
    for key, enabled in policy_arch_options(source["pi"]).items():
        if key in saved and bool(saved[key]) != enabled:
            raise ValueError(f"checkpoint {key} contradicts its policy weights")
        if getattr(args, key, False) and not enabled:
            raise ValueError(f"--{key} is incompatible with the source policy")
        setattr(args, key, enabled)


def inherit_p2_world(args, source):
    """Use the actual source architecture for a new student or a saved student."""
    saved = source["args"]
    if saved.get("tri_variant") != P2_VARIANT or "wm" not in source:
        raise ValueError("P2 distillation requires a full P2 checkpoint with WM weights")
    options = p2_contact_options(source["wm"])
    for key, enabled in options.items():
        name = "wm_" + key
        if name in saved and saved[name] != enabled:
            raise ValueError(f"checkpoint {name} contradicts its WM weights")
        if getattr(args, name, False) and not enabled and name != "wm_joint_wrist_contact":
            raise ValueError(f"--{name} is incompatible with the source WM")
        # Existing independent wrist heads can be lifted exactly into four logits.
        setattr(args, name, enabled or getattr(args, name, False))
    args.wm_hidden = saved.get("wm_hidden", args.wm_hidden)
    args.wm_structured = saved.get("wm_structured", args.wm_structured)
    if args.wm_joint_contact_modes:
        # The shared P2 presets specify legacy importance sampling.
        if getattr(args, "wrist_sampling", None) in ("uniform", "balanced"):
            raise ValueError("Joint16 students require joint_importance sampling")
        args.wrist_sampling = "joint_importance"


def prepare_critic(source, critic, weights, opt_state=None):
    version = source.get("critic_input_version", 1)
    if version not in (1, 2) or (version == 2) != ("a_prev_norm.mean" in weights):
        raise ValueError("invalid critic_input_version")
    if version == 2 and not critic.prev_action_dim:
        raise ValueError("v2 Critic requires --critic_prev_action")
    masked = source["args"].get("critic_mask_unboxed", False)
    if masked and not critic.mask_unboxed_payload:
        raise ValueError("cannot remove checkpoint Critic payload masking")
    return migrate_critic_v1_to_v2(weights, critic, opt_state=opt_state,
                                   mask_unboxed_payload=critic.mask_unboxed_payload and not masked)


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
    decoder_weights = {k: v for k, v in source["decoders"].items() if not k.startswith("contact_event_head.")}
    if hasattr(decoders, "contact_event_head"):
        new_heads += ("contact_event_head.",)
    load_with_added_modules(decoders, decoder_weights, new_heads)
    world.load_state_dict(WorldModel.lift_independent_wrist_head_state(source["wm"], world))
    weights = prepare_critic(source, critic, source["critic"])
    if conditional_critic:
        critic.load_unconditional(weights)
    else:
        critic.load_state_dict(weights)
    failure.load_state_dict(source["fail_head"])


def wm8_batch_stats(err_last, valid, student, in_domain, importance=None):
    """Mean and nonempty indicator per domain, using the same last transition."""
    mask = valid[:, -1].bool()
    inside = mask & (~student[:, -1] | in_domain[:, -1])
    masks = torch.stack((mask, inside))
    # Correct both the numerator and denominator of each conditional mean.
    weights = masks if importance is None else masks * importance.flatten()
    mass = weights.sum(1)
    totals = (torch.where(masks, err_last.detach(), 0.) * weights).sum(1)
    return torch.stack((totals / mass.clamp_min(1e-8), mass > 0), 1).flatten()


def carry_state(flat):
    return unflatten_state(flat, object_state=True)


def zero_imitation_mask(motion, frame, cmd):
    """Broadcast the starting clip across time for rollouts, or match one command per replay row."""
    clip = motion.clip_id[frame]
    stand = (motion.clip_stage[clip] == 4) & ~motion.is_recovery_stage[clip]
    return stand | zero_move_command(cmd)


def static_dwell_mask(motion, frame, state, cmd):
    """Use the measured velocity and the reference clock, never a history across episode resets."""
    clip = motion.clip_id[frame]
    zero = (motion.clip_stage[clip] == 4) & ~motion.is_recovery_stage[clip]
    cut = motion.commands.zero_start[clip]
    static = cut == motion.clip_start[clip]
    wait = torch.where(static, STATIC_ANCHOR, torch.where(motion.scenes[clip, 0].bool(), 75, 60))
    quiet = (state[:, 7:9].norm(dim=-1) < torch.where(static, .025, .03)) & (state[:, 12].abs() < .06)
    return zero & (frame >= cut + wait) & quiet & (cmd[:, :3].abs() < 1e-4).all(-1)


def zero_command_masks(state, cmd, student, active, stop_active=None):
    """Actor-only start masks. Online stops have no valid walking teacher target."""
    zero = zero_move_command(cmd)
    if stop_active is not None:
        zero = zero | stop_active
    zero = zero & student & active
    calm = zero & (state[2][:, :2].square().sum(-1) < .035**2) & (state[3][:, 2].abs() < .08)
    return zero, calm


def window_drift(start, predicted, calm, valid, *, zero=None):
    """Squared displacement from this imagination start, in time-major rollout order."""
    mask_calm = valid & calm.unsqueeze(0)
    xy0 = start[0][:, :2].detach()
    xy = predicted[0][:, :2].unflatten(0, valid.shape)
    distance_sq = (xy - xy0).square().sum(-1)
    # The trace/acos rotation metric clamps near identity. Use the signed short arc
    # so that tiny yaw offsets remain differentiable and identical headings cost zero.
    u = safe_yaw_mat(start[1].detach())[:, :2, 0]
    v = safe_yaw_mat(predicted[1])[:, :2, 0].unflatten(0, valid.shape)
    cross = u[:, 0] * v[..., 1] - u[:, 1] * v[..., 0]
    dot = (u * v).sum(-1)
    yaw = torch.atan2(torch.where(mask_calm, cross, 0.), torch.where(mask_calm, dot, 1.))
    if zero is None:
        return torch.where(mask_calm, distance_sq, 0.).flatten(), yaw.square().flatten()

    # Decelerating starts get half a horizon to brake before measuring residual drift.
    H = valid.shape[0]
    t_anchor = H // 2
    xy_mid = xy[t_anchor].detach()
    pred_rot = predicted[1].unflatten(0, valid.shape)
    u_mid = safe_yaw_mat(pred_rot[t_anchor].detach())[:, :2, 0]
    t_idx = torch.arange(H, device=valid.device) >= t_anchor
    decel = zero & ~calm
    mask_decel = valid & valid[t_anchor].unsqueeze(0) & decel.unsqueeze(0) & t_idx.unsqueeze(1)
    dist_decel = (xy - xy_mid).square().sum(-1)
    cross_d = u_mid[:, 0] * v[..., 1] - u_mid[:, 1] * v[..., 0]
    dot_d = (u_mid * v).sum(-1)
    yaw_decel = torch.atan2(torch.where(mask_decel, cross_d, 0.), torch.where(mask_decel, dot_d, 1.))
    dist = torch.where(mask_calm, distance_sq, torch.where(mask_decel, dist_decel, 0.)).flatten()
    yaw_sq = torch.where(mask_calm, yaw.square(), torch.where(mask_decel, yaw_decel.square(), 0.)).flatten()
    return dist, yaw_sq


def scaled_latent_losses(prediction, targets, variance, valid, dims, importance=None):
    """One variance-scaled, masked rollout loss per modality, summed over time per start."""
    errors = torch.where(valid[..., None].bool(), prediction - targets, 0.).square().split(dims, -1)
    losses = []
    for error, var in zip(errors, variance.split(dims)):
        scaled = error.mean(-1) / var.mean().clamp_min(1e-6)
        if importance is not None:
            scaled = scaled * importance
        losses.append(scaled.sum() / valid.shape[0])
    return torch.stack(losses)


@torch.no_grad()
def natural_calibration(logits, labels, valid):
    n = len(labels) // 2
    logp = logits[:n].log_softmax(-1)
    truth = logp.gather(-1, labels[:n, :, None]).squeeze(-1)
    brier = logp.exp().square().sum(-1) - 2 * truth.exp() + 1
    mask = valid[:n]
    return {key: (x * mask).sum() / mask.sum().clamp_min(1)
            for key, x in (("natural_nll", -truth), ("natural_brier", brier))}


def mode_anchor_loss(world, hidden, state, next_state, labels, boxed, weighted):
    """One real transition per row, normalized in the same coordinates as _next_state."""
    modes = run_mlp(world.dynamics_head, hidden).unflatten(-1, (16, world.out_dim))
    pred = modes.gather(1, labels.clamp(0, 15)[:, None, None].expand(-1, 1, world.out_dim)).squeeze(1)
    target = world.normalize_targets(world.targets(state, next_state))
    mask = boxed[:, None] | (torch.arange(world.out_dim, device=hidden.device) < world.robot_out_dim)
    mask = mask & ((labels >= 0) & (labels < 16) & (weighted > 0))[:, None]
    error = F.smooth_l1_loss(torch.where(mask, pred, 0.), torch.where(mask, target, 0.), reduction="none")
    return ((error.sum(-1) / mask.sum(-1).clamp_min(1)) * weighted).sum()


def event_loss(head, hidden, targets, weighted, detach):
    logits = head(hidden.detach() if detach else hidden).view_as(targets)
    loss = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none").mean(-1)
    return (loss * weighted).sum() / len(targets)


class TriLatentUpdates:
    student_depth_dropout = 0.
    wm_lag_mode = "legacy"
    action_lag_slice = None
    teacher_foot_contact = False

    def __init__(self, policy, world, decoders, failure, mdp, motion, normalize_xi, args, *, teacher=None, command_scale=None,
                 xi_layout=None):
        self.policy, self.world, self.decoders, self.failure = policy, world, decoders, failure
        self.mdp, self.motion, self.normalize_xi, self.args = mdp, motion, normalize_xi, args
        self.student_depth_dropout = float(getattr(args, "student_depth_dropout", 0.))
        self.depth_inv_weight = float(getattr(args, "depth_inv_weight", .5))
        self.wm_lag_mode = getattr(args, "wm_lag_mode", "legacy")
        self.action_lag_slice = xi_layout.slices.get("action_lag") if xi_layout is not None else None
        if self.action_lag_slice is not None:
            center = xi_layout.center[self.action_lag_slice]
            scale = xi_layout.scale[self.action_lag_slice]
            self.action_lag_zero = (0. - center) / scale
            self.action_lag_full = (float(DECIMATION) - center) / scale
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
        self.supervise_depth = decoders.geometry_supervision or getattr(policy, "v4_depth_encoder", False)
        self.priv_reconstruction = torch.compile(decoders.priv_loss) if self.supervise_depth else None
        self.teacher = teacher
        self.model_b_alternating = policy.variant == P2_VARIANT and getattr(args, "student_mode", None) == "alternating"
        self.freeze_backbones = bool(getattr(args, "freeze_teacher_backbones", False))
        self.detach_wrist_state = (bool(getattr(args, "detach_wrist_state", True))
                                   and not getattr(args, "actor_wrist_geom_grad", False))
        self.joint_calib_metrics = {}
        self.stage_counts = {key: torch.zeros(5, device=next(world.parameters()).device, dtype=torch.float64)
                             for key in ("reset_share", "frame_share", "wm_step_share", "actor_start_share")}
        self.event_params = tuple(decoders.contact_event_head.parameters()) if hasattr(decoders, "contact_event_head") else ()
        self.teacher_foot_contact = (not self.model_b_alternating and getattr(args, "sugar_gait", False))
        self.teacher_wrist_contact = (teacher is None and policy.causal_carry and not self.model_b_alternating
                                      and getattr(world, "joint_wrist_contact", False)
                                      and (getattr(args, "teacher_streak_scale", 0.) > 0. or not self.detach_wrist_state
                                           or getattr(args, "teacher_hold_scale", 0.) > 0.
                                           or getattr(args, "teacher_pd_scale", 0.) > 0.))
        self.command_scale = command_scale
        if teacher is not None or self.supervise_depth:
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
            priv_modules = (decoders.priv,) if self.freeze_backbones else (policy.priv_encoder, policy.priv_ln, decoders.priv)
            self.priv_clip_params = tuple(p for module in priv_modules for p in module.parameters())
            depth_modules = (decoders.depth,) if self.freeze_backbones else (policy.depth_encoder, policy.depth_ln, decoders.depth)
            if not self.freeze_backbones and hasattr(policy, "roi_head"):
                depth_modules += (policy.roi_head,)
            if self.supervise_depth:
                depth_modules += (decoders.depth_box_head,)
            self.depth_clip_params = tuple(p for module in depth_modules for p in module.parameters())
        if self.direct:
            self.direct_step = torch.compile(self._direct_step)
            if getattr(args, "student_mode", None) == "alternating":
                if self.model_b_alternating:
                    # Dynamo caches by code object. Isolate the three command parameter freeze patterns.
                    self.alternating_step = torch.compile(self._causal_alternating_step)
                    self.alternating_step_stage2_bptt = torch.compile(self._causal_alternating_step_stage2_bptt)
                    self.alternating_step_stage3 = torch.compile(self._causal_alternating_step_stage3)
                    self.student_step = torch.compile(self._causal_student_step)
                else:
                    self.alternating_step = torch.compile(self._alternating_step)
                self.alternating_observation = torch.compile(self._alternating_observation)
        metric_count = 6 if policy.causal_carry else 7 if self.direct else 9 if self.expanded else 6
        self.metrics = torch.zeros(metric_count, device=next(world.parameters()).device)
        if self.model_b_alternating:
            self.wm8_stats = self.metrics.new_zeros(4)
        self.wrist = self.joint_replay = None
        if getattr(args, "wrist_sampling", "native") == "joint_importance":
            from .joint_replay import JointReplay
            if not world.joint_contact_modes:
                raise ValueError("joint_importance requires a joint 16-mode world model")
            self.joint_replay = JointReplay(args.wm_batch, args.wm_window,
                                            getattr(args, "joint_replay_proposal", "legacy"),
                                            getattr(args, "joint_replay_kappa", 4.),
                                            getattr(args, "joint_replay_mode_score", "rsqrt"),
                                            stage34_floor=getattr(args, "joint_replay_stage34_floor", 0.0))
        elif getattr(args, "wrist_sampling", "native") != "native":
            from .wrist_replay import WristReplay
            self.wrist = WristReplay(self)

    def validate_wm_clip_params(self, wm_params):
        if self.teacher is None and self.policy.causal_carry and not self.model_b_alternating:
            grouped = self.world_clip_params + self.priv_clip_params + self.depth_clip_params + self.event_params
            grouped_ids = {id(p) for p in grouped}
            if len(grouped_ids) != len(grouped) or len(wm_params) != len(grouped) or grouped_ids != {id(p) for p in wm_params}:
                raise ValueError("Causal world-model gradient groups must cover the optimizer parameters exactly once")

    def _clip_wm_gradients(self, wm_params):
        norms = []

        def clip(params, limit):
            norms.append(nn.utils.clip_grad_norm_(params, limit))

        if self.teacher is not None or self.model_b_alternating:
            clip(self.world_params, 1.)
            if self.geometry_params:
                clip(self.geometry_params, 1.)
        elif self.policy.causal_carry:
            clip(self.world_clip_params, 1.)
            clip(self.priv_clip_params, 1.)
            clip(self.depth_clip_params, 1.)
        else:
            clip(wm_params, 1.)
        if self.event_params:
            # Detached auxiliary gradients must not rescale the world-model update.
            clip(self.event_params, 1.)
        return torch.stack(norms).isfinite().all()

    def _imagine_step(self, S, history, current, z, previous, frame, xi, xi_n, goal, table_meta=None):
        a = self.policy.act_encoded(history, z.detach(), privileged(current, goal)).clamp(-20, 20)
        S1, _, z1 = self.step_world_dynamics(S, a, previous, xi_n, self.motion.scene(frame), z, table_meta=table_meta)
        frame1 = frame + 1
        o1 = self.mdp.add_noise(self.mdp.obs(S1, a, xi, frame1))
        return S1, a, torch.cat((history[:, 1:], o1[:, None, :BODY]), 1), o1, z1, frame1

    def _imagine_expanded(self, S, wm_latent, actor_input, previous, xi_n, scene, next_reference, table_meta=None):
        a = run_mlp(self.policy.actor, actor_input).clamp(-20, 20)
        S1, _, z1 = self.step_world_dynamics(S, a, previous, xi_n, scene, wm_latent, next_reference, table_meta=table_meta)
        return S1, a, z1

    def _direct_step(self, S, z, features, latest, previous, xi_n, scene, reference, table_meta=None):
        raw = self.policy.command(features, latest)
        action = raw.clamp(-20, 20)
        if self.teacher_foot_contact or getattr(self, "teacher_wrist_contact", False):
            state, logits = self.step_carry_dynamics(S, action, previous, xi_n, scene, table_meta=table_meta)
            contacts, wrist_joint = self.world.contact_probabilities(logits)
            with torch.no_grad():
                next_z = self.world.step_depth(S, state, scene, z)
            if self.teacher_foot_contact:
                return state, action, next_z, raw.detach(), wrist_joint, contacts[..., :2]
            return state, action, next_z, raw.detach(), wrist_joint
        if self.policy.causal_carry:
            a_dyn, ap_dyn = self._dynamics_actions(action, previous, xi_n)
            state = self.world.step(S, a_dyn, ap_dyn, xi_n, scene, **self._table_args(table_meta))
            with torch.no_grad():
                next_z = self.world.step_depth(S, state, scene, z)
        else:
            state, _, next_z = self.step_world_dynamics(S, action, previous, xi_n, scene, z, reference, table_meta=table_meta)
        return state, action, next_z, raw.detach()

    def _alternating_step(self, S, z, history, priv, cmd, previous, xi_n, scene, reference, use_student, table_meta=None):
        # The world model predicts depth in the shared, frozen Model A encoder's coordinates.
        depth = z[:, :self.policy.latent_dims[-2]].detach()
        raw = self.policy.act_dual(history, depth, priv, cmd, use_student)
        action = raw.clamp(-20, 20)
        with torch.no_grad():
            oracle = self.teacher.act_encoded(history, depth, priv).clamp(-20, 20)
        state, contact, next_z = self.step_world_dynamics(S, action, previous, xi_n, scene, z, reference, table_meta=table_meta)
        return state, action, next_z, contact.sigmoid(), oracle

    def _dynamics_actions(self, action, previous, xi_n):
        if self.wm_lag_mode == "legacy" or self.action_lag_slice is None:
            return action, previous
        return route_dynamics_actions(action, previous, xi_n[..., self.action_lag_slice], self.wm_lag_mode,
                                      self.action_lag_zero, self.action_lag_full)

    def packed_table_meta(self, frames):
        if not getattr(self.world, "use_table_meta", False) or not hasattr(self.motion, "table_meta"):
            return None
        return pack_table_meta(self.motion.table_meta[self.motion.clip_id[frames]])

    def window_table_meta(self, frames):
        # Match the odd rows mirrored by direct_window, including auxiliary wrist replay.
        table_meta = self.packed_table_meta(frames)
        if table_meta is not None and self.mirror is not None:
            table_meta = table_meta.clone()
            table_meta[1::2] = mirror_packed_table_meta(table_meta[1::2])
        return table_meta

    def _table_args(self, table_meta):
        if table_meta is not None and getattr(self.world, "use_table_meta", False):
            return dict(table_meta=table_meta)
        return {}

    def step_carry_dynamics(self, state, action, previous, xi_n, scene, *, compiled=False, table_meta=None):
        action, previous = self._dynamics_actions(action, previous, xi_n)
        step = self.world_contact_step if compiled else self.world.step_carry
        kwargs = self._table_args(table_meta)
        if getattr(self, "teacher_wrist_contact", False) or not getattr(self, "detach_wrist_state", True):
            kwargs["detach_wrist_state"] = self.detach_wrist_state
        return step(state, action, previous, xi_n, scene, **kwargs)

    def step_world_dynamics(self, state, action, previous, xi_n, scene, z, ref=None, *, compiled=False, table_meta=None):
        action, previous = self._dynamics_actions(action, previous, xi_n)
        step = self.world_step if compiled else self.world.step_latent
        return step(state, action, previous, xi_n, scene, z, ref, **self._table_args(table_meta))

    def _causal_transition(self, state, action, previous, xi_n, scene, depth, table_meta=None):
        next_state, contact = self.step_carry_dynamics(state, action, previous, xi_n, scene, table_meta=table_meta)
        next_depth = self.world.step_depth(tuple(s.detach() for s in state),
                                           tuple(s.detach() for s in next_state), scene, depth)
        # Preserve the legacy return signature and keep the joint mass attached to the gradient graph.
        if getattr(self.world, "joint_wrist_contact", False):
            if getattr(self.world, "joint_contact_modes", False) and getattr(self, "return_both_feet", False):
                return next_state, action, next_depth, self.world.contact_probabilities(contact, return_both_feet=True)
            return next_state, action, next_depth, self.world.contact_probabilities(contact)
        return next_state, action, next_depth, contact.sigmoid()

    def _causal_alternating_step(self, S, z, history, priv, cmd, previous, xi_n, scene, use_student, alpha_d,
                                 *, with_oracle, policy_z=None, table_meta=None):
        z_sync = z.detach()
        depth = z_sync if policy_z is None else policy_z.detach()
        policy_depth = depth
        if self.student_depth_dropout > 0.:
            keep = torch.rand((depth.shape[0], 1), device=depth.device) >= self.student_depth_dropout
            policy_depth = torch.where(keep | ~use_student[:, None], depth, 0.)
        action = self.policy.act_dual(history, policy_depth, priv, cmd, use_student, alpha_d,
                                      depth_dropout=True).clamp(-20, 20)
        oracle = None
        if with_oracle:
            with torch.no_grad():
                oracle = self.teacher.act_encoded(history.detach(), depth, priv.detach()).clamp(-20, 20)
        return (*self._causal_transition(S, action, previous, xi_n, scene, z_sync, table_meta=table_meta), oracle)

    def _causal_alternating_step_stage2_bptt(self, S, z, history, priv, cmd, previous, xi_n, scene, use_student,
                                             alpha_d, *, with_oracle, policy_z=None, table_meta=None):
        return self._causal_alternating_step(S, z, history, priv, cmd, previous, xi_n, scene, use_student,
                                             alpha_d, with_oracle=with_oracle, policy_z=policy_z, table_meta=table_meta)

    def _causal_alternating_step_stage3(self, S, z, history, priv, cmd, previous, xi_n, scene, use_student,
                                        alpha_d, *, with_oracle, policy_z=None, table_meta=None):
        return self._causal_alternating_step(S, z, history, priv, cmd, previous, xi_n, scene, use_student,
                                             alpha_d, with_oracle=with_oracle, policy_z=policy_z, table_meta=table_meta)

    def _causal_student_step(self, S, z, history, cmd, previous, xi_n, scene, alpha_d, *, policy_z=None, table_meta=None):
        depth = z if policy_z is None else policy_z
        if self.student_depth_dropout > 0.:
            keep = torch.rand((depth.shape[0], 1), device=depth.device) >= self.student_depth_dropout
            depth = torch.where(keep, depth, 0.)
        action = self.policy.command_encoded(history, depth, cmd, alpha_d).clamp(-20, 20)
        return self._causal_transition(S, action, previous, xi_n, scene, z, table_meta=table_meta)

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
            if "importance" in w:
                # Keep the encoder statistics on the natural stratum.
                n = len(z) // 2
                variance = self.world.update_latent_stats(target[:n], z[:n], w["mask"][:n],
                                                          None if norm_mask is None else norm_mask[:n])
            else:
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
            variance = self.world.update_visual_stats(targets, z, w["mask"])
            return z, targets, variance, None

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

    def _failure_update(self, w, preds, optimizer, *, wm_ok):
        with torch.no_grad():
            stride = 2 if self.mirror is not None else 1
            natural = len(w["f"]) // 2 if "importance" in w else len(w["f"])
            select = slice(0, min(512 * stride, natural), stride)
            weight = w["mask"][select].flatten()
            valid = weight.bool()
            frame = clean_rows(w["f"][select].flatten() + 1, valid)
            goal = self.motion.goal(frame, self.args.goal_frames)
            xi = self.normalize_xi(clean_rows(w["xi"][select].flatten(0, 1), valid))
            predicted = tuple(t[select].detach().flatten(0, 1) for t in preds)
            target = clean_rows(w["s1"][select].flatten(0, 1), valid)
            x = self.diagnostic_features(carry_state(target), frame, xi, goal)
            xhat = self.diagnostic_features(clean_state(predicted, valid), frame, xi, goal)
            norm_mask = ~w["is_student"][select].flatten() if "is_student" in w else None
            txn = StatsTransaction(self.failure.norm.buffers())
            norm_ok = self.failure.norm.update(x, valid if norm_mask is None else norm_mask & valid)
            label = w.get("track_term", w["term"])[select].flatten().float()
            x, xhat, label = (clean_rows(v, valid) for v in (x, xhat, label))
        loss = F.binary_cross_entropy_with_logits(self.failure(x), label, reduction="none")
        loss = loss + F.binary_cross_entropy_with_logits(self.failure(xhat), label, reduction="none")
        loss = (loss * weight).sum() / weight.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(self.failure.parameters(), 1.)
        ok = wm_ok & norm_ok & valid.any() & loss.isfinite() & gn.isfinite() & txn.finite()
        masked_step(optimizer, ok)
        txn.commit(ok)
        return loss.detach() * .5

    def _depth_supervision(self, depth, clean_depth, box, visible, foreground, table_visible, pelvis_z, ankle_z, is_place):
        v4 = getattr(self.policy, "v4_depth_encoder", False) and self.teacher is None
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.teacher is None):
            z = self.policy.encode_depth(depth)
            if self.teacher is not None:
                self.depth_cosine.copy_(F.cosine_similarity(z, self.teacher.encode_depth(depth)).mean())
            pixels = (self.decoders.reconstruct_depth(z) - clean_depth.float()).abs()
            if v4:
                near = (clean_depth.float() < .75).float()
                weight = .15 + .85 * near + foreground.float() * (6. / 255.)
                weighted_pixels = (weight * pixels).sum() / weight.sum().clamp_min(1.)
            else:
                weight = 1 + foreground.float() * (4.0 / 255)
                weighted_pixels = (weight * pixels).sum() / weight.sum()
        pred = run_mlp(self.decoders.depth_box_head, z)
        errors, valid = depth_geometry_errors(
            pred, box, visible, table_visible, pelvis_z, ankle_z, is_place, SLAB_HZ,
        )
        geometry = masked_mean(errors, valid)
        weights = geometry.new_tensor((1., 1., .1, 1., 1.))
        self.depth_metrics.copy_(torch.cat((geometry.detach(), valid.sum(0).float(), weighted_pixels.detach()[None])))
        if v4:
            z_aug = self.policy.encode_depth(perturb_depth_v4(depth, foreground))
            z_ref = z.detach()
            inv_loss = (z_aug - z_ref).square().mean() + .5 * (1. - F.cosine_similarity(z_aug, z_ref).mean())
            labels = box, visible, table_visible, pelvis_z, is_place, SLAB_HZ
            roi_err, roi_val = roi_geometry_errors(self.policy.predict_roi(z, probs=False), *labels)
            roi_aug, _ = roi_geometry_errors(self.policy.predict_roi(z_aug, probs=False), *labels)
            roi_loss = .5 * (masked_mean(roi_err, roi_val).sum() + masked_mean(roi_aug, roi_val).sum())
            return weighted_pixels, (geometry * weights).sum() + self.depth_inv_weight * inv_loss + .5 * roi_loss
        depth_l1 = pixels.mean() if self.teacher is not None else weighted_pixels
        return depth_l1, (geometry * weights).sum()

    def zero_command_symmetry_loss(self, body, z_depth, z_mirror_depth, cmd, alpha_d, zero_mask, calm_mask):
        """Self-supervise paired students at t=0 with the same sensor age and depth gate."""
        pi, mirror = self.policy, self.mirror
        body = strip_rel_root(body)
        history = torch.cat((body, mirror.carry_body(body)))
        commands = torch.cat((cmd, mirror_cmd(cmd)))
        depth = student_depth(torch.cat((z_depth, z_mirror_depth)), commands, torch.cat((alpha_d, alpha_d)))
        latent = pi.encode_cmd(history, depth, commands)
        # Keep the relative-root residual connected to the command encoder.
        actor_body = pi.student_actor_body(history, latent, detach_latent=False)
        rel, rel_m = actor_body[:, -REL_ROOT_FRAMES:, BODY:].chunk(2)
        action, action_m = pi.actor_from_student_latent(actor_body, depth, latent).chunk(2)
        action_err = (action_m - mirror.joints(action)).square().sum(-1)
        rel_err = (rel_m - rel * mirror.rotation6).square().sum((-2, -1))
        dwell_err = (rel - pi.rel_root_identity6).square().sum((-2, -1))
        empty_mult = float(getattr(getattr(self, "args", None), "zero_cmd_empty_sym_mult", 1.))
        weight = torch.where(cmd[:, 3] > .5, empty_mult, 1.)
        return masked_mean(weight * (action_err + .5 * rel_err), zero_mask), masked_mean(weight * dwell_err, calm_mask)

    def _command_supervision(self, body, depth, cmd, priv, box, visible, contact, contact_valid, sample_mask=None,
                             alpha_d=None, *, latent_scale=None, act_scale=None, geom_cmd=None, dwell=None,
                             student_depth_input=None):
        if sample_mask is not None:
            # Use fixed shapes for capture and keep invalid student inputs out of the teacher and its gradients.
            body, depth, cmd, priv, box = (
                torch.where(sample_mask.view(-1, *([1] * (x.ndim - 1))), x, 0.)
                for x in (body, depth, cmd, priv, box)
            )
            if student_depth_input is not None:
                student_depth_input = clean_rows(student_depth_input, sample_mask)
            if alpha_d is not None:
                alpha_d = torch.where(sample_mask.view(-1, *([1] * (alpha_d.ndim - 1))), alpha_d, 0.)
        align_live = getattr(self.args, "cmd_align_live_actor", False)
        z_b, latent, cosine, action_mse, _ = command_alignment(
            self.policy, self.teacher, body, depth, cmd, priv, self.command_scale,
            shared_depth=self.policy.causal_carry, alpha_d=alpha_d,
            live_actor_policy=self.policy if align_live else None,
            live_actor_target=align_live, student_depth_input=student_depth_input,
        )
        aux = command_aux_loss(run_mlp(self.decoders.cmd_aux_head, z_b), box, visible, contact, contact_valid,
                               sample_mask, cmd=cmd if geom_cmd is None else geom_cmd)
        reduce = torch.mean if sample_mask is None else lambda x: masked_mean(x, sample_mask)
        rel = latent.new_zeros(())
        if self.policy.predict_rel_root:
            target = body[:, -REL_ROOT_FRAMES:, BODY:]
            estimate = self.policy.student_relative_root(body, z_b.detach())
            supervise_dwell = dwell is not None and self.args.zero_cmd_rel_weight > 0
            if supervise_dwell:
                target = torch.where(dwell[:, None, None], self.policy.rel_root_identity6, target)
            rel = reduce((estimate - target).square().mean((-2, -1)))
            if supervise_dwell:
                valid = dwell if sample_mask is None else dwell & sample_mask
                residual = (estimate - self.policy.rel_root_identity6).square().mean((-2, -1))
                # fit_cmd multiplies rel by two, including in the captured command graph.
                rel = rel + .5 * self.args.zero_cmd_rel_weight * masked_mean(residual, valid)
        if latent_scale is not None:
            latent = latent * latent_scale
        if act_scale is not None:
            action_mse = action_mse * act_scale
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

    def fit_cmd(self, buffer, optimizer, params, *, teacher_only=False, prepared=False,
                latent_scale=None, act_scale=None, unified=None, specialize=False, zero_decouple=None):
        apply_zero_decouple = specialize if zero_decouple is None else bool(zero_decouple)
        causal = self.policy.causal_carry
        aug_prob = getattr(self.args, "student_depth_aug_prob", 0.0)
        with torch.no_grad():
            w = buffer.sample_commands(self.args.wm_batch, self.args.hist, teacher_only=teacher_only, prepared=prepared)
            sample_mask = w.get("sample_mask")
            if sample_mask is None and "is_student" in w:
                sample_mask = ~w["is_student"] | w.get("in_teacher_domain", False)
            if sample_mask is not None:
                w = {k: clean_rows(v, sample_mask) if torch.is_tensor(v) and v.ndim else v for k, v in w.items()}
            cmd_depth = w.get("policy_depth", w["depth"])
            if causal:
                # Samples are IID. Assigning odd rows to the mirror keeps tensor shapes fixed for capture.
                mirrored = slice(1, None, 2)
                w["body"][mirrored] = self.mirror.carry_body(w["body"][mirrored])
                w["cmd"][mirrored] = mirror_cmd(w["cmd"][mirrored])
                w["contact0"][mirrored] = w["contact0"][mirrored][..., self.mirror.contact_perm]
                if "policy_depth" in w:
                    cmd_depth = cmd_depth.clone()
                cmd_depth[mirrored] = w.get("policy_mirror_depth", w["mirror_depth"])[mirrored]
                w["visible"][mirrored] = w["mirror_visible"][mirrored]
                box, priv = self._command_labels(w, mirrored)
                if getattr(self.args, "aux_geom_at_img_time", False) and "s_img" in w:
                    box, _ = self._command_labels(dict(s=w["s_img"], f=w["f"]), mirrored)
                    w["visible"] = w["visible_img"]
                    w["visible"][mirrored] = w["mirror_visible_img"][mirrored]
            else:
                box, priv = self._command_labels(w)
            stu_depth = corrupt_student_depth(cmd_depth, aug_prob) if causal and aug_prob > 0. else None
            wz = getattr(self.args, "l05_fit_latent_scale", 1.)
            wa = getattr(self.args, "l05_fit_act_scale", 1.)
            if wz != 1. or wa != 1.:
                clip = self.motion.clip_id[w["f"]]
                loaded = (self.motion.clip_stage[clip] == 4) & ~self.motion.is_recovery_stage[clip] & box[:, 0].bool()
                if latent_scale is None:
                    latent_scale = torch.where(loaded, wz, 1.)
                if act_scale is None:
                    act_scale = torch.where(loaded, wa, 1.)
            if apply_zero_decouple:
                wz = getattr(self.args, "stage3_zero_fit_latent_scale", 1.)
                wa = getattr(self.args, "stage3_zero_fit_act_scale", 1.)
                if wz != 1. or wa != 1.:
                    is_zero = zero_imitation_mask(self.motion, w["f"], w["cmd"])
                    latent_scale = torch.where(is_zero, wz, 1.) * (1. if latent_scale is None else latent_scale)
                    act_scale = torch.where(is_zero, wa, 1.) * (1. if act_scale is None else act_scale)
        alpha_d = w.get("depth_gate")
        extra = (alpha_d,) if alpha_d is not None else ()
        scales = {} if latent_scale is None and act_scale is None else dict(latent_scale=latent_scale, act_scale=act_scale)
        if stu_depth is not None:
            scales["student_depth_input"] = stu_depth
        if getattr(self.args, "aux_geom_at_img_time", False) and "approach_img" in w:
            # Only table selection uses the imaged mode. The actor and contact labels stay current.
            scales["geom_cmd"] = w["cmd"].clone()
            scales["geom_cmd"][:, 4] = w["approach_img"]
        if causal and getattr(self.args, "zero_cmd_rel_weight", 0.) and self.policy.predict_rel_root:
            scales["dwell"] = static_dwell_mask(self.motion, w["f"], w["s"], w["cmd"])
        latent, cosine, action, auxiliary, rel = self.command_supervision(
            w["body"], cmd_depth, w["cmd"], priv, box, w["visible"] & box[:, 0].bool(), w["contact0"], w["ep_step"] > 0,
            sample_mask, *extra, **scales,
        )
        if causal:
            loss = latent + self.args.cmd_action_weight * action + 0.25 * auxiliary + 2.0 * rel
        else:
            loss = latent + 8 * action + 0.3 * auxiliary
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(params, 2.0 if causal else 1.0)
        metrics = torch.stack((loss.detach(), latent.detach(), cosine.detach(), action.detach().sqrt(), auxiliary.detach(), grad_norm))
        ok = metrics.isfinite().all()
        stage_valid = ok if sample_mask is None else ok & sample_mask.any()
        if unified is not None:
            unified.stage(stage_valid)
            unified.ok.copy_(ok)
        if causal:
            self.command_nonfinite.add_((~ok).long())
        masked_step(optimizer, stage_valid)
        self.command_metrics.copy_(metrics)
        return ()

    def record_stage(self, key, frames, valid):
        if not hasattr(self.motion, "clip_stage"):
            return
        stage = self.motion.clip_stage[self.motion.clip_id[frames]]
        self.stage_counts[key].index_add_(0, stage.flatten(), valid.flatten().double())

    def fit(self, buffer, wm_error, optimizer, wm_params, fail_optimizer):
        a = self.args
        if self.joint_replay is not None:
            w = self.joint_replay.sample(buffer, self.motion, with_aux=bool(self.event_params))
            self.record_stage("wm_step_share", w["f"], w["mask"])
        else:
            w = buffer.sample_windows(a.wm_batch, a.wm_window, a.hist if self.expanded and not self.direct else 0,
                                      include_indices=self.wrist is not None)
        valid = w["mask"]
        w = clean_windows(w)
        txn = StatsTransaction((self.world.z_mean, self.world.z_std, self.world.dz_std))
        scene = self.motion.scene(w["f"][:, 0])
        table_meta = self.window_table_meta(w["f"][:, 0])
        importance = w.get("importance")
        weighted = valid if importance is None else valid * importance
        images = w["depth1"].flatten(0, 1)
        if (self.teacher is not None or self.supervise_depth) and not self.model_b_alternating:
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
        states, logits, latents, priors = [], [], [], []
        for j in range(a.wm_window):
            ref = references[:, j] if references is not None else None
            action, previous, xi_n = w["a"][:, j], w["a_prev"][:, j], xi_windows[:, j]
            keep = valid[:, j].bool()
            if hasattr(self.world, "prior_head"):
                routed = self._dynamics_actions(action, previous, xi_n)
                S, contact, z, prior = self.world_step(clean_state(S, keep), *routed, xi_n, scene,
                    clean_rows(z, keep), ref, return_prior=True, detach_prior=j > 0 and a.wm_prior_detach_multistep,
                    **self._table_args(table_meta))
                priors.append(prior)
            else:
                S, contact, z = self.step_world_dynamics(clean_state(S, keep), action, previous, xi_n, scene,
                                                         clean_rows(z, keep), ref, compiled=True, table_meta=table_meta)
            states.append(S)
            logits.append(contact)
            latents.append(z)
        preds = tuple(torch.stack(xs, 1) for xs in zip(*states))
        phys, err_last = wm_error(preds, w["s1"], weighted, scene)
        logit = clean_rows(torch.stack(logits, 1), valid)
        extra_loss = phys.new_zeros(())
        if self.world.joint_contact_modes:
            boxed = scene[:, :1].bool()
            labels = contact_mode_id(w["contact"], boxed)
            legal = ((w["contact"] == 0) | (w["contact"] == 1)).all(-1)
            labels = torch.where(legal, labels, 0)
            def ce_loss(x):
                ce = F.cross_entropy(x.transpose(1, 2), labels, reduction="none")
                return (ce * weighted * legal).sum() / a.wm_batch
            contact_loss = ce_loss(logit)
            self.joint_calib_metrics = natural_calibration(logit, labels, valid * legal)
            if priors:
                extra_loss = a.wm_prior_loss_weight * ce_loss(clean_rows(torch.stack(priors, 1), valid))
            if getattr(a, "wm_mode_supervision_weight", 0.) or getattr(a, "wm_aux_event_weight", 0.):
                # direct_window already mirrored the real states, labels, actions and xi together.
                real = carry_state(w["s"].flatten(0, 1))
                real1 = carry_state(w["s1"].flatten(0, 1))
                xi = xi_windows.flatten(0, 1)
                routed = self._dynamics_actions(w["a"].flatten(0, 1), w["a_prev"].flatten(0, 1), xi)
                scenes = scene.repeat_interleave(a.wm_window, 0)
                tables = table_meta.repeat_interleave(a.wm_window, 0) if table_meta is not None else None
                features = self.world._features(real, *routed, xi, scenes, **self._table_args(tables))
                hidden = run_mlp(self.world.net, features)
                if a.wm_mode_supervision_weight:
                    anchor = mode_anchor_loss(self.world, hidden, real, real1, labels.flatten(),
                                              scenes[:, 0].bool(), (weighted * legal).flatten())
                    extra_loss = extra_loss + a.wm_mode_supervision_weight * anchor / a.wm_batch
                if a.wm_aux_event_weight:
                    aux = event_loss(self.decoders.contact_event_head, hidden, w["event_targets"],
                                     weighted * legal * w["event_valid"], a.wm_aux_event_detach)
                    extra_loss = extra_loss + a.wm_aux_event_weight * aux
        else:
            if self.world.joint_wrist_contact:
                feet = F.binary_cross_entropy_with_logits(logit[..., :2], w["contact"][..., :2].float(), reduction="none")
                wrists = joint_wrist_loss(logit[..., 2:], w["contact"][..., 2:])
                bce = torch.cat((feet, wrists), -1)
            else:
                bce = F.binary_cross_entropy_with_logits(logit, w["contact"].float(), reduction="none")
            if self.wrist is not None:
                contact_loss = self.wrist.loss(buffer, w["age"], w["env"], bce, valid, scene)
            else:
                contact_loss = ((bce[..., :2].sum(-1) + bce[..., 2:].sum(-1) * scene[:, :1]) * valid).sum() / a.wm_batch
        dims = self.policy.latent_dims if self.expanded and not self.policy.causal_carry else (z.shape[-1],)
        losses = scaled_latent_losses(torch.stack(latents, 1), targets, variance, valid, dims, importance)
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
            if self.supervise_depth:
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
        total = phys + contact_weight * contact_loss + z_loss + recon + extra_loss
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        gradients_ok = self._clip_wm_gradients(wm_params)
        ok = valid.bool().any() & total.isfinite() & gradients_ok & txn.finite()
        masked_step(optimizer, ok)
        txn.commit(ok)
        failure = (total.new_zeros(()) if self.model_b_alternating else
                   self._failure_update(w, preds, fail_optimizer, wm_ok=ok))
        logged = losses.detach() * a.wm_batch / weighted.sum().clamp_min(1) if self.expanded else losses.detach() / a.wm_window
        metrics = torch.stack((priv.detach(), depth.detach(), logged.mean(), contact_loss.detach() / a.wm_window, failure))
        if not self.direct:
            metrics = torch.cat((body.detach().view(1), metrics))
        if self.expanded:
            metrics = torch.cat((metrics, logged))
        self.metrics.copy_(metrics)
        mask = weighted[:, -1]
        if self.model_b_alternating:
            self.wm8_stats.copy_(wm8_batch_stats(err_last, valid, w["is_student"], w["in_teacher_domain"], importance))
            return total.detach() / a.wm_window, self.wm8_stats[0]
        return total.detach() / a.wm_window, (err_last.detach() * mask).sum() / mask.sum().clamp_min(1)


def clean_windows(w):
    """Mask replay before FK and encoders. Flat zero quaternions decode to identity."""
    valid = w["mask"].bool()
    cleaned = dict(w)
    for key in ("s", "s1", "a", "a_prev", "xi", "f", "contact", "term", "track_term", "relative1",
                "depth1", "measured1"):
        if key in w:
            cleaned[key] = clean_rows(w[key], valid)
    if "importance" in w:
        cleaned["importance"] = clean_rows(w["importance"], valid.any(1))
    for key in ("depth0", "relative0", "measured_history", "clean1", "recon_depth", "ankle_height1",
                "foreground1", "visible1", "table_visible1"):
        if key in w:
            mask = valid[:, 0] if "visible1" in w or key in ("depth0", "relative0", "measured_history") else valid.flatten()
            cleaned[key] = clean_rows(w[key], mask[:len(w[key])])
    return cleaned
