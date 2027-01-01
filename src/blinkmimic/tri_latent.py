"""Three-input carry policy and training-only reconstruction heads."""

import torch
from torch import nn
from torch.nn import functional as F

from . import networks
from .networks import RunningNorm, mlp, run_mlp
from .rotations import mat_to_6d


BODY = 93
BODY_WITH_ROOT = 99
REL_ROOT_FRAMES = 5
BOX_PRIV = 24
GOAL_DIM = 881
PRIV = BODY_WITH_ROOT - BODY + BOX_PRIV + GOAL_DIM
GOAL_PRESENCE = 730
PRESENCE = PRIV - GOAL_DIM + GOAL_PRESENCE
DEPTH_DIM = 32
P0_VARIANT = "direct_body_p0"
P1_VARIANT = "direct_body_p1"
P2_VARIANT = "direct_body_p2"
GEOMETRY_VARIANTS = (P1_VARIANT, P2_VARIANT)
CAUSAL_VARIANTS = (P0_VARIANT, *GEOMETRY_VARIANTS)
DIRECT_VARIANTS = ("direct_body", *CAUSAL_VARIANTS)
LATENT_DIMS = {"original": (64, DEPTH_DIM, 128), "expanded": (128, 64, 256),
               **dict.fromkeys(DIRECT_VARIANTS, (64, 256))}
SHADOW_VERSION = 2


def p2_contact_options(weights):
    """Recover P2 contact heads from tensors, including pre-LayerNorm checkpoints."""
    keys = [k for k in ("wrist_head.2.weight", "wrist_head.3.weight") if k in weights]
    if len(keys) != 1 or weights[keys[0]].ndim != 2:
        raise ValueError("P2 WM requires exactly one wrist output layer")
    key = keys[0]
    n = weights[key].shape[0]
    residual = "wrist_dynamics_head.weight" in weights
    if n not in (2, 4, 16) or (residual and n != 4):
        raise ValueError("incompatible P2 WM wrist and dynamics heads")
    # G1 has 70 robot increments plus 12 box increments per contact mode.
    out = 16 * 82 if n == 16 else 4 * 82 + 2
    for prefix, width in ((key[:-len(".weight")], n), ("dynamics_head", out)):
        weight, bias = weights.get(prefix + ".weight"), weights.get(prefix + ".bias")
        if weight is None or weight.ndim != 2 or weight.shape[0] != width or bias is None or bias.shape != (width,):
            raise ValueError(f"incompatible P2 WM {prefix}, expected {width} outputs")
    return dict(legacy_wrist_geometry=key == "wrist_head.2.weight",
                joint_wrist_contact=n != 2, wrist_contact_modes=residual, joint_contact_modes=n == 16,
                joint_prior_head="prior_head.weight" in weights, table_meta="table_in_norm.mean" in weights)


def tri_world_kwargs(variant, kin=None, *, wm_weights=None):
    if variant in CAUSAL_VARIANTS:
        options = dict(causal_visual_dim=LATENT_DIMS[variant][0], contact_modes=True)
        if variant == P2_VARIANT:
            if kin is None:
                raise ValueError("The P2 wrist contact head requires G1 carry kinematics")
            options["wrist_kin"] = kin
            if wm_weights is not None:
                options.update(p2_contact_options(wm_weights))
        return options
    if variant == "direct_body":
        depth, priv = LATENT_DIMS[variant]
        return dict(visual_dim=depth, vector_dims=(0, priv), reference_dim=GOAL_DIM)
    body, depth, priv = LATENT_DIMS[variant]
    if variant == "expanded":
        return dict(visual_dim=depth, vector_dims=(body, priv), reference_dim=GOAL_DIM)
    return dict(visual_dim=depth)


def privileged(obs, goal):
    # The presence flag at obs[99] also appears at goal[730].
    return torch.cat((obs[..., BODY:BODY_WITH_ROOT], obs[..., BODY_WITH_ROOT + 1:], goal), -1)


def strip_rel_root(body):
    """Return the deployable body features for each frame of a history."""
    return body[..., :BODY]


def init_depth_gate(cmd):
    """Initialize the FP32 gate from the reset command's FREE_MOVE bit."""
    return (cmd[..., 3:4] < 0.5).to(torch.float32)


def step_depth_gate(alpha_d, cmd, ramp_step=0.1):
    """Advance the gate by one control tick using the current command."""
    free_move = (cmd[..., 3:4] > 0.5).to(alpha_d.dtype)
    return (alpha_d + ramp_step * (1.0 - 2.0 * free_move)).clamp(0.0, 1.0)


def student_depth(z_d, cmd, alpha_d=None):
    """Gate student depth with FREE_MOVE or the caller's current ramp state."""
    if alpha_d is None:
        gate = cmd[..., 3:4] < 0.5
    else:
        gate = alpha_d.unsqueeze(-1) if alpha_d.ndim == z_d.ndim - 1 else alpha_d
    return z_d * gate.to(z_d.dtype)


def corrupt_student_depth(depth: torch.Tensor, prob: float) -> torch.Tensor:
    """Corrupt selected depth images without changing the teacher input or batch shape."""
    if prob <= 0.:
        return depth
    B, _, H, W = depth.shape
    dev, dtype = depth.device, depth.dtype

    def per_image():
        return torch.rand((B, 1, 1, 1), device=dev)

    apply = per_image() < prob
    scale = .95 + .10 * per_image()
    bias = -.02 + .04 * per_image()
    aug = depth * scale + bias + .03 * torch.randn(depth.shape, device=dev)
    u = torch.rand((B, 1, H, W), device=dev)
    aug = torch.where(u < .04, 0., torch.where(u > .96, 1., aug))

    ys = torch.arange(H, device=dev).view(1, 1, H, 1)
    xs = torch.arange(W, device=dev).view(1, 1, 1, W)
    for _ in range(2):
        cy, cx = per_image() * H, per_image() * W
        hh, hw = 1. + 2.5 * per_image(), 1.5 + 3.5 * per_image()
        patch = ((ys - cy).abs() <= hh) & ((xs - cx).abs() <= hw)
        pval = torch.where(per_image() < .5, 1., .15 + .85 * per_image())
        aug = torch.where(patch, pval, aug)
    aug = aug.clamp(0., 1.)
    return torch.where(apply, aug, depth).to(dtype)


def masked_mean(values, valid):
    return torch.where(valid, values, 0.0).sum(0) / valid.sum(0).clamp_min(1)


def depth_latent_cosine(student, teacher):
    identical = (student == teacher).all(-1) & teacher.isfinite().all(-1)
    return torch.where(identical, 1.0, F.cosine_similarity(student, teacher))


def command_alignment(policy, teacher, body, depth, cmd, priv, scale, *, shared_depth=False, alpha_d=None,
                      live_actor_policy=None, live_actor_target=False, student_depth_input=None):
    """Compare the student action to a frozen target, retaining input gradients only."""
    body = body.detach()
    with torch.no_grad():
        z_a = teacher.encode_priv(priv)
        depth_a = teacher.encode_depth(depth)
        if student_depth_input is None:
            depth_b = depth_a if shared_depth else policy.encode_depth(depth)
        else:
            depth_b = teacher.encode_depth(student_depth_input) if shared_depth else policy.encode_depth(student_depth_input)
        depth_cosine = depth_latent_cosine(depth_b, depth_a)
        target_actor = (live_actor_policy if live_actor_target and live_actor_policy is not None and policy.causal_carry
                        else teacher)
        action_a = target_actor.actor_from_priv(body, teacher.actor_depth(depth_a, priv), z_a)
        if policy.causal_carry:
            depth_b = student_depth(depth_b, cmd, alpha_d)
    z_b = policy.encode_cmd(body, depth_b, cmd)
    if policy.causal_carry:
        body_b = policy.student_actor_body(body, z_b)
        if live_actor_policy is None:
            action_b = teacher.actor_from_student_latent(body_b, depth_b, z_b)
        else:
            live = live_actor_policy
            features = torch.cat((live.body_norm(body_b).flatten(1), depth_b, z_b), -1)
            weights = {k: v.detach() for k, v in live.actor.named_parameters()}
            action_b = run_mlp(lambda x: torch.func.functional_call(live.actor, weights, (x,)), features)
    else:
        features = torch.cat((policy.body_norm(body).flatten(1), depth_b, z_b), -1)
        action_b = teacher.command(features, body[:, -1]).clamp(-20, 20)
        action_a = action_a.clamp(-20, 20)
    cosine = F.cosine_similarity(z_b, z_a)
    latent = ((z_b - z_a) / scale).square().mean(-1) + 0.25 * (1 - cosine)
    return z_b, latent, cosine, (action_b - action_a).square().mean(-1), depth_cosine


def _command_aux_loss_17d(pred, box, visible, contact, contact_valid, sample_mask):
    presence, center, rotation, half_size, contacts = pred.split((1, 3, 6, 3, 4), -1)
    present = F.binary_cross_entropy_with_logits(presence[:, 0], box[:, 0], reduction="none")
    if sample_mask is not None:
        visible = visible & sample_mask
        contact_valid = contact_valid & sample_mask
    present = present.mean() if sample_mask is None else masked_mean(present, sample_mask)
    geometry = sum(masked_mean(torch.where(visible[:, None], estimate - target, 0.0).abs().mean(-1), visible)
                   for estimate, target in ((center, box[:, 1:4]), (rotation, box[:, 4:10]), (half_size, box[:, 16:19])))
    bce = F.binary_cross_entropy_with_logits(contacts, contact.float(), reduction="none").mean(-1)
    return present + geometry + masked_mean(bce, contact_valid)


def _box_yaw_double_angle(box):
    forward = box[..., 4:8:2]  # horizontal projection of the heading-relative rotation's first column
    x, y = (forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-6)).unbind(-1)
    return torch.stack((x.square() - y.square(), 2 * x * y), -1)


def _command_box_geometry(box):
    # R[2, 1] is the vertical component of the box's local +Y axis.
    return torch.cat((box[..., 1:4], _box_yaw_double_angle(box), box[..., 9:10], box[..., 16:19]), -1)


def active_support_table(box, cmd=None):
    """Select table1 during APPROACH_LIFT and table2 otherwise, with a front-cone validity mask."""
    if cmd is not None:
        use_table1 = cmd[..., 4] > 0.5
        table = torch.where(use_table1[..., None], box[..., 19:22], box[..., 22:25])
    else:
        table = box[..., 22:25]
    in_cone = box[..., 0].bool() & table.ne(0).any(-1) & (table[..., 0] > -0.10) & (table[..., :2].norm(dim=-1) <= 2.0)
    return table, in_cone


def command_aux_target(box, contact, cmd=None, *, with_table: bool = False):
    """Pack the Model B auxiliary target from heading-frame box features and carry contacts."""
    base = torch.cat((box[..., :1], _command_box_geometry(box), contact.to(box.dtype)), -1)
    if not with_table:
        return base
    table, in_cone = active_support_table(box, cmd)
    return torch.cat((base, in_cone[..., None].to(box.dtype), torch.where(in_cone[..., None], table, 0.0)), -1)


def _masked_command_bce(logits, target, valid):
    logits = torch.where(valid[:, None], logits, 0.0)
    target = torch.where(valid[:, None], target.to(logits.dtype), 0.0)
    errors = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return masked_mean(errors.mean(-1), valid)


def command_aux_loss(pred, box, visible, contact, contact_valid, sample_mask=None, *, cmd=None):
    if pred.shape[-1] == 17:
        return _command_aux_loss_17d(pred, box, visible, contact, contact_valid, sample_mask)

    with_table = pred.shape[-1] == 18
    if with_table:
        presence, geometry, contacts, table_logit, table_xyz = pred.split((1, 9, 4, 1, 3), -1)
    else:
        presence, geometry, contacts = pred.split((1, 9, 4), -1)
    if sample_mask is None:
        sample_mask = torch.ones_like(visible)
    visible = visible & sample_mask
    contact_valid = contact_valid & sample_mask
    geometry_target = _command_box_geometry(torch.where(visible[:, None], box, 0.0))
    geometry = torch.where(visible[:, None], geometry, 0.0)
    errors = F.smooth_l1_loss(geometry, geometry_target, reduction="none")
    geometry_loss = sum(field.mean(-1) for field in errors.split((3, 2, 1, 3), -1))
    loss = (_masked_command_bce(presence, box[:, :1], sample_mask)
            + masked_mean(geometry_loss, visible)
            + _masked_command_bce(contacts, contact, contact_valid))
    if with_table:
        table, in_cone = active_support_table(box, cmd)
        table_valid = in_cone & sample_mask
        table_tgt = torch.where(table_valid[:, None], table, 0.0)
        table_est = torch.where(table_valid[:, None], table_xyz, 0.0)
        table_err = F.smooth_l1_loss(table_est, table_tgt, reduction="none").mean(-1)
        loss = loss + 0.5 * (_masked_command_bce(table_logit, in_cone[:, None], sample_mask)
                             + masked_mean(table_err, table_valid))
    return loss


DEPTH_GEOMETRY_METRICS = ("visibility_bce", "box_center_mae_m", "box_yaw_double_angle_mae",
                          "box_half_size_mae_m", "table_height_mae_m")
ROI_METRICS = (
    "roi_box_vis_bce", "roi_box_height_mae_m", "roi_box_range_mae_m",
    "roi_table_vis_bce", "roi_table_height_mae_m", "roi_table_range_mae_m",
)


def _visible_support(box, table_visible, is_place):
    table = box[:, 22:25]
    return table_visible & is_place & box[:, 0].bool() & (table[:, 0] > 0) & (table[:, :2].norm(dim=-1) <= 1.5)


def roi_geometry_errors(pred, box, visible, table_visible, pelvis_z, is_place, table_half_height):
    box_vis, box_h, box_r, tbl_vis, tbl_h, tbl_r = pred.unbind(-1)
    table = box[:, 22:25]
    support = _visible_support(box, table_visible, is_place)
    box_height = box[:, 3] + pelvis_z
    table_height = (table[:, 2] + pelvis_z + table_half_height).clamp_min(0.)
    ones = torch.ones_like(visible, dtype=torch.bool)
    valid = torch.stack((ones, visible, visible, ones, support, support), -1)
    errors = torch.stack((
        F.binary_cross_entropy_with_logits(box_vis, visible.float(), reduction="none"),
        (box_h - box_height).abs(), (box_r - box[:, 1:3].norm(dim=-1)).abs(),
        F.binary_cross_entropy_with_logits(tbl_vis, support.float(), reduction="none"),
        (tbl_h - table_height).abs(), (tbl_r - table[:, :2].norm(dim=-1)).abs(),
    ), -1)
    return torch.where(valid, errors, 0.), valid


def depth_geometry_errors(pred, box, visible, table_visible, pelvis_z, ankle_z, is_place, table_half_height):
    logit, center, yaw, half_size, height = pred.split((1, 3, 2, 3, 1), -1)
    table = box[:, 22:25]
    support = _visible_support(box, table_visible, is_place)
    table_height = table[:, 2] + pelvis_z + table_half_height - ankle_z
    yaw_target = _box_yaw_double_angle(box)
    yaw_error = (yaw - yaw_target).abs().mean(-1)
    near_square = (box[:, 16] - box[:, 18]).abs() < 0.005
    yaw_error = torch.where(near_square, yaw_error.minimum((yaw + yaw_target).abs().mean(-1)), yaw_error)
    valid = torch.stack((torch.ones_like(visible), visible, visible, visible, support), -1)
    errors = torch.stack((F.binary_cross_entropy_with_logits(logit[:, 0], visible.float(), reduction="none"),
                          (center - box[:, 1:4]).abs().mean(-1), yaw_error,
                          (half_size - box[:, 16:19]).abs().mean(-1), (height[:, 0] - table_height).abs()), -1)
    return torch.where(valid, errors, 0.0), valid


def expand_rel_root_rows(value, param):
    """Left-pad a legacy one-frame output projection or its Adam moments."""
    if value.shape == (6, *param.shape[1:]) and param.shape[0] == REL_ROOT_FRAMES * 6:
        return torch.cat((value.new_zeros((param.shape[0] - 6, *value.shape[1:])), value))
    return value


def perturb_depth_v4(depth, foreground=None, *, bg_patch_prob=.85, bg_patches=2,
                     hole_patch_prob=.80, hole_patches=2, pixel_drop_prob=.12,
                     jitter=True, generator=None):
    """Add background clutter, missing returns and sensor noise to normalized depth."""
    out = depth.float()
    batch, _, height, width = out.shape
    dev = out.device
    per_image = (batch, 1, 1, 1)

    def rand(shape):
        return torch.rand(shape, device=dev, generator=generator)

    bg_eligible = (out > .65) | (out < .04)
    if foreground is not None:
        bg_eligible = bg_eligible & (foreground.reshape_as(out) == 0)
    yy = torch.arange(height, device=dev).view(1, 1, height, 1)
    xx = torch.arange(width, device=dev).view(1, 1, 1, width)

    def patch(prob, min_h, span_h, min_w, span_w):
        active = rand(per_image) < prob
        ph = min_h + span_h * rand(per_image)
        pw = min_w + span_w * rand(per_image)
        cy, cx = rand(per_image) * height, rand(per_image) * width
        return active & ((yy - cy).abs() < .5 * ph) & ((xx - cx).abs() < .5 * pw)

    for _ in range(bg_patches):
        mask = patch(bg_patch_prob, 3., 6., 4., 8.)
        fill = .35 + .65 * rand(per_image)
        out = torch.where(mask & bg_eligible, fill, out)
    for _ in range(hole_patches):
        out = torch.where(patch(hole_patch_prob, 2., 3., 3., 4.), 0., out)
    if pixel_drop_prob > 0.:
        out = torch.where(rand(out.shape) < pixel_drop_prob, 0., out)
    if jitter:
        bias = (rand(per_image) * 2. - 1.) * .015
        noise = torch.randn(out.shape, device=dev, generator=generator) * .01
        out = torch.where(out > .04, (out + bias + noise).clamp(.045, 1.), out)
    return out.clamp(0., 1.)


class DepthEncoderV4(nn.Module):
    def __init__(self, depth_dim=64):
        super().__init__()
        self.register_buffer("grid_y", torch.linspace(-1., 1., 18).view(1, 1, 18, 1), persistent=False)
        self.register_buffer("grid_x", torch.linspace(-1., 1., 32).view(1, 1, 1, 32), persistent=False)
        self.stem = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
        )
        self.attn = nn.Sequential(nn.Conv2d(32, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1), nn.Sigmoid())
        self.down = nn.Sequential(
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(48, 48, 3, stride=2, padding=1), nn.SiLU(),
        )
        self.proj = nn.Sequential(nn.Linear(48 * 5 * 8 + 32 + 3, 128), nn.LayerNorm(128), nn.SiLU(),
                                  nn.Linear(128, depth_dim))

    def forward(self, x):
        f = self.stem(x)
        g = self.attn(f)
        fg = f * g
        spatial = self.down(fg).flatten(1)
        g_sum = g.sum((-2, -1)).clamp_min(1e-3).reshape(-1, 1)
        g_pool = fg.sum((-2, -1)) / g_sum
        cy = (g * self.grid_y).sum((-2, -1)).reshape(-1, 1) / g_sum
        cx = (g * self.grid_x).sum((-2, -1)).reshape(-1, 1) / g_sum
        g_mean = g.mean((-2, -1)).reshape(-1, 1)
        return self.proj(torch.cat((spatial, g_pool, cy, cx, g_mean), -1))


def policy_arch_options(pi_weights) -> dict:
    actor_ln = "actor.1.weight" in pi_weights and pi_weights["actor.1.weight"].ndim == 1
    return dict(v4_depth_encoder="roi_head.0.weight" in pi_weights, v4_actor_layernorm=actor_ln)


class TriLatentPolicy(nn.Module):
    def __init__(self, hist=10, variant="original", *, with_commands=False, predict_rel_root: bool = False,
                 cmd_dim: int = 7, v4_depth_encoder: bool = False, v4_actor_layernorm: bool = False):
        super().__init__()
        if cmd_dim not in (7, 10):
            raise ValueError(f"Unsupported cmd_dim={cmd_dim}; expected 7 or 10")
        self.hist = hist
        self.variant = variant
        self.cmd_dim = cmd_dim
        self.latent_dims = LATENT_DIMS[variant]
        self.direct_body = variant in DIRECT_VARIANTS
        self.causal_carry = variant in CAUSAL_VARIANTS
        self.v4_depth_encoder = bool(v4_depth_encoder)
        self.v4_actor_layernorm = bool(v4_actor_layernorm)
        if self.v4_depth_encoder and not self.causal_carry:
            raise ValueError("v4_depth_encoder requires a causal carry variant")
        self.predict_rel_root = predict_rel_root
        self.body_dim = BODY_WITH_ROOT if self.causal_carry else BODY
        self.goal_offset = BOX_PRIV + BODY_WITH_ROOT - self.body_dim
        self.presence_index = self.goal_offset + GOAL_PRESENCE
        depth_dim, priv_dim = self.latent_dims[-2:]
        expanded = variant != "original"
        vector_hidden = [1536, 768] if expanded else [512, 256]
        channels, projection = (48, 64) if expanded else (32, 32)
        self.body_norm = RunningNorm(self.body_dim)
        self.priv_norm = RunningNorm(self.goal_offset + GOAL_DIM)
        self.depth_norm = RunningNorm(18 * 32)
        if variant == "direct_body":
            from .robot import get_robot
            self.register_buffer("action_scale", torch.tensor(get_robot("g1").action_scale_list()))
        elif not self.direct_body:
            self.body_encoder = mlp(hist * BODY, vector_hidden, self.latent_dims[0], layer_norm=self.v4_actor_layernorm)
        self.priv_encoder = mlp(self.goal_offset + GOAL_DIM, vector_hidden, priv_dim, layer_norm=self.v4_actor_layernorm)
        if self.v4_depth_encoder:
            self.depth_encoder = DepthEncoderV4(depth_dim).to(memory_format=torch.channels_last)
            self.roi_head = mlp(depth_dim, [64], 6)
        else:
            self.depth_encoder = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
                nn.Conv2d(32, channels, 3, padding=1), nn.ReLU(), nn.Flatten(),
                nn.Linear(channels * 18 * 32, projection), nn.ReLU(), nn.Linear(projection, depth_dim),
            ).to(memory_format=torch.channels_last)
        actor_hidden = [2048, 1024, 512, 256] if expanded else [512, 256, 128]
        actor_dim = sum(self.latent_dims) + (hist * self.body_dim if self.direct_body else 0)
        self.actor = mlp(actor_dim, actor_hidden, 29, layer_norm=self.v4_actor_layernorm)
        if self.causal_carry:
            self.register_buffer("rel_root_identity6", mat_to_6d(torch.eye(3)), persistent=False)
            self.depth_ln = nn.LayerNorm(depth_dim)
            self.priv_ln = nn.LayerNorm(priv_dim)
            with torch.no_grad():
                self.actor[-1].weight.mul_(.01)
                self.actor[-1].bias.zero_()
        if predict_rel_root and not (with_commands and self.causal_carry):
            raise ValueError("Relative-root prediction requires a causal carry command encoder")
        if with_commands:
            if variant not in DIRECT_VARIANTS or hist != 10:
                raise ValueError("The command encoder requires a direct-body variant and ten history frames")
            cont_dim = 6 if cmd_dim == 10 else 3
            self.cmd_norm = RunningNorm(cont_dim)
            self.cmd_encoder = mlp(cmd_dim + hist * BODY + depth_dim, [1536, 768], priv_dim,
                                   layer_norm=self.v4_actor_layernorm)
            if self.causal_carry:
                self.cmd_ln = nn.LayerNorm(priv_dim)
            if predict_rel_root:
                self.hat_rel = mlp(BODY + priv_dim, [128], REL_ROOT_FRAMES * 6, layer_norm=self.v4_actor_layernorm)
                nn.init.zeros_(self.hat_rel[-1].weight)
                nn.init.zeros_(self.hat_rel[-1].bias)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # v4 predicted only t. Zero residuals keep t-4..t-1 at identity on first use.
        # This hook also runs below AveragedModel's "module." prefix.
        if self.predict_rel_root:
            for name, param in self.hat_rel[-1].named_parameters():
                key = f"{prefix}hat_rel.{len(self.hat_rel) - 1}.{name}"
                if key in state_dict:
                    state_dict[key] = expand_rel_root_rows(state_dict[key], param)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def student_body_with_identity(self, body_or_93):
        """Fill the causal carry actor's relative-root slots with zero tracking error."""
        body = strip_rel_root(body_or_93)
        identity = self.rel_root_identity6.expand(*body.shape[:-1], -1)
        return torch.cat((body, identity), -1)

    @staticmethod
    def _masked_goal(normalized, present):
        return torch.cat((normalized[..., :GOAL_PRESENCE], present, normalized[..., GOAL_PRESENCE + 1:] * present), -1)

    def normalize_goal(self, goal):
        normalized = (goal - self.priv_norm.mean[self.goal_offset:]) / self.priv_norm.std()[self.goal_offset:]
        return self._masked_goal(normalized, goal[..., GOAL_PRESENCE:GOAL_PRESENCE + 1])

    def privileged(self, obs, goal):
        if self.causal_carry:
            return torch.cat((obs[..., BODY_WITH_ROOT + 1:], goal), -1)
        return privileged(obs, goal)

    def normalize_priv(self, x):
        y = self.priv_norm(x)
        present = x[..., self.presence_index:self.presence_index + 1]
        box_start = self.goal_offset - BOX_PRIV
        return torch.cat((y[..., :box_start], y[..., box_start:self.goal_offset] * present,
                          self._masked_goal(y[..., self.goal_offset:], present)), -1)

    def encode_depth(self, image):
        if self.v4_depth_encoder:
            raw = image.float()
            if raw.ndim == 3:
                raw = raw.unsqueeze(1)
            valid = ((raw > .04) & (raw < .985)).to(raw.dtype)
            d_norm = self.depth_norm(raw.flatten(1)).view(-1, 1, 18, 32) * valid
            x = torch.cat((d_norm, valid), 1).contiguous(memory_format=torch.channels_last)
            with torch.autocast(x.device.type, dtype=networks.AMP_DTYPE, enabled=networks.AMP_DTYPE is not None):
                z = self.depth_encoder(x).float()
            return self.depth_ln(z).tanh()
        d = self.depth_norm(image.float().flatten(1)).view(-1, 1, 18, 32)
        with torch.autocast(d.device.type, dtype=networks.AMP_DTYPE, enabled=networks.AMP_DTYPE is not None):
            z = self.depth_encoder(d.contiguous(memory_format=torch.channels_last)).float()
        return self.depth_ln(z).tanh() if self.causal_carry else z

    def predict_roi(self, z_d, *, probs: bool = True):
        raw = run_mlp(self.roi_head, z_d)
        if not probs:
            return raw
        return torch.cat((raw[..., :1].sigmoid(), raw[..., 1:3], raw[..., 3:4].sigmoid(), raw[..., 4:6]), -1)

    def encode_priv(self, priv):
        z = run_mlp(self.priv_encoder, self.normalize_priv(priv))
        return self.priv_ln(z).tanh() if self.causal_carry else z

    def norm_body93(self, body):
        return (body - self.body_norm.mean[:BODY]) / self.body_norm.std()[:BODY]

    def encode_cmd(self, body, z_d_stu, cmd):
        history = self.norm_body93(strip_rel_root(body))
        if self.cmd_dim == 10:
            cont = torch.cat((cmd[..., :3], cmd[..., 7:10]), -1)
            cmd_features = torch.cat((self.cmd_norm(cont), cmd[..., 3:7]), -1)
        else:
            cmd_features = torch.cat((self.cmd_norm(cmd[..., :3]), cmd[..., 3:]), -1)
        features = torch.cat((cmd_features, history.flatten(1), z_d_stu.detach()), -1)
        z_b = run_mlp(self.cmd_encoder, features)
        return self.cmd_ln(z_b).tanh() if self.causal_carry else z_b

    def student_relative_root(self, body, z_b):
        latest = self.norm_body93(strip_rel_root(body[:, -1]))
        residual = run_mlp(self.hat_rel, torch.cat((latest, z_b), -1))
        return self.rel_root_identity6 + residual.view(-1, REL_ROOT_FRAMES, 6)

    def student_actor_body(self, body, z_b, *, detach_latent=True):
        history = self.student_body_with_identity(body)
        if self.predict_rel_root:
            history[:, -REL_ROOT_FRAMES:, BODY:] = self.student_relative_root(body, z_b.detach() if detach_latent else z_b)
        return history

    def actor_from_priv(self, body, z_d_tea, z_a):
        features = torch.cat((self.body_norm(body).flatten(1), z_d_tea, z_a), -1)
        return self.command(features, body[:, -1])

    def actor_from_student_latent(self, body, z_d_stu, z_b):
        return self.actor_from_priv(body, z_d_stu, z_b)

    def act_dual(self, body_hist, depth, priv, cmd, use_student, alpha_d=None, *, depth_dropout: bool = False):
        z_a = self.encode_priv(priv)
        depth_b = student_depth(depth, cmd, alpha_d) if self.causal_carry else depth
        z_b = self.encode_cmd(body_hist, depth_b, cmd)
        choose_b = use_student[:, None]
        if self.causal_carry:
            body_b = self.student_actor_body(body_hist, z_b)
            body_hist = torch.where(choose_b[..., None], body_b, body_hist)
            depth = torch.where(choose_b, depth_b, self.actor_depth(depth, priv, depth_dropout=depth_dropout))
        return self.actor_from_priv(body_hist, depth, torch.where(choose_b, z_b, z_a))

    def command_encoded(self, body_hist, depth_latent, cmd, alpha_d=None):
        depth_b = student_depth(depth_latent, cmd, alpha_d) if self.causal_carry else depth_latent
        z_b = self.encode_cmd(body_hist, depth_b, cmd)
        body = self.student_actor_body(body_hist, z_b) if self.causal_carry else body_hist
        return self.actor_from_student_latent(body, depth_b, z_b)

    def forward_deploy(self, body_hist, depth, cmd, alpha_d=None, *, return_raw_finite: bool = False):
        raw = self.command_encoded(body_hist, self.encode_depth(depth), cmd, alpha_d)
        if return_raw_finite:
            raw_finite = torch.isfinite(raw).all(-1)
            return raw.clamp(-20, 20), raw_finite
        return raw.clamp(-20, 20)

    def vectors(self, body, priv):
        history = self.body_norm(body).flatten(1)
        body_features = history if self.direct_body else run_mlp(self.body_encoder, history)
        return body_features, self.encode_priv(priv)

    def command(self, features, latest_body=None):
        output = run_mlp(self.actor, features)
        if self.variant == "direct_body":
            output = output + latest_body[..., :29] / self.action_scale
        return output

    def actor_depth(self, depth, priv, depth_dropout=False):
        if not self.causal_carry:
            return depth
        keep = priv[..., self.presence_index:self.presence_index + 1].bool()
        if depth_dropout:
            keep = keep & (torch.rand(keep.shape, device=keep.device) >= .1)
        return torch.where(keep, depth, 0.)

    def actor_features(self, body, depth_latent, priv, *, depth_dropout=False):
        p, x = self.vectors(body, priv)
        return torch.cat((p, self.actor_depth(depth_latent, priv, depth_dropout), x), -1)

    def act_encoded(self, body, depth_latent, priv, *, depth_dropout=False):
        return self.command(self.actor_features(body, depth_latent, priv, depth_dropout=depth_dropout), body[:, -1])

    def encode_all(self, body, depth, priv):
        if self.direct_body:
            return torch.cat((self.encode_depth(depth), self.encode_priv(priv)), -1)
        p, x = self.vectors(body, priv)
        return torch.cat((p, self.encode_depth(depth), x), -1)

    def forward(self, body, depth, priv, *, depth_dropout=False):
        return self.act_encoded(body, self.encode_depth(depth), priv, depth_dropout=depth_dropout)

    def eval_action(self, body, depth, priv, alive, stats, worlds, check_swap, *, return_raw_finite: bool = False):
        p, x = self.vectors(body, priv)
        def action(z):
            return self.command(torch.cat((p, self.actor_depth(z, priv), x), -1), body[:, -1])
        return self._eval_depth_action(self.encode_depth(depth), action, alive, stats, worlds, check_swap,
                                       return_raw_finite=return_raw_finite)

    def eval_command_action(self, body, depth, cmd, alive, stats, worlds, check_swap, alpha_d=None, *,
                            return_raw_finite: bool = False):
        def action(z):
            return self.command_encoded(body, z, cmd, alpha_d)
        return self._eval_depth_action(self.encode_depth(depth), action, alive, stats, worlds, check_swap,
                                       return_raw_finite=return_raw_finite)

    @staticmethod
    def _eval_depth_action(z, predict, alive, stats, worlds, check_swap, *, return_raw_finite: bool = False):
        raw = predict(z)
        raw_finite = torch.isfinite(raw).all(-1)
        if getattr(stats, "commands", None) is not None:
            stats.add_commands(worlds, raw, alive)
        action = raw.clamp(-20, 20)
        if check_swap:
            # Rotate the live worlds. An ended rollout cannot donate a stale image.
            rank = alive.long().cumsum(0)
            count = rank[-1]
            donor_rank = (rank - 1 + (count // 3).clamp_min(1)) % count.clamp_min(1)
            donor = torch.searchsorted(rank, donor_rank, right=True).clamp_max(len(rank) - 1)
            swapped = predict(z[donor])
            valid = alive & (count > 1) & raw_finite & torch.isfinite(swapped).all(-1)
            stats.add_depth_swap(worlds, (swapped.clamp(-20, 20) - action).square().mean(-1), valid)
        return (action, raw_finite) if return_raw_finite else action

    @torch.no_grad()
    def update_norms(self, body, depth, priv):
        self.body_norm.update(body)
        self.priv_norm.update(priv)
        self.depth_norm.update(depth.flatten(1))


class ReconstructionHeads(nn.Module):
    def __init__(self, hist, variant="original", *, with_commands=False, cmd_dim: int = 7,
                 with_event_head=False, event_hidden_dim=2048, v4_depth_encoder=False):
        super().__init__()
        if with_event_head:
            with torch.random.fork_rng(devices=[]):
                self.contact_event_head = nn.Linear(event_hidden_dim, 3)
        dims = LATENT_DIMS[variant]
        depth_dim, priv_dim = dims[-2:]
        self.geometry_supervision = variant in GEOMETRY_VARIANTS
        if variant not in DIRECT_VARIANTS:
            self.body = mlp(dims[0], [256, 512], hist * BODY)
        priv_hidden = [512, 1024] if self.geometry_supervision else [256, 512]
        self.priv = mlp(priv_dim, priv_hidden, BOX_PRIV + GOAL_DIM if variant in CAUSAL_VARIANTS else PRIV)
        self.depth = nn.Sequential(
            nn.Linear(depth_dim, 32 * 5 * 8), nn.ELU(), nn.Unflatten(1, (32, 5, 8)),
            nn.ConvTranspose2d(32, 32, 3, stride=2, padding=1, output_padding=(0, 1)), nn.ELU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=(1, 1)), nn.ELU(),
            nn.Conv2d(16, 1, 3, padding=1), nn.Sigmoid(),
        ).to(memory_format=torch.channels_last)
        if with_commands or self.geometry_supervision or v4_depth_encoder:
            self.depth_box_head = mlp(depth_dim, [128], 10)
        if with_commands:
            aux_dim = (18 if cmd_dim == 10 else 14) if variant in CAUSAL_VARIANTS else 17
            self.cmd_aux_head = mlp(priv_dim, [256], aux_dim)

    def losses(self, policy, body, clean_body, priv, clean_priv, depth, clean_depth):
        p = run_mlp(policy.body_encoder, policy.body_norm(body).flatten(1))
        body_loss = F.l1_loss(run_mlp(self.body, p), policy.body_norm(clean_body).flatten(1))
        return (body_loss, *self.sensor_losses(policy, priv, clean_priv, depth, clean_depth))

    def sensor_losses(self, policy, priv, clean_priv, depth, clean_depth):
        image = self.reconstruct_depth(policy.encode_depth(depth))
        return self.priv_loss(policy, priv, clean_priv), F.l1_loss(image, clean_depth.float())

    def priv_loss(self, policy, priv, clean_priv):
        x = policy.encode_priv(priv)
        pred = run_mlp(self.priv, x)
        tgt = policy.normalize_priv(clean_priv)
        err = (pred - tgt).abs()
        presence, goal_start = policy.presence_index, policy.goal_offset
        box_start = goal_start - BOX_PRIV
        box = err[:, box_start:goal_start]
        robot_goal = err[:, goal_start:presence]
        if self.geometry_supervision:
            box = torch.cat((box[:, :3], 3 * box[:, 3:9], box[:, 9:]), -1)
            # Each of the ten reference frames ends with the 29 joint velocities.
            reference = robot_goal.unflatten(-1, (10, 73))
            robot_goal = torch.cat((reference[..., :44], 3 * reference[..., 44:]), -1).flatten(1)
        present = clean_priv[:, presence]
        masked = lambda group: (group.mean(-1) * present).sum() / present.sum().clamp_min(1)
        root = err[:, :box_start].mean() if box_start else 0.
        return (root + masked(box) + robot_goal.mean()
                + F.binary_cross_entropy_with_logits(pred[:, presence], present)
                + masked(err[:, presence + 1:])) / (5 if box_start else 4)

    def reconstruct_depth(self, z):
        with torch.autocast(z.device.type, dtype=networks.AMP_DTYPE, enabled=networks.AMP_DTYPE is not None):
            return self.depth(z).float()
