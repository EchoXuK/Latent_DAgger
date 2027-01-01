"""World model, policy (motion encoder + shared decoder), and critic (SuperMimic paper Table A.4)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F

from .box_carry import BOX_FEATURE_DIM, box_features, mask_box_state
from .table_geom import WM_TABLE_FEATURE_DIM, table_meta_features
from .mdp import inv_dim, invariant_features
from .rotations import mm3, mv3, so3_exp, so3_log, yaw_mat


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    # Retained for callers selecting no-sync training. All updates use device masks.
    no_sync: bool = False

    @torch.no_grad()
    def update(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        x = x.reshape(-1, x.shape[-1]).float()
        if mask is None:
            n = self.count.new_full((), x.shape[0])
            m, v = x.mean(0), x.var(0, unbiased=False)
        else:
            valid = mask.reshape(-1, 1).bool()
            x = torch.where(valid, x, 0.)
            n = valid.sum().float()
            m = x.sum(0) / n.clamp_min(1)
            v = torch.where(valid, (x - m).square(), 0.0).sum(0) / n.clamp_min(1)
        tot = self.count + n
        delta = m - self.mean
        den = tot.clamp_min(1)
        mean = self.mean + delta * n / den
        var = (self.var * self.count + v * n + delta**2 * self.count * n / den) / den
        updating = (self.count < self.max_count) & (n > 0)
        # Collection normalizers also run outside optimizer transactions.
        live = updating & mean.isfinite().all() & var.isfinite().all()
        self.mean.copy_(torch.where(live, mean, self.mean))
        self.var.copy_(torch.where(live, var, self.var))
        self.count.copy_(torch.where(live, tot, self.count))
        return ~updating | live

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


# bf16 autocast for MLP matmuls only (state integration, FK, rewards stay fp32)
AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


def route_dynamics_actions(action, previous, lag, mode, zero, full):
    """Route only the dynamics inputs. History still receives the actual policy action."""
    if mode == "legacy" or lag is None:
        return action, previous
    delayed = lag >= full - 1e-4
    immediate = lag <= zero + 1e-4
    if mode == "layer1_stopgrad":
        return torch.where(delayed, action.detach(), action), torch.where(immediate, previous.detach(), previous)
    if mode == "layer2_structural":
        return torch.where(delayed, previous, action), torch.where(immediate, action, previous)
    raise ValueError(f"Unresolved wm_lag_mode={mode!r}")


def joint_wrist_loss(logits, wrists):
    """One joint NLL per pair, in the same units as the sum of two wrist BCEs."""
    labels = 2 * wrists[..., 0].long() + wrists[..., 1].long()
    return F.cross_entropy(logits.reshape(-1, 4), labels.reshape(-1), reduction="none").reshape(*labels.shape, 1)


def contact_mode_id(contact, boxed):
    """Bit order: left foot, right foot, left wrist, right wrist. No box implies wrists 00."""
    lf, rf, lw, rw = contact.long().unbind(-1)
    return 8 * lf + 4 * rf + torch.where(boxed, 2 * lw + rw, 0)


def joint_contact_loss(logits, contact, boxed):
    labels = contact_mode_id(contact, boxed)
    return F.cross_entropy(logits.reshape(-1, 16), labels.flatten(), reduction="none").view_as(labels)


class WorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, a_t, xi) predicting frame-local state increments.

    With ``use_prev_action`` the model also sees a_{t-1}: delayed actuators still track the previous
    action's target during the first physics steps of a control step.
    """

    def __init__(self, num_j: int, xi_dim: int, use_prev_action: bool = False, hidden=(2048, 2048, 2048),
                 contact_modes: bool = False, structured: bool = False, dt: float = 0.02,
                 object_state: bool = False, visual_dim: int = 0, vector_dims: tuple = (), reference_dim: int = 0,
                 causal_visual_dim: int = 0, wrist_kin=None, legacy_wrist_geometry: bool = False,
                 joint_wrist_contact: bool = False, wrist_contact_modes: bool = False,
                 joint_contact_modes: bool = False, joint_prior_head: bool = False, table_meta: bool = False):
        """``contact_modes`` (InstantTrack): the last layer predicts the two feet's next-step ground contact
        and one increment head per contact mode (flight, left, right, double support); the increment is the
        mixture of the heads weighted by the predicted mode probabilities, so each head stays smooth within
        its mode instead of one MLP smoothing across touch-down and lift-off."""
        super().__init__()
        self.num_j = num_j
        self.use_prev_action = use_prev_action
        self.contact_modes = contact_modes
        self.object_state = object_state
        if table_meta and not object_state:
            raise ValueError("table_meta requires object_state")
        self.use_table_meta = bool(table_meta)
        self.table_in_dim = WM_TABLE_FEATURE_DIM if self.use_table_meta else 0
        self.causal_carry = causal_visual_dim > 0
        if self.causal_carry and (not object_state or not contact_modes or visual_dim or vector_dims or reference_dim):
            raise ValueError("Causal carry requires box state and foot-contact modes")
        if wrist_kin is not None and not self.causal_carry:
            raise ValueError("Wrist geometry requires causal carry dynamics")
        if joint_contact_modes and wrist_contact_modes:
            raise ValueError("Joint contact modes replace both separate dynamics heads")
        self.joint_contact_modes = joint_contact_modes
        if joint_prior_head and not joint_contact_modes:
            raise ValueError("joint_prior_head requires joint_contact_modes")
        if joint_prior_head:
            with torch.random.fork_rng(devices=[]):
                self.prior_head = nn.Linear(hidden[-1], 16)
        joint_wrist_contact = joint_wrist_contact or wrist_contact_modes or joint_contact_modes
        if joint_wrist_contact and not self.causal_carry:
            raise ValueError("Joint wrist contact requires causal carry dynamics")
        self.joint_wrist_contact = joint_wrist_contact
        self.wrist_kin = wrist_kin
        self.legacy_wrist_geometry = legacy_wrist_geometry
        # ``structured`` = semi-implicit integration (positions follow the predicted velocities,
        # the net predicts velocity increments plus small position corrections)
        self.structured, self.dt = structured, dt
        self.robot_in_dim = inv_dim(num_j) + num_j * (2 if use_prev_action else 1) + xi_dim
        self.in_dim = self.robot_in_dim + BOX_FEATURE_DIM * object_state + self.table_in_dim
        self.robot_out_dim = 12 + 2 * num_j
        self.out_dim = self.robot_out_dim + 12 * object_state
        # Four residuals in the same normalized coordinates as the foot mixture.
        # Preserve initialization of every existing layer and the training RNG.
        self.wrist_dynamics_head = None
        if wrist_contact_modes:
            with torch.random.fork_rng(devices=[]):
                self.wrist_dynamics_head = nn.Linear(hidden[-1], 4 * self.out_dim)
            nn.init.zeros_(self.wrist_dynamics_head.weight)
            nn.init.zeros_(self.wrist_dynamics_head.bias)
        n_out = 4 * self.out_dim + 2 if contact_modes else self.out_dim
        if joint_contact_modes:
            n_out = 16 * self.out_dim
        self.visual_dim = causal_visual_dim or visual_dim
        latent_dim = visual_dim + sum(vector_dims)
        if visual_dim:
            assert object_state and not contact_modes
            n_out += 4 + visual_dim
        if self.visual_dim:
            z_dim = causal_visual_dim or latent_dim
            self.register_buffer("z_mean", torch.zeros(z_dim))
            self.register_buffer("z_std", torch.ones(z_dim))
            self.register_buffer("dz_std", torch.ones(z_dim))
        if vector_dims:
            body_dim, priv_dim = vector_dims
            n_out += body_dim
        net = mlp(self.in_dim + latent_dim, list(hidden), n_out, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        if visual_dim:
            nn.init.constant_(net[-1].bias[self.out_dim:self.out_dim + 4], -3.)
        if vector_dims or self.causal_carry:
            self.net, self.dynamics_head = net[:-1], net[-1]
        else:
            self.net = net
        if vector_dims:
            self.priv_delta = mlp(hidden[-1] + reference_dim, [512], priv_dim, act=nn.SiLU)
            nn.init.zeros_(self.priv_delta[-1].weight)
            nn.init.zeros_(self.priv_delta[-1].bias)
        if self.causal_carry:
            wrist_dim = 16 if joint_contact_modes else 4 if joint_wrist_contact else 2
            if wrist_kin is None:
                self.wrist_head = wrist_output = nn.Linear(hidden[-1], wrist_dim)
            else:
                self.palm_chain = wrist_kin.body_chain(("left_palm_link", "right_palm_link"))
                self.wrist_head = mlp(hidden[-1] + 18, [128], wrist_dim, act=nn.SiLU, layer_norm=not legacy_wrist_geometry)
                wrist_output = self.wrist_head[-1]
            nn.init.zeros_(wrist_output.weight)
            if joint_contact_modes:
                nn.init.zeros_(wrist_output.bias)
            elif joint_wrist_contact:
                with torch.no_grad():
                    wrist_output.bias.copy_(wrist_output.bias.new_tensor([0., -3., -3., -6.]))
            else:
                nn.init.constant_(wrist_output.bias, -3.)
            state_dim = inv_dim(num_j) + BOX_FEATURE_DIM
            self.depth_dynamics = mlp(2 * state_dim + self.visual_dim, [512, 512], self.visual_dim,
                                      act=nn.SiLU, layer_norm=True)
            nn.init.zeros_(self.depth_dynamics[-1].weight)
            nn.init.zeros_(self.depth_dynamics[-1].bias)
        self.in_norm = RunningNorm(self.robot_in_dim)
        self.out_norm = RunningNorm(self.robot_out_dim, eps=1e-4)
        # scale of the plain frame-local increments, used to normalize the training loss (equal to out_norm
        # unless ``structured`` changes what the network outputs)
        self.inc_norm = RunningNorm(self.robot_out_dim, eps=1e-4)
        if object_state:
            self.box_in_norm = RunningNorm(BOX_FEATURE_DIM - 1)
            self.box_out_norm = RunningNorm(12, eps=1e-4)
            self.box_inc_norm = RunningNorm(12, eps=1e-4)
        if self.use_table_meta:
            self.table_in_norm = RunningNorm(9)

    def inputs(self, S, a, a_prev, xi_n, scene=None, table_meta=None):
        features = (invariant_features(S), a)
        if self.use_prev_action:
            features += (a_prev,)
        features += (xi_n,)
        if self.object_state:
            features += (box_features(S, scene),)
        if self.use_table_meta:
            features += (table_meta_features(S, scene, table_meta),)
        return torch.cat(features, -1)

    def update_normalizers(self, inputs, targets, increments, scene=None, mask=None):
        self.in_norm.update(inputs[..., :self.robot_in_dim], mask)
        self.out_norm.update(targets[..., :self.robot_out_dim], mask)
        self.inc_norm.update(increments[..., :self.robot_out_dim], mask)
        if self.object_state:
            present = scene[..., 0].bool()
            if mask is not None:
                present = present & mask
            self.box_in_norm.update(inputs[..., self.robot_in_dim + 1:self.robot_in_dim + BOX_FEATURE_DIM], present)
            self.box_out_norm.update(targets[..., self.robot_out_dim:], present)
            self.box_inc_norm.update(increments[..., self.robot_out_dim:], present)
        if self.use_table_meta:
            tbl = inputs[..., self.robot_in_dim + BOX_FEATURE_DIM:].unflatten(-1, (2, 10))
            active = tbl[..., 0].bool()
            if mask is not None:
                active = active & mask.unsqueeze(-1)
            self.table_in_norm.update(tbl[..., 1:], active)

    # weight of the new velocity in the position drift: n semi-implicit substeps with a linearly changing
    # velocity give sum_k k/n / n = (n + 1) / (2 n); n = 4 substeps -> 0.625 (measured residual std of the
    # joint-position increment: 16 % with 0.5, 11 % with 0.625, 17 % with 1.0)
    DRIFT_W = 0.625

    def _drift(self, S, v1, w1, qd1):
        """Semi-implicit position update implied by the old and new velocities, in the frames of the
        increments: yaw frame for the root position, body frame for the rotation vector."""
        p, R, v, w, q, qd = S[:6]
        H = yaw_mat(R)
        a, b = self.dt * (1 - self.DRIFT_W), self.dt * self.DRIFT_W
        return (mv3(H.transpose(-1, -2), a * v + b * v1), mv3(R.transpose(-1, -2), a * w + b * w1), a * qd + b * qd1)

    def _box_drift(self, S, v1, w1):
        _, box_R, v, w = S[6:]
        heading_t = yaw_mat(S[1]).transpose(-1, -2)
        a, b = self.dt * (1 - self.DRIFT_W), self.dt * self.DRIFT_W
        return mv3(heading_t, a * v + b * v1), mv3(box_R.transpose(-1, -2), a * w + b * w1)

    def normalize_targets(self, targets):
        robot = self.out_norm(targets[..., :self.robot_out_dim])
        if not self.object_state:
            return robot
        return torch.cat((robot, self.box_out_norm(targets[..., self.robot_out_dim:])), -1)

    def targets(self, S, S1):
        """Regression targets of the network: the frame-local increments, or with ``structured`` the
        velocity increments plus the position corrections on top of the semi-implicit drift."""
        inc = self.increments(S, S1)
        if not self.structured:
            return inc
        J = self.num_j
        dp, dth, dv, dw, dq, dqd = inc[..., :self.robot_out_dim].split((3, 3, 3, 3, J, J), -1)
        gp, gth, gq = self._drift(S, S1[2], S1[3], S1[5])
        targets = (dp - gp, dth - gth, dv, dw, dq - gq, dqd)
        if self.object_state:
            dp, dth, dv, dw = inc[..., self.robot_out_dim:].split(3, -1)
            gp, gth = self._box_drift(S, S1[8], S1[9])
            targets += (dp - gp, dth - gth, dv, dw)
        return torch.cat(targets, -1)

    @staticmethod
    def increments(S, S1):
        """Frame-local increments from S to S1."""
        p, R, v, w, q, qd = S[:6]
        p1, R1, v1, w1, q1, qd1 = S1[:6]
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        delta = (mv3(H.transpose(-1, -2), p1 - p), so3_log(mm3(Rt, R1)),
                 mv3(Rt, v1 - v), mv3(Rt, w1 - w), q1 - q, qd1 - qd)
        if len(S) > 6:
            box_p, box_R, box_v, box_w = S[6:]
            p1, R1, v1, w1 = S1[6:]
            Ht = H.transpose(-1, -2)
            delta += (mv3(Ht, p1 - box_p), so3_log(mm3(box_R.transpose(-1, -2), R1)),
                      mv3(Ht, v1 - box_v), mv3(Ht, w1 - box_w))
        return torch.cat(delta, -1)

    def step(self, S, a, a_prev, xi_n, scene=None, table_meta=None):
        return self.step_c(S, a, a_prev, xi_n, scene, table_meta)[0]

    def step_c(self, S, a, a_prev, xi_n, scene=None, table_meta=None):
        """Next state and next-step foot-contact logits (B, 2), or None without ``contact_modes``."""
        table_args = {} if table_meta is None else dict(table_meta=table_meta)
        if self.joint_contact_modes:
            state, logits = self.step_carry(S, a, a_prev, xi_n, scene, **table_args)
            feet = logits.unflatten(-1, (2, 2, 4))
            left = feet.logsumexp((-1, -2))
            right = feet.logsumexp((-1, -3))
            return state, torch.stack((left[..., 1] - left[..., 0], right[..., 1] - right[..., 0]), -1)
        if self.wrist_dynamics_head is not None:
            state, contact = self.step_carry(S, a, a_prev, xi_n, scene, **table_args)
            return state, contact[..., :2]
        y = run_mlp(self.net, self._features(S, a, a_prev, xi_n, scene, table_meta))
        if self.causal_carry:
            y = run_mlp(self.dynamics_head, y)
        return self._step_physics(S, y, scene)

    @staticmethod
    def lift_independent_wrist_head_state(old_sd, new_model):
        """Lift only a legacy final affine layer. Keep the input checkpoint immutable."""
        if not new_model.joint_wrist_contact or new_model.joint_contact_modes:
            return old_sd
        head = new_model.wrist_head
        prefix = "wrist_head." if isinstance(head, nn.Linear) else f"wrist_head.{len(head)-1}."
        if prefix + "weight" not in old_sd or old_sd[prefix + "weight"].shape[0] != 2:
            return old_sd
        lifted = old_sd.copy()
        for suffix in ("weight", "bias"):
            key = prefix + suffix
            left, right = old_sd[key].unbind(0)
            lifted[key] = torch.stack((torch.zeros_like(left), right, left, left + right))
        return lifted

    def contact_probabilities(self, logits, return_both_feet=False):
        """Return four contact marginals and optional joint wrist probabilities indexed by 2*L+R."""
        if self.joint_contact_modes:
            modes = F.softmax(logits, -1).unflatten(-1, (4, 4))
            feet, wrists = modes.sum(-1), modes.sum(-2)
            result = torch.stack((feet[..., 2] + feet[..., 3], feet[..., 1] + feet[..., 3],
                                wrists[..., 2] + wrists[..., 3], wrists[..., 1] + wrists[..., 3]), -1), wrists
            return (*result, feet[..., 3]) if return_both_feet else result
        if not self.joint_wrist_contact:
            return (logits.sigmoid(), None, None) if return_both_feet else (logits.sigmoid(), None)
        joint = F.softmax(logits[..., 2:], dim=-1)
        left = joint[..., 2] + joint[..., 3]
        right = joint[..., 1] + joint[..., 3]
        result = torch.cat((logits[..., :2].sigmoid(), left.unsqueeze(-1), right.unsqueeze(-1)), -1), joint
        return (*result, None) if return_both_feet else result

    def step_carry(self, S, a, a_prev, xi_n, scene, *, detach_wrist_state: bool = True,
                   return_prior=False, detach_prior=False, table_meta=None):
        """Return the next state and either 16 joint logits or legacy foot and wrist logits."""
        hidden = run_mlp(self.net, self._features(S, a, a_prev, xi_n, scene, table_meta))
        raw = run_mlp(self.dynamics_head, hidden)
        if self.joint_contact_modes:
            modes = raw.unflatten(-1, (16, self.out_dim))
            allowed = scene[..., :1].bool() | (torch.arange(16, device=hidden.device) % 4 == 0)
            prior = None
            if hasattr(self, "prior_head"):
                prior = self.prior_head(hidden.detach() if detach_prior else hidden)
                prior = prior.masked_fill(~allowed, torch.finfo(prior.dtype).min)
            elif return_prior:
                raise ValueError("return_prior requires joint_prior_head")
            gate_input = hidden
            if self.wrist_kin is not None:
                estimate = (modes.mean(-2) if prior is None else
                            (modes * prior.softmax(-1).unsqueeze(-1)).sum(-2))
                provisional = self._next_state(S, estimate, scene)
                geom = self.wrist_geometry(provisional, scene, detach_state=detach_wrist_state)
                gate_input = torch.cat((hidden, geom), -1)
            logits = run_mlp(self.wrist_head, gate_input)
            # A finite sentinel keeps rollout nonfinite checks meaningful on empty-handed scenes.
            logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
            delta = (modes * F.softmax(logits, -1).unsqueeze(-1)).sum(-2)
            result = (self._next_state(S, delta, scene), logits)
            if return_prior:
                result += (prior,)
            return result
        base, feet = self._physics_delta(raw)
        # Use the uncorrected prediction for the existing wrist geometry features.
        # The final integration starts from S, never from the provisional state.
        S1 = self._next_state(S, base, scene)
        wrist_input = hidden
        if self.wrist_kin is not None:
            geom = self.wrist_geometry(S1, scene, detach_state=detach_wrist_state)
            wrist_input = torch.cat((hidden, geom), -1)
        wrists = run_mlp(self.wrist_head, wrist_input)
        if self.wrist_dynamics_head is not None:
            # 00, 01, 10, 11. Physics gradients also reach the contact logits.
            modes = run_mlp(self.wrist_dynamics_head, hidden).unflatten(-1, (4, self.out_dim))
            correction = (modes * F.softmax(wrists, dim=-1).unsqueeze(-1)).sum(-2)
            delta = base + torch.where(scene[..., :1].bool(), correction, 0.)
            S1 = self._next_state(S, delta, scene)
        return S1, torch.cat((feet, wrists), -1)

    def wrist_geometry(self, state, scene, *, detach_state: bool = True):
        """For each palm, six signed face offsets (outside positive) and three box-local velocity components."""
        if detach_state:
            state = tuple(s.detach() for s in state)
        palm, _, palm_v, _ = self.wrist_kin.forward(*state[:6], body_chain=self.palm_chain)
        box_p, box_R, box_v, box_w = state[6:]
        delta = palm - box_p.unsqueeze(-2)
        box_Rt = box_R.transpose(-1, -2).unsqueeze(-3)
        local = mv3(box_Rt, delta)
        half = scene[..., None, 1:4]
        relative = palm_v - box_v.unsqueeze(-2) - torch.cross(box_w.unsqueeze(-2).expand_as(delta), delta, dim=-1)
        local_v = mv3(box_Rt, relative)
        positive, negative = local - half, -local - half
        if not self.legacy_wrist_geometry:
            positive, negative = (positive / .15).tanh(), (negative / .15).tanh()
            local_v = (local_v / .5).tanh()
        features = torch.cat((positive, negative, local_v), -1).flatten(-2)
        return torch.where(scene[..., :1].bool(), features, 0.)

    def _step_physics(self, S, y, scene):
        delta, logits = self._physics_delta(y)
        return self._next_state(S, delta, scene), logits

    def _physics_delta(self, y):
        logits = None
        if self.contact_modes:
            logits = y[..., -2:]
            cl, cr = torch.sigmoid(logits).unbind(-1)
            mode_w = torch.stack(((1 - cl) * (1 - cr), cl * (1 - cr), (1 - cl) * cr, cl * cr), -1)
            y = (y[..., :-2].unflatten(-1, (4, self.out_dim)) * mode_w.unsqueeze(-1)).sum(-2)
        return y, logits

    def _features(self, S, a, a_prev, xi_n, scene, table_meta=None):
        x = self.inputs(S, a, a_prev, xi_n, scene, table_meta)
        features = self.in_norm(x[..., :self.robot_in_dim])
        if self.object_state:
            box_end = self.robot_in_dim + BOX_FEATURE_DIM
            features = torch.cat((features, self._normalized_box_features(x[..., self.robot_in_dim:box_end])), -1)
            if self.use_table_meta:
                features = torch.cat((features, self._normalized_table_features(x[..., box_end:])), -1)
        return features

    def _normalized_table_features(self, x):
        tbl = x.unflatten(-1, (2, 10))
        active = tbl[..., :1]
        cont = self.table_in_norm(tbl[..., 1:])
        return torch.cat((active, torch.where(active.bool(), cont, 0.)), -1).flatten(-2)

    def _normalized_box_features(self, x):
        presence = x[..., :1]
        box = self.box_in_norm(x[..., 1:])
        return torch.cat((presence, torch.where(presence.bool(), box, 0.0)), -1)

    def _next_state(self, S, y, scene):
        d = y[..., :self.robot_out_dim] * self.out_norm.std() + self.out_norm.mean
        if self.object_state:
            box_delta = y[..., self.robot_out_dim:] * self.box_out_norm.std() + self.box_out_norm.mean
            d = torch.cat((d, box_delta), -1)
        return self.integrate(S, d, scene)

    def step_latent(self, S, a, a_prev, xi_n, scene, z, next_reference=None, *, return_prior=False, detach_prior=False, table_meta=None):
        if self.causal_carry:
            if next_reference is not None:
                raise ValueError("Causal carry predicts only the depth latent")
            table_args = {} if table_meta is None else dict(table_meta=table_meta)
            # Fitting always uses detached geometry, including the legacy positional call.
            if self.joint_contact_modes:
                result = self.step_carry(S, a, a_prev, xi_n, scene, detach_wrist_state=True,
                                         return_prior=return_prior, detach_prior=detach_prior, **table_args)
            else:
                result = self.step_carry(S, a, a_prev, xi_n, scene, **table_args)
            S1, contact = result[:2]
            return (S1, contact, self.step_depth(S, S1, scene, z)) + result[2:]
        x = self._features(S, a, a_prev, xi_n, scene, table_meta)
        y = run_mlp(self.net, torch.cat((x, (z - self.z_mean) / self.z_std), -1))
        if next_reference is not None:
            # The known command window conditions only the privileged increment.
            priv_delta = run_mlp(self.priv_delta, torch.cat((y, next_reference), -1))
            y = torch.cat((run_mlp(self.dynamics_head, y), priv_delta), -1)
        physics, contact, dz = y.split((self.out_dim, 4, z.shape[-1]), -1)
        return self._next_state(S, physics, scene), contact, z + dz * self.dz_std

    @torch.no_grad()
    def _depth_state_features(self, S, scene):
        robot = invariant_features(S)
        end = robot.shape[-1]
        robot = (robot - self.in_norm.mean[:end]) / self.in_norm.std()[:end]
        return torch.cat((robot, self._normalized_box_features(box_features(S, scene))), -1)

    def step_depth(self, S, S1, scene, z):
        """Predict a bounded visual residual from detached physical features."""
        features = torch.cat((self._depth_state_features(S, scene), self._depth_state_features(S1, scene),
                              (z - self.z_mean) / self.z_std), -1)
        dz = run_mlp(self.depth_dynamics, features) * self.dz_std
        return (z + dz).clamp(-1., 1.)

    @torch.no_grad()
    def update_latent_stats(self, targets, initial, valid, norm_mask=None):
        """EMA input and residual scales from continuous transitions, plus target variance for the loss."""
        mask = valid[..., None].bool()
        count = valid.sum().clamp_min(1)
        targets = torch.where(mask, targets, 0.)
        mean = targets.sum((0, 1)) / count
        variance = torch.where(mask, (targets - mean).square(), 0.).sum((0, 1)) / count
        previous = torch.cat((initial[:, None], targets[:, :-1]), 1)
        stats_mean, stats_variance, rate = mean, variance, mask.any().float() * .01
        if norm_mask is not None:
            mask = mask & norm_mask[..., None]
            count = mask.sum()
            rate = (count > 0).float() * .01
            count = count.clamp_min(1)
            stats_mean = torch.where(mask, targets, 0.).sum((0, 1)) / count
            stats_variance = torch.where(mask, (targets - stats_mean).square(), 0.).sum((0, 1)) / count
        mean_square_delta = torch.where(mask, (targets - previous).square(), 0.).sum((0, 1)) / count
        self.z_mean.lerp_(stats_mean, rate)
        self.z_std.lerp_(stats_variance.sqrt().clamp_min(.001), rate)
        self.dz_std.lerp_(mean_square_delta.sqrt().clamp_min(.001), rate)
        return variance

    @torch.no_grad()
    def update_visual_stats(self, z, z0, valid):
        return self.update_latent_stats(z, z0, valid)

    def integrate(self, S, d, scene=None):
        """Next state from the denormalized network output ``d`` (the layout of ``targets``)."""
        p, R, v, w, q, qd = S[:6]
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d[..., :self.robot_out_dim].split((3, 3, 3, 3, self.num_j, self.num_j), -1)
        v1 = v + mv3(R, dv)
        w1 = w + mv3(R, dw)
        qd1 = qd + dqd
        if self.structured:
            gp, gth, gq = self._drift(S, v1, w1, qd1)
            dp, dth, dq = dp + gp, dth + gth, dq + gq
        p1 = p + mv3(H, dp)
        R1 = mm3(R, so3_exp(dth))
        S1 = (p1, R1, v1, w1, q + dq, qd1)
        if self.object_state:
            box_p, box_R, box_v, box_w = S[6:]
            dp, dth, dv, dw = d[..., self.robot_out_dim:].split(3, -1)
            v1, w1 = box_v + mv3(H, dv), box_w + mv3(H, dw)
            if self.structured:
                gp, gth = self._box_drift(S, v1, w1)
                dp, dth = dp + gp, dth + gth
            box = (box_p + mv3(H, dp), mm3(box_R, so3_exp(dth)), v1, w1)
            S1 += mask_box_state(box, scene[..., 0].bool())
        return S1

    @staticmethod
    def state_error(S_hat, S):
        """Frame-local state error components (same layout as ``targets``)."""
        return WorldModel.increments(S, S_hat)


class Policy(nn.Module):
    """a = dec(enc(g), o_{t-9:t}); deterministic, latent z in R^32 bounded by tanh.

    ``ref_skip`` = (offset, q0, alpha) (--pi_ref_skip): reference-action skip connection,
    a = (q_ref(f+1) - q0) / alpha + dec(...), with q_ref(f+1) read from the raw (unnormalized) goal vector at
    ``offset``; the network only learns the correction to tracking the reference with the PD controller."""

    def __init__(self, obs_dim: int, goal_dim: int, act_dim: int, hist: int = 10, z_dim: int = 32,
                 enc_hidden=(2048, 1024, 512, 256), dec_hidden=(2048, 1024, 512, 256), ref_skip=None):  # fmt: skip
        super().__init__()
        self.hist = hist
        self.ref_off = None
        if ref_skip is not None:
            self.ref_off = ref_skip[0]
            self.register_buffer("ref_q0", torch.tensor(ref_skip[1], dtype=torch.float32))
            self.register_buffer("ref_alpha", torch.tensor(ref_skip[2], dtype=torch.float32))
        self.enc = mlp(goal_dim, list(enc_hidden), z_dim)
        self.dec = mlp(z_dim + obs_dim * hist, list(dec_hidden), act_dim)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last. ``z`` (optional) is
        ``encode(goal)`` computed beforehand."""
        o = self.obs_norm(obs_hist).flatten(-2)
        if z is None:
            z = self.encode(goal)
        a = run_mlp(self.dec, torch.cat((z, o), -1))
        if self.ref_off is not None:
            q_ref = goal[..., self.ref_off : self.ref_off + a.shape[-1]]
            a = a + (q_ref - self.ref_q0) / self.ref_alpha
        return a

    def encode(self, goal: torch.Tensor) -> torch.Tensor:
        """Motion latent z from the goal features (reference only, independent of the robot state)."""
        return torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))


# Switches of the development code that this release does not have, with their "off" value. Run arguments (args.json,
# the "args" of a checkpoint) of that code still carry them; at the off value they are ignored, any other value
# describes a run that this code cannot rebuild or continue.
PRUNED_OFF = {
    "actor_lam": 1.0, "grad_decay": 1.0, "anchored": False, "demo_replay": False,
    "imag_action_noise": 0.0, "wm_prio": 0.0, "imag_prio": 0.0, "critic_alive": False, "critic_prior": False,
    "critic_grad": 0.0, "critic_ema": 0.0, "lookahead_k": 0, "wm_batches_early": 0, "wm_foot_weight": 0.0,
    "bc_sharp_weight": 0.0, "pi_grad_batch": 0, "no_critic": False, "wm_imag_ema": 0.0, "anchor_coef": 0.0,
    "boot_coef": 1.0, "grad_clip_step": 0.0, "det_frac": 0.0, "wm_load": None, "wm_freeze": False, "wm_ready": 0.0,
    # these also change the networks (inputs or architecture)
    "wm_pd": False, "pi_arch": "mlp", "pi_fourier": None, "pi_goal_feet": False, "wm_contact": 0.0,
}  # fmt: skip
PRUNED_NET = ("wm_pd", "pi_arch", "pi_fourier", "pi_goal_feet", "wm_contact")


def check_pruned(a_: dict, nets_only: bool = False, what: str = "this run") -> None:
    """Raise if the run arguments ``a_`` use a removed switch. ``nets_only``: only the switches that change the
    networks (enough to rebuild and evaluate a policy / world model); otherwise also every removed training switch
    (for tools that recompute the training objective)."""
    keys = PRUNED_NET if nets_only else PRUNED_OFF
    bad = {k: a_[k] for k in keys if k in a_ and a_[k] != PRUNED_OFF[k] and not (PRUNED_OFF[k] is None and not a_[k])}
    if bad:
        raise ValueError(f"{what} uses switches that this code does not have: {bad}")


def evaluation_weights(checkpoint, online=False):
    if online and "pi_live" in checkpoint:
        return checkpoint["pi_live"]
    if online and checkpoint["args"].get("pi_ema", 0):
        raise ValueError("Online evaluation needs a checkpoint containing pi_live")
    return checkpoint["pi"]


def policy_kwargs(a_: dict, robot) -> dict:
    """Policy keyword arguments of a run with the training arguments ``a_``."""
    check_pruned(a_, nets_only=True)
    return {"ref_skip": policy_ref_skip(a_, robot)}


def policy_ref_skip(a_: dict, robot):
    """Policy(ref_skip=...) argument of a run with the training arguments ``a_`` (None without --pi_ref_skip)."""
    if not a_.get("pi_ref_skip", False):
        return None
    from .motion import GOAL_Q_OFFSET

    return (GOAL_Q_OFFSET, robot.default_joint_pos_list(), robot.action_scale_list())


class Critic(nn.Module):
    def __init__(self, in_dim: int, *, conditional: bool = False, student_in_dim: int = 0, student_cmd_dim: int = 0,
                 prev_action_dim: int = 0, mask_unboxed_payload: bool = False,
                 student_base_dim: int | None = None, student_hidden: tuple[int, ...] = (256, 128),
                 student_layernorm: bool = False,
                 student_presence_index: int | None = None, student_unboxed_slice: tuple[int, int] | None = None,
                 presence_indices=(373, 1128), unboxed_payload_slices=((374, 398), (1129, 1279))):
        super().__init__()
        if student_in_dim < 0 or (student_in_dim > 0 and not conditional):
            raise ValueError("student_in_dim requires a conditional Critic")
        self.student_base_dim = in_dim if student_base_dim is None else student_base_dim
        if student_cmd_dim and (student_cmd_dim not in (7, 10)
                                or student_in_dim != self.student_base_dim + student_cmd_dim):
            raise ValueError("student_in_dim must append a 7D or 10D command to the base Critic input")
        self.conditional = conditional
        self.in_dim = in_dim
        self.student_in_dim = student_in_dim
        self.student_presence_index = student_presence_index
        self.student_unboxed_slice = student_unboxed_slice
        if student_presence_index is not None or student_unboxed_slice is not None:
            if student_presence_index is None or student_unboxed_slice is None:
                raise ValueError("student_presence_index and student_unboxed_slice must be provided together")
            a, b = student_unboxed_slice
            if not (self.student_in_dim > 0 and 0 <= student_presence_index < a < b <= self.student_base_dim):
                raise ValueError("invalid student Critic payload layout")
        self.prev_action_dim = prev_action_dim
        self.a_prev_norm = RunningNorm(prev_action_dim) if prev_action_dim else None
        self.mask_unboxed_payload = mask_unboxed_payload
        self.payload = tuple(zip(presence_indices, unboxed_payload_slices, strict=True))
        if mask_unboxed_payload and any(not 0 <= p < a < b <= in_dim for p, (a, b) in self.payload):
            raise ValueError("invalid Critic payload layout")
        self.student_cmd_dim = student_cmd_dim
        self.student_cmd_norm = None
        if student_in_dim > 0:
            self.net = mlp(in_dim + prev_action_dim, [256, 128], 1)
            self.norm = RunningNorm(in_dim)
            self.student_net = mlp(student_in_dim + prev_action_dim, list(student_hidden), 1,
                                   act=nn.SiLU if student_layernorm else nn.ELU, layer_norm=student_layernorm)
            self.student_norm = RunningNorm(self.student_base_dim if student_cmd_dim else student_in_dim)
            if student_cmd_dim:
                self.student_cmd_norm = RunningNorm(6 if student_cmd_dim == 10 else 3)
        else:
            self.net = mlp(in_dim + prev_action_dim + int(conditional), [256, 128], 1)
            self.norm = RunningNorm(in_dim)

    def _student_cmd_cont(self, cmd):
        if self.student_cmd_dim == 10:
            return torch.cat((cmd[..., :3], cmd[..., 7:10]), -1)
        return cmd[..., :3]

    def normalize_student(self, student_x):
        if self.student_cmd_norm is None:
            return self.student_norm(student_x)
        base, cmd = student_x[..., :self.student_base_dim], student_x[..., self.student_base_dim:]
        cont_n = self.student_cmd_norm(self._student_cmd_cont(cmd))
        return torch.cat((self.student_norm(base), cont_n[..., :3], cmd[..., 3:7], cont_n[..., 3:]), -1)

    def update_student_norm(self, student_x, mask=None):
        if self.student_cmd_norm is None:
            return self.student_norm.update(student_x, mask)
        base_ok = self.student_norm.update(student_x[..., :self.student_base_dim], mask)
        return base_ok & self.student_cmd_norm.update(self._student_cmd_cont(student_x[..., self.student_base_dim:]), mask)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # A resumed dual Critic keeps its original statistics, including any freeze at max_count.
        base, cmd = prefix + "student_norm.", prefix + "student_cmd_norm."
        if (self.student_cmd_norm is not None and cmd + "mean" not in state_dict
                and base + "mean" in state_dict and state_dict[base + "mean"].shape == (self.student_in_dim,)):
            for key in ("mean", "var"):
                old = state_dict[base + key]
                state_dict[base + key] = old[:self.student_base_dim]
                state_dict[cmd + key] = self._student_cmd_cont(old[self.student_base_dim:])
            state_dict[cmd + "count"] = state_dict[base + "count"].clone()
        super()._load_from_state_dict(state_dict, prefix, *args)

    def features(self, x, a_prev=None, *, student=False):
        z = self.normalize_student(x) if student else self.norm(x)
        if student and self.student_unboxed_slice is not None:
            p = self.student_presence_index
            a, b = self.student_unboxed_slice
            z = torch.cat((z[..., :a], torch.where(x[..., p:p+1].bool(), z[..., a:b], 0.), z[..., b:]), -1)
        base_dim = self.student_base_dim if student else self.in_dim
        if self.mask_unboxed_payload and base_dim == self.in_dim:
            parts, offset = [], 0
            for p, (a, b) in self.payload:
                parts.extend((z[..., offset:a], torch.where(x[..., p:p+1].bool(), z[..., a:b], 0.)))
                offset = b
            z = torch.cat((*parts, z[..., offset:]), -1)
        if self.a_prev_norm is not None:
            z = torch.cat((z[..., :base_dim], self.a_prev_norm(a_prev), z[..., base_dim:]), -1)
        return z

    def forward(self, x, is_student=None, student_x=None, a_prev=None):
        if self.student_in_dim > 0:
            if student_x is None:
                raise ValueError("Dual-head conditional Critic requires student_x")
            v_b = run_mlp(self.student_net, self.features(student_x, a_prev, student=True)).squeeze(-1)
            if x is None:
                return v_b
            v_a = run_mlp(self.net, self.features(x, a_prev)).squeeze(-1)
            return torch.where(is_student, v_b, v_a)
        features = self.features(x, a_prev)
        if self.conditional:
            features = torch.cat((features, is_student[..., None].to(features.dtype)), -1)
        return run_mlp(self.net, features).squeeze(-1)

    def load_unconditional(self, weights):
        weights = dict(weights)
        if self.student_in_dim > 0:
            in_dim = self.norm.mean.numel()
            if self.student_base_dim == in_dim and self.student_in_dim >= in_dim and "student_net.0.weight" not in weights:
                extra = self.student_in_dim - in_dim
                weights["student_net.0.weight"] = torch.nn.functional.pad(weights["net.0.weight"], (0, extra))
                weights["student_net.0.bias"] = weights["net.0.bias"].clone()
                for layer in (2, 4):
                    weights[f"student_net.{layer}.weight"] = weights[f"net.{layer}.weight"].clone()
                    weights[f"student_net.{layer}.bias"] = weights[f"net.{layer}.bias"].clone()
                # New command channels need their own count even if the teacher norm is already frozen.
                if self.student_cmd_norm is not None:
                    weights["student_cmd_norm.mean"] = torch.zeros_like(self.student_cmd_norm.mean)
                    weights["student_cmd_norm.var"] = torch.ones_like(self.student_cmd_norm.var)
                    weights["student_cmd_norm.count"] = torch.zeros_like(self.student_cmd_norm.count)
                norm_extra = extra - self.student_cmd_dim
                weights["student_norm.mean"] = torch.nn.functional.pad(weights["norm.mean"], (0, norm_extra))
                weights["student_norm.var"] = torch.nn.functional.pad(weights["norm.var"], (0, norm_extra), value=1.)
                weights["student_norm.count"] = weights["norm.count"].clone()
                self.load_state_dict(weights)
                return
            missing, unexpected = self.load_state_dict(weights, strict=False)
            expected = {key for key in self.state_dict()
                        if key.startswith(("student_net.", "student_norm.", "student_cmd_norm."))}
            if set(missing) != expected or unexpected:
                raise ValueError(f"Invalid unconditional Critic weights: missing {missing}, unexpected {unexpected}")
            return
        weights["net.0.weight"] = torch.nn.functional.pad(weights["net.0.weight"], (0, 1))
        self.load_state_dict(weights)


@torch.no_grad()
def migrate_critic_v1_to_v2(ck_critic, live_critic, *, mask_unboxed_payload=False, opt_state=None, new_stats=None):
    """Return migrated weights and expand packed Adam moments in place, preserving command suffixes.

    new_stats maps norm and student_norm to (mean, var) for the base layout.
    Only payload statistics change. Both presence bits describe the same box.
    """
    out = dict(ck_critic)
    extra = live_critic.prev_action_dim if "a_prev_norm.mean" not in out else 0
    if extra:
        for key, value in live_critic.a_prev_norm.state_dict().items():
            out["a_prev_norm." + key] = value.clone()

    def insert(x, base):
        return torch.cat((x[:, :base], x.new_zeros((len(x), extra)), x[:, base:]), 1)

    ids = [i for g in opt_state["param_groups"] for i in g["params"]] if opt_state else []
    names = list(dict(live_critic.named_parameters()))
    for prefix in ("", "student_"):
        key = prefix + "net.0.weight"
        if key not in out:
            continue
        base = live_critic.student_base_dim if prefix else live_critic.in_dim
        if extra:
            out[key] = insert(out[key], base)
            if ids:
                state = opt_state["state"].get(ids[names.index(key)], {})
                for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if name in state:
                        if state[name].shape != ck_critic[key].shape:
                            raise ValueError("incompatible Critic Adam moment")
                        state[name] = insert(state[name], base)
        if not mask_unboxed_payload or base != live_critic.in_dim:
            continue
        norm = prefix + "norm"
        mu, var = (out[norm + "." + k].clone() for k in ("mean", "var"))
        eps = getattr(live_critic, norm).eps
        std = (var + eps**2).sqrt()
        W = out[key].clone()
        c = W.new_zeros(len(W))
        k = torch.zeros_like(c)
        for _, (a, b) in live_critic.payload:
            x = slice(a, b)
            c += W[:, x] @ (-mu[x] / std[x])
            if new_stats and norm in new_stats:
                m, v = (value.to(mu) for value in new_stats[norm])
                k += W[:, x] @ ((m[x] - mu[x]) / std[x])
                W[:, x] *= (v[x] + eps**2).sqrt() / std[x]
                mu[x], var[x] = m[x], v[x]
        p = live_critic.payload[0][0]
        W[:, p] += std[p] * (k - c)
        out[key] = W
        bias = prefix + "net.0.bias"
        out[bias] = out[bias] + (1 - mu[p]) * c + mu[p] * k
        out[norm + ".mean"], out[norm + ".var"] = mu, var
    return out
