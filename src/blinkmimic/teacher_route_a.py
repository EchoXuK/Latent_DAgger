"""Independent Route A teacher rewards and one-shot pre-actor admission checks."""
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .rotations import mm3, mv3, quat_to_mat


@dataclass(frozen=True)
class WristGeomParams:
    chain: tuple
    offset: torch.Tensor
    rotation: torch.Tensor
    half: torch.Tensor


def extract_wrist_geom_params(model, kin, *, prefix=""):
    import mujoco
    from .carry_reset import _collision_geoms

    wrists = ("left_wrist_yaw_link", "right_wrist_yaw_link")
    groups = _collision_geoms(model, wrists, mujoco.mjtGeom.mjGEOM_BOX, prefix)
    if any(len(ids) != 3 for ids in groups):
        raise ValueError("expected exactly three collision boxes per wrist")
    # MJCF compilation may reorder geoms. Keep proximal, middle, tip in local x order.
    ids = [group[model.geom_pos[group, 0].argsort()] for group in groups]

    def tensor(values):
        return torch.tensor(values[ids], dtype=torch.float32, device=kin.device)

    quat = torch.nn.functional.normalize(tensor(model.geom_quat), dim=-1)
    return WristGeomParams(kin.body_chain(wrists), tensor(model.geom_pos), quat_to_mat(quat), tensor(model.geom_size))


def smooth_obb_gap_6axis(p_a, R_a, h_a, p_b, R_b, h_b, *, eps_m=1e-4, eps_r=1e-4, tau=2e-4):
    """Smoothed maximum signed gap in meters along the six box face normals."""
    R_a, R_b = R_a.float(), R_b.float()
    axes = torch.cat(torch.broadcast_tensors(R_a.transpose(-1, -2), R_b.transpose(-1, -2)), dim=-2)
    delta = p_b.float() - p_a.float()
    center = torch.sqrt(mv3(axes, delta).square() + eps_m**2) - eps_m
    ext_a = mv3(torch.sqrt(mm3(axes, R_a).square() + eps_r**2), h_a.float())
    ext_b = mv3(torch.sqrt(mm3(axes, R_b).square() + eps_r**2), h_b.float())
    g_a = center - ext_a - ext_b
    return tau * torch.logsumexp(g_a / tau, dim=-1)


@dataclass(frozen=True)
class WristPDParams:
    idx: torch.Tensor
    kp0: torch.Tensor
    kd0: torch.Tensor
    q0: torch.Tensor
    scale: torch.Tensor
    effort: torch.Tensor


# For Option A (7 N m wrist pitch/yaw) recommend u0=0.72. Keep the CLI default for replay compatibility.
def extract_wrist_pd_params(robot, device, *, dtype=torch.float32):
    names = [f"{side}_wrist_{axis}_joint" for side in ("left", "right") for axis in ("pitch", "yaw")]
    indices = [robot.joint_names.index(name) for name in names]
    actuators = robot.robot_cfg().articulation.actuators
    wrists = []
    for name in names:
        act, = [a for a in actuators if any(re.fullmatch(expr, name) for expr in a.target_names_expr)]
        wrists.append(act)
    default = robot.default_joint_pos_list()

    def vector(values):
        return torch.tensor(values, device=device, dtype=dtype)

    return WristPDParams(torch.tensor(indices, device=device, dtype=torch.long),
                         vector([a.stiffness for a in wrists]), vector([a.damping for a in wrists]),
                         vector([default[i] for i in indices]), vector([robot.action_scale[n] for n in names]),
                         vector([a.effort_limit for a in wrists]))


def bounded_hinge(x):
    u = x.clamp_min(0.)
    u2 = u * u
    return u2 / (1. + u2)


def bounded_hinge_tangent_tail(x, tail_cap=0.0):
    if tail_cap == 0.:
        return bounded_hinge(x)
    if not 2. < tail_cap < math.inf:
        raise ValueError("tail_cap must be zero or finite and greater than 2")
    u = x.clamp_min(0.)
    plateau = .8 + .16 * (tail_cap - 2.)
    return torch.where(u >= tail_cap, plateau, torch.where(u <= 2., bounded_hinge(u), .8 + .16 * (u - 2.)))


def streak_first_violation_mass(hazard, post_acquire, init_b=None):
    """Keep surviving joint mass unchanged on inactive steps, including acquisition itself."""
    one = torch.ones_like(hazard[0])
    b = torch.stack((one, one * 0, one * 0), -1) if init_b is None else init_b
    events, history = [], []
    for h, post in zip(hazard.unbind(), post_acquire.unbind()):
        h = torch.where(post.bool(), h, 0.)
        b0, b1, b2 = b.unbind(-1)
        events.append(b2 * h)
        nxt = torch.stack(((b0 + b1 + b2) * (1 - h), b0 * h, b1 * h), -1)
        b = torch.where(post.bool()[:, None], nxt, b)
        history.append(b)
    return torch.stack(events), torch.stack(history)


def teacher_violation_mass(wrist, active, loaded, start):
    """Use replay history before the first imagined action. Two consecutive modal 11
    observations acquire at their second destination, effective on the next action.
    A real violation already observed absorbs all remaining mass for this episode.
    """
    both = wrist.argmax(-1) == 3
    prev = torch.cat((start["both_0"][None], both[:-1]), 0)
    dest = start["ep_step"][None] + 1 + torch.arange(len(wrist), device=wrist.device)[:, None]
    acquire = both & prev & (~loaded | (dest <= 5))
    post = torch.cat((start["acquired_0"][None], acquire[:-1]), 0).long().cummax(0).values.bool()
    streak = torch.where(start["acquired_0"], start["streak_0"], 0)
    init = (streak[:, None] == torch.arange(3, device=wrist.device)).to(wrist.dtype)
    hazard = torch.where(loaded, 1 - wrist[..., 3], wrist[..., 0])
    return streak_first_violation_mass(hazard, post & active, init)[0]


def teacher_streak_loss(F, gamma, c_other, valid, scale):
    discount = gamma ** torch.arange(len(F), device=F.device, dtype=F.dtype)
    count = valid.bool().any(0).sum().clamp_min(1)
    return scale * (discount[:, None] * c_other.detach() * valid * F).sum() / count


def teacher_hold_mask(motion, f1):
    clip = motion.clip_id[f1]
    stage = motion.clip_stage[clip]
    recovery = motion.is_recovery_stage[clip] if hasattr(motion, "is_recovery_stage") else stage == 4
    present = motion.scene(f1)[..., 0].bool()
    i05 = (stage == 4) & ~recovery
    return present & ((stage == 1) | i05), i05


def teacher_wrist_geom_cost(S1, f1, motion, kin, geom_params, *, tip_weight=.25):
    p, R, _, _ = kin.forward(*(s.float() for s in S1[:6]), body_chain=geom_params.chain)
    wrist_p = p.unsqueeze(-2) + mv3(R.unsqueeze(-3), geom_params.offset)
    wrist_R = mm3(R.unsqueeze(-3), geom_params.rotation)
    half = motion.scene(f1)[..., 1:4].float().clamp_min(1e-4)
    g = smooth_obb_gap_6axis(wrist_p, wrist_R, geom_params.half, S1[6].float()[..., None, None, :],
                            S1[7].float()[..., None, None, :, :], half[..., None, None, :])
    g_prox, g_tip = g[..., 0], g[..., 2]
    A = torch.where(g_prox < .025, bounded_hinge(g_prox / .005), g_prox.new_full((), 25. / 26.))
    B_tip = bounded_hinge((-g_tip - .004) / .005)
    G = (A + tip_weight * B_tip).mean(-1)
    return G * teacher_hold_mask(motion, f1)[0].to(G.dtype)


def teacher_loaded05_still_cost(S1, f1, motion):
    mask, i05 = teacher_hold_mask(motion, f1)
    v_ref, w_ref, root_ref = motion.box_lin_vel[f1], motion.box_ang_vel[f1], motion.root_v[f1]
    still = (mask & i05 & (v_ref.norm(dim=-1) < .02) & (w_ref.norm(dim=-1) < .05)
             & (root_ref[..., :2].norm(dim=-1) < .05))
    v_box, w_box = S1[8].float(), S1[9].float()
    v_root_xy, w_root_z = S1[2].float()[..., :2], S1[3].float()[..., 2]
    S = (.20 * (1. - torch.exp(-v_box.square().sum(-1) / .10**2 - w_box.square().sum(-1) / .25**2))
         + .10 * (1. - torch.exp(-v_root_xy.square().sum(-1) / .06**2 - w_root_z.square() / .10**2)))
    return torch.where(still, S, torch.zeros_like(S))


def teacher_consec_risk_cost(x, post_acquire, valid, same_clip):
    if x.shape[0] < 3:
        return torch.zeros_like(x)
    E = post_acquire.bool() & valid.bool()
    W = E[:-2] & E[1:-1] & E[2:] & same_clip[1:-1].bool() & same_clip[2:].bool()
    tail = W.to(x.dtype) * (x[:-2] * x[1:-1]).detach() * x[2:]
    return torch.cat((torch.zeros_like(x[:2]), tail), dim=0)


def teacher_aux_loss(cost_hb, gamma, survival_c_t, valid, scale):
    from .motion import CONTROL_DT

    H, B = cost_hb.shape
    c_det = survival_c_t.detach()
    disc = gamma ** torch.arange(H, device=cost_hb.device, dtype=cost_hb.dtype)[:, None]
    w = disc * c_det.to(cost_hb.dtype)
    if valid is not None:
        B = valid.any(0).sum().clamp_min(1)
        cost_hb = torch.where(valid, cost_hb, 0.)
    return (CONTROL_DT * scale / B) * (w * cost_hb).sum()


def teacher_hold_penalty(S1, f1, motion, wrist_joint, *, scale=1., detach_w=.50, single_w=.25,
                         nonboth_add=0., slip_w=.50, drop_w=.25):
    from .motion import CONTROL_DT

    mask, i05 = teacher_hold_mask(motion, f1)
    p00, p11 = wrist_joint[..., 0], wrist_joint[..., 3]
    h = S1[6][..., 2] - S1[0][..., 2]
    h_ref = motion.box_pos[f1, 2] - motion.root_p[f1, 2]
    v = S1[8][..., 2] - S1[2][..., 2]
    v_ref = motion.box_lin_vel[f1, 2] - motion.root_v[f1, 2]
    v_tol = (.08 - v_ref).clamp(.08, .25)
    nonboth_w = nonboth_add + single_w * i05.to(p00.dtype)
    term = (detach_w * p00 + nonboth_w * (1. - p11)
            + slip_w * bounded_hinge((-v - v_tol) / .25)
            + drop_w * bounded_hinge((h_ref - h - .02) / .04))
    return -CONTROL_DT * scale * torch.where(mask, term, torch.zeros_like(term))


def teacher_wrist_pd_penalty(q_src, qd_src, qd_next, a_cur, a_prev, xi_raw, layout, params, mask, *,
                             scale=1., tau_w=.25, vel_w=.02, u0=.80, vel_scale=3., tail_cap=0., return_diag=False, agg="lse"):
    """Average the two PD costs over the four substeps using raw DR and the unclipped reset action."""
    from .motion import CONTROL_DT

    dtype, idx = q_src.dtype, params.idx

    def field(name, default):
        return layout.get(xi_raw, name)[..., idx].to(dtype) if name in layout.slices else default

    delta = field("joint_offset", 0.)
    kp = params.kp0.to(dtype) * field("kp", 1.)
    kd = params.kd0.to(dtype) * field("kd", 1.)
    q0, scale_j, effort = params.q0.to(dtype), params.scale.to(dtype), params.effort.to(dtype)
    d_lim = torch.minimum(effort * field("effort_scale", 1.), effort)
    lag = (layout.get(xi_raw, "action_lag").squeeze(-1).to(dtype) if "action_lag" in layout.slices
           else torch.zeros_like(mask, dtype=dtype))
    assert lag.shape == mask.shape, "action_lag must be scalar per transition"
    q_w, qd_w = q_src[..., idx], qd_src[..., idx]

    def pd_cost(x):
        tau = kp * (q0 + delta + scale_j * x - q_w) - kd * qd_w
        u = (tau.abs() / d_lim - u0) / (1. - u0)
        pen = bounded_hinge_tangent_tail(u, tail_cap)
        if agg == "lse":
            cost = (torch.logsumexp(8. * pen, dim=-1) - math.log(4.)) / 8.
        elif agg == "sum":
            cost = pen.sum(-1)
        elif agg == "mean":
            cost = pen.mean(-1)
        else:
            raise ValueError("unknown wrist PD aggregation")
        if not return_diag:
            return cost, None
        with torch.no_grad():
            capped = (u >= tail_cap) & (tail_cap > 0.)
            over = capped.any(-1)
            cooccur = over & ((u > 0.) & (u < tail_cap)).any(-1)
            share = (torch.softmax(8. * pen, -1) * capped).sum(-1)
            return cost, torch.stack((over, cooccur, share * cooccur), -1)

    frac = (lag / 4.).clamp(0., 1.)
    prev, prev_diag = pd_cost(a_prev[..., idx])
    cur, cur_diag = pd_cost(a_cur[..., idx])
    c_tau = frac * prev + (1. - frac) * cur
    c_vel = bounded_hinge(qd_next[..., idx].abs() / vel_scale).mean(-1)
    penalty = -CONTROL_DT * scale * torch.where(mask, tau_w * c_tau + vel_w * c_vel, torch.zeros_like(c_tau))
    if not return_diag:
        return penalty
    with torch.no_grad():
        # Weight by substep exposure, including in the conditional share denominator.
        mixed = frac[..., None] * prev_diag + (1. - frac[..., None]) * cur_diag
        over, cooccur, share = (mixed * mask[..., None]).reshape(-1, 3).sum(0).unbind()
        n = mask.sum().clamp_min(1)
        return penalty, dict(u_over_cap_rate=over / n, masking_cooccur_rate=cooccur / n,
                             masking_lse_share=share / torch.where(cooccur > 0., cooccur, 1.))


def freeze_teacher_backbones(policy):
    for module in (policy.depth_encoder, policy.depth_ln, policy.priv_encoder, policy.priv_ln):
        module.requires_grad_(False).eval()
    if hasattr(policy, "roi_head"):
        policy.roi_head.requires_grad_(False).eval()


@dataclass(frozen=True)
class WarmupGateConfig:
    min_positives: int = 20
    brier_tol: float = .015
    recall_drop_tol: float = .05
    carry_tol: float = .10
    loaded_tol: float = .25
    bootstrap_samples: int = 4000
    ucb_quantile: float = .975
    carry_e32_rel_tol: float = .20
    loaded_e32_rel_tol: float = .40
    loaded_e32_delta_rel_tol: float = .25
    carry_bpos32_abs_cm: float = .40
    carry_bpos32_rel_mult: float = 1.12
    loaded_bpos32_abs_cm: float = .60
    loaded_bpos32_rel_mult: float = 1.18
    carry_joint32_tol_deg: float = .50
    loaded_joint32_tol_deg: float = .75


def _risks(hands, reset):
    """True history only. A risk requires prior support and two consecutive losses in this episode."""
    both = hands.all(-1)
    tick = torch.arange(len(hands), device=hands.device)[:, None]
    last_support = torch.where(both, tick, -1).cummax(0).values
    start = torch.where(reset, tick, 0).cummax(0).values
    losses = torch.stack((~hands.any(-1), ~both), -1)
    risk = torch.zeros_like(losses)
    eligible = (last_support[1:-1] >= start[2:]) & (tick[2:] - start[2:] >= 2)
    risk[2:] = losses[:-2] & losses[1:-1] & eligible[..., None]
    return risk


@torch.no_grad()
def replay_cohort(buffer, motion, layout, motion_dir=None):
    """Non-overlapping windows from the chronological ring, restarting after cuts and active forces."""
    data = buffer.data
    t = torch.arange(buffer.size, device=buffer.device)
    rows = buffer._row(t)
    cut = data["cut"][rows].clone()
    if "force_active" in data:
        cut |= data["force_active"][rows]
    reset = data["ep_step"][rows] == 0
    cut[:-1] |= reset[1:]
    # Retain only starts with at least eight valid transitions. Never wrap into overwritten history.
    start = torch.zeros_like(cut, dtype=torch.long)
    start[1:] = torch.where(cut[:-1], t[1:, None], 0).cummax(0).values
    offset = t[:, None] - start
    usable = (offset % 32 == 0) & (t[:, None] + 8 <= buffer.size)
    if buffer.size >= 8:
        usable[:buffer.size-7] &= ~cut.unfold(0, 8, 1)[..., :7].any(-1)
    age, env = usable.nonzero(as_tuple=True)
    f = data["f"][rows[age], env]
    keep = teacher_hold_mask(motion, f)[0]
    age, env, f = age[keep], env[keep], f[keep]
    clip = motion.clip_id[f]
    times = age[None] + torch.arange(32, device=t.device)[:, None]
    ages = times.clamp_max(buffer.size - 1)
    rid = rows[ages]
    first = rid[0]
    xi = data["xi"][first, env]
    lag = layout.get(xi, "action_lag").squeeze(-1) if "action_lag" in layout.slices else torch.zeros_like(f)
    force = data["force_active"][rid, env] if "force_active" in data else torch.zeros_like(ages, dtype=torch.bool)
    risks = _risks(data["contact"][rows, :, 2:].bool(), reset)
    cohort = dict(s=data["s"][first, env], scene=motion.scene(f), xi_n=layout.normalize(xi),
                  stage=motion.clip_stage[clip], clip=clip, lag=lag, cut=cut[ages, env],
                  force_active=force | (times >= buffer.size), risk=risks[ages, env])
    for key in ("a", "a_prev", "s1", "contact"):
        cohort[key] = data[key][rid, env]
    if motion_dir is not None and (Path(motion_dir) / "manifest.csv").is_file():
        from .box_carry import resolve_parent_captures
        try:
            parents, _ = resolve_parent_captures(Path(motion_dir) / "manifest.csv")
        except ValueError as exc:
            # A subset manifest may omit the parents of synthetic 05 clips.
            import csv
            with (Path(motion_dir) / "manifest.csv").open(newline="") as stream:
                parents = {r["clip_npz"]: r["capture_id"] for r in csv.DictReader(stream) if r.get("capture_id")}
            print(f"Warmup gate using clip identifiers for unresolved captures: {exc}", flush=True)
        by_name = {f"{Path(k).parent.parent.name}/{Path(k).stem}": v for k, v in parents.items()}
        cohort["capture_id"] = [by_name.get(motion.names[i], motion.names[i]) for i in clip.tolist()]
    return cohort


def _rollout(world, cohort, indices, horizon, mode, std, box_std):
    from .mdp import unflatten_state
    from .networks import route_dynamics_actions

    state = unflatten_state(cohort["s"][indices], object_state=True)
    scene, xi, lag = (cohort[k][indices] for k in ("scene", "xi_n", "lag"))
    table_args = {}
    if getattr(world, "use_table_meta", False) and "table_meta" in cohort:
        table_args["table_meta"] = cohort["table_meta"][indices]
    errors, probs, finite = {}, [], []
    phys32 = None
    for j in range(horizon):
        a, ap = route_dynamics_actions(cohort["a"][j, indices], cohort["a_prev"][j, indices],
                                       lag[:, None], mode, 0., 4.)
        state, logits = world.step_carry(state, a, ap, xi, scene, **table_args)
        finite.append(torch.isfinite(torch.cat([x.flatten(1) for x in (*state, logits)], -1)).all())
        if getattr(world, "joint_wrist_contact", False):
            joint = world.contact_probabilities(logits)[1]
            p00, p11 = joint[:, 0], joint[:, 3]
        else:
            left, right = logits[:, 2:].sigmoid().unbind(-1)
            p00, p11 = (1. - left) * (1. - right), left * right
        probs.append(torch.stack((p00, 1. - p11), -1))
        if j + 1 in (8, 32):
            truth = unflatten_state(cohort["s1"][j, indices], object_state=True)
            err = world.state_error(state, truth)
            robot = (err[:, :-12] / std).square().mean(-1)
            box = (err[:, -12:] / box_std).square().mean(-1)
            errors[j+1] = robot + scene[:, 0] * box
            if j + 1 == 32:
                assert err.shape[-1] >= 26 and (err.shape[-1] - 24) % 2 == 0
                joint_count = (err.shape[-1] - 24) // 2
                joint_sq = err[:, 12:12 + joint_count].square().mean(-1)
                bpos_sq = err[:, -12:-9].square().sum(-1)
                phys32 = (bpos_sq, joint_sq)
    return errors, torch.stack(probs), torch.stack(finite).all(), phys32


def _sanitize_gate_row(row):
    """Keep strict JSON serializable even if a reduction or ratio overflows."""
    invalid = [k for k, v in row.items() if isinstance(v, float) and not math.isfinite(v)]
    for k in invalid:
        row[k] = None
    return not invalid


@torch.no_grad()
def evaluate_teacher_warmup_gate(candidate_wm, ref_wm, cohort, ref_scales, *, candidate_lag_mode,
                                 ref_lag_mode="legacy", cfg=WarmupGateConfig()):
    """Compare on shared time-major [32,B,...] replay tapes, never on the candidate's normalization."""
    from .deploy_gate import _cluster_ucb, valid_window_mask

    reasons, groups, contact = [], {}, {}
    report = dict(version=2, status="halted", reasons=reasons, groups=groups, contact=contact,
                  coverage_ok=False, config=asdict(cfg), candidate_lag_mode=candidate_lag_mode,
                  ref_lag_mode=ref_lag_mode)
    if not _sanitize_gate_row(report["config"]):
        reasons.append("nonfinite gate configuration")
        return report
    stage, lag = cohort["stage"], cohort["lag"]
    present = cohort["scene"][:, 0].bool()
    eligible = present & ((stage == 1) | ((stage == 4) & ~cohort.get("recovery", torch.zeros_like(present))))
    alive = cohort["alive"][0] if "alive" in cohort else torch.ones_like(present)
    valid = {}
    for h in (8, 32):
        windows = cohort.get(f"valid{h}")
        if windows is None:
            windows = valid_window_mask(alive, cohort["cut"], cohort["force_active"], h)
        valid[h] = eligible & windows.bool()
    valid[32] &= valid[8]
    report["windows"] = {str(h): int(v.sum()) for h, v in valid.items()}
    if not ((lag >= 0) & (lag <= 4) & (lag == lag.round())).all():
        reasons.append("invalid action lag")
        return report
    cluster = next((cohort[k] for k in ("capture_id", "cluster", "clip_id", "clip") if cohort.get(k) is not None), None)
    if cluster is None or len(cluster) != len(stage):
        reasons.append("missing capture or clip identifiers")
        return report
    if not torch.is_tensor(cluster):
        labels = {}
        cluster = torch.tensor([labels.setdefault(c, len(labels)) for c in cluster], dtype=torch.long)
    cluster = cluster.cpu()
    floor = ref_scales["err_floor"].to(stage.device)
    std = torch.maximum(ref_scales["inc_std"].to(stage.device), floor)
    box_std = torch.maximum(ref_scales["box_inc_std"].to(stage.device), floor[:12])
    if not all(torch.isfinite(x).all() and (x > 0).all() for x in (std, box_std, floor)):
        reasons.append("invalid reference scales")
        return report

    hands = cohort["contact"][..., -2:].bool()
    risks = cohort.get("risk")
    if risks is None:
        risks = _risks(hands, torch.zeros_like(hands[..., 0]))
    losses = torch.stack((~hands.any(-1), ~hands.all(-1)), -1)
    samples = {8: [], 32: []}
    # columns: risk count, positives, old/new Brier sums, old/new true positives
    counts = torch.zeros(2, 6, dtype=torch.float64, device=stage.device)
    for horizon in (8, 32):
        take = valid[32] if horizon == 32 else valid[8] & ~valid[32]
        for ids in take.nonzero().flatten().split(2048):
            if not len(ids):
                continue
            old, p, finite_old, old_phys = _rollout(ref_wm, cohort, ids, horizon, ref_lag_mode, std, box_std)
            new, q, finite_new, new_phys = _rollout(candidate_wm, cohort, ids, horizon, candidate_lag_mode, std, box_std)
            phys = (old_phys[0], new_phys[0], old_phys[1], new_phys[1]) if horizon == 32 else ()
            predictions = (*old.values(), *new.values(), p, q, *phys)
            if not (finite_old & finite_new) or not all(torch.isfinite(x).all() for x in predictions):
                reasons.append("nonfinite paired prediction")
                return report
            for h in old:
                # Keep the physical errors in the same rows as their paired E_32 samples.
                values = (old[h], new[h], *phys) if h == 32 else (old[h], new[h])
                samples[h].append((ids.cpu(), *(x.double().cpu() for x in values)))
            risk, y = risks[:horizon, ids], losses[:horizon, ids]
            positive = risk & y
            values = (risk, positive, (p-y.float()).square()*risk, (q-y.float()).square()*risk,
                      (p >= .5) & positive, (q >= .5) & positive)
            counts += torch.stack([v.sum((0, 1), dtype=torch.float64) for v in values], -1)

    coverage = True
    for h, rows in samples.items():
        ids, old, new, *phys = (map(torch.cat, zip(*rows)) if rows else
                               (torch.empty(0, dtype=torch.long), torch.empty(0), torch.empty(0)))
        for code, name, tol in ((1, "02", cfg.carry_tol), (4, "loaded05", cfg.loaded_tol)):
            for label, lag_mask in (("0", lag == 0), ("1-3", (lag >= 1) & (lag <= 3)), ("4", lag == 4)):
                key = f"{name}/lag={label}"
                mask = ((stage == code) & lag_mask).cpu()[ids]
                clusters = cluster[ids[mask]]
                row = dict(n=len(clusters), clusters=len(clusters.unique()), tolerance=tol)
                groups.setdefault(key, {})[f"E_{h}"] = row
                if not len(clusters):
                    coverage = False
                    reasons.append(f"{key} E_{h} missing")
                    continue
                delta = new[mask] - old[mask]
                bound = _cluster_ucb(delta, clusters, cfg)
                old_mean, new_mean = float(old[mask].mean()), float(new[mask].mean())
                delta_mean = float(delta.mean())
                row.update(old=old_mean, new=new_mean, delta=delta_mean,
                           ucb=bound if math.isfinite(bound) else None)
                if h == 8:
                    if not math.isfinite(bound) or bound > tol:
                        reasons.append(f"{key} E_8 UCB")
                        coverage &= math.isfinite(bound)
                    continue

                rel_ucb_tol = cfg.carry_e32_rel_tol if code == 1 else cfg.loaded_e32_rel_tol
                rel_delta_tol = cfg.carry_e32_rel_tol if code == 1 else cfg.loaded_e32_delta_rel_tol
                tol_ucb = rel_ucb_tol * old_mean + tol
                tol_delta = rel_delta_tol * old_mean + tol
                old_bpos, new_bpos, old_joint, new_joint = phys
                bpos_old = float(old_bpos[mask].mean().sqrt() * 100.0)
                bpos_new = float(new_bpos[mask].mean().sqrt() * 100.0)
                bpos_abs, bpos_mult = ((cfg.carry_bpos32_abs_cm, cfg.carry_bpos32_rel_mult) if code == 1 else
                                       (cfg.loaded_bpos32_abs_cm, cfg.loaded_bpos32_rel_mult))
                bpos_limit = max(bpos_old + bpos_abs, bpos_mult * bpos_old)
                joint_old = float(old_joint[mask].mean().sqrt().rad2deg())
                joint_new = float(new_joint[mask].mean().sqrt().rad2deg())
                joint_tol = cfg.carry_joint32_tol_deg if code == 1 else cfg.loaded_joint32_tol_deg
                joint_limit = joint_old + joint_tol
                row.update(tolerance=tol_ucb, delta_tolerance=tol_delta,
                           rel_delta=delta_mean / old_mean if old_mean > 0 else None,
                           rel_ucb=bound / old_mean if old_mean > 0 and math.isfinite(bound) else None,
                           bpos_cm_old=bpos_old, bpos_cm_new=bpos_new, bpos_cm_limit=bpos_limit,
                           joint_deg_old=joint_old, joint_deg_new=joint_new, joint_deg_limit=joint_limit)
                if not math.isfinite(bound) or bound > tol_ucb:
                    reasons.append(f"{key} E_32 UCB")
                    coverage &= math.isfinite(bound)
                if not math.isfinite(delta_mean) or delta_mean > tol_delta:
                    reasons.append(f"{key} E_32 delta")
                if not math.isfinite(bpos_new) or bpos_new > bpos_limit:
                    reasons.append(f"{key} bpos_32")
                if not math.isfinite(joint_new) or joint_new > joint_limit:
                    reasons.append(f"{key} joint_32")

    for name, (n, pos, bo, bn, ro, rn) in zip(("p00", "1-p11"), counts.tolist()):
        row = contact[name] = dict(n=int(n), positives=int(pos))
        if pos < max(1, cfg.min_positives):
            coverage = False
            reasons.append(f"{name} insufficient positives")
            continue
        row.update(brier_old=bo/n, brier_new=bn/n, brier_delta=(bn-bo)/n,
                   recall_old=ro/pos, recall_new=rn/pos, recall_delta=(rn-ro)/pos)
        if row["brier_delta"] > cfg.brier_tol:
            reasons.append(f"{name} Brier")
        if row["recall_delta"] < -cfg.recall_drop_tol:
            reasons.append(f"{name} recall")
    for rows in (*groups.values(), contact):
        for row in rows.values():
            if not _sanitize_gate_row(row):
                reasons.append("nonfinite paired prediction")
                coverage = False
    report.update(coverage_ok=coverage, status="halted" if reasons else "admitted")
    return report


def restore_gate_state(checkpoint):
    """Fail closed before any optimizer, replay or simulator work on resume."""
    ctrl = checkpoint.get("ctrl") or {}
    state = ctrl.get("warmup_gate_state")
    enabled = checkpoint.get("args", {}).get("teacher_warmup_gate", False)
    if state == "halted" or (enabled and state not in ("warmup", "admitted")):
        print("Teacher warmup halted:", ctrl.get("warmup_gate_reasons", ["missing gate state"]), flush=True)
        raise SystemExit(3)
    return state or "admitted"


def validate_teacher_source_gate(checkpoint):
    """Only admitted gated teachers may seed a fresh run."""
    ctrl = checkpoint.get("ctrl") or {}
    state = ctrl.get("warmup_gate_state")
    enabled = bool((checkpoint.get("args") or {}).get("teacher_warmup_gate", False))
    if state == "halted" or (enabled and state != "admitted"):
        reasons = ctrl.get("warmup_gate_reasons")
        raise ValueError(f"Teacher source requires an admitted warmup gate, got {state!r}"
                         + (f" (reasons: {reasons})" if reasons else ""))


def link_full_iteration(last, iteration):
    path = Path(last).with_name(f"full_I{iteration:06d}.pt")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        os.link(last, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def judge_torque_gate(old_summary, new_summary, *, mode="quick", max_rate=.12, rel_factor=.80, min_pre_substeps=100):
    if mode not in ("quick", "final"):
        raise ValueError("expected quick or final")
    old, new = old_summary, new_summary
    levels = ("actuator", "joint")

    def nonworse(level):
        key = level + "_all_rate"
        return old.get(key) is not None and new.get(key) is not None and new[key] <= old[key]

    def result(verdict, reason, statuses=None, improvement=None):
        a, j = statuses or (verdict, verdict)
        return dict(verdict=verdict, reason=reason, actuator_status=a, joint_status=j, rel_improvement=improvement)

    if new["pre_n"] == 0:
        if new["events"]:
            return result("expand_3x", "events_empty_pre")
        ok = new.get("physical_ok") and new.get("impact_ok") and all(map(nonworse, levels))
        return result("pass_no_events" if ok else "fail_no_events", "no_events")
    if new["pre_n"] < min_pre_substeps or (mode == "quick" and old["pre_n"] < min_pre_substeps):
        return result("expand_3x", "insufficient_coverage")
    statuses, improvement = [], {}
    for level in levels:
        key = level + "_pre_rate"
        a, b = old.get(key), new.get(key)
        if b is None or (mode == "quick" and a is None):
            return result("expand_3x", "insufficient_coverage")
        zero = old["pre_n"] >= min_pre_substeps and a == 0.
        if mode == "final" or zero:
            ok = b < max_rate and (mode == "final" or nonworse(level))
        else:
            ok = b <= rel_factor * a
        statuses.append(("pass" if ok else "fail") + ("_old_zero" if zero else ""))
        if a and old["pre_n"] >= min_pre_substeps:
            improvement[level] = 1. - b/a
    zero = any(s.endswith("_old_zero") for s in statuses)
    verdict = "pass" if all(s.startswith("pass") for s in statuses) else "fail"
    return result(verdict + ("_old_zero" if zero else ""), "old_zero" if zero else "both_valid",
                  statuses, None if zero else improvement or None)
