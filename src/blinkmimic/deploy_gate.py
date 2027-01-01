"""Deployment-only P2 admission. Frozen reference, paired rollouts and two independent survival probes."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import torch

from .mdp import unflatten_state
from .table_geom import WM_TABLE_FEATURE_DIM, pack_table_meta
from .networks import WorldModel, route_dynamics_actions


@dataclass(frozen=True)
class DeployGateConfig:
    delta_ucb_limits: MappingProxyType = field(default_factory=lambda: MappingProxyType(dict(
        all=.08, has_box=.10, stage_02=.10, lag_4=.20, lag_0=.20, ep_0=.25, contact_chg=.25,
        stage_01=.25, stage_03=.25, stage_04=.25, stage_05=.25)))
    min_online_clusters: int = 32
    q99_min_clusters: int = 200
    q99_rel_mult: float = 1.15
    q99_abs_margin: float = .50
    bpos_8_abs_margin_cm: float = .08
    bpos_32_abs_margin_cm: float = .40
    bpos_32_rel_mult: float = 1.12
    bpos_32_abs_cap_cm: float = 4.50
    wrist_brier_margin: float = .015
    wrist_brier_cap: float = .08
    wrist_trans_brier_margin: float = .030
    wrist_trans_brier_cap: float = .25
    wrist_event_brier_margin: float = .015
    wrist_event_brier_cap: float = .08
    wrist_pos_min_events: int = 20
    wrist_pos_rel_min: float = .50
    wrist_pos_abs_min: float = .15
    real_survival_min: float = .85
    deploy_real_survival_min: float = .75
    survival_gap_max: float = .15
    brier_max: float = .05
    bss_min: float = .20
    failed_subset_mae_max: float = .45
    bootstrap_samples: int = 4000
    ucb_quantile: float = .975


DEPLOY_GATE_V1_CFG = DeployGateConfig()


def file_sha256(path, expected=None):
    sha = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    digest = sha.hexdigest()
    if expected is not None and digest != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {path}, got {digest}")
    return digest


def wm_tensor_sha256(weights):
    """Hash canonical tensor metadata and contiguous CPU bytes, independent of torch.save storage IDs."""
    digest = hashlib.sha256()
    for key, value in sorted(weights.items()):
        data = value.detach().cpu().contiguous()
        digest.update(json.dumps([key, str(data.dtype), list(data.shape)]).encode())
        digest.update(data.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _template_version(template):
    return 2 if any(k.startswith("prior_head.") for k in template) else 1


wm_arch_version = _template_version


def _expected_first_width(template):
    return 376 + (WM_TABLE_FEATURE_DIM if "table_in_norm.mean" in template else 0)


def _check_weights(weights, template, wm_arch_version=1):
    if type(wm_arch_version) is not int or wm_arch_version != _template_version(template):
        raise ValueError("deploy WM architecture version mismatch")
    if not isinstance(weights, dict) or weights.keys() != template.keys():
        raise ValueError("incomplete deploy WM state_dict")
    for key, value in weights.items():
        if (not torch.is_tensor(value) or value.shape != template[key].shape or value.dtype != template[key].dtype
                or not torch.isfinite(value).all()):
            raise ValueError(f"invalid deploy WM tensor {key}")
    width = _expected_first_width(template)
    if weights["in_norm.mean"].numel() != 351 or weights["net.0.weight"].shape[1] != width:
        raise ValueError(f"deploy WM requires input 351 and first layer width {width}")


def _cpu_snapshot(state):
    return {key: value.detach().to("cpu", copy=True) for key, value in state.items()}


def resolve_teacher_wm_ref(args, student, robot, layout, wm, err_floor, *, fresh_teacher=None):
    """Validate against the live architecture. A v6 resume never opens the original teacher file."""
    migrate = args.migrate_deploy_gate_teacher
    if student is None and migrate is not None:
        raise ValueError("--migrate_deploy_gate_teacher requires a legacy --resume")
    if student is None and fresh_teacher is None:
        raise ValueError("missing fresh teacher checkpoint")
    if args.expected_student_sha256 is not None:
        if student is None:
            raise ValueError("--expected_student_sha256 requires --resume")
        file_sha256(args.resume, args.expected_student_sha256)
    if not robot.has_action_delay or robot.dr.action_delay_substeps != 4 or not wm.use_prev_action:
        raise ValueError("deploy_v1 requires a four-substep action delay and previous action")
    slices = {k: [s.start, s.stop] for k, s in layout.slices.items()}
    if slices.get("action_lag") != [216, 217] or layout.dim != 222:
        raise ValueError("incompatible deploy_v1 action_lag xi_slices")
    template = wm.state_dict()

    def check_weights(weights, version):
        # Validate a legacy output against its original shape, keeping the reference digest intact.
        expected = template
        if (getattr(wm, "joint_wrist_contact", False) and not getattr(wm, "joint_contact_modes", False)
                and isinstance(weights, dict)):
            key = f"wrist_head.{len(wm.wrist_head)-1}."
            output = weights.get(key + "weight")
            if torch.is_tensor(output) and output.ndim == 2 and output.shape[0] == 2:
                expected = template.copy()
                for suffix in ("weight", "bias"):
                    expected[key + suffix] = template[key + suffix][:2]
        _check_weights(weights, expected, version)

    def check_checkpoint(ck):
        if not isinstance(ck, dict) or not {"wm", "pi", "xi_slices", "args", "iteration"} <= ck.keys():
            raise ValueError("incomplete deploy checkpoint (wm, pi, xi_slices, args, iteration required)")
        if ck["xi_slices"] != slices:
            raise ValueError("deploy checkpoint xi_slices mismatch")
        for key in ("dr_profile", "tri_variant", "wm_hidden", "wm_structured"):
            if ck["args"].get(key) != getattr(args, key):
                raise ValueError(f"deploy checkpoint {key} mismatch")
        check_weights(ck["wm"], ck.get("wm_arch_version", 1))

    if student is not None:
        check_checkpoint(student)
    expected = dict(deploy_gate_version=1, wm_in_dim=351, wm_first_width=_expected_first_width(template), xi_slices=slices)
    embedded = student is not None and "teacher_wm_ref" in student
    if embedded:
        if migrate is not None:
            raise ValueError("teacher_wm_ref already embedded, remove --migrate_deploy_gate_teacher")
        ref = student["teacher_wm_ref"]
        if not isinstance(ref, dict) or any(ref.get(k) != v for k, v in expected.items()):
            raise ValueError("invalid teacher_wm_ref version, xi_slices, input semantics or dimensions")
        if (not isinstance(ref.get("teacher_path"), str) or not ref["teacher_path"]
                or type(ref.get("teacher_iteration")) is not int
                or not isinstance(ref.get("teacher_file_sha256"), str)
                or len(ref["teacher_file_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in ref["teacher_file_sha256"])):
            raise ValueError("invalid teacher_wm_ref provenance")
        if args.expected_teacher_sha256 is not None and ref["teacher_file_sha256"] != args.expected_teacher_sha256.lower():
            raise ValueError("embedded teacher file SHA-256 mismatch")
        check_weights(ref.get("wm"), ref.get("wm_arch_version", 1))
        weights = _cpu_snapshot(ref["wm"])
    else:
        if student is not None:
            if student.get("alternating_gate_version", 1) >= 6:
                raise ValueError("v6+ checkpoint missing teacher_wm_ref, migration forbidden")
            if not migrate:
                raise ValueError("legacy deploy checkpoint requires one-time migration: "
                                 "--resume <student/last.pt> --migrate_deploy_gate_teacher "
                                 "logs/direct_body_p2_deploy_s0/last.pt")
        path = os.path.abspath(migrate or args.teacher_ckpt)
        digest = file_sha256(path, args.expected_teacher_sha256)
        teacher = fresh_teacher if student is None else torch.load(path, map_location="cpu", weights_only=True)
        check_checkpoint(teacher)
        pi = teacher["pi"]
        if not isinstance(pi, dict) or len(pi) != 37 or not all(
                torch.is_tensor(t) and torch.isfinite(t).all() for t in pi.values()):
            raise ValueError("expected complete 37-tensor P2 teacher policy")
        if student is not None:
            saved = student.get("teacher_pi")
            if (not isinstance(saved, dict) or pi.keys() != saved.keys()
                    or any(not torch.is_tensor(saved[k]) or t.dtype != saved[k].dtype
                           or not torch.equal(t.cpu(), saved[k].cpu()) for k, t in pi.items())):
                raise ValueError("teacher pi does not match student teacher_pi")
        weights = _cpu_snapshot(teacher["wm"])
        ref = dict(expected, teacher_path=path, teacher_file_sha256=digest, teacher_iteration=teacher["iteration"],
                   wm_input_semantics=teacher["args"].get("wm_lag_mode", "legacy"))

    if ref.get("wm_input_semantics") not in ("legacy", "layer1_stopgrad", "layer2_structural"):
        raise ValueError("invalid teacher_wm_ref input semantics")
    digest = wm_tensor_sha256(weights)
    if embedded and ref.get("wm_tensor_sha256") != digest:
        raise ValueError("teacher_wm_ref wm_tensor_sha256 mismatch")
    scales = {"err_floor": err_floor.detach().cpu().clone()}
    for key, norm in (("inc_std", "inc_norm"), ("box_inc_std", "box_inc_norm")):
        scales[key] = torch.sqrt(weights[f"{norm}.var"] + getattr(wm, norm).eps**2)
    for key, value in scales.items():
        if not torch.isfinite(value).all() or (value <= 0).any():
            raise ValueError(f"invalid {key} in teacher_wm_ref")
        if embedded and (not torch.is_tensor(ref.get(key)) or ref[key].dtype != value.dtype
                         or not torch.equal(ref[key].cpu(), value)):
            raise ValueError(f"teacher_wm_ref {key} mismatch")
    return dict(ref, wm_arch_version=wm_arch_version(template), wm=weights, wm_tensor_sha256=digest, **scales)


def valid_window_mask(alive0, cut, force_active, horizon):
    if not 1 <= horizon <= len(cut) or force_active.shape != cut.shape:
        raise ValueError("invalid horizon or force_active shape")
    return alive0.bool() & ~force_active[horizon - 1].bool() & ~cut[:horizon - 1].bool().any(0)


def compute_survival_calibration(real, imag):
    """Use the empirical physical survival frequency as the constant Brier baseline."""
    real, imag = real.double().flatten(), imag.double().flatten()
    if (real.shape != imag.shape or not len(real) or not ((real == 0) | (real == 1)).all()
            or not ((imag >= 0) & (imag <= 1)).all()):
        raise ValueError("empty, nonfinite or invalid paired survival data")
    failures = real == 0
    p, q, bs, n_fail = float(real.mean()), float(imag.mean()), float((real - imag).square().mean()), int(failures.sum())
    valid = n_fail >= 10 and 0 < p < 1
    return dict(rollouts=len(real), real_survival=p, imag_survival=q, survival_gap=abs(p - q),
                brier=bs, n_fail=n_fail, failed_mae=float(imag[failures].mean()) if n_fail else None,
                bss=1 - bs / (p * (1 - p)) if valid else None,
                bss_status="OK" if valid else "INSUFFICIENT_FAILURES")


def _cluster_ucb(delta, cluster, cfg):
    """Resample whole clusters with replacement. Retain window weighting within each replicate."""
    _, index, sizes = cluster.unique(return_inverse=True, return_counts=True)
    totals = torch.zeros(len(sizes), dtype=torch.float64).scatter_add_(0, index, delta.double())
    rng = torch.Generator().manual_seed(20261219)
    draws = torch.randint(len(sizes), (cfg.bootstrap_samples, len(sizes)), generator=rng)
    means = totals[draws].sum(1) / sizes[draws].sum(1)
    return float(means.quantile(cfg.ucb_quantile))


def _wrist_scores(tea, stu, truth, cfg, hard, marginal):
    scores = {}
    # Optional trailing columns carry exact event probabilities (11, 00).
    def events(pred):
        if pred.shape[-1] == 4:
            return pred[..., 2], pred[..., 3]
        if pred.shape[-1] != 2:
            raise ValueError("expected wrist marginals with optional joint P11 and P00")
        return pred.prod(-1), (1 - pred).prod(-1)

    tea_both, tea_neither = events(tea)
    stu_both, stu_neither = events(stu)
    tea, stu = tea[..., :2], stu[..., :2]

    def score(name, y, a, b, margin, cap, event=False):
        result = scores[name] = dict(n=y.numel())
        if not y.numel():
            marginal.append(f"{name}: empty risk set")
            return
        for prefix, pred in (("tea", a), ("stu", b)):
            result[prefix + "_brier"] = float((pred - y.float()).square().mean())
            if event:
                positive = pred[y]
                result["n_pos"] = len(positive)
                result[prefix + "_pos_recall"] = float((positive >= .5).float().mean()) if len(positive) else None
                result[prefix + "_pos_pred_mean"] = float(positive.mean()) if len(positive) else None
                result[prefix + "_pos_mae"] = float((1 - positive).mean()) if len(positive) else None
        result["limit"] = min(result["tea_brier"] + margin, cap)
        if name == "wrist_trans":
            # Above the transition cap the frozen reference gets no degradation budget.
            result["tea_above_cap"] = result["tea_brier"] > cap
            if result["tea_above_cap"]:
                result["limit"] = result["tea_brier"]
        if result["stu_brier"] > result["limit"]:
            hard.append(name + "_brier")
        if event and result["n_pos"] >= cfg.wrist_pos_min_events:
            result["pos_pred_min"] = max(cfg.wrist_pos_abs_min, cfg.wrist_pos_rel_min * result["tea_pos_pred_mean"])
            if result["stu_pos_pred_mean"] < result["pos_pred_min"]:
                hard.append(name + "_pos_pred_mean")

    score("wrist", truth, tea, stu, cfg.wrist_brier_margin, cfg.wrist_brier_cap)
    for side, index in (("left", 0), ("right", 1)):
        if truth.numel():
            for label, pred in (("tea", tea), ("stu", stu)):
                scores["wrist"][f"{label}_{side}_brier"] = float(
                    (pred[..., index] - truth[..., index].float()).square().mean())
    changed = truth[1:] != truth[:-1]
    score("wrist_trans", truth[1:][changed], tea[1:][changed], stu[1:][changed],
          cfg.wrist_trans_brier_margin, cfg.wrist_trans_brier_cap)
    for name, y, a, b in (("establish", truth, tea_both, stu_both), ("release", ~truth, tea_neither, stu_neither)):
        risk = ~y[:-1].all(-1)
        score(name, y[1:].all(-1)[risk], a[1:][risk], b[1:][risk],
              cfg.wrist_event_brier_margin, cfg.wrist_event_brier_cap, event=True)
    return scores


def _routed_actions(action, previous, lag, mode):
    from .env import DECIMATION
    return route_dynamics_actions(action, previous, lag[:, None], mode, 0., DECIMATION)


def _paired_rollout(world, cohort, valid8, valid32, mode):
    """Time-major tape. Keep the 8-step endpoint even if a later cut invalidates the 32-step endpoint."""
    state = unflatten_state(cohort["s"][valid8], object_state=True)
    scene, xi, lag = (cohort[k][valid8] for k in ("scene", "xi_n", "lag"))
    a, ap = (cohort[k][:32, valid8] for k in ("a", "a_prev"))
    table_args = {}
    if getattr(world, "use_table_meta", False) and "table_meta" in cohort:
        table_args["table_meta"] = cohort["table_meta"][valid8]
    wrist, errors = [], {}
    for tick in range(32):
        if tick == 8:
            keep = valid32[valid8]
            if not keep.any():
                break
            state = tuple(t[keep] for t in state)
            scene, xi, lag = scene[keep], xi[keep], lag[keep]
            a, ap = a[:, keep], ap[:, keep]
            if table_args:
                table_args["table_meta"] = table_args["table_meta"][keep]
        action, previous = _routed_actions(a[tick], ap[tick], lag, mode)
        if tick < 8:
            state, logits = world.step_carry(state, action, previous, xi, scene, **table_args)
            if getattr(world, "joint_wrist_contact", False):
                contacts, joint = world.contact_probabilities(logits)
                # Sum over the four foot modes before measuring establish/release.
                # Multiplying wrist marginals would erase left/right correlation.
                wrist.append(torch.cat((contacts[..., 2:], joint[..., 3:4], joint[..., :1]), -1))
            else:
                wrist.append(logits[..., 2:].sigmoid())
        else:
            state = world.step(state, action, previous, xi, scene, **table_args)
        if tick + 1 in (8, 32):
            target = cohort["s1"][tick, valid8 if tick == 7 else valid32]
            errors[tick + 1] = world.state_error(state, unflatten_state(target, object_state=True)).cpu()
    return errors, torch.stack(wrist).cpu()


def _physical_errors(errors, present):
    result = dict(joint_rmse_deg=float(errors[:, 12:41].square().mean().sqrt().rad2deg()))
    if present.any():
        box = errors[present]
        result.update(bpos_cm=float(box[:, 70:73].square().sum(-1).mean().sqrt() * 100),
                      brot_deg=float(box[:, 73:76].square().sum(-1).mean().sqrt().rad2deg()))
    return result


@torch.inference_mode()
def evaluate_wm_paired_cohort(student_wm, teacher_wm, cohort, ref_std, ref_box_std, err_floor, *,
                              source_name, teacher_lag_mode="legacy", cfg=DEPLOY_GATE_V1_CFG):
    """Paired E8 under the same teacher scales, physical endpoints and contact events on boxed windows."""
    if source_name not in ("teacher", "student"):
        raise ValueError("expected teacher or student cohort")
    hard, marginal = [], []
    args = cohort["alive"][0], cohort["cut"], cohort["force_active"]
    valid8, valid32 = (valid_window_mask(*args, h) for h in (8, 32))
    if not valid8.any():
        return dict(hard=[], marginal=["no valid E8 windows"], groups={})
    tea, tea_wrist = _paired_rollout(teacher_wm, cohort, valid8, valid32, teacher_lag_mode)
    stu, stu_wrist = _paired_rollout(student_wm, cohort, valid8, valid32, cohort.get("wm_lag_mode", "legacy"))
    if not all(torch.isfinite(t).all() for t in (*tea.values(), *stu.values(), tea_wrist, stu_wrist)):
        return dict(hard=["nonfinite paired WM output"], marginal=[], groups={})
    floor = err_floor.cpu()
    std, box_std = torch.maximum(ref_std.cpu(), floor), torch.maximum(ref_box_std.cpu(), floor[:12])
    present = cohort["scene"][valid8, 0].bool().cpu()

    def e8(errors):
        robot = (errors[8][:, :70] / std).square().mean(-1)
        box = (errors[8][:, 70:] / box_std).square().mean(-1)
        return robot + torch.where(present, box, 0.)

    teacher, student = e8(tea), e8(stu)
    if not torch.isfinite(teacher + student).all():
        return dict(hard=["nonfinite E8"], marginal=[], groups={})
    truth = cohort["contact"][:8, valid8, 2:].bool().cpu()
    stage, lag, ep, cluster, clips = (cohort[k][valid8].cpu() for k in ("stage", "lag", "ep_step", "cluster", "clip"))
    masks = dict(all=torch.ones_like(present), has_box=present, lag_4=lag == 4, lag_0=lag == 0, ep_0=ep == 0,
                 contact_chg=(truth[1:] != truth[:-1]).any((0, 2)))
    masks.update({f"stage_{i + 1:02d}": stage == i for i in range(5)})
    groups, wrist_by_group = {}, {}
    keep32 = valid32[valid8].cpu()
    for name, limit in cfg.delta_ucb_limits.items():
        mask = masks[name]
        n = len(cluster[mask].unique())
        row = groups[name] = dict(n_windows=int(mask.sum()), n_clusters=n, n_clips=len(clips[mask].unique()),
                                  delta_limit=limit, q99_checked=n >= cfg.q99_min_clusters)
        if not n or (source_name == "student" and n < cfg.min_online_clusters):
            marginal.append(f"{name}: insufficient clusters ({n})")
        if not n:
            continue
        boxed = mask & present
        if boxed.any() and name not in ("all", "has_box"):
            # Subgroup contact diagnostics do not add more formal wrist hypotheses.
            wrist_by_group[name] = _wrist_scores(tea_wrist[:, boxed], stu_wrist[:, boxed], truth[:, boxed], cfg, [], [])
        a, b = teacher[mask], student[mask]
        delta = b - a
        row.update(tea_mean=float(a.mean()), stu_mean=float(b.mean()), delta_mean=float(delta.mean()),
                   delta_ucb975=_cluster_ucb(delta, cluster[mask], cfg),
                   tea_q99=float(a.quantile(.99)), stu_q99=float(b.quantile(.99)))
        if row["delta_mean"] > limit:
            hard.append(name + ".delta_mean")
        if row["delta_ucb975"] > limit:
            (hard if row["delta_mean"] > limit else marginal).append(name + ".delta_ucb975")
        if row["q99_checked"]:
            row["q99_limit"] = cfg.q99_rel_mult * row["tea_q99"] + cfg.q99_abs_margin
            if row["stu_q99"] > row["q99_limit"]:
                hard.append(name + ".q99")
        for horizon in (8, 32):
            subset = mask if horizon == 8 else mask & keep32
            sel = mask if horizon == 8 else mask[keep32]
            physical = row[f"physical_{horizon}"] = dict(n_windows=int(subset.sum()), n_box=int(present[subset].sum()))
            if not sel.any():
                continue
            for label, errors in (("tea", tea), ("stu", stu)):
                physical[label] = _physical_errors(errors[horizon][sel], present[subset])
    for h in (8, 32):
        stats = groups["all"][f"physical_{h}"]
        if not stats["n_box"]:
            marginal.append(f"bpos_{h}: no boxed windows")
            continue
        ref = stats["tea"]["bpos_cm"]
        stats["bpos_limit_cm"] = (ref + cfg.bpos_8_abs_margin_cm if h == 8 else
                                  min(ref + cfg.bpos_32_abs_margin_cm, cfg.bpos_32_rel_mult * ref,
                                      cfg.bpos_32_abs_cap_cm))
        if stats["stu"]["bpos_cm"] > stats["bpos_limit_cm"]:
            hard.append(f"bpos_{h}")
    wrist = _wrist_scores(tea_wrist[:, present], stu_wrist[:, present], truth[:, present], cfg, hard, marginal)
    return dict(groups=groups, wrist=wrist, wrist_by_group=wrist_by_group, hard=hard, marginal=marginal)


def summarize_deploy_eval(block_id, teacher, student, clean, deploy, *, cfg=DEPLOY_GATE_V1_CFG):
    """Coverage and uncertain UCBs can extend once. A measured violation always takes precedence."""
    hard, marginal = [], []
    metrics = dict(student=student, clean=clean, deploy=deploy)
    if teacher is not None:
        metrics["teacher"] = teacher
    for name in ("teacher", "student"):
        if name in metrics:
            hard.extend(f"{name}.{reason}" for reason in metrics[name]["hard"])
            marginal.extend(f"{name}.{reason}" for reason in metrics[name]["marginal"])
    sufficient = False
    for name, probe, minimum in (("clean", clean, cfg.real_survival_min),
                                  ("deploy", deploy, cfg.deploy_real_survival_min)):
        failed = probe["paired_failed_count"]
        if not probe["paired_rollouts"]:
            hard.append(name + ".empty_survival_probe")
            continue
        checks = dict(real_survival_b=(minimum, 1.), imag_survival_b=(0., 1.),
                      paired_brier=(0., cfg.brier_max), nonfinite_failed=(0, 0))
        if failed >= 10:
            checks.update(paired_failed_mae=(0., cfg.failed_subset_mae_max), paired_bss=(cfg.bss_min, 1.))
            if probe["paired_bss_status"] != "OK":
                hard.append(name + ".paired_bss_status")
            else:
                sufficient = True
        for key, (lo, hi) in checks.items():
            value = probe.get(key)
            if value is None or not lo <= value <= hi:
                hard.append(f"{name}.{key}")
        if abs(probe["real_survival_b"] - probe["imag_survival_b"]) > cfg.survival_gap_max:
            hard.append(name + ".survival_gap")
    if not sufficient:
        marginal.append("INSUFFICIENT_FAILURES")
    return dict(status="hard_fail" if hard else "marginal" if marginal else "pass",
                block_id=block_id, reasons=hard + marginal, metrics=metrics)


def paired_survival_scores(real, imagined):
    stats = compute_survival_calibration(real, imagined)
    return dict(paired_failed_count=stats.pop("n_fail"),
                real_survival_b=stats.pop("real_survival"), imag_survival_b=stats.pop("imag_survival"),
                **{"paired_" + k: v for k, v in stats.items()})


_TIME_FIELDS = ("a", "a_prev", "s1", "alive", "contact", "cut", "force_active")


def _join_windows(windows, layout, mode):
    data = {key: torch.cat([w[key] for w in windows], dim=int(key in _TIME_FIELDS))
            for key in (*_TIME_FIELDS, "s", "scene", "stage", "xi", "clip", "cluster", "ep_step")}
    xi = data.pop("xi")
    lag = layout.get(xi, "action_lag").squeeze(-1)
    if not ((lag >= 0) & (lag <= 4) & (lag == lag.round())).all():
        raise ValueError("invalid deploy action_lag")
    return dict(data, xi_n=layout.normalize(xi), lag=lag, wm_lag_mode=mode)


def teacher_tape_cohort(paths, motion_dir, motion, layout, mode):
    """Map every repeat and start time of the same capture to a common bootstrap cluster."""
    with open(Path(motion_dir) / "manifest.csv", newline="") as stream:
        captures = {row["stage"] + "/" + Path(row["clip_npz"]).stem: row.get("capture_id")
                    for row in csv.DictReader(stream) if row["split"] == "train"}
    groups = {}
    clusters = motion.clip_id.new_tensor([groups.setdefault(captures[k] or k, len(groups)) for k in motion.names])
    windows = []
    for path in paths:
        tape = torch.load(path, weights_only=True, map_location=motion.clip_id.device)
        t0 = tape["t0"]
        if t0 < 0 or len(tape["cut"]) < 32:
            raise ValueError(f"invalid control steps in {path}")
        if "force_active" not in tape:
            if t0 + len(tape["cut"]) > 300:
                raise ValueError(f"{path}: record force_active for tapes reaching control step 300")
            tape["force_active"] = torch.zeros_like(tape["cut"])
        clips = motion.clip_id[tape["f"]]
        if (not torch.equal(motion.clip_stage[clips], tape["stage"])
                or not torch.equal(motion.scenes[clips], tape["scene"])):
            raise ValueError(f"{path}: tape does not match the motion library")
        window = {k: tape[k][:32] for k in _TIME_FIELDS}
        windows.append(dict(window, s=tape["s"], scene=tape["scene"], stage=tape["stage"], xi=tape["xi"],
                            clip=clips, cluster=clusters[clips], ep_step=torch.full_like(clips, t0)))
    return _join_windows(windows, layout, mode)


def _imagined_deploy_survival(env, policy, wm, task, physical, history, depth, mode):
    from .tri_latent import init_depth_gate, step_depth_gate

    motion, f, previous, state = env.motion, env.f, env.a_prev, env.state()
    scene, xi = physical.scenes, env.layout.normalize(env.xi)
    table_args = {}
    if getattr(wm, "use_table_meta", False) and hasattr(motion, "table_meta"):
        table_args["table_meta"] = pack_table_meta(motion.table_meta[motion.clip_id[f]])
    lag = env.layout.get(env.xi, "action_lag").squeeze(-1)
    alive = torch.ones_like(f, dtype=torch.float32)
    latent = policy.encode_depth(depth)
    alpha = init_depth_gate(motion.commands.sample_cmd(f, train=False))
    for _ in range(32):
        cmd = motion.commands.sample_cmd(f, train=False)
        alpha = step_depth_gate(alpha, cmd)
        action = policy.command_encoded(history, latent, cmd, alpha).clamp(-20, 20)
        a, ap = _routed_actions(action, previous, lag, mode)
        nxt = wm.step(state, a, ap, xi, scene, **table_args)
        latent = wm.step_depth(state, nxt, scene, latent)
        alive *= 1 - task.failure(nxt, scene, cmd[:, 3:7].argmax(-1), physical.recovery, soft=True)
        f = (f + 1).minimum(physical.ends - 1)
        body = env.mdp.obs(nxt, action, env.xi, f)[:, None, :policy.body_dim]
        history = torch.cat((history[:, 1:], body), 1)
        previous, state = action, nxt
    return alive


@torch.inference_mode()
def collect_deploy_block(probe, policy, wm, count, steps, mode):
    """Independent DR worlds, no resets or replay writes. Overlapping starts share one environment ID."""
    import gc

    from .carry_camera import CarryCamera
    from .env import TrackingSim, make_sim

    robot, motion, device = probe.robot, probe.motion, probe.device
    env = camera = None
    try:
        env = TrackingSim(make_sim(robot), count, robot, motion, probe.mdp, str(device),
                          eval_mode=True, randomize=True)
        camera = CarryCamera(env, deduplicate_meshes=True)
        return _collect_deploy_windows(probe, policy, wm, count, steps, mode, env, camera)
    finally:
        del camera, env
        # The simulator and its randomizer reference each other.
        gc.collect()
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()


def _collect_deploy_windows(probe, policy, wm, count, steps, mode, env, camera):
    from .carry_task import CarryPhysicalStats, CarryStudentTask
    from .dr import DeploySensorBuffer
    from .tri_latent import init_depth_gate, step_depth_gate

    robot, motion, device = probe.robot, probe.motion, probe.device
    sensors = DeploySensorBuffer(robot.dr, count, policy.body_dim, device)
    ids = torch.arange(count, device=device)
    # Uniform stage quotas keep the two small stages evaluable even when their library share is small.
    clips = []
    for stage in range(5):
        pool, = torch.where((motion.clip_stage == stage) & (motion.clip_len > 32))
        if not len(pool):
            raise ValueError(f"no horizon-eligible clips for deploy stage {stage + 1}")
        quota = len(ids[stage::5])
        clips.append(pool[torch.randint(len(pool), (quota,), device=device)])
    clips = torch.cat(clips)
    env.reset(ids, motion.clip_start[clips])
    camera.reset_extrinsics(ids)
    task = CarryStudentTask(probe.mdp, robot.joint_names)
    physical = CarryPhysicalStats(task, clips)
    history = alpha = None
    alive = torch.ones_like(ids, dtype=torch.bool)
    rows = []

    def score(state, frame, action, previous):
        return torch.zeros_like(frame, dtype=torch.float32), probe.mdp.termination(state, frame), None

    for tick in range(steps):
        fresh = env.ep_step == 0
        body = sensors.body_step(env.observe()[:, :policy.body_dim], fresh)
        depth = sensors.depth_step(camera.images()[0], fresh)
        cmd = motion.commands.sample_cmd(env.f, train=False)
        if tick == 0:
            history = body[:, None].expand(-1, probe.hist, -1)
            alpha = init_depth_gate(cmd)
            imagined = _imagined_deploy_survival(env, policy, wm, task, physical, history, depth, mode)
        else:
            history = torch.cat((history[:, 1:], body[:, None]), 1)
        alpha = step_depth_gate(alpha, cmd)
        action, finite = policy.forward_deploy(history, depth, cmd, alpha, return_raw_finite=True)
        out = env.step_core(torch.where(finite[:, None], action, 0.), score=score)
        contact = camera.contacts().clone()
        physical.add(unflatten_state(out["s1"], object_state=True), contact, cmd, out["f"], action_finite=finite)
        if tick == 31:
            real = ~physical.failed
        # Tracking cuts a prediction window. Physical survival keeps running independently through tick 32.
        out.update(alive=alive, contact=contact, cut=out["cut"] | physical.failed)
        rows.append({k: out[k] for k in (*_TIME_FIELDS, "s")})
        alive = alive & ~out["done"] & ~physical.failed
        env.f = env.f.minimum(physical.ends - 1)
    windows = []
    for start in range(0, steps - 31, 8):
        data = {k: torch.stack([row[k] for row in rows[start:start + 32]]) for k in _TIME_FIELDS}
        windows.append(dict(data, s=rows[start]["s"], stage=physical.stages, scene=physical.scenes,
                            xi=env.xi, clip=clips, cluster=ids, ep_step=torch.full_like(ids, start)))
    scores = paired_survival_scores(real, imagined)
    scores.update(rollouts=count, steps=steps, n_clips=len(clips.unique()),
                  safety_failed=int(physical.safety_failed.sum()), nonfinite_failed=int(physical.nonfinite_failed.sum()),
                  safety_survival=float((~physical.safety_failed).float().mean()),
                  physical_failed=int(physical.failed.sum()), sustained_lost_grip=int(physical.sustained_lost_grip.sum()),
                  dual_hand_detach_failed=int(physical.dual_hand_detach_failed.sum()),
                  box_slip_drop_failed=int(physical.box_slip_drop_failed.sum()),
                  loaded05=physical.loaded05_summary(full_rollout=False))
    return _join_windows(windows, env.layout, mode), scores


def _seed_probe(seed, device):
    torch.random.default_generator.manual_seed(seed)
    if torch.device(device).type == "cuda":
        torch.cuda.manual_seed(seed)


@torch.inference_mode()
def evaluate_deploy_snapshot(args, gate, probe, teacher, student, command_scale, wm, ref, layout, *, v_loss=None):
    """Frozen rehearsal/production entry point. Only GateController.observe commits a formal block."""
    devices = [torch.cuda.current_device()] if torch.device(probe.device).type == "cuda" else []
    block = None
    metrics = {}
    with torch.random.fork_rng(devices=devices):
        was_training = wm.training
        wm.eval()
        try:
            _seed_probe(args.seed, probe.device)
            align = probe.run(teacher, "teacher", student=student, command_scale=command_scale, steps=50)
            metrics["alignment"] = align
            if not all(math.isfinite(align[k]) for k in ("cosine", "action_rms")):
                raise ValueError("nonfinite command alignment")
            if align["cosine"] < gate.cmd_cosine_min or align["action_rms"] > gate.cmd_action_rms_max:
                return dict(status="cmd_regressed", block_id=None, reasons=["command alignment"], metrics=metrics)
            if v_loss is not None and not math.isfinite(v_loss):
                raise ValueError("nonfinite critic loss")
            if gate.deploy_stop_reason is not None or gate.deploy_formal_evals_used >= 2:
                raise ValueError(gate.deploy_stop_reason or "deploy_formal_evals_exhausted")
            rehearsal = args.deploy_gate_only
            seed = args.seed + (2_000_003 if rehearsal else 1_000_003 + gate.deploy_formal_evals_used)
            block = f"{'rehearsal' if rehearsal else 'deploy_v1'}/seed={seed}"
            if block in gate.deploy_consumed_eval_blocks:
                raise ValueError(f"duplicate deploy block {block}")
            # Training is synchronous. The student's parameters cannot change during this inference call.
            frozen = copy.deepcopy(wm).eval().requires_grad_(False)
            frozen.load_state_dict(WorldModel.lift_independent_wrist_head_state(ref["wm"], frozen))
            policy = copy.deepcopy(student).eval().requires_grad_(False)
            mode = args.wm_lag_mode

            def paired(data, name):
                if getattr(wm, "use_table_meta", False) and hasattr(probe.motion, "table_meta"):
                    data["table_meta"] = pack_table_meta(probe.motion.table_meta[data["clip"]])
                return evaluate_wm_paired_cohort(wm, frozen, data, ref["inc_std"], ref["box_inc_std"],
                                                 ref["err_floor"], source_name=name,
                                                 teacher_lag_mode=ref.get("wm_input_semantics", "legacy"))

            if args.deploy_teacher_tapes:
                data = teacher_tape_cohort(args.deploy_teacher_tapes, args.motion_dir, probe.motion, layout, mode)
                metrics["teacher"] = paired(data, "teacher")
                del data
            clean_world = wm
            if mode == "layer2_structural" and getattr(probe, "dynamics_actions", None) is None:
                # The clean simulator has zero actuation lag on every row.
                def immediate_step(state, action, previous, xi, scene, table_meta=None):
                    table_args = {} if table_meta is None else dict(table_meta=table_meta)
                    return wm.step_carry(state, action, action, xi, scene, **table_args)
                clean_world = SimpleNamespace(step_carry=immediate_step, step_depth=wm.step_depth,
                                              use_table_meta=getattr(wm, "use_table_meta", False))
            metrics["clean"] = probe.run(policy, "student", steps=50, world=clean_world, horizon=32,
                                         normalize_xi=layout.normalize)
            _seed_probe(seed, probe.device)
            data, metrics["deploy"] = collect_deploy_block(probe, policy, wm, args.deploy_eval_envs,
                                                           args.deploy_eval_steps, mode)
            metrics["student"] = paired(data, "student")
            result = summarize_deploy_eval(block, metrics.get("teacher"), metrics["student"],
                                           metrics["clean"], metrics["deploy"])
            result["metrics"]["alignment"] = align
            return result
        except (ValueError, KeyError, OSError, RuntimeError, TypeError, IndexError) as exc:
            return dict(status="hard_fail", block_id=block, reasons=[f"{type(exc).__name__}: {exc}"], metrics=metrics)
        finally:
            wm.train(was_training)


def finite_evidence(value):
    """Keep diagnostics JSON-serializable on the very failures that require a durable stop."""
    if isinstance(value, dict):
        return {k: finite_evidence(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite_evidence(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def write_deploy_evidence(args, iteration, ref, result):
    """Store full diagnostics separately from the bounded training log entry."""
    result = finite_evidence(result)
    prefix = "deploy_gate_rehearsal" if args.deploy_gate_only else "deploy_gate_eval"
    filename = f"{prefix}_{iteration:06d}.json"
    path = Path(args.log_dir) / filename
    evidence = dict(result, iteration=iteration, deploy_gate_version=1, wm_lag_mode=args.wm_lag_mode,
                    teacher_wm_lag_mode=ref.get("wm_input_semantics", "legacy"),
                    teacher_wm_sha256=ref["wm_tensor_sha256"], teacher_tapes=args.deploy_teacher_tapes or [],
                    teacher_iteration=ref["teacher_iteration"], teacher_file_sha256=ref["teacher_file_sha256"],
                    eval_envs=args.deploy_eval_envs, eval_steps=args.deploy_eval_steps,
                    bootstrap_samples=DEPLOY_GATE_V1_CFG.bootstrap_samples, ucb_quantile=DEPLOY_GATE_V1_CFG.ucb_quantile)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
    os.replace(tmp, path)
    metrics = result["metrics"]
    summary = {name: metrics[name] for name in ("clean", "deploy", "alignment") if name in metrics}
    for name in ("teacher", "student"):
        if name in metrics:
            summary[name] = metrics[name]["groups"].get("all")
    return dict(result, metrics=summary, evidence=filename)
