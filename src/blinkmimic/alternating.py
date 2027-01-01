"""Schedule and objectives for the direct-body A/B curriculum."""

import math
from dataclasses import asdict, dataclass, field

import torch

from .rotations import rot_angle_sq, safe_yaw_mat


# (imagined B fraction, real B fraction at reset)
RUNGS = ((.15, .05), (.30, .15), (.50, .30), (.80, .60))
LEGACY_RUNGS = ((.15, .05, 1.), (.30, .15, .8), (.50, .30, .6), (.75, .50, .4))
RUNG_STEPS = 500
GATE_VERSION = 6
DUAL_WM_WINDOW_VERSION = 5
GATE_INTERVAL = 100
WM_WARMUP_STEPS = 25
WM_TAIL_STEPS = 25
WM_WARMUP_EXTENSION = 50
WM_PEAK_LR = 6e-5


def _within(row, key, low=-math.inf, high=math.inf):
    value = row.get(key)
    return value is not None and math.isfinite(value) and low <= value <= high


def wm_ready(row):
    return _within(row, "wm_err8_in_domain", high=.50) and _within(row, "wm_err8", high=.65)


def passes_m3(row, *, final):
    return (row.get("reason") not in (None, "regression")
            and _within(row, "cosine", low=.80) and _within(row, "action_rms", high=.25)
            and _within(row, "a_drop", high=.015) and _within(row, "real_vs_imag_gap", -.15, .15)
            and _within(row, "b_survival_50", low=.85 if final else .82)
            and _within(row, "physical_survival", low=.92) and wm_ready(row)
            and _within(row, "steady_it_per_s", low=1.55))


def m3_result(windows):
    """Require a single recorded curriculum and five contiguous Rung 0 windows."""
    aligned = [r for r in windows if r["stage"] == 1 and r["reason"] == "shadow_alignment_passed"]
    warmed = [r for r in windows if r["stage"] == 1.5 and r["reason"] == "critic_warmup_passed"]
    rows = [r for r in windows if r["stage"] == 2]
    count = RUNG_STEPS // GATE_INTERVAL
    updates = sum(r.get("actor_updates", 0) for r in rows)
    rl = sum(abs(r.get("actor_rl_loss", 0.)) * r.get("actor_updates", 0) for r in rows)
    dagger = sum(r.get("weighted_dagger_loss", 0.) * r.get("actor_updates", 0) for r in rows)
    anchor = sum(r.get("weighted_anchor_loss", 0.) * r.get("actor_updates", 0) for r in rows)
    fraction = dagger / rl if rl > 0 and math.isfinite(rl) else None
    mean_anchor = anchor / updates if updates else None
    passed = (len(aligned) == len(warmed) == 1 and aligned[0]["iteration"] <= 2500
              and aligned[0]["iteration"] < warmed[0]["iteration"] and wm_ready(warmed[0])
              and _within(warmed[0], "v_loss") and len(rows) == count
              and all(r["iteration"] == warmed[0]["iteration"] + i * GATE_INTERVAL
                      and r.get("actor_updates") == GATE_INTERVAL
                      and r.get("fast_subset") == (i < count) and passes_m3(r, final=i == count)
                      for i, r in enumerate(rows, 1))
              and fraction is not None and .05 <= fraction <= .25
              and mean_anchor is not None and math.isfinite(mean_anchor) and mean_anchor > .0027)
    return dict(experiment="m3", passed=passed, windows=windows, weighted_dagger_fraction=fraction,
                mean_weighted_anchor_loss=mean_anchor)


@dataclass
class GateController:
    stage: float = 1
    rung: int = 0
    entered: int = 0
    passed_windows: int = 0
    teacher_success: float | None = None
    model_b: bool = True
    stage1_5_iters: int = 100
    pi_warmup_iters: int = 100
    initial_dagger_weight: float = .25
    stage1_step: int = 0
    stage1_5_step: int = 0
    pi_warmup_step: int = 0
    pi_warmup_total: int = 100
    stage2_entered: int = 0
    stage1_5_extra_iters: int = 0
    teacher_fast_success: float | None = None
    stage3_dagger_weight: float = 0.
    student_reward_blend: float = 1.
    tracking_gate_min: float = 0.
    stage3_lr_min: float = 2e-5
    stage3_decay_iters: int = 0
    stage3_decay_start: int | None = None
    rung_steps: int = RUNG_STEPS
    gate_interval: int = GATE_INTERVAL
    stage2_pass_windows: int = 2
    deploy_gate: bool = False
    loaded05_full_p_min: float = .75
    deploy_formal_evals_used: int = 0
    deploy_extension_used: int = 0
    deploy_cmd_bounces_used: int = 0
    deploy_consumed_eval_blocks: list[str] = field(default_factory=list)
    deploy_stop_reason: str | None = None
    stage2_min_dagger_frac: float = .2
    local_tracking_gate: bool = False
    rung3_max_windows: int = 3
    stage3_blend_end: float | None = None
    stage3_dagger_end: float | None = None
    stage1_survival_min: float = .80
    rung3_a_drop_max: float = .025
    stage3_wm_lr_min: float | None = None
    stage3_critic_lr_min: float | None = None
    cmd_cosine_min = .82
    cmd_action_rms_max = .19

    def enable_deploy_gate(self, saved, version):
        """Only pre-v6 checkpoints may start without a ledger."""
        if version >= 6:
            required = {k for k in self.__dataclass_fields__ if k.startswith("deploy_")}
            if required - saved.keys() or saved["deploy_gate"] is not True:
                raise ValueError("missing v6 deploy gate budget or inactive deploy gate")
        blocks = self.deploy_consumed_eval_blocks
        if (not isinstance(blocks, list) or not all(isinstance(b, str) and b for b in blocks)
                or len(set(blocks)) != len(blocks) or len(blocks) != self.deploy_formal_evals_used
                or any(type(n) is not int or not 0 <= n <= cap for n, cap in (
                    (self.deploy_formal_evals_used, 2), (self.deploy_cmd_bounces_used, 2),
                    (self.deploy_extension_used, 1)))
                or self.deploy_extension_used > self.deploy_formal_evals_used
                or (self.deploy_stop_reason is not None and not isinstance(self.deploy_stop_reason, str))):
            raise ValueError("invalid deploy gate budget")
        self.deploy_consumed_eval_blocks = blocks.copy()
        self.deploy_gate = True

    def _observe_deploy(self, iteration, result):
        status, block = result.get("status"), result.get("block_id")
        if self.deploy_stop_reason is not None:
            return "deploy_halt"
        if status == "cmd_regressed":
            if self.deploy_cmd_bounces_used < 2:
                self.deploy_cmd_bounces_used += 1
                return self._move(1, 0, iteration, "deploy_cmd_regressed")
            self.deploy_stop_reason = "deploy_cmd_bounces_exhausted"
            return "deploy_halt"
        if self.deploy_formal_evals_used >= 2:
            self.deploy_stop_reason = "deploy_formal_evals_exhausted"
            return "deploy_halt"
        if isinstance(block, str) and block:
            self.deploy_consumed_eval_blocks.append(block)
            self.deploy_formal_evals_used += 1
        elif status != "hard_fail":
            raise ValueError("formal deploy evaluation requires a block_id")
        if status == "pass":
            return self._move(2, 0, iteration, "deploy_warmup_passed")
        if status == "marginal" and self.deploy_extension_used < 1 and self.deploy_formal_evals_used < 2:
            self.deploy_extension_used += 1
            self.stage1_5_extra_iters = WM_WARMUP_EXTENSION
            return "deploy_warmup_extended"
        cause = "deploy_extension_exhausted" if status == "marginal" else "deploy_hard_fail"
        self.deploy_stop_reason = " / ".join([cause, *result.get("reasons", [])])
        return "deploy_halt"

    @property
    def schedule(self):
        if not self.model_b:
            if self.stage == 2:
                return LEGACY_RUNGS[self.rung]
            return (1., 1., .1) if self.stage == 3 else (0., 0., 0.)
        if self.stage == 1.5:
            return (*RUNGS[0], 0.)
        if self.stage == 2:
            fraction = self.rung / (len(RUNGS) - 1)
            weight = self.initial_dagger_weight * ((1 - fraction) + self.stage2_min_dagger_frac * fraction)
            return (*RUNGS[self.rung], weight)
        return (1., 1., self.stage3_dagger_weight) if self.stage == 3 else (0., 0., 0.)

    def due(self, iteration, log_every):
        if self.stage == 1:
            return iteration % log_every == 0
        elapsed = iteration - self.entered
        if self.stage == 1.5:
            return self.stage1_5_step >= self.stage1_5_iters + self.stage1_5_extra_iters
        return self.stage == 2 and elapsed > 0 and (
            elapsed % self.rung_steps == 0 or (self.model_b and elapsed % self.gate_interval == 0)
        )

    @property
    def collect_wm8(self):
        # Called before advance(). An extension starts a fresh measurement window.
        target = self.stage1_5_iters + self.stage1_5_extra_iters
        return self.stage == 2 or (self.stage == 1.5 and self.stage1_5_step >= target - WM_TAIL_STEPS)

    def advance(self):
        if self.stage == 1:
            self.stage1_step += 1
        elif self.stage == 1.5:
            self.stage1_5_step += 1
        elif self.stage == 2:
            self.pi_warmup_step = min(self.pi_warmup_step + 1, self.pi_warmup_total)

    def learning_rates(self, iteration, decay_end, pi_peak):
        """Actor and WM learning rates at the start of an iteration."""
        if self.stage == 1:
            return 0., 0.
        if self.stage == 1.5:
            warmup = min(1., self.stage1_5_step / (WM_WARMUP_STEPS - 1))
            return 0., WM_PEAK_LR * warmup
        if self.stage == 3:
            if self.stage3_decay_iters > 0 and self.stage3_lr_min < 2e-5:
                cos_w = self._stage3_cosine_weight(iteration)
                pi_rate = self.stage3_lr_min + (2e-5 - self.stage3_lr_min) * cos_w
                wm_rate = pi_rate
                if self.stage3_wm_lr_min is not None:
                    wm_floor = min(2e-5, max(self.stage3_lr_min, self.stage3_wm_lr_min))
                    wm_rate = wm_floor + (2e-5 - wm_floor) * cos_w
                return pi_rate, wm_rate
            return 2e-5, 2e-5

        def decay(start, high):
            progress = min(1., max(0., (iteration - start) / max(1, decay_end - 1 - start)))
            return 2e-5 + (high - 2e-5) * .5 * (1 + math.cos(math.pi * progress))

        pi_lr = decay(self.stage2_entered + self.pi_warmup_iters - 1, pi_peak)
        pi_lr *= min(1., self.pi_warmup_step / max(1, self.pi_warmup_total - 1))
        return pi_lr, decay(self.stage2_entered, WM_PEAK_LR)

    def _stage3_cosine_weight(self, iteration):
        start = self.entered if self.stage3_decay_start is None else self.stage3_decay_start
        progress = min(1., max(0., (iteration - start) / self.stage3_decay_iters))
        return .5 * (1 + math.cos(math.pi * progress))

    def stage3_critic_lr(self, iteration, base_lr: float = 3e-4) -> float:
        floor = self.stage3_critic_lr_min
        if self.stage != 3 or floor is None or floor >= base_lr:
            return base_lr
        if self.stage3_decay_iters == 0:
            return floor
        return floor + (base_lr - floor) * self._stage3_cosine_weight(iteration)

    def stage3_cmd_bptt_lr(self, iteration, pi_lr, *, warmup_iters: int = 50) -> float:
        if self.stage != 3:
            return 0.
        start = self.entered if self.stage3_decay_start is None else self.stage3_decay_start
        warmup = min(1., (max(0, iteration - start) + 1) / max(1, warmup_iters))
        return pi_lr * warmup

    def _stage3_linear(self, iteration, initial, end):
        if self.stage != 3 or end is None:
            return initial
        if self.stage3_decay_iters == 0:
            return end
        start = self.entered if self.stage3_decay_start is None else self.stage3_decay_start
        progress = min(1., max(0., (iteration - start) / self.stage3_decay_iters))
        return initial + (end - initial) * progress

    def stage3_dagger_at(self, iteration) -> float:
        return self._stage3_linear(iteration, self.stage3_dagger_weight, self.stage3_dagger_end)

    def reward_blend(self, iteration, command_reward):
        if self.model_b:
            return self._stage3_linear(iteration, self.student_reward_blend, self.stage3_blend_end)
        if self.stage == 3 and command_reward:
            return min(1., max(0., (iteration - self.entered) / RUNG_STEPS))
        return 0.

    def state_dict(self):
        return asdict(self)

    def _move(self, stage, rung, iteration, reason):
        if stage == 1 or stage == 1.5:
            self.stage1_5_step = self.pi_warmup_step = 0
            self.stage1_5_extra_iters = 0
        if stage == 2 and self.stage != 2:
            self.stage2_entered = iteration
            self.pi_warmup_step = 0
            self.pi_warmup_total = self.pi_warmup_iters
        self.stage, self.rung, self.entered, self.passed_windows = stage, rung, iteration, 0
        return reason

    def observe(self, iteration, metrics, *, shadow_migration=False):
        if self.deploy_gate and "deploy_eval" in metrics:
            evaluation = metrics["deploy_eval"]
            block = evaluation.get("block_id")
            if evaluation.get("status") != "cmd_regressed" and block in self.deploy_consumed_eval_blocks:
                raise ValueError(f"duplicate deploy evaluation block {block}")

        def passes(key, test):
            value = metrics.get(key)
            return value is not None and math.isfinite(value) and test(value)

        if self.model_b:
            if self.stage == 1:
                ready = (passes("cosine", lambda x: x >= .82)
                         and passes("action_rms", lambda x: x <= .19)
                         and passes("physical_survival", lambda x: x >= .92)
                         and passes("survival_50", lambda x: x >= self.stage1_survival_min))
                self.passed_windows = self.passed_windows + 1 if ready else 0
                if self.passed_windows >= 2:
                    return self._move(1.5, 0, iteration, "shadow_alignment_passed")
            elif self.stage == 1.5 and self.stage1_5_step >= self.stage1_5_iters + self.stage1_5_extra_iters:
                if self.deploy_gate:
                    return self._observe_deploy(iteration, metrics["deploy_eval"])
                finite_critic = _within(metrics, "v_loss")
                if finite_critic and wm_ready(metrics):
                    return self._move(2, 0, iteration, "critic_warmup_passed")
                if (finite_critic and self.stage1_5_extra_iters == 0
                        and _within(metrics, "wm_err8_in_domain", high=.60)
                        and _within(metrics, "wm_err8", high=.72)):
                    self.stage1_5_extra_iters = WM_WARMUP_EXTENSION
                    return "critic_warmup_extended"
                return self._move(1, 0, iteration, "critic_warmup_failed")
            elif self.stage == 2:
                unsafe = self.deploy_gate and (
                    metrics.get("nonfinite_failed") not in (None, 0)
                    or (metrics.get("safety_survival") is not None and not _within(metrics, "safety_survival", .85))
                )
                drop_limit = self.rung3_a_drop_max if self.rung == len(RUNGS) - 1 else .020
                if (unsafe or passes("a_drop", lambda x: x > drop_limit)
                        or passes("real_vs_imag_gap", lambda x: abs(x) > .15)):
                    stage, rung = (2, self.rung - 1) if self.rung else (1, 0)
                    return self._move(stage, rung, iteration, "regression")
                elapsed = iteration - self.entered
                if elapsed < self.rung_steps or elapsed % self.rung_steps:
                    return "hold"
                ready = (passes("a_drop", lambda x: x <= drop_limit)
                         and passes("real_vs_imag_gap", lambda x: abs(x) <= .15)
                         and passes("b_survival_50", lambda x: x >= .85)
                         and passes("imag_survival_b", lambda x: x >= .85))
                if ready and self.rung < len(RUNGS) - 1:
                    return self._move(2, self.rung + 1, iteration, "rung_passed")
                core_safe = (ready and self.deploy_gate and not metrics.get("fast_subset", False)
                             and passes("physical_survival", lambda x: x >= .92)
                             and _within(metrics, "safety_survival", .90, 1.)
                             and metrics.get("nonfinite_failed") == 0
                             and metrics.get("05_empty_task_failed") == 0
                             and metrics.get("loaded05_acquire_failed") == 0
                             and metrics.get("loaded05_nonfinite_failed") == 0)
                track_key = ("unified_T_B" if self.local_tracking_gate and "unified_T_B" in metrics
                             else "student_tracking_success")
                ready = (ready and passes("physical_success", lambda x: x >= .85)
                         and passes("physical_survival", lambda x: x >= .92)
                         and (self.tracking_gate_min <= 0.
                              or passes(track_key, lambda x: x >= self.tracking_gate_min)))
                if self.deploy_gate and self.rung == len(RUNGS) - 1:
                    # Global completion remains legacy. Loaded standing uses full-clip unified P.
                    if self.loaded05_full_p_min > 0 or "unified_loaded05_rollouts" in metrics:
                        ready = (ready and metrics.get("unified_loaded05_rollouts") == 16
                                 and _within(metrics, "unified_loaded05_pass_rate", self.loaded05_full_p_min, 1.))
                    ready = (ready and not metrics.get("fast_subset", False)
                             and _within(metrics, track_key, self.tracking_gate_min, 1.)
                             and _within(metrics, "safety_survival", .90, 1.)
                             and metrics.get("nonfinite_failed") == 0
                             and metrics.get("stage_3_rollouts") == 30
                             and metrics.get("05_empty_rollouts") == 16
                             and metrics.get("loaded05_rollouts") == 16
                             and _within(metrics, "stage_3_task_failed", 0, 2)
                             and _within(metrics, "stage_3_safety_failed", 0, 1)
                             and metrics.get("05_empty_task_failed") == 0
                             and metrics.get("loaded05_acquire_failed") == 0
                             and metrics.get("loaded05_nonfinite_failed") == 0)
                self.passed_windows = self.passed_windows + 1 if ready else 0
                if self.passed_windows >= self.stage2_pass_windows:
                    return self._move(3, self.rung, iteration, "specialization_passed")
                if (self.deploy_gate and self.rung == len(RUNGS) - 1
                        and self.rung3_max_windows > 0
                        and elapsed // self.rung_steps >= self.rung3_max_windows
                        and core_safe):
                    return self._move(3, self.rung, iteration, "rung3_dwell_passed")
            return "hold"

        if self.stage == 1:
            ready = (passes("survival_50", lambda x: x >= .75)
                     and passes("action_rms", lambda x: x <= .20)
                     and passes("cosine", lambda x: x >= .78)
                     and passes("depth_cosine", lambda x: x >= .995))
            self.passed_windows = self.passed_windows + 1 if ready else 0
            if ready and (shadow_migration or self.passed_windows >= 2):
                return self._move(2, 0, iteration, "shadow_alignment_passed")
        elif self.stage == 2:
            if passes("a_drop", lambda x: x > .02) or passes("term_b", lambda x: x > .25):
                stage, rung = (2, self.rung - 1) if self.rung else (1, 0)
                return self._move(stage, rung, iteration, "regression")
            ready = (passes("imag_survival_b", lambda x: x >= .85)
                     and passes("term_b", lambda x: x < .20)
                     and passes("a_drop", lambda x: x < .02))
            if ready and self.rung < len(RUNGS) - 1:
                return self._move(2, self.rung + 1, iteration, "rung_passed")
            ready = (ready and passes("physical_success", lambda x: x >= .85)
                     and passes("physical_survival", lambda x: x >= .92))
            self.passed_windows = self.passed_windows + 1 if ready else 0
            if self.passed_windows == 2:
                return self._move(3, self.rung, iteration, "specialization_passed")
        return "hold"


def legacy_imagined_dagger(actions, targets, valid, survival, use_student):
    """Average the weighted squared action distance over time and the mixed batch."""
    mask = valid & use_student.unsqueeze(0)
    error = torch.where(mask[..., None], actions - targets.detach(), 0.)
    weights = torch.where(mask, survival.detach(), 0.)
    return (error.square().sum(-1) * weights).mean()


def track_survival(teacher_done, initial_in_domain=None):
    """Teacher-domain weight at each action state, including the imagined start."""
    done = teacher_done.detach()
    if done.dtype == torch.bool:
        done = done.float()
    survival = torch.cumprod(1. - done, dim=0)
    return survival if initial_in_domain is None else torch.where(initial_in_domain[None], survival, 0.)


def action_mse(actions, targets, mask, weight=None):
    """Sum per-joint means over time and average over trajectories with valid steps."""
    error_mask = mask if weight is None else mask & (weight != 0)
    error = torch.where(error_mask[..., None], actions - targets.detach(), 0.)
    per_step = error.square().mean(-1)
    if weight is not None:
        per_step = per_step * torch.where(error_mask, weight, 0.)
    per_traj = per_step.sum(0)
    return per_traj.sum() / error_mask.any(0).sum().clamp_min(1)


def imagined_dagger(actions, targets, valid, teacher_done, use_student, *, initial_in_domain=None, step_scale=None):
    mask = valid & use_student.unsqueeze(0)
    weight = track_survival(teacher_done, initial_in_domain)
    # Scaling a loaded-05 trajectory must not rescale other trajectories in the batch.
    if step_scale is not None:
        weight = weight * step_scale
    safe = torch.where((mask & (weight != 0))[..., None], actions - targets.detach(), 0.)
    return (safe.square().mean(-1) * weight).sum(0).sum() / mask.any(0).sum().clamp_min(1)


def teacher_domain_after_step(in_domain, is_student, teacher_done):
    return ~is_student | (in_domain & ~teacher_done)


def cmd_domain_exit(state, frame, motion, track_done, terms=None):
    """Egocentric alignment boundary beyond which drifted ZOH Student-B states are excluded from fit_cmd."""
    e_root_xy = (state[0][..., :2] - motion.root_p[frame][..., :2]).square().sum(-1)
    yaw_err_sq = rot_angle_sq(safe_yaw_mat(state[1]), safe_yaw_mat(motion.root_R[frame]))
    outside = track_done | (e_root_xy > .30**2) | (yaw_err_sq > .35**2)
    if getattr(motion, "object_state", False):
        present = motion.scene(frame)[..., 0].bool()
        e_box = terms["e_box_pos"] if terms is not None else (state[6] - motion.box_pos[frame]).square().sum(-1)
        outside = outside | (present & (e_box > .16**2))
    return outside


def soft_cmd_domain_exit(state, frame, motion, soft_track_done, terms=None):
    """Smooth egocentric domain exit probability for gating imagined DAgger under held/noisy commands."""
    e_root_xy = (state[0][..., :2] - motion.root_p[frame][..., :2]).square().sum(-1)
    yaw_err_sq = rot_angle_sq(safe_yaw_mat(state[1]), safe_yaw_mat(motion.root_R[frame]))
    alive = ((1. - soft_track_done)
             * torch.sigmoid((.14**2 - e_root_xy) / (2 * .14 * .008))
             * torch.sigmoid((.18**2 - yaw_err_sq) / (2 * .18 * .010)))
    if getattr(motion, "object_state", False):
        present = motion.scene(frame)[..., 0].bool()
        e_box = terms["e_box_pos"] if terms is not None else (state[6] - motion.box_pos[frame]).square().sum(-1)
        box_alive = torch.sigmoid((.09**2 - e_box) / (2 * .09 * .005))
        alive = alive * torch.where(present, box_alive, 1.)
    return 1. - alive


def command_lr(base_lr, iteration, decay_end, *, joint=False):
    """Decay within the original Stage 1 horizon and hold the floor during joint training."""
    halfway = decay_end // 2
    fraction = 1. if joint else min(1., max(0., (iteration - halfway) / max(1, decay_end - halfway)))
    return base_lr * (1. - .75 * fraction)
