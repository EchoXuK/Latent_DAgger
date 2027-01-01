"""Deterministic, chunked clip-start probes for the A/B curriculum."""

import copy
import ctypes as ct
import math
import os
import threading
import time
from collections import defaultdict

import torch

from g1_stand import VERSION, summarize

from .box_carry import STAGES, stage_index
from .carry_camera import CarryCamera
from .carry_task import CarryPhysicalStats, CarryStudentTask, UnifiedFiveTaskStats
from .deploy_gate import paired_survival_scores
from .env import TrackingSim, make_sim
from .mdp import unflatten_state
from .table_geom import pack_table_meta
from .tri_latent import P2_VARIANT, TriLatentPolicy, command_alignment, init_depth_gate, step_depth_gate


LONG_CLIPS = 32
PROBE_COUNT_PREFIXES = ("loaded05_", "stage_3_", "05_empty_")


FIVE_TASK_GROUPS = (*STAGES[:4], "empty05", "loaded05")


def score_five_task_snapshot(unified_summary, *, hard_nonfinite=0, min_safety=.90, targets=None):
    """Rank completed samples only. Equal provisional targets keep the weakest raw rate decisive."""
    groups = unified_summary.get("per_stage", unified_summary)
    targets = {key: .5 for key in FIVE_TASK_GROUPS} | (targets or {})
    rates, total, unsafe, nonfinite = {}, 0, 0, hard_nonfinite
    for key in FIVE_TASK_GROUPS:
        row = groups.get(key, {})
        n = row.get("n", 0)
        if n <= 0 or not 0 <= row.get("Y", -1) <= n:
            return dict(safe=False, worst_margin=None, mean_Y=None, per_task_Y={}, missing_group=key)
        rates[key] = row["Y"] / n
        nonfinite += row.get("nonfinite", 0)
        total += n
        unsafe += row.get("unsafe", row.get("hard_failure", 0) + row.get("fail_streak_s2", 0))
    safety = 1 - unsafe / total
    return dict(safe=nonfinite == 0 and safety >= min_safety, safety=safety, nonfinite=nonfinite,
                worst_margin=min(rates[k] - targets[k] for k in rates), mean_Y=sum(rates.values()) / len(rates),
                per_task_Y=rates, targets=targets)


def score_v4_deploy_snapshot(unified_summary, *, hard_nonfinite=0, min_safety=.92, max_table_pen=.05,
                             idle_arm_err=None, max_idle_arm_err=.35, table_pen_rate: float | None = None):
    """Rank V4 deployments by weighted task success and pooled penetration rate."""
    if table_pen_rate is not None:
        table_pen_rate = float(table_pen_rate)
        if not math.isfinite(table_pen_rate) or table_pen_rate < 0:
            raise ValueError("table_pen_rate must be finite and nonnegative")
    groups = unified_summary.get("per_stage", unified_summary)
    weights = {"01_approach_lift": .25, "02_carry_move": .20, "03_lower_place": .25,
               "04_locomotion": .10, "empty05": .10, "loaded05": .10}
    rates, total, unsafe, nonfinite, table_pen_total = {}, 0, 0, hard_nonfinite, 0
    for key in FIVE_TASK_GROUPS:
        row = groups.get(key) or {}
        n, y = row.get("n"), row.get("Y")
        if (not isinstance(n, (int, float)) or not math.isfinite(n) or n <= 0
                or not isinstance(y, (int, float)) or not 0 <= y <= n):
            return dict(safe=False, composite_score=None, safety=None, table_pen_rate=None,
                        nonfinite=hard_nonfinite, per_task_Y={}, idle_arm_err=idle_arm_err, missing_group=key)
        rates[key] = y / n
        total += n
        unsafe += row.get("unsafe", row.get("hard_failure", 0) + row.get("fail_streak_s2", 0))
        nonfinite += row.get("nonfinite", 0)
        if table_pen_rate is None:
            table_pen_total += row.get("table_pen_failed", row.get("table_pen", 0))
    if table_pen_rate is None:
        table_pen_rate = table_pen_total / total
    safety = 1. - unsafe / total
    composite_score = sum(weights[k] * rates[k] for k in FIVE_TASK_GROUPS) - .50 * table_pen_rate
    safe = (nonfinite == 0 and safety >= min_safety and table_pen_rate <= max_table_pen
            and (idle_arm_err is None or idle_arm_err <= max_idle_arm_err))
    return dict(safe=safe, composite_score=composite_score, safety=safety, table_pen_rate=table_pen_rate,
                nonfinite=nonfinite, per_task_Y=rates, idle_arm_err=idle_arm_err)


def stratified_gate_clips(stages, length_order, count):
    """Include all clips from slots 4 and 5, then sample evenly across stages and clip lengths."""
    groups = [[] for _ in STAGES]
    for clip in length_order:
        groups[stage_index(stages[clip])].append(clip)
    selected = groups[3] + groups[4]
    if not len(selected) <= count <= len(length_order):
        return None

    carry_groups = groups[:3]
    quotas = [0] * len(carry_groups)
    remaining = count - len(selected)
    while remaining:
        for i, group in enumerate(carry_groups):
            if remaining and quotas[i] < len(group):
                quotas[i] += 1
                remaining -= 1
    for group, quota in zip(carry_groups, quotas):
        selected.extend(group[(2 * i + 1) * len(group) // (2 * quota)] for i in range(quota))
    return selected


class CarryGateProbe:
    def __init__(self, robot, motion, mdp, device, goal_frames, hist, *, chunk_envs=256, steps=None,
                 use_graph=True, dynamics_actions=None):
        self.dynamics_actions = dynamics_actions
        self.robot, self.motion, self.device = robot, motion, device
        self.mdp = copy.copy(mdp)
        # The trainer compiles these methods for its own batch sizes. The probe captures its own fixed-size step.
        for name in ("obs", "reward", "termination"):
            self.mdp.__dict__.pop(name, None)
        self.goal = type(motion).goal.__get__(motion)
        self.goal_frames, self.hist, self.default_steps = goal_frames, hist, steps
        self.chunk_envs = chunk_envs
        self.use_graph = use_graph and torch.device(device).type == "cuda"
        self.env = None
        self.fast_clips = None
        self.fast_steps = None
        self.graphs = {}
        self.sim_graph = None
        self.models = {}
        self.long_probe = None
        self.long_chunk = None

    def _initialize(self, policy):
        count = min(self.chunk_envs, len(self.motion.names))
        lengths, order = self.motion.clip_len.sort(descending=True, stable=True)
        self.chunks = list(zip(order.split(count), [length - 1 for length in lengths[::count].tolist()]))
        # The longest references exceed 8k frames. Keep the small simulator lazy so
        # short alignment and stratified probes still use only the main graph.
        if policy.variant == P2_VARIANT and count > LONG_CLIPS and len(order) > count:
            self.long_chunk = (order[:LONG_CLIPS], self.chunks[0][1])
            self.short_chunks = list(zip(order[LONG_CLIPS:].split(count),
                                         [n - 1 for n in lengths[LONG_CLIPS::count].tolist()]))
        fast_clips = stratified_gate_clips(self.motion.stages, order.tolist(), count)
        if fast_clips is not None:
            self.fast_clips = order.new_tensor(fast_clips)
            self.fast_steps = int(self.motion.clip_len[self.fast_clips].max()) - 1
        self.env = TrackingSim(make_sim(self.robot), count, self.robot, self.motion, self.mdp, self.device,
                               eval_mode=True, randomize=False, reset_noise=False)
        self.camera = CarryCamera(self.env, deduplicate_meshes=True)
        self.task = CarryStudentTask(self.mdp, self.robot.joint_names)
        self.worlds = torch.arange(count, device=self.device)
        self.ends = torch.zeros_like(self.worlds)
        self.valid = torch.zeros_like(self.worlds, dtype=torch.bool)
        self.tracking_failed = torch.empty_like(self.worlds)
        self.physical_failed = torch.empty_like(self.worlds)
        self.history = torch.zeros(count, self.hist, policy.body_dim, device=self.device)
        self.alpha = torch.zeros(count, 1, device=self.device)
        self.actions = torch.zeros(count, len(self.robot.joint_names), device=self.device)
        self.raw_action_finite = torch.ones(count, dtype=torch.bool, device=self.device)
        cmd_dim = getattr(getattr(self.motion, "commands", None), "cmd_dim", 7)
        self.commands = torch.zeros(count, cmd_dim, device=self.device)
        self.actor_errors = torch.zeros(2, dtype=torch.float64, device=self.device)
        self.totals = torch.zeros(5, dtype=torch.float64, device=self.device)
        self.scale = torch.ones(policy.latent_dims[-1], device=self.device)
        self.physical = CarryPhysicalStats(self.task, self.worlds.new_zeros(count))
        self.live_state = (self.env.f, self.env.ep_step, self.env.a_prev)

    def close(self):
        """Drop the evaluation graphs and simulator after all replays have completed."""
        if self.long_probe is not None:
            self.long_probe.close()
            self.long_probe = None
        self.long_chunk, self.short_chunks = None, ()
        if self.env is None:
            return
        if torch.device(self.device).type == "cuda":
            torch.cuda.synchronize(self.device)
        self.graphs.clear()
        self.sim_graph = None
        self.models.clear()
        self.camera = self.env = self.physical = self.live_state = None
        self.chunks = ()
        self.fast_clips = self.fast_steps = None
        self.history = self.alpha = self.totals = self.scale = None
        self.actions = self.raw_action_finite = self.commands = None
        self.worlds = self.ends = self.valid = self.tracking_failed = self.physical_failed = None

    def _snapshot(self, source, commands):
        depth = getattr(source, "v4_depth_encoder", False)
        layernorm = getattr(source, "v4_actor_layernorm", False)
        model = self.models.get(commands)
        if model is None or (model.v4_depth_encoder, model.v4_actor_layernorm) != (depth, layernorm):
            if model is not None:
                # Captured predictions reference the previous snapshot's parameter addresses.
                self.graphs.clear()
                if self.long_probe is not None:
                    self.long_probe.graphs.clear()
            model = self.models[commands] = TriLatentPolicy(
                self.hist, source.variant, with_commands=bool(commands),
                predict_rel_root=bool(commands) and source.predict_rel_root,
                cmd_dim=getattr(source, "cmd_dim", 7) if commands else 7,
                v4_depth_encoder=depth, v4_actor_layernorm=layernorm,
            ).to(self.device).eval().requires_grad_(False)
        weights = source.state_dict()
        model.load_state_dict({name: weights[name] for name in model.state_dict()})
        return model

    def _reset(self, clips, deploy):
        count = len(clips)
        if count < len(self.worlds):
            clips = torch.cat((clips, clips[:1].expand(len(self.worlds) - count)))
        env, motion, physical = self.env, self.motion, self.physical
        self.valid.copy_(self.worlds < count)
        self.ends.copy_(motion.clip_end[clips])
        env.done_eval.copy_(~self.valid)
        env.failed_eval.zero_()
        self.tracking_failed.fill_(torch.iinfo(self.tracking_failed.dtype).max)
        self.physical_failed.copy_(self.tracking_failed)
        env.reset(self.worlds, motion.clip_start[clips])
        env.ep_disc_ret.zero_()
        env.ep_ret.zero_()
        body = env.observe()[:, :self.history.shape[-1]]
        self.history.copy_(body[:, None].expand_as(self.history))
        if motion.commands is not None:
            self.alpha.copy_(init_depth_gate(motion.commands.sample_cmd(env.f, train=False)))
        physical.recovery.copy_(self.task.recovery_clips[clips])
        physical.stages.copy_(self.task.stages[clips])
        physical.scenes.copy_(motion.scenes[clips])
        physical.ends.copy_(self.ends)
        physical.recovery_complete.copy_(motion.recovery_complete[clips])
        self.raw_action_finite.fill_(True)
        physical.reset_inplace(self.valid & deploy, clips=clips)

    def _score(self, state, frame, action, previous):
        return self.totals.new_zeros(frame.shape, dtype=torch.float32), self.mdp.termination(state, frame), None

    def _predict(self, policy, *, deploy, alignment):
        env = self.env
        observed = env.observe()
        body = observed[:, :policy.body_dim]
        self.history.copy_(torch.cat((self.history[:, 1:], body[:, None]), dim=1))
        depth = self.camera.eval_depth()
        if deploy or alignment:
            cmd = self.motion.commands.sample_cmd(env.f, train=False)
            self.alpha.copy_(step_depth_gate(self.alpha, cmd))
        if deploy:
            self.commands.copy_(cmd)
            action, raw_finite = policy.forward_deploy(self.history, depth, cmd, self.alpha, return_raw_finite=True)
        else:
            priv = policy.privileged(observed, self.goal(env.f, self.goal_frames))
            raw = policy(self.history, depth, priv)
            raw_finite = torch.isfinite(raw).all(-1)
            action = raw.clamp(-20, 20)
        if alignment:
            _, latent, cosine, action_mse, depth_cosine = command_alignment(
                self.models[True], policy, self.history, depth, cmd, priv, self.scale,
                shared_depth=policy.causal_carry, alpha_d=self.alpha,
            )
            if hasattr(self, "actor_errors"):
                for i, key in enumerate((True, "ema")):
                    if key in self.models:
                        mse = command_alignment(
                            self.models[True], policy, self.history, depth, cmd, priv, self.scale,
                            shared_depth=policy.causal_carry, alpha_d=self.alpha, live_actor_policy=self.models[key])[3]
                        self.actor_errors[i].add_(torch.where(~env.done_eval, mse, 0.).sum(dtype=torch.float64))
            values = torch.stack((latent, cosine, action_mse, depth_cosine, torch.ones_like(latent)), -1)
            self.totals.add_(torch.where(~env.done_eval[:, None], values, 0.).sum(0, dtype=torch.float64))
        self.raw_action_finite.copy_(raw_finite)
        self.actions.copy_(action)
        env._obs = None

    def _simulate(self):
        env = self.env
        finite = self.raw_action_finite & torch.isfinite(self.actions).all(-1)
        action = torch.where(finite[:, None], self.actions, 0.)
        out = env.step_core(action, score=self._score)
        failure = out["term"] | ~finite
        self.tracking_failed.copy_(torch.where(failure & ~env.done_eval, env.ep_step, self.tracking_failed))
        env.failed_eval.logical_or_(failure & ~env.done_eval)
        env.done_eval.logical_or_(out["done"] | ~finite)
        state = unflatten_state(out["s1"], object_state=True)
        self.physical.add(state, self.camera.contacts(), self.commands, out["f"], action_finite=finite)
        self.physical_failed.copy_(torch.where(self.physical.failed, self.physical_failed.minimum(env.ep_step),
                                                self.physical_failed))
        f, ep_step, a_prev = self.live_state
        # Finished worlds still occupy a static row. Keep their next reference inside the same clip.
        f.copy_(env.f.minimum(self.ends - 1))
        ep_step.copy_(env.ep_step)
        a_prev.copy_(env.a_prev)
        env.f, env.ep_step, env.a_prev = self.live_state

    def _capture(self, step, *, simulate=False):
        import warp as wp
        from mjlab.sim.sim_data import TorchArray

        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=self.device)
        ws = wp.stream_from_torch(stream)
        stream_from_torch = wp.stream_from_torch
        setitem, use_sim_graph = TorchArray.__setitem__, self.env.sim.use_cuda_graph

        def reuse_capture_stream(source):
            # CarryCamera also wraps the active Torch stream. Warp unregisters the CUDA handle
            # when either wrapper dies, so camera and physics must share this wrapper in capture.
            if isinstance(source, torch.cuda.Stream) and source.cuda_stream == stream.cuda_stream:
                return ws
            return stream_from_torch(source)

        if simulate:
            self.env.sim.use_cuda_graph = False
            TorchArray.__setitem__ = lambda array, index, value: array._tensor.__setitem__(index, value)
        wp.stream_from_torch = reuse_capture_stream
        try:
            # Initialize PyTorch's shared CUDA generator state outside inference mode. It is
            # reused by training graph captures, which update that state with gradients enabled.
            with torch.inference_mode(False), torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                with torch.inference_mode(), wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    wp.capture_begin(stream=ws, external=True)
                    try:
                        step()
                    finally:
                        warp_graph = wp.capture_end(stream=ws)
        finally:
            wp.stream_from_torch = stream_from_torch
            TorchArray.__setitem__ = setitem
            self.env.sim.use_cuda_graph = use_sim_graph
        return graph, warp_graph, ws

    def _imagined_survival(self, policy, world, horizon, normalize_xi):
        env, motion = self.env, self.motion
        state, previous, f = env.state(), env.a_prev, env.f
        scene = motion.scene(f)
        table_args = {}
        if getattr(world, "use_table_meta", False) and hasattr(motion, "table_meta"):
            table_args["table_meta"] = pack_table_meta(motion.table_meta[motion.clip_id[f]])
        xi = normalize_xi(env.xi)
        route = getattr(self, "dynamics_actions", None)
        depth = policy.encode_depth(self.camera.eval_depth())
        history, alpha = self.history, self.alpha
        alive = torch.ones_like(f, dtype=torch.float32)
        recovery = self.physical.recovery
        for _ in range(horizon):
            cmd = motion.commands.sample_cmd(f, train=False)
            alpha = step_depth_gate(alpha, cmd)
            action = policy.command_encoded(history, depth, cmd, alpha).clamp(-20, 20)
            a_dyn, ap_dyn = route(action, previous, xi) if route is not None else (action, previous)
            next_state, _ = world.step_carry(state, a_dyn, ap_dyn, xi, scene, **table_args)
            depth = world.step_depth(state, next_state, scene, depth)
            f = (f + 1).minimum(self.ends - 1)
            obs = self.mdp.obs(next_state, action, env.xi, f)
            body = obs[:, None, :policy.body_dim]
            history = torch.cat((history[:, 1:], body), dim=1)
            alive = alive * (1 - self.task.failure(next_state, scene, cmd[:, 3:7].argmax(-1), recovery, soft=True))
            state, previous = next_state, action
        return alive

    @torch.inference_mode()
    def run(self, policy, branch, *, student=None, ema_actor=None, command_scale=None, steps=None, fast_subset=False,
            world=None, horizon=32, normalize_xi=None, teacher_physical=False):
        started = time.perf_counter()
        if teacher_physical and (branch != "teacher" or student is not None or self.motion.commands is None):
            raise ValueError("Teacher physical scoring requires a teacher rollout with reference commands")
        if not len(self.motion.names):
            return {"rollouts": 0, "success": None}
        if self.env is None:
            self._initialize(policy)
        steps = self.default_steps if steps is None else steps
        if fast_subset:
            if self.fast_clips is None:
                raise ValueError("--gate_chunk_envs must fit all locomotion and stand-up clips in one fast probe")
            chunks, n = ((self.fast_clips, self.fast_steps),), len(self.fast_clips)
        else:
            chunks, n = self.chunks, len(self.motion.names)
        deploy, alignment = branch == "student", student is not None
        policy = self._snapshot(policy, deploy)
        if alignment:
            self._snapshot(student, True)
            self.actor_errors.zero_()
            self.has_ema = ema_actor is not None
            if self.has_ema:
                self._snapshot(ema_actor, "ema")
            self.scale.copy_(command_scale)
        self.totals.zero_()
        counts = defaultdict(float)
        control_steps = 0
        if steps is None and not fast_subset and not alignment and self.long_chunk is not None:
            if self.long_probe is None:
                self.long_probe = CarryGateProbe(self.robot, self.motion, self.mdp, self.device, self.goal_frames,
                                                 self.hist, chunk_envs=LONG_CLIPS, use_graph=self.use_graph,
                                                 dynamics_actions=self.dynamics_actions)
                self.long_probe._initialize(policy)
            # Both graphs read the parent's fixed-address model snapshot. Merge
            # raw counts before dividing, including horizon-eligible pairs.
            control_steps = self.long_probe._run_chunks((self.long_chunk,), counts, policy, deploy, False,
                                                        steps, world, horizon, normalize_xi, teacher_physical)
            chunks = self.short_chunks
        control_steps += self._run_chunks(chunks, counts, policy, deploy, alignment, steps, world, horizon, normalize_xi,
                                          teacher_physical)
        result = self._scores(n, counts, deploy or teacher_physical, alignment, steps, world)
        result.update(control_steps=control_steps, seconds=time.perf_counter() - started)
        return result

    @torch.inference_mode()
    def run_five_task_snapshot(self, weights, *, steps=None):
        """Complete the same stratified cohort for every candidate. Never score padded rows."""
        if self.env is None:
            self._initialize(weights)
        policy = self._snapshot(weights, True)
        chunks = self.chunks if self.fast_clips is None else [(self.fast_clips, self.fast_steps)]
        groups = {key: defaultdict(int) for key in FIVE_TASK_GROUPS}
        stand_rows = []
        measure_pen = getattr(self.mdp, "table_sampler", None) is not None and hasattr(self.motion, "table_meta")
        pen_clips = total_clips = 0
        for clips, length in chunks:
            if steps is not None:
                clips = clips[self.motion.clip_len[clips] - 1 <= steps]
                if not len(clips):
                    continue
                length = int(self.motion.clip_len[clips].max()) - 1
            self._reset(clips, deploy=True)
            stats = UnifiedFiveTaskStats(self.task, clips)
            n = len(clips)
            total_clips += n
            max_pen = None
            if measure_pen:
                stage = self.motion.clip_stage[clips]
                check_mask = ((stage == 0) | (stage == 2)) & stats.present
                if bool(check_mask.any()):
                    max_pen = stats.scene.new_zeros(n)
            stats.begin(self.env.state(slice(0, n)))
            for _ in range(max(length, stats.stand_length)):
                frame = self.env.f[:n].clone()
                self._predict(policy, deploy=True, alignment=False)
                self._simulate()
                state = self.env.state(slice(0, n))
                if max_pen is not None:
                    # stats.table_meta is sliced to clips. add() clears active on the terminal tick.
                    body_p, body_R = self.mdp.kin.forward(*state[:6], all_bodies=True)[:2]
                    depth = self.mdp.table_sampler.penetration(body_p, body_R, stats.table_meta)
                    max_pen = torch.maximum(max_pen, torch.where(check_mask & stats.active, depth, 0.))
                stats.add(state, self.camera.contacts()[:n], self.commands[:n], frame,
                          action_finite=self.raw_action_finite[:n])
            if max_pen is not None:
                pen_clips += int((max_pen > .01).sum())
            result = stats.summary(self.env.failed_eval[:n])
            stand_rows.extend(result["stand_worlds"])
            for key, group in groups.items():
                for metric, value in result["per_stage"].get(key, {}).items():
                    group[metric] += value
        return dict(gate_scorer_version=VERSION, stand_by_kind=summarize(stand_rows),
                    table_pen_clips=pen_clips, table_pen_rate=pen_clips / max(total_clips, 1) if measure_pen else None,
                    per_stage={k: dict(v) for k, v in groups.items()})

    @torch.inference_mode()
    def run_loaded05_full(self, weights, branch="student"):
        """Replay just the loaded stands in one independent, full-length batch."""
        if branch != "student":
            raise ValueError("loaded05 safety requires the student branch")
        motion = self.motion
        loaded = (motion.clip_stage == 4) & ~motion.is_recovery_stage & motion.scenes[:, 0].bool()
        clips = loaded.nonzero().flatten()
        if not len(clips):
            return dict(n_clips=0, full_rollout=False)
        transitions = motion.clip_len[clips] - 1
        if len(clips) != 16 or not bool((transitions == 299).all()):
            raise ValueError("loaded05_full_299 expects 16 loaded stands of 300 frames each")
        devices = [torch.device(self.device)] if torch.device(self.device).type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            probe = CarryGateProbe(self.robot, motion, self.mdp, self.device, self.goal_frames, self.hist,
                                   chunk_envs=len(clips), use_graph=False, dynamics_actions=self.dynamics_actions)
            try:
                probe._initialize(weights)
                policy = probe._snapshot(weights, True)
                # This legacy probe must physically stop at transition 299. A full unified
                # probe would also roll the D rows beyond the end of the reference.
                steps = probe._run_chunks([(clips, 299)], defaultdict(float), policy,
                                          deploy=True, alignment=False, steps=299, world=None,
                                          horizon=32, normalize_xi=None)
                if bool(probe.physical.active.any()):
                    raise RuntimeError("loaded05 full replay ended with active clips")
                return dict(full_rollout=True, control_steps=steps, **probe.physical.loaded05_summary(full_rollout=True))
            finally:
                probe.close()

    def _physical_counts(self, *, full_rollout):
        p = self.physical
        counts = dict(physical_failed=p.failed.sum(), safety_failed=p.safety_failed.sum(),
                      nonfinite_failed=p.nonfinite_failed.sum())
        if full_rollout:
            counts.update(physical_completed=p.completed.sum(),
                          physical_completed_legacy_strict=p.completed_legacy_strict.sum())
        labels = {"n_clips": "rollouts", "task_failed_union": "task_failed"}
        for key, value in p.loaded05_counts(full_rollout=full_rollout).items():
            # Keep the gate's flat metrics unchanged. Diagnostics live in the independent summary.
            if key in ("phys_failed", "cmd_comp_slip_failed", "vel_slip_failed"):
                continue
            counts[f"loaded05_{labels.get(key, key)}"] = value
        empty05 = (p.stages == 4) & ~p.recovery & ~p.scenes[..., 0].bool()
        for name, group in (("stage_3", p.stages == 3), ("05_empty", empty05)):
            mask = self.valid & group
            counts[f"{name}_rollouts"] = mask.sum()
            counts[f"{name}_tracking_failed"] = (mask & self.env.failed_eval).sum()
            counts[f"{name}_safety_failed"] = (mask & p.safety_failed).sum()
            if full_rollout:
                counts[f"{name}_completed"] = (mask & p.completed).sum()
                counts[f"{name}_task_failed"] = (mask & ~p.completed).sum()
        return counts

    def _run_chunks(self, chunks, counts, policy, deploy, alignment, steps, world, horizon, normalize_xi,
                    teacher_physical=False):
        control_steps = 0
        measure_physical = deploy or teacher_physical
        predict = lambda: self._predict(policy, deploy=deploy, alignment=alignment)
        mode = deploy, alignment, alignment and "ema" in self.models
        for clips, full_steps in chunks:
            self._reset(clips, measure_physical)
            max_steps = min(steps, full_steps) if steps is not None else full_steps
            if world is not None:
                eligible = self.valid & (self.ends - self.env.f >= horizon)
                imagined = self._imagined_survival(policy, world, horizon, normalize_xi)
            n = len(clips)
            unified = UnifiedFiveTaskStats(self.task, clips) if deploy and steps is None else None
            if unified is not None:
                unified.begin(self.env.state(slice(0, n)))
                max_steps = max(max_steps, unified.stand_length)
            for tick in range(max_steps):
                if teacher_physical:
                    # Keep the privileged teacher policy. Commands only label the physical transition.
                    self.commands.copy_(self.motion.commands.sample_cmd(self.env.f, train=False))
                if unified is not None:
                    frame = self.env.f[:n].clone()
                if self.use_graph and not self.env.pipe.stateful and tick >= 3:
                    if mode not in self.graphs:
                        self.graphs[mode] = self._capture(predict)
                    if self.sim_graph is None:
                        self.sim_graph = self._capture(self._simulate, simulate=True)
                    self.graphs[mode][0].replay()
                    self.sim_graph[0].replay()
                else:
                    predict()
                    self._simulate()
                if unified is not None:
                    unified.add(self.env.state(slice(0, n)), self.camera.contacts()[:n], self.commands[:n],
                                frame, action_finite=self.raw_action_finite[:n])
                control_steps += 1
                if steps is None and (tick + 1) % 32 == 0:
                    active = ~self.env.done_eval
                    if deploy:
                        active = (active | self.physical.active)[:n] | unified.active
                    elif teacher_physical:
                        active = active | self.physical.active
                    if (unified is None or tick + 1 >= unified.stand_length) and not bool(active.any()):
                        break
            if unified is not None:
                summary = unified.summary(self.env.failed_eval[:n])
                counts.setdefault("stand_rows", []).extend(summary["stand_worlds"])
                # Count only completed 299-transition stands toward the deploy cohort.
                counts["loaded_full"] += int((unified.loaded & ~unified.active &
                                              (unified.end - unified.start == 299)).sum())
                groups = counts.setdefault("groups", {})
                for name, row in summary["per_stage"].items():
                    group = groups.setdefault(name, defaultdict(int))
                    for key in ("n", "P", "T_A", "T_B", "Y"):
                        group[key] += row[key]
            n50 = self.valid & (self.motion.clip_len[self.motion.clip_id[self.env.f]] > 50)
            stats = dict(failed=self.env.failed_eval.sum(), n50=n50.sum(),
                         survived50=(n50 & (self.tracking_failed > 50)).sum())
            if measure_physical:
                stats.update(self._physical_counts(full_rollout=steps is None))
            if world is not None:
                stats.update(paired=eligible.sum(), real=(eligible & (self.physical_failed > horizon)).sum(),
                             imagined=torch.where(eligible, imagined, 0.).sum())
                # Pool eligible trajectories (including long-probe chunks) before computing BSS.
                counts.setdefault("real_pairs", []).append((self.physical_failed > horizon)[eligible])
                counts.setdefault("imag_pairs", []).append(imagined[eligible])
            for key, value in zip(stats, torch.stack(tuple(stats.values())).tolist()):
                counts[key] += value
        return control_steps

    def _scores(self, n, counts, deploy, alignment, steps, world):
        result = dict(rollouts=n, success=1. - counts["failed"] / n, survival_50=None, rollouts_50=int(counts["n50"]))
        if counts["n50"]:
            result["survival_50"] = counts["survived50"] / counts["n50"]
        if deploy:
            result["physical_survival"] = 1. - counts["physical_failed"] / n
            result["safety_survival"] = 1. - counts["safety_failed"] / n
            result.update({key: int(value) for key, value in counts.items()
                           if key.startswith(PROBE_COUNT_PREFIXES) or key in ("safety_failed", "nonfinite_failed")})
            if steps is None:
                result["physical_success"] = counts["physical_completed"] / n
                result["physical_completed_legacy_strict"] = int(counts["physical_completed_legacy_strict"])
                groups = counts.get("groups", {})
                if groups:
                    # summary includes a stage-05 aggregate alongside the two zero-stand subsets.
                    # Keep a disjoint partition, including recovery clips in mixed datasets.
                    groups = dict(groups)
                    if {"05_zero_stand", "empty05", "loaded05"} <= groups.keys():
                        aggregate = groups.pop("05_zero_stand")
                        recovery = {k: v - groups["empty05"][k] - groups["loaded05"][k]
                                    for k, v in aggregate.items()}
                        if recovery["n"]:
                            groups["05_stand_up"] = recovery
                    if sum(row["n"] for row in groups.values()) != n:
                        raise ValueError("unified stage counts do not cover the rollout cohort")
                    stages = {k: dict(v, rollouts=v["n"], passed=v["P"]) for k, v in groups.items()}
                    result.update(gate_scorer_version="legacy_v1+" + VERSION, unified_per_stage=stages,
                                  unified_stand_by_kind=summarize(counts.get("stand_rows", [])))
                    for key in ("P", "Y", "T_A", "T_B"):
                        total = sum(row[key] for row in stages.values())
                        result["unified_" + ("physical_success" if key == "P" else key)] = total / n
                    for tag, name in (("loaded05", "loaded05"), ("02", "02_carry_move")):
                        group = stages.get(name, {})
                        size, passed = group.get("n", 0), group.get("P", 0)
                        if tag == "loaded05" and counts["loaded_full"] != size:
                            size, passed = 0, 0
                        for key, value in dict(rollouts=size, passed=passed, failed=size - passed,
                                               pass_rate=passed / size if size else None).items():
                            result[f"unified_{tag}_{key}"] = value
        if alignment:
            latent, cosine, mse, depth, samples = self.totals.tolist()
            live_mse, ema_mse = self.actor_errors.tolist()
            if samples and self.has_ema:
                result["action_rms_ema"] = (ema_mse / samples) ** .5
            result["alignment_samples"] = int(samples)
            if samples:
                result.update(latent_loss=latent / samples, cosine=cosine / samples,
                              action_rms_frozen=(mse / samples) ** .5, action_rms_live=(live_mse / samples) ** .5,
                              action_rms=(mse / samples) ** .5, depth_cosine=depth / samples)
        if world is not None:
            count = counts["paired"]
            result.update(paired_rollouts=int(count), real_survival_b=counts["real"] / count if count else None,
                          imag_survival_b=counts["imagined"] / count if count else None)
            result.update(paired_brier=None, paired_failed_count=int(count - counts["real"]), paired_failed_mae=None,
                          paired_bss=None, paired_bss_status="INSUFFICIENT_FAILURES")
            if count:
                try:
                    pairs = paired_survival_scores(torch.cat(counts["real_pairs"]), torch.cat(counts["imag_pairs"]))
                except ValueError:
                    # Preserve the legacy aggregates. Deploy admission requires valid paired scores.
                    result["paired_bss_status"] = "INVALID"
                else:
                    result.update({k: v for k, v in pairs.items() if k.startswith("paired_")})
        return result


def measure_gate_runs(evaluate, device, repeats):
    """Sample NVML process memory, including Warp allocations, and whole-device usage."""
    class MemoryInfo(ct.Structure):
        _fields_ = [("total", ct.c_ulonglong), ("free", ct.c_ulonglong), ("used", ct.c_ulonglong)]

    class ProcessInfo(ct.Structure):
        _fields_ = [("pid", ct.c_uint), ("used", ct.c_ulonglong)]

    nvml = ct.CDLL("libnvidia-ml.so.1")
    uuid = f"GPU-{torch.cuda.get_device_properties(device).uuid}".encode()
    handle = ct.c_void_p()
    pid = os.getpid()

    def check(code):
        if code:
            raise RuntimeError(f"NVML gate benchmark query failed with status {code}")

    def used_bytes():
        mem = MemoryInfo()
        check(nvml.nvmlDeviceGetMemoryInfo(handle, ct.byref(mem)))
        count = ct.c_uint(32)
        while True:
            processes = (ProcessInfo * count.value)()
            status = nvml.nvmlDeviceGetComputeRunningProcesses(handle, ct.byref(count), processes)
            if status != 7:  # NVML_ERROR_INSUFFICIENT_SIZE
                check(status)
                break
        for process in processes[:count.value]:
            if process.pid == pid and process.used != ct.c_ulonglong(-1).value:
                return process.used, mem.used
        raise RuntimeError("NVML did not report GPU memory for the training process")

    check(nvml.nvmlInit_v2())
    try:
        check(nvml.nvmlDeviceGetHandleByUUID(uuid, ct.byref(handle)))
        torch.cuda.synchronize(device)
        baseline, device_baseline = used_bytes()
        for attempt in range(1, repeats + 1):
            samples, errors = [used_bytes()], []
            done = threading.Event()

            def sample():
                try:
                    while not done.wait(.01):
                        samples.append(used_bytes())
                except RuntimeError as error:
                    errors.append(error)

            monitor = threading.Thread(target=sample)
            monitor.start()
            start = time.perf_counter()
            try:
                stats = evaluate()
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start
                end, device_end = used_bytes()
            finally:
                done.set()
                monitor.join()
            if errors:
                raise errors[0]
            peak = max(end, max(process for process, _ in samples))
            device_peak = max(device_end, max(total for _, total in samples))
            yield dict(attempt=attempt, seconds=elapsed, baseline_bytes=baseline, start_bytes=samples[0][0],
                       peak_bytes=peak, end_bytes=end, peak_extra_gib=(peak - baseline) / 2**30,
                       device_baseline_bytes=device_baseline, device_peak_bytes=device_peak, device_end_bytes=device_end,
                       memory_samples=len(samples) + 1, metrics=stats)
    finally:
        nvml.nvmlShutdown()
