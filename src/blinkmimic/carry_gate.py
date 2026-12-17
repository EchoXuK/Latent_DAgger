"""Deterministic, chunked clip-start probes for the A/B curriculum."""

import copy
import ctypes as ct
import os
import threading
import time
from collections import defaultdict

import torch

from .box_carry import STAGES
from .carry_camera import CarryCamera
from .carry_task import CarryPhysicalStats, CarryStudentTask
from .env import TrackingSim, make_sim
from .mdp import unflatten_state
from .tri_latent import P2_VARIANT, TriLatentPolicy, command_alignment, init_depth_gate, step_depth_gate


LONG_CLIPS = 32


def stratified_gate_clips(stages, length_order, count):
    """Include all no-box clips, then sample evenly across stages and clip lengths."""
    groups = [[] for _ in STAGES]
    for clip in length_order:
        groups[STAGES.index(stages[clip])].append(clip)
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
                 use_graph=True):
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
        cmd_dim = getattr(getattr(self.motion, "commands", None), "cmd_dim", 7)
        self.commands = torch.zeros(count, cmd_dim, device=self.device)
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
        self.actions = self.commands = None
        self.worlds = self.ends = self.valid = self.tracking_failed = self.physical_failed = None

    def _snapshot(self, source, commands):
        if commands not in self.models:
            self.models[commands] = TriLatentPolicy(self.hist, source.variant, with_commands=commands,
                                                     predict_rel_root=commands and source.predict_rel_root,
                                                     cmd_dim=getattr(source, "cmd_dim", 7) if commands else 7,
                                                     ).to(self.device).eval().requires_grad_(False)
        model = self.models[commands]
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
        physical.stages.copy_(self.task.stages[clips])
        physical.scenes.copy_(motion.scenes[clips])
        physical.ends.copy_(self.ends)
        physical.recovery_complete.copy_(motion.recovery_complete[clips])
        physical.active.copy_(self.valid & deploy)
        physical.failed.zero_()
        physical.completed.zero_()
        physical.lifted.zero_()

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
        if deploy:
            self.alpha.copy_(step_depth_gate(self.alpha, cmd))
            self.commands.copy_(cmd)
            action = policy.forward_deploy(self.history, depth, cmd, self.alpha)
        else:
            priv = policy.privileged(observed, self.goal(env.f, self.goal_frames))
            action = policy(self.history, depth, priv).clamp(-20, 20)
        if alignment:
            _, latent, cosine, action_mse, depth_cosine = command_alignment(
                self.models[True], policy, self.history, depth, cmd, priv, self.scale,
                shared_depth=policy.causal_carry,
            )
            values = torch.stack((latent, cosine, action_mse, depth_cosine, torch.ones_like(latent)), -1)
            self.totals.add_(torch.where(~env.done_eval[:, None], values, 0.).sum(0, dtype=torch.float64))
        self.actions.copy_(action)
        env._obs = None

    def _simulate(self):
        env = self.env
        finite = torch.isfinite(self.actions).all(-1)
        action = torch.where(finite[:, None], self.actions, 0.)
        out = env.step_core(action, score=self._score)
        failure = out["term"] | ~finite
        self.tracking_failed.copy_(torch.where(failure & ~env.done_eval, env.ep_step, self.tracking_failed))
        env.failed_eval.logical_or_(failure & ~env.done_eval)
        env.done_eval.logical_or_(out["done"] | ~finite)
        state = unflatten_state(out["s1"], object_state=True)
        self.physical.add(state, self.camera.contacts(), self.commands, out["f"])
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
        xi = normalize_xi(env.xi)
        depth = policy.encode_depth(self.camera.eval_depth())
        history, alpha = self.history, self.alpha
        alive = torch.ones_like(f, dtype=torch.float32)
        recovery = self.physical.stages == 4
        for _ in range(horizon):
            cmd = motion.commands.sample_cmd(f, train=False)
            alpha = step_depth_gate(alpha, cmd)
            action = policy.command_encoded(history, depth, cmd, alpha).clamp(-20, 20)
            next_state, _ = world.step_carry(state, action, previous, xi, scene)
            depth = world.step_depth(state, next_state, scene, depth)
            f = (f + 1).minimum(self.ends - 1)
            obs = self.mdp.obs(next_state, action, env.xi, f)
            body = obs[:, None, :policy.body_dim]
            history = torch.cat((history[:, 1:], body), dim=1)
            alive = alive * (1 - self.task.failure(next_state, scene, cmd[:, 3:7].argmax(-1), recovery, soft=True))
            state, previous = next_state, action
        return alive

    @torch.inference_mode()
    def run(self, policy, branch, *, student=None, command_scale=None, steps=None, fast_subset=False,
            world=None, horizon=32, normalize_xi=None):
        started = time.perf_counter()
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
            self.scale.copy_(command_scale)
        self.totals.zero_()
        counts = defaultdict(float)
        control_steps = 0
        if steps is None and not fast_subset and not alignment and self.long_chunk is not None:
            if self.long_probe is None:
                self.long_probe = CarryGateProbe(self.robot, self.motion, self.mdp, self.device, self.goal_frames,
                                                 self.hist, chunk_envs=LONG_CLIPS, use_graph=self.use_graph)
                self.long_probe._initialize(policy)
            # Both graphs read the parent's fixed-address model snapshot. Merge
            # raw counts before dividing, including horizon-eligible pairs.
            control_steps = self.long_probe._run_chunks((self.long_chunk,), counts, policy, deploy, False,
                                                        steps, world, horizon, normalize_xi)
            chunks = self.short_chunks
        control_steps += self._run_chunks(chunks, counts, policy, deploy, alignment, steps, world, horizon, normalize_xi)
        result = self._scores(n, counts, deploy, alignment, steps, world)
        result.update(control_steps=control_steps, seconds=time.perf_counter() - started)
        return result

    def _run_chunks(self, chunks, counts, policy, deploy, alignment, steps, world, horizon, normalize_xi):
        control_steps = 0
        predict = lambda: self._predict(policy, deploy=deploy, alignment=alignment)
        mode = deploy, alignment
        for clips, full_steps in chunks:
            self._reset(clips, deploy)
            max_steps = min(steps, full_steps) if steps is not None else full_steps
            if world is not None:
                eligible = self.valid & (self.ends - self.env.f >= horizon)
                imagined = self._imagined_survival(policy, world, horizon, normalize_xi)
            for tick in range(max_steps):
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
                control_steps += 1
                if steps is None and (tick + 1) % 32 == 0:
                    active = ~self.env.done_eval
                    if deploy:
                        active = active | self.physical.active
                    if not bool(active.any()):
                        break
            n50 = self.valid & (self.motion.clip_len[self.motion.clip_id[self.env.f]] > 50)
            stats = [self.env.failed_eval.sum(), n50.sum(), (n50 & (self.tracking_failed > 50)).sum()]
            keys = ["failed", "n50", "survived50"]
            if deploy:
                stats.extend((self.physical.failed.sum(), self.physical.completed.sum()))
                keys.extend(("physical_failed", "physical_completed"))
            if world is not None:
                stats.extend((eligible.sum(), (eligible & (self.physical_failed > horizon)).sum(),
                              torch.where(eligible, imagined, 0.).sum()))
                keys.extend(("paired", "real", "imagined"))
            for key, value in zip(keys, torch.stack(stats).tolist()):
                counts[key] += value
        return control_steps

    def _scores(self, n, counts, deploy, alignment, steps, world):
        result = dict(rollouts=n, success=1. - counts["failed"] / n, survival_50=None, rollouts_50=int(counts["n50"]))
        if counts["n50"]:
            result["survival_50"] = counts["survived50"] / counts["n50"]
        if deploy:
            result["physical_survival"] = 1. - counts["physical_failed"] / n
            if steps is None:
                result["physical_success"] = counts["physical_completed"] / n
        if alignment:
            latent, cosine, mse, depth, samples = self.totals.tolist()
            result["alignment_samples"] = int(samples)
            if samples:
                result.update(latent_loss=latent / samples, cosine=cosine / samples,
                              action_rms=(mse / samples) ** .5, depth_cosine=depth / samples)
        if world is not None:
            count = counts["paired"]
            result.update(paired_rollouts=int(count), real_survival_b=counts["real"] / count if count else None,
                          imag_survival_b=counts["imagined"] / count if count else None)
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
