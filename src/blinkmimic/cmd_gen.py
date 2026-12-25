"""Control commands from expert carry clips or a two-button operator interface."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np
import torch

from .rotations import causal_clip_yaw_mat, continuous_clip_yaw_mat, yaw_mat

if TYPE_CHECKING:
    from .motion import MotionLib


class CommandMode(IntEnum):
    FREE_MOVE = 0
    APPROACH_LIFT = 1
    CARRY_MOVE = 2
    LOWER_PLACE = 3


def reference_modes(row, data, num_frames: int) -> np.ndarray:
    """Label one 50 Hz clip using its manifest and NPZ source-frame index."""
    stage = row["stage"]
    if stage == "05_zero_stand":
        flag = (row.get("has_box") or "").strip().lower()
        has_box = flag in ("true", "1", "yes") if flag else "object_pos_w" in data
        return np.full(num_frames, CommandMode.CARRY_MOVE if has_box else CommandMode.FREE_MOVE, dtype=np.uint8)
    if stage in ("04_locomotion", "05_stand_up"):
        return np.full(num_frames, CommandMode.FREE_MOVE, dtype=np.uint8)
    if stage == "02_carry_move":
        return np.full(num_frames, CommandMode.CARRY_MOVE, dtype=np.uint8)
    if stage == "01_approach_lift":
        initial, complete = CommandMode.APPROACH_LIFT, CommandMode.CARRY_MOVE
        boundary_key = "stable_window_start"
    elif stage == "03_lower_place":
        initial, complete = CommandMode.LOWER_PLACE, CommandMode.FREE_MOVE
        if (row.get("recovery_complete") or "").strip().lower() != "true":
            return np.full(num_frames, initial, dtype=np.uint8)
        boundary_key = "recovery_stable_window_start"
        if (row.get("recovery_stable_window_start_exact") or "").strip():
            boundary_key = "recovery_stable_window_start_exact"
    else:
        raise ValueError(f"{row['clip_npz']}: unsupported command stage {stage!r}")

    source_frames = data.get("source_frame_index")
    if (source_frames is None or source_frames.shape != (num_frames,)
            or source_frames.dtype.kind not in "fiu" or not np.isfinite(source_frames).all()
            or np.any(source_frames[1:] <= source_frames[:-1])):
        raise ValueError(f"{row['clip_npz']}: expected {num_frames} increasing finite values in source_frame_index")
    try:
        boundary = float(row.get(boundary_key) or "nan")
    except ValueError as exc:
        raise ValueError(f"{row['clip_npz']}: invalid {boundary_key}={row[boundary_key]!r}") from exc
    # Source-frame timestamps can differ by roundoff when a boundary lands on a sample.
    tolerance = 1e-8
    if not source_frames[0] - tolerance <= boundary <= source_frames[-1] + tolerance:
        raise ValueError(f"{row['clip_npz']}: missing or out-of-range {boundary_key}={row.get(boundary_key)!r}")
    transition = np.searchsorted(source_frames, boundary - tolerance, side="left")
    modes = np.full(num_frames, initial, dtype=np.uint8)
    modes[transition:] = complete
    return modes


def _active_velocity(velocity: torch.Tensor, *, xy_min: float = 0.05, yaw_min: float = 0.08) -> torch.Tensor:
    xy, yaw = velocity.split((2, 1), dim=-1)
    moving = torch.linalg.vector_norm(xy, dim=-1, keepdim=True) >= xy_min
    return torch.cat((moving.expand_as(xy), yaw.abs() >= yaw_min), dim=-1)


def _extract_continuous(cmd: torch.Tensor) -> torch.Tensor:
    if cmd.shape[-1] == 10:
        return torch.cat((cmd[..., :3], cmd[..., 7:10]), dim=-1)
    return cmd[..., :3]


def mirror_cmd(command: torch.Tensor) -> torch.Tensor:
    """Reflect lateral speed and yaw rate about the robot's sagittal plane."""
    return torch.cat((command[..., :1], -command[..., 1:3], command[..., 3:]), dim=-1)


@dataclass
class CommandState:
    last_frame: torch.Tensor
    window: torch.Tensor
    use_hold: torch.Tensor
    use_quantization: torch.Tensor
    hold_left: torch.Tensor
    held_velocity: torch.Tensor

    def replay_parameters(self):
        return torch.stack((self.window, self.use_hold, self.use_quantization, self.hold_left), -1).short()

    @classmethod
    def from_replay(cls, frame, cmd, parameters):
        window, hold, quantize, left = parameters.unbind(-1)
        return cls(frame.clone(), window.long(), hold.bool(), quantize.bool(), left.long(),
                   _extract_continuous(cmd).clone())


class CommandLib:
    """Reference commands on the same device and global frame axis as the motion library."""

    @torch.no_grad()
    def __init__(self, motion: MotionLib, mode_ids: torch.Tensor, *, cmd_dim: int = 7,
                 safe_yaw_cmd: bool = False, causal_yaw_cmd: bool = False, causal_velocity=False, separate_augmentation=False):
        if cmd_dim not in (7, 10):
            raise ValueError(f"Unsupported cmd_dim={cmd_dim}; expected 7 or 10")
        self.causal_velocity = causal_velocity
        self.separate_augmentation = separate_augmentation or causal_velocity
        self.cmd_dim = cmd_dim
        self.extended = cmd_dim == 10
        self._clip_id = motion.clip_id
        self._clip_start = motion.clip_start
        self._clip_end = motion.clip_end
        self.device = motion.root_R.device
        if mode_ids.shape != (motion.num_frames,):
            raise ValueError("Expected one command mode per reference frame")
        self.mode_id = mode_ids.to(device=self.device, dtype=torch.uint8)
        self._onehot = torch.eye(len(CommandMode), dtype=torch.float32, device=self.device)
        frames = torch.arange(motion.num_frames, device=self.device)
        if self.extended:
            self._noise_std = torch.tensor([0.015, 0.015, 0.025, 0.012, 0.020, 0.012],
                                           dtype=torch.float32, device=self.device)
            self._quant_step = torch.tensor([0.05, 0.05, 0.08, 0.04, 0.05, 0.04],
                                            dtype=torch.float32, device=self.device)
            self._xy_deadzone, self._yaw_deadzone = 0.015, 0.02
            self._eval_window = 8
            self._win_range = (5, 13)
            self._hold_prob, self._quant_prob = 0.25, 0.10
            self._long_hold, self._short_hold = (5, 16), (5, 12)
        else:
            self._noise_std = torch.tensor([0.03, 0.03, 0.05], dtype=torch.float32, device=self.device)
            self._quant_step = torch.tensor([0.10, 0.10, 0.15], dtype=torch.float32, device=self.device)
            self._xy_deadzone, self._yaw_deadzone = 0.05, 0.08
            self._eval_window = 30
            self._win_range = (25, 41)
            self._hold_prob, self._quant_prob = 0.60, 0.20
            self._long_hold, self._short_hold = (15, 76), (15, 36)

        if causal_yaw_cmd:
            if not hasattr(motion, "causal_yaw"):
                clips = motion.root_R.split(motion.clip_len.tolist())
                motion.causal_yaw = torch.cat([causal_clip_yaw_mat(clip) for clip in clips])
            self.causal_yaw = motion.causal_yaw
            heading = self.causal_yaw[:, :2, :2]
        elif safe_yaw_cmd:
            clips = motion.root_R.split(motion.clip_len.tolist())
            heading = torch.cat([continuous_clip_yaw_mat(clip) for clip in clips])[:, :2, :2]
        else:
            heading = yaw_mat(motion.root_R)[..., :2, :2]
        local_xy = (heading * motion.root_v[:, :2, None]).sum(dim=-2)
        local_velocity = torch.cat((local_xy, motion.root_w[:, 2:3]), dim=-1).cpu()
        self._has_box = None
        if self.extended:
            if hasattr(motion, "root_p"):
                root_z = motion.root_p[:, 2:3]
            else:
                root_z = torch.full((motion.num_frames, 1), 0.78, device=self.device)
            torso_pitch = torch.atan2(-motion.root_R[:, 2, 0], motion.root_R[:, 2, 2]).unsqueeze(-1)
            if getattr(motion, "object_state", False):
                present = motion.scene(frames)[:, :1]
                self._has_box = present[:, 0].bool()
                box_z_rel = present * (motion.box_pos[:, 2:3] - root_z)
            else:
                box_z_rel = getattr(motion, "box_z_rel", torch.zeros_like(root_z))
            continuous = torch.cat((local_velocity, root_z.cpu(), torso_pitch.cpu(), box_z_rel.cpu()), dim=-1)
        else:
            continuous = local_velocity
        if causal_velocity:
            from .rotations import so3_log
            from .motion import CONTROL_DT
            prev = (frames-1).maximum(self._clip_start[self._clip_id])
            xy = (heading * (motion.root_p[:, :2]-motion.root_p[prev, :2])[:, :, None]).sum(-2)
            wz = so3_log(motion.root_R @ motion.root_R[prev].transpose(-1, -2))[:, 2:3]
            raw = torch.cat((xy, wz), -1) / CONTROL_DT
            # Pad clips along the batch axis. Reset filter history at each clip start.
            lengths = motion.clip_len.tolist()
            continuous[:, :3] = raw.cpu()
            seq = torch.nn.utils.rnn.pad_sequence(continuous.split(lengths)).numpy()
            # Seed velocity from the first interval. Pose starts at frame zero, even for singletons.
            if len(seq) > 1:
                seq[0, :, :3] = seq[1, :, :3]  # singleton clips have zero padding
            for i in range(1, len(seq)):
                seq[i] = .4*seq[i] + .6*seq[i-1]
            continuous = torch.from_numpy(np.concatenate([seq[:n, i] for i, n in enumerate(lengths)]))
            if hasattr(motion, "is_recovery_stage"):
                zero = (motion.clip_stage == 4) & ~motion.is_recovery_stage
                continuous[zero[self._clip_id].cpu(), :3] = 0.
            self.causal = continuous.to(self.device)
        self.cont_dim = continuous.shape[-1]
        # Reset the sum at each clip. Each zero prefix adds one slot to later clips.
        prefixes = [
            torch.cat((clip.new_zeros((1, self.cont_dim)), clip.cumsum(dim=0, dtype=torch.float64).float()))
            for clip in continuous.split(motion.clip_len.tolist())
        ]
        self._continuous_prefix = torch.cat(prefixes).to(self.device)
        self._velocity_prefix = self._continuous_prefix[:, :3]
        changed = self.mode_id[1:] != self.mode_id[:-1]
        self._mode_starts = torch.cat((frames[:1], frames[1:][changed]))
        self.smooth_continuous = self.lookahead_continuous(frames, self._eval_window)
        self.smooth_vel = self.smooth_continuous[:, :3]

    def lookahead_continuous(self, f: torch.Tensor, window: int | torch.Tensor) -> torch.Tensor:
        """Mean continuous reference channels over [f, f + window) within the clip."""
        if self.causal_velocity:
            return self.causal[f]
        clip = self._clip_id[f]
        stop = torch.minimum(f + window, self._clip_end[clip] + 1)
        total = self._continuous_prefix[stop + clip] - self._continuous_prefix[f + clip]
        return total / (stop - f).unsqueeze(-1)

    def lookahead_velocity(self, f: torch.Tensor, window: int | torch.Tensor) -> torch.Tensor:
        """Mean instantaneous heading-frame velocity over [f, f + window) within the clip."""
        return self.lookahead_continuous(f, window)[:, :3]

    def new_state(self, batch_size: int) -> CommandState:
        """Allocate independent, fixed-size augmentation state for a batch of rollouts."""
        return CommandState(
            last_frame=torch.full((batch_size,), -1, dtype=torch.long, device=self.device),
            window=torch.full((batch_size,), self._eval_window, dtype=torch.long, device=self.device),
            use_hold=torch.zeros(batch_size, dtype=torch.bool, device=self.device),
            use_quantization=torch.zeros(batch_size, dtype=torch.bool, device=self.device),
            hold_left=torch.zeros(batch_size, dtype=torch.long, device=self.device),
            held_velocity=torch.zeros(batch_size, self.cont_dim, dtype=torch.float32, device=self.device),
        )

    def _apply_deadzone_and_mask(self, f: torch.Tensor, cont: torch.Tensor, active_ref: torch.Tensor) -> torch.Tensor:
        active = _active_velocity(active_ref[:, :3], xy_min=self._xy_deadzone, yaw_min=self._yaw_deadzone)
        vel = torch.where(active, cont[:, :3], 0.0)
        if not self.extended:
            return vel
        posture = cont[:, 3:]
        if self._has_box is not None:
            has_box = self._has_box[f]
            posture = torch.cat((posture[:, :2], torch.where(has_box[:, None], posture[:, 2:], 0.0)), dim=-1)
        return torch.cat((vel, posture), dim=-1)

    @torch.no_grad()
    def sample_cmd(
        self, f: torch.Tensor, state: CommandState | None = None, *, train: bool = True,
        reset_mask: torch.Tensor | None = None, eval_hold: bool = False,
    ) -> torch.Tensor:
        """Return (B, cmd_dim) commands for valid global frames f, a (B,) long tensor."""
        if train:
            if state is None or state.last_frame.shape != f.shape:
                raise ValueError("Training commands require a state from new_state(len(f))")
            if self.separate_augmentation:
                raw = self.smooth_continuous[f]
                cont = self._apply_deadzone_and_mask(f, raw, raw)
                state.last_frame.copy_(f)
            else:
                cont = self._training_velocity(f, state, reset_mask)
        else:
            velocity_frame = post_frame = f
            if eval_hold:
                mode_start = self._mode_starts[torch.searchsorted(self._mode_starts, f, right=True) - 1]
                start = torch.maximum(self._clip_start[self._clip_id[f]], mode_start)
                velocity_frame = start + ((f - start) // 40) * 40
                post_frame = start + ((f - start) // 10) * 10
            raw = self.smooth_continuous[velocity_frame]
            if self.extended and eval_hold:
                raw = torch.cat((raw[:, :3], self.smooth_continuous[post_frame, 3:]), dim=-1)
            cont = self._apply_deadzone_and_mask(f, raw, raw)
        mode = self._onehot[self.mode_id[f].long()]
        if self.extended:
            return torch.cat((cont[:, :3], mode, cont[:, 3:]), dim=-1)
        return torch.cat((cont, mode), dim=-1)

    def _training_velocity(self, f, state, reset_mask):
        clip = self._clip_id[f]
        end = self._clip_end[clip]
        previous = state.last_frame
        reset = (previous < self._clip_start[clip]) | (previous > end) | (f != torch.minimum(previous + 1, end))
        if reset_mask is not None:
            reset = reset | reset_mask

        # Fixed-shape draws and masked writes let each world restart inside a CUDA Graph.
        shape = f.shape
        state.window.copy_(torch.where(reset, torch.randint(*self._win_range, shape, device=self.device), state.window))
        state.use_hold.copy_(torch.where(reset, torch.rand(shape, device=self.device) < self._hold_prob, state.use_hold))
        state.use_quantization.copy_(torch.where(
            reset, torch.rand(shape, device=self.device) < self._quant_prob, state.use_quantization,
        ))
        base = self.lookahead_continuous(f, state.window)
        noisy = base + torch.randn_like(base) * self._noise_std
        cont = self._apply_deadzone_and_mask(f, noisy, base)
        quantized = (cont / self._quant_step).round() * self._quant_step
        if self.extended and self._has_box is not None:
            quantized = torch.cat((quantized[:, :5], torch.where(self._has_box[f][:, None], quantized[:, 5:], 0.0)), dim=-1)
        cont = torch.where(state.use_quantization[:, None], quantized, cont)

        current_mode = self.mode_id[f]
        mode_changed = self.mode_id[previous.clamp_min(0)] != current_mode
        refresh = reset | (state.use_hold & (mode_changed | (state.hold_left == 0)))
        state.held_velocity.copy_(torch.where(refresh[:, None], cont, state.held_velocity))
        precision_mode = (current_mode == int(CommandMode.APPROACH_LIFT)) | (current_mode == int(CommandMode.LOWER_PLACE))
        long_hold = torch.randint(*self._long_hold, shape, device=self.device)
        short_hold = torch.randint(*self._short_hold, shape, device=self.device)
        hold_ticks = torch.where(precision_mode, short_hold, long_hold)
        remaining = torch.where(refresh, hold_ticks, state.hold_left)
        state.hold_left.copy_(torch.where(state.use_hold, remaining - 1, 0))
        state.last_frame.copy_(f)
        return torch.where(state.use_hold[:, None], state.held_velocity, cont)


class CommandFSM:
    """A two-button state machine driven by contact and posture cues at 50 Hz."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.mode = CommandMode.FREE_MOVE
        self._lift_pressed = False
        self._place_pressed = False
        self._stable_frames = 0

    @torch.no_grad()
    def step(
        self, velocity: torch.Tensor, *, btn_lift: bool, btn_place: bool,
        lift_ready: bool, hands_released: bool, upright_ready: bool, box_dropped: bool = False,
        posture: torch.Tensor | tuple[float, float, float] | None = None,
    ) -> torch.Tensor:
        """Use the place button to cancel an approach and a confirmed drop to exit carry."""
        velocity = torch.as_tensor(velocity, dtype=torch.float32)
        if velocity.shape != (3,):
            raise ValueError("Expected velocity [vx, vy, yaw_rate]")
        lift_edge = btn_lift and not self._lift_pressed
        place_edge = btn_place and not self._place_pressed
        self._lift_pressed, self._place_pressed = btn_lift, btn_place

        previous = self.mode
        if previous == CommandMode.FREE_MOVE and lift_edge:
            self.mode = CommandMode.APPROACH_LIFT
        elif previous == CommandMode.APPROACH_LIFT:
            self._stable_frames = self._stable_frames + 1 if lift_ready else 0
            if place_edge:
                self.mode = CommandMode.FREE_MOVE
            elif self._stable_frames >= 30:
                self.mode = CommandMode.CARRY_MOVE
        elif previous == CommandMode.CARRY_MOVE:
            if box_dropped:
                self.mode = CommandMode.FREE_MOVE
            elif place_edge:
                self.mode = CommandMode.LOWER_PLACE
        elif previous == CommandMode.LOWER_PLACE:
            recovered = hands_released and upright_ready
            self._stable_frames = self._stable_frames + 1 if recovered else 0
            if self._stable_frames >= 25:
                self.mode = CommandMode.FREE_MOVE
        if self.mode != previous:
            self._stable_frames = 0

        extended = posture is not None
        xy_min, yaw_min = (0.015, 0.02) if extended else (0.05, 0.08)
        command = velocity.new_zeros((10 if extended else 3 + len(CommandMode),))
        command[:3] = torch.where(_active_velocity(velocity, xy_min=xy_min, yaw_min=yaw_min), velocity, 0.0)
        command[3 + self.mode] = 1.0
        if extended:
            p = torch.as_tensor(posture, dtype=torch.float32, device=command.device)
            if p.shape != (3,):
                raise ValueError("Expected posture [root_z_cmd, torso_pitch_cmd, box_z_rel_cmd]")
            command[7:10] = p
        return command
