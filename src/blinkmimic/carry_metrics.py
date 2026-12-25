"""Stage metrics shared by the checkpoint evaluators."""

import torch

from .box_carry import STAGES, ZERO_STAND_STAGE
from .mdp import MAX_STEP_REWARD


class CarryStageStats:
    errors = {
        "position_m": "e_box_pos",
        "orientation_rad": "e_box_ori",
        "linear_velocity_m_s": "e_box_linvel",
        "angular_velocity_rad_s": "e_box_angvel",
    }

    def __init__(self, motion, num_envs, device, action_metrics=False):
        self.motion = motion
        self.totals = torch.zeros((num_envs, 3 + len(self.errors)), device=device)
        self.failed = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.depth_swap = None
        self.commands = torch.zeros(num_envs, 2, device=device, dtype=torch.long) if action_metrics else None

    def add_commands(self, worlds, raw, alive):
        if self.commands is not None:
            self.commands[worlds, 0] += ((raw.abs() > 20) & alive[:, None]).sum(-1)
            self.commands[worlds, 1] += alive.long() * raw.shape[-1]

    def add(self, out, alive):
        self.failed |= alive & out["term"]
        terms = out["terms"]
        body_reward = out["r"] - terms["box_track"]
        joints = self.motion.q[out["f"] + 1]
        joint_error = (out["s1"][:, 13:13 + joints.shape[-1]] - joints).square().mean(-1)
        step = torch.stack((body_reward, alive.float(), joint_error, *(terms[key] for key in self.errors.values())), -1)
        self.totals += torch.where(alive.unsqueeze(-1), step, 0.0)

    def add_depth_swap(self, worlds, squared_error, valid):
        if self.depth_swap is None:
            self.depth_swap = torch.zeros_like(self.totals[:, :2])
        self.depth_swap[worlds, 0] += torch.where(valid, squared_error, 0.)
        self.depth_swap[worlds, 1] += valid.float()

    def summary(self, worlds=slice(None), *, clip_ids=None, steps=None):
        motion = self.motion
        stages = motion.stages if clip_ids is None else [motion.stages[i] for i in clip_ids.tolist()]
        clip_steps = motion.clip_len - 1 if clip_ids is None else motion.clip_len[clip_ids] - 1
        if steps is not None:
            clip_steps = clip_steps.clamp_max(steps)
        clip_count = len(stages)
        totals = self.totals[worlds].view(-1, clip_count, self.totals.shape[-1])
        failed = self.failed[worlds].view(-1, clip_count)
        body_return = totals[..., 0] / (clip_steps * MAX_STEP_REWARD)
        results = {}
        for stage in getattr(motion, "stage_names", STAGES):
            clips = [i for i, label in enumerate(stages) if label == stage]
            if not clips:
                continue
            n_rollouts = failed.shape[0] * len(clips)
            n_failed = int(failed[:, clips].sum().item())
            row = {
                "clips": len(clips), "n_rollouts": n_rollouts, "n_failed": n_failed,
                "success_rate": (n_rollouts - n_failed) / n_rollouts,
                "body_norm_return": body_return[:, clips].mean().item(),
            }
            observed_steps, joint_error, *squared_errors = totals[:, clips, 1:].sum((0, 1)).tolist()
            row["joint_rmse_rad"] = (joint_error / max(1, observed_steps)) ** .5
            if self.depth_swap is not None:
                swap = self.depth_swap[worlds].view(-1, clip_count, 2)
                error, count = swap[:, clips].sum((0, 1)).tolist()
                row["depth_swap_samples"] = int(count)
                row["depth_swap_action_rms"] = (error / count) ** .5 if count else None
            box_clips = clips if stage in STAGES[:3] else []
            if stage == ZERO_STAND_STAGE:
                # A subset can reorder clips. Exclude empty-hand frames from both sums and denominator.
                indices = clips if clip_ids is None else clip_ids[clips]
                present = (motion.scenes[indices, 0] > .5).tolist()
                box_clips = [i for i, has_box in zip(clips, present) if has_box]
                observed_steps, _, *squared_errors = totals[:, box_clips, 1:].sum((0, 1)).tolist()
            if box_clips:
                row["box_steps"] = int(observed_steps)
                row["box_rmse"] = {name: (error / max(1, observed_steps)) ** 0.5 for name, error in zip(self.errors, squared_errors)}
            results[stage] = row
        return results
