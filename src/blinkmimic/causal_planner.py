"""Scheme B command generation. Only the command source sees the motion library."""

import torch
from torch.nn import functional as F

from .cmd_gen import CommandMode as Mode, _active_velocity
from .motion import CONTROL_DT
from .table_geom import scene_tables
from .rotations import causal_clip_yaw_mat, mv3, so3_exp, so3_log


def causal_velocity_mode(motion, frame, *, cmd_causal_align=None):
    """Average up to eight trailing transitions, each in its own causal heading."""
    if cmd_causal_align is None:
        cmd_causal_align = bool(getattr(getattr(motion, "commands", None), "cmd_causal_align", False))
    first = motion.clip_start[motion.clip_id[frame]]
    k = (frame[:, None] - torch.arange(8, device=frame.device)).maximum(first[:, None])
    prev = (k - 1).maximum(first[:, None])
    if hasattr(motion, "causal_yaw"):
        # MotionLib precomputes full prefixes. The captured path only gathers headings.
        heading = motion.causal_yaw[k]
        if cmd_causal_align:
            heading_prev = motion.causal_yaw[prev]
    else:
        # Small fixture motions without clip lengths. Clamp each row before reading rotations.
        t = torch.arange(len(motion.root_R), device=frame.device)
        prefix = (first + t[:, None]).minimum(frame)
        headings = causal_clip_yaw_mat(motion.root_R[prefix])
        batch = torch.arange(len(frame), device=frame.device)[:, None]
        heading = headings[k - first[:, None], batch]
        if cmd_causal_align:
            heading_prev = headings[prev - first[:, None], batch]
    delta = motion.root_p[k, :2] - motion.root_p[prev, :2]
    xy = mv3(heading.transpose(-1, -2), F.pad(delta, (0, 1)))[..., :2]
    if cmd_causal_align:
        dH = heading @ heading_prev.transpose(-1, -2)
        wz = torch.atan2(dH[..., 1, 0], dH[..., 0, 0]).unsqueeze(-1)
    else:
        wz = so3_log(motion.root_R[k] @ motion.root_R[prev].transpose(-1, -2))[..., 2:3]
    valid = k > prev
    total = torch.where(valid[..., None], torch.cat((xy, wz), -1), 0.).sum(1)
    count = valid.sum(1, keepdim=True).clamp_min(1)
    if cmd_causal_align:
        # CommandLib includes one zero yaw-rate sample at the clip start.
        yaw_count = (frame - first + 1).clamp_max(8)[:, None]
        count = torch.cat((count, count, yaw_count), -1)
    velocity = total / (count * CONTROL_DT)
    moving = _active_velocity(velocity, xy_min=.015, yaw_min=.02)
    return torch.where(moving, velocity, 0.), motion.commands.mode_id[frame].long()


def replay_quintic_pose(state, age_step=1):
    """Advance one bounded step on the current segment without mutating the snapshot."""
    t = ((state["age"] + age_step) / state["duration"]).clamp(0., 1.)[:, None]
    desired = torch.lerp(state["start"], state["target"], t**3 * (10 + t * (-15 + 6 * t)))
    limit = state.get("limit")
    if limit is None:
        limit = torch.stack([torch.full_like(t[:, 0], v) for v in (.015, .065, .025)], -1)
    return state["pose"] + (desired - state["pose"]).clamp(-limit, limit)


class SchemeBCausalPlanner:
    """Online planner with independent per-world transition clocks and a delayed ROI channel.

    ROI input is a measured height above ground (box center or target support plus
    box half-height). Range and height share visibility, delay and occlusion hold.
    Direct step calls without ranges retain the original ungated ramps and tier.
    """

    def __init__(self, kin, n, device, *, transition_s=1.2, carry_tier_dz=.05, stand_z=.76,
                 noise=False, seed=0, approach_range_m=.85, place_range_m=.90, release_confirm_ticks=4):
        if not 1. <= transition_s <= 1.5:
            raise ValueError("transition_s must be in [1, 1.5]")
        self.release_confirm_ticks = int(release_confirm_ticks)
        if self.release_confirm_ticks < 1:
            raise ValueError("release_confirm_ticks must be at least 1")
        self.kin = kin
        self.chain = kin.body_chain(("left_ankle_roll_link", "right_ankle_roll_link"))
        self.palm_chain = kin.body_chain(("left_palm_link", "right_palm_link"))
        self.approach_range_m = approach_range_m
        self.place_range_m = place_range_m
        # Four radius-5 mm collision spheres on each ankle in g1_29dof.xml.
        self.soles = torch.tensor([[-.05, .025, -.03], [-.05, -.025, -.03],
                                   [.12, .03, -.03], [.12, -.03, -.03]], device=device)
        self.duration = transition_s / CONTROL_DT
        self.stand_z = min(.80, max(.70, stand_z))
        self.tier = carry_tier_dz
        self.noise = noise
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.ids = torch.arange(n, device=device)
        self.delay = torch.randint(3, 6, (n,), device=device, generator=self.rng) if noise else self.ids * 0
        self.ring = torch.full((6, n, 2), torch.nan, device=device)
        self.roi = torch.full((n, 2), torch.nan, device=device)
        self.range_ring = torch.full_like(self.ring, torch.nan)
        self.roi_range = torch.full_like(self.roi, torch.nan)
        self.crouching = torch.zeros(n, dtype=torch.bool, device=device)
        self.tick = 0
        self.mode = torch.full_like(self.ids, -1)
        self.grip = torch.zeros_like(self.ids)
        self.lifting = self.ids < 0
        self.held = self.ids < 0
        self.release = torch.zeros_like(self.ids)
        self.released = self.ids < 0
        self.age = self.ids * 0
        self.pose = torch.zeros(n, 3, device=device)
        self.start = self.target = self.pose
        self.eye = torch.eye(4, device=device)
        self.limit = self.soles.new_tensor([.015, .065, .025])

    def export_state(self):
        keys = "pose start target age mode grip held release lifting released crouching roi roi_range"
        return {**{k: getattr(self, k).clone() for k in keys.split()},
                "duration": torch.full_like(self.pose[:, 0], self.duration)}

    def reset_envs(self, mask):
        """Clear only restarted worlds. The ring clock is shared and never rewound."""
        self.ring.masked_fill_(mask[None, :, None], torch.nan)
        self.roi.masked_fill_(mask[:, None], torch.nan)
        self.range_ring.masked_fill_(mask[None, :, None], torch.nan)
        self.roi_range.masked_fill_(mask[:, None], torch.nan)
        self.crouching.masked_fill_(mask, False)
        self.mode.masked_fill_(mask, -1)
        for value in (self.grip, self.lifting, self.held, self.release, self.released, self.age):
            value.masked_fill_(mask, 0)
        for value in (self.pose, self.start, self.target):
            value.masked_fill_(mask[:, None], 0.)

    def pelvis_height(self, q, R):
        zero = torch.zeros_like(R[:, 0])
        p, rot = self.kin.forward(zero, R, zero, zero, q, torch.zeros_like(q), body_chain=self.chain)[:2]
        low = (rot[:, :, 2] @ self.soles.T).amin(-1) + p[:, :, 2] - .005
        return -low.mean(-1)

    def palm_height_rel(self, q, R):
        """World-Z palm midpoint relative to the pelvis, using only live joint angles and attitude."""
        zero = torch.zeros_like(R[:, 0])
        p = self.kin.forward(zero, R, zero, zero, q, torch.zeros_like(q), body_chain=self.palm_chain)[0]
        return p[:, :, 2].mean(-1)

    def measure(self, heights, visible, ranges=None):
        if self.noise:
            heights = heights + torch.empty_like(heights).uniform_(-.025, .025, generator=self.rng)
        slot = self.tick % 6
        read = (slot - self.delay) % 6
        self.ring[slot] = torch.where(visible, heights, torch.nan)
        delivered = self.ring[read, self.ids]
        if ranges is not None:
            if self.noise:
                ranges = ranges + torch.empty_like(ranges).uniform_(-.025, .025, generator=self.rng)
            self.range_ring[slot] = torch.where(visible, ranges, torch.nan)
            distance = self.range_ring[read, self.ids]
            self.roi_range = torch.where(distance.isfinite(), distance, self.roi_range)
        self.tick += 1
        first = ~self.roi.isfinite() & delivered.isfinite()
        self.roi = torch.where(delivered.isfinite(), delivered, self.roi)
        return first

    def step(self, velocity, mode, q, root_R, heights, visible, both, *, imu_tilt=None, switch=None,
             ranges=None, neither=None):
        if imu_tilt is not None:
            root_R = root_R @ so3_exp(F.pad(imu_tilt, (0, 1)))
        height = self.pelvis_height(q, root_R)
        pitch = torch.atan2(-root_R[:, 2, 0], root_R[:, 2, 2])
        first = self.measure(heights, visible, ranges)
        fresh = self.mode < 0
        change = mode != self.mode
        if switch is not None:
            change |= switch
        approach = mode == Mode.APPROACH_LIFT
        lower = mode == Mode.LOWER_PLACE
        free = mode == Mode.FREE_MOVE
        prev_lifting, prev_released = self.lifting, self.released
        self.grip = torch.where(approach & both, torch.where(change, 1, self.grip + 1), 0)
        lift = (prev_lifting & ~change) | (self.grip >= 2)
        if ranges is not None:
            box, table = self.roi_range.unbind(-1)
            box_near = box.isfinite() & (box <= self.approach_range_m)
            table_near = table.isfinite() & (table <= self.place_range_m)
            near_pre = (approach & ~lift & box_near) | (lower & ~(prev_released & ~change) & table_near)
            previous = self.crouching
            crouching_pre = torch.where(change | lift, near_pre, previous | near_pre)

        # Count consecutive detachments only after observing contact and reaching the support.
        if neither is not None:
            any_hand = ~neither
            self.held = torch.where(lower, torch.where(change, any_hand, self.held | any_hand), False)
            ready_release = lower & self.held & neither
            if ranges is not None:
                ready_release = ready_release & crouching_pre
            self.release = torch.where(ready_release, torch.where(change, 1, self.release + 1), 0)
            released = (prev_released & ~change & lower) | (self.release >= self.release_confirm_ticks)
        else:
            self.held = torch.where(change | ~lower, False, self.held)
            self.release = torch.where(change | ~lower, 0, self.release)
            released = torch.zeros_like(prev_released)
        just_released = released & ~prev_released
        self.lifting, self.released = lift, released

        # A natural transition to free movement keeps the existing stand-up clock.
        switched = switch if switch is not None else (self.ids < 0)
        continuing_standup = prev_released & free & ~switched
        crouch = (approach & ~lift) | (lower & ~released)
        restart = (change & ~continuing_standup) | (lift & ~prev_lifting) | just_released
        if ranges is not None:
            self.crouching = crouching_pre & ~released
            crouch = crouch & self.crouching
            restart = restart | (crouch & ~previous & ~fresh)
        seen = torch.where(lower, first[:, 1], first[:, 0])
        replan = crouch & seen & ~restart
        measured = torch.where(lower, self.roi[:, 1], self.roi[:, 0]).nan_to_num(.40)
        # Hand target is near pelvis height on a low table. Limit deep squats.
        z = (measured + .12).clamp(.42, .70)
        pitch_goal = ((.80 - measured) * 2.2).clamp(.25, 1.5)
        tier = torch.full_like(z, self.tier)
        fallback = carry_dz = tier
        if ranges is not None:
            fallback = self.palm_height_rel(q, root_R).clamp(-.15, .25)
            static_carry = (fresh & (mode == Mode.CARRY_MOVE) & (velocity[:, :2].norm(dim=-1) < .05)
                            & (velocity[:, 2].abs() < .08))
            carry_dz = torch.where(static_carry, fallback, tier)
        standing_up = lower & released
        fallback = torch.where(standing_up & self.roi[:, 1].isfinite(), self.roi[:, 1] - height, fallback)
        dz = torch.where(self.roi[:, 0].isfinite(), self.roi[:, 0] - height, fallback)
        dz = torch.where(free, 0., dz)
        carry_dz = torch.where(approach & ~lift & ~crouch, dz, carry_dz)
        goal_z = torch.where(crouch, z, self.stand_z)
        goal_dz = torch.where(crouch | standing_up, measured - goal_z, carry_dz)
        goal = torch.stack((goal_z, torch.where(crouch, pitch_goal, 0.), torch.where(free, 0., goal_dz)), 1)
        anchor = torch.stack((height, pitch, dz), 1)
        reset = restart | replan
        self.start = torch.where(reset[:, None], torch.where(restart[:, None], anchor, self.pose), self.start)
        self.target = torch.where((reset | continuing_standup)[:, None], goal, self.target)
        self.age = torch.where(reset, 0, self.age + 1)
        bounded = replay_quintic_pose(dict(age=self.age, duration=torch.full_like(height, self.duration),
                                            start=self.start, target=self.target, pose=self.pose, limit=self.limit), 0)
        self.pose = torch.where(fresh[:, None], self.start, bounded)
        self.mode = mode.clone()
        return torch.cat((velocity, self.eye[mode], self.pose), 1)

    def command(self, env, targets, contacts, *, zero=None, loaded=None, switch=None):
        state = env.state()
        scene = env.motion.scene(env.f)
        velocity, mode = causal_velocity_mode(env.motion, env.f)
        if zero is not None:
            velocity = torch.where(zero[:, None], 0., velocity)
            mode = torch.where(zero, torch.where(loaded, int(Mode.CARRY_MOVE), int(Mode.FREE_MOVE)), mode)
        # Simulated front ROI sensor: use current geometry only when the depth camera sees it.
        tables = (env.motion.table_meta[env.motion.clip_id[env.f]] if hasattr(env.motion, "table_meta")
                  else scene_tables(scene))
        top = tables.top[:, 1]
        floor = ~tables.active[:, 1]
        support = torch.where(floor, 0., top) + (state[7][:, 2].abs() * scene[:, 1:4]).sum(-1)
        heights = torch.stack((state[6][:, 2], support), 1)
        box_range = (state[6][:, :2] - state[0][:, :2]).norm(dim=-1)
        table_range = torch.where(floor, 0., (tables.center[:, 1, :2] - state[0][:, :2]).norm(dim=-1))
        ranges = torch.stack((box_range, table_range), 1)
        visible = torch.stack((targets.visible, targets.table_visible | floor), 1) & scene[:, :1].bool()
        tilt = env.layout.get(env.xi, "imu_tilt") if "imu_tilt" in env.layout.slices else None
        return self.step(velocity, mode, state[4], state[1], heights, visible, contacts[:, 2:].all(-1),
                         imu_tilt=tilt, switch=switch, ranges=ranges, neither=~contacts[:, 2:].any(-1))
