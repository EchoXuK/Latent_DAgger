"""Fixed-size GPU replay buffer of simulator transitions, laid out as (time, env)."""

from __future__ import annotations

import torch

from .mdp import state_dim
from .tri_latent import BODY, CAUSAL_VARIANTS, DIRECT_VARIANTS, GEOMETRY_VARIANTS


def fields(num_j: int, xi_dim: int, obs_dim: int | None = None, obs_state_dim: int | None = None,
           object_state: bool = False) -> dict:
    out = {
        "s": (state_dim(num_j, object_state), torch.float32),
        "s1": (state_dim(num_j, object_state), torch.float32),
        "a": (num_j, torch.float32),
        "a_prev": (num_j, torch.float32),
        "xi": (xi_dim, torch.float32),
        "r": ((), torch.float32),
        "f": ((), torch.long),
        "ep_step": ((), torch.int32),
        "done": ((), torch.bool),
        "cut": ((), torch.bool),
    }
    if obs_dim is not None:  # stateful sensing: the observation as seen and the sensing state after it
        out["o"] = (obs_dim, torch.float32)
        out["obs_state"] = (obs_state_dim, torch.float32)
    return out


class ReplayBuffer:
    def __init__(self, T: int, N: int, device: str, num_j: int, xi_dim: int, obs_dim: int | None = None,
                 obs_state_dim: int | None = None, object_state: bool = False, tri_latent: bool = False,
                 tri_variant: str = "original", mirror_depth: bool = False, with_commands: bool = False,
                 with_student: bool = False, cmd_dim: int = 7, store_policy_depth: bool = False,
                 store_stop_state: bool = False, store_ramp_state: bool = False, sensor_fields=None, image_labels=False, store_depth_age=False,
                 causal_heading=False, aligned_ramp=False, store_vel_state: bool = False,
                 stratified_starts: bool = False, v4_depth_encoder: bool = False):
        self.T, self.N, self.device = T, N, device
        self.fields = fields(num_j, xi_dim, obs_dim, obs_state_dim, object_state)
        self.object_state = object_state
        self.tri_latent = tri_latent
        self.direct_body = tri_variant in DIRECT_VARIANTS
        self.causal_carry = tri_variant in CAUSAL_VARIANTS
        self.mirror_depth = mirror_depth
        self.with_commands = with_commands
        self.with_depth_targets = with_commands or tri_variant in GEOMETRY_VARIANTS or v4_depth_encoder
        self.with_student = with_student
        if stratified_starts:
            self.fields.update(stage_id=((), torch.uint8), is_transition=((), torch.bool))
            self._start_s34_cdf = torch.empty(T * N, dtype=torch.int32, device=device)
            self._start_tr_cdf = torch.empty_like(self._start_s34_cdf)
            self._start_s34_count = self._start_s34_cdf[-1]
            self._start_tr_count = self._start_tr_cdf[-1]
            self._start_rows = torch.arange(T, device=device)
        if with_student:
            if not with_commands:
                raise ValueError("A/B replay requires command observations")
            self.fields.update(is_student=((), torch.bool), cmd_state=(4, torch.int16), track_term=((), torch.bool))
            self._cmd_cumulative = torch.empty(T * N, dtype=torch.int32, device=device)
            self._cmd_count = self._cmd_cumulative[-1]
            self._cmd_rows = torch.arange(T, device=device)
        if tri_latent:
            self.fields.update({k: ((1, 18, 32), torch.float16) for k in ("depth", "depth1", "clean1")})
            if store_policy_depth:
                if store_depth_age or image_labels:
                    self.fields["policy_depth_age"] = ((), torch.long)
                if image_labels:
                    self.fields.update(s_img=self.fields["s"], approach_img=((), torch.bool), visible_img=((), torch.bool),
                                       mirror_visible_img=((), torch.bool))
                self.fields["policy_depth"] = self.fields["depth"]
                if mirror_depth:
                    self.fields["policy_mirror_depth"] = self.fields["depth"]
            self.fields.update(contact=(4, torch.bool), term=((), torch.bool))
            if self.direct_body:
                self.fields["relative"] = (6, torch.float32)
                if not self.causal_carry:
                    self.fields["relative1"] = (6, torch.float32)
                if mirror_depth:
                    self.fields.update({k: ((1, 18, 32), torch.float16) for k in ("mirror_depth", "mirror_depth1")})
            else:
                self.fields.update(measured=(99, torch.float32), eligible=((), torch.bool))
            if tri_variant == "expanded":
                self.fields["measured1"] = (99, torch.float32)
        if with_commands:
            if not tri_latent or not self.direct_body:
                raise ValueError("Command replay requires a direct-body carry policy")
            self.fields.update(cmd=(cmd_dim, torch.float32), body=(BODY, torch.float32),
                               contact0=(4, torch.bool), visible=((), torch.bool), in_teacher_domain=((), torch.bool))
            self._teacher_domain = torch.ones(N, dtype=torch.bool, device=device)
            if self.causal_carry and mirror_depth:
                self.fields["mirror_visible"] = ((), torch.bool)
        if self.with_depth_targets:
            self.fields.update(visible1=((), torch.bool), foreground1=((1, 18, 32), torch.uint8),
                               ankle_height1=((), torch.float32), table_visible1=((), torch.bool))
        online = {}
        if store_stop_state:
            online.update(stop_active=((), torch.bool), stop_mode=((), torch.uint8),
                          stop_cmd=(3, torch.float32), stop_remaining=((), torch.int16))
        if store_vel_state:
            online.update(vel_active=((), torch.bool), vel_mode=((), torch.uint8), vel_cmd=(3, torch.float32),
                          vel_pose=(3, torch.float32), vel_remaining=((), torch.int16))
        if store_ramp_state:
            online.update(ramp_active=((), torch.bool), ramp_target=(3, torch.float32))
            for k in ("pose", "start", "roi", "roi_range"):
                online["ramp_" + k] = (2 if k.startswith("roi") else 3, torch.float32)
            for k in ("mode", "age", "grip", "release"):
                online["ramp_" + k] = ((), torch.long)
            for k in ("held", "lifting", "released", "crouching"):
                online["ramp_" + k] = ((), torch.bool)
            online["ramp_duration"] = ((), torch.float32)
        self.aligned_ramp = aligned_ramp
        if causal_heading:
            online["yaw_u"] = (2, torch.float32)
        online.update(sensor_fields or {})
        self.online_fields = tuple(online)
        self.fields.update(online)
        self.data = {}
        for k, (shape, dt) in self.fields.items():
            shp = (T, N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[k] = torch.zeros(shp, dtype=dt, device=device)
        self.ptr, self.size = 0, 0
        # --cuda_graph: a device copy of ``ptr``, so that sampling captured in a CUDA graph follows the write head
        self.ptr_t = None
        # --graph_early: a device copy of ``size`` too; sampling bounds follow it (uniform draws scaled by the fill level
        # instead of randint with a host bound), so the captured updates stay valid while the buffer fills
        self.size_t = None

    def use_device_ptr(self, device_size: bool = False):
        self.ptr_t = torch.full((), self.ptr, dtype=torch.long, device=self.device)
        if device_size:
            self.size_t = torch.full((), self.size, dtype=torch.long, device=self.device)

    def _randint(self, n, B: int) -> torch.Tensor:
        """Uniform integers in [0, n) with n a host int, or (--graph_early) a device tensor."""
        if self.size_t is None:
            return torch.randint(0, n, (B,), device=self.device)
        return torch.minimum((torch.rand(B, device=self.device) * n).long(), n - 1)

    def _with_domain_latch(self, tr):
        if self.with_commands and "in_teacher_domain" not in tr:
            domain = ~tr["is_student"].bool() if self.with_student else self._teacher_domain
            return dict(tr, in_teacher_domain=domain)
        return tr

    def add(self, tr: dict):
        tr = self._with_domain_latch(tr)
        for k in self.fields:
            self.data[k][self.ptr] = tr[k]
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)
        if self.ptr_t is not None:
            self.ptr_t.fill_(self.ptr)
        if self.size_t is not None:
            self.size_t.fill_(self.size)

    def add_device(self, tr: dict):
        """add() at the device-side write head (train.py --collect_graph: capturable). Advances ptr_t / size_t on the
        device; the host-side ptr / size are advanced by advance_host() after each replay."""
        tr = self._with_domain_latch(tr)
        row = self.ptr_t.view(1)
        for k in self.fields:
            self.data[k].index_copy_(0, row, tr[k].unsqueeze(0).to(self.data[k].dtype))  # add() casts the same way
        self.ptr_t.copy_((self.ptr_t + 1) % self.T)
        self.size_t.copy_(torch.clamp(self.size_t + 1, max=self.T))

    def advance_host(self):
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time index (0 = oldest) to the storage row."""
        ptr = self.ptr_t if self.ptr_t is not None else self.ptr
        size = self.size_t if self.size_t is not None else self.size
        return (ptr - size + age) % self.T

    def window_indices(self, B: int, k: int, hist: int):
        size = self.size_t if self.size_t is not None else self.size
        # At ring wrap, earlier starts could require observations that have already been overwritten.
        first = (size == self.T) * (hist - 1) if hist else 0
        t0 = first + self._randint(size - k + 1 - first, B)
        env = torch.randint(0, self.N, (B,), device=self.device)
        return t0, env

    def sample_windows(self, B: int, k: int, hist: int = 0, include_indices: bool = False):
        """k-step windows and their pre-cut validity mask."""
        t0, env = self.window_indices(B, k, hist)
        return self.windows_at(t0, env, k, hist, include_indices)

    def windows_at(self, t0, env, k, hist=0, include_indices=False, wrist_only=False, natural_count=None):
        B = len(t0)
        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        e = env.unsqueeze(-1).expand_as(rows)
        keys = ("s", "s1", "a", "a_prev", "xi", "cut")
        if self.object_state:
            keys += ("f",)
        if self.tri_latent:
            keys += ("contact",) if wrist_only else ("term", "contact")
            if "relative1" in self.fields and not wrist_only:
                keys += ("relative1",)
            if self.with_student and not wrist_only:
                keys += ("is_student", "track_term", "in_teacher_domain")
        out = {key: self.data[key][rows, e] for key in keys}
        if self.tri_latent:
            rows0 = rows[:, 0]
            if not (wrist_only and self.causal_carry):
                out["depth0"] = self.data["depth"][rows0, env]
                if self.direct_body and not self.causal_carry:
                    out["relative0"] = self.data["relative"][rows0, env]
                if self.mirror_depth:
                    out["depth0"][1::2] = self.data["mirror_depth"][rows0[1::2], env[1::2]]
            if not wrist_only:
                if self.with_depth_targets:
                    # Take the natural first transition of each selected window before mirrored depth is substituted.
                    n = min(512, natural_count) if natural_count is not None else 512
                    sample_rows, sample_env = rows0[:n], env[:n]
                    out["recon_depth"] = self.data["depth1"][sample_rows, sample_env]
                    for key in ("visible1", "foreground1", "ankle_height1", "table_visible1"):
                        out[key] = self.data[key][sample_rows, sample_env]
                else:
                    sample_rows, sample_env = rows.flatten()[:512], e.reshape(-1)[:512]
                out["clean1"] = self.data["clean1"][sample_rows, sample_env]
                out["depth1"] = self.data["depth1"][rows, e]
                if self.mirror_depth:
                    if not self.with_depth_targets:
                        out["recon_depth"] = out["depth1"].flatten(0, 1)[:512].clone()
                    out["depth1"][1::2] = self.data["mirror_depth1"][rows[1::2], e[1::2]]
        if hist:
            hrows = self._history_rows(t0, env, hist)
            out["measured_history"] = self.data["measured"][hrows, env[:, None]]
            out["measured1"] = self.data["measured1"][rows, e]
        # transition j is valid if the state stayed continuous (no episode end, no push) after 0..j-1
        d = out["cut"].float()
        mask = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1)
        if "force_active" in self.data:
            # Forces act during this transition. A post-step cut alone only masks later steps.
            mask = mask * ~self.data["force_active"][rows, e]
        if include_indices:
            out["age"], out["env"] = t0, env
        out["mask"] = mask
        return out

    def prepare_command_sampling(self, hist):
        """Refresh the fixed-address CDF once after the last write of a collection."""
        size = self.size_t if self.size_t is not None else self.size
        ages = (self._cmd_rows - self._row(0)) % self.T
        first = (size == self.T) * (hist - 1)
        domain = self.data["in_cmd_domain"] if "in_cmd_domain" in self.data else self.data["in_teacher_domain"]
        if self.aligned_ramp:
            domain = domain & self.data["in_teacher_domain"]
        eligible = ~self.data["is_student"] | domain
        if "stop_active" in self.data:
            eligible &= ~self.data["stop_active"]
        if "vel_active" in self.data:
            eligible &= ~self.data["vel_active"]
        if "ramp_active" in self.data and not self.aligned_ramp:
            eligible &= ~self.data["ramp_active"]
        eligible &= ((ages >= first) & (ages < size))[:, None]
        torch.cumsum(eligible.flatten(), 0, dtype=torch.int32, out=self._cmd_cumulative)

    def sample_commands(self, batch_size, hist, *, teacher_only=False, prepared=False):
        """Draw command observations, with a false sample_mask if every A/B row is out of domain."""
        filter_students = self.with_student and (not teacher_only or self.size == 0)
        if filter_students:
            if not prepared:
                self.prepare_command_sampling(hist)
            oldest = self._row(0)
            cumulative, count = self._cmd_cumulative, self._cmd_count
            picks = (torch.rand(batch_size, device=self.device) * count).int().clamp_max((count - 1).clamp_min(0))
            flat = torch.searchsorted(cumulative, picks, right=True).clamp_max(self.T * self.N - 1)
            row, env = flat // self.N, flat % self.N
            age = (row - oldest) % self.T
        else:
            age, env = self.window_indices(batch_size, 1, hist)
            row = self._row(age)
        hrows = self._history_rows(age, env, hist)
        keys = ("s", "f", "relative", "depth", "cmd", "contact0", "ep_step", "visible", "in_teacher_domain")
        if self.with_student:
            keys += ("is_student",)
        if "mirror_visible" in self.fields:
            keys += ("mirror_depth", "mirror_visible")
        if "policy_depth" in self.fields:
            keys += ("policy_depth",)
            if "policy_depth_age" in self.fields:
                keys += ("policy_depth_age",)
            if "s_img" in self.fields:
                keys += ("s_img", "visible_img", "mirror_visible_img", "approach_img")
            if "policy_mirror_depth" in self.fields:
                keys += ("policy_mirror_depth",)
        if "depth_gate" in self.data:
            keys += ("depth_gate",)
        out = {key: self.data[key][row, env] for key in keys}
        body = self.data["body"][hrows, env[:, None]]
        if self.causal_carry:
            body = torch.cat((body, self.data["relative"][hrows, env[:, None]]), -1)
        out["body"] = body
        if self.with_student:
            out["sample_mask"] = (count > 0).expand_as(env) if filter_students else torch.ones_like(env, dtype=torch.bool)
        return out

    def start_indices(self, B: int, hist: int):
        """Sample a one-step window, retaining at least the newest start even if hist exceeds capacity."""
        return self.window_indices(B, k=1, hist=min(max(1, hist), self.T))

    def prepare_start_sampling(self, hist: int):
        """Refresh both CDFs in storage order, excluding overwritten histories."""
        size = self.size_t if self.size_t is not None else self.size
        ages = (self._start_rows - self._row(0)) % self.T
        first = (size == self.T) * (min(max(1, hist), self.T) - 1)
        valid = ((ages >= first) & (ages < size))[:, None]
        torch.cumsum((valid & (self.data["stage_id"] >= 3)).flatten(), 0,
                     dtype=torch.int32, out=self._start_s34_cdf)
        torch.cumsum((valid & self.data["is_transition"]).flatten(), 0,
                     dtype=torch.int32, out=self._start_tr_cdf)

    def stratified_start_indices(self, B: int, hist: int, *, stage34_frac: float = .15, trans_frac: float = .25):
        n34, ntr = int(B * stage34_frac), int(B * trans_frac)
        if min(n34, ntr) < 0 or n34 + ntr > B:
            raise ValueError("invalid start quotas")
        u_age, u_env = self.start_indices(B, hist)
        oldest = self._row(0)

        def draw(cdf, count, n, fb_age, fb_env):
            if n == 0:
                return fb_age[:0], fb_env[:0]
            picks = (torch.rand(n, device=self.device) * count).int().clamp_max((count - 1).clamp_min(0))
            flat = torch.searchsorted(cdf, picks, right=True).clamp_max(self.T * self.N - 1)
            age, env = (flat // self.N - oldest) % self.T, flat % self.N
            has = count > 0
            return torch.where(has, age, fb_age), torch.where(has, env, fb_env)

        tail = n34 + ntr
        a34, e34 = draw(self._start_s34_cdf, self._start_s34_count, n34, u_age[:n34], u_env[:n34])
        atr, etr = draw(self._start_tr_cdf, self._start_tr_count, ntr, u_age[n34:tail], u_env[n34:tail])
        return torch.cat((a34, atr, u_age[tail:])), torch.cat((e34, etr, u_env[tail:]))

    def sample_starts(self, B: int, hist: int, with_depth=True):
        """Start points for imagination plus the indices of their observation history (oldest first)."""
        age, env = self.start_indices(B, hist)
        return self.starts_at(age, env, hist, with_depth)

    def eligible_starts(self, B, hist):
        eligible = self.data["eligible"]
        if "measured1" in self.fields:
            ages = (torch.arange(self.T, device=self.device) - self._row(0)) % self.T
            eligible = eligible & (ages[:, None] >= self.data["ep_step"].clamp_max(hist - 1))
        cumulative = eligible.flatten().cumsum(0, dtype=torch.int32)
        total = cumulative[-1]
        torch._assert_async(total > 0, "no replay start has a full imagination horizon")
        picks = (torch.rand(B, device=self.device) * total).int().clamp_max(total - 1)
        flat = torch.searchsorted(cumulative, picks, right=True)
        rows, env = flat // self.N, flat % self.N
        age = (rows - self._row(0)) % self.T
        return self.starts_at(age, env, hist)

    def _history_rows(self, age, env, hist):
        ep_step = self.data["ep_step"][self._row(age), env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)  # hist-1 ... 0
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))  # stay inside the episode
        back = torch.minimum(back, age.unsqueeze(-1))  # stay inside the buffer
        return self._row(age.unsqueeze(-1) - back)

    def starts_at(self, age: torch.Tensor, env: torch.Tensor, hist: int, with_depth=True):
        """Start points at the transitions (age, env) (age 0 = oldest) plus their observation history (oldest first)."""
        row = self._row(age)
        hrows = self._history_rows(age, env, hist)
        henv = env.unsqueeze(-1).expand_as(hrows)
        stateful = "o" in self.data
        start = {k: self.data[k][row, env] for k in ("s", "a_prev", "xi", "f", "ep_step") + (("obs_state",) if stateful else ())}
        for key in ("acquired_0", "both_0", "streak_0"):
            if key in self.data:
                start[key] = self.data[key][row, env]
        hist_d = {k: self.data[k][hrows, henv] for k in ("s", "a_prev", "xi", "f") + (("o",) if stateful else ())}
        if self.tri_latent:
            if with_depth:
                start["depth"] = self.data["depth"][row, env]
                if "policy_depth" in self.fields:
                    start["policy_depth"] = self.data["policy_depth"][row, env]
                    if "policy_depth_age" in self.fields:
                        start["policy_depth_age"] = self.data["policy_depth_age"][row, env]
            if self.direct_body:
                start["relative"] = self.data["relative"][row, env]
                if self.causal_carry:
                    hist_d["relative"] = self.data["relative"][hrows, henv]
                if self.with_student:
                    for key in ("cmd", "cmd_state", "is_student", "ep_step"):
                        start[key] = self.data[key][row, env]
                    hist_d["body"] = self.data["body"][hrows, henv]
            else:
                hist_d["measured"] = self.data["measured"][hrows, henv]
        for key in self.online_fields:
            start[key] = self.data[key][row, env]
        return start, hist_d
