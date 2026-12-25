"""Step the selective wrist gradient without recapturing CUDA graphs."""
import torch


class WristSchedule:
    levels = (0., .1, .25, 1.)

    def __init__(self, world, fixed=None, smoke=False, saved=None, window: int = 200):
        if window < 1:
            raise ValueError("window must be positive")
        self.window = window
        self.eta = world.wrist_geom_eta
        self.fixed, self.smoke = fixed, smoke
        self.state = saved or dict(index=0, updates=0, baseline=None, previous=None, rejected=0)
        self.stats = self.eta.new_zeros(5)
        if saved and "window" in saved:
            self.stats.copy_(saved["window"])
        self.set_value()

    def set_value(self):
        i = self.state["updates"] % 4 if self.smoke else self.state["index"]
        self.eta.fill_(self.levels[i] if self.fixed is None else self.fixed)

    @torch.no_grad()
    def observe(self, states, wrist, active, finite):
        # Scale adjoints to 1 cm, 0.1 m/s, 0.1 rad, 1 rad/s perturbations.
        grads = []
        for i, scale in enumerate((.01, .1, .1, 1., .1, 1., .01, .1, .1, 1.)):
            if states[0][i].grad is not None:
                g = torch.stack([st[i].grad for st in states]).flatten(2)
                grads.append(g.square().sum(-1) * scale**2)
        norms = sum(grads).sqrt()
        n = active.sum()
        ordered = torch.where(active, norms, 0.).flatten().sort(descending=True).values
        p99 = ordered.gather(0, (n // 100).view(1)).squeeze()
        lost = torch.stack(wrist).argmax(-1) == 0
        streak = ((lost & active).unfold(0, 3, 1).all(-1).sum() if len(wrist) >= 3 else n*0)
        finite = finite & torch.where(active, norms.isfinite(), True).all()
        self.stats.add_(torch.stack((finite.float(), (~finite).float(), torch.where(finite, p99, 0.), streak.float(), n.float())))

    def step(self):
        s = self.state
        s["updates"] += 1
        if s["updates"] % self.window == 0:
            good, bad, p99, lost, count = self.stats.tolist()
            s.update(last_p99=p99 / max(1, good), last_lost3=lost / max(1, count), last_invalid=bad)
            if good >= self.window and bad == 0 and count > 0 and p99 > 0:
                grad, rate = p99 / good, lost / count
                if s["baseline"] is None:
                    s.update(baseline=grad, baseline_rate=rate, previous=rate)
                elif grad <= 2 * s["baseline"] and rate <= max(
                        s["previous"] + 5e-4, 1.05 * s.get("baseline_rate", s["previous"])):
                    s.update(index=min(3, s["index"] + 1), previous=rate)
                else:
                    s["rejected"] += 1
            else:
                s["rejected"] += 1
            self.stats.zero_()
        self.set_value()

    def metrics(self):
        good, bad, p99, lost, count = self.stats.tolist()
        state = self.state
        return dict(eta_next=float(self.eta), eta_updates=state["updates"], eta_rejected=state["rejected"],
                    adjoint_p99_mean=p99/good if good else state.get("last_p99"),
                    imagined_hold_loss3=lost/count if count else state.get("last_lost3"),
                    eta_invalid=bad if good+bad else state.get("last_invalid", 0))

    def snapshot(self):
        return dict(self.state, window=self.stats.clone())
