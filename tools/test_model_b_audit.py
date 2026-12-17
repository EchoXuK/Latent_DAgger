"""CPU checks of the causal feedback used by the Model B audit."""
import unittest
from types import SimpleNamespace

import torch

from audit_model_b import AuditProbe, aligned_feedback


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.history = torch.zeros(2, 10, 93)
        self.history[:, :, 63] = -1.
        self.cmd = torch.zeros(2, 10)
        self.cmd[:, 5] = 1.
        self.queue = torch.full((2, 8), torch.nan)
        self.error = torch.zeros(2)

    def test_past_reference_and_current_measurement(self):
        # Vary the signal so a one-step or sign error would give a nonzero correction.
        rates = torch.arange(28, dtype=torch.float32) ** 2 / 100
        for t in range(20):
            self.history = self.history.roll(-1, dims=1)
            self.history[:, -1, 60] = rates[t]
            self.cmd[:, 2] = rates[t:t+8].mean()
            got = aligned_feedback(self.history, self.cmd, self.queue, self.error)
            torch.testing.assert_close(got, self.cmd, atol=1e-6, rtol=0.)

    def test_warmup_sign_and_limit(self):
        self.cmd[:, 2] = torch.tensor([1., -1.])
        raw = self.cmd.clone()
        for t in range(40):
            got = aligned_feedback(self.history, self.cmd, self.queue, self.error)
            expected = raw.clone()
            expected[:, 2] *= 1. + min(.4, max(0, t-6)*.02)
            torch.testing.assert_close(got, expected)
            torch.testing.assert_close(self.cmd, raw)

    def test_mode_change_clears_selected_rows(self):
        # No state(), reference poses or simulator data exist in this stub.
        obs = torch.zeros(2, 99)
        obs[:, 63] = -1.
        obs[:, 93:] = float("nan")
        env = SimpleNamespace(f=torch.zeros(2, dtype=torch.long), observe=lambda: obs)
        commands = SimpleNamespace(sample_cmd=lambda f, train: self.cmd.clone())
        probe = SimpleNamespace(mode="sync", env=env, motion=SimpleNamespace(commands=commands),
                                history=obs[:, None].repeat(1, 10, 1), camera=SimpleNamespace(eval_depth=lambda: None),
                                rates=self.queue, accumulated=self.error, alpha=torch.ones(2, 1),
                                actions=torch.empty(2, 29), commands=torch.empty(2, 10))
        pi = SimpleNamespace(body_dim=99, forward_deploy=lambda *args: torch.zeros(2, 29))
        self.cmd[:, 2] = 1.
        for t in range(18):
            self.cmd[0, 4:6] = torch.tensor([1., 0.]) if t == 9 else torch.tensor([0., 1.])
            AuditProbe._predict(probe, pi, deploy=True, alignment=False)
            self.assertTrue(probe.commands.isfinite().all())
            if 9 <= t < 17:
                self.assertEqual(probe.commands[0, 2].item(), 1.)
                self.assertGreater(probe.commands[1, 2].item(), 1.)
        torch.testing.assert_close(probe.commands[:, 2], torch.tensor([1.02, 1.22]))


if __name__ == "__main__":
    unittest.main()
