"""CPU acceptance tests for the independent loaded05 regrasp metrics."""

import unittest
from types import SimpleNamespace

import torch

from blinkmimic.carry_gate import CarryGateProbe

if __package__:
    from .test_tri_latent import _loaded05_fixture
else:
    from test_tri_latent import _loaded05_fixture


def replay(steps=152, detach=(), *, vz=0., drop=0., sink=0., fail=None, nonfinite=None,
           acquire=True, loaded=True, single=(), extra=0):
    p, state, contacts, cmd = _loaded05_fixture("cpu", 1, steps)
    p.task.mdp.motion.names = ["05_zero_stand/C_05" if sink else "05_zero_stand/B_00"]
    p.scenes[:, 0] = float(loaded)
    # The fixture shares its zero velocities. Give the box its own.
    state = (*state[:8], state[8].clone(), state[9])
    for t in range(steps + extra):
        contacts[:, 2:] = acquire and t not in detach
        if t in single:
            contacts[:, 2] = False
        if t == 2:
            state[6][:, 2] -= sink + drop
            cmd[:, 9] -= sink
        if t == fail:
            state[0][:, 2] = .1
        state[8][:, 2] = vz if t in detach or t == steps - 1 else 0.
        p.add(state, contacts, cmd, torch.tensor([t]), action_finite=torch.tensor([t != nonfinite]))
        if t == steps - 2:
            assert not p.transient_regrasp_20ms_ok.any() and not p.transient_regrasp_40ms_ok.any()
    return p


class TransientRegrasp(unittest.TestCase):
    def check_result(self, p, strict, loose, hist):
        self.assertEqual(p.transient_regrasp_20ms_ok.item(), strict)
        self.assertEqual(p.transient_regrasp_40ms_ok.item(), loose)
        self.assertEqual(p.dual_detach_events.item(), sum(hist))
        self.assertEqual(p.dual_detach_event_hist.tolist(), [hist])
        self.assertEqual(p.dual_detach_streak.item(), 0)
        row = p.loaded05_summary()
        group = "group_c" if "C_" in p.task.mdp.motion.names[0] else "group_b"
        for result in (row, row[group]):
            self.assertEqual(result["dual_detach_events_total"], sum(hist))
            self.assertEqual(result["dual_detach_event_hist"], hist)
            self.assertEqual(result["transient_regrasp_20ms_ok"], int(strict))
            self.assertEqual(result["transient_regrasp_40ms_ok"], int(loose))
            self.assertEqual(result["max_dual_detach_streak_max"], p.max_dual_detach_streak.item())

    def test_perfect(self):
        p = replay(299)
        self.assertTrue(p.completed)
        self.check_result(p, True, True, [0, 0, 0])

    def test_one_step_exact_two_percent(self):
        p = replay(52, [2], vz=-.35, drop=.02)
        self.assertTrue(p.safety_failed)
        self.assertFalse(p.completed)
        self.check_result(p, True, True, [1, 0, 0])

    def test_two_steps(self):
        for vz in (-.38, -.40, 0.):
            self.check_result(replay(102, [2, 3], vz=vz), False, True, [0, 1, 0])

    def test_sustained(self):
        p = replay(detach=[2, 3, 4])
        self.assertTrue(p.sustained_lost_grip)
        self.check_result(p, False, False, [0, 0, 1])
        self.check_result(replay(detach=[3], single=[2, 4]), False, False, [1, 0, 0])

    def test_event_cap(self):
        self.check_result(replay(detach=[2, 4, 6]), False, False, [3, 0, 0])
        self.check_result(replay(detach=[2, 4], single=[3]), False, False, [2, 0, 0])
        self.check_result(replay(detach=[2, 4]), True, True, [2, 0, 0])

    def test_duration_cap(self):
        self.check_result(replay(52, [2, 4]), False, False, [2, 0, 0])

    def test_terminal_flush(self):
        for kw in (dict(steps=52), dict(fail=51), dict(nonfinite=51)):
            p = replay(detach=[4, 50, 51], extra=3, **kw)
            self.check_result(p, False, False, [1, 1, 0])
            self.assertEqual(p.max_dual_detach_streak.item(), 2)
            self.assertEqual(p.failed.item(), "steps" not in kw)
        self.check_result(replay(52, [51]), False, False, [1, 0, 0])
        self.check_result(replay(52, [51], nonfinite=51), False, False, [1, 0, 0])

    def test_c05_reference(self):
        p = replay(299, sink=.0895)
        self.assertFalse(p.box_slip_drop_failed)
        self.assertLessEqual(p.max_cmd_comp_drop_m, .025)
        self.check_result(p, True, True, [0, 0, 0])

    def test_no_post_or_empty(self):
        for p in (replay(2), replay(6, acquire=False), replay(8, loaded=False)):
            self.assertFalse(p.post_grasp_steps)
            self.check_result(p, False, False, [0, 0, 0])

    def test_end_latches(self):
        for kw in (dict(vz=-.601), dict(drop=.081), dict(fail=5), dict(nonfinite=5), dict(single=[5])):
            self.check_result(replay(6, **kw), False, False, [0, 0, 0])
        # Under recoverable slip-drop, a single-frame -0.351 m/s spike does not trip box_slip_drop_failed,
        # while the legacy 20 ms diagnostic latch (min_rel_vz >= -0.35) still records False.
        p = replay(6, vz=-.351)
        self.assertFalse(p.box_slip_drop_failed)
        self.check_result(p, False, True, [0, 0, 0])

    def test_gate_and_reset(self):
        p = replay(50, [3], drop=.02, vz=-.34)
        counts = p.loaded05_counts(full_rollout=False)
        self.assertTrue(all(v.ndim == 0 for v in counts.values()))
        expected = dict(rollouts=1, acquire_failed=0, safety_failed=1, sustained_lost_grip=0,
                        dual_hand_detach_failed=1, box_slip_drop_failed=0, nonfinite_failed=0, legacy_lost_grip=1)
        flat = dict(physical_failed=0, safety_failed=1, nonfinite_failed=0)
        flat.update({"loaded05_" + k: v for k, v in expected.items()})
        for group in ("stage_3", "05_empty"):
            for key in ("rollouts", "tracking_failed", "safety_failed"):
                flat[group + "_" + key] = 0
        probe = SimpleNamespace(physical=p, valid=p.valid, env=SimpleNamespace(failed_eval=p.failed))
        actual = CarryGateProbe._physical_counts(probe, full_rollout=False)
        self.assertEqual({k: v.item() for k, v in actual.items()}, flat)
        short = p.loaded05_summary(full_rollout=False)
        for row in (short, short["group_b"], short["group_c"]):
            self.assertFalse(any(key.startswith("transient_regrasp") for key in row))
        full = p.loaded05_summary()
        legacy = dict(acquire_failed=0, safety_failed=1, sustained_lost_grip=0, dual_hand_detach_failed=1,
                      box_slip_drop_failed=0, nonfinite_failed=0, completed=0, completed_legacy_strict=0,
                      task_failed_union=1)
        self.assertEqual({k: full[k] for k in legacy}, legacy)
        fields = ("dual_detach_streak", "max_dual_detach_streak", "dual_detach_events", "dual_detach_event_hist",
                  "max_cmd_comp_drop_m", "min_rel_vz_mps", "terminal_grasp_success")
        ptrs = {k: v.data_ptr() for k, v in vars(p).items() if torch.is_tensor(v)}
        for k in fields:
            getattr(p, k).fill_(1)
        p.reset_inplace(clips=torch.tensor([0]))
        self.assertEqual(ptrs, {k: getattr(p, k).data_ptr() for k in ptrs})
        for k in fields:
            self.assertFalse(getattr(p, k).any(), k)


if __name__ == "__main__":
    unittest.main()
