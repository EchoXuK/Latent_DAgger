"""Shared 50 Hz standing benchmark. Only NumPy is needed in the Sim2Sim process."""
from dataclasses import dataclass

import numpy as np

DT = .02
CONFIRM = 15
STATIC_ANCHOR = 60
TAIL = 100
HOLD_FRAMES = 150
EVAL_HOLD = 180
VERSION = "unified_v4"


@dataclass(frozen=True)
class Limits:
    calm_mps: float
    deadline: int
    brake_m: float
    brake_deg: float
    drift_m: float
    drift_deg: float
    rms_mps: float
    rms_rad_s: float
    calm_rad_s: float = .06


LIMITS = {
    "A": Limits(.025, 40, .050, 5, .025, 3, .020, .05),
    "B": Limits(.025, 45, .060, 5, .030, 3.5, .020, .05),
    "C": Limits(.030, 60, .250, 10, .030, 3.5, .020, .05),
    "D": Limits(.030, 75, .300, 8, .030, 3, .015, .04),
}


def first_run(mask, minimum=CONFIRM):
    if len(mask) < minimum:
        return None
    hits = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask, minimum).all(-1))
    return int(hits[0]) if hits.size else None


def measure(kind, trace, *, expected_steps=None, safe=True, limits=None):
    """Rows are (x, y, yaw in radians, planar speed, world wz), starting at the pre-command pose."""
    lim = LIMITS[kind] if limits is None else limits
    static = kind in ("A", "B")
    a = np.asarray(trace, dtype=np.float64)
    n = len(a) - 1
    failures = []
    if not safe:
        failures.append("unsafe")
    if n < (STATIC_ANCHOR if static else 0) + TAIL or (expected_steps is not None and n < expected_steps):
        failures.append("incomplete")
    result = dict(kind=kind, steps=max(0, n), stop_step=None, confirm_step=None, anchor_step=None,
                  settle_time_s=None, brake_m=None, brake_deg=None, drift_m=None, drift_deg=None,
                  rms_mps=None, rms_rad_s=None, failures=failures, passed=False)
    if not np.isfinite(a).all():
        failures.append("nonfinite")
        return result
    if n <= 0:
        return result
    xy, yaw = a[:, :2], np.unwrap(a[:, 2])
    calm = (a[1:, 3] < lim.calm_mps) & (np.abs(a[1:, 4]) < lim.calm_rad_s)
    first = first_run(calm)
    stop = None if first is None else first + 1
    confirm = None if stop is None else stop + CONFIRM - 1
    if stop is None or stop > lim.deadline:
        failures.append("unsettled")
    if stop is not None:
        result.update(stop_step=stop, confirm_step=confirm, settle_time_s=stop * DT)

    def excursion(begin, end):
        d = xy[begin:end + 1] - xy[begin]
        return float(np.linalg.norm(d, axis=1).max()), float(np.rad2deg(np.abs(yaw[begin:end + 1] - yaw[begin]).max()))

    anchor = STATIC_ANCHOR if static else stop
    brake_m, brake_deg = excursion(0, min(anchor or n, n))
    result.update(brake_m=brake_m, brake_deg=brake_deg)
    if brake_m > lim.brake_m or brake_deg > lim.brake_deg:
        failures.append("brake_exceeded")
    if anchor is None or anchor > n:
        return result
    drift_m, drift_deg = excursion(anchor, n)
    result.update(anchor_step=anchor, drift_m=drift_m, drift_deg=drift_deg)
    if drift_m > lim.drift_m:
        failures.append("drift_xy")
    if drift_deg > lim.drift_deg:
        failures.append("drift_yaw")
    if n - anchor < TAIL:
        if "incomplete" not in failures:
            failures.append("incomplete")
        return result
    speed, wz = np.sqrt(np.mean(np.square(a[-TAIL:, 3:5]), axis=0))
    result.update(rms_mps=float(speed), rms_rad_s=float(wz))
    if speed > lim.rms_mps or wz > lim.rms_rad_s:
        failures.append("rms_failed")
    result["passed"] = not failures
    return result


def summarize(rows):
    """Disjoint ABCD diagnostics, separate from the six groups used for model selection."""
    summary = {}
    for kind in LIMITS:
        group = [r for r in rows if r["kind"] == kind]
        if not group:
            continue
        reasons = sorted({reason for r in group for reason in r["failures"]})
        stats = dict(n=len(group), T_B=sum(r["passed"] for r in group),
                     failures={reason: sum(reason in r["failures"] for r in group) for reason in reasons})
        for key in ("settle_time_s", "brake_m", "brake_deg", "drift_m", "drift_deg", "rms_mps", "rms_rad_s"):
            values = [r[key] for r in group if r[key] is not None]
            stats[key] = dict(n=len(values), median=float(np.median(values)), max=max(values)) if values else None
        for key in ("P", "Y", "S2"):
            if key in group[0] and (key != "S2" or kind in ("B", "D")):
                stats[key] = sum(r[key] for r in group)
        summary[kind] = stats
    return summary
