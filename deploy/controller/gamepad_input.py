"""Unitree wireless remote (40-byte xRockerBtnDataStruct) decoder and mapper.

Wire layout verified against SONIC gamepad.hpp and live G1 rt/lowstate:
  bytes [0:2]   header
  byte  [2]     R1=0x01, L1=0x02, start=0x04, select=0x08, R2=0x10, L2=0x20, F1=0x40, F2=0x80
  byte  [3]     A=0x01,  B=0x02,  X=0x04,     Y=0x08,      up=0x10, right=0x20, down=0x40, left=0x80
  bytes [4:24]  <5f (lx, rx, ry, l2_analog, ly)
"""
from dataclasses import dataclass
import math
import struct

STICK_FMT = struct.Struct("<5f")

# Byte 2 bitmasks
_R1 = 0x01
_L1 = 0x02
_START = 0x04
_SELECT = 0x08
_R2 = 0x10
_L2 = 0x20
_F1 = 0x40
_F2 = 0x80

# Byte 3 bitmasks
_A = 0x01
_B = 0x02
_X = 0x04
_Y = 0x08
_UP = 0x10
_RIGHT = 0x20
_DOWN = 0x40
_LEFT = 0x80

_BUTTON_EVENTS = (
    ("start", "]"),
    ("a", "A_ENGAGE"),
    ("l1", "1"),
    ("l2", "2"),
    ("r1", "3"),
    ("r2", "4"),
)


@dataclass(frozen=True)
class RemoteSnapshot:
    r1: bool
    l1: bool
    start: bool
    select: bool
    r2: bool
    l2: bool
    f1: bool
    f2: bool
    a: bool
    b: bool
    x: bool
    y: bool
    up: bool
    right: bool
    down: bool
    left: bool
    lx: float
    rx: float
    ry: float
    l2_analog: float
    ly: float


def decode_wireless_remote(raw, trigger_threshold=0.50) -> RemoteSnapshot | None:
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray)):
        buf = bytes(raw)
    elif isinstance(raw, memoryview):
        buf = raw.tobytes()
    else:
        buf = bytes(int(v) & 0xFF for v in raw)
    if len(buf) < 24 or not any(buf[:24]):
        return None
    b2, b3 = buf[2], buf[3]
    lx, rx, ry, l2_analog, ly = STICK_FMT.unpack_from(buf, 4)
    if not all(math.isfinite(v) for v in (lx, rx, ry, l2_analog, ly)):
        return None
    return RemoteSnapshot(
        r1=bool(b2 & _R1),
        l1=bool(b2 & _L1),
        start=bool(b2 & _START),
        select=bool(b2 & _SELECT),
        r2=bool(b2 & _R2),
        l2=bool(b2 & _L2) or (l2_analog >= trigger_threshold),
        f1=bool(b2 & _F1),
        f2=bool(b2 & _F2),
        a=bool(b3 & _A),
        b=bool(b3 & _B),
        x=bool(b3 & _X),
        y=bool(b3 & _Y),
        up=bool(b3 & _UP),
        right=bool(b3 & _RIGHT),
        down=bool(b3 & _DOWN),
        left=bool(b3 & _LEFT),
        lx=lx,
        rx=rx,
        ry=ry,
        l2_analog=l2_analog,
        ly=ly,
    )


class UnitreeGamepad:
    """Translate Unitree wireless_remote packets into Controller key events.

    Mapping:
      START          -> "]" (LOCK_DEFAULT_POSE ready pose for gantry lowering)
      A              -> "A_ENGAGE" (enter POLICY_ACTIVE once ready)
      L1/L2/R1/R2    -> "1"/"2"/"3"/"4" (mode selection)
      Left stick     -> full-throw W/S (+ly / -ly), A/D (-lx / +lx)
      Right stick    -> full-throw Q/E (-rx / +rx)
      B              -> "[" (HIGHEST priority forced DAMPING; overrides L2+B)
      SELECT         -> "O" (hard ESTOP)
    """

    def __init__(self, stick_engage=0.85, stick_release=0.70, trigger_threshold=0.50):
        self.stick_engage = float(stick_engage)
        self.stick_release = float(stick_release)
        self.trigger_threshold = float(trigger_threshold)
        if not (0.0 < self.stick_release < self.stick_engage <= 1.0):
            raise ValueError("require 0 < stick_release < stick_engage <= 1.0")
        self._seeded = False
        self._prev = {}
        self._active = [None, None, None]
        self._wait_neutral = [False, False, False]

    def _record_prev(self, snap: RemoteSnapshot):
        self._prev = {
            "select": snap.select,
            "b": snap.b,
            "start": snap.start,
            "a": snap.a,
            "l1": snap.l1,
            "l2": snap.l2,
            "r1": snap.r1,
            "r2": snap.r2,
        }

    def release_motion(self) -> list[str]:
        events = []
        for i, key in enumerate(self._active):
            if key is not None:
                events.append("-" + key)
                self._active[i] = None
        return events

    def suppress_motion_until_neutral(self):
        self._active = [None, None, None]
        self._wait_neutral = [True, True, True]

    def _poll_axis(self, axis: int, val: float, pos_key: str, neg_key: str) -> list[str]:
        events = []
        cur = self._active[axis]
        if self._wait_neutral[axis]:
            if abs(val) < self.stick_release:
                self._wait_neutral[axis] = False
            return events
        if cur is None:
            if val >= self.stick_engage:
                self._active[axis] = pos_key
                events.append(pos_key)
            elif val <= -self.stick_engage:
                self._active[axis] = neg_key
                events.append(neg_key)
        elif cur == pos_key:
            if val <= -self.stick_engage:
                events.extend(("-" + pos_key, neg_key))
                self._active[axis] = neg_key
            elif val < self.stick_release:
                events.append("-" + pos_key)
                self._active[axis] = None
        else:  # cur == neg_key
            if val >= self.stick_engage:
                events.extend(("-" + neg_key, pos_key))
                self._active[axis] = pos_key
            elif val > -self.stick_release:
                events.append("-" + neg_key)
                self._active[axis] = None
        return events

    def poll(self, raw) -> list[str]:
        snap = decode_wireless_remote(raw, trigger_threshold=self.trigger_threshold)
        if snap is None:
            return []

        if not self._seeded:
            self._seeded = True
            self._record_prev(snap)
            if snap.select:
                self.suppress_motion_until_neutral()
                return ["O"]
            if snap.b:
                self.suppress_motion_until_neutral()
                return ["["]
            return []

        # Priority 1: safety overrides everything (including L2+B chord).
        if snap.select and not self._prev["select"]:
            events = self.release_motion() + ["O"]
            self.suppress_motion_until_neutral()
            self._record_prev(snap)
            return events
        if snap.b and not self._prev["b"]:
            events = self.release_motion() + ["["]
            self.suppress_motion_until_neutral()
            self._record_prev(snap)
            return events
        if snap.b:
            self._record_prev(snap)
            return []

        events = []
        # Priority 2: lifecycle and mode buttons (rising edge only).
        for attr, mapped in _BUTTON_EVENTS:
            pressed = getattr(snap, attr)
            if pressed and not self._prev[attr]:
                events.append(mapped)

        # Priority 3: full-throw analog sticks with Schmitt hysteresis (SONIC signs).
        events.extend(self._poll_axis(0, +snap.ly, "W", "S"))
        events.extend(self._poll_axis(1, -snap.lx, "A", "D"))
        events.extend(self._poll_axis(2, -snap.rx, "Q", "E"))

        self._record_prev(snap)
        return events
