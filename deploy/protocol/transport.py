"""One peer per endpoint. Frames are little-endian, length-prefixed, fixed schema."""
from abc import ABC, abstractmethod
import base64
from collections import deque
import json
import logging
import math
import os
import select
import socket
import struct
from threading import Event, Lock, Thread
import time
import urllib.error
import urllib.request

import numpy as np

from .messages import ContactState, DepthFrame, LowCmd, LowState, SimControlMsg

HEADER = struct.Struct("<I")
STATE = struct.Struct("<dd12s4?")
DEPTH = struct.Struct("<3?4d")
SUPPORT = struct.Struct("<d")
SUPPORT_BOX = struct.Struct("<dd")
MAX_FRAME = 4096
LOW_TX_WATERMARK = 8192
DEPTH_SENSOR_NEAR = 0.15
DEPTH_SENSOR_FAR = 2.0
DEPTH_OUT_HW = (18, 32)
DEPTH_MID_HW = (27, 48)
_G1_MODE_MACHINE = 5
_KP_MAX = 300.0
_KD_MAX = 30.0


def arrays(*items):
    return b"".join(np.asarray(a, dtype="<f4").tobytes() for a in items)


def encode(msg):
    if isinstance(msg, LowCmd):
        return b"C"+arrays(msg.q_des, msg.kp, msg.kd, msg.dq_des, msg.tau_ff)
    if isinstance(msg, SimControlMsg):
        return b"K"+msg.key.encode("ascii")
    if isinstance(msg, DepthFrame):
        if msg.box_half_height:
            support = SUPPORT_BOX.pack(msg.support_height, msg.box_half_height)
        elif msg.support_height:
            support = SUPPORT.pack(msg.support_height)
        else:
            support = b""
        return b"D"+DEPTH.pack(msg.box_visible, msg.table_visible, msg.pickup_visible,
                               msg.box_height, msg.box_range, msg.place_table_height,
                               msg.place_table_range)+arrays(msg.image)+support
    if isinstance(msg, LowState):
        c = msg.contacts
        return (b"S"+STATE.pack(msg.time, msg.pelvis_z, msg.gantry.encode(), c.left_foot, c.right_foot,
                                c.left_wrist, c.right_wrist)
                + arrays(msg.q, msg.qd, msg.quat, msg.gyro, msg.torque)
                + (encode(msg.depth) if msg.depth is not None else b""))
    raise TypeError(type(msg))


def decode(buf):
    kind = buf[:1]
    if kind == b"C":
        return LowCmd(*np.frombuffer(buf, "<f4", offset=1).reshape(5, 29))
    if kind == b"K":
        return SimControlMsg(buf[1:].decode("ascii"))
    if kind == b"D":
        box, table, pickup, *roi = DEPTH.unpack_from(buf, 1)
        image = np.frombuffer(buf, "<f4", count=18*32, offset=1+DEPTH.size).reshape(1, 1, 18, 32)
        # Original camera-only frames end immediately after the image.
        tail = buf[1+DEPTH.size+image.nbytes:]
        if not tail:
            support, box_half_height = 0., 0.
        elif len(tail) == SUPPORT.size:
            support, box_half_height = SUPPORT.unpack(tail)[0], 0.
        elif len(tail) == SUPPORT_BOX.size:
            support, box_half_height = SUPPORT_BOX.unpack(tail)
        else:
            raise ValueError("bad depth tail")
        return DepthFrame(image, box, table, *roi, pickup, support, box_half_height)
    if kind == b"S":
        t, z, gantry, *flags = STATE.unpack_from(buf, 1)
        start = 1+STATE.size
        a = np.frombuffer(buf, "<f4", 94, start)
        rest = buf[start+94*4:]
        if rest and rest[:1] != b"D":
            raise ValueError("bad depth tag")
        return LowState(t, a[:29], a[29:58], a[58:62], a[62:65], z, gantry.rstrip(b"\0").decode(),
                        ContactState(*flags), a[65:], decode(rest) if rest else None)
    raise ValueError("unknown message")


class Bridge(ABC):
    @abstractmethod
    def send(self, message): ...

    @abstractmethod
    def recv(self):
        """Return one message or None without waiting."""

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class InProcBridge(Bridge):
    """Synchronous ownership transfer. A lone instance loops back."""
    def __init__(self):
        self.incoming = self.outgoing = deque()

    @classmethod
    def pair(cls):
        a, b = cls(), cls()
        a.outgoing, b.outgoing = b.incoming, a.incoming
        return a, b

    def send(self, message):
        self.outgoing.append(message)

    def recv(self):
        return self.incoming.popleft() if self.incoming else None


class SocketLoopbackBridge(Bridge):
    def __init__(self, endpoint, server=False):
        scheme, _, address = endpoint.partition("://")
        if scheme == "tcp" and address.startswith("127.0.0.1:"):
            family, address = socket.AF_INET, ("127.0.0.1", int(address.split(":")[1]))
        elif scheme == "unix" and address:
            family = socket.AF_UNIX
        else:
            raise ValueError("expected tcp://127.0.0.1:PORT or unix://PATH")
        self.endpoint = endpoint
        self.path = self.listener = self.sock = None
        self.buf = bytearray()
        self._tx = bytearray()
        s = socket.socket(family, socket.SOCK_STREAM)
        try:
            if server:
                if family == socket.AF_INET:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(address)
                if family == socket.AF_UNIX:
                    self.path = address
                else:
                    self.endpoint = f"tcp://127.0.0.1:{s.getsockname()[1]}"
                s.listen(1)
                self.listener = s
            else:
                s.connect(address)
                self._attach(s)
        except BaseException:
            s.close()
            raise

    def _attach(self, s):
        self.sock = s
        if s.family == socket.AF_INET:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.setblocking(False)

    def accept(self):
        self._attach(self.listener.accept()[0])

    def flush(self, timeout=0.):
        deadline = time.monotonic() + timeout
        while self._tx:
            try:
                chunk = bytes(self._tx)
                sent = self.sock.send(chunk)
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                if not select.select([], [self.sock], [], remaining)[1]:
                    return False
                continue
            if sent == 0:
                raise ConnectionError("socket closed during write")
            del self._tx[:sent]
        return True

    def send(self, message):
        self.flush(0.)
        payload = encode(message)
        packet = HEADER.pack(len(payload))+payload
        if isinstance(message, SimControlMsg):
            self._tx.extend(packet)
            if not self.flush(timeout=.015):
                raise TimeoutError("sim control send timed out")
            return
        if self._tx:
            if (isinstance(message, LowState) and message.depth is not None
                    and len(self._tx) + len(packet) <= LOW_TX_WATERMARK):
                self._tx.extend(packet)
                self.flush(0.)
                return
            raise BlockingIOError("tx buffer busy; skipping periodic frame")
        try:
            sent = self.sock.send(packet)
        except BlockingIOError:
            raise
        if sent == 0:
            raise ConnectionError("socket closed during write")
        if sent < len(packet):
            self._tx.extend(packet[sent:])

    def recv(self):
        if len(self.buf) < 4 or len(self.buf) < 4+HEADER.unpack_from(self.buf)[0]:
            try:
                part = self.sock.recv(65536)
            except BlockingIOError:
                return None
            if not part:
                raise EOFError("peer disconnected")
            self.buf.extend(part)
        if len(self.buf) >= 4:
            n = HEADER.unpack_from(self.buf)[0]
            if not 0 < n <= MAX_FRAME:
                raise ValueError("invalid frame size")
            if len(self.buf) >= n+4:
                payload = bytes(self.buf[4:n+4])
                del self.buf[:n+4]
                return decode(payload)
        return None

    def close(self):
        for s in (self.listener, self.sock):
            if s:
                s.close()
        if self.path:
            os.unlink(self.path)
            self.path = None


def _bilinear_resize(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = img.shape
    ys = np.clip((np.arange(out_h, dtype=np.float32) + 0.5) * (h / out_h) - 0.5, 0.0, h - 1.0)
    xs = np.clip((np.arange(out_w, dtype=np.float32) + 0.5) * (w / out_w) - 0.5, 0.0, w - 1.0)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def preprocess_depth_mm(raw_mm: np.ndarray) -> np.ndarray:
    """Convert a 2D uint16 mm depth image into normalized (1, 1, 18, 32) float32."""
    arr = np.asarray(raw_mm, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"expected non-empty 2D depth image, got shape {arr.shape}")
    meters = arr * 0.001
    meters = np.where((~np.isfinite(meters)) | (meters <= 0.0), DEPTH_SENSOR_FAR, meters)
    norm = np.clip(meters, 0.0, DEPTH_SENSOR_FAR) / DEPTH_SENSOR_FAR
    mid_h, mid_w = DEPTH_MID_HW
    out_h, out_w = DEPTH_OUT_HW
    try:
        import cv2
        mid = cv2.resize(norm, (mid_w, mid_h), interpolation=cv2.INTER_AREA)
        out = cv2.resize(mid, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        mid = _bilinear_resize(norm, mid_h, mid_w)
        out = _bilinear_resize(mid, out_h, out_w)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)[None, None]


class PelvisHeightFK:
    """Estimate pelvis height above the lowest foot sole sphere from q + quat."""

    def __init__(self):
        import mujoco as mj
        from deploy.config import G1_JOINT_NAMES, ROOT

        model = self.model = mj.MjModel.from_xml_path(
            str(ROOT.parent / "data/g1_carry/g1_29dof.xml")
        )
        self.data = mj.MjData(model)
        self.q_idx = [model.joint(name).qposadr[0] for name in G1_JOINT_NAMES]
        self.foot_spheres = [
            (gid, float(model.geom_size[gid, 0]))
            for gid in range(model.ngeom)
            if "foot_sphere" in (model.geom(gid).name or "")
        ]
        if not self.foot_spheres:
            raise RuntimeError("no foot_sphere geoms found in g1_29dof.xml")
        self._mj = mj

    def height(self, q, quat) -> float:
        joints = np.asarray(q, dtype=float)
        att = np.asarray(quat, dtype=float)
        if joints.shape != (29,) or att.shape != (4,):
            return 0.76
        if not (np.isfinite(joints).all() and np.isfinite(att).all()):
            return 0.76
        norm = float(np.linalg.norm(att))
        if not (0.9 <= norm <= 1.1):
            return 0.76
        d = self.data
        d.qpos[:3] = 0.0
        d.qpos[3:7] = att / norm
        d.qpos[self.q_idx] = joints
        self._mj.mj_kinematics(self.model, d)
        min_z = min(float(d.geom_xpos[gid, 2]) - radius for gid, radius in self.foot_spheres)
        return float(-min_z) if math.isfinite(min_z) else 0.76


class OrinDepthClient:
    """Non-blocking background HTTP poller for Gemini 335 aligned 16-bit depth."""

    def __init__(self, base_url: str, *, poll_hz: float = 25.0, timeout: float = 0.4):
        self.base_url = base_url.rstrip("/")
        self.interval = 1.0 / max(1.0, float(poll_hz))
        self.timeout = float(timeout)
        self._lock = Lock()
        self._stop = Event()
        self._frame: DepthFrame | None = None
        self._last_mono = 0.0
        self._use_snapshot = False
        self._warned = False
        self._thread = Thread(target=self._loop, name="OrinDepthClient", daemon=True)
        self._thread.start()

    def _fetch_depth_png(self) -> bytes | None:
        if not self._use_snapshot:
            try:
                with urllib.request.urlopen(
                    f"{self.base_url}/cameras/depth.png", timeout=self.timeout
                ) as resp:
                    if resp.status == 200:
                        return resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    self._use_snapshot = True
                else:
                    return None
            except OSError:
                return None
        try:
            with urllib.request.urlopen(
                f"{self.base_url}/cameras/snapshot", timeout=self.timeout
            ) as resp:
                if resp.status != 200:
                    return None
                payload = json.loads(resp.read().decode("utf-8"))
        except (OSError, ValueError):
            return None
        b64 = payload.get("ego_depth_png_b64")
        if not b64:
            return None
        try:
            return base64.b64decode(b64)
        except ValueError:
            return None

    def _loop(self):
        import cv2

        while not self._stop.is_set():
            t0 = time.monotonic()
            png = self._fetch_depth_png()
            if png:
                buf = np.frombuffer(png, dtype=np.uint8)
                raw = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
                if raw is not None and raw.ndim == 2:
                    frame = DepthFrame(preprocess_depth_mm(raw))
                    with self._lock:
                        self._frame = frame
                        self._last_mono = time.monotonic()
                    self._warned = False
            elif not self._warned:
                logging.warning("OrinDepthClient waiting for depth from %s", self.base_url)
                self._warned = True
            elapsed = time.monotonic() - t0
            self._stop.wait(max(0.0, self.interval - elapsed))

    def latest(self, max_age: float = 0.5) -> DepthFrame | None:
        with self._lock:
            if self._frame is None or time.monotonic() - self._last_mono > max_age:
                return None
            return self._frame

    def is_live(self, max_age: float = 0.5) -> bool:
        return self.latest(max_age=max_age) is not None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


def pack_lowcmd(cmd: LowCmd, msg, crc, *, mode_machine: int = _G1_MODE_MACHINE,
                fallback_kd=None) -> bool:
    """Validate, clamp, pack a 29-DoF LowCmd into unitree_hg LowCmd_, and compute CRC.

    Returns True if the input command was valid and finite, or False if non-finite
    fields forced substitution with safe damping.
    """
    from deploy.config import EFFORT, Q0

    arrays_in = (cmd.q_des, cmd.dq_des, cmd.kp, cmd.kd, cmd.tau_ff)
    valid = True
    converted = []
    for arr in arrays_in:
        a = np.asarray(arr, dtype=np.float32)
        if a.shape != (29,) or not np.isfinite(a).all():
            valid = False
            break
        converted.append(a)

    if valid:
        q_des, dq_des, kp, kd, tau_ff = converted
        kp = np.clip(kp, 0.0, _KP_MAX)
        kd = np.clip(kd, 0.0, _KD_MAX)
        tau_ff = np.clip(tau_ff, -EFFORT, EFFORT)
    else:
        if fallback_kd is None:
            from deploy.controller.safety import REAL_DAMPING_KD
            kd_arr = REAL_DAMPING_KD
        else:
            kd_arr = np.asarray(fallback_kd, dtype=np.float32)
        q_des = Q0.astype(np.float32)
        dq_des = np.zeros(29, dtype=np.float32)
        kp = np.zeros(29, dtype=np.float32)
        kd = np.clip(kd_arr, 0.0, _KD_MAX)
        tau_ff = np.zeros(29, dtype=np.float32)

    msg.mode_pr = 0
    msg.mode_machine = int(mode_machine)
    for i in range(29):
        mc = msg.motor_cmd[i]
        mc.mode = 1
        mc.q = float(q_des[i])
        mc.dq = float(dq_des[i])
        mc.kp = float(kp[i])
        mc.kd = float(kd[i])
        mc.tau = float(tau_ff[i])
    for i in range(29, len(msg.motor_cmd)):
        mc = msg.motor_cmd[i]
        mc.mode = 0
        mc.q = 0.0
        mc.dq = 0.0
        mc.kp = 0.0
        mc.kd = 0.0
        mc.tau = 0.0
    msg.crc = int(crc.Crc(msg))
    return valid


class UnitreeDDSBridge(Bridge):
    """Ethernet/CycloneDDS adapter for real Unitree G1 EDU U8 (29-DoF).

    Subscribes rt/lowstate, optionally polls Orin Gemini 335 depth via HTTP,
    and publishes CRC-signed unitree_hg LowCmd_ frames on rt/lowcmd.
    When dry_run=True, ReleaseMode() and rt/lowcmd publishing are strictly skipped.
    """

    _dds_initialized = None

    def __init__(self, iface: str = "enp46s0", domain: int = 0, *, dry_run: bool = False,
                 camera_url: str | None = None, damping_kd=None, depth_timeout: float = 0.5):
        self.iface = iface
        self.domain = int(domain)
        self.dry_run = bool(dry_run)
        self.camera_url = camera_url
        self.damping_kd = None if damping_kd is None else np.asarray(damping_kd, dtype=np.float32)
        self.depth_timeout = float(depth_timeout)

        self._rx_lock = Lock()
        self._tx_lock = Lock()
        self._latest_raw = None
        self._latest_remote: bytes | None = None
        self._latest_faults: list[tuple[str, int, int]] = []
        self._rx_seq = 0
        self._last_popped_seq = 0
        self._rx_count = 0
        self._rx_t0 = 0.0
        self._last_rx_mono = 0.0
        self._mode_machine = _G1_MODE_MACHINE
        self._t0 = 0.0
        self._neutral_depth = DepthFrame(np.ones((1, 1, *DEPTH_OUT_HW), dtype=np.float32))

        self._sub = None
        self._bms_sub = None
        self._pub = None
        self._lowcmd_msg = None
        self._crc = None
        self._pelvis_fk = None
        self._depth_client = None
        self._active_mode = None
        self._bms_soc: int | None = None
        self._bms_voltage: float | None = None
        self._prev_rx_mono = 0.0
        self._max_rx_gap_ms = 0.0
        self.dry_run_tx_count = 0
        self.tx_count = 0
        self.nonfinite_tx_count = 0

    def _on_lowstate(self, msg):
        now = time.monotonic()
        with self._rx_lock:
            if self._prev_rx_mono > 0.0:
                gap_ms = (now - self._prev_rx_mono) * 1000.0
                if gap_ms > self._max_rx_gap_ms:
                    self._max_rx_gap_ms = gap_ms
            self._prev_rx_mono = now
            self._latest_raw = msg
            self._latest_remote = bytes(msg.wireless_remote)
            self._mode_machine = int(msg.mode_machine)
            self._last_rx_mono = now
            self._rx_seq += 1
            self._rx_count += 1
            if self._rx_t0 == 0.0:
                self._rx_t0 = now

    def _on_bms(self, msg):
        try:
            soc = int(msg.soc)
            voltage = float(msg.bmsvoltage[0]) / 1000.0 if len(msg.bmsvoltage) else None
        except Exception:
            return
        with self._rx_lock:
            self._bms_soc = soc
            self._bms_voltage = voltage

    def _ensure_dds_init(self):
        os.environ.setdefault(
            "CYCLONEDDS_URI",
            f'<CycloneDDS><Domain><General><Interfaces>'
            f'<NetworkInterface name="{self.iface}" priority="default" multicast="default"/>'
            f'</Interfaces></General></Domain></CycloneDDS>',
        )
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        key = (self.domain, self.iface)
        if UnitreeDDSBridge._dds_initialized is None:
            ChannelFactoryInitialize(self.domain, self.iface)
            UnitreeDDSBridge._dds_initialized = key
        elif UnitreeDDSBridge._dds_initialized != key:
            raise RuntimeError(
                f"DDS already initialized for {UnitreeDDSBridge._dds_initialized}, cannot rebind to {key}"
            )

    def start(self, release_mode: bool = True, timeout: float = 6.0) -> str:
        return self.enter_debug_mode(release_mode=release_mode, timeout=timeout)

    def enter_debug_mode(self, release_mode: bool = True, timeout: float = 6.0) -> str:
        self._ensure_dds_init()
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self._pelvis_fk = PelvisHeightFK()
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_lowstate, 0)
        try:
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import BmsState_
            self._bms_sub = ChannelSubscriber("rt/lf/bmsstate", BmsState_)
            self._bms_sub.Init(self._on_bms, 0)
        except Exception as exc:
            logging.warning("Optional BMS subscription unavailable: %s", exc)
            self._bms_sub = None

        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            with self._rx_lock:
                raw = self._latest_raw
            if raw is not None:
                break
            time.sleep(0.01)
        else:
            raise RuntimeError(f"Timed out waiting for rt/lowstate on {self.iface} (domain={self.domain})")

        if self._mode_machine != _G1_MODE_MACHINE:
            raise RuntimeError(
                f"Unexpected G1 mode_machine={self._mode_machine} (expected {_G1_MODE_MACHINE})"
            )

        self._t0 = time.monotonic()
        msc = MotionSwitcherClient()
        msc.SetTimeout(3.0)
        msc.Init()
        code, data = msc.CheckMode()
        active = (data or {}).get("name", "?") if isinstance(data, dict) else "?"
        self._active_mode = active

        if self.dry_run:
            logging.info("UnitreeDDSBridge dry-run: active_mode=%r (skipping ReleaseMode and rt/lowcmd)", active)
        else:
            if release_mode and code == 0 and active != "":
                rel_code, _ = msc.ReleaseMode()
                logging.info("MotionSwitcher.ReleaseMode() -> code=%s", rel_code)
                for _ in range(6):
                    time.sleep(0.5)
                    code, data = msc.CheckMode()
                    active = (data or {}).get("name", "?") if isinstance(data, dict) else "?"
                    if code == 0 and active == "":
                        break
                self._active_mode = active
                if not (code == 0 and active == ""):
                    raise RuntimeError(
                        f"Failed to enter Debug Mode: CheckMode code={code}, name={active!r}"
                    )
            self._pub = ChannelPublisher("rt/lowcmd", LowCmd_)
            self._pub.Init()
            self._lowcmd_msg = unitree_hg_msg_dds__LowCmd_()
            self._crc = CRC()

        if self.camera_url:
            self._depth_client = OrinDepthClient(self.camera_url)
        return self._active_mode or ""

    @property
    def is_publishing(self) -> bool:
        return (not self.dry_run) and (self._pub is not None)

    @property
    def has_live_depth(self) -> bool:
        return self._depth_client is not None and self._depth_client.is_live(self.depth_timeout)

    def latest_remote(self) -> bytes | None:
        with self._rx_lock:
            return self._latest_remote

    def motor_faults(self) -> list[tuple[str, int, int]]:
        with self._rx_lock:
            return list(self._latest_faults)

    def bms_info(self) -> tuple[int | None, float | None]:
        with self._rx_lock:
            return self._bms_soc, self._bms_voltage

    def last_rx_age(self, now: float | None = None) -> float:
        with self._rx_lock:
            if self._last_rx_mono == 0.0:
                return 0.0
            ts = time.monotonic() if now is None else float(now)
            return max(0.0, ts - self._last_rx_mono)

    def max_rx_gap_ms(self) -> float:
        with self._rx_lock:
            return float(self._max_rx_gap_ms)

    def rx_rate_hz(self) -> float:
        with self._rx_lock:
            if self._rx_t0 == 0.0 or self._rx_count < 2:
                return 0.0
            dt = max(1e-6, self._last_rx_mono - self._rx_t0)
            return self._rx_count / dt

    def recv(self) -> LowState | None:
        from deploy.config import G1_JOINT_NAMES

        with self._rx_lock:
            if self._latest_raw is None or self._rx_seq == self._last_popped_seq:
                return None
            raw = self._latest_raw
            self._last_popped_seq = self._rx_seq
            rx_mono = self._last_rx_mono

        ms = raw.motor_state
        q = np.array([float(ms[i].q) for i in range(29)], dtype=np.float32)
        qd = np.array([float(ms[i].dq) for i in range(29)], dtype=np.float32)
        tau = np.array([float(ms[i].tau_est) for i in range(29)], dtype=np.float32)
        faults = [
            (G1_JOINT_NAMES[i], int(ms[i].mode), int(ms[i].motorstate))
            for i in range(29)
            if int(ms[i].motorstate) != 0
        ]
        with self._rx_lock:
            self._latest_faults = faults

        imu = raw.imu_state
        quat = np.array(imu.quaternion, dtype=np.float32)
        gyro = np.array(imu.gyroscope, dtype=np.float32)
        pelvis_z = self._pelvis_fk.height(q, quat) if self._pelvis_fk is not None else 0.76
        depth = None
        if self._depth_client is not None:
            depth = self._depth_client.latest(self.depth_timeout)
        if depth is None:
            depth = self._neutral_depth
        elapsed = rx_mono - self._t0 if self._t0 else 0.0
        return LowState(
            time=elapsed,
            q=q,
            qd=qd,
            quat=quat,
            gyro=gyro,
            pelvis_z=pelvis_z,
            gantry="SLACK",
            contacts=ContactState(True, True, False, False),
            torque=tau,
            depth=depth,
        )

    def send(self, message):
        if isinstance(message, SimControlMsg):
            return
        if not isinstance(message, LowCmd):
            raise TypeError(type(message))
        if self.dry_run:
            arrays_in = (message.q_des, message.dq_des, message.kp, message.kd, message.tau_ff)
            if not all(np.asarray(a).shape == (29,) and np.isfinite(a).all() for a in arrays_in):
                self.nonfinite_tx_count += 1
            self.dry_run_tx_count += 1
            return
        if self._pub is None or self._lowcmd_msg is None or self._crc is None:
            raise RuntimeError("UnitreeDDSBridge not started (call enter_debug_mode first)")
        with self._tx_lock:
            ok = pack_lowcmd(
                message,
                self._lowcmd_msg,
                self._crc,
                mode_machine=self._mode_machine,
                fallback_kd=self.damping_kd,
            )
            if not ok:
                self.nonfinite_tx_count += 1
            self._pub.Write(self._lowcmd_msg)
            self.tx_count += 1

    def close(self):
        if self._depth_client is not None:
            self._depth_client.close()
            self._depth_client = None
        if self._bms_sub is not None:
            try:
                self._bms_sub.Close()
            except Exception:
                pass
            self._bms_sub = None
        if self._sub is not None:
            try:
                self._sub.Close()
            except Exception:
                pass
            self._sub = None
        if self._pub is not None:
            try:
                self._pub.Close()
            except Exception:
                pass
            self._pub = None


def endpoint(args):
    return args.endpoint or ("unix://"+str(args.root/"g1.sock") if args.transport == "unix"
                             else "tcp://127.0.0.1:8765")
