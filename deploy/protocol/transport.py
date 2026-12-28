"""One peer per endpoint. Frames are little-endian, length-prefixed, fixed schema."""
from abc import ABC, abstractmethod
from collections import deque
import os
import select
import socket
import struct
import time

import numpy as np

from .messages import ContactState, DepthFrame, LowCmd, LowState, SimControlMsg

HEADER = struct.Struct("<I")
STATE = struct.Struct("<dd12s4?")
DEPTH = struct.Struct("<3?4d")
MAX_FRAME = 4096
LOW_TX_WATERMARK = 8192


def arrays(*items):
    return b"".join(np.asarray(a, dtype="<f4").tobytes() for a in items)


def encode(msg):
    if isinstance(msg, LowCmd):
        return b"C"+arrays(msg.q_des, msg.kp, msg.kd, msg.dq_des, msg.tau_ff)
    if isinstance(msg, SimControlMsg):
        return b"K"+msg.key.encode("ascii")
    if isinstance(msg, DepthFrame):
        return b"D"+DEPTH.pack(msg.box_visible, msg.table_visible, msg.pickup_visible,
                               msg.box_height, msg.box_range, msg.place_table_height,
                               msg.place_table_range)+arrays(msg.image)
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
        image = np.frombuffer(buf, "<f4", offset=1+DEPTH.size).reshape(1, 1, 18, 32)
        return DepthFrame(image, box, table, *roi, pickup)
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


class UnitreeDDSBridge(Bridge):
    """Future adapter subscribes rt/lowstate (SDK joints, IMU) and timestamped
    camera/depth (DepthFrame), publishes LowCmd on rt/lowcmd after SDK CRC.
    SimControlMsg stays local. No hardware implementation is provided.
    """


def endpoint(args):
    return args.endpoint or ("unix://"+str(args.root/"g1.sock") if args.transport == "unix"
                             else "tcp://127.0.0.1:8765")
