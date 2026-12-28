"""Single consumer, terminal and GLFW producers."""
from contextlib import contextmanager
import os
from queue import SimpleQueue, Empty
import select
import signal
import sys
import termios
import time
import tty


class Keyboard:
    def __init__(self, enabled=True, esc_timeout=.05):
        self.enabled = enabled
        self.events = SimpleQueue()
        self.fd = None
        self._esc_state = 0  # 0=normal, 1=ESC, 2=CSI (ESC [ ...), 3=SS3 (ESC O .)
        self._esc_time = 0.
        self._esc_timeout = float(esc_timeout)

    def callback(self, key):
        if self.enabled:
            if key in (257, 335, 10, 13):
                self.events.put("ENTER")
            elif 32 <= key <= 126:
                self.events.put(chr(key).upper())

    def feed_bytes(self, data, now=None):
        now = time.monotonic() if now is None else now
        if self._esc_state == 1 and now - self._esc_time > self._esc_timeout:
            self._esc_state = 0
        for b in data:
            if self._esc_state == 0:
                if b == 0x1B:
                    self._esc_state = 1
                    self._esc_time = now
                else:
                    self.callback(b)
            elif self._esc_state == 1:
                if b == ord("["):
                    self._esc_state = 2
                elif b == ord("O"):
                    self._esc_state = 3
                elif b == 0x1B:
                    self._esc_time = now
                else:
                    # Swallow Alt/meta byte safely rather than triggering a hotkey.
                    self._esc_state = 0
            elif self._esc_state == 2:
                if 0x40 <= b <= 0x7E:
                    self._esc_state = 0
                elif b == 0x1B:
                    self._esc_state = 1
                    self._esc_time = now
            else:
                self._esc_state = 0

    def poll(self):
        if self._esc_state == 1 and time.monotonic() - self._esc_time > self._esc_timeout:
            self._esc_state = 0
        if self.fd is not None and select.select([self.fd], [], [], 0)[0]:
            self.feed_bytes(os.read(self.fd, 128))
        keys = []
        while True:
            try:
                keys.append(self.events.get_nowait())
            except Empty:
                return keys

    @contextmanager
    def active(self):
        def stop(*_):
            self.events.put("O")

        old = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        saved = None
        try:
            if self.enabled and sys.stdin.isatty():
                self.fd = sys.stdin.fileno()
                saved = termios.tcgetattr(self.fd)
                tty.setcbreak(self.fd)
            yield self
        finally:
            try:
                if saved is not None:
                    termios.tcsetattr(self.fd, termios.TCSADRAIN, saved)
                    self.fd = None
            finally:
                for sig, handler in old.items():
                    signal.signal(sig, handler)
