"""Merge terminal input and explicit press/release events from the control window."""
from contextlib import contextmanager
import ctypes as ct
import os
from queue import SimpleQueue, Empty
import select
import signal
import sys
import termios
import time
import tty


MOVE_KEYS = tuple("WSADQE")
MODE_KEYS = ("1", "2", "3", "4")
EDGE_KEYS = MOVE_KEYS + MODE_KEYS + ("ENTER",)


class _X11Keys:
    """Check only keys already delivered to our terminal.

    Normal TTYs only report presses. Use a separate display connection
    for the terminal and drop held keys when keyboard focus changes.
    """

    def __init__(self):
        self.lib = lib = ct.CDLL("libX11.so.6")
        lib.XOpenDisplay.argtypes = [ct.c_char_p]
        lib.XOpenDisplay.restype = ct.c_void_p
        lib.XCloseDisplay.argtypes = [ct.c_void_p]
        lib.XKeysymToKeycode.argtypes = [ct.c_void_p, ct.c_ulong]
        lib.XKeysymToKeycode.restype = ct.c_ubyte
        lib.XGetInputFocus.argtypes = [ct.c_void_p, ct.POINTER(ct.c_ulong), ct.POINTER(ct.c_int)]
        lib.XQueryKeymap.argtypes = [ct.c_void_p, ct.POINTER(ct.c_ubyte)]
        self.display = lib.XOpenDisplay(None)
        if not self.display:
            raise OSError("cannot connect to X11")
        # A TTY reports the same character for main and keypad digits/Enter.
        symbols = {k: (ord(k.lower()),) for k in MOVE_KEYS}
        symbols.update({k: (ord(k), 0xffb0+int(k)) for k in MODE_KEYS})  # XK_KP_0 + n
        symbols["ENTER"] = (0xff0d, 0xff8d)  # XK_Return, XK_KP_Enter
        self.codes = {k: tuple(lib.XKeysymToKeycode(self.display, sym) for sym in values)
                      for k, values in symbols.items()}

    def sample(self, keys):
        focus, revert = ct.c_ulong(), ct.c_int()
        self.lib.XGetInputFocus(self.display, ct.byref(focus), ct.byref(revert))
        bits = (ct.c_ubyte * 32)()
        self.lib.XQueryKeymap(self.display, bits)
        return focus.value, {k for k in keys if any(bits[code // 8] & (1 << (code % 8))
                                                   for code in self.codes[k])}

    def close(self):
        self.lib.XCloseDisplay(self.display)


class Keyboard:
    def __init__(self, enabled=True, esc_timeout=.05, repeat_timeout=.14):
        self.enabled = enabled
        self.events = SimpleQueue()
        self.fd = None
        self._esc_state = 0  # 0=normal, 1=ESC, 2=CSI (ESC [ ...), 3=SS3 (ESC O .)
        self._esc_time = 0.
        self._esc_timeout = float(esc_timeout)
        self._repeat_timeout = repeat_timeout
        self._held = {}
        self._focus = self._x11 = None
        self._window_down = set()
        self._window_events = []

    def window_key(self, k, pressed):
        """GLFW reports releases directly, independent of the desktop or TTY."""
        if not self.enabled:
            return
        if k in MOVE_KEYS:
            if pressed == (k in self._window_down):
                return
            if pressed:
                self._window_down.add(k)
            else:
                self._window_down.remove(k)
                k = "-"+k
        elif not pressed:
            return
        self._window_events.append(k)

    def release_window(self):
        for k in tuple(self._window_down):
            self.window_key(k, False)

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

    def poll(self, now=None):
        now = time.monotonic() if now is None else now
        if self._esc_state == 1 and now - self._esc_time > self._esc_timeout:
            self._esc_state = 0
        if self.fd is not None and select.select([self.fd], [], [], 0)[0]:
            self.feed_bytes(os.read(self.fd, 128), now)
        keys = []
        while True:
            try:
                k = self.events.get_nowait()
            except Empty:
                break
            if k not in self._held:
                keys.append(k)
            if k in EDGE_KEYS:
                self._held[k] = now
        if self._held:
            if self._x11 is not None:
                focus, down = self._x11.sample(self._held)
                if not focus or self._focus not in (None, focus):
                    down = set()
                self._focus = focus if down else None
            else:
                # No release events on a plain remote TTY. Never latch its last press.
                down = {k for k, t in self._held.items() if now-t < self._repeat_timeout}
            for k in tuple(self._held):
                if k not in down:
                    if k in MOVE_KEYS:
                        keys.append("-"+k)
                    del self._held[k]
        keys.extend(self._window_events)
        self._window_events.clear()
        return keys

    @contextmanager
    def active(self):
        def stop(*_):
            self.events.put("O")

        old = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        saved = None
        try:
            if self.enabled and sys.stdin.isatty():
                if os.environ.get("DISPLAY", "").startswith((":", "unix:")):
                    try:
                        self._x11 = _X11Keys()
                    except OSError:
                        pass
                self.fd = sys.stdin.fileno()
                saved = termios.tcgetattr(self.fd)
                tty.setcbreak(self.fd)
            yield self
        finally:
            if self._x11 is not None:
                self._x11.close()
                self._x11 = None
            self._held.clear()
            self._window_down.clear()
            self._window_events.clear()
            self._focus = None
            try:
                if saved is not None:
                    termios.tcsetattr(self.fd, termios.TCSADRAIN, saved)
                    self.fd = None
            finally:
                for sig, handler in old.items():
                    signal.signal(sig, handler)
