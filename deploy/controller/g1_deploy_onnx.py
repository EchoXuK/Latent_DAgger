"""Wall-clock controller for a local simulator peer."""
import logging
import time
import numpy as np
from threading import Event, Lock, Thread

from deploy.config import arguments
from deploy.protocol.messages import SimControlMsg, LowState
from deploy.protocol.transport import SocketLoopbackBridge, endpoint
from .fsm import Controller
from .keyboard_input import Keyboard
from .onnx_runner import OnnxRunner


def hud(ctrl, state):
    alpha = ctrl.runner.alpha_d
    gate = "--" if alpha is None else f"{alpha:.2f}"
    z, pitch, dz = ctrl.cmd[7:10]
    print(f"\r{ctrl.state:19} {ctrl.manager.status:8} "
          f"{'Auto' if ctrl.manager.auto else 'Manual':6} mode={ctrl.manager.mode+1} "
          f"v={ctrl.cmd[:3].round(2)} alpha_d={gate} pose=[{z:.2f},{pitch:.2f},{dz:.2f}] "
          f"load={ctrl.manager.held} {ctrl.reason or ctrl.manager.fault or '':35}",
          end="", flush=True)


class StateWatchdog:
    """Track independent receive deadlines on the controller's monotonic clock."""
    def __init__(self, timeout):
        self.timeout = timeout
        self.depth_timeout = max(timeout, .25)
        self.last_state = self.depth_start = self.last = self.image = None

    def observe(self, now, state):
        if not np.isfinite(state.time):
            return False
        if self.last:
            epoch, seq, stamp = self.last
            if state.reset_id < epoch or (state.reset_id == epoch and
                    (state.sequence <= seq or state.time <= stamp)):
                return False
        if not self.last or state.reset_id > self.last[0]:
            self.depth_start, self.image = now, None
        self.last = (state.reset_id, state.sequence, state.time)
        self.last_state = now
        if state.depth is not None:
            ts = state.depth.timestamp
            if -1e-6 <= state.time-ts <= .25 and (self.image is None or ts > self.image):
                self.depth_start, self.image = now, ts
            else:
                state.depth = None
        return True

    def fault(self, now):
        if self.last_state is None:
            return None
        if now-self.last_state > self.timeout:
            return "state heartbeat"
        if now-self.depth_start > self.depth_timeout:
            return "depth heartbeat"
        return None


class Heartbeat:
    """Keep sending the last complete command while the policy runs.

    A stalled controller must never keep the simulator watchdog alive.
    """
    def __init__(self, link, cfg):
        self.link = link
        self.interval = 1/cfg["rates"]["heartbeat"]
        self.timeout = cfg["safety"]["watchdog"]
        self.lock = Lock()
        self.stop = Event()
        self.thread = Thread(target=self.run)
        self.latest = None
        self.failure = None

    def publish(self, command, keys, *, immediate=False):
        with self.lock:
            if self.failure:
                raise self.failure
            for k in keys:
                if k in ("9", "8", "P", "B", "0"):
                    self.link.send(SimControlMsg(k))
            if immediate:
                self.latest = None
                self.link.send(command)
                if not self.link.flush(timeout=.015):
                    raise TimeoutError("policy command send timed out")
            self.latest = (time.monotonic(), command)

    def run(self):
        deadline = time.monotonic()
        warned = False
        try:
            while not self.stop.is_set():
                with self.lock:
                    if self.latest:
                        stamp, cmd = self.latest
                        if time.monotonic()-stamp <= self.timeout:
                            try:
                                self.link.send(cmd)
                            except BlockingIOError:
                                # No bytes were accepted. Next tick sends the freshest LowCmd.
                                if not warned:
                                    logging.warning("LowCmd send buffer full, skipping heartbeat")
                                    warned = True
                deadline = max(deadline+self.interval, time.monotonic())
                self.stop.wait(max(0., deadline-time.monotonic()))
        except OSError as exc:
            self.failure = exc

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def main():
    args, cfg = arguments("controller")
    ctrl = Controller(OnnxRunner(args.onnx), cfg, args.log_dir, args.auto_engage)
    keyboard = Keyboard(args.input_type == "keyboard")
    rates = cfg["rates"]
    state = None
    watchdog = StateWatchdog(cfg["safety"]["watchdog"])
    poll = display = infer = 0.
    pending = []
    with SocketLoopbackBridge(endpoint(args)) as link, keyboard.active(), Heartbeat(link, cfg) as beat:
        deadline = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                if now >= poll:
                    pending.extend(keyboard.poll())
                    poll = max(poll, now-.001)+1/rates["input"]
                latest_depth = None
                while (msg := link.recv()) is not None:
                    if isinstance(msg, LowState):
                        if not watchdog.observe(now, msg):
                            continue
                        if state is not None and state.reset_id != msg.reset_id:
                            latest_depth = None
                        state = msg
                        if msg.depth is not None:
                            latest_depth = msg.depth
                    elif isinstance(msg, SimControlMsg):
                        pending.append(msg.key)
                if state is not None:
                    state.depth = latest_depth
                    reason = watchdog.fault(now)
                    if reason and "O" not in pending and "o" not in pending:
                        ctrl.fault(reason, now, state)
                        pending.clear()
                    policy = now >= infer
                    if policy:
                        infer = max(infer, now-.002)+1/rates["policy"]
                    low = ctrl.tick(now, state, pending, policy)
                    controls = [] if ctrl.state == "ESTOP" or "[" in pending else pending
                    try:
                        beat.publish(low, controls, immediate=ctrl.runner.pending is not None)
                    except (OSError, ConnectionError):
                        ctrl.abort(now, state)
                        raise
                    ctrl.delivered()
                    pending.clear()
                    if ctrl.done(now):
                        with beat.lock:
                            beat.stop.set()
                            link.send(SimControlMsg("QUIT"))
                        break
                    if now >= display:
                        hud(ctrl, state)
                        display = now+1/rates["hud"]
                elif "O" in pending:
                    break
                deadline = max(deadline+1/rates["heartbeat"], time.monotonic())
                time.sleep(max(0., deadline-time.monotonic()))
        finally:
            ctrl.finish()
            print()


if __name__ == "__main__":
    main()
