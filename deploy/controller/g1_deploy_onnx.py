"""Wall-clock controller for a local simulator peer."""
import logging
import sys
import time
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
    forward, lateral, yaw = ctrl.manager.hold_speed
    wrists = state.contacts
    dist = ctrl.hand_distance
    hands = "--" if dist is None else f"{dist:.2f}m"
    print(f"\r{state.gantry:10} {ctrl.display_status} z={state.pelvis_z:.3f} "
          f"hold=[{forward:.2f},{lateral:.2f},{yaw:.2f}] "
          f"v={ctrl.cmd[:3].round(2)} alpha_d={gate} pose=[{z:.2f},{pitch:.2f},{dz:.2f}] "
          f"W={int(wrists.left_wrist)}/{int(wrists.right_wrist)} H={hands}",
          end="\033[K" if sys.stdout.isatty() else "", flush=True)


class StateWatchdog:
    """Track independent receive deadlines on the controller's monotonic clock."""
    def __init__(self, timeout):
        self.timeout = timeout
        self.depth_timeout = max(timeout, .25)
        self.last_state = self.depth_start = None

    def observe(self, now, state):
        # Start the first depth wait on connection, then restart it on each image.
        if self.last_state is None or state.depth is not None:
            self.depth_start = now
        self.last_state = now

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
        self.display_speed = None
        self.display_status = None

    def publish(self, command, keys, hold_speed=None, status=None):
        with self.lock:
            if self.failure:
                raise self.failure
            for k in keys:
                if k in ("9", "8", "P", "B", "0", "N", "M"):
                    self.link.send(SimControlMsg(k))
            if hold_speed is not None and tuple(hold_speed) != self.display_speed:
                self.display_speed = tuple(hold_speed)
                self.link.send(SimControlMsg("HOLD:" + ",".join(map(str, self.display_speed))))
            if status is not None and status != self.display_status:
                self.display_status = status
                self.link.send(SimControlMsg("STATUS:" + status))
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
                while (msg := link.recv()) is not None:
                    if isinstance(msg, LowState):
                        state = msg
                        watchdog.observe(now, state)
                        if msg.depth is not None:
                            ctrl.depth = msg.depth
                    elif isinstance(msg, SimControlMsg):
                        pending.append(msg.key)
                if state is not None:
                    reason = watchdog.fault(now)
                    if reason and "O" not in pending and "o" not in pending:
                        ctrl.fault(reason, now, state)
                        pending.clear()
                    policy = now >= infer
                    if policy:
                        infer = max(infer, now-.002)+1/rates["policy"]
                    low = ctrl.tick(now, state, pending, policy)
                    if ctrl.state == "ESTOP":
                        beat.publish(low, [])
                    else:
                        beat.publish(low, [] if "[" in pending else pending, ctrl.manager.hold_speed,
                                     ctrl.display_status)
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
