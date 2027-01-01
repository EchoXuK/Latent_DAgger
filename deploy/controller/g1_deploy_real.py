"""Real Unitree G1 Ethernet/CycloneDDS controller (host-side policy execution).

Use --dry-run for read-only verification against live rt/lowstate telemetry:
--dry-run never calls MotionSwitcherClient.ReleaseMode() and never writes rt/lowcmd.
"""
import argparse
import logging
from pathlib import Path
import sys
import time

from deploy.config import MODEL, ROOT, config
from deploy.protocol.transport import UnitreeDDSBridge
from .fsm import Controller
from .g1_deploy_onnx import Heartbeat
from .gamepad_input import UnitreeGamepad
from .keyboard_input import Keyboard, MOVE_KEYS
from .onnx_runner import OnnxRunner
from .safety import damping

REAL_CONFIG = ROOT / "configs/g1_box_carry_real.yaml"
_MOTION_TOKENS = frozenset(MOVE_KEYS) | frozenset("-" + k for k in MOVE_KEYS)
_BLIND_LOCKED_MODES = frozenset(("2", "3", "4"))


class RealStateWatchdog:
    """Watchdog for real rt/lowstate arrival; depth stays optional without camera URL."""

    def __init__(self, timeout: float):
        self.timeout = float(timeout)
        self.last_state = None

    def observe(self, now: float):
        self.last_state = now

    def fault(self, now: float) -> str | None:
        if self.last_state is not None and now - self.last_state > self.timeout:
            return "state heartbeat"
        return None


def _read_rmem_max() -> int | None:
    try:
        return int(Path("/proc/sys/net/core/rmem_max").read_text().strip())
    except (OSError, ValueError):
        return None


def _print_banner(args, cfg, active_mode: str):
    vel = cfg["velocity"]["hold"]
    back = cfg["velocity"].get("backward_limit")
    vx_str = f"+{vel[0]:.2f}/-{min(vel[0], back):.2f}" if back is not None else f"{vel[0]:.2f}"
    wd = float(cfg["safety"]["watchdog"])
    if args.dry_run:
        print("=" * 72)
        print("  DRY-RUN MODE (READ-ONLY): ReleaseMode() & rt/lowcmd are DISABLED")
        print("=" * 72)
    print(f"Interface: {args.iface} | Domain: {args.domain} | MotionSwitcher mode: {active_mode!r} | watchdog={wd:.2f}s")
    print(f"Camera: {args.camera_url or 'NONE (blind modes 2/3/4 locked unless --allow-blind-modes)'}")
    print(
        f"Gamepad mapping: START=Ready(Q0) | A=Engage Policy | "
        f"L-stick=vx({vx_str})/vy({vel[1]:.2f}) m/s | R-stick=wz({vel[2]:.2f} rad/s)"
    )
    print("  L1/L2/R1/R2=Mode 1/2/3/4 | B=FORCE DAMPING (highest priority) | SELECT/Ctrl+C=ESTOP")


def real_hud(ctrl, state, bridge, dry_run: bool):
    alpha = ctrl.runner.alpha_d
    gate = "--" if alpha is None else f"{alpha:.2f}"
    forward, lateral, yaw = ctrl.manager.hold_speed
    dist = ctrl.hand_distance
    hands = "--" if dist is None else f"{dist:.2f}m"
    depth_tag = "LIVE" if bridge.has_live_depth else "OFFLINE"
    soc, _ = bridge.bms_info()
    bat = f" bat={soc}%" if soc is not None else ""
    prefix = "[DRY-RUN] " if dry_run else ""
    print(
        f"\r{prefix}{ctrl.display_status} z={state.pelvis_z:.3f} "
        f"hold=[{forward:.2f},{lateral:.2f},{yaw:.2f}] "
        f"v={ctrl.cmd[:3].round(2)} alpha_d={gate} depth={depth_tag} "
        f"H={hands} rx={bridge.rx_rate_hz():.0f}Hz gap={bridge.max_rx_gap_ms():.0f}ms{bat}",
        end="\033[K" if sys.stdout.isatty() else "",
        flush=True,
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Real Unitree G1 Ethernet/DDS controller")
    p.add_argument("--iface", default="enp46s0", help="Ethernet interface facing G1 (default: enp46s0)")
    p.add_argument("--domain", type=int, default=0, help="CycloneDDS domain ID (default: 0)")
    p.add_argument("--config", type=Path, default=REAL_CONFIG, help="Real-robot YAML config")
    p.add_argument("--onnx", type=Path, default=MODEL, help="ONNX policy checkpoint")
    p.add_argument("--camera-url", default=None, help="Optional Orin camera base URL (e.g. http://192.168.123.164:8765)")
    p.add_argument("--input-type", choices=["both", "gamepad", "keyboard"], default="both")
    p.add_argument("--dry-run", action="store_true", help="Read-only: skip ReleaseMode() and never publish rt/lowcmd")
    p.add_argument("--no-release", action="store_true", help="Skip ReleaseMode() when already in Debug Mode")
    p.add_argument("--allow-blind-modes", action="store_true", help="Allow modes 2/3/4 without live depth")
    p.add_argument("--duration", type=float, default=None, help="Auto-exit cleanly after N seconds")
    p.add_argument("--log-dir", type=Path, default=None)
    return p.parse_args(argv)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = parse_args(argv)
    cfg = config(args.config)
    if cfg["rates"]["policy"] != 50:
        raise ValueError("the exported history and planner require 50 Hz")

    rmem = _read_rmem_max()
    if rmem is not None and rmem < 8388608:
        print(
            f"[WARN] net.core.rmem_max={rmem} (< 8388608). Run: sudo bash deploy/tools/setup_host_network.sh",
            flush=True,
        )

    gp_cfg = cfg.get("gamepad", {})
    use_gamepad = args.input_type in ("both", "gamepad")
    use_keyboard = args.input_type in ("both", "keyboard")
    gamepad = UnitreeGamepad(
        stick_engage=gp_cfg.get("stick_engage", 0.85),
        stick_release=gp_cfg.get("stick_release", 0.70),
        trigger_threshold=gp_cfg.get("trigger_threshold", 0.50),
    )
    keyboard = Keyboard(enabled=use_keyboard)
    ctrl = Controller(OnnxRunner(args.onnx), cfg, args.log_dir, auto_engage=False)
    rates = cfg["rates"]
    watchdog = RealStateWatchdog(cfg["safety"]["watchdog"])
    bridge = UnitreeDDSBridge(
        iface=args.iface,
        domain=args.domain,
        dry_run=args.dry_run,
        camera_url=args.camera_url,
        damping_kd=ctrl.damping_kd,
    )

    state = None
    poll = display = infer = 0.0
    pending: list[str] = []
    start_mono = time.monotonic()
    prev_fsm_state = ctrl.state

    with bridge:
        active_mode = bridge.enter_debug_mode(release_mode=not args.no_release)
        _print_banner(args, cfg, active_mode)
        with keyboard.active(), Heartbeat(bridge, cfg) as beat:
            deadline = infer = time.monotonic()
            try:
                while True:
                    now = time.monotonic()
                    if args.duration is not None and now - start_mono >= args.duration:
                        break
                    if now >= poll:
                        if use_gamepad:
                            pending.extend(gamepad.poll(bridge.latest_remote()))
                        if use_keyboard:
                            pending.extend(keyboard.poll())
                        poll = max(poll, now - 0.001) + 1.0 / rates["input"]

                    while (msg := bridge.recv()) is not None:
                        state = msg
                        watchdog.observe(now)
                        if msg.depth is not None:
                            ctrl.depth = msg.depth

                    if state is not None:
                        if "O" not in pending and "o" not in pending:
                            reason = watchdog.fault(now)
                            if not reason:
                                faults = bridge.motor_faults()
                                if faults:
                                    reason = f"motor fault {faults[0][0]}"
                            if reason:
                                ctrl.fault(reason, now, state)
                                gamepad.suppress_motion_until_neutral()
                                pending.clear()

                        if pending:
                            filtered = []
                            blind_blocked = False
                            for key in pending:
                                if key in ("O", "o", "["):
                                    filtered.append(key)
                                elif key in _MOTION_TOKENS and ctrl.state != "POLICY_ACTIVE":
                                    continue
                                elif (
                                    key in _BLIND_LOCKED_MODES
                                    and not bridge.has_live_depth
                                    and not args.allow_blind_modes
                                ):
                                    blind_blocked = True
                                    continue
                                else:
                                    filtered.append(key)
                            if blind_blocked and ctrl.state == "POLICY_ACTIVE":
                                ctrl.manager._notify("NO DEPTH - modes 2/3/4 locked")
                            pending = filtered

                        policy = now >= infer
                        if policy:
                            infer = max(infer + 1.0 / rates["policy"], now)
                        soc, bms_v = bridge.bms_info()
                        extra = {"state_age_ms": round(bridge.last_rx_age(now) * 1000.0, 2)}
                        if soc is not None:
                            extra["bms_soc"] = soc
                        if bms_v is not None:
                            extra["bms_v"] = round(bms_v, 2)
                        low = ctrl.tick(now, state, pending, policy, extra=extra)
                        if ctrl.state != prev_fsm_state:
                            if ctrl.state in ("POLICY_ACTIVE", "DAMPING", "ESTOP"):
                                gamepad.suppress_motion_until_neutral()
                            prev_fsm_state = ctrl.state

                        beat.publish(low, [])
                        pending.clear()
                        if ctrl.done(now):
                            break
                        if now >= display:
                            real_hud(ctrl, state, bridge, args.dry_run)
                            display = now + 1.0 / rates["hud"]
                    elif "O" in pending or "o" in pending:
                        break

                    deadline = max(deadline + 1.0 / rates["heartbeat"], time.monotonic())
                    time.sleep(max(0.0, deadline - time.monotonic()))
            finally:
                if bridge.is_publishing:
                    damp_cmd = damping(ctrl.damping_kd)
                    beat.publish(damp_cmd, [])
                    time.sleep(0.30)
                ctrl.finish()
                print()
                if args.dry_run:
                    print(
                        f"[DRY-RUN] Finished cleanly: rx_rate={bridge.rx_rate_hz():.1f} Hz, "
                        f"dry_run_tx_count={bridge.dry_run_tx_count}, tx_count={bridge.tx_count}, "
                        f"nonfinite_tx={bridge.nonfinite_tx_count}"
                    )


if __name__ == "__main__":
    main()
