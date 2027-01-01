#!/usr/bin/env python3
"""Strictly read-only Unitree G1 wireless remote live tester.

Subscribes ONLY to rt/lowstate. NEVER calls MotionSwitcherClient.ReleaseMode()
and NEVER creates an rt/lowcmd publisher.
"""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from deploy.config import config
from deploy.controller.gamepad_input import UnitreeGamepad, decode_wireless_remote

REAL_CONFIG = ROOT / "configs/g1_box_carry_real.yaml"

_EVENT_LABELS = {
    "]": "START -> Ready pose (LOCK_DEFAULT_POSE)",
    "A_ENGAGE": "A -> Engage policy (POLICY_ACTIVE)",
    "1": "L1 -> Mode 1 (FREE_MOVE)",
    "2": "L2 -> Mode 2 (APPROACH_LIFT)",
    "3": "R1 -> Mode 3 (CARRY_MOVE)",
    "4": "R2 -> Mode 4 (LOWER_PLACE)",
    "[": "B -> FORCE DAMPING (highest priority)",
    "O": "SELECT -> ESTOP",
    "W": "L-stick UP -> +vx (前)",
    "-W": "L-stick release W",
    "S": "L-stick DOWN -> -vx (后)",
    "-S": "L-stick release S",
    "A": "L-stick LEFT -> +vy (左)",
    "-A": "L-stick release A",
    "D": "L-stick RIGHT -> -vy (右)",
    "-D": "L-stick release D",
    "Q": "R-stick LEFT -> +wz (左转)",
    "-Q": "R-stick release Q",
    "E": "R-stick RIGHT -> -wz (右转)",
    "-E": "R-stick release E",
}

_CHECKLIST = (
    ("]", "START"),
    ("A_ENGAGE", "A"),
    ("1", "L1"),
    ("2", "L2"),
    ("3", "R1"),
    ("4", "R2"),
    ("[", "B"),
    ("O", "SELECT"),
    ("W", "W(前)"),
    ("S", "S(后)"),
    ("A", "A(左)"),
    ("D", "D(右)"),
    ("Q", "Q(左转)"),
    ("E", "E(右转)"),
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Read-only Unitree G1 wireless remote tester")
    p.add_argument("--iface", default="enp46s0", help="Ethernet interface facing G1 (default: enp46s0)")
    p.add_argument("--domain", type=int, default=0, help="CycloneDDS domain ID (default: 0)")
    p.add_argument("--config", type=Path, default=REAL_CONFIG, help="Real-robot YAML config")
    p.add_argument("--duration", type=float, default=None, help="Optional auto-exit after N seconds")
    return p.parse_args(argv)


def _format_checklist(seen: set[str]) -> str:
    return " ".join(f"[{'x' if key in seen else ' '}] {label}" for key, label in _CHECKLIST)


def main(argv=None):
    args = parse_args(argv)
    cfg = config(args.config)
    gp_cfg = cfg.get("gamepad", {})
    gamepad = UnitreeGamepad(
        stick_engage=gp_cfg.get("stick_engage", 0.85),
        stick_release=gp_cfg.get("stick_release", 0.70),
        trigger_threshold=gp_cfg.get("trigger_threshold", 0.50),
    )

    os.environ.setdefault(
        "CYCLONEDDS_URI",
        f'<CycloneDDS><Domain><General><Interfaces>'
        f'<NetworkInterface name="{args.iface}" priority="default" multicast="default"/>'
        f'</Interfaces></General></Domain></CycloneDDS>',
    )
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    latest_raw = [None]
    count = [0]

    def on_lowstate(msg):
        latest_raw[0] = bytes(msg.wireless_remote)
        count[0] += 1

    ChannelFactoryInitialize(args.domain, args.iface)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_lowstate, 10)

    print("=" * 72)
    print("  READ-ONLY WIRELESS REMOTE TESTER (no ReleaseMode, no rt/lowcmd)")
    print(f"  iface={args.iface} domain={args.domain} stick_engage={gamepad.stick_engage:.2f} stick_release={gamepad.stick_release:.2f}")
    print("  Press Ctrl+C to exit. Move each stick to full throw to trigger W/S/A/D/Q/E.")
    print("=" * 72)

    seen: set[str] = set()
    t0 = time.monotonic()
    last_print = 0.0
    poll_next = 0.0
    try:
        while True:
            now = time.monotonic()
            if args.duration is not None and now - t0 >= args.duration:
                break
            raw = latest_raw[0]
            if raw is not None and now >= poll_next:
                poll_next = now + 0.01
                events = gamepad.poll(raw)
                for ev in events:
                    if ev in dict(_CHECKLIST):
                        seen.add(ev)
                    print(f"\n[EVENT] {ev:8s}  {_EVENT_LABELS.get(ev, ev)}", flush=True)
            if now - last_print >= 0.10:
                last_print = now
                elapsed = max(1e-6, now - t0)
                hz = count[0] / elapsed
                if raw is None:
                    print(f"\rWaiting for rt/lowstate on {args.iface}...", end="", flush=True)
                else:
                    snap = decode_wireless_remote(raw, trigger_threshold=gamepad.trigger_threshold)
                    if snap is None:
                        print(f"\rlowstate={hz:.0f}Hz remote=OFF/INVALID (head={raw[:4].hex()})", end="\033[K", flush=True)
                    else:
                        held = [
                            name
                            for name in ("start", "select", "a", "b", "x", "y", "l1", "l2", "r1", "r2", "up", "down", "left", "right")
                            if getattr(snap, name)
                        ]
                        held_str = ",".join(held) if held else "none"
                        print(
                            f"\r{hz:4.0f}Hz head={raw[:2].hex()} "
                            f"L=({snap.lx:+.2f},{snap.ly:+.2f}) R=({snap.rx:+.2f},{snap.ry:+.2f}) "
                            f"L2a={snap.l2_analog:.2f} btn=[{held_str}] {len(seen)}/{len(_CHECKLIST)}",
                            end="\033[K" if sys.stdout.isatty() else "",
                            flush=True,
                        )
            time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        sub.Close()
        print()
        print("Checklist:", _format_checklist(seen))
        print(f"Summary: packets={count[0]}, verified={len(seen)}/{len(_CHECKLIST)}")


if __name__ == "__main__":
    main()
