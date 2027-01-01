#!/usr/bin/env python3
"""Strictly read-only Unitree G1 sensor, DDS, and depth-camera preflight check.

NEVER publishes to rt/lowcmd, NEVER calls ReleaseMode()/SelectMode(),
and NEVER sends motor or hand commands.
"""
import argparse
import base64
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from deploy.config import EFFORT, G1_JOINT_NAMES, MODEL, Q0
from deploy.controller.hand_fk import HandFK
from deploy.controller.onnx_runner import OnnxRunner, rotation
from deploy.protocol.messages import ContactState, DepthFrame, LowState

# Reference Gemini 335 RAW depth intrinsics from src/blinkmimic/camera_spec.py.
TRAIN_CAM = dict(width=848, height=480, fx=411.457367, fy=411.457367, cx=423.006256, cy=239.337524)


def _read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def check_network(iface, orin_host):
    results = []
    ip_out = subprocess.run(["ip", "-br", "addr", "show", iface], capture_output=True, text=True).stdout.strip()
    operstate = _read_text(f"/sys/class/net/{iface}/operstate") or "unknown"
    speed = _read_text(f"/sys/class/net/{iface}/speed") or "unknown"
    mtu = _read_text(f"/sys/class/net/{iface}/mtu") or "unknown"
    rmem = int(_read_text("/proc/sys/net/core/rmem_max") or 0)
    wmem = int(_read_text("/proc/sys/net/core/wmem_max") or 0)
    print(f"=== [1] Host Network ({iface}) ===")
    print(f"  ip:       {ip_out or 'NOT FOUND'}")
    print(f"  link:     operstate={operstate}, speed={speed} Mbps, mtu={mtu}")
    print(f"  buffers:  rmem_max={rmem} bytes, wmem_max={wmem} bytes")
    results.append(("Host NIC", "PASS" if operstate == "up" else "BLOCKER",
                    f"{iface} {operstate}, {speed} Mbps"))
    results.append(("UDP rmem_max", "PASS" if rmem >= 8388608 else "WARN",
                    f"rmem_max={rmem} (建议 >= 8388608 防 DDS 丢包)"))

    ping = subprocess.run(["ping", "-c", "3", "-W", "1", orin_host], capture_output=True, text=True)
    m_loss = re.search(r"(\d+)% packet loss", ping.stdout)
    m_rtt = re.search(r"rtt min/avg/max/mdev = ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", ping.stdout)
    loss = int(m_loss.group(1)) if m_loss else 100
    rtt_avg = float(m_rtt.group(2)) if m_rtt else None
    print(f"  ping:     {orin_host} loss={loss}%, avg_rtt={rtt_avg} ms")
    results.append(("Ping Orin", "PASS" if loss == 0 else "BLOCKER",
                    f"{orin_host} loss={loss}%, avg={rtt_avg} ms"))
    return results


def check_dds(iface, domain, duration, onnx_path):
    results = []
    os.environ.setdefault(
        "CYCLONEDDS_URI",
        f'<CycloneDDS><Domain><General><Interfaces>'
        f'<NetworkInterface name="{iface}" priority="default" multicast="default"/>'
        f'</Interfaces></General></Domain></CycloneDDS>',
    )
    from cyclonedds.builtin import BuiltinDataReader, BuiltinTopicDcpsPublication
    from cyclonedds.domain import DomainParticipant
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.nav_msgs.msg.dds_ import Odometry_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import Error_, SportModeState_, WirelessController_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import BmsState_, IMUState_, LowState_, MainBoardState_

    print(f"\n=== [2] DDS Discovery & MotionSwitcher (domain={domain}, iface={iface}, READ-ONLY) ===")
    ChannelFactoryInitialize(domain, iface)

    dp = DomainParticipant(domain)
    rd_pub = BuiltinDataReader(dp, BuiltinTopicDcpsPublication)
    time.sleep(1.5)
    pubs = {}
    for sample in rd_pub.take(500):
        name = getattr(sample, "topic_name", None)
        if name:
            pubs[name] = getattr(sample, "type_name", "")
    cam_topics = sorted(t for t in pubs if any(k in t.lower() for k in ("depth", "camera", "cam", "image", "rgb", "realsense", "gemini", "orbbec", "point", "lidar", "cloud", "video")))
    lowcmd_pub = "rt/lowcmd" in pubs
    print(f"  active publications: {len(pubs)}")
    print(f"  rt/lowcmd publisher present: {lowcmd_pub}")
    print(f"  camera/depth/lidar/video topics: {cam_topics}")

    msc = MotionSwitcherClient()
    msc.SetTimeout(3.0)
    msc.Init()
    ms_code, ms_res = msc.CheckMode()
    ms_name = (ms_res or {}).get("name", "?") if isinstance(ms_res, dict) else "?"
    ms_form = (ms_res or {}).get("form", "?") if isinstance(ms_res, dict) else "?"
    print(f"  MotionSwitcher.CheckMode(): code={ms_code}, form={ms_form!r}, name={ms_name!r}")
    if ms_code == 0 and ms_name == "":
        results.append(("MotionSwitcher", "PASS", "Debug Mode (active_mode='')"))
    else:
        results.append(("MotionSwitcher", "BLOCKER",
                        f"内置模式仍激活: code={ms_code}, name={ms_name!r} (需先 ReleaseMode 进入 Debug Mode)"))
    results.append(("rt/lowcmd 占用", "WARN" if lowcmd_pub else "PASS",
                    "已存在发布者 (排查内置控制或冲突进程)" if lowcmd_pub else "空闲"))

    print(f"\n=== [3] Live Sensor Sampling ({duration:.1f}s, READ-ONLY) ===")
    topics = {
        "lowstate": ("rt/lowstate", LowState_),
        "secondary_imu": ("rt/secondary_imu", IMUState_),
        "bms": ("rt/lf/bmsstate", BmsState_),
        "mainboard": ("rt/lf/mainboardstate", MainBoardState_),
        "estop": ("rt/lf/emergency_stop", Error_),
        "wireless": ("rt/wirelesscontroller", WirelessController_),
        "odom": ("rt/odommodestate", SportModeState_),
        "odom_pelvis": ("rt/state_estimator/odom_pelvis", Odometry_),
    }
    counts = {k: 0 for k in topics}
    times = {k: [] for k in topics}
    latest = {}
    subs = []
    gyro_samples = []
    for name, (topic, cls) in topics.items():
        def make_cb(n):
            def cb(msg):
                now = time.monotonic()
                counts[n] += 1
                latest[n] = msg
                if len(times[n]) < 5000:
                    times[n].append(now)
                if n == "lowstate" and len(gyro_samples) < 5000:
                    gyro_samples.append(list(msg.imu_state.gyroscope))
            return cb
        sub = ChannelSubscriber(topic, cls)
        sub.Init(make_cb(name), 10)
        subs.append(sub)

    t0 = time.monotonic()
    time.sleep(duration)
    dt = time.monotonic() - t0

    for name in topics:
        ts = times[name]
        rate = counts[name] / dt
        jitter = ""
        if len(ts) >= 5:
            diffs = np.diff(ts) * 1000.0
            jitter = (f"  dt_ms med={np.median(diffs):.2f} p95={np.percentile(diffs, 95):.2f}"
                      f" p99={np.percentile(diffs, 99):.2f} max={diffs.max():.2f}")
        print(f"  {name:14s}: {counts[name]:5d} msgs ({rate:6.1f} Hz){jitter}")

    if "lowstate" in latest:
        m = latest["lowstate"]
        rate = counts["lowstate"] / dt
        imu = m.imu_state
        quat = np.asarray(imu.quaternion, dtype=np.float64)
        q_norm = float(np.linalg.norm(quat))
        R = rotation(quat)
        tilt_deg = math.degrees(math.acos(np.clip(R[2, 2], -1.0, 1.0)))
        proj_grav = -R[2]
        acc = np.asarray(imu.accelerometer, dtype=np.float64)
        acc_n = float(np.linalg.norm(acc))
        acc_dot = float(np.dot(proj_grav, -acc / acc_n)) if acc_n > 1e-6 else float("nan")
        g_arr = np.asarray(gyro_samples, dtype=np.float64)
        q = np.array([m.motor_state[i].q for i in range(29)], dtype=np.float64)
        dq = np.array([m.motor_state[i].dq for i in range(29)], dtype=np.float64)
        tau = np.array([m.motor_state[i].tau_est for i in range(29)], dtype=np.float64)
        modes = [int(m.motor_state[i].mode) for i in range(29)]
        faults = [int(m.motor_state[i].motorstate) for i in range(29)]
        volts = [float(m.motor_state[i].vol) for i in range(29)]
        temps = [int(t) for i in range(29) for t in m.motor_state[i].temperature]
        bad_motors = [(G1_JOINT_NAMES[i], modes[i], faults[i]) for i in range(29) if modes[i] != 1 or faults[i] != 0]
        finite_ok = all(np.isfinite(x).all() for x in (quat, acc, g_arr, q, dq, tau))
        q_diff = np.abs(q - Q0)
        max_j = int(np.argmax(q_diff))
        fk = HandFK().pose(q)
        tau_ratio = float(np.max(np.abs(tau) / EFFORT))

        print("\n--- rt/lowstate details ---")
        print(f"  mode_machine={m.mode_machine} (expect 5), mode_pr={m.mode_pr} (expect 0), tick={m.tick}")
        print(f"  finite_ok={finite_ok}, quat_norm={q_norm:.6f}, tilt={tilt_deg:.2f} deg, imu_temp={imu.temperature} C")
        print(f"  proj_grav(-R[2])={np.round(proj_grav, 4).tolist()}, -acc_hat dot={acc_dot:.4f} (expect ~1.0 when upright/static)")
        print(f"  gyro_rad_s: mean={np.round(g_arr.mean(0), 5).tolist()}, std={np.round(g_arr.std(0), 5).tolist()}, max_abs={np.max(np.abs(g_arr)):.5f}")
        print(f"  motors(29): non_nominal={bad_motors}, volt=[{min(volts):.2f}, {max(volts):.2f}] V, temp=[{min(temps)}, {max(temps)}] C")
        print(f"  |q-Q0|: max={q_diff[max_j]:.3f} rad ({G1_JOINT_NAMES[max_j]}), mean={q_diff.mean():.3f} rad")
        print(f"  |dq|_max={np.max(np.abs(dq)):.4f} rad/s, |tau_est|_max={np.max(np.abs(tau)):.3f} Nm (max ratio={tau_ratio:.4f})")
        if fk is not None:
            print(f"  HandFK: pad_dist={fk.distance:.3f} m, palm_dist={fk.palm_distance:.3f} m")

        results.append(("rt/lowstate", "PASS" if (rate >= 400 and finite_ok and m.mode_machine == 5 and not bad_motors) else "BLOCKER",
                        f"{rate:.1f} Hz, mode_machine={m.mode_machine}, faults={len(bad_motors)}, temps={min(temps)}-{max(temps)}C"))
        results.append(("Pelvis IMU", "PASS" if (abs(q_norm - 1.0) < 0.01 and acc_dot > 0.95) else "WARN",
                        f"norm={q_norm:.5f}, tilt={tilt_deg:.2f}deg, -acc_dot={acc_dot:.4f}, temp={imu.temperature}C"))

        # Dry-run ONNX inference on live hardware state (NO motor command sent).
        print(f"\n=== [4] OnnxRunner Dry-Run on Live State ({Path(onnx_path).name}) ===")
        runner = OnnxRunner(onnx_path)
        live_state = LowState(
            time=0.0, q=q.astype(np.float32), qd=dq.astype(np.float32),
            quat=quat.astype(np.float32), gyro=g_arr[-1].astype(np.float32),
            pelvis_z=0.76, gantry="SLACK", contacts=ContactState(True, True),
            torque=tau.astype(np.float32),
        )
        blank_depth = DepthFrame(np.zeros((1, 1, 18, 32), dtype=np.float32))
        cmd = np.array([0., 0., 0., 1., 0., 0., 0., 0.76, 0., 0.], dtype=np.float32)
        runner.reset(live_state)
        lat_ms = []
        ok_out = True
        raw_max = 0.0
        for _ in range(10):
            ts = time.perf_counter_ns()
            q_des, raw_a, z = runner.step(live_state, blank_depth, cmd)
            lat_ms.append((time.perf_counter_ns() - ts) * 1e-6)
            ok_out = ok_out and np.isfinite(q_des).all() and np.isfinite(raw_a).all() and np.isfinite(z).all()
            raw_max = max(raw_max, float(np.max(np.abs(raw_a))))
        print(f"  has_roi={runner.has_roi}, finite={ok_out}, |raw_action|_max={raw_max:.3f}, "
              f"latency median={np.median(lat_ms):.2f} ms max={max(lat_ms):.2f} ms")
        results.append(("ONNX 实机状态干跑", "PASS" if (ok_out and raw_max <= 20.0) else "BLOCKER",
                        f"median={np.median(lat_ms):.2f} ms, |a|_max={raw_max:.3f}, has_roi={runner.has_roi}"))
    else:
        results.append(("rt/lowstate", "BLOCKER", "未收到 rt/lowstate"))

    if "secondary_imu" in latest:
        s2 = latest["secondary_imu"]
        print(f"\n  secondary_imu(torso): rpy(deg)={[round(math.degrees(x), 2) for x in s2.rpy]}, "
              f"gyro={np.round(s2.gyroscope, 5).tolist()}, temp={s2.temperature} C")

    if "bms" in latest:
        b = latest["bms"]
        cells = [int(v) for v in b.cell_vol if v > 0]
        spread = (max(cells) - min(cells)) if cells else 0
        temps_b = [int(t) for t in b.temperature if t != 0]
        pack_v = b.bmsvoltage[0] / 1000.0 if len(b.bmsvoltage) else 0.0
        print(f"  BMS: SOC={b.soc}%, SOH={b.soh}%, V={pack_v:.2f}V, I={b.current/1000.0:.2f}A, "
              f"cells={len(cells)} [{min(cells)}..{max(cells)}]mV (Δ={spread}mV), temp={temps_b}C, cycle={b.cycle}")
        results.append(("BMS 电池", "PASS" if b.soc >= 25 else "WARN",
                        f"SOC={b.soc}%, V={pack_v:.2f}V, Δcell={spread}mV"))

    if "mainboard" in latest:
        mb = latest["mainboard"]
        print(f"  MainBoard: state={list(mb.state)}, temp={list(mb.temperature)}, val={[round(x, 2) for x in mb.value[:4]]}")

    if "odom" in latest:
        sp = latest["odom"]
        print(f"  odommodestate: mode={sp.mode}, gait={sp.gait_type}, body_height={sp.body_height:.3f}m, "
              f"pos={np.round(sp.position, 3).tolist()}, vel={np.round(sp.velocity, 3).tolist()}")

    wc_rate = counts["wireless"] / dt
    es_rate = counts["estop"] / dt
    results.append(("遥控器/硬件急停", "PASS" if wc_rate > 1.0 else "WARN",
                    f"wireless={wc_rate:.1f} Hz, estop={es_rate:.1f} Hz (上机前需确保遥控器 L2+B 在线)"))
    results.append(("DDS 深度话题", "PASS" if any("depth" in t.lower() or "point" in t.lower() for t in cam_topics) else "WARN",
                    f"topics={cam_topics}"))
    return results


def _http_json(url, timeout=2.5):
    req = urllib.request.Request(url, headers={"Connection": "close"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read(8 << 20))


def check_cameras(orin_host, orin_port, iface, domain):
    results = []
    print(f"\n=== [5] Depth Camera & Vision Readiness ===")
    usb = subprocess.run(["lsusb"], capture_output=True, text=True).stdout
    local_cams = [line for line in usb.splitlines() if any(id_ in line.lower() for id_ in ("2bc5:", "8086:0b"))]
    print(f"  local PC USB depth cameras: {local_cams or 'NONE'}")

    base = f"http://{orin_host}:{orin_port}"
    try:
        health = _http_json(base + "/health", timeout=2.5)
        print(f"  Orin HTTP {base}/health: OK -> {json.dumps(health.get('cameras', {}), ensure_ascii=False)}")
        cams = health.get("cameras", {})
        if cams.get("head_depth_ready"):
            snap = _http_json(base + "/cameras/snapshot", timeout=3.0)
            k = snap.get("head_K")
            d_b64 = snap.get("ego_depth_png_b64", "")
            if d_b64:
                import cv2
                img = cv2.imdecode(np.frombuffer(base64.b64decode(d_b64), np.uint8), cv2.IMREAD_UNCHANGED)
                valid_frac = float(np.count_nonzero(img)) / max(1, img.size)
                med_mm = float(np.median(img[img > 0])) if np.any(img > 0) else 0.0
                print(f"  snapshot depth: shape={img.shape} dtype={img.dtype} valid={valid_frac:.3f} median={med_mm:.1f}mm")
            if k:
                fx, fy, cx, cy = float(k[0][0]), float(k[1][1]), float(k[0][2]), float(k[1][2])
                diff_pct = (fx - TRAIN_CAM["fx"]) / TRAIN_CAM["fx"] * 100.0
                print(f"  head_K: fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f} (train raw fx={TRAIN_CAM['fx']:.2f}, diff={diff_pct:+.1f}%)")
                status = "PASS" if abs(diff_pct) < 3.0 else "WARN"
                results.append(("Orin Gemini 335 深度", status,
                                f"ready, fx={fx:.1f} vs train {TRAIN_CAM['fx']:.1f} ({diff_pct:+.1f}%)"))
            else:
                results.append(("Orin Gemini 335 深度", "PASS", "ready (未返回内参 head_K)"))
        else:
            results.append(("Orin Gemini 335 深度", "BLOCKER", f"HTTP 在线但深度未就绪: {cams}"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        print(f"  Orin HTTP {base}/health: UNREACHABLE ({exc})")
        results.append(("Orin 相机服务 :8765", "BLOCKER", f"不可达 ({exc}) — 需在 Orin 启动独立深度流"))

    try:
        from unitree_sdk2py.go2.video.video_client import VideoClient
        vc = VideoClient()
        vc.SetTimeout(2.0)
        vc.Init()
        code, data = vc.GetImageSample()
        nbytes = len(data) if data else 0
        print(f"  Unitree VideoClient RGB: code={code}, bytes={nbytes}")
        results.append(("Unitree 内置 RGB", "PASS" if code == 0 and nbytes > 0 else "WARN",
                        f"code={code}, bytes={nbytes}"))
    except Exception as exc:
        print(f"  Unitree VideoClient RGB: error={exc}")
        results.append(("Unitree 内置 RGB", "WARN", str(exc)))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iface", default="enp46s0")
    p.add_argument("--domain", type=int, default=0)
    p.add_argument("--orin-host", default="192.168.123.164")
    p.add_argument("--orin-port", type=int, default=8765)
    p.add_argument("--duration", type=float, default=3.0)
    p.add_argument("--onnx", type=Path, default=MODEL)
    args = p.parse_args()

    matrix = []
    matrix.extend(check_network(args.iface, args.orin_host))
    matrix.extend(check_dds(args.iface, args.domain, args.duration, args.onnx))
    matrix.extend(check_cameras(args.orin_host, args.orin_port, args.iface, args.domain))

    print("\n=== [6] Real-Robot Readiness Summary ===")
    for name, status, detail in matrix:
        print(f"  [{status:7s}] {name:20s} | {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
