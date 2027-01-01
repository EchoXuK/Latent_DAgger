#!/usr/bin/env bash
set -euo pipefail

# Fix crashing g1-onboard-teleop.service on Unitree G1 Orin NX when Revo2
# dexterous hands (USB RS-485 1a86:55ec) are absent (fixed rubber hands).
#
# Usage:
#   bash deploy/tools/fix_orin_onboard_service.sh [--camera-only|--disable] [--host unitree@192.168.123.164]
#   bash deploy/tools/fix_orin_onboard_service.sh --patch-file /path/to/g1_onboard_server.py

MODE="camera-only"
HOST="unitree@192.168.123.164"
REMOTE_FILE="/home/unitree/g1-bringup/g1_onboard_server.py"
SERVICE="g1-onboard-teleop.service"
PATCH_FILE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --camera-only) MODE="camera-only"; shift ;;
        --disable) MODE="disable"; shift ;;
        --host) HOST="$2"; shift 2 ;;
        --patch-file) PATCH_FILE="$2"; shift 2 ;;
        -h|--help)
            sed -n '3,10p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

run_patcher() {
    local target="$1"
    python3 - "$target" <<'PYEOF'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
original = text

NULL_CLASS = '''
class NullHandWorker:
    """Fallback stub when BrainCo Revo2 RS-485 hands (1a86:55ec) are absent."""

    def __init__(self, reason: str = "no Revo2 RS-485 ports") -> None:
        self.reason = reason
        self.left_port = None
        self.right_port = None
        self.left_touch_mask = 0
        self.right_touch_mask = 0

    def get_state(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "connected": False,
            "reason": self.reason,
            "primitive_status": {"left": "disabled", "right": "disabled"},
            "left_touch_net": [0, 0, 0, 0, 0],
            "right_touch_net": [0, 0, 0, 0, 0],
            "left_pos_1000": [0] * 6,
            "right_pos_1000": [0] * 6,
            "left_currents": [0] * 6,
            "right_currents": [0] * 6,
        }

    def list_primitives(self) -> Dict[str, Any]:
        return {"ok": True, "connected": False, "primitives": []}

    def command(self, left_1000=None, right_1000=None, speed: int = 350) -> Dict[str, Any]:
        return {"ok": False, "error": f"Revo2 hands unavailable: {self.reason}"}

    def set_primitive(self, side: str = "both", primitive: str = "open", progress: float = 0.0,
                      use_force_hold: bool = True, idle_pose: str = "open",
                      force_scale: float = 1.0) -> Dict[str, Any]:
        return {"ok": False, "error": f"Revo2 hands unavailable: {self.reason}"}

    def calibrate_touch(self, side: str = "both", open_first: bool = True) -> Dict[str, Any]:
        return {"ok": False, "error": f"Revo2 hands unavailable: {self.reason}"}
'''

# 1. Insert NullHandWorker before def main() (idempotent).
if "class NullHandWorker:" not in text:
    anchor = "\ndef main() -> None:\n"
    if anchor not in text:
        raise RuntimeError("Anchor 'def main() -> None:' not found in g1_onboard_server.py")
    text = text.replace(anchor, NULL_CLASS + anchor, 1)

# 2. Wrap Revo2HardwareWorker() instantiation with NullHandWorker fallback (idempotent).
old_init = "    hands = Revo2HardwareWorker()\n"
new_init = (
    "    try:\n"
    "        hands = Revo2HardwareWorker()\n"
    "    except RuntimeError as exc:\n"
    "        print(f\"[G1 Onboard] Revo2 hands unavailable ({exc}); running camera-only NullHandWorker\", flush=True)\n"
    "        hands = NullHandWorker(str(exc))\n"
)
if "NullHandWorker(str(exc))" not in text:
    if old_init not in text:
        raise RuntimeError("Anchor '    hands = Revo2HardwareWorker()' not found in g1_onboard_server.py")
    text = text.replace(old_init, new_init, 1)

# 3. Add raw_depth_only parameter and skip wrist threads when enabled (idempotent).
if "raw_depth_only: bool = False," not in text:
    init_anchor = "        head_height: int = 480,\n"
    init_repl = (
        "        head_height: int = 480,\n"
        "        raw_depth_only: bool = False,\n"
    )
    if init_anchor not in text:
        raise RuntimeError("Anchor 'head_height: int = 480' not found")
    text = text.replace(init_anchor, init_repl, 1)

if "self._raw_depth_only = bool(raw_depth_only)" not in text:
    flag_anchor = "        self._enable_depth = bool(enable_depth) and not self._head_rgb_only\n"
    flag_repl = (
        "        self._raw_depth_only = bool(raw_depth_only)\n"
        "        self._enable_depth = (bool(enable_depth) and not self._head_rgb_only) or self._raw_depth_only\n"
    )
    if flag_anchor not in text:
        raise RuntimeError("Anchor 'self._enable_depth =' not found")
    text = text.replace(flag_anchor, flag_repl, 1)

if "if not self._head_rgb_only and not self._raw_depth_only:" not in text:
    wrist_anchor = "        if not self._head_rgb_only:\n"
    wrist_repl = "        if not self._head_rgb_only and not self._raw_depth_only:\n"
    if wrist_anchor not in text:
        raise RuntimeError("Anchor 'if not self._head_rgb_only:' not found")
    text = text.replace(wrist_anchor, wrist_repl, 1)

# 4. Add _capture_gemini_raw_depth and dispatch from _capture_gemini (idempotent).
RAW_CAPTURE_DISPATCH = '''    def _capture_gemini(self) -> None:
        import pyorbbecsdk as ob

        if self._raw_depth_only:
            self._capture_gemini_raw_depth(ob)
            return

        ctx = _gemini_context(ob)'''

RAW_CAPTURE_METHOD = '''    def _capture_gemini_raw_depth(self, ob: Any) -> None:
        ctx = _gemini_context(ob)
        width, height = self._head_req_w, self._head_req_h
        devices = ctx.query_devices()
        matches = []
        for i in range(devices.get_count()):
            device = devices.get_device_by_index(i)
            info = device.get_device_info()
            if (info.get_vid(), info.get_pid()) == (0x2BC5, 0x0800):
                matches.append(device)
        if len(matches) != 1:
            raise RuntimeError(f"Expected one Gemini 335 (2bc5:0800), found {len(matches)}")
        pipe = ob.Pipeline(matches[0])
        cfg = ob.Config()
        profiles = pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        dp = profiles.get_video_stream_profile(width, height, ob.OBFormat.Y16, 30)
        if dp is None or (dp.get_width(), dp.get_height(), dp.get_format(), dp.get_fps()) != (width, height, ob.OBFormat.Y16, 30):
            raise RuntimeError(f"Missing Gemini 335 depth profile: {width}x{height} Y16 @30")
        cfg.enable_stream(dp)
        K, _ = _gemini_optics(dp)
        pipe.start(cfg)
        try:
            last = time.monotonic()
            prev_us = None
            tag = f"raw_depth:gemini335:{width}x{height}@30fps"
            while self._running:
                if time.monotonic() - last > 3.0:
                    raise TimeoutError("No fresh Gemini 335 depth frames for 3 s")
                fs = pipe.wait_for_frames(500)
                if not fs:
                    continue
                raw = fs.get_depth_frame()
                if not raw:
                    continue
                depth_us = int(raw.get_timestamp_us())
                if prev_us is not None and depth_us <= prev_us:
                    continue
                depth_mm = _depth_mm(raw, height, width)
                if prev_us is None:
                    print(f"[Onboard Camera] {tag} K={K.tolist()}", flush=True)
                prev_us = depth_us
                last = time.monotonic()
                with self._head_cond:
                    self._head_bgr = None
                    self._head_depth_mm = depth_mm
                    self._head_stamps = (None, depth_us)
                    self._head_stream_tag = tag
                    self._head_K = K
                    self._head_last_mono = last
                    self._ts["head_depth"] = time.time()
                    self._head_seq += 1
                    self._head_cond.notify_all()
        finally:
            pipe.stop()

    def _capture_gemini(self) -> None:'''

if "def _capture_gemini_raw_depth(self, ob: Any) -> None:" not in text:
    cap_anchor = "    def _capture_gemini(self) -> None:\n        import pyorbbecsdk as ob\n\n        ctx = _gemini_context(ob)"
    if cap_anchor not in text:
        raise RuntimeError("Anchor 'def _capture_gemini' not found")
    text = text.replace(cap_anchor, RAW_CAPTURE_METHOD.replace("    def _capture_gemini(self) -> None:", RAW_CAPTURE_DISPATCH), 1)

# 5. Add _fresh_depth and update get_depth_png / _head_metadata / health_info / snapshot_payload.
if "def _fresh_depth(self) -> bool:" not in text:
    fresh_anchor = "    def _fresh_head(self) -> bool:\n        return self._head_bgr is not None and time.monotonic() - self._head_last_mono < 1.0"
    fresh_repl = (
        fresh_anchor + "\n\n"
        "    def _fresh_depth(self) -> bool:\n"
        "        return self._head_depth_mm is not None and time.monotonic() - self._head_last_mono < 1.0"
    )
    if fresh_anchor not in text:
        raise RuntimeError("Anchor 'def _fresh_head' not found")
    text = text.replace(fresh_anchor, fresh_repl, 1)

# Update get_depth_png (add if missing, or upgrade _fresh_head() -> _fresh_depth()).
DEPTH_METHOD = '''    def get_depth_png(self) -> Optional[bytes]:
        with self._lock:
            if not self._fresh_depth() or self._head_depth_mm is None:
                return None
            dep = self._head_depth_mm.copy()
        ok, buf = cv2.imencode(".png", dep)
        return buf.tobytes() if ok else None

    def snapshot_payload(self) -> Dict[str, Any]:'''

if "def get_depth_png(self)" not in text:
    snap_anchor = "    def snapshot_payload(self) -> Dict[str, Any]:"
    if snap_anchor not in text:
        raise RuntimeError("Anchor 'def snapshot_payload' not found in g1_onboard_server.py")
    text = text.replace(snap_anchor, DEPTH_METHOD, 1)
else:
    text = text.replace(
        "if not self._fresh_head() or self._head_depth_mm is None:",
        "if not self._fresh_depth() or self._head_depth_mm is None:",
    )

# Update _head_metadata for raw_depth_only.
old_meta = '''            "head_K": self._head_K.tolist() if fresh else None,
            "head_depth_unit": "mm" if depth_us is not None else None,
            "head_depth_aligned_to": "rectified_color" if depth_us is not None else None,'''
new_meta = '''            "head_K": self._head_K.tolist() if (fresh and self._head_K is not None) else None,
            "head_depth_unit": "mm" if depth_us is not None else None,
            "head_depth_aligned_to": ("raw_depth" if self._raw_depth_only else "rectified_color") if depth_us is not None else None,'''
if '"raw_depth" if self._raw_depth_only' not in text:
    if old_meta not in text:
        raise RuntimeError("Anchor '_head_metadata' fields not found")
    text = text.replace(old_meta, new_meta, 1)

# Update health_info to treat _fresh_depth() as fresh in raw_depth_only mode.
if "fresh_depth = self._fresh_depth()" not in text:
    h_idx = text.find("    def health_info(self) -> Dict[str, Any]:")
    s_idx = text.find("    def snapshot_payload(self) -> Dict[str, Any]:", h_idx)
    if h_idx < 0 or s_idx < 0:
        raise RuntimeError("Anchor 'health_info' block not found")
    block = text[h_idx:s_idx]
    for old_line, new_line in (
        ("            fresh = self._fresh_head()",
         "            fresh_rgb = self._fresh_head()\n            fresh_depth = self._fresh_depth()"),
        ("                **self._head_metadata(fresh),",
         "                **self._head_metadata(fresh_rgb or fresh_depth),"),
        ('                "head_rgb_ready": fresh,',
         '                "head_rgb_ready": fresh_rgb,'),
        ('                "head_depth_ready": fresh and self._head_depth_mm is not None,',
         '                "head_depth_ready": fresh_depth,'),
    ):
        if old_line not in block:
            raise RuntimeError(f"Anchor {old_line!r} not found in health_info")
        block = block.replace(old_line, new_line, 1)
    text = text[:h_idx] + block + text[s_idx:]

# Update snapshot_payload to serve ego_depth_png_b64 in raw_depth_only mode.
if "dep = self._head_depth_mm if fresh_depth else None" not in text:
    s_idx = text.find("    def snapshot_payload(self) -> Dict[str, Any]:")
    e_idx = text.find("\nclass NullHandWorker:", s_idx)
    if e_idx < 0:
        e_idx = text.find("\ndef main() -> None:", s_idx)
    if s_idx < 0 or e_idx < 0:
        raise RuntimeError("Anchor 'snapshot_payload' block not found")
    block = text[s_idx:e_idx]
    for old_line, new_line in (
        ("            fresh = self._fresh_head()",
         "            fresh_rgb = self._fresh_head()\n            fresh_depth = self._fresh_depth()"),
        ("            metadata = self._head_metadata(fresh)",
         "            metadata = self._head_metadata(fresh_rgb or fresh_depth)"),
        ("            ego = self._head_bgr if fresh else None",
         "            ego = self._head_bgr if fresh_rgb else None"),
        ("            dep = self._head_depth_mm if fresh else None",
         "            dep = self._head_depth_mm if fresh_depth else None"),
    ):
        if old_line not in block:
            raise RuntimeError(f"Anchor {old_line!r} not found in snapshot_payload")
        block = block.replace(old_line, new_line, 1)
    text = text[:s_idx] + block + text[e_idx:]

# 6. Add lightweight /cameras/depth.png raw 16-bit PNG endpoint (idempotent).
DEPTH_ROUTE = '''                elif path == "/cameras/depth.png":
                    if cams is None:
                        self._reply({"ok": False, "error": "Server started with --hands-only"}, 503)
                    else:
                        png = cams.get_depth_png()
                        if png is None:
                            self._reply({"ok": False, "error": "head_depth warming up (no frame yet)"}, 503)
                        else:
                            self.send_response(200)
                            self.send_header("Content-Type", "image/png")
                            self.send_header("Content-Length", str(len(png)))
                            self.send_header("Cache-Control", "no-store")
                            self.end_headers()
                            self.wfile.write(png)
                elif path == "/cameras/snapshot":'''

if 'path == "/cameras/depth.png"' not in text:
    route_anchor = '                elif path == "/cameras/snapshot":'
    if route_anchor not in text:
        raise RuntimeError("Anchor '/cameras/snapshot' route not found in g1_onboard_server.py")
    text = text.replace(route_anchor, DEPTH_ROUTE, 1)

# 7. Add --raw-depth-only CLI argument and wire it into OnboardCameraHub (idempotent).
if '"--raw-depth-only"' not in text:
    arg_anchor = '    parser.add_argument(\n        "--head-height",'
    arg_repl = (
        '    parser.add_argument(\n'
        '        "--raw-depth-only",\n'
        '        action="store_true",\n'
        '        help="Stream Gemini 335 raw Y16 depth only (no RGB, no D2C alignment, no wrist UVCs)",\n'
        '    )\n'
        '    parser.add_argument(\n        "--head-height",'
    )
    if arg_anchor not in text:
        raise RuntimeError("Anchor '--head-height' CLI arg not found")
    text = text.replace(arg_anchor, arg_repl, 1)

if "raw_depth_only=args.raw_depth_only," not in text:
    cond_anchor = "    if not args.hands_only or args.tri_cameras or args.head_camera:\n"
    cond_repl = "    if not args.hands_only or args.tri_cameras or args.head_camera or args.raw_depth_only:\n"
    if cond_anchor not in text:
        raise RuntimeError("Anchor 'if not args.hands_only or args.tri_cameras or args.head_camera:' not found")
    text = text.replace(cond_anchor, cond_repl, 1)
    ho_anchor = "        head_only = args.hands_only and args.head_camera and not args.tri_cameras\n"
    ho_repl = "        head_only = args.hands_only and args.head_camera and not args.tri_cameras and not args.raw_depth_only\n"
    if ho_anchor in text:
        text = text.replace(ho_anchor, ho_repl, 1)
    ed_anchor = "            enable_depth=not head_only,\n"
    ed_repl = "            enable_depth=(not head_only) or args.raw_depth_only,\n"
    if ed_anchor in text:
        text = text.replace(ed_anchor, ed_repl, 1)
    hh_anchor = "            head_height=args.head_height,\n"
    hh_repl = (
        "            head_height=args.head_height,\n"
        "            raw_depth_only=args.raw_depth_only,\n"
    )
    if hh_anchor not in text:
        raise RuntimeError("Anchor 'head_height=args.head_height,' not found")
    text = text.replace(hh_anchor, hh_repl, 1)

if text != original:
    path.write_text(text, encoding="utf-8")
    print(f"Patched {path}")
else:
    print(f"Already patched: {path}")
PYEOF
    python3 -m py_compile "$target"
}

if [[ -n "$PATCH_FILE" ]]; then
    run_patcher "$PATCH_FILE"
    echo "Local patch and py_compile succeeded: $PATCH_FILE"
    exit 0
fi

if [[ "$MODE" == "disable" ]]; then
    echo "Disabling ${SERVICE} on ${HOST} (interactive SSH/sudo)..."
    ssh -t "$HOST" "sudo systemctl disable --now ${SERVICE} && sudo systemctl reset-failed ${SERVICE} || true; systemctl status ${SERVICE} --no-pager || true"
    exit 0
fi

echo "Patching ${REMOTE_FILE} on ${HOST} for camera-only NullHandWorker + --raw-depth-only..."
PATCH_B64="$(sed -n '/<<'\''PYEOF'\''/,/^PYEOF$/p' "$0" | sed '1d;$d' | base64 -w0)"
ssh -t "$HOST" "set -euo pipefail
cp -n '${REMOTE_FILE}' '${REMOTE_FILE}.bak.before-nullhand'
echo '${PATCH_B64}' | base64 -d > /tmp/patch_g1_onboard.py
python3 /tmp/patch_g1_onboard.py '${REMOTE_FILE}'
rm -f /tmp/patch_g1_onboard.py
python3 -m py_compile '${REMOTE_FILE}'
sudo mkdir -p '/etc/systemd/system/${SERVICE}.d'
printf '[Unit]\nConditionPathExistsGlob=\n[Service]\nExecCondition=\nExecStart=\nExecStart=/home/unitree/miniconda3/envs/g1-sdk311/bin/python -u /home/unitree/g1-bringup/g1_onboard_server.py --port 8765 --hands-only --raw-depth-only\n' | sudo tee '/etc/systemd/system/${SERVICE}.d/camera-only.conf' >/dev/null
sudo systemctl daemon-reload
sudo systemctl restart '${SERVICE}'
sleep 3
systemctl is-active '${SERVICE}'
curl -sf http://127.0.0.1:8765/health && echo
"
