"""Render aligned MuJoCo rollouts, reference and WM forecasts into a film per stage."""
import argparse
import csv
import io
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from blinkmimic.box_carry import CARRY_ASSET, STAGES
from blinkmimic.table_geom import DEFAULT_SLAB, TABLE_PARK, TableSpec, table_boxes


STAGE_LABELS = dict(zip(STAGES, ("接近与抬箱", "持箱移动", "放箱与松手", "行走", "跌倒与起身")))
W, H = 720, 480
TOP, BOTTOM = 114, 94
FPS, HOLD = 25, 15
GREEN, BLUE = (20, 170, 93), (33, 100, 235)
INK, MUTED = (29, 42, 54), (83, 101, 113)
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT = {size: ImageFont.truetype(path, size, index=2) for size, path in
        ((28, BOLD), (25, BOLD), (22, BOLD), (19, REGULAR), (17, REGULAR), (15, REGULAR))}


def make_model(mesh_dir):
    tree = ET.parse(CARRY_ASSET)
    tree.find("compiler").set("meshdir", str(mesh_dir.resolve()))
    visual = ET.SubElement(tree.getroot(), "visual")
    ET.SubElement(visual, "global", offwidth=str(W), offheight=str(H), fovy="39")
    ET.SubElement(visual, "quality", offsamples="2")
    ET.SubElement(visual, "headlight", ambient=".24 .24 .24", diffuse=".40 .40 .40", specular=".07 .07 .07")
    assets = tree.find("asset")
    grid = Image.new("RGB", (512, 512), (205, 212, 217))
    pen = ImageDraw.Draw(grid)
    for px in range(0, 512, 128):
        color = (157, 170, 179) if px == 0 else (182, 193, 200)
        pen.line((px, 0, px, 511), fill=color, width=2)
        pen.line((0, px, 511, px), fill=color, width=2)
    asset = io.BytesIO()
    grid.save(asset, format="PNG")
    ET.SubElement(assets, "texture", name="stage_grid", type="2d", file="stage_grid.png")
    ET.SubElement(assets, "material", name="ground", texture="stage_grid", texuniform="true", texrepeat="1 1",
                  reflectance="0", specular="0", shininess="0")
    world = tree.find("worldbody")
    ET.SubElement(world, "geom", type="plane", size="0 0 .1", group="0", material="ground", contype="1", conaffinity="102", condim="1")
    ET.SubElement(world, "light", pos="0 0 5", dir="-.40 .20 -1", directional="true",
                  diffuse=".33 .32 .31", specular=".09 .09 .09", castshadow="false")
    box = ET.SubElement(world, "body", name="video_box", mocap="true")
    ET.SubElement(box, "geom", name="carton", type="box", group="2", size=".15 .15 .15",
                  rgba=".78 .45 .20 1", contype="4", conaffinity="91", condim="4")
    ET.SubElement(box, "geom", name="tape", type="box", group="0", pos="0 0 .15", size=".02 .15 .002",
                  rgba=".98 .73 .39 1", contype="0", conaffinity="0")
    for i in range(4):
        table = ET.SubElement(world, "body", name=f"support{i}", mocap="true")
        ET.SubElement(table, "geom", type="box", group="0", size=" ".join(map(str, DEFAULT_SLAB)),
                      rgba=".42 .50 .53 1", contype="8", conaffinity="22", condim="1")
        for side in ("left", "right"):
            for axis in ("yaw", "pitch"):
                ET.SubElement(tree.find("contact"), "exclude", body1=f"{side}_wrist_{axis}_link", body2=f"support{i}")
    return mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"),
                                          assets={"stage_grid.png": asset.getvalue()})


class StageView:
    def __init__(self, mesh_dir, elevation):
        self.model = m = make_model(mesh_dir)
        self.data = mujoco.MjData(m)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.elevation = -elevation
        self.box = m.body_mocapid[m.body("video_box").id]
        self.tables = [m.body_mocapid[m.body(f"support{i}").id] for i in range(4)]
        self.box_geom, self.tape = m.geom("carton").id, m.geom("tape").id
        self.scene = mujoco.MjvScene(m, maxgeom=160)
        self.view, self.ghosts = mujoco.MjvOption(), mujoco.MjvOption()
        self.ghosts.geomgroup[:] = (0, 1, 1, 0, 1, 0)
        self.view.geomgroup[:] = (1, 1, 1, 0, 1, 0)
        self.view.sitegroup[:] = self.ghosts.sitegroup[:] = 0
        self.gl = mujoco.GLContext(W, H)
        self.gl.make_current()
        self.context = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_100)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        self.viewport = mujoco.MjrRect(0, 0, W, H)
        self.buffer = np.empty((H, W, 3), np.uint8)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.visual_geoms = np.flatnonzero(np.isin(m.geom_group, [1, 4]))
        self.cam.distance = 2.

    def close(self):
        self.context.free()
        self.gl.free()

    def set_scene(self, scene, initial_pose, tables):
        # Shared, fixed three-quarter view per motion. Turning remains visible against the floor.
        w, x, y, z = initial_pose[3:7]
        heading = np.degrees(np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)))
        self.cam.azimuth = (heading + 180 + 68) % 360
        mujoco.mjv_updateCamera(self.model, self.data, self.cam, self.scene)
        forward = self.scene.camera[0].forward.copy()
        up = self.scene.camera[0].up.copy()
        self.camera_axes = np.stack((np.cross(forward, up), up, forward), axis=1)
        self.has_box = bool(scene[0])
        half = scene[1:4] if self.has_box else np.full(3, .15)
        self.model.geom_size[self.box_geom] = half
        self.model.geom_size[self.tape] = (min(.025, half[0] * .16), half[1] * .99, .0015)
        self.model.geom_pos[self.tape] = (0, 0, half[2] + .0003)
        for geom in (self.box_geom, self.tape):
            self.model.geom_rbound[geom] = np.linalg.norm(self.model.geom_size[geom])
        self.data.mocap_pos[self.tables] = TABLE_PARK
        for k, part, center, half, _ in table_boxes(tables):
            index = k + 2 * (part == "pedestal")
            mocap = self.tables[index]
            g = self.model.body(f"support{index}").geomadr[0]
            self.model.geom_size[g] = half
            self.model.geom_rbound[g] = np.linalg.norm(half)
            self.model.geom_aabb[g, 3:] = half
            self.data.mocap_pos[mocap] = center
            angle = tables.yaw[k] / 2
            self.data.mocap_quat[mocap] = (np.cos(angle), 0, 0, np.sin(angle))

    def layer(self, pose, mask=False):
        d = self.data
        d.qpos[:] = pose[:36]
        d.mocap_pos[self.box] = pose[36:39] if self.has_box else (0, 0, -8)
        d.mocap_quat[self.box] = pose[39:43]
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_camlight(self.model, d)
        mujoco.mjv_updateScene(self.model, d, self.ghosts if mask else self.view, None, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        flags = self.scene.flags
        flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        flags[mujoco.mjtRndFlag.mjRND_FOG] = False
        flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = False
        flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = mask
        flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = mask
        mujoco.mjr_render(self.viewport, self.scene, self.context)
        mujoco.mjr_readPixels(self.buffer, None, self.viewport, self.context)
        if mask:
            # Fewer than 160 scene geoms. The low byte is sufficient for the nonzero silhouette.
            return cv2.compare(self.buffer[::-1, :, 0], 0, cv2.CMP_GT)
        return self.buffer[::-1].copy()

    def picture(self, actual, reference, predicted, target, distance):
        self.cam.lookat[:] = target
        self.cam.distance = distance
        base = self.layer(actual)
        ref, wm = self.layer(reference, mask=True), self.layer(predicted, mask=True)
        # An outer green contour and an inner blue one remain distinct even at identical poses.
        for mask, color, opacity in ((ref, GREEN, .20), (wm, BLUE, .14)):
            tinted = cv2.addWeighted(base, 1 - opacity, np.full_like(base, color), opacity, 0)
            cv2.copyTo(tinted, mask, base)
        outer = cv2.subtract(cv2.dilate(ref, self.kernel), ref)
        inner = cv2.subtract(wm, cv2.erode(wm, self.kernel))
        base[outer != 0] = GREEN
        base[inner != 0] = BLUE
        return base


class Run:
    def __init__(self, path):
        self.meta = dict(np.load(path / "clips.npz"))
        for key in ("real", "forecast", "reference", "steps", "failed"):
            setattr(self, key, np.load(path / (key + ".npy"), mmap_mode="r"))


def select(stages, failed, rng):
    groups = {}
    for stage in STAGES:
        candidates = np.flatnonzero(stages == stage)
        good, bad = candidates[~failed[candidates]], candidates[failed[candidates]]
        nf = min(10, len(bad))
        ns = min(20 - nf, len(good))
        draw = np.r_[rng.choice(good, ns, replace=False), rng.choice(bad, nf, replace=False)]
        groups[stage] = rng.permutation(draw)
    return groups


def angles(view, run, clip, half):
    start = run.meta["starts"][clip]
    frames = slice(start, start + run.steps[clip] + 1)
    poses = [run.real[frames], run.reference[frames], run.forecast[frames]]
    # Bound every visual mesh of all three robots. Pelvis-only framing clips the hands in get-ups.
    meshes = view.visual_geoms
    rad = view.model.geom_rbound[meshes].astype(np.float32)
    radii = np.r_[rad, np.linalg.norm(half)] if half is not None else rad
    centers = np.empty((len(poses[0]), len(poses), len(radii), 3), dtype=np.float32)
    for i, trajectory in enumerate(poses):
        for t, p in enumerate(trajectory):
            view.data.qpos[:] = p[:36]
            mujoco.mj_kinematics(view.model, view.data)
            centers[t, i, :len(rad)] = view.data.geom_xpos[meshes]
        if half is not None:
            centers[:, i, -1] = trajectory[:, 36:39]
    radii = radii[None, None, :, None]
    lower = (centers[..., :2] - radii).min((1, 2))
    upper = (centers[..., :2] + radii).max((1, 2))
    xy = (upper + lower) / 2
    z = np.clip(poses[0][:, 2] * .5 + .18, .32, .64)
    target = np.column_stack((xy, z))
    cam = (centers - target[:, None, None]) @ view.camera_axes
    extent = np.tan(np.deg2rad(view.model.vis.global_.fovy * .5)) * .88
    constraint = (np.abs(cam[..., :2]) + radii) / (extent * np.array([W/H, 1.]))
    distance = np.maximum(1.7, (constraint - cam[..., 2:3] + radii).max((1, 2, 3)))
    return target, distance


def caption(image, xy, string, size, color=INK):
    ImageDraw.Draw(image).text(xy, string, font=FONT[size], fill=color, anchor="lm")


def template(stage, number, total, name, left, right, has_box, right_failed, elevation, final=None, scores=None):
    runs = (left, right) if final is None else (left, right, final)
    width = W * len(runs)
    sheet = Image.new("RGB", (width, TOP + H + BOTTOM), (247, 248, 246))
    d = ImageDraw.Draw(sheet)
    d.rectangle((0, 0, width, 42), fill=(29, 42, 53))
    caption(sheet, (22, 20), STAGE_LABELS[stage], 25, (248, 250, 251))
    caption(sheet, (222, 21), f"{number:02d} / {total:02d}    {name.split('/')[-1]}", 17, (204, 215, 222))
    anchor = "右侧" if final is None else "最佳 A "
    caption(sheet, (width - 397, 21), anchor + ("失败样本" if right_failed else "成功样本"), 17, (230, 238, 241))
    caption(sheet, (width - 177, 21), f"{elevation:g}° 俯视跟踪  ·  1×", 17, (230, 238, 241))
    labels = ("BlinkMimic 强基线", "三路潜变量策略") if final is None else (
        "BlinkMimic 强基线 B", "本体直连 A · 已测最佳", "本体直连 A · 末轮")
    for i, (label, run) in enumerate(zip(labels, runs)):
        x = i * W + 22
        caption(sheet, (x, 66), label, 25)
        wm_source = "（同次训练末轮）" if run.meta["world_iteration"] != run.meta["actor_iteration"] else ""
        caption(sheet, (x, 96), f"策略 #{int(run.meta['actor_iteration']):,}    ·    WM #{int(run.meta['world_iteration']):,}{wm_source}", 17, MUTED)
        if scores is None and final is None:
            mark = ("97.6%", "84.2%")[i]
            caption(sheet, (x + W - 180, 76), f"历史全库  {mark}", 17, MUTED)
        else:
            n = len(run.meta["names"])
            count = scores[i] if scores is not None else int((~run.failed).sum())
            source = "全库" if scores is not None else "录制"
            caption(sheet, (x + W - 240, 76), f"{source}  {count:,}/{n:,}  ({count/n:.1%})", 17, MUTED)
    y = TOP + H + 65
    for x, color, label in ((22, INK, "机器人本体"), (205, GREEN, "参考虚影"),
                            (388, BLUE, f"WM 预测虚影  ·  {int(right.meta['horizon'])} 步 / {int(right.meta['horizon']) * .02:.2f} s")):
        d.rounded_rectangle((x, y-6, x+15, y+6), radius=3, fill=color)
        caption(sheet, (x + 24, y), label, 17)
    d.line((0, TOP + H + 45, width, TOP + H + 45), fill=(214, 223, 225))
    for edge in range(W, width, W):
        d.line((edge, 43, edge, TOP - 1), fill=(205, 215, 219))
    if has_box:
        d.rounded_rectangle((W + 22, y - 6, W + 37, y + 6), radius=3, fill=(176, 113, 53))
        caption(sheet, (W + 47, y), "箱体  ·  尺寸、姿态与支撑面来自本条动作", 17, MUTED)
    else:
        caption(sheet, (W + 22, y), "原始动作无箱体", 17, MUTED)
    if final is right:
        caption(sheet, (2 * W + 22, y), "最佳与末轮为同一检查点", 17, MUTED)
    return np.asarray(sheet).copy()


def timeline(end):
    ticks = list(range(0, end + 1, 2))
    if ticks[-1] != end:
        ticks.append(end)
    return ticks


def add_chapters(video, final, rows, anchor="右侧"):
    # H.264 frames are stream-copied. Chapter boundaries use the output frame clock.
    with tempfile.TemporaryDirectory(dir=final.parent) as folder:
        metadata = Path(folder) / "chapters.txt"
        tagged = Path(folder) / final.name
        parts = [";FFMETADATA1"]
        for _, index, name, t0, t1, _, success, *_ in rows:
            status = "成功" if success else "失败"
            parts.append(f"[CHAPTER]\nTIMEBASE=1/{FPS}\nSTART={round(t0*FPS)}\nEND={round(t1*FPS)}\ntitle={index:02}  {anchor}{status}  {name.split('/')[-1]}")
        metadata.write_text("\n".join(parts) + "\n", encoding="utf-8")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-f", "ffmetadata",
                        "-i", str(metadata), "-map", "0:v", "-map_chapters", "1", "-c", "copy",
                        "-movflags", "+faststart", str(tagged)], check=True)
        tagged.replace(final)
    video.unlink()


def compose(sheet, panels, runs, clip, times, playing, reference_steps):
    image = sheet.copy()
    for side, (panel, run, step) in enumerate(zip(panels, runs, times)):
        x = side * W
        image[TOP:TOP + H, x:x + W] = panel
        progress = min(1., step / reference_steps)
        cv2.line(image, (x, TOP + H - 2), (x + W - 1, TOP + H - 2), (200, 209, 213), 3)
        cv2.line(image, (x, TOP + H - 2), (x + int((W - 1) * progress), TOP + H - 2), (67, 105, 122), 3)
    for edge in range(W, W * len(runs), W):
        image[TOP:TOP + H, edge-1:edge+1] = (190, 201, 207)
    pil = Image.fromarray(image)
    y = TOP + H + 21
    for side, (run, step) in enumerate(zip(runs, times)):
        x = side * W + 22
        ended = playing >= run.steps[clip]
        state, color = "播放中", MUTED
        if ended:
            state, color = ("提前终止 · 定格", (173, 66, 38)) if run.failed[clip] else ("完整通过", (24, 119, 77))
        caption(pil, (x, y), state, 19, color)
        caption(pil, (x + 235, y), f"{step / 50:6.2f} s   /   参考全长  {reference_steps / 50:.2f} s", 17, MUTED)
    return pil


def render_group(view, runs, ids, stage, output, preview=False, scores=None):
    left, right = runs[:2]
    meta = right.meta
    final = output / (stage + ".mp4")
    partial = final.with_suffix(".partial.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W * len(runs)}x{TOP + H + BOTTOM}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
           "-threads", "5", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)]
    rows, written = [], 0
    encoder = None if preview else subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for number, clip in enumerate(ids, 1):
            name = str(meta["names"][clip])
            start, ref_steps = int(meta["starts"][clip]), int(meta["lengths"][clip]) - 1
            scene = meta["scenes"][clip]
            view.set_scene(scene, right.reference[start], TableSpec.from_record(meta, clip))
            camera = {run: angles(view, run, clip, scene[1:4] if scene[0] else None) for run in dict.fromkeys(runs)}
            last = [int(run.steps[clip]) for run in runs]
            end = max(last)
            sheet = template(stage, number, len(ids), name, left, right, bool(scene[0]), right.failed[clip],
                             -view.cam.elevation, final=runs[2] if len(runs) == 3 else None, scores=scores)
            ticks = [min(end, max(2, min(last) // 2))] if preview else timeline(end)
            old, panels = {}, {}
            print(f"{stage} {number}/{len(ids)} {name} frames={len(ticks)}", flush=True)
            for step in ticks:
                times = [min(step, t) for t in last]
                # Active panels share the zoom. Each ended panel holds its terminal framing.
                zoom = max(camera[run][1][t] for run, t in zip(runs, times))
                for run, t in zip(runs, times):
                    if t == old.get(run):
                        continue
                    k = start + t
                    panels[run] = view.picture(run.real[k], run.reference[k], run.forecast[k], camera[run][0][t], zoom)
                    old[run] = t
                image = compose(sheet, [panels[run] for run in runs], runs, clip, times, step, ref_steps)
                if preview:
                    image.save(output / (stage + ".png"))
                    return
                payload = image.tobytes()
                encoder.stdin.write(payload)
            for _ in range(HOLD):
                encoder.stdin.write(payload)
            count = len(ticks) + HOLD
            rows.append((stage, number, name, written / FPS, (written + count) / FPS,
                         *(int(not run.failed[clip]) for run in runs), *(t/50 for t in last), ref_steps/50))
            written += count
    finally:
        if encoder is not None:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"ffmpeg failed for {stage}")
    add_chapters(partial, final, rows, anchor="最佳 A " if len(runs) == 3 else "右侧")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--final", type=Path, help="append the last policy as a third column; select clips by the middle policy")
    p.add_argument("--success-counts", type=int, nargs="+", help="formal full-library successes in column order")
    p.add_argument("--mesh-dir", type=Path, default=CARRY_ASSET.parent / "meshes")
    p.add_argument("--elevation", type=float, default=45, help="downward tracking angle from horizontal, in degrees")
    p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    paths = [a.left.resolve(), a.right.resolve()]
    if a.final:
        paths.append(a.final.resolve())
    recordings = {path: Run(path) for path in dict.fromkeys(paths)}
    runs = [recordings[path] for path in paths]
    for run in runs[1:]:
        for key in ("names", "stages", "starts", "lengths", "scenes", "horizon"):
            if not np.array_equal(runs[0].meta[key], run.meta[key]):
                raise ValueError(f"Rollout mismatch: {key}")
    if a.success_counts is not None and (len(a.success_counts) != len(runs)
                                         or any(not 0 <= n <= len(runs[0].failed) for n in a.success_counts)):
        p.error("provide one full-library success count per column")
    a.output.mkdir(parents=True, exist_ok=True)
    selected = select(runs[1].meta["stages"], runs[1].failed, np.random.default_rng(a.seed))
    if not 0 < a.elevation <= 90:
        p.error("--elevation must be between 0 and 90 degrees")
    view = StageView(a.mesh_dir, a.elevation)
    try:
        for stage, ids in selected.items():
            if a.stage and a.stage != stage:
                continue
            rows = render_group(view, runs, ids, stage, a.output, a.preview, a.success_counts)
            if rows:
                csv_path = a.output / (stage + ".csv")
                pending = csv_path.with_suffix(".csv.tmp")
                with pending.open("w", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    columns = ("baseline", "best", "final") if a.final else ("baseline", "new")
                    w.writerow(("stage", "number", "clip", "video_from_s", "video_to_s",
                                *(c + "_success" for c in columns), *(c + "_end_s" for c in columns), "reference_s"))
                    w.writerows(rows)
                pending.replace(csv_path)
    finally:
        view.close()


if __name__ == "__main__":
    main()
