"""MuJoCo rendering with application-owned GLFW input and no simulator shortcuts."""
from contextlib import contextmanager
import math
from queue import Queue, Empty
from threading import Event, Thread

import glfw
import mujoco as mj


def _key_name(code):
    if code in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
        return "ENTER"
    if code in (glfw.KEY_KP_ADD, glfw.KEY_KP_SUBTRACT):
        return "+" if code == glfw.KEY_KP_ADD else "-"
    if glfw.KEY_KP_0 <= code <= glfw.KEY_KP_9:
        return str(code - glfw.KEY_KP_0)
    if 32 <= code <= 126:
        return chr(code).upper()
    return None


class FollowCamera:
    """Move the user's orbit and pan with the G1, keeping the horizon level."""
    def __init__(self, sim, cam):
        self.data, self.cam = sim.d, cam
        self.pelvis = sim.m.body("pelvis").id
        settings = sim.cfg.get("viewer_camera", {})
        self.time = sim.d.time
        self.xy = sim.d.qpos[:2].copy()
        self.yaw = self.heading()
        ahead = settings.get("lookahead", .4)
        mj.mjv_defaultFreeCamera(sim.m, cam)
        cam.distance = settings.get("distance", 2.75)
        cam.elevation = settings.get("elevation", -42.)
        cam.azimuth = settings.get("azimuth", -40.) + math.degrees(self.yaw)
        cam.lookat[:] = (self.xy[0] + ahead*math.cos(self.yaw),
                         self.xy[1] + ahead*math.sin(self.yaw), .52)

    def heading(self):
        rot = self.data.xmat[self.pelvis]
        return math.atan2(rot[3], rot[0])

    def update(self):
        dt = self.data.time - self.time
        self.time = self.data.time
        if dt == 0 or self.cam.type != mj.mjtCamera.mjCAMERA_FREE:
            return
        # Smooth gait sway in simulation time. A reset rewinds time, so snap
        # to the new pose instead of flying back through the old scene.
        pos_gain = 1. if dt < 0 else -math.expm1(-dt/.12)
        yaw_gain = 1. if dt < 0 else -math.expm1(-dt/.22)
        turn = yaw_gain * math.remainder(self.heading() - self.yaw, math.tau)
        dx, dy = self.cam.lookat[:2] - self.xy
        self.xy += pos_gain * (self.data.qpos[:2] - self.xy)
        self.yaw += turn
        c, s = math.cos(turn), math.sin(turn)
        # Transform the existing view, including any mouse adjustments.
        self.cam.lookat[:2] = (self.xy[0] + c*dx - s*dy, self.xy[1] + s*dx + c*dy)
        self.cam.azimuth += math.degrees(turn)


class ControlViewer:
    def __init__(self, window, sim, keyboard, controller):
        self.window, self.sim = window, sim
        self.keyboard, self.controller = keyboard, controller
        self.cam, self.opt = mj.MjvCamera(), mj.MjvOption()
        self.reset_camera()
        self.cursor = glfw.get_cursor_pos(window)
        self.show_hud = True
        glfw.set_key_callback(window, self.key)
        glfw.set_window_focus_callback(window, self.focus)
        glfw.set_cursor_pos_callback(window, self.drag)
        glfw.set_scroll_callback(window, self.scroll)

        # Only the main thread touches live physics data or polls GLFW.
        # A slow GPU can drop a frame without stalling the 500 Hz watchdog.
        self.spare = Queue()
        for _ in range(2):
            self.spare.put(mj.MjvScene(sim.m, maxgeom=2048))
        self.frames = Queue()
        self.ready = Event()
        self.error = None
        self.thread = Thread(target=self.render, name="sim2sim-render")

    def reset_camera(self):
        self.follow = FollowCamera(self.sim, self.cam)

    def key(self, window, code, scancode, action, mods):
        if action == glfw.REPEAT:
            return
        if action == glfw.PRESS:
            if mods & (glfw.MOD_ALT | glfw.MOD_CONTROL | glfw.MOD_SUPER):
                return
            if code == glfw.KEY_BACKSPACE:
                self.reset_camera()
                return
            if code == glfw.KEY_F1:
                self.show_hud = not self.show_hud
                return
        name = _key_name(code)
        if name is not None:
            self.keyboard.window_key(name, action == glfw.PRESS)

    def focus(self, window, focused):
        if not focused:
            self.keyboard.release_window()

    def drag(self, window, x, y):
        dx, dy = x-self.cursor[0], y-self.cursor[1]
        self.cursor = x, y
        mouse = mj.mjtMouse
        shift = glfw.get_key(window, glfw.KEY_LEFT_SHIFT) or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT)
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT):
            action = mouse.mjMOUSE_MOVE_H if shift else mouse.mjMOUSE_MOVE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT):
            action = mouse.mjMOUSE_ROTATE_H if shift else mouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE):
            action = mouse.mjMOUSE_ZOOM
        else:
            return
        height = max(1, glfw.get_window_size(window)[1])
        mj.mjv_moveCamera(self.sim.m, action, dx/height, dy/height, self.cam)

    def scroll(self, window, dx, dy):
        mj.mjv_moveCamera(self.sim.m, mj.mjtMouse.mjMOUSE_ZOOM, 0., .05*dy, self.cam)

    def overlay(self):
        if not self.show_hud:
            return "", ""
        source = self.controller if self.controller is not None else self.sim
        status = f"{self.sim.gantry.state}    {source.display_status}".rstrip()
        status = status.replace(" LOCK ", "\nLOCK ")
        scene_info = getattr(self.sim, "display_scene_info", "")
        if scene_info:
            status = f"{status}\n{scene_info}"
        if not self.keyboard.enabled:
            return status, ""
        x, y, yaw = self.controller.manager.hold_speed if self.controller is not None else self.sim.display_speed
        hands = ""
        if self.controller is not None and getattr(self.controller, "hand_distance", None) is not None:
            hands = f"  H={self.controller.hand_distance:.2f}m"
        return status, (f"W/S   {x:.2f} m/s      U +   J -\n"
                        f"A/D   {y:.2f} m/s      I +   K -\n"
                        f"Q/E   {yaw:.2f} rad/s    +     -\n"
                        f"L  Reset   N  Box   M  Table   F1  Hide{hands}")

    def is_running(self):
        glfw.poll_events()
        if self.error:
            raise RuntimeError("MuJoCo rendering failed") from self.error
        return not glfw.window_should_close(self.window)

    def sync(self):
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height:
            return
        try:
            scene = self.spare.get_nowait()
        except Empty:
            return
        self.follow.update()
        mj.mjv_updateScene(self.sim.m, self.sim.d, self.opt, None, self.cam,
                           mj.mjtCatBit.mjCAT_ALL, scene)
        # Lift the contrast of the dark G1 meshes in the display only.
        if scene.nlight and scene.lights[0].headlight:
            scene.lights[0].ambient[:] = .32
            scene.lights[0].diffuse[:] = .68
        self.frames.put((scene, width, height, self.overlay()))

    def render(self):
        context = None
        try:
            glfw.make_context_current(self.window)
            glfw.swap_interval(0)
            context = mj.MjrContext(self.sim.m, mj.mjtFontScale.mjFONTSCALE_150)
            self.ready.set()
            while (frame := self.frames.get()) is not None:
                scene, width, height, (status, speeds) = frame
                rect = mj.MjrRect(0, 0, width, height)
                mj.mjr_render(rect, scene, context)
                self.spare.put(scene)
                for pos, text in ((mj.mjtGridPos.mjGRID_TOPLEFT, status),
                                  (mj.mjtGridPos.mjGRID_BOTTOMLEFT, speeds)):
                    if text:
                        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, pos, rect, text, "", context)
                glfw.swap_buffers(self.window)
        except Exception as exc:
            self.error = exc
        finally:
            self.ready.set()
            if context is not None:
                context.free()
            glfw.make_context_current(None)


@contextmanager
def control_viewer(sim, keyboard, controller=None):
    if not glfw.init():
        raise RuntimeError("Cannot open GLFW display. Use --headless for terminal-only control.")
    window = None
    try:
        mode = glfw.get_video_mode(glfw.get_primary_monitor())
        width, height = mode.size if mode else (1440, 900)
        window = glfw.create_window(min(1280, int(width*.8)), min(800, int(height*.8)),
                                    "G1 Sim2Sim | MuJoCo", None, None)
        if not window:
            raise RuntimeError("Cannot create the MuJoCo control window")
        view = ControlViewer(window, sim, keyboard, controller)
        view.thread.start()
        try:
            view.ready.wait()
            view.is_running()
            yield view
        finally:
            view.frames.put(None)
            view.thread.join()
    finally:
        if window:
            glfw.destroy_window(window)
        glfw.terminate()


class NativeViewer:
    """Update the shared camera under the native viewer's render lock."""
    def __init__(self, sim, handle):
        self.handle = handle
        self.cam, self.opt = handle.cam, handle.opt
        with handle.lock():
            self.follow = FollowCamera(sim, self.cam)

    def is_running(self):
        return self.handle.is_running()

    def sync(self):
        with self.handle.lock():
            self.follow.update()
        self.handle.sync()


@contextmanager
def native_viewer(sim):
    from mujoco.viewer import launch_passive
    with launch_passive(sim.m, sim.d) as handle:
        yield NativeViewer(sim, handle)
