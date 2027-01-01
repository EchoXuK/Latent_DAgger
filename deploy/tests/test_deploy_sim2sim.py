"""Contract and closed-loop tests. Use only the trusted repo checkpoint for parity."""
import ast
from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np

from deploy.config import (ROOT, MODEL, config, G1_JOINT_NAMES, MOTORS,
                           KP, KD, Q0, SCALE, MODES)
from deploy.controller.command_manager import (
    CommandManager, APPROACH_LIFT, CARRY_MOVE, FREE_MOVE, LOWER_PLACE, LIMIT,
)
from deploy.controller.fsm import Controller
from deploy.controller.keyboard_input import Keyboard
from deploy.controller.onnx_runner import OnnxRunner, proprioception
from deploy.controller.safety import damping
from deploy.controller.zero_lock import ZeroLock
from deploy.controller.g1_deploy_onnx import Heartbeat, StateWatchdog, hud
from deploy.protocol.messages import ContactState, DepthFrame, LowCmd, SimControlMsg
from deploy.protocol.transport import InProcBridge, SocketLoopbackBridge, encode, decode, HEADER
from deploy.sim.depth_sensor import clean_depth, GROUP, NEAR, SENSOR_NEAR
from deploy.sim.run_sim_loop import Simulator, Watchdog
from deploy.sim.scene_builder import placements

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
TRANSITIONS = ["PASSIVE", "LOCK_DEFAULT_POSE", "POLICY_ACTIVE", "ESTOP"]


# Only the pinned pre-Option-A archive uses its own metadata for admission.
# Controller, simulator and command scaling still use the installed configuration.
ARCHIVE = "f5a1b81faebc954a410433b1ec428162effe450a1440de773404a2f42619999e"


def archive_motors():
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != ARCHIVE:
        return MOTORS
    import onnxruntime as ort
    meta = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map
    return {k: np.asarray(json.loads(meta[k])) for k in MOTORS}


RUNNER_SETUP = ("from deploy.tests.test_deploy_sim2sim import archive_motors; "
                "import deploy.controller.onnx_runner as runner; runner.MOTORS = archive_motors(); ")


class DeployTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("deploy.controller.onnx_runner.MOTORS", archive_motors()):
            cls.runner = OnnxRunner()
        cls.sim = Simulator(config())
        cls.temp = tempfile.TemporaryDirectory(dir=ROOT)
        cls.addClassCleanup(cls.temp.cleanup)

    def setUp(self):
        self.sim.reset()
        self.runner.reset()

    def test_onnx_export_parity(self):
        from deploy.export.export_student_onnx import verify, load, CHECKPOINT
        session = self.runner.session
        meta = session.get_modelmeta().custom_metadata_map
        required = """joint_names default_joint_pos joint_stiffness joint_damping effort_limit
            action_scale armature control_dt hist body_dim cmd_dim camera_mount_pos camera_mount_quat
            camera_fov_xy sensor_near sensor_far source_ckpt iteration tri_variant predict_rel_root
            depth_crop_pad depth_raw_hw depth_out_hw""".split()
        self.assertFalse(set(required)-meta.keys())
        self.assertEqual(json.loads(meta["joint_names"]), G1_JOINT_NAMES)
        for key in MOTORS:
            values = np.array(json.loads(meta[key]))
            self.assertEqual(values.shape, (29,))
            self.assertTrue(np.isfinite(values).all())
        self.assertAlmostEqual(np.linalg.norm(json.loads(meta["camera_mount_quat"])), 1., places=4)
        self.assertEqual(len(json.loads(meta["camera_mount_pos"])), 3)
        self.assertEqual(float(meta["control_dt"]), .02)
        self.assertEqual(meta["tri_variant"], "direct_body_p2")
        self.assertEqual(json.loads(meta["depth_raw_hw"]), [27, 48])
        io = session.get_inputs()+session.get_outputs()
        self.assertEqual([a.name for a in io], ["body_history", "depth_image", "command", "alpha_d",
                                                "actions", "latent_z_b"])
        self.assertEqual([a.shape for a in io], [[1, 10, 93], [1, 1, 18, 32], [1, 10], [1, 1],
                                                 [1, 29], [1, 256]])
        self.assertTrue(all(a.type == "tensor(float)" for a in io))
        p, iteration = load(CHECKPOINT)
        self.assertEqual(iteration, int(meta["iteration"]))
        self.assertLess(verify(p, MODEL).max(), 1e-5)
        subprocess.run([sys.executable, "-B", "-c",
                        RUNNER_SETUP + "import sys, deploy.run_sim2sim as r; r.OnnxRunner(); "
                        "assert 'torch' not in sys.modules and 'blinkmimic' not in sys.modules"],
                       check=True, cwd=ROOT.parent)

    def test_scene_physics_contract(self):
        from deploy.export.export_student_onnx import training_contract
        names, reference = training_contract()
        self.assertEqual(G1_JOINT_NAMES, names)
        arms, efforts = reference["armature"], reference["effort_limit"]
        for key, expected in reference.items():
            np.testing.assert_allclose(MOTORS[key], expected, rtol=1e-9)
        for mode, hz in MODES.items():
            sim = self.sim if hz == 500 else Simulator(dict(config(), physics_mode=mode))
            m = sim.m
            self.assertEqual(m.nu, 29)
            self.assertEqual(m.nkey, 0)
            self.assertEqual(m.opt.timestep, 1/hz)
            self.assertEqual(sim.decimation, hz//50)
            self.assertEqual((m.opt.integrator, m.opt.cone, m.opt.solver, m.opt.iterations,
                              m.opt.ls_iterations, m.opt.tolerance),
                             (mj.mjtIntegrator.mjINT_IMPLICITFAST, mj.mjtCone.mjCONE_PYRAMIDAL,
                              mj.mjtSolver.mjSOL_NEWTON, 100, 50, 1e-6))
            self.assertEqual([m.joint(i).name for i in m.actuator_trnid[:, 0]], names)
            np.testing.assert_array_equal(m.dof_armature[6:35], arms)
            np.testing.assert_allclose(m.actuator_ctrlrange if hz == 500 else m.actuator_forcerange,
                                       np.stack((-efforts, efforts), 1))
            robot = (m.geom_bodyid > 0) & (m.geom_bodyid < m.body("box").id) & (
                (m.geom_contype | m.geom_conaffinity) != 0)
            self.assertGreater(robot.sum(), 10)
            for i in np.flatnonzero(robot):
                name = m.geom(i).name
                expected = ((16, 30) if "foot_body" in name else (32, 1) if "foot_sphere" in name
                            else (64, 71) if "hand_box" in name else (2, 95))
                self.assertEqual((m.geom_contype[i], m.geom_conaffinity[i]), expected)
            for name, bits in zip(("ground", "box_geom", "pickup_table_geom", "place_table_geom"),
                                  ((1, 102), (4, 91), (8, 22), (8, 22))):
                i = m.geom(name).id
                self.assertEqual((m.geom_contype[i], m.geom_conaffinity[i]), bits)
                np.testing.assert_allclose(m.geom_friction[i], [1, .005, .0001])
            self.assertEqual(m.body("box").mass[0], 2)
            self.assertEqual(m.geom("box_geom").condim[0], 4)
            np.testing.assert_allclose(m.geom_size[m.geom("box_geom").id], [.10, .10, .10])
            np.testing.assert_allclose(sim.d.qpos[36:39], [.7, 0, .53])
            np.testing.assert_allclose(sim.d.mocap_pos, [[.7, 0, .415], [1.8, 0, .445], [.7, 0, .2], [1.8, 0, .215]])
            sim.d.qvel[6:35] = .5
            for c in (LowCmd(Q0+.02, KP, KD, np.full(29, .1), np.full(29, .2)),
                      LowCmd(Q0, np.zeros(29), np.full(29, 2.)), damping()):
                sim.actuate(c)
                mj.mj_forward(m, sim.d)
                expected = c.kp*(c.q_des-Q0)+c.kd*(c.dq_des-.5)+c.tau_ff
                np.testing.assert_allclose(sim.d.actuator_force, expected, atol=1e-8)
        self.assertEqual(placements("floor_box")[0], [.7, 0, .10])
        self.assertEqual(placements("empty")[1], [100, 100, -5])

    def test_cpu_depth_sensor(self):
        from deploy.export.export_student_onnx import reference_depth
        sensor, d = self.sim.sensor, self.sim.d
        from blinkmimic import camera_spec
        rays, mount = camera_spec.camera_rays()
        np.testing.assert_array_equal(sensor.rays, rays)
        np.testing.assert_array_equal(sensor.mount, mount)
        frame = sensor.capture(d)
        np.testing.assert_allclose(sensor.origin, d.xpos[sensor.torso] +
                                   d.xmat[sensor.torso].reshape(3, 3) @ camera_spec.MOUNT_POS)
        self.assertTrue(frame.box_visible and frame.table_visible and frame.pickup_visible)
        self.assertAlmostEqual(frame.place_table_height, .56)
        self.assertEqual(frame.image.shape, (1, 1, 18, 32))
        self.assertEqual(frame.image.dtype, np.float32)
        self.assertTrue(0 <= frame.image.min() <= frame.image.max() <= 1)
        self.assertFalse(np.shares_memory(sensor.model.geom_group, self.sim.m.geom_group))
        # Hull duplicates were removed. The sensor still suppresses duplicate visuals if supplied.
        np.testing.assert_array_equal(sensor.model.geom_group, self.sim.m.geom_group)
        meters, ids = sensor.raw(d)
        # Independent optical-center reference, with a distinct origin per ray.
        for i, direction in enumerate(sensor.rays @ sensor.rotation.T):
            start = sensor.origin+NEAR*direction
            hit = np.empty(1, np.int32)
            dist = mj.mj_ray(sensor.model, d, start, direction, GROUP, True, -1, hit)
            forward = sensor.rays[i, 0]
            if dist >= 0 and sensor.model.geom_bodyid[hit[0]] == sensor.torso and (dist+NEAR)*forward < SENSOR_NEAR:
                dist = mj.mj_ray(sensor.model, d, start, direction, GROUP, True, sensor.torso, hit)
            self.assertAlmostEqual(meters.flat[i], (dist+NEAR)*forward if dist >= 0 else 1e6, places=5)
        self.assertFalse(np.any((sensor.model.geom_bodyid[ids] == sensor.torso) & (meters < SENSOR_NEAR)))
        for pixels in (meters, np.random.default_rng(0).uniform(-1, 3, (27, 48))):
            np.testing.assert_allclose(clean_depth(pixels), reference_depth(pixels), rtol=0, atol=2e-6)

    def test_dependency_isolation(self):
        for path in [ROOT/"run_sim2sim.py", ROOT/"config.py",
                     *(p for folder in ("sim", "controller", "protocol") for p in (ROOT/folder).rglob("*.py"))]:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    for name in names:
                        self.assertNotIn(name.split(".")[0], ("torch", "blinkmimic"), path)

    def test_socket_framing_and_heartbeat(self):
        # Exercise stream parsing independently of network permissions.
        stream = SocketLoopbackBridge.__new__(SocketLoopbackBridge)
        stream.buf, stream._tx, stream.sock = bytearray(), bytearray(), Mock()
        packet = HEADER.pack(2)+b"KO"
        stream.sock.send.return_value = len(packet)
        stream.send(SimControlMsg("O"))
        stream.sock.send.assert_called_once_with(packet)
        stream.sock.recv.side_effect = [packet[:2], packet[2:5], packet[5:]+packet,
                                        BlockingIOError(), HEADER.pack(9999999)]
        self.assertIsNone(stream.recv())
        self.assertIsNone(stream.recv())
        self.assertEqual(stream.recv().key, "O")
        self.assertEqual(stream.recv().key, "O")
        self.assertIsNone(stream.recv())
        with self.assertRaises(ValueError):
            stream.recv()
        # Partial writes on SOCK_STREAM must buffer instead of breaking framing.
        sent_chunks = []
        tx_calls = 0
        stream.buf = bytearray()
        stream._tx = bytearray()
        state = self.sim.observe(True)

        def partial_write(buf):
            nonlocal tx_calls
            tx_calls += 1
            if tx_calls == 1:
                n = max(1, len(buf)//2)
                sent_chunks.append(bytes(buf[:n]))
                return n
            if tx_calls == 2:
                raise BlockingIOError()
            sent_chunks.append(bytes(buf))
            return len(buf)

        stream.sock.send.side_effect = partial_write
        stream.send(state)
        self.assertTrue(len(stream._tx) > 0)
        with self.assertRaises(BlockingIOError):
            stream.send(self.sim.observe(False))
        self.assertTrue(stream.flush(0.))
        stream.sock.recv.side_effect = [b"".join(sent_chunks)]
        decoded = stream.recv()
        self.assertEqual(encode(decoded), encode(state))
        stream.sock.send.side_effect = [0]
        with self.assertRaises(ConnectionError):
            stream.send(damping())
        link = InProcBridge()
        with Heartbeat(link, config()) as beat:
            beat.publish(damping(), ["8"])
            self.assertEqual(self.receive(link).key, "8")
            for _ in range(2):
                np.testing.assert_allclose(self.receive(link).kd, 1.5*KD)

    def test_state_and_depth_heartbeat(self):
        no_image, image = self.sim.observe(False), self.sim.observe(True)
        watch = StateWatchdog(.060)
        self.assertIsNone(watch.fault(100.))
        watch.observe(100., no_image)
        self.assertIsNone(watch.fault(100.))
        watch.observe(100.020, image)
        self.assertIsNone(watch.fault(100.020))
        self.assertEqual(watch.fault(100.081), "state heartbeat")
        # A fresh state cannot mask a missing or stalled depth stream.
        for first in (no_image, image):
            watch = StateWatchdog(.060)
            watch.observe(100., first)
            for tick in range(1, 13):
                now = 100.+tick*.02
                watch.observe(now, no_image)
                self.assertIsNone(watch.fault(now))
            watch.observe(100.26, no_image)
            self.assertEqual(watch.fault(100.26), "depth heartbeat")
            watch.observe(100.28, image)
            self.assertIsNone(watch.fault(100.28))

    def test_heartbeat_backpressure(self):
        stream = SocketLoopbackBridge.__new__(SocketLoopbackBridge)
        stream.sock = Mock()
        stream._tx = bytearray()
        cmd = damping()
        beat = Heartbeat(stream, config())
        # Discrete control survives EAGAIN and is serialized before periodic writes.
        key_frame = HEADER.pack(2)+b"K9"
        stream.sock.send.side_effect = [BlockingIOError(), len(key_frame)]
        with patch("deploy.protocol.transport.select.select", return_value=([], [stream.sock], [])):
            beat.publish(cmd, ["9"])
        self.assertEqual([c.args[0] for c in stream.sock.send.call_args_list], [key_frame]*2)
        with patch("deploy.protocol.transport.select.select", return_value=([], [], [])):
            stream.sock.send.side_effect = BlockingIOError()
            with self.assertRaises(TimeoutError):
                beat.publish(cmd, ["8"])
        stream._tx.clear()

        # Drive the real heartbeat loop through two dropped ticks and a recovery.
        sent = InProcBridge()
        attempts = 0

        def write(packet):
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                raise BlockingIOError()
            sent.send(decode(packet[HEADER.size:]))
            return len(packet)

        stream.sock.send.side_effect = write
        with self.assertLogs(level="WARNING") as logs, beat:
            beat.publish(cmd, [])
            np.testing.assert_allclose(self.receive(sent).kd, 1.5*KD)
            self.assertTrue(beat.thread.is_alive())
            self.assertIsNone(beat.failure)
        self.assertEqual(len(logs.output), 1)
        for result, error in ((0, ConnectionError), (BrokenPipeError(), BrokenPipeError),
                              (ConnectionResetError(), ConnectionResetError)):
            with self.subTest(error=error), Heartbeat(stream, config()) as failed:
                stream._tx.clear()
                stream.sock.send.side_effect = [result]
                failed.publish(cmd, [])
                failed.thread.join(timeout=1.)
                self.assertFalse(failed.thread.is_alive())
                with self.assertRaises(error):
                    failed.publish(cmd, [])

    def test_hud_gate_pose_and_wrists(self):
        ctrl = Controller(self.runner, config(), self.temp.name)
        s = self.sim.observe(False)
        s.contacts = ContactState(left_wrist=True)
        out = io.StringIO()
        with redirect_stdout(out):
            hud(ctrl, s)
            ctrl.runner.alpha_d = .4
            ctrl.cmd[7:] = [.7, .48, -.12]
            hud(ctrl, s)
        self.assertIn("alpha_d=--", out.getvalue())
        self.assertIn("alpha_d=0.40 pose=[0.70,0.48,-0.12] W=1/0", out.getvalue())

    def test_rehoist_respawn_and_harness(self):
        sim = self.sim
        g, d = sim.gantry, sim.d
        g.enter("SLACK", d)
        g.alpha = g.lateral = 0
        d.qpos[:3] = [1, 2, .35]
        mj.mj_forward(sim.m, d)
        g.apply(d, sim.contact)
        np.testing.assert_allclose(d.xfrc_applied[g.body], 0)
        g.cfg["safety_harness"] = True
        try:
            g.apply(d, sim.contact)
            self.assertGreater(d.xfrc_applied[g.body, 2], 0)
        finally:
            g.cfg["safety_harness"] = False
        sim.control("8")
        d.time = .25
        g.apply(d, sim.contact)
        self.assertAlmostEqual(g.alpha, .5)
        d.time = .5
        g.apply(d, sim.contact)
        self.assertEqual(g.state, "HOISTED")
        np.testing.assert_allclose(g.xy, [1, 2])
        sim.control("B")
        np.testing.assert_allclose(d.qpos[36:39], [1.7, 2, .53])
        sim.control("P")
        sim.step(.5, damping())
        np.testing.assert_allclose(d.body("torso_link").xfrc_applied, 0)

    def test_tilt_catch_above_low_height_threshold(self):
        sim = self.sim
        g, d = sim.gantry, sim.d
        g.cfg = dict(g.cfg, safety_harness=True)
        g.enter("SLACK", d)
        d.qpos[2] = .72
        d.qvel[:] = 0
        wrench = d.xfrc_applied[g.body]
        g.apply(d, sim.contact)
        np.testing.assert_array_equal(wrench, 0)
        mj.mju_euler2Quat(d.qpos[3:7], np.array([0., math.radians(55), 0.]), "zyx")
        mj.mj_forward(sim.m, d)
        g.apply(d, sim.contact)
        restoring = wrench[4]
        self.assertLess(restoring, 0.)
        self.assertEqual(wrench[2], 0.)
        d.qvel[4] = 1.
        d.qvel[2] = -.2
        g.apply(d, sim.contact)
        self.assertLess(wrench[4], restoring)
        self.assertAlmostEqual(wrench[2], .2*g.cfg["dz"])
        d.qpos[2] = .55
        d.qvel[2], d.qvel[4] = 0., 100.
        g.apply(d, sim.contact)
        self.assertAlmostEqual(wrench[2], (.62-.55)*g.cfg["kz"])
        self.assertEqual(wrench[4], -300.)
        np.testing.assert_array_equal(wrench[[0, 1, 5]], 0.)

    def test_transport_roundtrip(self):
        state = self.sim.observe(True)
        messages = [state, state.depth, damping(), SimControlMsg("ENTER")]
        for msg in messages:
            self.assertEqual(encode(decode(encode(msg))), encode(msg))
        for endpoint in (None, "unix://"+self.temp.name+"/test.sock", "tcp://127.0.0.1:0"):
            with self.subTest(endpoint=endpoint), ExitStack() as stack:
                if endpoint:
                    try:
                        a = stack.enter_context(SocketLoopbackBridge(endpoint, server=True))
                    except PermissionError as exc:
                        self.skipTest(f"socket bind forbidden: {exc}")
                    b = stack.enter_context(SocketLoopbackBridge(a.endpoint))
                    a.accept()
                    if endpoint.startswith("tcp"):
                        self.assertEqual(a.sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY), 1)
                    buf = HEADER.pack(2)+b"KO"
                    a.sock.sendall(buf[:3])
                    self.assertIsNone(b.recv())
                    a.sock.sendall(buf[3:])
                    self.assertEqual(self.receive(b).key, "O")
                else:
                    a, b = InProcBridge.pair()
                for msg in messages:
                    a.send(msg)
                    b.send(self.receive(b))
                    self.assertEqual(encode(self.receive(a)), encode(msg))

    def receive(self, bridge):
        until = time.monotonic()+1
        while time.monotonic() < until:
            msg = bridge.recv()
            if msg is not None:
                return msg
        self.fail("receive timeout")

    def test_proprioception_mdp_parity(self):
        from deploy.export.export_student_onnx import reference_proprioception
        m, d = self.sim.m, self.sim.d
        mj.mju_euler2Quat(d.qpos[3:7], np.array([1.1, -.34, .21]), "zyx")
        d.qpos[7:36] += np.linspace(-.15, .15, 29)
        d.qvel[:6] = [.2, -.4, .1, 1., 2., 3.]
        d.qvel[6:35] = np.linspace(-3., 4., 29)
        previous = np.linspace(-2., 5., 29, dtype=np.float32)
        mj.mj_forward(m, d)
        world = np.empty(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, m.body("pelvis").id, world, 0)
        s = self.sim.observe(False)
        np.testing.assert_array_equal(s.gyro, [1., 2., 3.])
        self.assertFalse(np.allclose(world[:3], s.gyro))
        ref = reference_proprioception(d.qpos, d.qvel, world[:3], previous, m.jnt_range[1:30])
        actual = proprioception(s, previous)
        self.assertEqual(actual.shape, (93,))
        error = float(np.abs(actual-ref).max())
        print(f"MDP.obs[:93] max_abs_diff={error:.9g}")
        self.assertLess(error, 1e-6)

    def test_history_gate_and_targets(self):
        s = self.sim.observe(True)
        s.quat = np.array([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        s.gyro = np.array([1., 2., 3.])
        cmd = np.array([0., 0, 0, 1, 0, 0, 0, .76, 0, 0])
        q, a, z = self.runner.step(s, s.depth, cmd)
        self.assertEqual(self.runner.alpha_d, 0)
        hist = self.runner.history[0]
        np.testing.assert_allclose(hist, np.tile(hist[0], (10, 1)))
        np.testing.assert_allclose(hist[-1, 58:64], [1, 2, 3, 0, 0, -1], atol=1e-6)
        np.testing.assert_allclose(hist[-1, 64:], 0)
        np.testing.assert_allclose(q, Q0+SCALE*a)
        cmd[3:5] = [0, 1]
        s.q += .1
        self.runner.step(s, s.depth, cmd)
        np.testing.assert_allclose(hist[-1, 64:], a)
        np.testing.assert_allclose(hist[-1, :29], .1)
        self.assertEqual(self.runner.alpha_d, .1)
        self.runner.reset()
        self.runner.inputs(s, s.depth, cmd)
        self.assertEqual(self.runner.alpha_d, 1)

    def test_approach_auto_stop_range(self):
        velocity = config()["velocity"]
        manager = CommandManager(velocity)
        manager.key("2")
        depth = DepthFrame(np.zeros((18, 32)), box_visible=True, box_height=.53, box_range=.55)
        manager.request[:] = [.3, .1, -.2]
        manager.step(depth, ContactState())
        np.testing.assert_array_equal(manager.request, [.3, .1, -.2])

        manager.velocity[0] = .3
        depth.box_range = .38
        manager.step(depth, ContactState())
        np.testing.assert_array_equal(manager.request, [0., .1, -.2])
        self.assertAlmostEqual(manager.velocity[0], .3 - velocity["acceleration"][0] * .02)
        depth.box_range = .30
        manager.key("W")
        manager.step(depth, ContactState())
        self.assertEqual(manager.request[0], 0.)
        manager.key("S")
        manager.step(depth, ContactState())
        self.assertLess(manager.request[0], 0.)
        np.testing.assert_array_equal(manager.request[1:], [.1, -.2])

        disabled = CommandManager(velocity, {"approach_stop_range_m": 0.})
        disabled.key("2")
        disabled.key("W")
        disabled.step(depth, ContactState())
        self.assertGreater(disabled.request[0], 0.)

    def test_commands_and_keyboard(self):
        keys = Keyboard()
        for k in [257, 32, 91, 93, 119, 79]:
            keys.callback(k)
        self.assertEqual(keys.poll(), ["ENTER", " ", "[", "]", "W", "O"])
        cfg = config()
        p = CommandManager(cfg["velocity"], cfg.get("planner"))
        depth = self.sim.observe(True).depth
        p.request[:] = [.01, 0., .019]
        np.testing.assert_array_equal(p.step(depth, ContactState())[:3], 0)
        # Range-gated crouch: far box stays standing, near box crouches.
        far_depth = type(depth)(depth.image, True, depth.table_visible, depth.box_height,
                                1.2, depth.place_table_height, depth.place_table_range, depth.pickup_visible)
        p.step(far_depth, ContactState())
        p.key("2")
        self.assertFalse(p.crouching)
        p.step(far_depth, ContactState())
        np.testing.assert_allclose(p.target, [.76, 0., 0.])
        # Walk within approach range (<= 0.85m): triggers crouch.
        p.request[:] = [.3, 0., 0.]
        p.step(depth, ContactState())
        self.assertTrue(p.crouching)
        for _ in range(59):
            prev = p.pose
            cmd = p.step(depth, ContactState())
            self.assertTrue(np.all(np.abs(prev-p.pose) <= LIMIT+1e-7))
            self.assertEqual(cmd[3:7].sum(), 1)
        np.testing.assert_allclose(p.pose, [.65, .594, -.12])
        # Double-wrist contact keeps APPROACH_LIFT while lifting and zeroes velocity.
        p.step(depth, ContactState(True, True, True, True))
        self.assertFalse(p.lifting)
        cmd = p.step(depth, ContactState(True, True, True, True))
        self.assertTrue(p.lifting)
        self.assertEqual(p.mode, APPROACH_LIFT)
        np.testing.assert_array_equal(cmd[:3], 0.)
        for _ in range(59):
            p.step(depth, ContactState(True, True, True, True))
            self.assertEqual(p.mode, APPROACH_LIFT)
        p.step(depth, ContactState(True, True, True, True))
        self.assertEqual(p.mode, CARRY_MOVE)
        # LOWER_PLACE is range-gated: stays upright at 1.8m, crouches within 0.90m,
        # waits for release_ticks while crouching, then stands up before FREE_MOVE.
        p.key("4")
        self.assertFalse(p.crouching)
        near_table = type(depth)(depth.image, depth.box_visible, True, depth.box_height,
                                 depth.box_range, depth.place_table_height, .7, depth.pickup_visible)
        p.step(near_table, ContactState(True, True, True, True))
        self.assertTrue(p.crouching)
        for _ in range(3):
            p.step(near_table, ContactState())
            self.assertFalse(p.released)
            self.assertEqual(p.mode, LOWER_PLACE)
        p.step(near_table, ContactState())
        self.assertTrue(p.released)
        self.assertEqual(p.mode, LOWER_PLACE)
        for _ in range(59):
            p.step(near_table, ContactState())
            self.assertEqual(p.mode, LOWER_PLACE)
        p.step(near_table, ContactState())
        self.assertEqual(p.mode, FREE_MOVE)
        p.key("ENTER")
        p.key("T")
        self.assertAlmostEqual(p.target[1], .08)

    def test_keyboard_ansi_escape_immunity(self):
        keys = Keyboard()
        # Arrow keys, modified CSI, Delete, Home/End/F1-F4 (SS3), F5 CSI.
        for seq in (b"\x1b[A", b"\x1b[B", b"\x1b[C", b"\x1b[D", b"\x1b[1;5C",
                    b"\x1b[3~", b"\x1b[15~", b"\x1bOP", b"\x1bOQ", b"\x1bOH", b"\x1bOF"):
            keys.feed_bytes(seq, now=1.0)
        # Split read across poll ticks.
        keys.feed_bytes(b"\x1b", now=2.0)
        keys.feed_bytes(b"[A", now=2.01)
        self.assertEqual(keys.poll(), [])
        # Bare ESC timed out (>50ms) followed by literal O/[: both must still fire.
        keys.feed_bytes(b"\x1b", now=3.0)
        keys.feed_bytes(b"O", now=3.06)
        keys.feed_bytes(b"[", now=3.07)
        self.assertEqual(keys.poll(), ["O", "["])
        # Direct hotkeys with no escape respond immediately.
        keys.feed_bytes(b"[o", now=4.0)
        self.assertEqual(keys.poll(), ["[", "O"])

    def test_torque_transient_vs_sustained_fault(self):
        from deploy.config import EFFORT
        ctrl = Controller(self.runner, config(), self.temp.name)
        s = self.sim.observe(True)
        # Single-tick mild overshoot above 1.0x EFFORT logs warning without tripping.
        s.torque = EFFORT * 1.05
        self.assertIsNone(ctrl.safety.check(s, s.depth, ctrl.cmd, True))
        self.assertEqual(ctrl.safety.torque_warnings, 1)
        self.assertEqual(ctrl.safety.torque_streak, 0)
        # 1..4 consecutive ticks above 1.25x EFFORT do NOT trip; 5th tick DOES.
        s.torque = EFFORT * 1.30
        with self.assertLogs(level="WARNING"):
            for i in range(4):
                self.assertIsNone(ctrl.safety.check(s, s.depth, ctrl.cmd, True), i)
        self.assertEqual(ctrl.safety.check(s, s.depth, ctrl.cmd, True), "torque")

    def test_reset_zero_cross_process_handshake(self):
        ctrl = Controller(self.runner, config(), self.temp.name)
        s = self.sim.observe(True)
        ctrl.tick(0., s, ["]"])
        ctrl.tick(2., s, ["ENTER"])
        s.time = 5.0
        s.gantry = "SLACK"
        s.pelvis_z = .30
        ctrl.tick(2.02, s, [], True)
        self.assertEqual(ctrl.state, "DAMPING")
        # Pressing "0" while peer is still reporting stale fallen state stays compliant PASSIVE.
        low = ctrl.tick(2.04, s, ["0"])
        self.assertEqual(ctrl.state, "PASSIVE")
        self.assertTrue(ctrl.resetting)
        np.testing.assert_allclose(low.kp, 0.)
        # Stale pre-reset tick does NOT trigger LOCK_DEFAULT_POSE or fault.
        s.time = 5.002
        low = ctrl.tick(2.06, s, [], True)
        self.assertEqual(ctrl.state, "PASSIVE")
        np.testing.assert_allclose(low.kp, 0.)
        # Once simulator confirms reset (time=0.0, HOISTED), lock pose engages cleanly.
        s.time = 0.0
        s.gantry = "HOISTED"
        s.pelvis_z = .88
        ctrl.tick(2.08, s, [], True)
        self.assertEqual(ctrl.state, "LOCK_DEFAULT_POSE")
        self.assertFalse(ctrl.resetting)

    def test_estop_and_watchdog_damping(self):
        ctrl = Controller(self.runner, config(), self.temp.name)
        s = self.sim.observe(True)
        ctrl.tick(0, s, ["]"])
        ctrl.tick(2, s, ["ENTER"])
        ctrl.tick(2.02, s, ["W"], True)
        count = ctrl.inferences
        stop = ctrl.tick(2.022, s, ["0", "[", "o", "9"], True)
        self.assertEqual(ctrl.state, "ESTOP")
        self.assertFalse(ctrl.done(2.32))
        self.assertTrue(ctrl.done(2.322))
        ctrl.tick(2.04, s, ["]"], True)
        self.assertEqual(ctrl.inferences, count)
        ctrl.finish()
        self.assertEqual(json.loads(ctrl.safety.path.read_text().splitlines()[-1])["state"], "ESTOP")
        w = Watchdog(.060)
        c = LowCmd(Q0, KP, KD)
        w.command(0., c)
        with self.assertLogs(level="WARNING") as logs:
            stale = w.command(.061)
            w.command(.07)
            w.command(.08, c)
            invalid = w.command(.081, LowCmd(Q0, KP, KD*np.nan))
        self.assertEqual(len(logs.output), 2)
        for brake in (stop, stale, invalid):
            np.testing.assert_allclose(brake.kp, 0.)
            np.testing.assert_allclose(brake.kd, 1.5*KD)
            np.testing.assert_allclose(brake.dq_des, 0.)
            np.testing.assert_allclose(brake.tau_ff, 0.)
            self.sim.step(0, brake)
            self.assertTrue(np.isfinite(self.sim.d.qvel).all())

    def test_safety_and_recovery(self):
        ctrl = Controller(self.runner, config(), self.temp.name)
        s = self.sim.observe(True)
        ctrl.tick(0, s, ["]"])
        ctrl.tick(2., s, ["ENTER"])
        s.gantry = "SLACK"
        s.pelvis_z = .37
        ctrl.tick(2.02, s, [], True)
        self.assertEqual(ctrl.state, "DAMPING")
        ctrl.tick(2.04, s, ["]"])
        self.assertEqual(ctrl.state, "LOCK_DEFAULT_POSE")
        s.quat = np.array([0., 1., 0., 0.])
        self.assertEqual(ctrl.safety.check(s, s.depth, ctrl.cmd, True), "tilt")
        s.depth.image[:] = np.nan
        self.assertEqual(ctrl.safety.check(s, s.depth, ctrl.cmd, False), "nonfinite sensor")
        self.assertEqual(ctrl.safety.outputs(np.zeros(29), np.array([np.inf])), "nonfinite policy")

    def demo(self, name):
        result = subprocess.run([sys.executable, "-B", "-c", RUNNER_SETUP +
                                 "import runpy; runpy.run_module('deploy.run_sim2sim', run_name='__main__')", "--headless",
                                 "--scripted-demo", name, "--log-dir", self.temp.name],
                                check=True, capture_output=True, text=True, cwd=ROOT.parent, timeout=240)
        metrics = json.loads(result.stdout)
        self.assertEqual(metrics["fsm_transitions"], TRANSITIONS)
        self.assertEqual(metrics["nonfinite_count"], 0)
        self.assertEqual(metrics["falls"], 0)
        self.assertLessEqual(metrics["estop_latency_ms"], 20)
        self.assertEqual(metrics["phases"]["estop"]["seconds"], .3)
        frames = Path(metrics["blackbox"]).read_text().splitlines()
        self.assertTrue(0 < len(frames) <= 500)
        self.assertEqual(json.loads(frames[-1])["state"], "ESTOP")
        return metrics["phases"]

    def test_zero_lock_sensor_gate_and_sub_deadzone(self):
        state = self.sim.observe(True)
        state.gantry = "SLACK"
        state.contacts = ContactState(True, True)
        state.quat[:] = [1., 0., 0., 0.]
        state.q[:] = Q0
        state.qd[:] = state.gyro[:] = 0.
        lock = ZeroLock(500)
        for i in range(150):
            state.time = i / 500
            lock.update(state, True)
            lock.update(state, True)  # duplicate heartbeat
        self.assertFalse(lock.locked)
        state.time = .30
        lock.update(state, True)
        self.assertTrue(lock.locked)
        np.testing.assert_allclose(lock.correction, 0., atol=1e-9)
        # A small forward pelvis offset moves both feet backward in the FK frame.
        state.q[[0, 6]] += .005
        state.time += .002
        lock.update(state, True)
        self.assertGreater(lock.correction[0], -.015)
        self.assertLess(lock.correction[0], 0.)
        manager = CommandManager(config()["velocity"])
        cmd = manager.step(state.depth, state.contacts, lock)
        np.testing.assert_allclose(cmd[:3], lock.correction, atol=1e-8)
        np.testing.assert_array_equal(manager.velocity, 0.)
        manager.key("W")
        lock.update(state, manager.zero_requested())
        self.assertFalse(lock.locked)
        np.testing.assert_array_equal(lock.correction, 0.)
        manager.key("X")
        for mode in (APPROACH_LIFT, LOWER_PLACE):
            manager.select(mode)
            self.assertFalse(manager.zero_requested())

    def test_zero_lock_heading_wrap_limits_and_reset(self):
        state = self.sim.observe(True)
        state.contacts, state.gantry = ContactState(True, True), "SLACK"
        lock = ZeroLock(500)
        with patch.object(lock, "_kinematics") as fk:
            fk.return_value = np.zeros(2), np.zeros((2, 2)), math.pi - .005
            for i in range(151):
                state.time = i / 500
                lock.update(state, True)
            self.assertTrue(lock.locked)
            fk.return_value = np.array([.2, .2]), np.zeros((2, 2)), -math.pi + .005
            state.time += .002
            lock.update(state, True)
            self.assertAlmostEqual(lock.correction[2], -.015)
            self.assertAlmostEqual(np.linalg.norm(lock.correction[:2]), .06)
            fk.return_value = np.zeros(2), np.zeros((2, 2)), -math.pi + .15
            state.time += .002
            lock.update(state, True)
            self.assertAlmostEqual(lock.correction[2], -.10)
            state.time += .1
            lock.update(state, True)
            self.assertFalse(lock.locked)
            state.contacts.left_foot = False
            lock.update(state, True)
            self.assertIsNone(lock.start)
            np.testing.assert_array_equal(lock.correction, 0.)

    def test_gantry_suspend_release_empty_stand(self):
        phases = self.demo("empty_stand")
        hover, stand = phases["hover"], phases["empty_stand"]
        self.assertGreaterEqual(hover["pelvis_z"]["min"], .86)
        self.assertLessEqual(hover["pelvis_z"]["max"], .90)
        self.assertLess(hover["tilt_max_rad"], math.radians(1))
        self.assertEqual(stand["seconds"], 10)
        self.assertEqual(stand["states"], ["POLICY_ACTIVE"])
        self.assertGreaterEqual(stand["pelvis_z"]["min"], .68)
        self.assertLessEqual(stand["pelvis_z"]["max"], .82)
        # v4_9450 settles cleanly on gantry touchdown (brake_m≈0.013 m, settle≈0.20 s,
        # torso_tilt≈1.14 deg, drift_m≈0.0264 m) and holds zero_lock for 9.70 s.
        self.assertLess(stand["tilt_max_rad"], .55)
        self.assertGreaterEqual(stand["locked_seconds"], 8.0)
        self.assertEqual(stand["stand"]["steps"], 500)
        self.assertLessEqual(stand["stand"]["drift_m"], .030)
        self.assertLessEqual(stand["stand"]["rms_mps"], .02)
        self.assertLessEqual(stand["stand"]["rms_rad_s"], .05)

    def test_scripted_full_cycle_and_estop_demos(self):
        phases = self.demo("full_cycle")
        for mode, name in enumerate(("approach_lift", "carry_move", "lower_place"), 2):
            self.assertIn(mode, phases[name]["modes"])
        self.assertGreaterEqual(phases["approach_lift"]["box_z_max"], .63)
        self.assertGreaterEqual(phases["carry_move"]["both_wrists_steps"], 100)
        self.assertIn("motion", self.demo("estop"))

    def test_existing_repo_untouched(self):
        # Pin the Wave 1 source content independently of whether it has been committed.
        path = ROOT.parent / "src/blinkmimic/box_carry.py"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "807f9914abfdea87a0dea919da124228308a4e017dc8fbbb594d242a78cb684d")


if __name__ == "__main__":
    unittest.main()
