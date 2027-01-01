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
from deploy.controller.safety import SafetySupervisor, damping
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

    def test_arm_contact_blocks_inward_motion_without_faking_grasp(self):
        for mode, hz in MODES.items():
            with self.subTest(mode=mode):
                sim = Simulator(dict(config(), physics_mode=mode, scene="empty"))
                m, d = sim.m, sim.d
                # Verify native v3 primitive self-collision geoms exist and carry expected masks.
                torso_id = m.geom("torso_collision").id
                self.assertEqual((m.geom_contype[torso_id], m.geom_conaffinity[torso_id]), (2, 95))
                arm_ids = set()
                for side in ("left", "right"):
                    for name in (f"{side}_shoulder_yaw_collision", f"{side}_elbow_yaw_collision",
                                 f"{side}_wrist_collision", f"{side}_hand_box_1",
                                 f"{side}_hand_box_2", f"{side}_hand_box_3"):
                        arm_ids.add(m.geom(name).id)
                # Drive both arms inward toward the torso; native self-collision must engage
                # without producing fake wrist-to-box grasp contacts.
                target = Q0.copy()
                target[16], target[23] = -.5, .5
                cmd = LowCmd(target, KP, KD)
                touched = set()
                for _ in range(hz//2):
                    d.qpos[:7] = [0., 0., 1.6, 1., 0., 0., 0.]
                    d.qvel[:6] = 0
                    sim.actuate(cmd)
                    mj.mj_step(m, d)
                    for c in d.contact:
                        g0, g1 = int(c.geom[0]), int(c.geom[1])
                        if g0 == torso_id and g1 in arm_ids:
                            touched.add(m.geom(g1).name)
                        elif g1 == torso_id and g0 in arm_ids:
                            touched.add(m.geom(g0).name)
                for side in ("left", "right"):
                    self.assertTrue(any(name.startswith(side+"_") for name in touched), touched)
                self.assertEqual(sim.observe(True).contacts, ContactState())

    def test_box_support_includes_occluded_pickup_table_and_open_ground(self):
        sim = self.sim
        for x, z in ((.70, .43), (1.20, 0.), (1.8, .46)):
            sim.d.qpos[36:39] = [x, 0., .81]
            frame = sim.observe(True).depth
            self.assertAlmostEqual(frame.support_height, z)
            self.assertAlmostEqual(decode(encode(frame)).support_height, z)
        # The footprint follows the actual orientation and v3 slab half-size after a scene respawn.
        half = sim.m.geom_size[sim.m.geom("place_table_geom").id]
        sim.d.mocap_quat[1] = [math.cos(math.pi/8), 0., 0., math.sin(math.pi/8)]
        sim.d.qpos[36:38] = [1.8 + half[0]*1.2, 0.]
        self.assertAlmostEqual(sim.observe(True).depth.support_height, .46)
        sim.d.qpos[36:38] = [1.8 + half[0]*0.9, half[1]*0.9]
        self.assertEqual(sim.observe(True).depth.support_height, 0.)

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
        self.assertIn("hold=[0.22,0.25,0.50]", out.getvalue())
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

    def test_arm_return_preserves_balance_history_and_raw_safety_check(self):
        s = self.sim.observe(True)
        cmd = np.array([0., 0, 0, 1, 0, 0, 0, .76, 0, 0])
        actions = np.ones((1, 29), np.float32)
        actions[0, 18] = 21.  # This would pass the limit if checked after blending.
        with patch.object(self.runner, "session") as session:
            session.run.return_value = actions, np.zeros((1, 1))
            target, raw, z = self.runner.step(s, s.depth, cmd, arm_return=.6)
        applied = actions[0].copy()
        applied[15:] *= .4
        np.testing.assert_allclose(target, Q0+SCALE*applied)
        self.runner.inputs(s, s.depth, cmd)
        np.testing.assert_allclose(self.runner.history[0, -1, 64:], applied)
        self.assertEqual(SafetySupervisor(config()["safety"]).outputs(raw, z), "action")

    def test_approach_auto_stop_range(self):
        velocity = config()["velocity"]
        manager = CommandManager(velocity)
        manager.observe(ContactState(), upright=True, slack=True)
        manager.key("2")
        depth = DepthFrame(np.zeros((18, 32)), box_visible=True, box_height=.53, box_range=.55)
        manager.request[:] = [.3, .1, -.2]
        manager.step(depth, ContactState(), upright=True)
        np.testing.assert_array_equal(manager.request, [.3, .1, -.2])

        manager.velocity[0] = .3
        depth.box_range = .38
        manager.step(depth, ContactState(), upright=True)
        np.testing.assert_array_equal(manager.request, [0., .1, -.2])
        self.assertAlmostEqual(manager.velocity[0], .3 - velocity["acceleration"][0] * .02)
        depth.box_range = .30
        manager.key("W")
        manager.step(depth, ContactState(), upright=True)
        self.assertEqual(manager.request[0], 0.)
        manager.key("-W")
        manager.key("S")
        manager.step(depth, ContactState(), upright=True)
        self.assertLess(manager.request[0], 0.)
        np.testing.assert_array_equal(manager.request[1:], [.1, -.2])

        disabled = CommandManager(velocity, {"approach_stop_range_m": 0.})
        disabled.observe(ContactState(), upright=True, slack=True)
        disabled.key("2")
        disabled.key("W")
        disabled.step(depth, ContactState(), upright=True)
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
        p.step(far_depth, ContactState(), upright=True)
        p.key("2")
        self.assertFalse(p.crouching)
        p.step(far_depth, ContactState())
        np.testing.assert_allclose(p.target, [.76, 0., 0.])
        # Walk within approach range (<= 0.85m): triggers crouch.
        p.key("W")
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
        p.key("W")
        np.testing.assert_array_equal(p.request, 0.)
        for _ in range(59):
            p.step(depth, ContactState(True, True, True, True), upright=True)
            self.assertEqual(p.mode, APPROACH_LIFT)
        p.step(depth, ContactState(True, True, True, True), upright=True)
        self.assertEqual(p.mode, CARRY_MOVE)
        np.testing.assert_array_equal(p.request, 0.)
        p.key("-W")
        # Hold the carry command during the stop, then lower onto the nearby table.
        p.key("4")
        self.assertFalse(p.crouching)
        near_table = type(depth)(depth.image, depth.box_visible, True, depth.box_height,
                                 depth.box_range, depth.place_table_height, .7, depth.pickup_visible)
        for _ in range(p.place_settle_ticks):
            p.step(near_table, ContactState(True, True, True, True), upright=True)
        self.assertTrue(p.crouching)
        self.assertEqual(p.surface, "TABLE")
        for _ in range(3):
            p.step(near_table, ContactState())
            self.assertFalse(p.released)
            self.assertEqual(p.mode, LOWER_PLACE)
        p.step(near_table, ContactState())
        self.assertTrue(p.released)
        self.assertEqual(p.mode, LOWER_PLACE)
        for _ in range(59):
            p.step(near_table, ContactState(), upright=True)
            self.assertEqual(p.mode, LOWER_PLACE)
        p.step(near_table, ContactState(), upright=True)
        self.assertEqual(p.mode, FREE_MOVE)
        p.key("ENTER")
        p.key("T")
        self.assertAlmostEqual(p.target[1], .08)

    def test_mode_guards_current_feedback_and_stop_priority(self):
        runner = Mock()
        runner.step.return_value = (Q0, np.zeros(29), np.zeros(1))
        ctrl = Controller(runner, config(), self.temp.name)
        s = self.sim.observe(True)
        ctrl.tick(0, s, ["]", "2"])
        ctrl.tick(2, s, ["ENTER"])
        p = ctrl.manager
        for s.gantry in ("HOISTED", "LOWERING", "RELEASING"):
            ctrl.tick(2.01, s, ["2"])
            self.assertEqual(p.mode, FREE_MOVE)
            self.assertIn("wait for SLACK", p.notice)
        s.gantry = "SLACK"
        s.pelvis_z = .59
        ctrl.tick(2.02, s, ["2"], True)
        self.assertEqual(p.mode, FREE_MOVE)
        s.pelvis_z = .75
        ctrl.tick(2.04, s, ["3", "4"], True)
        self.assertEqual(p.mode, FREE_MOVE)
        self.assertIn("LOCK 4", ctrl.display_status)
        self.assertIsNone(ctrl.reason)
        ctrl.tick(2.06, s, ["2", "3", "4"], True)
        self.assertEqual(p.mode, APPROACH_LIFT)
        s.contacts = ContactState(left_wrist=True)
        ctrl.tick(2.07, s, ["1"])  # first wrist contact between policy ticks
        self.assertEqual(p.mode, APPROACH_LIFT)
        s.contacts = ContactState()
        ctrl.tick(2.08, s, ["1"], True)
        self.assertEqual(p.mode, FREE_MOVE)
        s.contacts = ContactState(True, True, True, True)
        ctrl.tick(2.10, s, ["2"], True)
        for i in range(p.lift_ticks+1):
            ctrl.tick(2.12 + .02*i, s, [], True)
        self.assertEqual(p.mode, CARRY_MOVE)
        s.contacts.right_wrist = False
        ctrl.tick(3.34, s, ["4"])
        self.assertEqual(p.mode, CARRY_MOVE)
        self.assertIn("steady grip", p.notice)
        ctrl.tick(3.36, s, ["4", "0", "2"])
        self.assertEqual(ctrl.manager.mode, FREE_MOVE)
        self.assertFalse(ctrl.manager.notice)
        self.assertEqual(ctrl.state, "PASSIVE")
        ctrl.tick(3.38, s, ["2", "["])
        self.assertEqual(ctrl.state, "DAMPING")
        ctrl.tick(3.40, s, ["4", "[", "O"])
        self.assertEqual(ctrl.state, "ESTOP")

    def test_lift_requires_continuous_feedback_and_no_queued_requests(self):
        p = CommandManager(config()["velocity"])
        depth = self.sim.observe(True).depth
        both, single = ContactState(True, True, True, True), ContactState(left_wrist=True)
        p.step(depth, ContactState(), upright=True)
        p.key("2")
        for _ in range(p.lift_ticks+2):
            p.step(depth, both, upright=False)
            for key in ("1", "2", "3", "4", "ENTER"):
                p.key(key)
            self.assertEqual(p.mode, APPROACH_LIFT)
            self.assertTrue(p.auto)
        self.assertEqual(p.lift_age, p.lift_ticks)
        for contacts, slack in ((single, True), (both, False)):
            for _ in range(p.lift_stable_ticks-1):
                p.step(depth, both, upright=True)
                self.assertEqual(p.mode, APPROACH_LIFT)
            p.step(depth, contacts, upright=True, slack=slack)
        for _ in range(p.lift_stable_ticks):
            p.step(depth, both, upright=True)
        self.assertEqual(p.mode, CARRY_MOVE)
        self.assertFalse(p.notice)
        for key in "123":
            p.key(key)
            self.assertEqual(p.mode, CARRY_MOVE)
        p.key("4")
        self.assertEqual(p.mode, LOWER_PLACE)
        self.assertFalse(p.crouching)
        p.key("3")  # still stopping, lowering has not started
        self.assertEqual(p.mode, CARRY_MOVE)
        p.step(depth, single, upright=True)
        p.step(depth, both, upright=True)
        p.key("4")
        self.assertEqual(p.mode, CARRY_MOVE)
        for _ in range(75):
            p.step(depth, both, upright=True)
        self.assertFalse(p.notice)
        self.assertEqual(p.mode, CARRY_MOVE)

    def test_place_here_uses_current_surface_and_freezes_it_until_release(self):
        for visible, distance, support, surface, height in (
                (False, .5, 0., "FLOOR", .13), (True, 1.8, 0., "FLOOR", .13),
                (True, .5, 0., "TABLE", .58), (False, 1.8, .43, "TABLE", .56)):
            with self.subTest(visible=visible, distance=distance, support=support):
                depth = self.sim.observe(True).depth
                p = CommandManager(config()["velocity"], box_half_height=.13)
                both = ContactState(True, True, True, True)
                depth.table_visible, depth.place_table_range = True, .4
                p.step(depth, ContactState(), upright=True)
                p.key("2")
                for _ in range(p.lift_ticks+2):
                    p.step(depth, both, upright=True)
                depth.table_visible, depth.place_table_range = visible, distance
                depth.place_table_height, depth.support_height = .58, support
                p.key("W")
                p.key("4")
                for _ in range(p.place_settle_ticks-1):
                    p.key("4")
                    p.key("W")
                    cmd = p.step(depth, both, upright=True)
                    np.testing.assert_array_equal(cmd[:3], 0.)
                    self.assertEqual(cmd[3+CARRY_MOVE], 1.)
                    self.assertFalse(p.placing_box)
                cmd = p.step(depth, both, upright=True)
                self.assertEqual(cmd[3+LOWER_PLACE], 1.)
                self.assertEqual(p.phase, "LOWERING "+surface)
                self.assertAlmostEqual(p.target[0]+p.target[2], height)
                target = p.target.copy()
                depth.table_visible = not visible
                depth.support_height = .45 if not support else 0.
                p.step(depth, both, upright=True)
                self.assertTrue(p.placing_box)
                np.testing.assert_array_equal(p.target, target)

    def test_confirmed_grip_loss_stops_pickup_carry_and_waiting(self):
        depth = self.sim.observe(True).depth
        both = ContactState(True, True, True, True)
        for mode in (APPROACH_LIFT, CARRY_MOVE, LOWER_PLACE):
            with self.subTest(mode=mode):
                p = CommandManager(config()["velocity"])
                p.step(depth, ContactState(), upright=True)
                p.key("2")
                count = 2 if mode == APPROACH_LIFT else 2+p.lift_ticks
                for _ in range(count):
                    p.step(depth, both, upright=True)
                if mode == LOWER_PLACE:
                    p.key("4")
                p.key("W")
                for _ in range(p.drop_ticks-1):
                    p.step(depth, ContactState(), upright=True)
                    self.assertEqual(p.mode, mode)
                p.step(depth, both, upright=True)
                self.assertEqual(p.mode, mode)
                for _ in range(p.drop_ticks):
                    cmd = p.step(depth, ContactState(), upright=True)
                self.assertEqual(p.mode, FREE_MOVE)
                self.assertIn("Grip lost", p.notice)
                np.testing.assert_array_equal(cmd[:3], 0.)
                self.assertFalse(p.placing_box)
                p.step(depth, ContactState(), upright=True)
                self.assertEqual(p.arm_return, 0.)

    def test_manual_confirmations_require_grip_and_recovery(self):
        depth = self.sim.observe(True).depth
        depth.table_visible, depth.place_table_range = True, .4
        both, empty = ContactState(True, True, True, True), ContactState(True, True)
        p = CommandManager(config()["velocity"])
        p.step(depth, empty, upright=True)
        for key in ("ENTER", "4", "3", "2", "ENTER", "3"):
            p.key(key)
        self.assertEqual(p.mode, APPROACH_LIFT)
        self.assertFalse(p.auto)
        for _ in range(p.lift_ticks+2):
            p.step(depth, both, upright=True)
        self.assertEqual(p.phase, "READY [3]")
        self.assertFalse(p.notice)
        p.key("3")
        self.assertEqual(p.mode, CARRY_MOVE)
        p.key("4")
        for _ in range(p.place_settle_ticks+2):
            p.step(depth, both, upright=True)
        self.assertFalse(p.placing_box)  # no Auto bend allowance in Manual
        for _ in range(p.release_ticks):
            p.step(depth, empty, upright=False)
        for _ in range(p.lift_ticks):
            p.step(depth, empty, upright=False)
            p.key("1")
        self.assertTrue(p.released)
        for _ in range(p.stand_stable_ticks-1):
            p.step(depth, empty, upright=True)
        p.step(depth, both, upright=True)  # hand contact interrupts the clear interval
        for _ in range(p.stand_stable_ticks-1):
            p.step(depth, empty, upright=True)
            p.key("1")
            self.assertEqual(p.mode, LOWER_PLACE)
        p.step(depth, empty, upright=True)
        self.assertEqual(p.phase, "READY [1]")
        self.assertFalse(p.notice)
        p.key("1")
        self.assertEqual(p.mode, FREE_MOVE)
        self.assertFalse(p.auto)
        p.key("D")
        weights = []
        for i in range(55):
            p.key("1")  # Repeated requests cannot prolong the transition.
            if i == 10:
                p.key("-D")
            cmd = p.step(depth, empty, upright=True)
            self.assertAlmostEqual(cmd[1], -.25 if i < 10 else 0.)
            weights.append(p.arm_return)
        self.assertEqual(weights[0], 0.)
        self.assertEqual(max(weights), .60)
        np.testing.assert_allclose(weights[:51], weights[50::-1])
        np.testing.assert_array_equal(weights[50:], 0.)

    def test_fixed_motion_keys(self):
        cfg = config()["velocity"]
        manager = CommandManager(cfg)
        depth = self.sim.observe(True).depth
        for axis, pair in enumerate(("WS", "AD", "QE")):
            for key, sign in zip(pair, (1, -1)):
                expected = np.zeros(3)
                expected[axis] = sign*cfg["hold"][axis]
                for _ in range(25):
                    manager.key(key)
                    np.testing.assert_allclose(manager.step(depth, ContactState())[:3], expected)
                manager.key("-"+key)
                np.testing.assert_array_equal(manager.step(depth, ContactState())[:3], 0.)

        x, y, yaw = cfg["hold"]
        for event, expected in [
            ("W", [x, 0, 0]), ("A", [x, y, 0]), ("E", [x, y, -yaw]),
            ("S", [0, y, -yaw]), ("-W", [-x, y, -yaw]), ("-E", [-x, y, 0]),
            ("-A", [-x, 0, 0]), ("-S", [0, 0, 0]),
        ]:
            # Both the local loop and the socket peer use the same key edges.
            manager.key(decode(encode(SimControlMsg(event))).key)
            np.testing.assert_allclose(manager.step(depth, ContactState())[:3], expected)

    def test_keyboard_releases_and_focus(self):
        keys = Keyboard()
        keys._x11 = Mock()
        keys._x11.sample.return_value = (42, {"W", "Q"})
        keys.feed_bytes(b"wwq")
        self.assertEqual(keys.poll(now=0), ["W", "Q"])
        # A long hold remains active without any OS repeats.
        self.assertEqual(keys.poll(now=3), [])
        keys._x11.sample.return_value = (42, {"W"})
        self.assertEqual(keys.poll(now=3.01), ["-Q"])
        keys._x11.sample.return_value = (55, {"W"})
        self.assertEqual(keys.poll(now=3.02), ["-W"])
        self.assertEqual(keys.poll(now=3.03), [])

    def test_terminal_repeat_timeout_and_stop(self):
        keys = Keyboard(repeat_timeout=.14)
        keys.feed_bytes(b"wd")
        self.assertEqual(keys.poll(now=0), ["W", "D"])
        keys.feed_bytes(b"ww")
        self.assertEqual(keys.poll(now=.10), [])
        self.assertEqual(keys.poll(now=.15), ["-D"])
        keys.feed_bytes(b"xw")
        self.assertEqual(keys.poll(now=.20), ["X"])
        self.assertEqual(keys.poll(now=.35), ["-W"])
        keys.feed_bytes(b"w")
        self.assertEqual(keys.poll(now=.36), ["W"])

    def test_terminal_mode_requests_are_press_edges(self):
        keys = Keyboard(repeat_timeout=.14)
        keys.feed_bytes(b"444\r\r")
        self.assertEqual(keys.poll(now=0.), ["4", "ENTER"])
        keys.feed_bytes(b"4\r")
        self.assertEqual(keys.poll(now=.1), [])
        self.assertEqual(keys.poll(now=.3), [])
        keys.feed_bytes(b"4")
        self.assertEqual(keys.poll(now=.31), ["4"])

    def test_stop_requires_fresh_motion_press(self):
        for stop in ("X", " "):
            keys = Keyboard()
            manager = CommandManager(config()["velocity"])
            for text in ("wa", stop+"wa", "wawawa"):
                keys.feed_bytes(text.encode())
                for k in keys.poll():
                    manager.key(k)
            np.testing.assert_array_equal(manager.request, 0.)
            # Releasing the blocked keys cannot re-arm either axis.
            for k in keys.poll(now=time.monotonic()+1):
                manager.key(k)
            np.testing.assert_array_equal(manager.velocity, 0.)

    def test_live_speed_adjustment(self):
        p = CommandManager(config()["velocity"])
        for k in ("U", "I", "="):
            p.key(k)
        np.testing.assert_allclose(p.hold_speed, [.24, .30, .60])
        np.testing.assert_array_equal(p.velocity, 0)
        depth = self.sim.observe(True).depth
        for k in ("S", "D", "Q"):
            p.key(k)
        for key, expected in [
            ("J", [-.22, -.30, .60]), ("K", [-.22, -.25, .60]), ("-", [-.22, -.25, .50]),
            ("+", [-.22, -.25, .60]), ("W", [0, -.25, .60]), ("U", [0, -.25, .60]),
            ("-S", [.24, -.25, .60]), ("-Q", [.24, -.25, 0]), ("L", [.22, -.25, 0]),
        ]:
            p.key(key)
            np.testing.assert_allclose(p.step(depth, ContactState())[:3], expected)
        for keys, bound in (("UI+", p.config["limit"]), ("JK-", p.config["adjust"])):
            for k in keys*60:
                p.key(k)
            np.testing.assert_allclose(p.hold_speed, bound)
        p.key("X")
        p.key("L")
        np.testing.assert_array_equal(p.request, 0)

    def test_speed_retained_across_relock(self):
        ctrl = Controller(self.runner, config(), self.temp.name)
        s = self.sim.observe(True)
        ctrl.tick(0, s, ["J", "I", "-", "]"])
        ctrl.tick(2, s, ["ENTER"])
        ctrl.tick(2.02, s, ["W"], True)
        np.testing.assert_allclose(ctrl.cmd[:3], [.20, 0., 0.])
        ctrl.tick(2.04, s, ["0"])
        self.assertEqual(ctrl.state, "LOCK_DEFAULT_POSE")
        np.testing.assert_allclose(ctrl.manager.hold_speed, [.20, .30, .40])
        np.testing.assert_array_equal(ctrl.manager.request, 0)
        ctrl.tick(2.05, s, ["L"])
        np.testing.assert_allclose(ctrl.manager.hold_speed, [.22, .25, .50])

    def test_control_window_key_edges(self):
        import glfw
        from deploy.sim.control_viewer import ControlViewer
        view = ControlViewer.__new__(ControlViewer)
        view.keyboard = Keyboard()

        def press(code, action=glfw.PRESS, mods=0):
            view.key(None, code, 0, action, mods)

        press(glfw.KEY_W)
        press(glfw.KEY_W, glfw.REPEAT)
        press(glfw.KEY_U)
        press(glfw.KEY_U, glfw.REPEAT)
        press(glfw.KEY_KP_ADD)
        press(glfw.KEY_KP_SUBTRACT)
        press(glfw.KEY_ENTER)
        press(glfw.KEY_D, mods=glfw.MOD_CONTROL)
        self.assertEqual(view.keyboard.poll(now=0), ["W", "U", "+", "-", "ENTER"])
        self.assertEqual(view.keyboard.poll(now=5), [])
        press(glfw.KEY_Q)
        press(glfw.KEY_W, glfw.RELEASE)
        view.focus(None, False)
        press(glfw.KEY_Q, glfw.RELEASE)
        self.assertEqual(view.keyboard.poll(), ["Q", "-W", "-Q"])

    def test_control_window_mouse_camera(self):
        import glfw
        from deploy.sim.control_viewer import ControlViewer
        view = ControlViewer.__new__(ControlViewer)
        view.sim = self.sim
        view.cam = mj.MjvCamera()
        view.reset_camera()
        view.cursor = (0., 0.)
        cam = view.cam
        azimuth, target, distance = cam.azimuth, cam.lookat.copy(), cam.distance

        # Simulate GLFW input but exercise the installed MuJoCo camera binding.
        def drag(button, shift=False):
            with (patch.object(glfw, "get_key", return_value=shift),
                  patch.object(glfw, "get_mouse_button", side_effect=lambda w, b: b == button),
                  patch.object(glfw, "get_window_size", return_value=(1280, 800))):
                view.drag(None, view.cursor[0]+20, view.cursor[1]+10)

        drag(glfw.MOUSE_BUTTON_LEFT)
        self.assertNotEqual(cam.azimuth, azimuth)
        drag(glfw.MOUSE_BUTTON_RIGHT, shift=True)
        self.assertFalse(np.allclose(cam.lookat, target))
        drag(glfw.MOUSE_BUTTON_MIDDLE)
        self.assertNotEqual(cam.distance, distance)
        view.key(None, glfw.KEY_BACKSPACE, 0, glfw.PRESS, 0)
        np.testing.assert_allclose(cam.lookat, target)
        self.assertEqual((cam.azimuth, cam.distance), (azimuth, distance))
        view.scroll(None, 0., 1.)
        self.assertLess(cam.distance, distance)
        zoomed = cam.distance
        view.scroll(None, 0., -1.)
        self.assertGreater(cam.distance, zoomed)

    def test_camera_follows_planar_motion_and_keeps_mouse_adjustments(self):
        from deploy.sim.control_viewer import FollowCamera
        cam, d = mj.MjvCamera(), self.sim.d
        follow = FollowCamera(self.sim, cam)
        self.assertLess(cam.elevation, -25)
        self.assertGreater(cam.lookat[0], 0.)
        cam.lookat[1] += .2
        cam.distance -= .25
        cam.azimuth += 10
        target, angle = cam.lookat.copy(), cam.azimuth
        distance, elevation = cam.distance, cam.elevation
        d.qpos[:3] = [2., 1., .65]
        d.qpos[3:7] = [math.sqrt(.5), 0., 0., math.sqrt(.5)]
        mj.mj_forward(self.sim.m, d)
        d.time = .02
        follow.update()
        self.assertTrue(angle < cam.azimuth < angle+90)
        d.time = 5.
        follow.update()
        np.testing.assert_allclose(cam.lookat, [2.-target[1], 1.+target[0], target[2]])
        self.assertAlmostEqual(cam.azimuth, angle+90)
        self.assertEqual((cam.distance, cam.elevation), (distance, elevation))
        self.sim.reset()
        follow.update()
        np.testing.assert_allclose(cam.lookat, target)
        self.assertAlmostEqual(cam.azimuth, angle)

    def test_camera_short_turn_across_heading_wrap(self):
        from deploy.sim.control_viewer import FollowCamera
        cam, d = mj.MjvCamera(), self.sim.d

        def turn(degrees):
            half = math.radians(degrees)/2
            d.qpos[3:7] = [math.cos(half), 0., 0., math.sin(half)]
            mj.mj_forward(self.sim.m, d)

        turn(179)
        follow = FollowCamera(self.sim, cam)
        angle = cam.azimuth
        turn(-179)
        d.time = .02
        follow.update()
        self.assertTrue(0 < cam.azimuth-angle < 2)

    def test_native_viewer_separates_keyboard(self):
        from deploy.sim.run_sim_loop import viewer
        with patch.dict(self.sim.cfg, viewer="native"), patch("mujoco.viewer.launch_passive") as launch:
            handle = launch.return_value.__enter__.return_value
            handle.cam = mj.MjvCamera()
            with viewer(self.sim, Keyboard(), False) as view:
                start = view.cam.lookat.copy()
                self.sim.d.qpos[0] += 1.
                self.sim.d.time += .02
                view.sync()
                self.assertGreater(view.cam.lookat[0], start[0])
                handle.sync.assert_called_once_with()
            launch.assert_called_once_with(self.sim.m, self.sim.d)

    def test_speed_display_sync(self):
        link = InProcBridge()
        beat = Heartbeat(link, config())
        speed = np.array([.28, .15, .60])
        beat.publish(damping(), [], speed)
        message = decode(encode(link.recv()))
        with patch.object(self.sim, "display_speed", None):
            self.sim.control(message.key)
            np.testing.assert_allclose(self.sim.display_speed, speed)
        beat.publish(damping(), [], speed)
        self.assertIsNone(link.recv())
        speed[0] = .30
        beat.publish(damping(), [], speed)
        self.assertTrue(link.recv().key.startswith("HOLD:"))

    def test_mode_lock_visible_locally_and_over_socket(self):
        from deploy.sim.control_viewer import ControlViewer
        ctrl = Controller(self.runner, config(), self.temp.name)
        s = self.sim.observe(True)
        ctrl.tick(0., s, ["]"])
        ctrl.tick(2., s, ["ENTER"])
        s.gantry = "SLACK"
        ctrl.tick(2.02, s, ["4"], True)
        view = ControlViewer.__new__(ControlViewer)
        view.show_hud, view.controller = True, ctrl
        view.keyboard, view.sim = Keyboard(), self.sim
        local = view.overlay()[0]
        self.assertIn("mode=1 FREE", local)
        self.assertIn("LOCK 4", local)
        link = InProcBridge()
        beat = Heartbeat(link, config())
        with patch.object(self.sim, "display_status", ""):
            beat.publish(damping(), [], status=ctrl.display_status)
            self.sim.control(decode(encode(link.recv())).key)
            view.controller = None
            self.assertEqual(view.overlay()[0], local)
            beat.publish(damping(), [], status=ctrl.display_status)
            self.assertIsNone(link.recv())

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

    def test_floor_pickup_requires_current_near_target_and_auto_reach(self):
        depth = self.sim.observe(True).depth
        depth.box_visible, depth.box_range, depth.box_height, depth.support_height = True, .58, .10, 0.
        feet = ContactState(True, True)
        p = CommandManager(config()["velocity"])
        p.step(depth, feet, upright=True)
        p.key("2")
        depth.box_visible = False
        for _ in range(45):
            p.step(depth, feet)
        self.assertFalse(p.picking_floor)  # single cached sight from FREE is insufficient
        depth.box_visible = True
        for distance, height, support in ((.95, .10, 0.), (.5, .53, .43), (.5, .10, .03)):
            depth.box_range, depth.box_height, depth.support_height = distance, height, support
            for _ in range(2):
                p.step(depth, feet)
            self.assertFalse(p.picking_floor)
        depth.support_height = 0.
        p.step(depth, feet)
        self.assertFalse(p.picking_floor)
        p.step(depth, feet)
        self.assertTrue(p.picking_floor)
        # Arm occlusion and box tipping (0.10 -> 0.145 m) on single-wrist contact keep the latch.
        depth.box_visible = False
        for contacts in (ContactState(True, True, False, True), feet):
            p.step(depth, contacts)
            self.assertTrue(p.picking_floor)
            self.assertFalse(p.lifting)
        depth.box_visible, depth.box_height, depth.box_range = True, .145, .48
        p.step(depth, ContactState(True, True, True, False))
        self.assertTrue(p.picking_floor)
        depth.box_visible = False
        p.step(depth, ContactState(True, True, True, True))
        self.assertFalse(p.lifting)
        both = ContactState(True, True, True, True)
        p.step(depth, both)
        self.assertTrue(p.lifting and p.picking_floor)
        for _ in range(p.lift_ticks):
            p.step(depth, both, upright=True)
        self.assertEqual(p.mode, CARRY_MOVE)
        self.assertFalse(p.picking_floor)

        # Two recent floor sightings before entering Gemini 335's blind zone still latch on "2".
        p = CommandManager(config()["velocity"])
        depth.box_visible, depth.box_range, depth.box_height, depth.support_height = True, .55, .10, 0.
        p.step(depth, feet, upright=True)
        p.step(depth, feet, upright=True)
        depth.box_visible = False
        p.key("2")
        p.step(depth, feet)
        self.assertTrue(p.picking_floor)

        # Respawn ("B") clears stale floor-box memory so the next attempt cannot reuse it.
        ctrl = Controller(self.runner, config(), self.temp.name)
        s = self.sim.observe(True)
        ctrl.tick(0., s, ["]"])
        ctrl.tick(2., s, ["ENTER"])
        s.gantry, s.contacts, s.pelvis_z = "SLACK", feet, .76
        s.depth = depth
        depth.box_visible = True
        ctrl.tick(2.02, s, [], True)
        ctrl.tick(2.04, s, [], True)
        depth.box_visible = False
        ctrl.tick(2.06, s, ["B", "2"], True)
        self.assertFalse(ctrl.manager.picking_floor)

        # Immediate re-pickup after a completed FLOOR release seeds floor memory inside blind zone.
        p = CommandManager(config()["velocity"])
        p.step(depth, feet, upright=True)
        p._enter(CARRY_MOVE)
        p.observe(both, upright=True, slack=True)
        p.grip = 2
        depth.table_visible, depth.support_height, depth.box_visible = False, 0., False
        p.key("4")
        for _ in range(p.place_settle_ticks):
            p.step(depth, both, upright=True)
        self.assertEqual(p.surface, "FLOOR")
        for _ in range(p.release_ticks):
            p.step(depth, feet, upright=True)
        for _ in range(p.lift_ticks):
            p.step(depth, feet, upright=True)
        self.assertEqual(p.mode, FREE_MOVE)
        p.key("2")
        p.step(depth, feet)
        self.assertTrue(p.picking_floor)

        # Stale table height (0.53 m) re-plans dynamically to 0.10 m when the floor box appears pre-contact.
        p = CommandManager(config()["velocity"])
        depth.box_visible, depth.box_range, depth.box_height, depth.support_height = True, .60, .53, .43
        p.step(depth, feet, upright=True)
        p.key("2")
        self.assertAlmostEqual(p.planned_height, .53)
        depth.box_height, depth.support_height = .10, 0.
        p.step(depth, feet)
        self.assertAlmostEqual(p.planned_height, .10)
        self.assertAlmostEqual(p.target[0], .28)
        self.assertAlmostEqual(p.target[1], 1.20)

        # Manual mode never enables Auto floor bend allowance.
        depth.box_visible = True
        p = CommandManager(config()["velocity"])
        p.step(depth, feet, upright=True)
        p.key("ENTER")
        p.key("2")
        for _ in range(60):
            p.step(depth, feet)
        self.assertFalse(p.picking_floor)
        self.assertFalse(p.approaching_crouch)

    def test_floor_bend_direction_support_and_single_timeout(self):
        cfg = dict(config()["safety"], pickup_bend_timeout_s=3., place_bend_timeout_s=0.)
        watch = SafetySupervisor(cfg, self.temp.name)
        s = self.sim.observe(True)
        s.gantry, s.pelvis_z, s.contacts = "SLACK", .53, ContactState(True, True)

        def check(pitch, *, picking=True, approaching=False, mode=APPROACH_LIFT,
                  axis=(0., 1., 0.), bend_phase=None, cmd_z=.28, cmd_p=1.20):
            mj.mju_axisAngle2Quat(s.quat, np.array(axis), math.radians(pitch))
            cmd = np.r_[np.zeros(3), np.eye(4)[mode], cmd_z, cmd_p, -.18]
            return watch.check(s, s.depth, cmd, True, picking=picking,
                               approaching=approaching, bend_phase=bend_phase)

        s.time = 1.
        self.assertEqual(check(55.9, picking=False, approaching=False), "tilt")
        for mode in (FREE_MOVE, CARRY_MOVE, LOWER_PLACE):
            self.assertEqual(check(55.9, mode=mode), "tilt")
        s.gantry = "RELEASING"
        self.assertEqual(check(55.9), "tilt")
        s.gantry = "SLACK"
        # Confirmed floor pickup allows deep forward bend up to R22 >= -0.30 (~107.5 deg).
        for pitch in (55.9, 60., 85., 105.):
            self.assertIsNone(check(pitch, bend_phase="approach"))
        self.assertEqual(check(110., bend_phase="approach"), "tilt")
        self.assertEqual(check(-60., bend_phase="approach"), "tilt")
        self.assertEqual(check(60., axis=(1., 0., 0.), bend_phase="approach"), "tilt")
        s.contacts = ContactState()
        self.assertEqual(check(60., bend_phase="approach"), "tilt")
        s.contacts.left_foot = True
        # Shallow tilt oscillation (60 -> 50 -> 58) must NOT reset bend_since.
        s.time = 2.
        self.assertIsNone(check(50., bend_phase="approach"))
        s.time = 3.99
        self.assertIsNone(check(58., bend_phase="approach"))
        s.time = 4.
        self.assertEqual(check(58., bend_phase="approach"), "tilt")
        # One-way committed transition approach -> lift gets a fresh bounded rise window.
        s.time = 4.02
        self.assertIsNone(check(60., bend_phase="lift"))
        # Sustained upright (tilt <= 30 deg, pelvis_z >= 0.60 for >= 0.30 s) resets bend_since.
        s.pelvis_z = .70
        s.time = 4.10
        self.assertIsNone(check(20., bend_phase="lift"))
        self.assertIsNotNone(watch.bend_since)
        s.time = 4.41
        self.assertIsNone(check(20., bend_phase="lift"))
        self.assertIsNone(watch.bend_since)
        # Auto table approach (approaching=True, picking=False) allows moderate lean only (R22 >= 0.35).
        watch.reset_streaks()
        s.pelvis_z = .53
        s.time = 10.
        self.assertIsNone(check(56., picking=False, approaching=True, bend_phase="approach"))
        self.assertIsNone(check(65., picking=False, approaching=True, bend_phase="approach"))
        self.assertEqual(check(72., picking=False, approaching=True, bend_phase="approach"), "tilt")
        self.assertEqual(check(-60., picking=False, approaching=True, bend_phase="approach"), "tilt")
        self.assertEqual(check(60., picking=False, approaching=True, axis=(1., 0., 0.)), "tilt")
        s.time = 13.0
        self.assertEqual(check(60., picking=False, approaching=True, bend_phase="approach"), "tilt")
        # Standing up from a deep squat (cmd_z=0.65, cmd_p=0.30) does NOT trip stand_floor at 0.30 m;
        # normal upright stand (cmd_z=0.76, cmd_p=0.0) STILL trips stand_floor at 0.37 m.
        watch.reset_streaks()
        s.pelvis_z = .30
        self.assertIsNone(check(20., mode=FREE_MOVE, picking=False, cmd_z=.65, cmd_p=.30))
        s.pelvis_z = .37
        self.assertEqual(check(0., mode=FREE_MOVE, picking=False, cmd_z=.76, cmd_p=.0), "pelvis")
        # Setting pickup_bend_timeout_s=0 disables relaxed pickup tilt entirely.
        watch = SafetySupervisor(dict(cfg, pickup_bend_timeout_s=0), self.temp.name)
        s.pelvis_z = .53
        self.assertEqual(check(55.9), "tilt")

    def test_place_bend_direction_support_and_limits(self):
        watch = SafetySupervisor(config()["safety"], self.temp.name)
        s = self.sim.observe(True)
        s.gantry, s.pelvis_z = "SLACK", .52
        s.contacts = ContactState(True, False, True, True)

        def check(pitch, *, mode=LOWER_PLACE, placing=True, axis=(0., 1., 0.)):
            mj.mju_axisAngle2Quat(s.quat, np.array(axis), math.radians(pitch))
            cmd = np.r_[np.zeros(3), np.eye(4)[mode], .42, 1.5, -.32]
            return watch.check(s, s.depth, cmd, True, placing=placing)

        for mode in (FREE_MOVE, APPROACH_LIFT, CARRY_MOVE):
            self.assertEqual(check(58, mode=mode), "tilt")
        self.assertEqual(check(58, placing=False), "tilt")
        s.gantry = "RELEASING"
        self.assertEqual(check(58), "tilt")
        s.gantry = "SLACK"
        for pitch in (58, 85, 106):
            self.assertIsNone(check(pitch))
        self.assertEqual(check(110), "tilt")
        self.assertEqual(check(-60), "tilt")
        self.assertEqual(check(60, axis=(1., 0., 0.)), "tilt")
        self.assertEqual(check(90, axis=(.8, .6, 0.)), "tilt")
        s.contacts.left_foot = False
        self.assertEqual(check(60), "tilt")
        s.contacts.right_foot = True
        s.pelvis_z = .24
        self.assertEqual(check(60), "pelvis")
        s.pelvis_z = .56
        s.time = np.nan
        self.assertEqual(check(60), "nonfinite sensor")

    def test_place_bend_has_one_bounded_window(self):
        cfg = dict(config()["safety"], place_bend_timeout_s=3.)
        watch = SafetySupervisor(cfg, self.temp.name)
        s = self.sim.observe(True)
        s.gantry, s.contacts = "SLACK", ContactState(True, True, True, True)
        cmd = np.r_[np.zeros(3), np.eye(4)[LOWER_PLACE], .42, 1.5, -.32]

        def check(t, pitch, placing=True):
            s.time = t
            mj.mju_axisAngle2Quat(s.quat, np.array([0., 1., 0.]), math.radians(pitch))
            return watch.check(s, s.depth, cmd, True, placing=placing)

        self.assertIsNone(check(1., 60))
        self.assertIsNone(check(2., 50))
        self.assertIsNone(check(3.99, 58))
        self.assertEqual(check(4., 58), "tilt")
        self.assertIsNone(check(4.1, 0, False))
        self.assertIsNone(check(5., 60))
        watch.reset_streaks()
        self.assertIsNone(check(.1, 60))
        watch = SafetySupervisor(dict(cfg, place_bend_timeout_s=0), self.temp.name)
        self.assertEqual(check(1., 60), "tilt")

    def test_place_bend_requires_fresh_grip_and_lowering(self):
        cfg = config()
        p = CommandManager(cfg["velocity"], cfg["planner"])
        depth = self.sim.observe(True).depth
        both = ContactState(True, True, True, True)
        single = ContactState(True, True, False, True)
        p.step(depth, ContactState(), upright=True)
        p.key("2")
        for _ in range(p.lift_ticks+2):
            p.step(depth, both, upright=True)
        self.assertEqual(p.mode, CARRY_MOVE)
        p.key("4")
        for _ in range(p.place_settle_ticks-1):
            p.step(depth, both, upright=True)
        self.assertFalse(p.placing_box)
        depth.table_visible, depth.place_table_range = True, .4
        for contacts in (both, single, both, single, both):
            p.step(depth, contacts, upright=True)
            self.assertFalse(p.placing_box)
        self.assertTrue(p.crouching)
        p.step(depth, both)
        self.assertTrue(p.placing_box)
        for key in ("4", "ENTER", "1", "2", "3"):
            p.key(key)
            self.assertTrue(p.placing_box)
            self.assertTrue(p.auto)
            self.assertEqual(p.mode, LOWER_PLACE)

    def test_place_bend_release_recovery_and_fall_count(self):
        from deploy.run_sim2sim import Metrics
        runner = Mock()
        runner.step.return_value = (Q0, np.zeros(29), np.zeros(1))
        ctrl = Controller(runner, config(), self.temp.name)
        metrics = Metrics()
        s = self.sim.observe(True)
        ctrl.tick(0., s, ["]"])
        ctrl.tick(2., s, ["ENTER"])
        s.gantry = "SLACK"
        s.depth.table_visible, s.depth.place_table_range = True, .5
        s.contacts = ContactState(True, True, True, True)

        def tick(pitch, keys=()):
            s.time += .02
            mj.mju_axisAngle2Quat(s.quat, np.array([0., 1., 0.]), math.radians(pitch))
            low = ctrl.tick(2.+s.time, s, keys, True)
            metrics.record("place", self.sim, s, ctrl)
            return low

        tick(0, ["2"])
        for _ in range(ctrl.manager.lift_ticks+1):
            tick(0)
        self.assertEqual(ctrl.manager.mode, CARRY_MOVE)
        tick(0, ["4"])
        for _ in range(ctrl.manager.place_settle_ticks-1):
            tick(0)
        for angle in np.linspace(0., 85., 60):
            tick(angle)
        s.contacts = ContactState(True, True)
        for _ in range(ctrl.manager.release_ticks):
            tick(80)
        self.assertTrue(ctrl.manager.released)
        self.assertTrue(ctrl.manager.placing_box)
        for angle in np.linspace(80., 0., ctrl.manager.lift_ticks):
            tick(angle, ["4", "ENTER", "1", "3"])
        self.assertEqual(ctrl.manager.mode, FREE_MOVE)
        self.assertEqual(ctrl.state, "POLICY_ACTIVE")
        self.assertEqual(metrics.falls, 0)
        tick(0, ["A"])
        self.assertGreater(ctrl.manager.arm_return, 0.)
        self.assertEqual(ctrl.cmd[1], .25)
        low = tick(58)
        self.assertEqual((ctrl.state, ctrl.reason), ("DAMPING", "tilt"))
        np.testing.assert_array_equal(low.kp, 0.)
        frames = [json.loads(line) for line in ctrl.safety.path.read_text().splitlines()]
        self.assertTrue(any(row["placing_box"] and row["tilt_deg"] > 55 for row in frames))
        self.assertFalse(frames[-1]["placing_box"])
        self.assertEqual(frames[-1]["contacts"], vars(s.contacts))
        np.testing.assert_allclose(frames[-1]["quat"], s.quat)
        tick(48)
        tick(70)
        self.assertEqual(metrics.falls, 1)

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

    def demo(self, name, *args):
        result = subprocess.run([sys.executable, "-B", "-c", RUNNER_SETUP +
                                 "import runpy; runpy.run_module('deploy.run_sim2sim', run_name='__main__')", "--headless",
                                 "--scripted-demo", name, "--log-dir", self.temp.name, *args],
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
            manager._enter(mode)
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
        self.assertEqual(phases["lower_place"]["modes"][-1], 1)
        self.assertEqual(phases["lower_place"]["states"], ["POLICY_ACTIVE"])
        resume = phases["resume_move"]
        self.assertEqual(resume["modes"], [1])
        self.assertEqual(resume["states"], ["POLICY_ACTIVE"])
        self.assertLess(resume["xy_delta"][0], -.20)
        self.assertLess(np.linalg.norm(phases["stop"]["xy_delta"]), .10)
        self.assertIn("motion", self.demo("estop"))

    def test_floor_pickup_carry_and_release(self):
        phases = self.demo("full_cycle", "--scene", "floor_box")
        lift = phases["approach_lift"]
        self.assertEqual(lift["modes"], [2, 3])
        self.assertGreater(lift["box_pos"][2], .60)
        self.assertEqual(phases["carry_move"]["modes"], [3])
        self.assertGreater(phases["carry_move"]["both_wrists_steps"], 1000)
        self.assertEqual(phases["lower_place"]["modes"], [4, 1])
        self.assertAlmostEqual(phases["lower_place"]["box_pos"][2], .10, delta=.02)
        resume = phases["resume_move"]
        self.assertEqual(resume["modes"], [1])
        self.assertEqual(resume["states"], ["POLICY_ACTIVE"])
        self.assertLess(resume["xy_delta"][0], -.20)
        self.assertLess(np.linalg.norm(phases["stop"]["xy_delta"]), .10)

    def test_hand_fk_matches_mujoco_and_is_root_invariant(self):
        from deploy.controller.hand_fk import HandFK
        fk = HandFK()
        m, d = self.sim.m, self.sim.d
        lp, rp = m.body("left_palm_link").id, m.body("right_palm_link").id
        lh2, rh2 = m.geom("left_hand_box_2").id, m.geom("right_hand_box_2").id
        rng = np.random.default_rng(7)
        for q in (Q0, Q0 + rng.uniform(-.25, .25, 29)):
            d.qpos[:3] = [1.5, -2.3, .78]
            mj.mju_euler2Quat(d.qpos[3:7], np.array([.85, -.15, .12]), "zyx")
            d.qpos[7:36] = q
            mj.mj_kinematics(m, d)
            rot = d.xmat[m.body("pelvis").id].reshape(3, 3)
            origin = d.xpos[m.body("pelvis").id]
            pose = fk.pose(q)
            self.assertIsNotNone(pose)
            np.testing.assert_allclose(pose.left_pad, rot.T @ (d.geom_xpos[lh2] - origin), atol=1e-6)
            np.testing.assert_allclose(pose.right_pad, rot.T @ (d.geom_xpos[rh2] - origin), atol=1e-6)
            np.testing.assert_allclose(pose.left_palm, rot.T @ (d.xpos[lp] - origin), atol=1e-6)
            np.testing.assert_allclose(pose.right_palm, rot.T @ (d.xpos[rp] - origin), atol=1e-6)
            self.assertAlmostEqual(pose.distance, float(np.linalg.norm(d.geom_xpos[lh2] - d.geom_xpos[rh2])), places=6)
            self.assertAlmostEqual(pose.palm_distance, float(np.linalg.norm(d.xpos[lp] - d.xpos[rp])), places=6)
        self.assertGreater(fk.distance(Q0), .40)
        bad = Q0.copy()
        bad[15] = np.nan
        self.assertIsNone(fk.pose(bad))
        self.assertIsNone(fk.distance(Q0[:10]))

    def test_missed_grasp_hand_distance_recovery(self):
        cfg = config()
        depth = DepthFrame(np.zeros((18, 32)), box_visible=True, box_height=.53, box_range=.55, box_half_height=.10)
        far_depth = DepthFrame(np.zeros((18, 32)), box_visible=True, box_height=.53, box_range=1.20, box_half_height=.10)
        empty = ContactState(True, True)
        both = ContactState(True, True, True, True)

        # Far approach (not crouching) must never abort even if hands are close.
        m = CommandManager(cfg["velocity"], cfg.get("planner"))
        m.step(far_depth, empty, upright=True, slack=True, hand_distance=.10)
        m.key("2")
        for _ in range(30):
            m.step(far_depth, empty, upright=True, slack=True, hand_distance=.10)
        self.assertEqual(m.mode, APPROACH_LIFT)
        self.assertFalse(m.crouching)

        # Crouching APPROACH aborts after missed_grasp_ticks consecutive close-hand ticks.
        m = CommandManager(cfg["velocity"], cfg.get("planner"))
        m.observe(empty, upright=True, slack=True)
        m.key("2")
        self.assertTrue(m.crouching)
        for _ in range(m.missed_grasp_ticks - 1):
            m.step(depth, empty, upright=True, slack=True, hand_distance=.12)
            self.assertEqual(m.mode, APPROACH_LIFT)
        m.step(depth, empty, upright=True, slack=True, hand_distance=.12)
        self.assertEqual(m.mode, FREE_MOVE)
        self.assertIn("Missed box", m.notice)
        self.assertEqual(m.arm_return, 0.)

        # LIFTING, CARRY_MOVE, and waiting_to_place also abort; LOWERING does not.
        for target_phase in ("lifting", "carry", "waiting_to_place"):
            m = CommandManager(cfg["velocity"], cfg.get("planner"))
            m.observe(empty, upright=True, slack=True)
            m.key("2")
            for _ in range(2):
                m.step(depth, both, upright=True, slack=True, hand_distance=.25)
            self.assertTrue(m.lifting)
            if target_phase in ("carry", "waiting_to_place"):
                for _ in range(m.lift_ticks):
                    m.step(depth, both, upright=True, slack=True, hand_distance=.25)
                self.assertEqual(m.mode, CARRY_MOVE)
            if target_phase == "waiting_to_place":
                m.key("4")
                self.assertTrue(m.waiting_to_place)
            for _ in range(m.missed_grasp_ticks):
                m.step(depth, both, upright=True, slack=True, hand_distance=.11)
            self.assertEqual(m.mode, FREE_MOVE, target_phase)

        # Active LOWERING must NOT trigger missed-grasp abort.
        m = CommandManager(cfg["velocity"], cfg.get("planner"))
        m.observe(empty, upright=True, slack=True)
        m.key("2")
        for _ in range(m.lift_ticks + 2):
            m.step(depth, both, upright=True, slack=True, hand_distance=.25)
        m.key("4")
        for _ in range(m.place_settle_ticks):
            m.step(depth, both, upright=True, slack=True, hand_distance=.25)
        self.assertTrue(m.crouching)
        for _ in range(m.missed_grasp_ticks + 5):
            m.step(depth, both, upright=True, slack=True, hand_distance=.10)
        self.assertEqual(m.mode, LOWER_PLACE)

        # Disabled threshold never aborts.
        disabled = CommandManager(cfg["velocity"], {**cfg.get("planner", {}), "min_hand_distance_m": 0.})
        disabled.observe(empty, upright=True, slack=True)
        disabled.key("2")
        for _ in range(30):
            disabled.step(depth, empty, upright=True, slack=True, hand_distance=.05)
        self.assertEqual(disabled.mode, APPROACH_LIFT)

        # Live closed-loop check: low table (0.22 m) where hands close below 0.15 m on a missed grasp.
        low_cfg = config()
        low_cfg["table"] = {"preset": "low", "heights": [0.22, 0.28]}
        sim = Simulator(low_cfg)
        ctrl = Controller(self.runner, low_cfg, self.temp.name, auto_engage=True)
        min_hd = float("inf")
        def run_s(sec, keys=(), vx=None):
            nonlocal min_hd
            for k in range(round(sec * sim.hz)):
                ks = list(keys) if k == 0 else []
                if k == 0 and vx is not None:
                    ctrl.manager.request[0] = ctrl.manager.velocity[0] = vx
                for key in ks:
                    if key in ("9", "8", "0", "B", "P", "N", "M"):
                        sim.control(key)
                pol = k % sim.decimation == 0
                st = sim.observe(pol)
                low = ctrl.tick(sim.d.time, st, ks, pol)
                sim.step(sim.d.time, low)
                if pol and ctrl.hand_distance is not None:
                    min_hd = min(min_hd, ctrl.hand_distance)
        run_s(0.4)
        run_s(2.1, ["]"])
        run_s(1.2, ["9"])
        run_s(0.8)
        run_s(6.0, ["2"], vx=.22)
        self.assertLess(min_hd, .15)
        self.assertEqual(ctrl.manager.mode, FREE_MOVE)
        self.assertIsNone(ctrl.reason)

    def test_multi_box_scene_and_sensor(self):
        from deploy.sim.scene_builder import MULTI_BOX_STATIONS, box_geoms, respawn
        cfg = config()
        cfg["scene"] = "multi_box"
        sim = Simulator(cfg)
        m, d = sim.m, sim.d
        boxes = box_geoms(m)
        self.assertEqual(len(boxes), sum(1 for s in MULTI_BOX_STATIONS if s[2] is not None))
        self.assertEqual(len(sim.sensor.tables), sum(1 for s in MULTI_BOX_STATIONS if s[1] is not None))
        self.assertTrue(sim.sensor.multi_table)
        for g in boxes:
            self.assertEqual((m.geom_contype[g], m.geom_conaffinity[g]), (4, 91))
        for t in sim.sensor.tables:
            self.assertEqual((m.geom_contype[t], m.geom_conaffinity[t]), (8, 22))
        frame = sim.observe(True).depth
        self.assertTrue(frame.box_visible and frame.table_visible)
        self.assertAlmostEqual(frame.support_height, .43, places=4)
        self.assertAlmostEqual(frame.box_half_height, .10, places=4)
        self.assertEqual(encode(decode(encode(frame))), encode(frame))
        # Respawn preserves relative arena layout rotated by robot yaw.
        d.qpos[:2] = [2., -1.]
        d.qpos[3:7] = [math.cos(math.pi/4), 0., 0., math.sin(math.pi/4)]
        mj.mj_forward(m, d)
        respawn(m, d, "multi_box")
        np.testing.assert_allclose(d.qpos[36:39], [2., -1. + .75, .53], atol=1e-5)

        # Closed-loop smoke test: pick up station 0 box cleanly in multi_box scene.
        sim.reset()
        ctrl = Controller(self.runner, cfg, self.temp.name, auto_engage=True)
        for phase, sec, keys, vx in (("hover", .4, [], None), ("lock", 2.1, ["]"], None),
                                     ("rel", 1.5, ["9"], None), ("stand", .6, [], None),
                                     ("pick", 4.5, ["2"], .22), ("carry", 1.5, ["3", "X"], None)):
            for k in range(round(sec * sim.hz)):
                ks = list(keys) if k == 0 else []
                if k == 0 and vx is not None:
                    ctrl.manager.request[0] = ctrl.manager.velocity[0] = vx
                if "9" in ks:
                    sim.control("9")
                pol = k % sim.decimation == 0
                st = sim.observe(pol)
                low = ctrl.tick(d.time, st, ks, pol)
                sim.step(d.time, low)
        self.assertIsNone(ctrl.reason)
        self.assertEqual(ctrl.manager.mode, CARRY_MOVE)
        self.assertGreater(float(d.qpos[38]), .65)

    def test_runtime_box_and_table_preset_cycling(self):
        from deploy.config import arguments
        from deploy.sim.scene_builder import BOX_PRESETS, TABLE_PRESETS
        with patch.object(sys, "argv", ["prog", "--transport", "inproc", "--box-preset", "tall", "--table-preset", "high"]):
            _, parsed_cfg = arguments("local")
        self.assertEqual(parsed_cfg["box"]["preset"], "tall")
        self.assertEqual(parsed_cfg["box"]["half_size"], list(BOX_PRESETS["tall"]["half_size"]))
        self.assertEqual(parsed_cfg["table"]["preset"], "high")
        self.assertEqual(parsed_cfg["table"]["heights"], list(TABLE_PRESETS["high"]))

        sim = Simulator(config())
        m, d = sim.m, sim.d
        # Cycle N (box preset) -> small, and M (table preset) -> low.
        sim.control("N")
        sim.control("M")
        self.assertEqual(sim.box_preset, "small")
        self.assertEqual(sim.table_preset, "low")
        gid = m.geom("box_geom").id
        expected_half = np.array(BOX_PRESETS["small"]["half_size"])
        expected_top = TABLE_PRESETS["low"][0]
        np.testing.assert_allclose(m.geom_size[gid], expected_half)
        np.testing.assert_allclose(m.geom_aabb[gid, 3:], expected_half)
        np.testing.assert_allclose(sim.sensor.model.geom_aabb[gid, 3:], expected_half)
        self.assertAlmostEqual(float(m.body_mass[m.body("box").id]), BOX_PRESETS["small"]["mass"])
        # Box must rest stably on the resized table without sinking.
        for _ in range(100):
            mj.mj_step(m, d)
        self.assertAlmostEqual(float(d.qpos[38]), expected_top + expected_half[2], delta=.002)
        # Reset ("0") preserves active preset.
        sim.control("0")
        self.assertAlmostEqual(float(d.qpos[38]), expected_top + expected_half[2], delta=.002)

    def test_unitree_gamepad_mapping_hysteresis_and_b_priority(self):
        import struct
        from deploy.controller.gamepad_input import UnitreeGamepad, decode_wireless_remote

        def pack_remote(b2=0, b3=0, lx=0., rx=0., ry=0., l2_a=0., ly=0.):
            return struct.pack("<2BBB5f16s", 0x55, 0x51, b2, b3, lx, rx, ry, l2_a, ly, b"")

        # Invalid / powered-off / non-finite packets return None.
        self.assertIsNone(decode_wireless_remote(None))
        self.assertIsNone(decode_wireless_remote(bytes(10)))
        self.assertIsNone(decode_wireless_remote(bytes(40)))
        self.assertIsNone(decode_wireless_remote(pack_remote(ly=float("nan"))))

        # Pre-held non-safety buttons on boot must NOT fire rising edges.
        gp = UnitreeGamepad(stick_engage=0.85, stick_release=0.70, trigger_threshold=0.50)
        self.assertEqual(gp.poll(pack_remote(b2=0x04 | 0x02, b3=0x01)), [])
        self.assertEqual(gp.poll(pack_remote()), [])

        # Safety button held on boot still fires immediately.
        self.assertEqual(UnitreeGamepad().poll(pack_remote(b3=0x02)), ["["])
        self.assertEqual(UnitreeGamepad().poll(pack_remote(b2=0x08)), ["O"])

        # Lifecycle & mode rising edges (including analog L2 trigger).
        self.assertEqual(gp.poll(pack_remote(b2=0x04)), ["]"])
        self.assertEqual(gp.poll(pack_remote(b2=0x04)), [])
        self.assertEqual(gp.poll(pack_remote(b3=0x01)), ["A_ENGAGE"])
        self.assertEqual(gp.poll(pack_remote(b2=0x02)), ["1"])
        self.assertEqual(gp.poll(pack_remote(b2=0x20)), ["2"])
        self.assertEqual(gp.poll(pack_remote()), [])
        self.assertEqual(gp.poll(pack_remote(l2_a=0.60)), ["2"])
        self.assertEqual(gp.poll(pack_remote(b2=0x01)), ["3"])
        self.assertEqual(gp.poll(pack_remote(b2=0x10)), ["4"])
        self.assertEqual(gp.poll(pack_remote()), [])

        # Stick axis signs (+ly W/S, -lx A/D, -rx Q/E) and Schmitt hysteresis.
        self.assertEqual(gp.poll(pack_remote(ly=0.80, lx=-0.80, rx=-0.80)), [])
        self.assertEqual(gp.poll(pack_remote(ly=0.85, lx=-0.85, rx=-0.85)), ["W", "A", "Q"])
        self.assertEqual(gp.poll(pack_remote(ly=0.72, lx=-0.72, rx=-0.72)), [])
        self.assertEqual(gp.poll(pack_remote(ly=0.69, lx=-0.69, rx=-0.69)), ["-W", "-A", "-Q"])
        self.assertEqual(gp.poll(pack_remote(ly=0.95)), ["W"])
        self.assertEqual(gp.poll(pack_remote(ly=-0.95)), ["-W", "S"])
        self.assertEqual(gp.poll(pack_remote(lx=0.95, rx=0.95)), ["-S", "D", "E"])

        # B has highest priority and suppresses L2 in L2+B chord; releases active motion.
        self.assertEqual(gp.poll(pack_remote(b2=0x20, b3=0x02, lx=0.95, rx=0.95)), ["-D", "-E", "["])
        self.assertEqual(gp.poll(pack_remote(b2=0x20, b3=0x02, ly=0.95)), [])
        self.assertEqual(gp.poll(pack_remote(ly=0.95)), [])  # suppressed until neutral
        self.assertEqual(gp.poll(pack_remote(ly=0.0)), [])
        self.assertEqual(gp.poll(pack_remote(ly=0.90)), ["W"])

        # SELECT emits motion release + ESTOP "O".
        self.assertEqual(gp.poll(pack_remote(b2=0x08, ly=0.90)), ["-W", "O"])

    def test_real_damping_kd_fsm_engage_and_direct_mode_manager(self):
        from deploy.controller.safety import REAL_DAMPING_KD, REAL_PASSIVE_KD

        real_cfg = config(ROOT / "configs/g1_box_carry_real.yaml")
        np.testing.assert_allclose(real_cfg["safety"]["damping_kd"], REAL_DAMPING_KD)
        np.testing.assert_allclose(real_cfg["safety"]["passive_kd"], REAL_PASSIVE_KD)
        np.testing.assert_allclose(damping().kd, 1.5 * KD)
        np.testing.assert_allclose(damping(REAL_DAMPING_KD).kd, REAL_DAMPING_KD)
        np.testing.assert_array_equal(damping(REAL_DAMPING_KD).kp, 0.)

        runner = Mock()
        runner.step.return_value = (Q0, np.zeros(29), np.zeros(1))
        ctrl = Controller(runner, real_cfg, self.temp.name)
        s = self.sim.observe(True)
        s.gantry = "SLACK"
        s.pelvis_z = .76
        s.quat[:] = [1., 0., 0., 0.]
        self.assertEqual(ctrl.state, "PASSIVE")
        np.testing.assert_allclose(ctrl.low.kd, REAL_PASSIVE_KD)

        # START ("]") enters LOCK_DEFAULT_POSE and waits for A_ENGAGE after 2s ramp.
        ctrl.tick(0.0, s, ["]"])
        self.assertEqual(ctrl.state, "LOCK_DEFAULT_POSE")
        ctrl.tick(2.0, s, [])
        self.assertEqual(ctrl.state, "LOCK_DEFAULT_POSE")
        self.assertIn("READY (press A", ctrl.display_status)
        ctrl.tick(2.02, s, ["A_ENGAGE"], True)
        self.assertEqual(ctrl.state, "POLICY_ACTIVE")
        self.assertTrue(ctrl.manager.auto)
        # Pressing A again during POLICY_ACTIVE must NOT toggle Auto -> Manual.
        ctrl.tick(2.04, s, ["A_ENGAGE"], True)
        self.assertTrue(ctrl.manager.auto)

        # Direct mode select works without wrist contact, while ramp_motion accelerates smoothly.
        ctrl.tick(2.06, s, ["W"], True)
        np.testing.assert_allclose(ctrl.manager.request, [.70, 0., 0.])
        self.assertLess(ctrl.manager.velocity[0], .10)
        self.assertGreater(ctrl.manager.velocity[0], 0.)
        ctrl.tick(2.08, s, ["3"], True)
        self.assertEqual(ctrl.manager.mode, CARRY_MOVE)
        ctrl.tick(2.10, s, ["4"], True)
        self.assertEqual(ctrl.manager.mode, LOWER_PLACE)
        ctrl.tick(2.12, s, ["1"], True)
        self.assertEqual(ctrl.manager.mode, FREE_MOVE)

        # Forced B damping uses REAL_DAMPING_KD.
        ctrl.tick(2.14, s, ["["])
        self.assertEqual(ctrl.state, "DAMPING")
        np.testing.assert_allclose(ctrl.low.kd, REAL_DAMPING_KD)
        np.testing.assert_array_equal(ctrl.low.kp, 0.)

    def test_unitree_dds_bridge_pack_crc_fk_and_depth_client(self):
        import base64
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        import cv2
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        from deploy.controller.safety import REAL_DAMPING_KD
        from deploy.protocol.transport import (
            OrinDepthClient, PelvisHeightFK, UnitreeDDSBridge, pack_lowcmd, preprocess_depth_mm,
        )

        # 1. PelvisHeightFK matches MuJoCo standing foot-sphere clearance within 2 mm.
        m, d = self.sim.m, self.sim.d
        d.qpos[:3] = [0., 0., 0.80]
        d.qpos[3:7] = [1., 0., 0., 0.]
        d.qpos[7:36] = Q0
        mj.mj_kinematics(m, d)
        foot_ids = [i for i in range(m.ngeom) if "foot_sphere" in (m.geom(i).name or "")]
        expected_z = float(0.80 - min(d.geom_xpos[i, 2] - m.geom_size[i, 0] for i in foot_ids))
        self.assertAlmostEqual(PelvisHeightFK().height(Q0, np.array([1., 0., 0., 0.])), expected_z, delta=0.002)

        # 2. pack_lowcmd clamps gains/effort, sets mode_pr=0, mode_machine=5, valid CRC.
        crc = CRC()
        msg = unitree_hg_msg_dds__LowCmd_()
        cmd = LowCmd(Q0, np.full(29, 999.), np.full(29, -5.), np.zeros(29), np.full(29, 999.))
        self.assertTrue(pack_lowcmd(cmd, msg, crc, mode_machine=5))
        self.assertEqual((msg.mode_pr, msg.mode_machine), (0, 5))
        self.assertEqual(msg.crc, int(crc.Crc(msg)))
        for i in range(29):
            self.assertEqual(msg.motor_cmd[i].mode, 1)
            self.assertEqual(msg.motor_cmd[i].kp, 300.0)
            self.assertEqual(msg.motor_cmd[i].kd, 0.0)
            self.assertLessEqual(abs(msg.motor_cmd[i].tau), float(MOTORS["effort_limit"][i]) + 1e-4)
        for i in range(29, 35):
            self.assertEqual(msg.motor_cmd[i].mode, 0)

        # Non-finite input forces safe damping fallback and returns False.
        bad_q = Q0.copy()
        bad_q[3] = float("nan")
        self.assertFalse(pack_lowcmd(LowCmd(bad_q, KP, KD), msg, crc, fallback_kd=REAL_DAMPING_KD))
        for i in range(29):
            self.assertEqual(msg.motor_cmd[i].kp, 0.0)
            self.assertAlmostEqual(msg.motor_cmd[i].kd, float(REAL_DAMPING_KD[i]), places=4)
            self.assertEqual(msg.motor_cmd[i].tau, 0.0)

        # 3. dry_run=True never publishes.
        bridge = UnitreeDDSBridge(dry_run=True)
        bridge.send(LowCmd(Q0, KP, KD))
        self.assertEqual(bridge.dry_run_tx_count, 1)
        self.assertEqual(bridge.tx_count, 0)
        self.assertIsNone(bridge._pub)

        # 4. preprocess_depth_mm handles 0 (no-return) and >2m clipping cleanly.
        raw_mm = np.full((480, 848), 1000, dtype=np.uint16)
        raw_mm[:100, :] = 0
        raw_mm[400:, :] = 5000
        norm = preprocess_depth_mm(raw_mm)
        self.assertEqual(norm.shape, (1, 1, 18, 32))
        self.assertEqual(norm.dtype, np.float32)
        self.assertAlmostEqual(float(norm[0, 0, 0, 16]), 1.0, places=3)
        self.assertAlmostEqual(float(norm[0, 0, 9, 16]), 0.5, places=3)
        self.assertAlmostEqual(float(norm[0, 0, -1, 16]), 1.0, places=3)

        # 5. OrinDepthClient decodes both /cameras/depth.png and /cameras/snapshot fallback.
        ok, png_buf = cv2.imencode(".png", raw_mm)
        self.assertTrue(ok)
        png_bytes = png_buf.tobytes()
        for use_snapshot in (False, True):
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_):
                    pass
                def do_GET(self):
                    if self.path == "/cameras/depth.png" and not use_snapshot:
                        self.send_response(200)
                        self.send_header("Content-Type", "image/png")
                        self.send_header("Content-Length", str(len(png_bytes)))
                        self.end_headers()
                        self.wfile.write(png_bytes)
                    elif self.path == "/cameras/snapshot" and use_snapshot:
                        body = json.dumps({"ego_depth_png_b64": base64.b64encode(png_bytes).decode()}).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    else:
                        self.send_response(404)
                        self.end_headers()
            try:
                srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            except PermissionError:
                self.skipTest("loopback socket bind forbidden in sandbox")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            client = OrinDepthClient(f"http://127.0.0.1:{srv.server_address[1]}", poll_hz=30.0)
            try:
                deadline = time.monotonic() + 2.0
                while not client.is_live() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(client.is_live(), f"use_snapshot={use_snapshot}")
                np.testing.assert_allclose(client.latest().image, norm, atol=1e-5)
            finally:
                client.close()
                srv.shutdown()
                srv.server_close()

    def test_orin_server_patch_script(self):
        src = Path("/home/xuk/workspace/sonic/GR00T-WholeBodyControl/G1_deploy/g1_onboard_server.py")
        if not src.exists():
            self.skipTest("sonic g1_onboard_server.py reference not present")
        dst = Path(self.temp.name) / "g1_onboard_server.py"
        dst.write_bytes(src.read_bytes())
        script = ROOT / "tools/fix_orin_onboard_service.sh"
        subprocess.run(["bash", str(script), "--patch-file", str(dst)], check=True)
        patched_once = dst.read_text(encoding="utf-8")
        # Idempotent second run.
        subprocess.run(["bash", str(script), "--patch-file", str(dst)], check=True)
        self.assertEqual(dst.read_text(encoding="utf-8"), patched_once)
        self.assertIn("class NullHandWorker:", patched_once)
        self.assertIn("NullHandWorker(str(exc))", patched_once)
        self.assertIn('path == "/cameras/depth.png"', patched_once)
        # Extract NullHandWorker AST and confirm it instantiates and serves all methods.
        tree = ast.parse(patched_once)
        cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NullHandWorker")
        ns = {"Dict": dict, "Any": object}
        exec(compile(ast.Module([cls_node], []), str(dst), "exec"), ns)
        stub = ns["NullHandWorker"]("missing 1a86:55ec")
        self.assertFalse(stub.get_state()["connected"])
        self.assertTrue(stub.list_primitives()["ok"])
        self.assertFalse(stub.command([0]*6)["ok"])
        self.assertFalse(stub.set_primitive()["ok"])
        self.assertFalse(stub.calibrate_touch()["ok"])

    def test_real_robustness_watchdog_dump_backward_cap_and_motor_faults(self):
        from types import SimpleNamespace
        from deploy.protocol.transport import UnitreeDDSBridge

        # 1. Config values & SafetySupervisor buffer sizes.
        real_cfg = config(ROOT / "configs/g1_box_carry_real.yaml")
        self.assertEqual(real_cfg["safety"]["watchdog"], 0.25)
        self.assertEqual(real_cfg["safety"]["blackbox_frames"], 2000)
        self.assertEqual(real_cfg["velocity"]["backward_limit"], 0.35)
        self.assertEqual(SafetySupervisor(config()["safety"], self.temp.name).frames.maxlen, 500)
        self.assertEqual(SafetySupervisor(real_cfg["safety"], self.temp.name).frames.maxlen, 2000)

        # 2. Asymmetric backward speed limit caps -vx without affecting +vx.
        mgr = CommandManager(real_cfg["velocity"], real_cfg.get("planner"))
        mgr.key("W")
        self.assertAlmostEqual(mgr.request[0], 0.70)
        mgr.key("-W")
        mgr.key("S")
        self.assertAlmostEqual(mgr.request[0], -0.35)
        # Lowering hold_speed[0] below backward_limit still uses the smaller speed.
        mgr.hold_speed[0] = 0.20
        mgr._apply_axis(0)
        self.assertAlmostEqual(mgr.request[0], -0.20)

        # 3. Immediate blackbox dump on non-policy-tick fault + extra telemetry fields.
        runner = Mock()
        runner.step.return_value = (Q0, np.zeros(29), np.zeros(1))
        ctrl = Controller(runner, real_cfg, self.temp.name)
        s = self.sim.observe(True)
        s.gantry = "SLACK"
        s.pelvis_z = 0.75
        s.quat[:] = [1., 0., 0., 0.]
        ctrl.tick(0.0, s, ["]"])
        ctrl.tick(2.0, s, ["A_ENGAGE"], True)
        ctrl.fault("state heartbeat", 2.01, s)
        ctrl.tick(2.012, s, [], policy_tick=False, extra={"state_age_ms": 260.5, "bms_soc": 20, "bms_v": 44.84})
        self.assertIsNotNone(ctrl.safety.path)
        self.assertTrue(ctrl._fault_dumped)
        dumped_path = ctrl.safety.path
        dumped_bytes = dumped_path.read_bytes()
        last = json.loads(dumped_path.read_text().splitlines()[-1])
        self.assertEqual(last["reason"], "state heartbeat")
        self.assertEqual(last["state"], "DAMPING")
        self.assertEqual(last["state_age_ms"], 260.5)
        self.assertEqual(last["bms_soc"], 20)
        self.assertEqual(last["bms_v"], 44.84)
        # Subsequent non-ESTOP ticks and finish() must not overwrite the immediate fault dump.
        ctrl.tick(2.032, s, [], policy_tick=True)
        ctrl.finish()
        self.assertEqual(dumped_path.read_bytes(), dumped_bytes)

        # 4. UnitreeDDSBridge.recv() ignores idle mode=0 with motorstate=0, flags motorstate!=0.
        bridge = UnitreeDDSBridge(dry_run=True)
        def make_raw(mode_val, mstate_val):
            ms = [SimpleNamespace(q=float(Q0[i]), dq=0.0, tau_est=0.0, mode=mode_val, motorstate=mstate_val)
                  for i in range(29)]
            imu = SimpleNamespace(quaternion=[1., 0., 0., 0.], gyroscope=[0., 0., 0.])
            return SimpleNamespace(motor_state=ms, imu_state=imu, wireless_remote=bytes(40), mode_machine=5)

        bridge._on_lowstate(make_raw(0, 0))
        self.assertIsNotNone(bridge.recv())
        self.assertEqual(bridge.motor_faults(), [])
        bridge._on_lowstate(make_raw(1, 4))
        self.assertIsNotNone(bridge.recv())
        self.assertEqual(len(bridge.motor_faults()), 29)
        self.assertEqual(bridge.motor_faults()[0][2], 4)

    def test_box_34_30_29_arena_and_pickup(self):
        from deploy.config import arguments
        from deploy.sim.scene_builder import BOX_34_30_29_STATIONS, BOX_PRESETS, box_geoms, respawn

        with patch.object(sys, "argv", ["prog", "--transport", "inproc", "--scene", "box_34_30_29", "--box-preset", "box34_w29"]):
            _, parsed_cfg = arguments("local")
        self.assertEqual(parsed_cfg["scene"], "box_34_30_29")
        self.assertEqual(parsed_cfg["box"]["preset"], "box34_w29")
        self.assertEqual(parsed_cfg["box"]["half_size"], list(BOX_PRESETS["box34_w29"]["half_size"]))

        cfg = config()
        cfg["scene"] = "box_34_30_29"
        sim = Simulator(cfg)
        m, d = sim.m, sim.d
        boxes = box_geoms(m)
        self.assertEqual(len(boxes), 10)
        self.assertEqual(len(sim.sensor.tables), sum(1 for s in BOX_34_30_29_STATIONS if s[1] is not None))
        self.assertEqual(len(sim.sensor.tables), 8)
        self.assertTrue(sim.sensor.multi_table)

        # Verify all 3 orientations exist with exact collision masks.
        sizes = {tuple(np.round(m.geom_size[g], 3)) for g in boxes}
        self.assertEqual(sizes, {(0.17, 0.15, 0.145), (0.15, 0.17, 0.145), (0.15, 0.145, 0.17)})
        for g in boxes:
            self.assertEqual((m.geom_contype[g], m.geom_conaffinity[g]), (4, 91))
        for t in sim.sensor.tables:
            self.assertEqual((m.geom_contype[t], m.geom_conaffinity[t]), (8, 22))

        frame = sim.observe(True).depth
        self.assertTrue(frame.box_visible and frame.table_visible)
        self.assertAlmostEqual(frame.support_height, 0.54, places=4)
        self.assertAlmostEqual(frame.box_half_height, 0.145, places=4)

        # Respawn preserves relative layout rotated by robot yaw.
        d.qpos[:2] = [1.0, -2.0]
        d.qpos[3:7] = [math.cos(math.pi / 4), 0., 0., math.sin(math.pi / 4)]
        mj.mj_forward(m, d)
        respawn(m, d, "box_34_30_29")
        np.testing.assert_allclose(d.qpos[36:39], [1.0, -2.0 + 0.75, 0.54 + 0.145], atol=1e-5)

        # Closed-loop smoke test: pick up station 0 (0.54 m table, box34_w30) cleanly into CARRY_MOVE.
        sim.reset()
        ctrl = Controller(self.runner, cfg, self.temp.name, auto_engage=True)
        for phase, sec, keys, vx in (("hover", .4, [], None), ("lock", 2.1, ["]"], None),
                                     ("rel", 1.5, ["9"], None), ("stand", .6, [], None),
                                     ("pick", 5.0, ["2"], .22), ("carry", 1.5, ["3", "X"], None)):
            for k in range(round(sec * sim.hz)):
                ks = list(keys) if k == 0 else []
                if k == 0 and vx is not None:
                    ctrl.manager.request[0] = ctrl.manager.velocity[0] = vx
                if "9" in ks:
                    sim.control("9")
                pol = k % sim.decimation == 0
                st = sim.observe(pol)
                low = ctrl.tick(d.time, st, ks, pol)
                sim.step(d.time, low)
        self.assertIsNone(ctrl.reason)
        self.assertEqual(ctrl.manager.mode, CARRY_MOVE)
        self.assertGreater(float(d.qpos[38]), 0.68)

    def test_long_table_75cm_four_legs_scene(self):
        from deploy.sim.scene_builder import box_geoms, respawn
        from src.blinkmimic.table_geom import SLAB_HZ

        cfg = config()
        cfg["scene"] = "long_table"
        sim = Simulator(cfg)
        m, d = sim.m, sim.d
        boxes = box_geoms(m)
        self.assertEqual(len(boxes), 3)
        self.assertEqual(len(sim.sensor.tables), 1)
        tgid = sim.sensor.tables[0]
        self.assertEqual(m.geom(tgid).name, "table_0_geom")
        np.testing.assert_allclose(m.geom_size[tgid], [0.35, 0.90, SLAB_HZ], atol=1e-6)
        self.assertAlmostEqual(float(d.geom_xpos[tgid, 2] + m.geom_size[tgid, 2]), 0.75, places=6)
        self.assertEqual((m.geom_contype[tgid], m.geom_conaffinity[tgid]), (8, 22))

        # Verify 4 legs at the four corners from z=0 to tabletop underside (0.72 m).
        legs = sim.sensor.table_posts[tgid]
        self.assertEqual(len(legs), 4)
        self.assertEqual([m.geom(g).name for g in legs], [f"table_0_pedestal_{i}_geom" for i in range(4)])
        expected_xy = {(0.91 + 0.305, 0.855), (0.91 + 0.305, -0.855),
                       (0.91 - 0.305, 0.855), (0.91 - 0.305, -0.855)}
        actual_xy = set()
        for lg in legs:
            self.assertEqual((m.geom_contype[lg], m.geom_conaffinity[lg]), (8, 22))
            self.assertAlmostEqual(float(d.geom_xpos[lg, 2] - m.geom_size[lg, 2]), 0.0, places=6)
            self.assertAlmostEqual(float(d.geom_xpos[lg, 2] + m.geom_size[lg, 2]), 0.75 - 2 * SLAB_HZ, places=6)
            actual_xy.add((round(float(d.geom_xpos[lg, 0]), 3), round(float(d.geom_xpos[lg, 1]), 3)))
        self.assertEqual(actual_xy, expected_xy)

        # Verify all 3 boxes sit cleanly on the 0.75 m tabletop.
        for bg in boxes:
            self.assertAlmostEqual(sim.sensor.support_height(d, bg), 0.75, places=5)
            self.assertAlmostEqual(float(d.geom_xpos[bg, 2] - m.geom_size[bg, 2]), 0.75, places=5)

        # Verify respawn rotates tabletop, 4 legs, and 3 boxes together around robot yaw.
        d.qpos[:2] = [1.0, -0.5]
        d.qpos[3:7] = [math.cos(math.pi / 4), 0., 0., math.sin(math.pi / 4)]
        mj.mj_forward(m, d)
        respawn(m, d, "long_table")
        np.testing.assert_allclose(d.geom_xpos[tgid, :2], [1.0, -0.5 + 0.91], atol=1e-5)
        np.testing.assert_allclose(d.qpos[36:39], [1.0, -0.5 + 0.75, 0.75 + 0.145], atol=1e-5)
        np.testing.assert_allclose(d.geom_xpos[legs[0], :2], [1.0 - 0.855, -0.5 + 0.91 + 0.305], atol=1e-5)

        # Closed-loop check on 75 cm 4-legged long table: zero safety faults and zero robot-table/leg collisions.
        sim.reset()
        tbl_bodies = {m.body(n).id for n in ("table_0", *(f"table_0_pedestal_{i}" for i in range(4)))}
        box_body = m.body("box").id
        ctrl = Controller(self.runner, cfg, self.temp.name, auto_engage=True)
        for sec, keys, vx in ((.4, [], None), (2.1, ["]"], None), (1.5, ["9"], None),
                              (.6, [], None), (4.5, ["2"], .22)):
            for k in range(round(sec * sim.hz)):
                ks = list(keys) if k == 0 else []
                if k == 0 and vx is not None:
                    ctrl.manager.request[0] = ctrl.manager.velocity[0] = vx
                if "9" in ks:
                    sim.control("9")
                pol = k % sim.decimation == 0
                st = sim.observe(pol)
                low = ctrl.tick(d.time, st, ks, pol)
                sim.step(d.time, low)
                for c in d.contact:
                    b0, b1 = int(m.geom_bodyid[c.geom[0]]), int(m.geom_bodyid[c.geom[1]])
                    self.assertFalse(
                        (b0 in tbl_bodies and 0 < b1 < box_body) or (b1 in tbl_bodies and 0 < b0 < box_body),
                        f"unexpected robot-table/leg contact: {m.geom(c.geom[0]).name} <-> {m.geom(c.geom[1]).name}",
                    )
        self.assertIsNone(ctrl.reason)
        self.assertEqual(ctrl.state, "POLICY_ACTIVE")

    def test_existing_repo_untouched(self):
        # Pin the Wave 1 source content independently of whether it has been committed.
        path = ROOT.parent / "src/blinkmimic/box_carry.py"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "807f9914abfdea87a0dea919da124228308a4e017dc8fbbb594d242a78cb684d")



if __name__ == "__main__":
    unittest.main()
