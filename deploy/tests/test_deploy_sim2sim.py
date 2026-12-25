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
from deploy.controller.g1_deploy_onnx import Heartbeat, StateWatchdog, hud
from deploy.protocol.messages import ContactState, LowCmd, SimControlMsg
from deploy.protocol.transport import InProcBridge, SocketLoopbackBridge, encode, decode, HEADER
from deploy.sim.depth_sensor import clean_depth, GROUP, NEAR, SENSOR_NEAR
from deploy.sim.run_sim_loop import Simulator, Watchdog
from deploy.sim.scene_builder import placements

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
TRANSITIONS = ["PASSIVE", "LOCK_DEFAULT_POSE", "POLICY_ACTIVE", "ESTOP"]


class DeployTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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
        self.assertEqual(meta["iteration"], "8500")
        self.assertEqual(meta["tri_variant"], "direct_body_p2")
        self.assertEqual(json.loads(meta["depth_raw_hw"]), [27, 48])
        io = session.get_inputs()+session.get_outputs()
        self.assertEqual([a.name for a in io], ["body_history", "depth_image", "command", "alpha_d",
                                                "actions", "latent_z_b", "raw_finite", "raw_max_abs"])
        self.assertEqual([a.shape for a in io], [[1, 10, 93], [1, 1, 18, 32], [1, 10], [1, 1],
                                                 [1, 29], [1, 256], [1, 1], [1, 1]])
        self.assertTrue(all(a.type == ("tensor(bool)" if a.name == "raw_finite" else "tensor(float)") for a in io))
        p, iteration = load(CHECKPOINT)
        self.assertEqual(iteration, 8500)
        self.assertLess(verify(p, MODEL).max(), 1e-5)
        subprocess.run([sys.executable, "-B", "-c",
                        "import sys, deploy.run_sim2sim as r; r.OnnxRunner(); "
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
            self.assertTrue(np.all(m.geom_contype[robot] == 2) and np.all(m.geom_conaffinity[robot] == 5))
            for name, bits in zip(("ground", "box_geom", "pickup_table_geom", "place_table_geom"),
                                  ((1, 15), (4, 11), (8, 6), (8, 6))):
                i = m.geom(name).id
                self.assertEqual((m.geom_contype[i], m.geom_conaffinity[i]), bits)
                np.testing.assert_allclose(m.geom_friction[i], [1, .005, .0001])
            self.assertEqual(m.body("box").mass[0], 2)
            self.assertEqual(m.geom("box_geom").condim[0], 4)
            np.testing.assert_allclose(m.geom_size[m.geom("box_geom").id], [.10, .10, .10])
            np.testing.assert_allclose(sim.d.qpos[36:39], [.7, 0, .53])
            np.testing.assert_allclose(sim.d.mocap_pos, [[.7, 0, .42], [1.8, 0, .45]])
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
        frame = sensor.capture(d)
        self.assertEqual(set(vars(frame)), {"image", "timestamp"})
        self.assertAlmostEqual(frame.timestamp, d.time)
        self.assertEqual(frame.image.shape, (1, 1, 18, 32))
        self.assertEqual(frame.image.dtype, np.float32)
        self.assertTrue(0 <= frame.image.min() <= frame.image.max() <= 1)
        self.assertFalse(np.shares_memory(sensor.model.geom_group, self.sim.m.geom_group))
        self.assertTrue(np.any(sensor.model.geom_group != self.sim.m.geom_group))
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
        image.time += .02
        watch.observe(100.020, image)
        self.assertIsNone(watch.fault(100.020))
        self.assertEqual(watch.fault(100.081), "state heartbeat")
        # A fresh state cannot mask a missing or stalled depth stream.
        for first in (no_image, image):
            watch = StateWatchdog(.060)
            watch.observe(100., first)
            for tick in range(1, 13):
                now = 100.+tick*.02
                no_image.time, no_image.sequence = first.time + tick*.02, first.sequence + tick
                watch.observe(now, no_image)
                self.assertIsNone(watch.fault(now))
            no_image.time += .02
            no_image.sequence += 1
            watch.observe(100.26, no_image)
            self.assertEqual(watch.fault(100.26), "depth heartbeat")
            image.time = image.depth.timestamp = no_image.time + .02
            image.sequence = no_image.sequence + 1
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
        self.assertIn("alpha_d=0.40 pose=[0.70,0.48,-0.12] load=False", out.getvalue())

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

    def test_delivery_epoch_and_inference_fault(self):
        ctrl = Controller(self.runner, config(), Path(self.temp.name))
        s = self.sim.observe(True)
        ctrl.enter("POLICY_ACTIVE", 0., s)
        ctrl.tick(0., s, [], True)
        self.assertIsNotNone(self.runner.pending)
        self.assertFalse(self.runner.previous.any())
        ctrl.abort(.001, s)
        ctrl.delivered()
        self.assertFalse(self.runner.previous.any())
        self.assertIsNone(self.runner.pending)
        self.assertEqual(ctrl.state, "DAMPING")

        ctrl = Controller(self.runner, config(), Path(self.temp.name))
        ctrl.enter("POLICY_ACTIVE", 0., s)
        ctrl.tick(0., s, [], True)
        ctrl.delivered()
        self.assertTrue(self.runner.previous.any())
        before = self.runner.history.copy()
        ctrl.tick(.02, s, [], True)
        self.assertEqual(ctrl.inferences, 1)
        np.testing.assert_array_equal(before, self.runner.history)
        ctrl.manager.held = True
        ctrl.tick(.03, s, ["B"], False)
        self.assertFalse(ctrl.manager.held or self.runner.previous.any())
        self.assertIsNone(ctrl.depth)
        self.sim.control("B")
        new = self.sim.observe(True)
        from unittest.mock import patch
        with patch.object(self.runner, "candidate", side_effect=RuntimeError("injected")):
            ctrl.tick(.04, new, [], True)
        self.assertEqual(ctrl.state, "DAMPING")
        self.assertIn("policy inference", ctrl.reason)
        self.assertIsNone(self.runner.pending)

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
        self.assertEqual(self.runner.inputs(s, s.depth, cmd)["alpha_d"].item(), 1)
        self.assertIsNone(self.runner.alpha_d)

    def test_braking_and_benchmark(self):
        from deploy.controller.perception import Measurement
        from tools.eval_v3_stability import cases, MODES
        from types import SimpleNamespace

        p = CommandManager(config()["velocity"])
        p.request[0] = .8
        for i in range(40):
            p.step(Measurement(i*.02), i*.02)
            self.assertAlmostEqual(p.velocity[0], (i+1)*.02)
        p.request[0] = 0.
        for i in range(80):
            p.step(Measurement(1+i*.02), 1+i*.02)
            self.assertAlmostEqual(p.velocity[0], .8-(i+1)*.01)
        p.velocity[0], p.request[0] = .005, -.8
        p.step(Measurement(3.), 3.)
        self.assertEqual(p.velocity[0], 0.)
        p.step(Measurement(3.02), 3.02)
        self.assertAlmostEqual(p.velocity[0], -.02)

        args = SimpleNamespace(cohort=None, seconds=180, model=MODEL, output=Path(self.temp.name)/"out")
        self.assertEqual({case[4] for case in cases(args)}, {.5})
        args.cohort = Mock()
        args.cohort.read_text.return_value = '["A_03", "B_10"]'
        suite = list(cases(args))
        self.assertTrue(all(case[4] == .5 and not case[2] for case in suite))
        required = [(mode, name) for mode in MODES for name in
                    ("A_03", "B_10", "forward", "fast", "reverse", "lateral", "turn")]
        self.assertCountEqual([(case[0], case[1]) for case in suite], required)

    def test_commands_and_keyboard(self):
        keys = Keyboard()
        for k in [257, 32, 91, 93, 119, 79]:
            keys.callback(k)
        self.assertEqual(keys.poll(), ["ENTER", " ", "[", "]", "W", "O"])
        cfg = config()
        p = CommandManager(cfg["velocity"], cfg.get("planner"))
        from deploy.controller.perception import Measurement
        now = 0.

        def tick(distance=.7, hands=(False, False), height=.53, supported=False):
            nonlocal now
            now += .02
            box = (height, distance, height-.10) if distance else None
            measurement = Measurement(now, box, (.66, distance) if distance else None, (*hands, height), supported)
            cmd = p.step(measurement, now)
            self.assertEqual(cmd[3:7].sum(), 1)
            return cmd

        p.request[:] = [.01, 0., .019]
        np.testing.assert_array_equal(tick()[:3], 0)
        p.key("2")
        tick(None)
        self.assertFalse(p.crouching)
        tick(1.2)
        self.assertFalse(p.crouching)
        tick()
        self.assertTrue(p.crouching)
        pose = p.pose.copy()
        for _ in range(8):
            tick(None)
            self.assertEqual(p.status, "STALE")
            np.testing.assert_array_equal(pose, p.pose)
        tick(None)
        self.assertEqual(p.status, "UNKNOWN")
        self.assertFalse(p.crouching)
        for _ in range(60):
            prev = p.pose
            tick(hands=(True, False))
            self.assertTrue(np.all(np.abs(prev-p.pose) <= LIMIT+1e-7))
        np.testing.assert_allclose(p.pose, [.65, .594, -.12])
        both = (True, True)
        tick(hands=both)
        self.assertFalse(p.lifting)
        cmd = tick(hands=both)
        self.assertTrue(p.lifting)
        self.assertEqual(p.mode, APPROACH_LIFT)
        np.testing.assert_array_equal(cmd[:3], 0.)
        for _ in range(60):
            tick(hands=both)
        self.assertFalse(p.held)
        tick(hands=both, height=.59)
        self.assertEqual(p.mode, CARRY_MOVE)
        p.key("4")
        tick(1.8, both)
        self.assertFalse(p.crouching)
        tick(.7, both)
        self.assertTrue(p.crouching)
        for _ in range(3):
            tick(supported=True)
            self.assertFalse(p.released)
            self.assertEqual(p.mode, LOWER_PLACE)
        tick(supported=True)
        self.assertTrue(p.released)
        for _ in range(59):
            tick()
        self.assertEqual(p.mode, FREE_MOVE)
        p.key("2")
        tick(hands=both)
        tick(hands=both)
        for _ in range(3):
            tick()
        self.assertEqual((p.mode, p.fault), (FREE_MOVE, "load lost"))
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
        s.quat = np.array([0., 1., 0., 0.])
        s.time += .02
        s.sequence += 1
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
        s.reset_id += 1
        s.quat = np.array([1., 0., 0., 0.])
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
        s.quat = np.array([0., 1., 0., 0.])
        s.time += .02
        s.sequence += 1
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
        result = subprocess.run([sys.executable, "-B", "-m", "deploy.run_sim2sim", "--headless",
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
        self.assertLess(stand["tilt_max_rad"], .25)

    def test_scripted_full_cycle_and_estop_demos(self):
        phases = self.demo("full_cycle")
        # No signed-off calibration in the shipped config. Requests must fail closed.
        for name in ("approach_lift", "carry_move", "lower_place"):
            self.assertEqual(phases[name]["modes"], [1])
            self.assertEqual(phases[name]["both_wrists_steps"], 0)
        self.assertIn("motion", self.demo("estop"))

    def test_blind_control(self):
        def trace(poison, wire):
            self.sim.reset()
            ctrl = Controller(OnnxRunner(), config(), self.temp.name)
            ctrl.enter("POLICY_ACTIVE", 0., self.sim.observe(True))
            results = []
            for i in range(100):
                s = self.sim.observe(True)
                if poison:
                    s.gantry, s.pelvis_z, s.contacts = "SLACK", -.1, ContactState(True, True, True, True)
                    s.sim_contacts, s.geom_xpos, s.geom_xmat = np.nan, np.zeros(3), np.zeros(9)
                    s.depth.box_visible, s.depth.table_visible, s.depth.box_height = True, True, .2
                if wire:
                    s = decode(encode(s))
                keys = {0:["2"], 15:["3"], 30:["4"], 50:["W"], 85:["X"]}.get(i, [])
                low = ctrl.tick(s.time, s, keys, True)
                ctrl.delivered()
                self.assertEqual(ctrl.state, "POLICY_ACTIVE")
                results.append((low.q_des.tobytes(), ctrl.cmd.tobytes(), ctrl.manager.status,
                                ctrl.manager.held, ctrl.manager.mode, ctrl.manager.fault))
                for _ in range(self.sim.decimation):
                    self.sim.step(self.sim.d.time, low)
            self.assertEqual(ctrl.inferences, 100)
            return results
        for wire in (True, False):
            self.assertEqual(trace(False, wire), trace(True, wire))

    def test_calibrated_plane_crosscheck(self):
        from deploy.controller.perception import RobotEstimate, MOUNT_POS
        estimate = RobotEstimate({})
        s = self.sim.observe(True)
        self.assertIsNone(estimate.measure(s, s.depth).load)
        d = estimate.data
        torso = d.xmat[estimate.torso].reshape(3, 3)
        origin_z = estimate.height+d.xpos[estimate.torso, 2]+(torso @ MOUNT_POS)[2]
        # Analytic planar depth at a fixed height in the robot's sole frame.
        dz = (estimate.rays @ (torso @ estimate.mount).T)[..., 2]
        height = .53
        image = ((height+.08-origin_z)/dz).clip(.12, 2.)*.5
        s.depth.image = image.astype(np.float32).reshape(1, 1, 18, 32)
        estimate.session = Mock()
        estimate.threshold = .5
        estimate.gap = np.array([.01, 1.5])
        pred = np.zeros((1, 14), np.float32)
        pred[0, [0, 13]] = 4.
        pred[0, 1] = .65
        pred[0, 3] = height-estimate.height
        pred[0, 6:9] = (.15, .12, .08)
        estimate.session.run.return_value = [pred]
        with patch.object(estimate, "plane", wraps=estimate.plane) as plane:
            result = estimate.measure(s, s.depth)
            self.assertAlmostEqual(plane.call_args.args[-1], .15)
            pred[0, 6:8] = (.12, .15)
            estimate.measure(s, s.depth)
            self.assertAlmostEqual(plane.call_args.args[-1], .15)
        self.assertIsNotNone(result.box)
        np.testing.assert_allclose(result.box, [.53, .65, .45], atol=1e-5)
        pred[0, 3] += .10
        self.assertIsNone(estimate.measure(s, s.depth).box)
        pred[0, 3] -= .10
        pred[0, 13] = 0.
        with patch.object(estimate, "points", wraps=estimate.points) as points:
            self.assertIsNone(estimate.measure(s, s.depth).box)
            points.assert_not_called()
        pred[0, 9] = height+.08-estimate.height-d.xpos[estimate.ankle, 2].mean()
        pred[0, 10:12] = (4., .65)
        for half_z in (.13, 0.):
            pred[0, 8] = half_z
            result = estimate.measure(s, s.depth)
            self.assertIsNone(result.box)
            np.testing.assert_allclose(result.table, [.69, .65], atol=1e-5)
        # A high confidence logit cannot replace a verified height during occlusion or plane mismatch.
        pred[0, 13], pred[0, 8] = 4., .25
        for box_logit in (-4., 4.):
            with self.subTest(box_logit=box_logit):
                pred[0, 0] = box_logit
                result = estimate.measure(s, s.depth)
                self.assertIsNone(result.box)
                self.assertAlmostEqual(estimate.last_box_half_z, .08)
                np.testing.assert_allclose(result.table, [.69, .65], atol=1e-5)
        pred[0, 8] = 0.
        pred[0, 13] = np.nan
        self.assertIsNone(estimate.measure(s, s.depth).table)
        pred[0, 13] = 0.
        self.assertIsNone(estimate.measure(s, s.depth).table)
        pred[0, 8] = .13
        np.testing.assert_allclose(estimate.measure(s, s.depth).table, [.74, .65], atol=1e-5)

    def test_stale_depth_and_clipped_torque(self):
        ctrl = Controller(self.runner, config(), self.temp.name)
        s = self.sim.observe(True)
        ctrl.enter("POLICY_ACTIVE", 0., s)
        s.time = .251
        ctrl.tick(s.time, s, [], True)
        self.assertEqual((ctrl.state, ctrl.reason), ("DAMPING", "depth heartbeat"))
        for mode in MODES:
            cfg = config()
            cfg["physics_mode"] = mode
            sim = Simulator(cfg)
            for _ in range(3):
                sim.actuate(LowCmd(Q0+1., KP, KD))
            self.assertTrue(all(d == 1 for d in sim.wrist_demand()["saturation_duty"]))
            self.assertTrue(all(d == 3/sim.hz for d in sim.wrist_demand()["longest_seconds"]))

    def test_preserved_release_assets(self):
        subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=ROOT.parent, check=True)


if __name__ == "__main__":
    unittest.main()
