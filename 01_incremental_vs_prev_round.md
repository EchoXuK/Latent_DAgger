# 增量 1/1 · gemini-round-2 · main 2fa614d45d71 · 源码 7a87a4639b76

对比 gemini-round-1。按文件名顺序拼接所有 01 文件的 diff 块，保留上下各 8 行。
完整补丁 SHA-256 6596a9f56a3465e40ec60141a4bce28ae3f40bb91e0b27ba6c3e6656ead4980e

```diff
diff --git a/deploy/configs/g1_box_carry_sim2sim.yaml b/deploy/configs/g1_box_carry_sim2sim.yaml
index 2a253f4..35f25ad 100644
--- a/deploy/configs/g1_box_carry_sim2sim.yaml
+++ b/deploy/configs/g1_box_carry_sim2sim.yaml
@@ -14,16 +14,17 @@ gantry:
   lowered: 0.74
   kz: 4500
   dz: 350
   kxy: 1500
   dxy: 180
   krot: 400
   drot: 40
   safety_harness: false
+zero_lock: true
 velocity:
   limit: [0.8, 0.5, 1.0]
   step: [0.1, 0.1, 0.15]
   acceleration: [1.0, 1.0, 2.0]
 safety:
   watchdog: 0.060
   tilt_deg: 55
   hard_floor: 0.25
diff --git a/deploy/controller/command_manager.py b/deploy/controller/command_manager.py
index 7aee044..c96d295 100644
--- a/deploy/controller/command_manager.py
+++ b/deploy/controller/command_manager.py
@@ -84,17 +84,20 @@ class CommandManager:
             limit = self.config["limit"][i]
             self.request[i] = np.clip(self.request[i]+(1-2*sign)*self.config["step"][i], -limit, limit)
         elif not self.auto and k in "RFTGYH":
             i, sign = divmod("RFTGYH".index(k), 2)
             target = self.target.copy()
             target[i] += (1-2*sign)*(.03, .08, .02)[i]
             self.goal(np.clip(target, [.42, -.3, -.4], [.82, 1.5, .4]))
 
-    def step(self, depth, contacts):
+    def zero_requested(self):
+        return self.mode in (FREE_MOVE, CARRY_MOVE) and not self.request.any() and not self.velocity.any()
+
+    def step(self, depth, contacts, zero_lock=None):
         if depth.box_visible:
             self.roi[0] = depth.box_height
             self.roi_range[0] = depth.box_range
         if depth.table_visible:
             self.roi[1] = depth.place_table_height
             self.roi_range[1] = depth.place_table_range
         left, right = contacts.left_wrist, contacts.right_wrist
         both = left and right
@@ -144,11 +147,14 @@ class CommandManager:
                     self.select(FREE_MOVE)
         delta = np.array(self.config["acceleration"])*.02
         self.velocity += np.clip(self.request-self.velocity, -delta, delta)
         v = self.velocity.copy()
         if np.hypot(*v[:2]) < .015:
             v[:2] = 0
         if abs(v[2]) < .02:
             v[2] = 0
+        # A sub-deadzone correction must never enter the operator request or ramp.
+        if zero_lock is not None and zero_lock.locked and self.zero_requested():
+            v += zero_lock.correction
         self.age += 1
         self.pose = replay_quintic_pose(self.start, self.target, self.pose, self.age)
         return np.concatenate((v, np.eye(4)[self.mode], self.pose)).astype(np.float32)
diff --git a/deploy/controller/fsm.py b/deploy/controller/fsm.py
index 4199c96..cc6831f 100644
--- a/deploy/controller/fsm.py
+++ b/deploy/controller/fsm.py
@@ -1,37 +1,41 @@
 """Deployment state machine. All clocks use seconds supplied by the caller."""
 import numpy as np
 
-from deploy.config import Q0, KP, KD
+from deploy.config import Q0, KP, KD, MODES
 from deploy.protocol.messages import LowCmd
 from .command_manager import CommandManager, quintic
 from .safety import SafetySupervisor, damping
+from .zero_lock import ZeroLock
 
 
 class Controller:
     def __init__(self, runner, cfg, log_dir=None, auto_engage=False):
         self.runner = runner
         self.safety = SafetySupervisor(cfg["safety"], log_dir)
         self.auto_engage = auto_engage
         self.manager = CommandManager(cfg["velocity"], cfg.get("planner"))
+        self.zero_lock = ZeroLock(MODES[cfg["physics_mode"]]) if cfg.get("zero_lock", False) else None
         self.state = "PASSIVE"
         self.transitions = [self.state]
         self.low = LowCmd(Q0, np.zeros(29), np.full(29, 2.))
         self.cmd = np.array([0., 0, 0, 1, 0, 0, 0, .76, 0, 0], np.float32)
         self.depth = None
         self.reason = None
         self.start = 0.
         self.inferences = 0
         self.resetting = False
         self.reset_prev_sim_time = 0.
 
     def enter(self, state, now, s):
         if self.state == "ESTOP":
             return
+        if self.zero_lock is not None:
+            self.zero_lock.reset()
         self.state, self.start = state, now
         self.transitions.append(state)
         if state == "PASSIVE":
             self.low = LowCmd(Q0, np.zeros(29), np.full(29, 2.))
             self.safety.reset_streaks()
         if state in ("DAMPING", "ESTOP"):
             self.low = damping()
             self.resetting = False
@@ -74,22 +78,24 @@ class Controller:
                 if s.gantry == "HOISTED" and (s.time < self.reset_prev_sim_time or s.time <= .02):
                     self.enter("LOCK_DEFAULT_POSE", now, s)
             if self.state == "LOCK_DEFAULT_POSE":
                 t = (now-self.start)/2
                 self.low = LowCmd(self.initial+(Q0-self.initial)*quintic(t), KP, KD)
                 if t >= 1-1e-9 and (self.auto_engage or "ENTER" in keys):
                     self.enter("POLICY_ACTIVE", now, s)
                     policy_tick = True
+        if self.zero_lock is not None:
+            self.zero_lock.update(s, self.state == "POLICY_ACTIVE" and self.manager.zero_requested())
         if s.depth is not None:
             self.depth = s.depth
         if policy_tick and self.state != "ESTOP" and self.depth is not None and not self.resetting:
             active = self.state == "POLICY_ACTIVE"
             if active:
-                self.cmd = self.manager.step(self.depth, s.contacts)
+                self.cmd = self.manager.step(self.depth, s.contacts, self.zero_lock)
             reason = self.safety.check(s, self.depth, self.cmd, active)
             if not reason and active:
                 target, actions, z = self.runner.step(s, self.depth, self.cmd)
                 self.inferences += 1
                 reason = self.safety.outputs(actions, z)
                 if not reason:
                     self.low = LowCmd(target, KP, KD)
             if reason:
diff --git a/deploy/controller/zero_lock.py b/deploy/controller/zero_lock.py
new file mode 100644
index 0000000..6cdde33
--- /dev/null
+++ b/deploy/controller/zero_lock.py
@@ -0,0 +1,82 @@
+"""Double-support dead reckoning. The controller never receives the simulated root XY."""
+import math
+
+import mujoco as mj
+import numpy as np
+
+from deploy.config import G1_JOINT_NAMES, ROOT
+
+
+class ZeroLock:
+    def __init__(self, hz):
+        self.max_gap = 3. / hz
+        model = self.model = mj.MjModel.from_xml_path(str(ROOT.parent / "data/g1_carry/g1_29dof.xml"))
+        self.data = mj.MjData(model)
+        self.q_idx = [model.joint(name).qposadr[0] for name in G1_JOINT_NAMES]
+        self.v_idx = [model.joint(name).dofadr[0] for name in G1_JOINT_NAMES]
+        self.feet = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
+        self.jac = np.empty((3, model.nv))
+        self.correction = np.zeros(3)
+        self.reset()
+
+    def reset(self):
+        self.locked = False
+        self.anchor = self.start = self.last = None
+        self.yaw_lock = 0.
+        self.correction.fill(0.)
+
+    def _kinematics(self, state):
+        d, m = self.data, self.model
+        # The free root stays at the origin. Gyro is in free-joint (pelvis) coordinates.
+        d.qpos[3:7] = state.quat / np.linalg.norm(state.quat)
+        d.qpos[self.q_idx] = state.q
+        d.qvel[3:6] = state.gyro
+        d.qvel[self.v_idx] = state.qd
+        mj.mj_kinematics(m, d)
+        mj.mj_comPos(m, d)
+        points, velocities = [], []
+        for foot in self.feet:
+            # Midpoint of the four sole spheres at the ground contact plane.
+            point = d.xpos[foot] + d.xmat[foot].reshape(3, 3) @ (.035, 0., -.035)
+            mj.mj_jac(m, d, self.jac, None, point, foot)
+            points.append(point[:2])
+            velocities.append(self.jac[:2] @ d.qvel)
+        yaw = math.atan2(d.xmat[1, 3], d.xmat[1, 0])
+        return np.mean(points, axis=0), np.asarray(velocities), yaw
+
+    def update(self, state, enabled):
+        t = state.time
+        if not (enabled and state.gantry == "SLACK" and state.contacts.left_foot and state.contacts.right_foot
+                and math.isfinite(t) and np.isfinite(state.q).all() and np.isfinite(state.qd).all()
+                and np.isfinite(state.gyro).all() and .9 <= np.linalg.norm(state.quat) <= 1.1):
+            self.reset()
+            return
+        if self.last is not None:
+            if t == self.last:
+                return
+            if t < self.last or t - self.last > self.max_gap + 1e-9:
+                self.reset()
+        self.last = t
+        mid, velocity, yaw = self._kinematics(state)
+        # Inconsistent supports cannot supply a displacement measurement.
+        if np.linalg.norm(velocity[0] - velocity[1]) > .06:
+            self.reset()
+            return
+        if not self.locked:
+            if np.linalg.norm(velocity, axis=1).max() >= .03:
+                self.start = None
+                return
+            if self.start is None:
+                self.start = t
+            if t - self.start < .30 - 1e-9:
+                return
+            self.locked = True
+            self.anchor, self.yaw_lock = mid.copy(), yaw
+        # Stationary world feet imply delta_pelvis = -(mid - anchor).
+        c, s = math.cos(yaw), math.sin(yaw)
+        local = np.array([[c, s], [-s, c]]) @ (self.anchor - mid)
+        self.correction[:2] = -1.3 * local
+        norm = np.linalg.norm(self.correction[:2])
+        if norm > .06:
+            self.correction[:2] *= .06 / norm
+        self.correction[2] = np.clip(-1.5 * math.remainder(yaw - self.yaw_lock, math.tau), -.10, .10)
diff --git a/deploy/run_sim2sim.py b/deploy/run_sim2sim.py
index e78b74f..71ed400 100644
--- a/deploy/run_sim2sim.py
+++ b/deploy/run_sim2sim.py
@@ -1,16 +1,17 @@
 """Single-thread lockstep driver. Demo clocks advance only on physics steps."""
 from collections import defaultdict
 import json
 import math
 import time
 
 import numpy as np
 
+from g1_stand import measure
 from deploy.config import arguments
 from deploy.controller.fsm import Controller
 from deploy.controller.g1_deploy_onnx import hud
 from deploy.controller.keyboard_input import Keyboard
 from deploy.controller.onnx_runner import OnnxRunner, rotation
 from deploy.protocol.messages import SimControlMsg
 from deploy.protocol.transport import InProcBridge
 from deploy.sim.run_sim_loop import Simulator, viewer, pace
@@ -40,24 +41,38 @@ class Script:
             self.start, self.index = i, self.index+1
             phase, _, keys = self.phases[self.index]
         return phase, keys if i == self.start else []
 
 
 class Metrics:
     def __init__(self):
         self.rows = defaultdict(list)
+        self.stand = []
+        self.locked_steps = 0
         self.nonfinite = self.falls = 0
         self.fallen = False
         self.latency = None
 
+    def sample_stand(self, sim):
+        # Ground truth belongs only to the independent scorer. Sample one coherent physics state.
+        d = sim.d
+        R = rotation(d.qpos[3:7])
+        self.stand.append((*d.qpos[:2], math.atan2(R[1, 0], R[0, 0]), np.linalg.norm(d.qvel[:2]),
+                           R[2] @ d.qvel[3:6]))
+
     def record(self, phase, sim, state, ctrl):
         if not all(np.isfinite(a).all() for a in (sim.d.qpos, sim.d.qvel, sim.d.ctrl)):
             self.nonfinite += 1
             return
+        if phase == "empty_stand":
+            if ctrl.zero_lock is not None and ctrl.zero_lock.locked:
+                self.locked_steps += 1
+            if (len(self.rows[phase]) + 1) % sim.decimation == 0:
+                self.sample_stand(sim)
         tilt = math.acos(np.clip(rotation(state.quat)[2, 2], -1, 1))
         fell = state.pelvis_z < .25 or tilt > math.radians(55)
         self.falls += int(fell and not self.fallen)
         self.fallen = fell
         c = state.contacts
         self.rows[phase].append((state.pelvis_z, tilt, int(c.left_wrist), int(c.right_wrist),
                                  sim.d.qpos[36:39].copy(), sim.d.qpos[:2].copy(), ctrl.state,
                                  ctrl.manager.mode+1))
@@ -68,16 +83,20 @@ class Metrics:
             z, tilt, left, right, box, xy, states, modes = zip(*rows)
             phases[phase] = dict(seconds=len(rows)/sim.hz,
                                  pelvis_z=dict(min=min(z), max=max(z), mean=np.mean(z)),
                                  tilt_max_rad=max(tilt), wrist_contacts=[sum(left), sum(right)],
                                  both_wrists_steps=sum(a*b for a, b in zip(left, right)),
                                  box_pos=box[-1].tolist(), box_z_max=max(p[2] for p in box),
                                  xy_delta=(xy[-1]-xy[0]).tolist(),
                                  states=list(dict.fromkeys(states)), modes=list(dict.fromkeys(modes)))
+        if name == "empty_stand":
+            phases["empty_stand"].update(stand=measure("A", self.stand, expected_steps=500,
+                                                        safe=not (self.falls or self.nonfinite or ctrl.reason)),
+                                         locked_seconds=self.locked_steps / sim.hz)
         return dict(demo=name, physics_mode=sim.cfg["physics_mode"], scene=sim.scene, phases=phases,
                     fsm_transitions=ctrl.transitions, estop_latency_ms=self.latency,
                     nonfinite_count=self.nonfinite+ctrl.safety.nonfinite, falls=self.falls,
                     fault=ctrl.reason, blackbox=str(ctrl.safety.path), inferences=ctrl.inferences)
 
 
 def run(args, cfg):
     sim = Simulator(cfg)
@@ -108,16 +127,18 @@ def run(args, cfg):
                     for k in keys:
                         if k in ("0", "9", "8", "B", "P"):
                             client.send(SimControlMsg(k))
                             sim.control(server.recv().key)
                 policy = i % sim.decimation == 0
                 server.send(sim.observe(policy))
                 state = client.recv()
                 client.send(ctrl.tick(t, state, keys, policy))
+                if phase == "empty_stand" and not metrics.stand:
+                    metrics.sample_stand(sim)
                 applied = sim.step(t, server.recv())
                 if requested is not None and metrics.latency is None and not applied.kp.any():
                     metrics.latency = (i-requested)*1000/sim.hz
                 if demo:
                     metrics.record(phase, sim, state, ctrl)
                 elif i % (sim.hz//rates["hud"]) == 0:
                     hud(ctrl, state)
                 if view and i % (sim.hz//rates["viewer"]) == 0 and view.is_running():
diff --git a/deploy/tests/test_deploy_sim2sim.py b/deploy/tests/test_deploy_sim2sim.py
index 5765563..0d0137e 100644
--- a/deploy/tests/test_deploy_sim2sim.py
+++ b/deploy/tests/test_deploy_sim2sim.py
@@ -22,16 +22,17 @@ from deploy.config import (ROOT, MODEL, config, G1_JOINT_NAMES, MOTORS,
                            KP, KD, Q0, SCALE, MODES)
 from deploy.controller.command_manager import (
     CommandManager, APPROACH_LIFT, CARRY_MOVE, FREE_MOVE, LOWER_PLACE, LIMIT,
 )
 from deploy.controller.fsm import Controller
 from deploy.controller.keyboard_input import Keyboard
 from deploy.controller.onnx_runner import OnnxRunner, proprioception
 from deploy.controller.safety import damping
+from deploy.controller.zero_lock import ZeroLock
 from deploy.controller.g1_deploy_onnx import Heartbeat, StateWatchdog, hud
 from deploy.protocol.messages import ContactState, LowCmd, SimControlMsg
 from deploy.protocol.transport import InProcBridge, SocketLoopbackBridge, encode, decode, HEADER
 from deploy.sim.depth_sensor import clean_depth, GROUP, NEAR, SENSOR_NEAR
 from deploy.sim.run_sim_loop import Simulator, Watchdog
 from deploy.sim.scene_builder import placements
 
 os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
@@ -616,27 +617,92 @@ class DeployTests(unittest.TestCase):
         self.assertEqual(metrics["falls"], 0)
         self.assertLessEqual(metrics["estop_latency_ms"], 20)
         self.assertEqual(metrics["phases"]["estop"]["seconds"], .3)
         frames = Path(metrics["blackbox"]).read_text().splitlines()
         self.assertTrue(0 < len(frames) <= 500)
         self.assertEqual(json.loads(frames[-1])["state"], "ESTOP")
         return metrics["phases"]
 
+    def test_zero_lock_sensor_gate_and_sub_deadzone(self):
+        state = self.sim.observe(True)
+        state.gantry = "SLACK"
+        state.contacts = ContactState(True, True)
+        state.quat[:] = [1., 0., 0., 0.]
+        state.q[:] = Q0
+        state.qd[:] = state.gyro[:] = 0.
+        lock = ZeroLock(500)
+        for i in range(150):
+            state.time = i / 500
+            lock.update(state, True)
+            lock.update(state, True)  # duplicate heartbeat
+        self.assertFalse(lock.locked)
+        state.time = .30
+        lock.update(state, True)
+        self.assertTrue(lock.locked)
+        np.testing.assert_allclose(lock.correction, 0., atol=1e-9)
+        # A small forward pelvis offset moves both feet backward in the FK frame.
+        state.q[[0, 6]] += .005
+        state.time += .002
+        lock.update(state, True)
+        self.assertGreater(lock.correction[0], -.015)
+        self.assertLess(lock.correction[0], 0.)
+        manager = CommandManager(config()["velocity"])
+        cmd = manager.step(state.depth, state.contacts, lock)
+        np.testing.assert_allclose(cmd[:3], lock.correction, atol=1e-8)
+        np.testing.assert_array_equal(manager.velocity, 0.)
+        manager.key("W")
+        lock.update(state, manager.zero_requested())
+        self.assertFalse(lock.locked)
+        np.testing.assert_array_equal(lock.correction, 0.)
+        manager.key("X")
+        for mode in (APPROACH_LIFT, LOWER_PLACE):
+            manager.select(mode)
+            self.assertFalse(manager.zero_requested())
+
+    def test_zero_lock_heading_wrap_limits_and_reset(self):
+        state = self.sim.observe(True)
+        state.contacts, state.gantry = ContactState(True, True), "SLACK"
+        lock = ZeroLock(500)
+        with patch.object(lock, "_kinematics") as fk:
+            fk.return_value = np.zeros(2), np.zeros((2, 2)), math.pi - .005
+            for i in range(151):
+                state.time = i / 500
+                lock.update(state, True)
+            self.assertTrue(lock.locked)
+            fk.return_value = np.array([.2, .2]), np.zeros((2, 2)), -math.pi + .005
+            state.time += .002
+            lock.update(state, True)
+            self.assertAlmostEqual(lock.correction[2], -.015)
+            self.assertAlmostEqual(np.linalg.norm(lock.correction[:2]), .06)
+            fk.return_value = np.zeros(2), np.zeros((2, 2)), -math.pi + .15
+            state.time += .002
+            lock.update(state, True)
+            self.assertAlmostEqual(lock.correction[2], -.10)
+            state.time += .1
+            lock.update(state, True)
+            self.assertFalse(lock.locked)
+            state.contacts.left_foot = False
+            lock.update(state, True)
+            self.assertIsNone(lock.start)
+            np.testing.assert_array_equal(lock.correction, 0.)
+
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
+        self.assertEqual(stand["stand"]["steps"], 500)
+        self.assertTrue(stand["stand"]["passed"], stand["stand"])
 
     def test_scripted_full_cycle_and_estop_demos(self):
         phases = self.demo("full_cycle")
         for mode, name in enumerate(("approach_lift", "carry_move", "lower_place"), 2):
             self.assertIn(mode, phases[name]["modes"])
         self.assertGreaterEqual(phases["approach_lift"]["box_z_max"], .63)
         self.assertGreaterEqual(phases["carry_move"]["both_wrists_steps"], 100)
         self.assertIn("motion", self.demo("estop"))
diff --git a/pyproject.toml b/pyproject.toml
index c1bb024..fed6fe4 100644
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -43,8 +43,11 @@ constraint-dependencies = [
 [[tool.uv.index]]
 name = "pytorch-cu128"
 url = "https://download.pytorch.org/whl/cu128"
 explicit = true
 
 [tool.uv.sources]
 torch = { index = "pytorch-cu128" }
 torchvision = { index = "pytorch-cu128" }
+
+[tool.uv.build-backend]
+module-name = ["blinkmimic", "g1_stand"]
diff --git a/scripts/presets.sh b/scripts/presets.sh
index 4ba3a33..ef5226e 100755
--- a/scripts/presets.sh
+++ b/scripts/presets.sh
@@ -29,10 +29,10 @@ declare -A PRESET=(
   [tri_latent]="--num_envs 1024 --buffer_steps 1000 --hist 10 --pi_batch 1024 --wm_hidden 1024,1024,1024 --wm_structured --bin_fix --fail_reset 0.3 --contact_reward 0.25 --ref_contact_fix --no_sync --fused_adam --fused_rot --compile_more --cuda_graph --graph_early --iterations 8000 --ckpt_every 2000 --ckpt_minutes 10"
 )
 PRESET[direct_body_p2_fast]="${PRESET[direct_body_p2]} --utd 0.8 --pi_lr_mult 3.0 --iterations 8000"
 PRESET[alternating_p2_fast]="${PRESET[alternating_p2]/--iterations 6000/--iterations 8500} --utd 0.8 --rung_steps 300 --gate_interval 300 --stage2_pass_windows 1"
 PRESET[alternating_p2_fast]="${PRESET[alternating_p2_fast]/--stage3_decay_iters 3000/--stage3_decay_iters 2500}"
 PRESET[direct_body_p2_deploy]="${PRESET[direct_body_p2_fast]} --render_mesh_dedup on --dr_profile deploy_v1 --motion_dir box_carry_three_stage_v2/augmented_zero_stand"
 PRESET[alternating_p2_deploy]="${PRESET[alternating_p2_fast]/--teacher_ckpt logs\/direct_body_p2_2h_s0\/last.pt/--teacher_ckpt logs/teacher_joint16_2h_s0/last.pt} --dr_profile deploy_v1 --zero_cmd_stab_weight 0.15 --safe_yaw_cmd --motion_dir box_carry_three_stage_v2/augmented_zero_stand_v2"
 PRESET[alternating_p2_deploy]="${PRESET[alternating_p2_deploy]/--gate_interval 300/--gate_interval 150}"
-PRESET[alternating_p2_deploy_v2]="${PRESET[alternating_p2_deploy]} --causal_ramp_aug_prob 0.5 --causal_ramp_supervise --online_zero_cmd_prob 0.25 --online_override_pure_cmd --student_keep_local_safety --imagine_sensor_delay --replay_policy_depth --aux_geom_at_img_time --student_causal_heading --student_wrist_pd_scale 1.0 --student_wrist_pd_tail_cap 8.0 --loaded05_slip_weight 0.5 --loaded05_detach_weight 0.5 --loaded05_box_still_weight 0.25 --student_local_term_stages 02,04 --cmd_align_live_actor --stage2_loaded05_p_min 0.75 --critic_prev_action --cmd_norm_include_online --student_unified_cmd_opt --critic_mask_unboxed"
+PRESET[alternating_p2_deploy_v2]="${PRESET[alternating_p2_deploy]/--zero_cmd_stab_weight 0.15/--zero_cmd_stab_weight 0} --zero_cmd_cont_stab_weight 0.7 --zero_cmd_rel_weight 0.05 --online_zero_hold_steps 180 --causal_ramp_aug_prob 0.5 --causal_ramp_supervise --online_zero_cmd_prob 0.25 --online_override_pure_cmd --student_keep_local_safety --imagine_sensor_delay --replay_policy_depth --aux_geom_at_img_time --student_causal_heading --student_wrist_pd_scale 1.0 --student_wrist_pd_tail_cap 8.0 --loaded05_slip_weight 0.5 --loaded05_detach_weight 0.5 --loaded05_box_still_weight 0.25 --student_local_term_stages 02,04 --cmd_align_live_actor --stage2_loaded05_p_min 0.75 --critic_prev_action --cmd_norm_include_online --student_unified_cmd_opt --critic_mask_unboxed"
 unset BLINKMIMIC_COMMON BLINKMIMIC_UPDATE DIRECT_BODY_COMMON DIRECT_BODY DIRECT_BODY_CAUSAL P2_COMMAND
diff --git a/scripts/train.sh b/scripts/train.sh
index a3cd7d2..354644c 100755
--- a/scripts/train.sh
+++ b/scripts/train.sh
@@ -89,16 +89,19 @@ if args.get("tri_variant") == "direct_body_p2" and (args.get("student_mode") or
             print(f"--{key}={args[key]}")
 elif args.get("tri_variant") == "direct_body_p2" and args.get("student_mode") in ("shadow", "alternating"):
     migrating = args["student_mode"] == "shadow" and (requested in ("alternating_p2", "alternating_p2_fast", "alternating_p2_deploy", "alternating_p2_deploy_v2") or student == "alternating")
     options = "num_envs wm_opt pi_opt wm_batch pi_batch wm_hidden wm_window hist horizon buffer_steps warmup_steps depth_chunk amp seed"
     if not (migrating and requested in ("alternating_p2_fast", "alternating_p2_deploy", "alternating_p2_deploy_v2")):
         options += " utd"
     options += " render_mesh_dedup render_reset_subset motion_dir dr_profile carry_nconmax critic_cadence wrist_sampling"
     options += " cmd_lr cmd_lr_min cmd_action_weight stage1_wm_updates stage1_5_iters pi_warmup_iters pi_lr anchor_weight gate_chunk_envs stage2_cmd_bptt_lr"
+    if not migrating:
+        for key in ("zero_cmd_cont_stab_weight", "zero_cmd_rel_weight"):
+            print(f"--{key}={args.get(key, 0.)}")
     options += " zero_cmd_stab_weight student_reward_blend stage3_dagger_weight tracking_gate_min"
     options += " l05_fit_latent_scale l05_fit_act_scale l05_dagger_scale loaded05_slip_weight loaded05_detach_weight"
     options += " loaded05_box_still_weight place_tilt_mode place_tilt_margin table_pen_weight student_local_term_stages"
     options += " online_zero_cmd_prob online_zero_hold_steps causal_ramp_aug_prob stage2_loaded05_p_min"
     options += " student_wrist_pd_scale student_wrist_pd_tail_cap student_wrist_pd_u0 student_wrist_pd_agg student_cmd_fit_weight student_cmd_rl_weight"
     options += " branch_a_hold_scale branch_a_nonboth_add branch_a_pd_scale branch_a_pd_u0 branch_a_pd_vel_scale branch_a_pd_tail_cap branch_a_pd_agg"
     for key in (*"causal_ramp_supervise cmd_norm_include_online imagine_sensor_delay aux_geom_at_img_time student_causal_heading student_keep_local_safety cmd_align_live_actor student_unified_cmd_opt".split(), "replay_policy_depth", "critic_prev_action", "critic_mask_unboxed"):
         if args.get(key) is not None:
diff --git a/src/blinkmimic/box_carry.py b/src/blinkmimic/box_carry.py
index 59759c2..1102ba6 100644
--- a/src/blinkmimic/box_carry.py
+++ b/src/blinkmimic/box_carry.py
@@ -19,20 +19,18 @@ from .robot import RobotSpec, get_robot
 from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, yaw_mat
 
 ROOT = Path(__file__).resolve().parents[2]
 DEFAULT_MOTIONS = ROOT / "box_carry_three_stage_v2" / "augmented"
 CARRY_ASSET = ROOT / "data" / "g1_carry" / "g1_29dof.xml"
 STAGES = ("01_approach_lift", "02_carry_move", "03_lower_place", "04_locomotion", "05_stand_up")
 ZERO_STAND_STAGE = "05_zero_stand"
 STAGE_SLOT = {**{s: i for i, s in enumerate(STAGES)}, ZERO_STAND_STAGE: 4}
-CARRY_TERMINATION_BODIES = (
-    "torso_link", "left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link",
-    "left_palm_link", "right_palm_link",
-)
+CARRY_LEG_BODIES = ("left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link")
+CARRY_TERMINATION_BODIES = ("torso_link", *CARRY_LEG_BODIES, "left_palm_link", "right_palm_link")
 TABLE_HALF_SIZE = (0.2, 0.2, 0.01)
 BOX_MASS = 2.0
 DR_PROFILES = ("base", "deploy_v1")
 PARK_POSITION = (100.0, 100.0, 1.0)
 BOX_FEATURE_DIM = 25  # presence, pose (3+6), velocities (3+3), half size (3), table centers (6)
 OMNICONTACT_JOINTS = (
     "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
     "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
diff --git a/src/blinkmimic/carry_gate.py b/src/blinkmimic/carry_gate.py
index 68cb895..06afb9f 100644
--- a/src/blinkmimic/carry_gate.py
+++ b/src/blinkmimic/carry_gate.py
@@ -4,16 +4,18 @@ import copy
 import ctypes as ct
 import os
 import threading
 import time
 from collections import defaultdict
 
 import torch
 
+from g1_stand import VERSION, summarize
+
 from .box_carry import STAGES, stage_index
 from .carry_camera import CarryCamera
 from .carry_task import CarryPhysicalStats, CarryStudentTask, UnifiedFiveTaskStats
 from .deploy_gate import paired_survival_scores
 from .env import TrackingSim, make_sim
 from .mdp import unflatten_state
 from .tri_latent import P2_VARIANT, TriLatentPolicy, command_alignment, init_depth_gate, step_depth_gate
 
@@ -347,37 +349,41 @@ class CarryGateProbe:
     @torch.inference_mode()
     def run_five_task_snapshot(self, weights, *, steps=None):
         """Complete the same stratified cohort for every candidate. Never score padded rows."""
         if self.env is None:
             self._initialize(weights)
         policy = self._snapshot(weights, True)
         chunks = self.chunks if self.fast_clips is None else [(self.fast_clips, self.fast_steps)]
         groups = {key: defaultdict(int) for key in FIVE_TASK_GROUPS}
+        stand_rows = []
         for clips, length in chunks:
             if steps is not None:
                 clips = clips[self.motion.clip_len[clips] - 1 <= steps]
                 if not len(clips):
                     continue
                 length = int(self.motion.clip_len[clips].max()) - 1
             self._reset(clips, deploy=True)
             stats = UnifiedFiveTaskStats(self.task, clips)
             n = len(clips)
-            for _ in range(length):
+            stats.begin(self.env.state(slice(0, n)))
+            for _ in range(max(length, stats.stand_length)):
                 frame = self.env.f[:n].clone()
                 self._predict(policy, deploy=True, alignment=False)
                 self._simulate()
                 state = self.env.state(slice(0, n))
                 stats.add(state, self.camera.contacts()[:n], self.commands[:n], frame,
                           action_finite=self.raw_action_finite[:n])
             result = stats.summary(self.env.failed_eval[:n])
+            stand_rows.extend(result["stand_worlds"])
             for key, group in groups.items():
                 for metric, value in result["per_stage"].get(key, {}).items():
                     group[metric] += value
-        return dict(per_stage={k: dict(v) for k, v in groups.items()})
+        return dict(gate_scorer_version=VERSION, stand_by_kind=summarize(stand_rows),
+                    per_stage={k: dict(v) for k, v in groups.items()})
 
     @torch.inference_mode()
     def run_loaded05_full(self, weights, branch="student"):
         """Replay just the loaded stands in one independent, full-length batch."""
         if branch != "student":
             raise ValueError("loaded05 safety requires the student branch")
         motion = self.motion
         loaded = (motion.clip_stage == 4) & ~motion.is_recovery_stage & motion.scenes[:, 0].bool()
@@ -389,18 +395,20 @@ class CarryGateProbe:
             raise ValueError("loaded05_full_299 expects 16 loaded stands of 300 frames each")
         devices = [torch.device(self.device)] if torch.device(self.device).type == "cuda" else []
         with torch.random.fork_rng(devices=devices):
             probe = CarryGateProbe(self.robot, motion, self.mdp, self.device, self.goal_frames, self.hist,
                                    chunk_envs=len(clips), use_graph=False, dynamics_actions=self.dynamics_actions)
             try:
                 probe._initialize(weights)
                 policy = probe._snapshot(weights, True)
-                steps = probe._run_chunks([(clips, int(transitions.max()))], defaultdict(float), policy,
-                                          deploy=True, alignment=False, steps=None, world=None,
+                # This legacy probe must physically stop at transition 299. A full unified
+                # probe would also roll the D rows beyond the end of the reference.
+                steps = probe._run_chunks([(clips, 299)], defaultdict(float), policy,
+                                          deploy=True, alignment=False, steps=299, world=None,
                                           horizon=32, normalize_xi=None)
                 if bool(probe.physical.active.any()):
                     raise RuntimeError("loaded05 full replay ended with active clips")
                 return dict(full_rollout=True, control_steps=steps, **probe.physical.loaded05_summary(full_rollout=True))
             finally:
                 probe.close()
 
     def _physical_counts(self, *, full_rollout):
@@ -434,16 +442,19 @@ class CarryGateProbe:
         for clips, full_steps in chunks:
             self._reset(clips, deploy)
             max_steps = min(steps, full_steps) if steps is not None else full_steps
             if world is not None:
                 eligible = self.valid & (self.ends - self.env.f >= horizon)
                 imagined = self._imagined_survival(policy, world, horizon, normalize_xi)
             n = len(clips)
             unified = UnifiedFiveTaskStats(self.task, clips) if deploy and steps is None else None
+            if unified is not None:
+                unified.begin(self.env.state(slice(0, n)))
+                max_steps = max(max_steps, unified.stand_length)
             for tick in range(max_steps):
                 if unified is not None:
                     frame = self.env.f[:n].clone()
                 if self.use_graph and not self.env.pipe.stateful and tick >= 3:
                     if mode not in self.graphs:
                         self.graphs[mode] = self._capture(predict)
                     if self.sim_graph is None:
                         self.sim_graph = self._capture(self._simulate, simulate=True)
@@ -455,20 +466,21 @@ class CarryGateProbe:
                 if unified is not None:
                     unified.add(self.env.state(slice(0, n)), self.camera.contacts()[:n], self.commands[:n],
                                 frame, action_finite=self.raw_action_finite[:n])
                 control_steps += 1
                 if steps is None and (tick + 1) % 32 == 0:
                     active = ~self.env.done_eval
                     if deploy:
                         active = (active | self.physical.active)[:n] | unified.active
-                    if not bool(active.any()):
+                    if (unified is None or tick + 1 >= unified.stand_length) and not bool(active.any()):
                         break
             if unified is not None:
                 summary = unified.summary(self.env.failed_eval[:n])
+                counts.setdefault("stand_rows", []).extend(summary["stand_worlds"])
                 # Count only completed 299-transition stands toward the deploy cohort.
                 counts["loaded_full"] += int((unified.loaded & ~unified.active &
                                               (unified.end - unified.start == 299)).sum())
                 groups = counts.setdefault("groups", {})
                 for name, row in summary["per_stage"].items():
                     group = groups.setdefault(name, defaultdict(int))
                     for key in ("n", "P", "T_A", "T_B", "Y"):
                         group[key] += row[key]
@@ -508,17 +520,18 @@ class CarryGateProbe:
                         aggregate = groups.pop("05_zero_stand")
                         recovery = {k: v - groups["empty05"][k] - groups["loaded05"][k]
                                     for k, v in aggregate.items()}
                         if recovery["n"]:
                             groups["05_stand_up"] = recovery
                     if sum(row["n"] for row in groups.values()) != n:
                         raise ValueError("unified stage counts do not cover the rollout cohort")
                     stages = {k: dict(v, rollouts=v["n"], passed=v["P"]) for k, v in groups.items()}
-                    result.update(gate_scorer_version="legacy_v1+unified_v1", unified_per_stage=stages)
+                    result.update(gate_scorer_version="legacy_v1+" + VERSION, unified_per_stage=stages,
+                                  unified_stand_by_kind=summarize(counts.get("stand_rows", [])))
                     for key in ("P", "Y", "T_A", "T_B"):
                         total = sum(row[key] for row in stages.values())
                         result["unified_" + ("physical_success" if key == "P" else key)] = total / n
                     for tag, name in (("loaded05", "loaded05"), ("02", "02_carry_move")):
                         group = stages.get(name, {})
                         size, passed = group.get("n", 0), group.get("P", 0)
                         if tag == "loaded05" and counts["loaded_full"] != size:
                             size, passed = 0, 0
diff --git a/src/blinkmimic/carry_task.py b/src/blinkmimic/carry_task.py
index 7971e97..64bdf13 100644
--- a/src/blinkmimic/carry_task.py
+++ b/src/blinkmimic/carry_task.py
@@ -1,25 +1,46 @@
 """Physical objectives for command control in the existing carry scenes."""
 
-from dataclasses import asdict, dataclass
+from dataclasses import asdict, dataclass, replace
 
 import torch
 
+from g1_stand import EVAL_HOLD, LIMITS, TAIL, VERSION, measure, summarize
+
 from .box_carry import STAGES, TABLE_HALF_SIZE, stage_index
-from .cmd_gen import CommandMode
-from .mdp import MAX_STEP_REWARD
+from .cmd_gen import CommandMode, zero_start_frames
+from .mdp import MAX_STEP_REWARD, movement_gate
 from .motion import CONTROL_DT
 from .rotations import causal_safe_yaw_step, init_causal_yaw_u, mv3, rot_angle_sq, safe_yaw_mat, yaw_mat
 
 
 def _gaussian(squared_error, width):
     return torch.exp(-squared_error / width**2)
 
 
+def _sharp(squared_error, width):
+    # Work from squared norms so the backward pass is finite even at exactly zero.
+    eps = .003
+    return torch.exp((eps - torch.sqrt(squared_error + eps ** 2)) / width)
+
+
+def stop_stability(speed_sq, yaw_sq, feet_speed, joint_speed_sq, both_feet, carrying):
+    """Non-positive student cost before the upright mask and time integration."""
+    brake = _gaussian(speed_sq, torch.where(carrying, .40, .25)) * _gaussian(yaw_sq, .35)
+    root = (_sharp(speed_sq, torch.where(carrying, .03, .04))
+            * _sharp(yaw_sq, torch.where(carrying, .05, .06)))
+    hold = (torch.where(carrying, .45, .35) * both_feet
+            + torch.where(carrying, .20, .25) * _gaussian(feet_speed.mean(-1), .05)
+            + .25 * root + torch.where(carrying, .10, .15) * _gaussian(joint_speed_sq, .50))
+    t = ((.10 - speed_sq.clamp_min(1e-12).sqrt()) / .02).clamp(0., 1.)
+    # Gate positive hold credit, so increasing speed cannot erase a penalty.
+    return (.4 * brake + .6 * (t.square() * (3. - 2. * t)) * hold - 1.).clamp_max(0.)
+
+
 class CarryStudentTask:
     def __init__(self, mdp, joint_names):
         self.mdp = mdp
         kin, motion = mdp.kin, mdp.motion
         bodies = [kin.body_names[index] for index in kin.tracked_idx]
         self.palms = [bodies.index(f"{side}_palm_link") for side in ("left", "right")]
         self.feet = [bodies.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
         self.arms = [i for i, name in enumerate(joint_names)
@@ -102,17 +123,17 @@ class CarryStudentTask:
         h = (safe_yaw_mat(R) if causal_heading is None else causal_heading).transpose(-1, -2)
         rh = (safe_yaw_mat(rR) if ref_heading is None else ref_heading).transpose(-1, -2)
         key_error = torch.zeros_like(height)
         if hasattr(self.mdp, "term_bodies"):
             # Evaluate FK at zero XY to avoid cancellation for large world coordinates.
             origin = torch.cat((torch.zeros_like(p[..., :2]), p[..., 2:]), -1)
             bp = self.mdp.kin.forward(origin, *state[1:6])[0]
             ref, _ = self.mdp._aligned_body_positions(origin, R, rp, rR, frame)
-            key_error = (ref - bp).square().sum(-1).index_select(-1, self.mdp.term_bodies).amax(-1)
+            key_error = self.mdp.key_body_error(ref - bp, frame)
         threshold = getattr(c, "term_body_pos", .5)
         pos = (mv3(h, state[6] - p) - mv3(rh, m.box_pos[frame] - rp)).square().sum(-1)
         ori = rot_angle_sq(h @ state[7], rh @ m.box_rot[frame])
         present = m.scene(frame)[..., 0].bool()
         if soft:
             alive = (1 - torch.sigmoid((height - c.term_height) / .02)) * (1 - torch.sigmoid((tilt - c.term_tilt) / .04))
             if hasattr(self.mdp, "term_bodies"):
                 alive = alive * torch.sigmoid((threshold**2 - key_error) / (.04 * threshold))
@@ -191,19 +212,24 @@ class CarryStudentTask:
                zero_cmd_cont_stab_weight: float = 0., stop_active=None, ramp_active=None,
                pure_cmd_override: bool = False, both_feet_prob=None, causal_heading=None, ramp_aligned=False):
         root_pos, root_rot, velocity, angular_velocity, _, joint_velocity = state[:6]
         box_pos, box_rot, box_vel, box_omega = state[6:10]
         present = scene[..., 0].bool()
         mode = cmd[..., 3:7].argmax(-1)
         cfg = self.mdp.cfg
         feet_speed = terms["body_v"][..., self.feet, :2].square().sum(-1)
-        anti_slip = contact_weight * (contacts[..., :2] * (_gaussian(feet_speed, .30) - 1.)).mean(-1)
+        if getattr(cfg, "sugar_gait", False) and contact_weight > 0:
+            # Reuse the same FK, contacts and phase mask as A, with the student's causal demand.
+            move = movement_gate(cmd[..., :2], cmd[..., 2])
+            gait = terms["gait_slip"] + terms["gait_phase"] + move * terms["gait_clear"]
+        else:
+            gait = contact_weight * (contacts[..., :2] * (_gaussian(feet_speed, .30) - 1.)).mean(-1)
         regularization = (cfg.w_action_rate * terms["action_rate"]
-                          + cfg.w_joint_limit * terms["joint_limit"] + anti_slip) * CONTROL_DT
+                          + cfg.w_joint_limit * terms["joint_limit"] + gait) * CONTROL_DT
         if table_pen_weight > 0:
             active = ((stage == 0) | (stage == 2) if stage is not None else
                       (mode == CommandMode.APPROACH_LIFT) | (mode == CommandMode.LOWER_PLACE))
             cost = self._table_penalty(terms["body_p"], scene, present)
             regularization = regularization - table_pen_weight * torch.where(present & active, cost, 0.) * CONTROL_DT
         both_hands = contacts[..., 2] * contacts[..., 3] if wrist_joint is None else wrist_joint[..., 3]
         # Recorded box geometry uses local Y as the vertical axis.
         level = _gaussian((1 - box_rot[..., 2, 1].abs()).square(), .20)
@@ -253,21 +279,19 @@ class CarryStudentTask:
         reference_reward = style + .4 * absolute + stable_box
         if zero_cmd_cont_stab_weight > 0:
             zero_mode = (mode == CommandMode.FREE_MOVE) | (mode == CommandMode.CARRY_MOVE)
             active = zero_mode & (cmd[..., :2].square().sum(-1) < 1e-8) & (cmd[..., 2].abs() < 1e-4)
             if stop_active is not None:
                 active = active | stop_active
             speed_sq, yaw_sq = velocity[..., :2].square().sum(-1), angular_velocity[..., 2].square()
             upright_gate = torch.sigmoid((root_rot[..., 2, 2] - .85) / .03)
-            brake = _gaussian(speed_sq, .25) * _gaussian(yaw_sq, .35)
-            hold = (.35 * both_feet + .25 * _gaussian(feet_speed.mean(-1), .05)
-                    + .25 * _gaussian(speed_sq, .06) * _gaussian(yaw_sq, .10)
-                    + .15 * _gaussian(joint_velocity.square().mean(-1), .50))
-            cost = torch.where(active, upright_gate * (.4 * brake + .6 * hold - 1.), 0.)
+            stability = stop_stability(speed_sq, yaw_sq, feet_speed, joint_velocity.square().mean(-1),
+                                       both_feet, carrying)
+            cost = torch.where(active, upright_gate * stability, 0.)
             regularization = regularization + zero_cmd_cont_stab_weight * cost * CONTROL_DT
         if blend is None and override is None:
             return reference_reward + regularization
 
         if blend is not None and zero_cmd_stab_weight > 0:
             zero_mode = (mode == CommandMode.FREE_MOVE) | (mode == CommandMode.CARRY_MOVE)
             zero_vel = (cmd[..., :2].square().sum(-1) < 1e-8) & (cmd[..., 2].abs() < 1e-4)
             speed_sq = velocity[..., :2].square().sum(-1)
@@ -339,17 +363,17 @@ class CarryStudentTask:
             task = task + posture
             task_cap = 3.5 + .5 * present.to(task.dtype)
         else:
             task_cap = 2.5
         # Match the positive reward cap on both sides of the blend for each command and scene.
         style_cap = 2. * CONTROL_DT
         if track_cap is None:
             box_cap = (cfg.w_box_pos + cfg.w_box_ori + cfg.w_box_linvel + cfg.w_box_angvel) * CONTROL_DT
-            foot_cap = cfg.w_foot_pos * CONTROL_DT if len(self.feet) else 0.
+            foot_cap = cfg.foot_weight(present) * CONTROL_DT if len(self.feet) else 0.
             reference_cap = style_cap + .4 * (MAX_STEP_REWARD + foot_cap - style_cap + box_cap * present)
             reference_cap = reference_cap + carrying * CONTROL_DT
         else:
             reference_cap = track_cap
         command_reward = .3 * style + (reference_cap - .3 * style_cap) * (task / task_cap)
         base = reference_reward if blend is None else torch.lerp(reference_reward, command_reward, blend)
         if override is not None:
             # Online commands replace both the reference trajectory and its stride style.
@@ -762,35 +786,50 @@ class CarryPhysicalStats:
 class LocalTrackingLimits:
     """Provisional local tolerances, in m, rad, m/s and rad/s."""
     box_rmse_m: float = .20
     box_p95_m: float = .30
     box_angle_rmse_rad: float = .75
     xy_speed_rmse: float = .50
     yaw_rate_rmse: float = .80
     lift_tail_steps: int = 10
-    stand_tail_steps: int = 100
-    stand_speed_rmse: float = .15
-    stand_yaw_rmse: float = .30
+    stand_speed_rmse: float = LIMITS["A"].rms_mps
+    stand_yaw_rmse: float = LIMITS["A"].rms_rad_s
+    loaded_stand_speed_rmse: float = LIMITS["B"].rms_mps
+    loaded_stand_yaw_rmse: float = LIMITS["B"].rms_rad_s
 
 
 class UnifiedFiveTaskStats:
     """One row per rollout. Score the full clip independently of strict tracking termination."""
 
     def __init__(self, task, clips, limits=LocalTrackingLimits()):
         self.task, self.limits = task, limits
         m = self.motion = task.mdp.motion
         self.clips = clips
         self.stage = task.stages[clips]
         self.scene = m.scenes[clips]
         self.start, self.end = m.clip_start[clips], m.clip_end[clips]
         self.recovery = m.recovery_complete[clips]
         self.present = self.scene[:, 0].bool()
         self.zero = (self.stage == 4) & ~task.recovery_clips[clips]
         self.loaded = self.zero & self.present
+        self.zero_ids = self.zero.nonzero().flatten()
+        cuts = getattr(getattr(m, "commands", None), "zero_start", None)
+        self.cut = (cuts if cuts is not None else zero_start_frames(m))[clips] - self.start
+        self.moving = self.zero & (self.cut > 0)
+        # Count policy transitions independently of the clamped reference index.
+        self.transitions = torch.where(self.moving, self.cut + EVAL_HOLD, self.end - self.start)
+        self.stand_length = int(self.transitions[self.zero_ids].max()) if len(self.zero_ids) else 0
+        self.stand_trace = []
+        self.stand_rows = []
+        self.stand_limits = {
+            kind: replace(lim, rms_mps=limits.loaded_stand_speed_rmse if kind in "BD" else limits.stand_speed_rmse,
+                          rms_rad_s=limits.loaded_stand_yaw_rmse if kind in "BD" else limits.stand_yaw_rmse)
+            for kind, lim in LIMITS.items()
+        }
         self.active = torch.ones_like(clips, dtype=torch.bool)
         self.prev_xy = m.root_p[self.start, :2]
         self.yaw_u = init_causal_yaw_u(m.root_R[self.start])
         self.ref_yaw_u = self.yaw_u.clone()
         half = (m.box_rot[self.start, 2].abs() * self.scene[:, 1:4]).sum(-1)
         self.init_box_bot = m.box_pos[self.start, 2] - half
         for name in ("failed", "nonfinite", "true_lifted", "acquired", "terminal_grasp", "upright",
                      "placement_ok", "placement_and_recovery_ok", "lift_ok"):
@@ -798,16 +837,61 @@ class UnifiedFiveTaskStats:
         for name in ("both_run", "release_run", "post_steps", "single_loss", "dual_loss", "dual_run",
                      "max_dual_streak", "dual_detach_events", "loss_run", "max_loss_run", "samples"):
             setattr(self, name, torch.zeros_like(clips))
         for name in ("ref_path", "sim_path", "grasp_height", "max_drop", "min_rel_vz", "angle_ss", "pos_ss"):
             setattr(self, name, torch.zeros_like(self.init_box_bot))
         self.velocity_ss = torch.zeros_like(m.root_p[self.start])
         self.position_errors = []
 
+    def begin(self, state):
+        """Capture the actual reset pose before the first action, including reset noise."""
+        if self.stand_length:
+            self._stand_sample(state, torch.zeros_like(self.zero), torch.zeros_like(self.zero))
+
+    def _stand_sample(self, state, unsafe, moving_cmd):
+        p, rot, v, w = state[:4]
+        i = self.zero_ids
+        yaw = torch.atan2(rot[i, 1, 0], rot[i, 0, 0])
+        vx, vy = v[i, :2].unbind(-1)
+        c, s = yaw.cos(), yaw.sin()
+        self.stand_trace.append(torch.stack((p[i, 0], p[i, 1], yaw, v[i, :2].norm(dim=-1), w[i, 2],
+                                             unsafe[i], moving_cmd[i], c * vx + s * vy, c * vy - s * vx), -1))
+
+    def _stand_scores(self, speed):
+        stopped = torch.zeros_like(self.zero)
+        if not self.stand_length:
+            return stopped
+        trace = torch.stack(self.stand_trace).cpu()
+        tail_rms = []
+        self.stand_rows = []
+        # Transfer the small 05 cohort once, outside the simulation loop.
+        info = torch.stack((self.clips, self.cut, self.transitions, self.loaded.long()), -1)[self.zero_ids]
+        for j, (i, (clip, cut, end, loaded)) in enumerate(zip(self.zero_ids.tolist(), info.tolist())):
+            kind = ("D" if loaded else "C") if cut else ("B" if loaded else "A")
+            segment = trace[cut:end + 1, j].numpy()
+            row = measure(kind, segment[:, :5], expected_steps=end - cut,
+                          safe=not segment[1:, 5].any(), limits=self.stand_limits[kind])
+            # Expose component diagnostics on exactly the same complete dwell tail as T_B.
+            if row["rms_mps"] is None:
+                tail_rms.append(trace.new_full((3,), torch.nan))
+            else:
+                tail_rms.append(trace[cut:end + 1, j][-TAIL:, [7, 8, 4]].square().mean(0).sqrt())
+            before = int(trace[1:cut + 1, j, 6].sum())
+            after = int(segment[1:, 6].sum())
+            if after or (cut and not before):
+                row["failures"].append("invalid_command")
+                row["passed"] = False
+            row.update(world=i, clip=self.motion.names[clip], cut=cut,
+                       moving_steps_before=before, moving_steps_after=after)
+            self.stand_rows.append(row)
+        speed[self.zero_ids] = torch.stack(tail_rms).to(speed)
+        stopped[self.zero_ids] = stopped.new_tensor([r["passed"] for r in self.stand_rows])
+        return stopped
+
     def _grasp(self, both, neither, state, cmd, dest):
         # For loaded standing use the legacy five-step acquisition window.
         self.both_run = torch.where(self.active & both, self.both_run + 1, 0)
         self.release_run = torch.where(self.active & neither, self.release_run + 1, 0)
         post = self.active & self.acquired
         acquire = ~self.acquired & (self.both_run >= 2) & (~self.loaded | (dest - self.start <= 5))
         self.acquired |= acquire
         self.post_steps += post
@@ -823,17 +907,18 @@ class UnifiedFiveTaskStats:
         self.grasp_height = torch.where(acquire, height, self.grasp_height)
         self.max_drop = self.max_drop.maximum(torch.where(post, self.grasp_height - height, 0.))
         self.min_rel_vz = self.min_rel_vz.minimum(torch.where(post, state[8][:, 2] - state[2][:, 2], 0.))
 
     def _track(self, state, cmd, dest):
         m, lim = self.motion, self.limits
         valid = self.active & ~self.failed
         valid &= (self.stage != 0) | (self.end - dest < lim.lift_tail_steps)
-        valid &= ~self.zero | (self.end - dest < lim.stand_tail_steps)
+        # Keep native box diagnostics on the full zero-command phase, excluding the approach.
+        valid &= ~self.zero | (dest > self.start + self.cut)
         R = state[1]
         finite_R = torch.isfinite(R).all(dim=(-2, -1))
         R_safe = torch.where(finite_R[:, None, None], R, torch.eye(3, device=R.device, dtype=R.dtype))
         heading_m, next_u = causal_safe_yaw_step(R_safe, self.yaw_u)
         ref_m, next_ref_u = causal_safe_yaw_step(m.root_R[dest], self.ref_yaw_u)
         self.yaw_u = torch.where((self.active & finite_R)[:, None], next_u, self.yaw_u)
         self.ref_yaw_u = torch.where(self.active[:, None], next_ref_u, self.ref_yaw_u)
         heading = heading_m.transpose(-1, -2)
@@ -865,17 +950,22 @@ class UnifiedFiveTaskStats:
             finite &= action_finite
         self.nonfinite |= self.active & ~finite
         r20, r21, rzz = R[:, 2].unbind(-1)
         forward = (r20 <= -.20) & (r21.abs() <= .55)
         bend = (self.stage == 0) | (self.stage == 2) | ((self.stage == 1) & (rzz >= .15))
         tilt = (rzz < -.30) | ((rzz < .35) & ~(forward & bend))
         carrying = ((self.stage == 0) & self.true_lifted) | (self.stage == 1) | self.loaded
         drop = (bottom < .03) | ((box[:, :2] - p[:, :2]).norm(dim=-1) > .90)
-        self.failed |= self.active & (~finite | (p[:, 2] < .18) | tilt | (carrying & drop))
+        unsafe = ~finite | (p[:, 2] < .18) | tilt | (carrying & drop)
+        if len(self.stand_trace) <= self.stand_length and self.stand_length:
+            if not self.stand_trace:
+                raise RuntimeError("call begin(reset_state) before scoring zero stands")
+            self._stand_sample(state, ~finite | (~self.active & unsafe), (cmd[:, :3].abs() > 1e-6).any(-1))
+        self.failed |= self.active & unsafe
         self.sim_path += torch.where(self.active & finite, (p[:, :2] - self.prev_xy).norm(dim=-1), 0.)
         self.prev_xy = p[:, :2].clone()
         path_delta = self.motion.root_p[dest, :2] - self.motion.root_p[frame, :2]
         self.ref_path += torch.where(self.active, path_delta.norm(dim=-1), 0.)
         self._track(state, cmd, dest)
         self.upright |= terminal & self.task.upright(state)
         self.terminal_grasp |= terminal & both
         self.lift_ok |= terminal & self.true_lifted & raised & both & self.upright
@@ -893,20 +983,20 @@ class UnifiedFiveTaskStats:
         """Return rollout tensors. Prefixes cannot pass full physical completion."""
         lim = self.limits
         n = self.samples.clamp_min(1)
         speed = (self.velocity_ss / n[:, None]).sqrt()
         pos, angle = (self.pos_ss / n).sqrt(), (self.angle_ss / n).sqrt()
         p95 = torch.nanquantile(torch.stack(self.position_errors), .95, dim=0)
         box_ok = (pos <= lim.box_rmse_m) & (p95 <= lim.box_p95_m) & (angle <= lim.box_angle_rmse_rad)
         vel_ok = (speed[:, :2].amax(-1) <= lim.xy_speed_rmse) & (speed[:, 2] <= lim.yaw_rate_rmse)
-        stopped = (speed[:, :2].norm(dim=-1) <= lim.stand_speed_rmse) & (speed[:, 2] <= lim.stand_yaw_rmse)
+        stopped = self._stand_scores(speed)
         tb = torch.where((self.stage == 0) | (self.stage == 2), box_ok,
                          torch.where(self.stage == 1, vel_ok & box_ok, torch.where(self.zero, stopped, vel_ok)))
-        tb &= self.samples > 0
+        tb &= self.zero | (self.samples > 0)
         checks = dict(acquired=self.acquired, terminal_load=self.terminal_grasp & self.upright,
                       safe=~self.failed, no_sustained_loss=self.max_loss_run < 3,
                       event_cap=self.dual_detach_events <= 2,
                       fraction_cap=(self.post_steps > 0) & (50 * self.dual_loss <= self.post_steps),
                       descent_ok=self.min_rel_vz >= -.35, drop_ok=self.max_drop <= .04)
         core = self.loaded & ~self.active & torch.stack(list(checks.values())).all(0)
         tiers = {f"S{k}": core & (self.max_dual_streak <= k) for k in range(3)}
         carry = self.acquired & self.terminal_grasp & self.upright & (self.max_dual_streak <= 2)
@@ -947,10 +1037,15 @@ class UnifiedFiveTaskStats:
                 rows[key] = [x if x == x else None for x in values.tolist()]
             else:
                 rows[key] = values.tolist()
         counts = {}
         for name, mask in groups.items():
             indices = mask.nonzero().flatten().tolist()
             counts[name] = dict(n=len(indices), **{k: sum(rows[k][i] for i in indices)
                                                    for k, v in scores.items() if v.dtype == torch.bool})
-        return dict(limits=asdict(self.limits), default_tier="S2", per_stage=counts,
+        for row in self.stand_rows:
+            row.update({key: rows[key][row["world"]] for key in ("P", "T_B", "Y", "S2", "max_dual_streak",
+                                                                    "dual_detach_fraction", "max_cmd_comp_drop_m")})
+        return dict(gate_scorer_version=VERSION, stand_by_kind=summarize(self.stand_rows), stand_worlds=self.stand_rows,
+                    stand_limits={k: asdict(v) for k, v in self.stand_limits.items()},
+                    limits=asdict(self.limits), default_tier="S2", per_stage=counts,
                     complete=(~self.active).tolist(), per_world=rows)
diff --git a/src/blinkmimic/cmd_gen.py b/src/blinkmimic/cmd_gen.py
index 5cc406b..e8e324d 100644
--- a/src/blinkmimic/cmd_gen.py
+++ b/src/blinkmimic/cmd_gen.py
@@ -4,16 +4,18 @@ from __future__ import annotations
 
 from dataclasses import dataclass
 from enum import IntEnum
 from typing import TYPE_CHECKING
 
 import numpy as np
 import torch
 
+from g1_stand import HOLD_FRAMES
+
 from .rotations import causal_clip_yaw_mat, continuous_clip_yaw_mat, yaw_mat
 
 if TYPE_CHECKING:
     from .motion import MotionLib
 
 
 class CommandMode(IntEnum):
     FREE_MOVE = 0
@@ -96,29 +98,42 @@ class CommandState:
 
     @classmethod
     def from_replay(cls, frame, cmd, parameters):
         window, hold, quantize, left = parameters.unbind(-1)
         return cls(frame.clone(), window.long(), hold.bool(), quantize.bool(), left.long(),
                    _extract_continuous(cmd).clone())
 
 
+def zero_start_frames(motion):
+    """First zero command, or an unreachable frame for non-standing clips."""
+    names = getattr(motion, "names", ())
+    if not names:
+        return motion.clip_end + 1
+    zero = torch.tensor([name.startswith("05_zero_stand/") for name in names], device=motion.clip_start.device)
+    moving = torch.tensor([name.rsplit("/", 1)[-1].startswith(("C_", "D_")) for name in names],
+                          device=motion.clip_start.device)
+    cut = torch.where(moving, motion.clip_end + 1 - HOLD_FRAMES, motion.clip_start)
+    return torch.where(zero, cut.maximum(motion.clip_start), motion.clip_end + 1)
+
+
 class CommandLib:
     """Reference commands on the same device and global frame axis as the motion library."""
 
     @torch.no_grad()
     def __init__(self, motion: MotionLib, mode_ids: torch.Tensor, *, cmd_dim: int = 7,
                  safe_yaw_cmd: bool = False, causal_yaw_cmd: bool = False):
         if cmd_dim not in (7, 10):
             raise ValueError(f"Unsupported cmd_dim={cmd_dim}; expected 7 or 10")
         self.cmd_dim = cmd_dim
         self.extended = cmd_dim == 10
         self._clip_id = motion.clip_id
         self._clip_start = motion.clip_start
         self._clip_end = motion.clip_end
+        self.zero_start = zero_start_frames(motion)
         self.device = motion.root_R.device
         if mode_ids.shape != (motion.num_frames,):
             raise ValueError("Expected one command mode per reference frame")
         self.mode_id = mode_ids.to(device=self.device, dtype=torch.uint8)
         self._onehot = torch.eye(len(CommandMode), dtype=torch.float32, device=self.device)
         frames = torch.arange(motion.num_frames, device=self.device)
         if self.extended:
             self._noise_std = torch.tensor([0.015, 0.015, 0.025, 0.012, 0.020, 0.012],
@@ -175,16 +190,19 @@ class CommandLib:
             for clip in continuous.split(motion.clip_len.tolist())
         ]
         self._continuous_prefix = torch.cat(prefixes).to(self.device)
         self._velocity_prefix = self._continuous_prefix[:, :3]
         changed = self.mode_id[1:] != self.mode_id[:-1]
         self._mode_starts = torch.cat((frames[:1], frames[1:][changed]))
         self.smooth_continuous = self.lookahead_continuous(frames, self._eval_window)
         self.smooth_vel = self.smooth_continuous[:, :3]
+        # Reproducible even when a sampled episode starts halfway through a stand.
+        self.stand_cmd = self.smooth_continuous[self.zero_start.minimum(self._clip_end)].clone()
+        self.stand_cmd[:, :3] = 0.
 
     def lookahead_continuous(self, f: torch.Tensor, window: int | torch.Tensor) -> torch.Tensor:
         """Mean continuous reference channels over [f, f + window) within the clip."""
         clip = self._clip_id[f]
         stop = torch.minimum(f + window, self._clip_end[clip] + 1)
         total = self._continuous_prefix[stop + clip] - self._continuous_prefix[f + clip]
         return total / (stop - f).unsqueeze(-1)
 
@@ -230,16 +248,18 @@ class CommandLib:
                 mode_start = self._mode_starts[torch.searchsorted(self._mode_starts, f, right=True) - 1]
                 start = torch.maximum(self._clip_start[self._clip_id[f]], mode_start)
                 velocity_frame = start + ((f - start) // 40) * 40
                 post_frame = start + ((f - start) // 10) * 10
             raw = self.smooth_continuous[velocity_frame]
             if self.extended and eval_hold:
                 raw = torch.cat((raw[:, :3], self.smooth_continuous[post_frame, 3:]), dim=-1)
             cont = self._apply_deadzone_and_mask(f, raw, raw)
+            clip = self._clip_id[f]
+            cont = torch.where((f >= self.zero_start[clip])[:, None], self.stand_cmd[clip], cont)
         mode = self._onehot[self.mode_id[f].long()]
         if self.extended:
             return torch.cat((cont[:, :3], mode, cont[:, 3:]), dim=-1)
         return torch.cat((cont, mode), dim=-1)
 
     def _training_velocity(self, f, state, reset_mask):
         clip = self._clip_id[f]
         end = self._clip_end[clip]
@@ -259,25 +279,34 @@ class CommandLib:
         noisy = base + torch.randn_like(base) * self._noise_std
         cont = self._apply_deadzone_and_mask(f, noisy, base)
         quantized = (cont / self._quant_step).round() * self._quant_step
         if self.extended and self._has_box is not None:
             quantized = torch.cat((quantized[:, :5], torch.where(self._has_box[f][:, None], quantized[:, 5:], 0.0)), dim=-1)
         cont = torch.where(state.use_quantization[:, None], quantized, cont)
 
         current_mode = self.mode_id[f]
+        # Bypass both quantization and the previous hold on entry into a quiet command.
+        quiet = torch.zeros_like(reset)
+        if self.extended:
+            move = (current_mode == int(CommandMode.FREE_MOVE)) | (current_mode == int(CommandMode.CARRY_MOVE))
+            clean = self._apply_deadzone_and_mask(f, base, base)
+            stand = f >= self.zero_start[clip]
+            quiet = stand | (move & (clean[:, :3] == 0).all(-1))
+            clean = torch.where(stand[:, None], self.stand_cmd[clip], clean)
+            cont = torch.where(quiet[:, None], clean, cont)
         mode_changed = self.mode_id[previous.clamp_min(0)] != current_mode
-        refresh = reset | (state.use_hold & (mode_changed | (state.hold_left == 0)))
+        refresh = reset | quiet | (state.use_hold & (mode_changed | (state.hold_left == 0)))
         state.held_velocity.copy_(torch.where(refresh[:, None], cont, state.held_velocity))
         precision_mode = (current_mode == int(CommandMode.APPROACH_LIFT)) | (current_mode == int(CommandMode.LOWER_PLACE))
         long_hold = torch.randint(*self._long_hold, shape, device=self.device)
         short_hold = torch.randint(*self._short_hold, shape, device=self.device)
         hold_ticks = torch.where(precision_mode, short_hold, long_hold)
         remaining = torch.where(refresh, hold_ticks, state.hold_left)
-        state.hold_left.copy_(torch.where(state.use_hold, remaining - 1, 0))
+        state.hold_left.copy_(torch.where(state.use_hold & ~quiet, remaining - 1, 0))
         state.last_frame.copy_(f)
         return torch.where(state.use_hold[:, None], state.held_velocity, cont)
 
 
 class CommandFSM:
     """A two-button state machine driven by contact and posture cues at 50 Hz."""
 
     def __init__(self):
diff --git a/src/blinkmimic/evaluate.py b/src/blinkmimic/evaluate.py
index 081c48f..ce1ab8b 100644
--- a/src/blinkmimic/evaluate.py
+++ b/src/blinkmimic/evaluate.py
@@ -48,16 +48,17 @@ parser.add_argument("--online", action="store_true", help="evaluate the online p
 parser.add_argument("--pair_details", action="store_true", help="record first failure frames and raw command saturation")
 parser.add_argument("--eval_branch", choices=("teacher", "live_a", "student"), default="teacher",
                     help="roll out the frozen teacher, current A policy or deployable B policy")
 parser.add_argument("--eval_steps", type=int, help="evaluate a fixed prefix on clips with at least this many transitions")
 parser.add_argument("--eval_hold", action="store_true", help="hold reference commands for up to 40 control ticks")
 parser.add_argument("--seed", type=int, default=0)
 parser.add_argument("--common_disturbance_seed", type=int, help="clip-clock kick and force schedule")
 parser.add_argument("--eval_box_mass_range", metavar="LO,HI", help="evaluation-only box mass range in kg")
+parser.add_argument("--zero_stands_only", action="store_true", help="evaluate the complete ABCD cohort")
 parser.add_argument("--eval_split", default="train", help="train, val, test, all, or a comma-separated list")
 parser.add_argument("--eval_cmd_dim", type=int, choices=(7, 10))
 parser.add_argument("--causal_planner", choices=("none", "scheme_b"), default="none")
 parser.add_argument("--causal_planner_noise", action="store_true")
 parser.add_argument("--causal_approach_range_m", type=float, default=.85)
 parser.add_argument("--causal_place_range_m", type=float, default=.90)
 args = parser.parse_args()
 for name in ("causal_approach_range_m", "causal_place_range_m"):
@@ -250,18 +251,24 @@ if run_args.get("student_causal_heading", False) and getattr(motion, "commands",
     motion.commands = CommandLib(motion, motion.commands.mode_id, cmd_dim=cmd_dim,
                                  safe_yaw_cmd=args.safe_yaw_cmd, causal_yaw_cmd=True)
 # Keep the default RewardCfg for comparable Model A/B norm_return. Training ep_ret_norm
 # uses the training reward weights and can have a different normalization.
 layout = XiLayout(robot, dev)
 mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing,
           xi_slices=layout.slices)
 selected_clips = torch.arange(len(motion.names), device=dev)
+if args.zero_stands_only:
+    if task != "box_carry":
+        parser.error("--zero_stands_only requires box_carry")
+    selected_clips = selected_clips[(motion.clip_stage == 4) & ~motion.is_recovery_stage]
+    if not len(selected_clips):
+        parser.error("no 05_zero_stand clips")
 if args.eval_steps is not None:
-    selected_clips = selected_clips[motion.clip_len > args.eval_steps]
+    selected_clips = selected_clips[motion.clip_len[selected_clips] > args.eval_steps]
     if not len(selected_clips):
         parser.error("no clips have enough transitions for --eval_steps")
 clip_names = [motion.names[i] for i in selected_clips.tolist()]
 C = len(clip_names)
 N = C * args.repeats
 clip_of = selected_clips.repeat(args.repeats)
 
 
@@ -313,32 +320,40 @@ def evaluate(env: TrackingSim, ck: dict, record: str | None = None) -> dict:
         # Event prediction is training-only. Still check every evaluation weight strictly.
         decoders.load_state_dict({k: v for k, v in ck["decoders"].items() if not k.startswith("contact_event_head.")})
         depth_policy = student if open_loop else pi
         geometry_sum = torch.zeros(len(DEPTH_GEOMETRY_METRICS), device=dev, dtype=torch.float64)
         geometry_count = torch.zeros_like(geometry_sum)
     ids = torch.arange(N, device=dev)
     frames = motion.clip_start[clip_of].clone()
     if hasattr(env, "reset_eval_disturbances"):
-        env.reset_eval_disturbances(args.seed, frames=frames, common_seed=args.common_disturbance_seed)
+        schedule = {}
+        if args.common_disturbance_seed is not None and unified is not None and args.eval_steps is None:
+            schedule["schedule_lengths"] = (unified.transitions + 1).tolist()
+        env.reset_eval_disturbances(args.seed, frames=frames, common_seed=args.common_disturbance_seed, **schedule)
     else:
         env.done_eval[:] = False
         env.failed_eval[:] = False
         env.reset(ids, frames)
     friction_audit = None
     if args.eval_hand_box_friction is not None:
         original_mu = env.sim.model.geom_friction[:, :, 0].clone()
         friction_audit = apply_eval_hand_box_friction(env, args.eval_hand_box_friction)
     if camera is not None:
         camera.reset_extrinsics(ids)
     audit = None
     if hasattr(env, "reset_eval_disturbances"):
         audit = env.disturbance_audit = EvalDisturbanceAudit(env)
     clip_end = motion.clip_end[clip_of]
-    transitions = motion.clip_len[clip_of] - 1
+    native_steps = motion.clip_len[clip_of] - 1
+    transitions = native_steps
+    previous_cmd = None
+    if unified is not None:
+        unified.begin(env.state())
+        transitions = unified.transitions
     ret = torch.zeros(N, device=dev)
     stage_stats = CarryStageStats(motion, N, dev, action_metrics=args.pair_details) if motion.object_state else None
     first_failure = torch.full((N,), -1, device=dev, dtype=torch.long) if args.pair_details else None
     first_bits = torch.zeros_like(first_failure) if args.pair_details else None
     sensors = None
     if camera is not None and getattr(env, "randomize", False) and args.dr_parts != "dynamics":
         dr = robot.dr
         if dr.sensor_obs_delay_prob or dr.sensor_drop_prob or dr.depth_delay_max_steps or dr.depth_hold_prob:
@@ -370,18 +385,22 @@ def evaluate(env: TrackingSim, ck: dict, record: str | None = None) -> dict:
         if camera is not None:
             images = camera.images(with_targets=decoders is not None or planner is not None)
         if motion.object_state:
             if planner is None:
                 cmd = motion.commands.sample_cmd(env.f, train=False, eval_hold=args.eval_hold)
             else:
                 targets = images[-1] if camera is not None else sensor.images(with_targets=True)[-1]
                 cmd = planner.command(env, targets, sensor.contacts(),
-                                      zero=(stages == 4) & ~motion.is_recovery_stage[clip_of],
+                                      zero=env.f >= motion.commands.zero_start[clip_of],
                                       loaded=motion.scenes[clip_of, 0].bool())
+                if unified is not None and previous_cmd is not None:
+                    extension = unified.moving & (step >= native_steps)
+                    cmd = torch.where(extension[:, None], previous_cmd, cmd)
+                previous_cmd = cmd
             if with_commands:
                 modes_seen |= alive[:, None] & cmd[:, 3:7].bool()
         if camera is None:
             a = pi(hist, motion.goal(env.f, K))
             raw_finite = torch.isfinite(a).all(-1)
             if physical is not None:
                 a = torch.where(raw_finite[:, None], a, 0.)
             if args.pair_details and stage_stats is not None:
@@ -513,17 +532,18 @@ def evaluate(env: TrackingSim, ck: dict, record: str | None = None) -> dict:
             if not torch.equal(first_bits > 0, env.failed_eval):
                 raise RuntimeError("evaluation failure reasons disagree with the official termination")
             res["first_failure_bits"] = dict(zip(clip_names, first_bits.view(args.repeats, C).T.tolist()))
         res["first_failure_frames"] = dict(zip(clip_names, first_failure.view(args.repeats, C).T.tolist()))
         if stage_stats is not None:
             exceeded, total = stage_stats.commands.sum(0).tolist()
             res["command_saturation"] = dict(exceeded=exceeded, total=total)
     if stage_stats:
-        res["per_stage"] = stage_stats.summary(clip_ids=selected_clips if args.eval_steps else None, steps=args.eval_steps)
+        res["per_stage"] = stage_stats.summary(clip_ids=selected_clips if args.eval_steps or args.zero_stands_only else None,
+                                               steps=args.eval_steps)
         res.update(n_clips=C, n_rollouts=N, success_rate=1 - res["fail_rate"], iteration=ck["iteration"])
     if args.eval_steps is not None:
         res.update(eval_steps=args.eval_steps, eval_branch=args.eval_branch, survival_rate=1 - res["fail_rate"],
                    excluded_short_clips=[name for name, n in zip(motion.names, motion.clip_len.tolist()) if n <= args.eval_steps])
     if with_commands:
         res.update(eval_branch=args.eval_branch, eval_hold=args.eval_hold)
         for i, stage in enumerate(stage_names):
             if stage in res["per_stage"]:
@@ -580,16 +600,18 @@ env = make_env(sim_cfg, N, robot, motion, mdp, dev, eval_mode=True, randomize=ar
                common_disturbances=False)
 camera = contact_sensor = None
 if motion.object_state or run_args.get("policy_mode") == "tri_latent":
     from blinkmimic.carry_camera import CarryCamera
     contact_sensor = CarryCamera(env, deduplicate_meshes=run_args.get("render_mesh_dedup") == "on")
     if run_args.get("policy_mode") == "tri_latent":
         camera = contact_sensor
 override_suffix = "" if args.eval_sensor_profile == "default" else f"_{args.eval_sensor_profile}"
+if args.zero_stands_only:
+    override_suffix += "_abcd"
 if args.safe_yaw_cmd != run_args.get("safe_yaw_cmd", False):
     override_suffix += "_safe_yaw_cmd" if args.safe_yaw_cmd else "_legacy_yaw_cmd"
 if args.eval_hand_box_friction is not None:
     override_suffix += f"_hand_box_{args.eval_hand_box_friction}"
 if args.causal_planner != "none":
     override_suffix += "_scheme_b" + ("_noise" if args.causal_planner_noise else "")
 if args.eval_cmd_dim:
     override_suffix += f"_cmd{args.eval_cmd_dim}"
diff --git a/src/blinkmimic/mdp.py b/src/blinkmimic/mdp.py
index 08abe58..17fbb0f 100644
--- a/src/blinkmimic/mdp.py
+++ b/src/blinkmimic/mdp.py
@@ -5,21 +5,22 @@ velocity, joint positions and velocities. The carry task appends the box's (p, R
 """
 
 from __future__ import annotations
 
 from dataclasses import dataclass
 
 import torch
 
-from .box_carry import BOX_FEATURE_DIM, CARRY_TERMINATION_BODIES, box_features
+from .box_carry import BOX_FEATURE_DIM, CARRY_LEG_BODIES, CARRY_TERMINATION_BODIES, box_features
 from .kinematics import Kinematics
 from .motion import CONTROL_DT, MotionLib
 from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, so3_exp, yaw_mat
 from .sensing import SensingCfg, obs_noise
+from .teacher_route_a import bounded_hinge
 
 
 def state_dim(J: int, object_state: bool = False) -> int:
     return 13 + 2 * J + 13 * object_state
 
 
 def obs_dim(J: int) -> int:
     return J + J + 3 + 3 + J + 6
@@ -58,16 +59,46 @@ class RewardCfg:
     term_height: float = 0.25
     term_tilt: float = 0.8
     term_root_pos: float = 0.5
     term_body_pos: float = 0.5
     term_box_pos: float = 0.25
     term_box_ori: float = 0.8
     w_foot_pos: float = 0.0
     foot_pos_std: float = 0.09
+    sugar_gait: bool = False
+    leg_lift_free: float = 0.055
+    slip_std: float = 0.18
+    w_clear: float = 1.0
+    ankle_clearance: float = 0.090
+
+    def foot_weight(self, present):
+        return self.w_foot_pos * ~present if self.sugar_gait else self.w_foot_pos
+
+
+def movement_gate(velocity_xy, yaw_rate):
+    demand = velocity_xy.norm(dim=-1) + .25 * yaw_rate.abs()
+    return torch.sigmoid((demand - .12) / .03)
+
+
+def gait_terms(cfg, ankle_z, velocity_xy, foot_contacts, ref_contact, stage, weight, stop_active=None):
+    """Per-second rewards. Only the swing term still needs the branch's movement gate."""
+    speed = velocity_xy.norm(dim=-1)
+    support = foot_contacts.detach()
+    slip = weight * (support * (torch.exp(-speed.square() / cfg.slip_std**2) - 1.)).mean(-1)
+    swing = speed / torch.sqrt(speed.square() + .15**2)
+    low = bounded_hinge((cfg.ankle_clearance - ankle_z) / .025)
+    clear = -cfg.w_clear * ((1. - support) * swing * low).mean(-1)
+    # Keep phase supervision differentiable, including through the Joint16 marginals.
+    phase = -weight * (foot_contacts - ref_contact).square().mean(-1)
+    manipulation, locomotion = stage < 3, stage == 3
+    if stop_active is not None:
+        manipulation = manipulation & ~stop_active
+        locomotion = locomotion & ~stop_active
+    return slip, torch.where(manipulation, clear, 0.), torch.where(locomotion, phase, 0.)
 
 
 def flatten_state(S) -> torch.Tensor:
     p, R, v, w, q, qd = S[:6]
     fields = (p, mat_to_quat(R), v, w, q, qd)
     if len(S) > 6:
         box_p, box_R, box_v, box_w = S[6:]
         fields += (box_p, mat_to_quat(box_R), box_v, box_w)
@@ -125,16 +156,19 @@ class MDP:
         self.obs_scale = obs_scale(J).to(dev)
         if motion.object_state:
             self.obs_dim += BOX_FEATURE_DIM
             self.critic_extra += BOX_FEATURE_DIM
             self.obs_noise = torch.cat((self.obs_noise, self.obs_noise.new_zeros(BOX_FEATURE_DIM)))
             self.obs_scale = torch.cat((self.obs_scale, self.obs_scale.new_ones(BOX_FEATURE_DIM)))
             tracked = [kin.body_names[index] for index in kin.tracked_idx]
             self.term_bodies = torch.tensor([tracked.index(name) for name in CARRY_TERMINATION_BODIES], device=dev)
+            if cfg.sugar_gait:
+                self.leg_mask = torch.tensor([name in CARRY_LEG_BODIES for name in tracked], device=dev)
+                self.term_legs = self.leg_mask[self.term_bodies]
         # InstantTrack contact reward (training only): tracked-body indices of the feet, set by the trainer
         self.feet: list[int] = []
 
     # ---------------- observation ----------------
     def obs(self, S, a_prev, xi, f) -> torch.Tensor:
         """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
         p, R, v, w, q, qd = S[:6]
         # Stateful IMU configurations already apply their own sensor transform.
@@ -157,78 +191,108 @@ class MDP:
             features = torch.cat((features, box_features(S, self.motion.scene(f))), -1)
         return features
 
     def add_noise(self, o: torch.Tensor) -> torch.Tensor:
         return o + (2 * torch.rand_like(o) - 1) * self.obs_noise
 
     # ---------------- reward / termination ----------------
     def step_reward_limit(self, f):
-        """Per-frame score cap for simulator returns, excluding the imagination-only foot bonus."""
+        """Per-frame positive tracking cap, shared by reset sampling and both P2 branches."""
         c = self.cfg
-        limit = MAX_STEP_REWARD + (c.w_foot_pos * CONTROL_DT if len(self.feet) else 0.)
         if not self.motion.object_state:
-            return limit
+            return MAX_STEP_REWARD + (c.w_foot_pos * CONTROL_DT if len(self.feet) else 0.)
+        present = self.motion.scene(f)[..., 0].bool()
+        foot_weight = c.foot_weight(present) if len(self.feet) else 0.
         box_weight = c.w_box_pos + c.w_box_ori + c.w_box_linvel + c.w_box_angvel
-        return limit + CONTROL_DT * box_weight * self.motion.scene(f)[..., 0]
+        return MAX_STEP_REWARD + CONTROL_DT * foot_weight + CONTROL_DT * box_weight * present
+
+    def key_body_error(self, error, f):
+        """Raw squared tracking error. In 02/04 a leg may differ in stride phase, but not height."""
+        key = error.index_select(-2, self.term_bodies)
+        if not self.cfg.sugar_gait:
+            return key.square().sum(-1).amax(-1)
+        stage = self.motion.clip_stage[self.motion.clip_id[f]]
+        ignore_xy = ((stage == 1) | (stage == 3)).unsqueeze(-1) & self.term_legs
+        xy = key[..., :2].square().sum(-1)
+        return (torch.where(ignore_xy, 0., xy) + key[..., 2].square()).amax(-1)
 
     def _aligned_body_positions(self, p, R, rp, rR, f):
         # Align the reference links to the simulated pelvis XY and relative yaw, retaining reference height.
         dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
         anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
         ref_pos = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), self.motion.body_p[f] - rp.unsqueeze(-2))
         return ref_pos, dR
 
-    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0, kinematic_terms: bool = False):
+    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0, kinematic_terms: bool = False,
+               *, foot_contacts: torch.Tensor | None = None, stop_active=None):
         """Per-step reward (already multiplied by dt) comparing S with reference frame f.
 
-        ``w_contact`` > 0 adds the InstantTrack contact term: a smooth foot-contact indicator (ankle-roll
-        origin below 4.5 cm) matched to the reference's contact state, plus low horizontal foot speed while
-        the reference foot is down. Evaluation keeps ``w_contact = 0``, i.e. the paper's reward."""
+        Joint16 training supplies destination foot contacts. Legacy imagination uses InstantTrack.
+        Offline tracking evaluation leaves both inputs at their defaults."""
         c, m = self.cfg, self.motion
         p, R, v, w, q, qd = S[:6]
         bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
         rp, rR = m.root_p[f], m.root_R[f]
         ref_bp, dR = self._aligned_body_positions(p, R, rp, rR, f)
         ref_bR = mm3(dR.unsqueeze(-3), m.body_R[f])
         position_error = ref_bp - bp
-        body_pos_sq = position_error.square().sum(-1)
-        e_pos = body_pos_sq.mean(-1)
+        if c.sugar_gait:
+            stage = m.clip_stage[m.clip_id[f]]
+            present = m.scene(f)[..., 0].bool()
+            dz = position_error[..., 2]  # reference minus simulated height
+            leg_z = torch.relu(dz).square() + torch.relu(-dz - c.leg_lift_free).square()
+            free = (stage < 3).unsqueeze(-1) & self.leg_mask
+            body_pos_sq = position_error[..., :2].square().sum(-1) + torch.where(free, leg_z, dz.square())
+        else:
+            body_pos_sq = position_error.square().sum(-1)
+        foot_weight = c.w_foot_pos
         if c.w_foot_pos and len(self.feet):
             foot_error = position_error[..., self.feet, :]
             z_error = foot_error[..., 2]
             offset = getattr(m, "ref_foot_offset", None)
             if offset is not None:
                 z_error = z_error - offset[f]
             foot_sq = foot_error[..., :2].square().sum(-1) + z_error.square()
             e_foot = foot_sq.mean(-1)
+            if c.sugar_gait:
+                foot_weight = c.foot_weight(present)
             if c.w_foot_pos > 0 and offset is not None:
-                reward_body_pos_sq = body_pos_sq.clone()
-                reward_body_pos_sq[..., self.feet] = foot_sq
-                e_pos = reward_body_pos_sq.mean(-1)
+                # The calibrated floor belongs to the unboxed foot target only.
+                calibrated = torch.where(present[..., None], body_pos_sq[..., self.feet], foot_sq) if c.sugar_gait else foot_sq
+                body_pos_sq = body_pos_sq.clone()
+                body_pos_sq[..., self.feet] = calibrated
+        e_pos = body_pos_sq.mean(-1)
         e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
         e_lv = ((m.body_v[f] - bv) ** 2).sum(-1).mean(-1)
         e_av = ((m.body_w[f] - bw) ** 2).sum(-1).mean(-1)
         e_rp = ((rp - p) ** 2).sum(-1)
         e_ro = rot_angle_sq(rR, R)
         root_track = 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
         body_style = torch.exp(-e_pos / c.body_pos_std**2) + torch.exp(-e_ori / c.body_ori_std**2)
         r_track = (
             body_style
             + torch.exp(-e_lv / c.body_linvel_std**2)
             + torch.exp(-e_av / c.body_angvel_std**2)
             + root_track
             + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
         )
         if c.w_foot_pos and len(self.feet):
-            r_track = r_track + c.w_foot_pos * torch.exp(-e_foot / c.foot_pos_std**2)
+            r_track = r_track + foot_weight * torch.exp(-e_foot / c.foot_pos_std**2)
         r_rate = ((a - a_prev) ** 2).sum(-1)
         r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
         r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
-        if w_contact > 0:
+        if c.sugar_gait and w_contact > 0:
+            if foot_contacts is None:
+                raise ValueError("Joint16 gait rewards require destination foot contacts")
+            slip, clear, phase = gait_terms(c, bp[..., self.feet, 2], bv[..., self.feet, :2],
+                                            foot_contacts, m.ref_contact[f], stage, w_contact, stop_active)
+            move = movement_gate(m.root_v[f][..., :2], m.root_w[f][..., 2])
+            r = r + (slip + phase + move * clear) * CONTROL_DT
+        elif w_contact > 0:
             fz, rz = bp[..., self.feet, 2], m.body_p[f][..., self.feet, 2]
             c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
             rc = getattr(m, "ref_contact", None)  # MotionLib.set_ref_contact (--ref_contact_fix), else the fixed 4.5 cm
             c_ref = rc[f] if rc is not None else (rz < CONTACT_Z).float()
             slip = (bv[..., self.feet, :2] ** 2).sum(-1)
             r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
             r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
         detail = None
@@ -238,16 +302,18 @@ class MDP:
                 "e_body_pos": e_pos,
                 "e_body_ori": e_ori,
                 "e_root_pos": e_rp,
                 "action_rate": r_rate,
                 "joint_limit": r_lim,
             }
             if kinematic_terms:
                 detail.update(body_style=body_style * CONTROL_DT, body_p=bp, body_v=bv)
+                if c.sugar_gait and w_contact > 0:
+                    detail.update(gait_slip=slip, gait_clear=clear, gait_phase=phase)
         if m.object_state:
             box_p, box_R, box_v, box_w = S[6:]
             ref_p, ref_R, ref_v, ref_w = m.box_state(f)
             present = m.scene(f)[..., 0].bool()
             e_bp = ((box_p - ref_p) ** 2).sum(-1)
             e_bR = rot_angle_sq(box_R, ref_R)
             e_bv = ((box_v - ref_v) ** 2).sum(-1)
             e_bw = ((box_w - ref_w) ** 2).sum(-1)
@@ -258,34 +324,34 @@ class MDP:
                 + c.w_box_angvel * torch.exp(-e_bw / c.box_angvel_std**2)
             )
             box_reward = box_track * CONTROL_DT
             # Mask the total separately from the logged box term. Reusing the masked term in
             # both outputs triggers a Triton 3.6 layout conversion error with fused rotations.
             r = torch.where(present, r + box_reward, r)
             if terms:
                 detail.update(
-                    e_key_body_pos=body_pos_sq.index_select(-1, self.term_bodies).amax(-1),
+                    e_key_body_pos=self.key_body_error(position_error, f),
                     box_track=torch.where(present, box_reward, 0.0),
                     e_box_pos=torch.where(present, e_bp, 0.0),
                     e_box_ori=torch.where(present, e_bR, 0.0),
                     e_box_linvel=torch.where(present, e_bv, 0.0),
                     e_box_angvel=torch.where(present, e_bw, 0.0),
                 )
         return (r, detail) if terms else r
 
     def _carry_termination_errors(self, S, f, terms):
         if terms is not None:
             return terms["e_root_pos"], terms["e_key_body_pos"], terms["e_box_pos"], terms["e_box_ori"]
         m = self.motion
         p, R = S[:2]
         rp, rR = m.root_p[f], m.root_R[f]
         bp = self.kin.forward(*S[:6])[0]
         ref_bp, _ = self._aligned_body_positions(p, R, rp, rR, f)
-        body_pos_sq = (ref_bp - bp).square().sum(-1).index_select(-1, self.term_bodies).amax(-1)
+        body_pos_sq = self.key_body_error(ref_bp - bp, f)
         box_pos_sq = (S[6] - m.box_pos[f]).square().sum(-1)
         return (p - rp).square().sum(-1), body_pos_sq, box_pos_sq, rot_angle_sq(S[7], m.box_rot[f])
 
     def termination(self, S, f, *, terms=None) -> torch.Tensor:
         c = self.cfg
         p, R = S[0], S[1]
         rp, rR = self.motion.root_p[f], self.motion.root_R[f]
         e_z = (rp[..., 2] - p[..., 2]).abs()
diff --git a/src/blinkmimic/online_cmd.py b/src/blinkmimic/online_cmd.py
index 5028ca9..dc580ac 100644
--- a/src/blinkmimic/online_cmd.py
+++ b/src/blinkmimic/online_cmd.py
@@ -59,17 +59,19 @@ def override_mask(start):
     return start.get("stop_active", False) | start.get("ramp_active", False)
 
 
 def stop_target(state, scene, contacts, stage):
     bottom = state[6][:, 2] - (state[7][:, 2].abs() * scene[:, 1:4]).sum(-1)
     bearing = scene[:, 0].bool() & (stage != 3) & (contacts[:, 2:].any(-1) | ((stage == 1) & (bottom > .04)))
     mode = torch.where(bearing, int(Mode.CARRY_MOVE), int(Mode.FREE_MOVE))
     rel = (state[6][:, 2] - state[0][:, 2]).clamp(-.15, .25)
-    target = torch.stack((torch.full_like(rel, .76), torch.zeros_like(rel), torch.where(bearing, rel, 0.)), -1)
+    height = torch.where(torch.rand_like(rel) < .5, state[0][:, 2].clamp(.70, .785),
+                         .70 + .085 * torch.rand_like(rel))
+    target = torch.stack((height, torch.zeros_like(rel), torch.where(bearing, rel, 0.)), -1)
     return mode, target
 
 
 def remaining_steps(start, remaining):
     return torch.where(start["stop_active"], start["stop_remaining"].long().clamp_min(1), remaining)
 
 
 def supervision_allowed(fields, ramp_aligned):
@@ -123,23 +125,25 @@ class OnlineCommands:
             fields.update(ramp_active=active, ramp_target=self.planner.target)
             cmd = torch.where(active[:, None], ramp, cmd)
         if self.prob:
             # The simulator may start in the middle of a clip. Sample in the remaining interval.
             left = (m.clip_end[clip] - env.f).clamp(1, env.max_episode_steps)
             late = (stage == 0) | (stage == 2)
             hi = torch.where(late, left - 1, (left - 10).clamp(0, 150))
             lo = torch.where(late, (left // 2).clamp_min(10), 25).minimum(hi)
-            selected = student & (stage < 4) & (torch.rand_like(cmd[:, 0]) < self.prob)
-            tick = lo + (torch.rand_like(cmd[:, 0]) * (hi - lo + 1)).long()
+            # Reference tails can be extended. The episode timeout still consumes real steps.
+            hi = hi.clamp_max(env.max_episode_steps - self.hold)
+            selected = student & (stage < 4) & (hi >= lo) & (torch.rand_like(cmd[:, 0]) < self.prob)
+            tick = lo + (torch.rand_like(cmd[:, 0]) * (hi - lo + 1).clamp_min(1)).long()
             self.trigger = torch.where(fresh, torch.where(selected, tick, -1), self.trigger)
             start = student & (env.ep_step == self.trigger)
             mode, target = stop_target(env.state(), m.scene(env.f), contacts, stage)
             remaining = torch.where(fresh, 0, fields["stop_remaining"])
-            remaining = torch.where(start, min(self.hold, env.max_episode_steps), remaining)
+            remaining = torch.where(start, self.hold, remaining)
             fields.update(stop_active=remaining > 0, stop_remaining=remaining,
                           stop_mode=torch.where(start, mode, fields["stop_mode"]).to(torch.uint8),
                           stop_cmd=torch.where(start[:, None], target, fields["stop_cmd"]))
             previous = torch.where(fresh[:, None], cmd, self.previous)
             cmd = apply_stop_command(cmd, previous, fields["stop_active"], fields["stop_mode"], fields["stop_cmd"])
             self.previous = cmd
         return cmd
 
diff --git a/src/blinkmimic/train.py b/src/blinkmimic/train.py
index 85bcb6e..cc2ee09 100644
--- a/src/blinkmimic/train.py
+++ b/src/blinkmimic/train.py
@@ -166,17 +166,20 @@ parser.add_argument("--pi_beta1", type=float, default=0.9, help="Adam beta1 of t
 parser.add_argument("--pi_clip_value", type=float, default=0.1, help="element-wise policy gradient clip after the norm clip (<= 0: off)")
 parser.add_argument("--fused_rot", action="store_true", help="elementwise 3x3 products (fused by torch.compile) instead of cuBLAS bmm")
 parser.add_argument("--compile_more", action="store_true",
                     help="also compile the per-sim-step MDP heads (reward, termination, obs, goal), the WM normalizer inputs, and the critic bootstrap")  # fmt: skip
 parser.add_argument("--pi_ema", type=float,
                     help="Polyak average of the policy weights (decay per update); checkpoints store the average as 'pi'")  # fmt: skip
 parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
 parser.add_argument("--contact_reward", type=float,
-                    help="weight of the contact-matching / anti-slip reward term in imagination (evaluation reward unchanged)")
+                    help="contact and slip weight (default 0.6 for causal carry, evaluation reward unchanged)")
+parser.add_argument("--sugar_gait", action="store_true", default=None,
+                    help="stateless Joint16 gait rewards and phase-aware termination (default on for fresh Joint16 P2)")
+parser.add_argument("--no_sugar_gait", dest="sugar_gait", action="store_false", default=argparse.SUPPRESS)
 # ---- method changes of this release (defaults = SuperMimic baseline; scripts/train.sh sets the released recipe) ----
 parser.add_argument("--wm_structured", action="store_true",
                     help="semi-implicit world model: velocity increments + position corrections on top of the trapezoidal drift")
 parser.add_argument("--wm_mirror", type=float, default=0.0,
                     help="share of each world-model batch replaced by its left-right mirror image (physical symmetry; 0 = off)")
 parser.add_argument("--pi_opt", type=str, default="adam", choices=["adam", "muon"],
                     help="policy optimizer: adam, or muon = Muon (Jordan et al. 2024) on the hidden weight matrices of the encoder and "
                          "decoder at Adam's update RMS (same lr), Adam on the first / last layers and vectors")
@@ -262,16 +265,18 @@ parser.add_argument("--l05_fit_act_scale", type=float, default=1.)
 parser.add_argument("--place_tilt_mode", choices=("fixed", "directional"), default="fixed")
 parser.add_argument("--place_tilt_margin", type=float, default=.25)
 parser.add_argument("--student_local_term_stages", default="")
 parser.add_argument("--online_override_pure_cmd", action="store_true",
                     help="Use pure command rewards for stops and unsupervised ramps")
 parser.add_argument("--online_zero_cmd_prob", type=float, default=0.)
 parser.add_argument("--online_zero_hold_steps", type=int, default=100)
 parser.add_argument("--zero_cmd_cont_stab_weight", type=float, default=0.)
+parser.add_argument("--zero_cmd_rel_weight", type=float, default=0.,
+                    help="05 static dwell relative-root identity regularization in command fitting")
 parser.add_argument("--causal_ramp_aug_prob", type=float, default=0.)
 
 
 for flag in "causal_ramp_supervise cmd_norm_include_online imagine_sensor_delay aux_geom_at_img_time student_causal_heading student_keep_local_safety cmd_align_live_actor student_unified_cmd_opt".split():
     parser.add_argument("--" + flag, action="store_true")
     parser.add_argument("--no_" + flag, dest=flag, action="store_false", default=argparse.SUPPRESS)
 parser.add_argument("--student_wrist_pd_scale", type=float, default=0.)
 parser.add_argument("--student_wrist_pd_tail_cap", type=float, default=0.)
@@ -306,17 +311,17 @@ def parse_local_stages(value):
     return tuple(result)
 
 
 def validate_route_b(args):
     for name in ("stage2_loaded05_p_min", "l05_dagger_scale", "l05_fit_latent_scale", "l05_fit_act_scale",
                  "online_zero_cmd_prob", "causal_ramp_aug_prob"):
         if not 0 <= getattr(args, name) <= 1:
             parser.error(f"--{name} must be in [0, 1]")
-    for name in ("zero_cmd_cont_stab_weight", "place_tilt_margin"):
+    for name in ("zero_cmd_cont_stab_weight", "zero_cmd_rel_weight", "place_tilt_margin"):
         if not 0 <= getattr(args, name) < float("inf"):
             parser.error(f"--{name} must be finite and nonnegative")
     if args.online_zero_hold_steps < 1:
         parser.error("--online_zero_hold_steps must be positive")
     if args.student_wrist_pd_tail_cap and args.student_wrist_pd_tail_cap <= 2.:
         parser.error("--student_wrist_pd_tail_cap must be zero or greater than 2")
     if not (0 <= args.student_wrist_pd_u0 < 1 and all(0 <= x < float("inf") for x in
             (args.student_wrist_pd_scale, args.student_wrist_pd_tail_cap, args.student_cmd_fit_weight, args.student_cmd_rl_weight))):
@@ -392,16 +397,32 @@ def validate_teacher_options(args, *, restored=False):
     return {int(token) for token in tokens}
 
 
 def explicit_options(parser, argv):
     actions = parser._option_string_actions
     return {actions[token].dest for arg in argv if (token := arg.split("=", 1)[0]) in actions}
 
 
+def resolve_sugar_gait(args, prior):
+    # Check after inheriting the student's WM. Old reset bins use the legacy positive cap.
+    enabled = args.wm_joint_contact_modes and args.tri_variant == "direct_body_p2"
+    if args.resume:
+        saved = prior.get("sugar_gait", False)
+        if args.sugar_gait is not None and args.sugar_gait != saved:
+            parser.error("cannot switch gait reward on --resume with existing reset statistics")
+        args.sugar_gait = saved
+    if args.sugar_gait is None:
+        args.sugar_gait = enabled
+    if args.sugar_gait and not enabled:
+        parser.error("--sugar_gait requires a Joint16 P2 world model")
+    if args.sugar_gait and not 0. <= args.contact_reward < math.inf:
+        parser.error("--contact_reward must be finite and nonnegative")
+
+
 def merge_resume(args, prior, explicit):
     if "wm_joint_prior_head" in explicit and not prior.get("wm_joint_prior_head", False):
         parser.error("--wm_joint_prior_head conflicts with checkpoint architecture")
     immutable = """wm_joint_prior_head wm_joint_contact_modes wm_wrist_contact_modes wm_joint_wrist_contact wm_structured
                    hist goal_frames wm_hidden tri_variant tri_actor_input cmd_dim predict_rel_root""".split()
     for key in immutable:
         if prior.get(key) is not None:
             if key in explicit and getattr(args, key) != prior[key]:
@@ -416,17 +437,17 @@ def merge_resume(args, prior, explicit):
         teacher_pd_tail_cap teacher_loaded05_still_scale reset_soft_bin_cap l05_fit_latent_scale l05_fit_act_scale
         l05_dagger_scale loaded05_slip_weight loaded05_detach_weight loaded05_box_still_weight place_tilt_mode
         place_tilt_margin table_pen_weight student_local_term_stages online_zero_cmd_prob online_zero_hold_steps
         causal_ramp_supervise cmd_norm_include_online imagine_sensor_delay aux_geom_at_img_time student_causal_heading student_keep_local_safety cmd_align_live_actor student_unified_cmd_opt
         student_wrist_pd_scale student_wrist_pd_tail_cap student_wrist_pd_u0 student_wrist_pd_agg student_cmd_fit_weight student_cmd_rl_weight
         branch_a_hold_scale branch_a_nonboth_add branch_a_pd_scale branch_a_pd_u0 branch_a_pd_vel_scale branch_a_pd_tail_cap branch_a_pd_agg
         causal_ramp_aug_prob replay_policy_depth stage2_loaded05_p_min critic_prev_action critic_mask_unboxed
         safe_yaw_cmd student_track_term approach_tilt_mode approach_tilt_margin approach_start_boost
-        loaded05_start_boost online_override_pure_cmd zero_cmd_cont_stab_weight""".split()
+        loaded05_start_boost online_override_pure_cmd zero_cmd_stab_weight zero_cmd_cont_stab_weight zero_cmd_rel_weight""".split()
     for key in keys:
         if key not in explicit and prior.get(key) is not None:
             setattr(args, key, prior[key])
     validate_route_b(args)
     if "critic_prev_action" not in prior and "critic_prev_action" not in explicit and args.critic_prev_action:
         print("--resume: upgrading legacy v1 Critic to v2 (--critic_prev_action); pass --no_critic_prev_action to keep v1")
 
 
@@ -1004,16 +1025,17 @@ def resolve_branch_a_reward_args(args, parser, *, model_b_alternating, teacher_s
               f"tail_cap={args.branch_a_pd_tail_cap:g}, agg={args.branch_a_pd_agg})", flush=True)
 
 
 if MODEL_B_COMMANDS:
     from blinkmimic.tri_training import inherit_p2_world
 
     inherit_p2_world(args, ck if args.resume else source)
     FULL_AT_ITERS = validate_teacher_options(args, restored=True)
+resolve_sugar_gait(args, prior)
 resolve_branch_a_reward_args(
     args, parser, model_b_alternating=MODEL_B_ALTERNATING,
     teacher_source=None if args.resume else (source if WITH_COMMANDS else None),
     student_ck=ck if args.resume else None, explicit=explicit,
 )
 lag_source = ck["args"] if args.resume else (source["args"] if MODEL_B_COMMANDS else {})
 args.wm_lag_mode = resolve_wm_lag_mode(args.wm_lag_mode, lag_source,
                                       model_b_alternating=MODEL_B_ALTERNATING, dr_profile=args.dr_profile,
@@ -1055,17 +1077,18 @@ if args.student_causal_heading and getattr(motion, "commands", None) is not None
 if MODEL_B_ALTERNATING and args.gate_chunk_envs < sum(stage_index(stage) >= 3 for stage in motion.stages):
     parser.error("--gate_chunk_envs must fit all locomotion and fifth-stage clips in one fast probe")
 OBJECT_STATE = motion.object_state
 decode_state = partial(unflatten_state, object_state=OBJECT_STATE)
 if OBJECT_STATE:
     print(f"box_carry: {len(motion.names)} clips, {motion.num_frames} frames at 50 Hz", flush=True)
 layout = XiLayout(robot, dev)
 normalize_xi = layout.normalize
-reward_cfg = RewardCfg(w_foot_pos=.5, w_box_ori=1.2, w_action_rate=-.05) if CAUSAL else RewardCfg()
+reward_cfg = (RewardCfg(w_foot_pos=.5, w_box_ori=1.2, w_action_rate=-.05, sugar_gait=args.sugar_gait)
+              if CAUSAL else RewardCfg())
 mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing, reward_cfg,
           xi_slices=layout.slices)
 if ALTERNATING:
     student_task = CarryStudentTask(mdp, robot.joint_names)
     p_imag, p_collect, dagger_weight, reward_blend = [torch.zeros((), device=dev) for _ in range(4)]
     alternating_window = torch.zeros(4, dtype=torch.float64, device=dev)
     for tensor, value in zip((p_imag, p_collect, dagger_weight), gate.schedule):
         tensor.fill_(value)
@@ -1599,19 +1622,20 @@ def _imag_step_sensed(S, o_hist, a_prev, f, xi, xi_n, g, st):
     return S1, a, o_hist, f1, motion.goal(f1, K), st
 
 
 wrist_pd = (route_a.extract_wrist_pd_params(robot, dev)
             if args.teacher_pd_scale or args.student_wrist_pd_scale or getattr(args, "branch_a_pd_scale", 0.)
             else None)
 
 
-def _reward_term(S, f, a, a_prev, *, wrist_joint=None, q_src=None, qd_src=None, xi_raw=None):
+def _reward_term(S, f, a, a_prev, *, foot_contacts=None, wrist_joint=None, q_src=None, qd_src=None, xi_raw=None):
     if OBJECT_STATE:
-        reward, terms = mdp.reward(S, f, a, a_prev, terms=True, w_contact=args.contact_reward)
+        reward, terms = mdp.reward(S, f, a, a_prev, terms=True, w_contact=args.contact_reward,
+                                   foot_contacts=foot_contacts)
         if wrist_joint is not None and args.teacher_hold_scale:
             reward = reward + route_a.teacher_hold_penalty(
                 S, f, motion, wrist_joint, scale=args.teacher_hold_scale, nonboth_add=args.teacher_nonboth_add)
         if q_src is not None:
             mask, _ = route_a.teacher_hold_mask(motion, f)
             tail_cap = getattr(args, "teacher_pd_tail_cap", 0.)
             reward = reward + route_a.teacher_wrist_pd_penalty(
                 q_src, qd_src, S[5], a, a_prev, xi_raw, layout, wrist_pd, mask, scale=args.teacher_pd_scale,
@@ -1677,17 +1701,17 @@ def _alternating_reward(S, f, a, a_prev, cmd, contacts, use_student, blend):
     r_b, d_b = _student_score(S, f, cmd, contacts, terms, blend, soft=True)
     return torch.where(use_student, r_b, r_a), torch.where(use_student, d_b, d_a)
 
 
 def _causal_alternating_reward(S, f, a, a_prev, cmd, contacts, use_student, blend, specialize, wrist_joint=None,
                                stop_active=None, ramp_active=None, both_feet_prob=None,
                                causal_heading=None, pd_source=None):
     r_a, terms = MDP.reward(mdp, S, f, a, a_prev, terms=True, w_contact=args.contact_reward,
-                            kinematic_terms=True)
+                            kinematic_terms=True, foot_contacts=contacts[..., :2], stop_active=stop_active)
     r_b, d_b = _student_score(S, f, cmd, contacts, terms, blend, soft=True, track_cap=student_task.track_cap(f),
                               wrist_joint=wrist_joint, stop_active=stop_active, ramp_active=ramp_active,
                               both_feet_prob=both_feet_prob, causal_heading=causal_heading)
     if pd_source is not None and getattr(args, "student_wrist_pd_scale", 0.) > 0:
         r_b = r_b + student_pd_cost(pd_source, S[5], a, a_prev)
     track_term = getattr(args, "student_track_term", False)
     if specialize and not track_term and getattr(args, "stage3_dagger_weight", 0.) <= 0:
         return r_b, d_b, None
@@ -1710,19 +1734,30 @@ def _causal_alternating_reward(S, f, a, a_prev, cmd, contacts, use_student, blen
                                                      ref_heading=motion.causal_yaw[f] if causal_heading is not None
                                                      and hasattr(motion, "causal_yaw") else None)
         d_b = 1. - (1. - tracking) * (1. - d_b)
     if specialize:
         return r_b, d_b, d_a.detach()
     return torch.where(use_student, r_b, r_a), torch.where(use_student, d_b, d_a), d_a.detach()
 
 
+def _teacher_real_score(state, next_frame, action, previous):
+    # Called after the last physics substep and before episode returns and reset statistics are updated.
+    contacts = camera.contacts()
+    reward, terms = mdp.reward(state, next_frame, action, previous, terms=True, w_contact=args.contact_reward,
+                               foot_contacts=contacts[..., :2].float())
+    terms["contacts"] = contacts
+    return reward, mdp.termination(state, next_frame, terms=terms), terms
+
+
 def _p2_real_score(S, f, a, a_prev, cmd, contacts, use_student, blend, specialize, stop_active=None, ramp_active=None, both_feet_prob=None,
                                causal_heading=None, pd_source=None):
-    r_a, terms = MDP.reward(mdp, S, f, a, a_prev, terms=True, kinematic_terms=True)
+    contact_weight = args.contact_reward if getattr(args, "sugar_gait", False) else 0.
+    r_a, terms = MDP.reward(mdp, S, f, a, a_prev, terms=True, kinematic_terms=True,
+                            w_contact=contact_weight, foot_contacts=contacts[..., :2].float(), stop_active=stop_active)
     d_a = MDP.termination(mdp, S, f, terms=terms)
     r_b, d_b = _student_score(S, f, cmd, contacts.float(), terms, blend, soft=False, track_cap=student_task.track_cap(f),
                               stop_active=stop_active, ramp_active=ramp_active,
                               both_feet_prob=both_feet_prob, causal_heading=causal_heading)
     if pd_source is not None:
         r_b = r_b + student_pd_cost(pd_source, S[5], a, a_prev)
     if getattr(args, "student_track_term", False):
         tracking = d_a
@@ -2070,16 +2105,19 @@ def actor_update(*, critic_only=False):
     raw_actions = []
     student_pd = MODEL_B_ALTERNATING and (
         getattr(args, "student_wrist_pd_scale", 0.) > 0
         or (not specialize and getattr(args, "branch_a_pd_scale", 0.) > 0)
     )
     teacher_pd = getattr(args, "teacher_pd_scale", 0.) > 0.
     both_feet_probs = []
     teacher_contacts = TRI and not ALTERNATING and getattr(tri, "teacher_wrist_contact", False)
+    teacher_feet = TRI and not ALTERNATING and getattr(tri, "teacher_foot_contact", False)
+    if teacher_feet:
+        foot_contacts = []
     if teacher_contacts:
         wrist_joints = []
     if teacher_pd or student_pd:
         q_srcs, qd_srcs = [], []
     for t in range(HZ):
         live = valid[t]
         S = clean_state(S, live)
         a_prev = clean_rows(a_prev, live)
@@ -2140,21 +2178,23 @@ def actor_update(*, critic_only=False):
                     contacts.append(contact)
                     oracle_actions.append(oracle)
                     if t + 1 < HZ:
                         o_hist, priv = tri.alternating_observation(S, o_hist, a_prev, xi, f, all_goals[t + 1])
                         cmd = motion.commands.sample_cmd(f, cmd_state)
                 elif DIRECT:
                     reference = references[t] if references is not None else None
                     step = tri.direct_step(S, z, actor_input, o_hist[:, -1], a_prev, xi_n, scene, reference)
+                    if teacher_feet:
+                        foot_contacts.append(clean_rows(step[5], live))
                     if teacher_contacts:
-                        S, a_prev, z, raw, wrist_joint = step
+                        S, a_prev, z, raw, wrist_joint = step[:5]
                         wrist_joints.append(wrist_joint)
                     else:
-                        S, a_prev, z, raw = step
+                        S, a_prev, z, raw = step[:4]
                     if args.full_at_updates:
                         raw_actions.append(raw)
                 else:
                     S, a_prev, z = tri.imagine_step(S, z, actor_input, a_prev, xi_n, scene, references[t])
                 if not ALTERNATING and t + 1 < HZ:
                     if REENCODED:
                         o_hist, actor_input = tri.reencode_actor_input(S, o_hist, a_prev, xi, f, all_goals[t + 1], z)
                     else:
@@ -2196,16 +2236,18 @@ def actor_update(*, critic_only=False):
                                                      flat(contacts), use_student.repeat(HZ), reward_blend, specialize,
                                                      **joint_args)
     elif ALTERNATING:
         blend = reward_blend if specialize and args.student_reward == "command" else None
         r, d = alternating_reward(S_all, f_all, flat(As), flat(Aps), clean_rows(flat(cmds), valid.flatten()), flat(contacts),
                                   use_student.repeat(HZ), blend)
     else:
         teacher_args = {}
+        if teacher_feet:
+            teacher_args["foot_contacts"] = flat(foot_contacts)
         if teacher_contacts:
             teacher_args["wrist_joint"] = flat(wrist_joints)
         if teacher_pd:
             teacher_args.update(q_src=flat(q_srcs), qd_src=flat(qd_srcs), xi_raw=s["xi"].repeat(HZ, 1))
         r, d = reward_term(S_all, f_all, flat(As), flat(Aps), **teacher_args)
     r, d = r.view(HZ, B), d.view(HZ, B)
     if OBJECT_STATE:
         if ALTERNATING and not MODEL_B_ALTERNATING:
@@ -2321,17 +2363,17 @@ def actor_update(*, critic_only=False):
     set_requires_grad(critic, True)
     if ALTERNATING:
         set_command_bptt_grad(True)
     elif TRI and not getattr(args, "freeze_teacher_backbones", False):
         for enc in vector_encoders:
             set_requires_grad(enc, True)
     n_steps = length.clamp_min(1)
     reward_limit = mdp.step_reward_limit(s["f"])
-    if OBJECT_STATE:
+    if OBJECT_STATE and not getattr(args, "sugar_gait", False):
         reward_limit = reward_limit + 2 * args.contact_reward * CONTROL_DT
     reward = torch.where(active, r_sum / n_steps / reward_limit, 0.).sum() / count
     metrics = (loss.detach(), reward, gn.detach(), torch.where(active, c.detach(), 0.).sum() / count)
     if ALTERNATING:
         metrics += (rl_loss.detach(), dagger_loss.detach())
         if MODEL_B_ALTERNATING:
             metrics += (anchor_loss.detach(),)
             if not specialize:
@@ -2718,18 +2760,22 @@ def collect_tri_step():
         out["contact"] = out["terms"].pop("contacts")
         out["track_term"] = out["terms"].pop("track_term")
         domain_exit = out["terms"].pop("domain_exit", out["track_term"])
         if not truncate_students and not MODEL_B_ALTERNATING:
             alternating_window[0].add_((env_use_student & out["term"]).sum())
             alternating_window[1].add_((env_use_student & out["done"]).sum())
         truncate_students = False
     else:
-        out = env.step_core(act.clamp(-20, 20))
-        out["contact"] = camera.contacts()
+        if args.sugar_gait:
+            out = env.step_core(act.clamp(-20, 20), score=_teacher_real_score)
+            out["contact"] = out["terms"].pop("contacts")
+        else:
+            out = env.step_core(act.clamp(-20, 20))
+            out["contact"] = camera.contacts()
         if ALTERNATING:
             out["track_term"] = out["term"]
             domain_exit = out["track_term"]
     if P2 and not WITH_COMMANDS:
         env.record_teacher_contact(out, *route_a.teacher_hold_mask(motion, out["f"]))
     if args.wm_joint_contact_modes:
         tri.record_stage("reset_share", out["f"], out["ep_step"] == 0)
         tri.record_stage("frame_share", out["f"], torch.ones_like(out["done"]))
@@ -3202,20 +3248,22 @@ def check_stage3_safety(iteration):
     previous = best_deploy_policy if best_deploy_policy is not None and best_deploy_policy["stage"] == 3 else None
     best_score = previous["b_score"] if previous else None
     metadata = {}
     if "five_tasks" in stats:
         from blinkmimic.carry_gate import score_five_task_snapshot
         rank = score_five_task_snapshot(stats["five_tasks"], hard_nonfinite=stats["nonfinite_failed"])
         stats["five_task_score"] = rank
         safety, score = rank.get("safety"), rank["worst_margin"]
-        ranked = previous and previous.get("selection_mode") == "five_task_worst_margin"
+        version = stats["five_tasks"].get("gate_scorer_version", "unified_v1")
+        ranked = (previous and previous.get("selection_mode") == "five_task_worst_margin"
+                  and previous.get("gate_scorer_version", "unified_v1") == version)
         refresh = rank["safe"] and (not ranked or (score, rank["mean_Y"]) > (
             previous["worst_margin"], previous["mean_Y"]))
-        metadata = dict(selection_mode="five_task_worst_margin", **rank)
+        metadata = dict(selection_mode="five_task_worst_margin", gate_scorer_version=version, **rank)
     else:
         # Compatibility for older external probes which expose only run/run_loaded05_full.
         safety, score = stats.get("safety_survival"), survival
         refresh = (stats.get("nonfinite_failed") == 0 and safety is not None and math.isfinite(safety)
                    and safety >= .90 and not stats["survival_50_alarm"]
                    and (best_score is None or score >= best_score))
     if refresh:
         best_deploy_policy = capture_deploy_policy_snapshot(
diff --git a/src/blinkmimic/tri_training.py b/src/blinkmimic/tri_training.py
index 492a8ed..579cef8 100644
--- a/src/blinkmimic/tri_training.py
+++ b/src/blinkmimic/tri_training.py
@@ -270,16 +270,27 @@ def wm8_batch_stats(err_last, valid, student, in_domain, importance=None):
     totals = (torch.where(masks, err_last.detach(), 0.) * weights).sum(1)
     return torch.stack((totals / mass.clamp_min(1e-8), mass > 0), 1).flatten()
 
 
 def carry_state(flat):
     return unflatten_state(flat, object_state=True)
 
 
+def static_dwell_mask(motion, frame, state, cmd):
+    """Use the measured velocity and the reference clock, never a history across episode resets."""
+    clip = motion.clip_id[frame]
+    zero = (motion.clip_stage[clip] == 4) & ~motion.is_recovery_stage[clip]
+    cut = motion.commands.zero_start[clip]
+    static = cut == motion.clip_start[clip]
+    wait = torch.where(static, 50, torch.where(motion.scenes[clip, 0].bool(), 75, 60))
+    quiet = (state[:, 7:9].norm(dim=-1) < torch.where(static, .025, .03)) & (state[:, 12].abs() < .06)
+    return zero & (frame >= cut + wait) & quiet & (cmd[:, :3].abs() < 1e-4).all(-1)
+
+
 def scaled_latent_losses(prediction, targets, variance, valid, dims, importance=None):
     """One variance-scaled, masked rollout loss per modality, summed over time per start."""
     errors = torch.where(valid[..., None].bool(), prediction - targets, 0.).square().split(dims, -1)
     losses = []
     for error, var in zip(errors, variance.split(dims)):
         scaled = error.mean(-1) / var.mean().clamp_min(1e-6)
         if importance is not None:
             scaled = scaled * importance
@@ -313,16 +324,17 @@ def event_loss(head, hidden, targets, weighted, detach):
     logits = head(hidden.detach() if detach else hidden).view_as(targets)
     loss = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none").mean(-1)
     return (loss * weighted).sum() / len(targets)
 
 
 class TriLatentUpdates:
     wm_lag_mode = "legacy"
     action_lag_slice = None
+    teacher_foot_contact = False
 
     def __init__(self, policy, world, decoders, failure, mdp, motion, normalize_xi, args, *, teacher=None, command_scale=None,
                  xi_layout=None):
         self.policy, self.world, self.decoders, self.failure = policy, world, decoders, failure
         self.mdp, self.motion, self.normalize_xi, self.args = mdp, motion, normalize_xi, args
         self.wm_lag_mode = getattr(args, "wm_lag_mode", "legacy")
         self.action_lag_slice = xi_layout.slices.get("action_lag") if xi_layout is not None else None
         if self.action_lag_slice is not None:
@@ -346,16 +358,17 @@ class TriLatentUpdates:
         self.model_b_alternating = policy.variant == P2_VARIANT and getattr(args, "student_mode", None) == "alternating"
         self.freeze_backbones = bool(getattr(args, "freeze_teacher_backbones", False))
         self.detach_wrist_state = (bool(getattr(args, "detach_wrist_state", True))
                                    and not getattr(args, "actor_wrist_geom_grad", False))
         self.joint_calib_metrics = {}
         self.stage_counts = {key: torch.zeros(5, device=next(world.parameters()).device, dtype=torch.float64)
                              for key in ("reset_share", "frame_share", "wm_step_share", "actor_start_share")}
         self.event_params = tuple(decoders.contact_event_head.parameters()) if hasattr(decoders, "contact_event_head") else ()
+        self.teacher_foot_contact = (not self.model_b_alternating and getattr(args, "sugar_gait", False))
         self.teacher_wrist_contact = (teacher is None and policy.causal_carry and not self.model_b_alternating
                                       and getattr(world, "joint_wrist_contact", False)
                                       and (getattr(args, "teacher_streak_scale", 0.) > 0. or not self.detach_wrist_state
                                            or getattr(args, "teacher_hold_scale", 0.) > 0.
                                            or getattr(args, "teacher_pd_scale", 0.) > 0.))
         self.command_scale = command_scale
         if teacher is not None or decoders.geometry_supervision:
             self.depth_supervision = torch.compile(self._depth_supervision)
@@ -443,21 +456,23 @@ class TriLatentUpdates:
     def _imagine_expanded(self, S, wm_latent, actor_input, previous, xi_n, scene, next_reference):
         a = run_mlp(self.policy.actor, actor_input).clamp(-20, 20)
         S1, _, z1 = self.step_world_dynamics(S, a, previous, xi_n, scene, wm_latent, next_reference)
         return S1, a, z1
 
     def _direct_step(self, S, z, features, latest, previous, xi_n, scene, reference):
         raw = self.policy.command(features, latest)
         action = raw.clamp(-20, 20)
-        if getattr(self, "teacher_wrist_contact", False):
+        if self.teacher_foot_contact or getattr(self, "teacher_wrist_contact", False):
             state, logits = self.step_carry_dynamics(S, action, previous, xi_n, scene)
-            _, wrist_joint = self.world.contact_probabilities(logits)
+            contacts, wrist_joint = self.world.contact_probabilities(logits)
             with torch.no_grad():
                 next_z = self.world.step_depth(S, state, scene, z)
+            if self.teacher_foot_contact:
+                return state, action, next_z, raw.detach(), wrist_joint, contacts[..., :2]
             return state, action, next_z, raw.detach(), wrist_joint
         if self.policy.causal_carry:
             a_dyn, ap_dyn = self._dynamics_actions(action, previous, xi_n)
             state = self.world.step(S, a_dyn, ap_dyn, xi_n, scene)
             with torch.no_grad():
                 next_z = self.world.step_depth(S, state, scene, z)
         else:
             state, _, next_z = self.step_world_dynamics(S, action, previous, xi_n, scene, z, reference)
@@ -674,17 +689,17 @@ class TriLatentUpdates:
         )
         geometry = masked_mean(errors, valid)
         weights = geometry.new_tensor((1., 1., .1, 1., 1.))
         self.depth_metrics.copy_(torch.cat((geometry.detach(), valid.sum(0).float(), weighted_pixels.detach()[None])))
         depth_l1 = pixels.mean() if self.teacher is not None else weighted_pixels
         return depth_l1, (geometry * weights).sum()
 
     def _command_supervision(self, body, depth, cmd, priv, box, visible, contact, contact_valid, sample_mask=None,
-                             alpha_d=None, *, latent_scale=None, act_scale=None, geom_cmd=None):
+                             alpha_d=None, *, latent_scale=None, act_scale=None, geom_cmd=None, dwell=None):
         if sample_mask is not None:
             # Use fixed shapes for capture and keep invalid student inputs out of the teacher and its gradients.
             body, depth, cmd, priv, box = (
                 torch.where(sample_mask.view(-1, *([1] * (x.ndim - 1))), x, 0.)
                 for x in (body, depth, cmd, priv, box)
             )
             if alpha_d is not None:
                 alpha_d = torch.where(sample_mask.view(-1, *([1] * (alpha_d.ndim - 1))), alpha_d, 0.)
@@ -698,16 +713,21 @@ class TriLatentUpdates:
         aux = command_aux_loss(run_mlp(self.decoders.cmd_aux_head, z_b), box, visible, contact, contact_valid,
                                sample_mask, cmd=cmd if geom_cmd is None else geom_cmd)
         reduce = torch.mean if sample_mask is None else lambda x: masked_mean(x, sample_mask)
         rel = latent.new_zeros(())
         if self.policy.predict_rel_root:
             target = body[:, -REL_ROOT_FRAMES:, BODY:]
             estimate = self.policy.student_relative_root(body, z_b.detach())
             rel = reduce((estimate - target).square().mean((-2, -1)))
+            if dwell is not None:
+                valid = dwell if sample_mask is None else dwell & sample_mask
+                residual = (estimate - self.policy.rel_root_identity6).square().mean((-2, -1))
+                # fit_cmd multiplies rel by two, including in the captured command graph.
+                rel = rel + .5 * self.args.zero_cmd_rel_weight * masked_mean(residual, valid)
         if latent_scale is not None:
             latent = latent * latent_scale
         if act_scale is not None:
             action_mse = action_mse * act_scale
         return reduce(latent), reduce(cosine), reduce(action_mse), aux, rel
 
     def _command_labels(self, sample, mirrored=None):
         f = sample["f"]
@@ -803,16 +823,18 @@ class TriLatentUpdates:
                     act_scale = torch.where(loaded, wa, 1.)
         alpha_d = w.get("depth_gate")
         extra = (alpha_d,) if alpha_d is not None else ()
         scales = {} if latent_scale is None and act_scale is None else dict(latent_scale=latent_scale, act_scale=act_scale)
         if getattr(self.args, "aux_geom_at_img_time", False) and "approach_img" in w:
             # Only table selection uses the imaged mode. The actor and contact labels stay current.
             scales["geom_cmd"] = w["cmd"].clone()
             scales["geom_cmd"][:, 4] = w["approach_img"]
+        if causal and getattr(self.args, "zero_cmd_rel_weight", 0.) and self.policy.predict_rel_root:
+            scales["dwell"] = static_dwell_mask(self.motion, w["f"], w["s"], w["cmd"])
         latent, cosine, action, auxiliary, rel = self.command_supervision(
             w["body"], cmd_depth, w["cmd"], priv, box, w["visible"] & box[:, 0].bool(), w["contact0"], w["ep_step"] > 0,
             sample_mask, *extra, **scales,
         )
         if causal:
             loss = latent + self.args.cmd_action_weight * action + 0.25 * auxiliary + 2.0 * rel
         else:
             loss = latent + 8 * action + 0.3 * auxiliary
diff --git a/src/g1_stand/__init__.py b/src/g1_stand/__init__.py
new file mode 100644
index 0000000..a6b9b19
--- /dev/null
+++ b/src/g1_stand/__init__.py
@@ -0,0 +1,117 @@
+"""Shared 50 Hz standing benchmark. Only NumPy is needed in the Sim2Sim process."""
+from dataclasses import dataclass
+
+import numpy as np
+
+DT = .02
+CONFIRM = 15
+TAIL = 100
+HOLD_FRAMES = 150
+EVAL_HOLD = 180
+VERSION = "unified_v2"
+
+
+@dataclass(frozen=True)
+class Limits:
+    calm_mps: float
+    deadline: int
+    brake_m: float
+    brake_deg: float
+    drift_m: float
+    drift_deg: float
+    rms_mps: float
+    rms_rad_s: float
+    calm_rad_s: float = .06
+
+
+LIMITS = {
+    "A": Limits(.025, 40, .050, 5, .025, 3, .020, .05),
+    "B": Limits(.025, 40, .045, 4, .020, 2.5, .015, .04),
+    "C": Limits(.030, 60, .250, 10, .030, 3.5, .020, .05),
+    "D": Limits(.030, 75, .300, 8, .025, 3, .015, .04),
+}
+
+
+def first_run(mask, minimum=CONFIRM):
+    if len(mask) < minimum:
+        return None
+    hits = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask, minimum).all(-1))
+    return int(hits[0]) if hits.size else None
+
+
+def measure(kind, trace, *, expected_steps=None, safe=True, limits=None):
+    """Rows are (x, y, yaw in radians, planar speed, world wz), starting at the pre-command pose."""
+    lim = LIMITS[kind] if limits is None else limits
+    static = kind in ("A", "B")
+    a = np.asarray(trace, dtype=np.float64)
+    n = len(a) - 1
+    failures = []
+    if not safe:
+        failures.append("unsafe")
+    if n < (50 if static else 0) + TAIL or (expected_steps is not None and n < expected_steps):
+        failures.append("incomplete")
+    result = dict(kind=kind, steps=max(0, n), stop_step=None, confirm_step=None, anchor_step=None,
+                  settle_time_s=None, brake_m=None, brake_deg=None, drift_m=None, drift_deg=None,
+                  rms_mps=None, rms_rad_s=None, failures=failures, passed=False)
+    if not np.isfinite(a).all():
+        failures.append("nonfinite")
+        return result
+    if n <= 0:
+        return result
+    xy, yaw = a[:, :2], np.unwrap(a[:, 2])
+    calm = (a[1:, 3] < lim.calm_mps) & (np.abs(a[1:, 4]) < lim.calm_rad_s)
+    first = first_run(calm)
+    stop = None if first is None else first + 1
+    confirm = None if stop is None else stop + CONFIRM - 1
+    if stop is None or (confirm if static else stop) > lim.deadline:
+        failures.append("unsettled")
+    if stop is not None:
+        result.update(stop_step=stop, confirm_step=confirm, settle_time_s=stop * DT)
+
+    def excursion(begin, end):
+        d = xy[begin:end + 1] - xy[begin]
+        return float(np.linalg.norm(d, axis=1).max()), float(np.rad2deg(np.abs(yaw[begin:end + 1] - yaw[begin]).max()))
+
+    brake_m, brake_deg = excursion(0, lim.deadline if static else (stop or n))
+    result.update(brake_m=brake_m, brake_deg=brake_deg)
+    if brake_m > lim.brake_m or brake_deg > lim.brake_deg:
+        failures.append("brake_exceeded")
+    anchor = 50 if static else stop
+    if anchor is None or anchor > n:
+        return result
+    drift_m, drift_deg = excursion(anchor, n)
+    result.update(anchor_step=anchor, drift_m=drift_m, drift_deg=drift_deg)
+    if drift_m > lim.drift_m:
+        failures.append("drift_xy")
+    if drift_deg > lim.drift_deg:
+        failures.append("drift_yaw")
+    if n - anchor < TAIL:
+        if "incomplete" not in failures:
+            failures.append("incomplete")
+        return result
+    speed, wz = np.sqrt(np.mean(np.square(a[-TAIL:, 3:5]), axis=0))
+    result.update(rms_mps=float(speed), rms_rad_s=float(wz))
+    if speed > lim.rms_mps or wz > lim.rms_rad_s:
+        failures.append("rms_failed")
+    result["passed"] = not failures
+    return result
+
+
+def summarize(rows):
+    """Disjoint ABCD diagnostics, separate from the six groups used for model selection."""
+    summary = {}
+    for kind in LIMITS:
+        group = [r for r in rows if r["kind"] == kind]
+        if not group:
+            continue
+        reasons = sorted({reason for r in group for reason in r["failures"]})
+        stats = dict(n=len(group), T_B=sum(r["passed"] for r in group),
+                     failures={reason: sum(reason in r["failures"] for r in group) for reason in reasons})
+        for key in ("settle_time_s", "brake_m", "brake_deg", "drift_m", "drift_deg", "rms_mps", "rms_rad_s"):
+            values = [r[key] for r in group if r[key] is not None]
+            stats[key] = dict(n=len(values), median=float(np.median(values)), max=max(values)) if values else None
+        for key in ("P", "Y", "S2"):
+            if key in group[0] and (key != "S2" or kind in ("B", "D")):
+                stats[key] = sum(r[key] for r in group)
+        summary[kind] = stats
+    return summary
diff --git a/tools/eval_zero_cmd_40s.py b/tools/eval_zero_cmd_40s.py
index b5928af..0c4bda0 100644
--- a/tools/eval_zero_cmd_40s.py
+++ b/tools/eval_zero_cmd_40s.py
@@ -1,53 +1,50 @@
 """Closed-loop command-to-zero benchmark. Keep physics, sensors and actor history across the switch."""
 import argparse
 import json
 
 import numpy as np
 import torch
 
+from g1_stand import CONFIRM, LIMITS, VERSION, first_run, measure
+
 from blinkmimic.carry_task import CarryStudentTask
 from blinkmimic.motion import CONTROL_DT as DT
 from blinkmimic.phase0_eval import Deployment, add_probe_arguments
 
 REGIMES = ("01_lift_to_zero", "02_carry_to_zero", "03_place_to_zero", "04_loco_to_zero")
 COUNTS = (32, 48, 32, 30)
 
 
 def runs(mask):
     edges = np.diff(np.r_[0, mask, 0])
     return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))
 
 
-def first_run(mask, minimum=10):
-    return next((start for start, end in runs(mask) if end - start >= minimum), None)
-
-
-def quiet_metrics(xy, speed, yaw, kicks, forces):
-    """Require 200 ms confirmation, date settlement at the start of the qualifying interval."""
+def quiet_metrics(trace, loaded, kicks, forces, safe):
+    """trace[0] is the last pose before the switch, followed by one row per control step."""
+    kind = "D" if loaded else "C"
+    stand = measure(kind, trace, safe=safe)
+    speed, yaw = trace[1:, 3], np.abs(trace[1:, 4])
     brake = first_run((speed < .15) & (yaw < .20))
-    calm = (speed < .08) & (yaw < .10)
-    strict = (speed < .05) & (yaw < .10)
-    settle = first_run(calm)
-    drift = None if settle is None else float(np.linalg.norm(xy[settle:] - xy[settle], axis=1).max())
+    calm = (speed < LIMITS[kind].calm_mps) & (yaw < LIMITS[kind].calm_rad_s)
     # A kick is applied after its transition. For sustained forces, time recovery from release.
     events = [("kick", int(i), int(i + 1)) for i in np.flatnonzero(kicks)]
     events += [("force", i, j) for i, j in runs(forces)]
     recoveries = []
     for kind, start, end in sorted(events):
         lag = first_run(calm[end:])
-        recoveries.append(dict(kind=kind, step=start, recovery_s=None if lag is None else lag * DT,
-                               within_2s=lag is not None and lag * DT <= 2.))
+        recoveries.append(dict(kind=kind, step=start, recovery_s=None if lag is None else (lag + 1) * DT,
+                               within_2s=lag is not None and (lag + 1) * DT <= 2.))
     def seconds(t):
-        return None if t is None else t * DT
-    return dict(brake_time_s=seconds(brake), settle_time_s=seconds(settle),
-                settle_strict_time_s=seconds(first_run(strict)),
-                settled_total_s=int(calm.sum()) * DT, settled_strict_total_s=int(strict.sum()) * DT,
-                post_settle_drift_m=drift, disturbances=recoveries,
+        return None if t is None else (t + 1) * DT
+    return dict(brake_time_s=seconds(brake), settle_time_s=stand["settle_time_s"], stand=stand,
+                settled_total_s=int(calm.sum()) * DT, post_settle_drift_m=stand["drift_m"],
+                post_settle_yaw_deg=stand["drift_deg"], disturbances=recoveries,
                 re_settle_within_2s_rate=rate(sum(x["within_2s"] for x in recoveries), len(recoveries)))
 
 
 def rate(k, n):
     return k / n if n else None
 
 
 def support_metrics(hands, drop, vz, safe, upright, normal, stride, sub_hands):
@@ -155,17 +152,18 @@ def run(args):
         placed &= (bv.norm(dim=-1) <= .15) & (bw.norm(dim=-1) <= .50)
         # Keep carrying through brief vertical unloading of a freely held box.
         airborne = (bottom > .04) & ((bottom - top).abs() > .04) & ((stage != 0) | (bottom - initial > .04))
         bearing = ((stage != 3) & (support[-1][:, 0].ge(1.) | (airborne & runner.contacts[:, 2:].any(-1))))
         columns = [*p[:, :2].unbind(1), v[:, :2].norm(dim=-1), w[:, 2].abs(), fall,
                    CarryStudentTask.upright(s), bottom - initial, placed, (bottom < .03) | (distance > .90),
                    box[:, 2] - p[:, 2], cmd[:, 9], bv[:, 2] - v[:, 2], loaded,
                    env.last_kick if env.push_enabled else stage < 0,
-                   runner.force_active if env.force_enabled else stage < 0, ~finite]
+                   runner.force_active if env.force_enabled else stage < 0, ~finite,
+                   torch.atan2(R[:, 1, 0], R[:, 0, 0])]
         history.append(torch.stack(columns, 1))
     data = torch.stack(history).cpu().numpy()
     forces = torch.stack(support).cpu().numpy()
     rows = []
     for i, (clip, k, start) in enumerate(zip(clips.tolist(), stage.tolist(), cut.tolist())):
         trace = data[:start + steps, i]
         samples = forces[:stride * len(trace), i]
         hands = samples[stride - 1::stride, 2:].astype(bool)
@@ -175,36 +173,34 @@ def run(args):
         acquired = len(previous) == 2 and previous.all()
         eligible = (acquired and before[-1, 6] >= .05 if k == 0 else acquired if k == 1 else
                     before[-1, 7] and len(previous) == 2 and not previous.any() if k == 2 else
                     np.linalg.norm(before[-1, :2] - before[0, :2]) > .05)
         switched = bool(eligible and not before[:, 4].any() and (loaded == (k < 2)))
         finite = bool(np.isfinite(trace).all() and np.isfinite(samples).all() and not trace[:, 15].any())
         safe = bool(finite and not after[:, 4].any() and not (loaded and after[:, 8].any()))
         clean = np.nan_to_num(after.astype(float), nan=0., posinf=0., neginf=0.)
-        metrics = quiet_metrics(clean[:, :2], clean[:, 2], clean[:, 3], clean[:, 13], clean[:, 14])
+        window = trace[start - 1:, [0, 1, 16, 2, 3]]
+        metrics = quiet_metrics(window, loaded, clean[:, 13], clean[:, 14], safe)
         upright = bool(after[-1, 5])
         passed = switched and safe and upright
         if loaded:
             post = samples[start * stride:]
             drop = (float(before[-1, 9]) - clean[0, 10]) - (clean[:, 9] - clean[:, 10])
             metrics.update(support_metrics(hands[start:], np.nan_to_num(drop), clean[:, 11], safe and acquired, upright,
                                            np.nan_to_num(post[:, 1].astype(float), posinf=0., neginf=0.),
                                            stride, post[:, 2:].astype(bool)))
             passed &= metrics["S2"]
         if args.profile == "calm_dr":
-            brake, settle = metrics["brake_time_s"], metrics["settle_time_s"]
-            passed &= (brake is not None and brake < 2 and settle is not None and settle <= 5
-                       and metrics["settled_total_s"] > 35 and metrics["post_settle_drift_m"] <= .10
-                       and all(x["ok"] for x in metrics.get("impacts", [])))
+            passed &= metrics["stand"]["passed"] and all(x["ok"] for x in metrics.get("impacts", []))
         rows.append(dict(clip=m.names[clip], stream_id=env.common_schedule.stream_ids[i], regime=REGIMES[k], switched=switched, switch_step=start,
                          loaded=loaded, box_mass=masses[i], finite=finite, safe=safe, passed=bool(passed), **metrics))
     return dict(kind="zero", profile=args.profile, seed=args.seed, steps=steps, impact_dt=DT / stride,
-                brake_thresholds=dict(speed=.15, yaw_rate=.20), confirmation_s=.2,
-                settle_thresholds=dict(speed=.08, strict_speed=.05, yaw_rate=.10),
+                gate_scorer_version=VERSION, brake_thresholds=dict(speed=.15, yaw_rate=.20),
+                confirmation_s=CONFIRM * DT, settle_thresholds=dict(speed=LIMITS["C"].calm_mps, yaw_rate=.06),
                 smoke=bool(args.steps), per_regime=summarize(rows), worlds=rows)
 
 
 if __name__ == "__main__":
     parser = argparse.ArgumentParser(description=__doc__)
     add_probe_arguments(parser)
     parser.add_argument("--profile", choices=("calm_dr", "push_dr"), default="calm_dr")
     parser.add_argument("--max_clips_per_regime", type=int)
diff --git a/tools/test_phase1_routeb.py b/tools/test_phase1_routeb.py
index 3bfc3ec..3c767ea 100644
--- a/tools/test_phase1_routeb.py
+++ b/tools/test_phase1_routeb.py
@@ -71,22 +71,29 @@ class Launch(unittest.TestCase):
             self.assertEqual(args.iterations, 12500)
             self.assertEqual((args.wm_joint_wrist_contact, args.l05_dagger_scale == 0.,
                               args.place_tilt_mode == "directional", args.online_zero_cmd_prob > 0),
                              tuple(i == j for j in range(1, 5)))
             self.assertEqual(args.stage3_dagger_weight, base.stage3_dagger_weight)
             self.assertEqual(args.student_local_term_mask, (False, i == 3, False, i == 3, False))
             print(f"r{i} syntax, guard and preset + override parsing OK")
 
+    def test_zero_preset(self):
+        flags = subprocess.check_output(["bash", "-c", 'source scripts/presets.sh; echo "${PRESET[alternating_p2_deploy_v2]}"'],
+                                        cwd=ROOT, text=True)
+        args = cli(shlex.split(flags))
+        self.assertEqual((args.zero_cmd_stab_weight, args.zero_cmd_cont_stab_weight, args.zero_cmd_rel_weight,
+                          args.online_zero_hold_steps, args.stage2_loaded05_p_min), (0., .7, .05, 180, .75))
+
     def test_validation(self):
         self.assertEqual(cli(["--student_local_term_stages", "01,02_carry_move,2,3,05_zero_stand"]).student_local_term_mask,
                          (True,) * 5)
         for flag in ("student_local_term_stages", "l05_dagger_scale", "l05_fit_act_scale", "l05_fit_latent_scale",
                      "place_tilt_margin", "online_zero_cmd_prob", "online_zero_hold_steps", "causal_ramp_aug_prob",
-                     "zero_cmd_cont_stab_weight"):
+                     "zero_cmd_cont_stab_weight", "zero_cmd_rel_weight"):
             with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                 cli(["--"+flag, "-1"])
 
 
 class RouteB(unittest.TestCase):
     @classmethod
     def setUpClass(cls):
         torch.manual_seed(41)
@@ -278,16 +285,52 @@ class RouteB(unittest.TestCase):
             return values
         sample = scope["buffer"].sample_commands()
         sample["f"] = torch.arange(2)
         scope["buffer"].sample_commands = lambda *a, **kw: sample
         tri.command_supervision = check
         fit()
         self.assertTrue(observed)
 
+    def test_dwell_supervision(self):
+        scope, fit = self.fixture()
+        tri = fit.func.__self__
+        m = tri.motion
+        m.clip_stage = torch.tensor([4, 4])
+        m.clip_start = torch.tensor([0, 0])
+        m.is_recovery_stage = torch.tensor([False, True])
+        m.clip_id = torch.arange(100).clamp_max(1)
+        m.clip_id[50] = 0
+        m.commands.zero_start = torch.zeros(2, dtype=torch.long)
+        m.scenes = torch.ones(2, 10)
+        tri.args.zero_cmd_rel_weight = .05
+        # The head is initialized at exact identity. Inject a known nonzero residual.
+        with torch.no_grad():
+            tri.policy.hat_rel[-1].bias.fill_(.2)
+        sample = scope["buffer"].sample_commands()
+        sample["f"] = torch.tensor([50, 51])
+        sample["cmd"][:, :3] = 0.
+        scope["buffer"].sample_commands = lambda *a, **kw: sample
+        original = tri.command_supervision
+        observed = []
+        def check(*args, **kw):
+            self.assertEqual(kw["dwell"].tolist(), [True, False])
+            baseline = original(*args)
+            shaped = original(*args, **kw)
+            delta = shaped[-1] - baseline[-1]
+            self.assertAlmostEqual(2. * delta.item(), .05 * .2 ** 2, places=6)
+            grad = torch.autograd.grad(delta, tuple(tri.policy.hat_rel.parameters()), retain_graph=True)
+            self.assertGreater(sum(x.abs().sum() for x in grad), 0.)
+            self.assertEqual(original(*args, dwell=torch.zeros(2, dtype=torch.bool))[-1], baseline[-1])
+            observed.append(True)
+            return shaped
+        tri.command_supervision = check
+        fit()
+        self.assertTrue(observed)
+
     def test_stop_replay(self):
         f = self.frames(0, 1, 2, 3)
         f = self.m.clip_end[self.m.clip_id[f]] - 1
         state = list(self.m.ref_state(f))
         state[6][:, 2] = state[0][:, 2] + .4
         env = NS(f=f, motion=self.m, state=lambda: tuple(state), max_episode_steps=500, ep_step=f*0)
         config = NS(online_zero_cmd_prob=1., online_zero_hold_steps=100, causal_ramp_aug_prob=0.)
         live = online.OnlineCommands(env, self.kin, config)
@@ -338,17 +381,17 @@ class RouteB(unittest.TestCase):
             self.assertTrue(stop_active.all())
             return reward(*args)
         scope["causal_alternating_reward"] = guarded
         boot = []
         with scope["critic"].register_forward_pre_hook(lambda mod, x: boot.append(x[2][:, -10:])):
             metrics, rollout = scope["actor_update"]()
         self.assertTrue(rollout[8].all())
         self.assertEqual(metrics[5], 0.)
-        self.assertTrue(torch.equal(rollout[-1][-1], prev[:2]) and torch.equal(boot[0], prev[:2]))
+        self.assertTrue(torch.equal(rollout[10][-1], prev[:2]) and torch.equal(boot[0], prev[:2]))
 
     def test_clip_hold(self):
         # Exercise the real TrackingSim timeout and cut logic with a no-op physics backend.
         f = self.frames(1).repeat(4)
         end = self.m.clip_end[self.m.clip_id[f]]
         action = torch.zeros(4,29)
         noop = lambda *a: None
         sim = NS(J=29, f=end-1, xi=torch.zeros(4,222), ep_step=torch.tensor([0,0,0,499]), max_episode_steps=500,
diff --git a/tools/test_sugar_gait.py b/tools/test_sugar_gait.py
new file mode 100644
index 0000000..5e4fda7
--- /dev/null
+++ b/tools/test_sugar_gait.py
@@ -0,0 +1,223 @@
+"""Joint16 reward, gradient and collection contracts. Run with PYTHONPATH=src."""
+import math
+import unittest
+from types import SimpleNamespace
+from unittest.mock import Mock
+
+import torch
+
+from blinkmimic.alternating import cmd_domain_exit
+from blinkmimic.box_carry import CARRY_LEG_BODIES, STAGES, ZERO_STAND_STAGE, task_robot
+from blinkmimic.carry_reset import capped_softmax
+from blinkmimic.carry_task import CarryStudentTask
+from blinkmimic.kinematics import Kinematics
+from blinkmimic.mdp import MDP, RewardCfg, gait_terms, movement_gate
+from blinkmimic.motion import CONTROL_DT
+from blinkmimic.networks import WorldModel
+from blinkmimic.objective import actor_objective_varlen
+from blinkmimic.tri_training import TriLatentUpdates
+
+if __package__:
+    from .test_tri_latent import load_entrypoint_functions
+else:
+    from test_tri_latent import load_entrypoint_functions
+
+
+class Gait(unittest.TestCase):
+    def setUp(self):
+        robot = task_robot("g1", "box_carry")
+        kin = Kinematics(robot, "cpu")
+        self.f = f = torch.arange(6)
+        self.scene = scene = torch.zeros(6, 10)
+        scene[:, 0] = torch.tensor([1, 1, 1, 0, 1, 0])
+        scene[:, 1:4] = .12
+        p = torch.tensor([[0., 0., .80]]).repeat(6, 1)
+        R = torch.eye(3).repeat(6, 1, 1)
+        v = torch.zeros_like(p)
+        q = torch.tensor(robot.default_joint_pos_list()).repeat(6, 1)
+        self.a = a = torch.zeros_like(q)
+        box = p + torch.tensor([.25, 0., .04])
+        box_R = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]).repeat(6, 1, 1)
+        self.state = p, R, v, v, q, a, box, box_R, v, v
+        bp, bR, bv, bw = kin.forward(*self.state[:6])
+        self.motion = m = SimpleNamespace(
+            object_state=True, root_p=p, root_R=R, root_v=v.clone(), root_w=v.clone(),
+            body_p=bp, body_R=bR, body_v=bv, body_w=bw, box_pos=box, box_rot=box_R,
+            box_state=lambda i: (box[i], box_R[i], v[i], v[i]), scene=lambda i: scene[i], scenes=scene,
+            stages=(*STAGES[:4], ZERO_STAND_STAGE, ZERO_STAND_STAGE), clip_id=f,
+            clip_stage=torch.tensor([0, 1, 2, 3, 4, 4]), is_recovery_stage=f < 0,
+            ref_contact=torch.ones(6, 2), ref_foot_offset=torch.zeros(6, 2))
+        self.cfg = RewardCfg(sugar_gait=True, w_foot_pos=.5, w_box_ori=1.2, w_action_rate=-.05)
+        self.knee = robot.joint_names.index("left_knee_joint")
+        self.mdp = MDP(kin, m, q[0], 33, cfg=self.cfg)
+        self.task = CarryStudentTask(self.mdp, robot.joint_names)
+        self.mdp.feet = torch.tensor(self.task.feet)
+        self.cmd = torch.zeros(6, 10)
+        self.cmd[f, torch.tensor([4, 5, 6, 3, 5, 3])] = 1.
+        self.cmd[:, 7] = .80
+        self.cmd[:, 9] = .04
+
+    def score(self, state=None, **kwargs):
+        return self.mdp.reward(state or self.state, self.f, self.a, self.a, terms=True, **kwargs)
+
+    def test_caps_and_reset_sampling(self):
+        cap = self.task.track_cap(self.f)
+        torch.testing.assert_close(cap, torch.tensor([.174, .174, .174, .110, .174, .110]))
+        reward, terms = self.score(w_contact=.6, foot_contacts=torch.ones(6, 2), kinematic_terms=True)
+        torch.testing.assert_close(reward, cap)
+        g_max = cap / (1 - .99)
+        logits = -25. * (.9 * reward / (1 - .99)) / g_max
+        torch.testing.assert_close(capped_softmax(logits, .25), torch.full_like(cap, 1 / 6))
+        # The legacy blend fallback uses only the available positive foot bonus.
+        self.cmd[:, 3:7] = 0.
+        self.cmd[self.f, 3 + 2 * self.scene[:, 0].long()] = 1.
+        inputs = self.state, self.scene, self.cmd, torch.ones(6, 4), terms, .6
+        fallback = .04 + .4 * (cap - .04) + self.scene[:, 0] * CONTROL_DT
+        torch.testing.assert_close(self.task.reward(*inputs, 1.), fallback)
+        torch.testing.assert_close(self.task.reward(*inputs, 1., track_cap=cap), cap)
+        torch.testing.assert_close(self.task.reward(*inputs, .15, track_cap=cap), torch.lerp(fallback, cap, .15))
+
+    def test_tracking_dead_zone_and_calibration(self):
+        m = self.motion
+        leg = self.task.feet[0]
+        m.ref_foot_offset[:, 0] = .03
+        m.body_p[:, leg, 2] -= torch.tensor([.045, -.02, .075, -.03, .045, -.03])
+        _, terms = self.score()
+        expected = torch.tensor([0., .02, .02, 0., .045, 0.]).square() / m.body_p.shape[1]
+        torch.testing.assert_close(terms["e_body_pos"], expected, atol=1e-8, rtol=1e-5)
+        self.assertAlmostEqual(terms["e_key_body_pos"][0].item(), .045**2)
+        m.body_p[0, self.task.palms[0], 2] -= .045
+        self.assertGreater(self.score()[1]["e_body_pos"][0], 0.)
+
+    def test_local_global_and_cached_termination(self):
+        m, mdp = self.motion, self.mdp
+        tracked = [mdp.kin.body_names[i] for i in mdp.kin.tracked_idx]
+        for name in (*CARRY_LEG_BODIES, "torso_link", "left_palm_link"):
+            for axis in (0, 1, 2):
+                bp = m.body_p.clone()
+                m.body_p[:, tracked.index(name), axis] += .60
+                expected = torch.ones(6, dtype=torch.bool)
+                if name in CARRY_LEG_BODIES and axis != 2:
+                    expected[[1, 3]] = False
+                _, terms = self.score()
+                for cached in (terms, None):
+                    self.assertTrue(torch.equal(mdp.termination(self.state, self.f, terms=cached), expected))
+                    self.assertTrue(torch.equal(mdp.soft_termination(self.state, self.f, terms=cached) > .5, expected))
+                for soft in (True, False):
+                    self.assertTrue(torch.equal(self.task.local_termination(self.state, self.f, soft=soft) > .5, expected))
+                m.body_p = bp
+
+    def test_gates_signs_and_gradients(self):
+        stage = self.motion.clip_stage
+        p = torch.full((6, 2), .25, requires_grad=True)
+        v = torch.zeros(6, 2, 2)
+        v[:, 0, 0] = .18
+        v.requires_grad_()
+        z = torch.full((6, 2), .065)
+        z[2] = .090
+        z.requires_grad_()
+        inputs = self.cfg, z, v, p, self.motion.ref_contact, stage, .6
+        slip, clear, phase = gait_terms(*inputs)
+        torch.testing.assert_close(slip, torch.full_like(slip, .6 * .25 * (math.exp(-1) - 1) / 2))
+        self.assertEqual((clear < 0).tolist(), [True, True, False, False, False, False])
+        self.assertEqual((phase < 0).tolist(), [False, False, False, True, False, False])
+        self.assertAlmostEqual(phase[3].item(), -.6 * .75**2)
+        stop = gait_terms(*inputs, stop_active=stage >= 0)
+        torch.testing.assert_close(stop[0], slip)
+        self.assertFalse(stop[1].any() or stop[2].any())
+        dv, dp = torch.autograd.grad(slip.sum(), (v, p), allow_unused=True, retain_graph=True)
+        self.assertIsNone(dp)
+        self.assertTrue((dv[:, 0, 0] < 0).all() and dv.isfinite().all())
+        dz, dv, dp = torch.autograd.grad(clear.sum(), (z, v, p), allow_unused=True)
+        self.assertIsNone(dp)
+        self.assertTrue(dz[0, 0] > 0 and not dz[2:].any() and dv.isfinite().all())
+        self.assertTrue((torch.autograd.grad(phase.sum(), p)[0][3] > 0).all())
+        self.assertAlmostEqual(movement_gate(torch.zeros(2), torch.tensor(-.48)).item(), .5)
+
+    def test_real_and_imagined_scores(self):
+        m = self.motion
+        m.root_v[:, 0] = .18
+        self.cmd[:, 0] = .18
+        p = self.state[0].clone()
+        p[:, 2] -= self.motion.body_p[:, self.task.feet[0], 2] - .06
+        state = (p, self.state[1], m.root_v, *self.state[3:])
+        contacts = torch.tensor([[True, False, True, True]]).repeat(6, 1)
+        camera = Mock()
+        camera.contacts.return_value = contacts
+        args = SimpleNamespace(sugar_gait=True, contact_reward=.6, teacher_hold_scale=0.,
+                               approach_tilt_mode="fixed", approach_tilt_margin=.25)
+        scope = load_entrypoint_functions(
+            "train", ("_teacher_real_score", "_reward_term", "_student_score", "_p2_real_score",
+                      "_causal_alternating_reward"), args=args, camera=camera, torch=torch, mdp=self.mdp,
+            MDP=MDP, OBJECT_STATE=True, student_task=self.task, motion=m, cmd_domain_exit=cmd_domain_exit)
+        inputs = state, self.f, self.a, self.a
+        real, _, terms = scope["_teacher_real_score"](*inputs)
+        camera.contacts.assert_called_once_with()
+        self.assertIs(terms["contacts"], contacts)
+        imagined = scope["_reward_term"](*inputs, foot_contacts=contacts[:, :2].float())[0]
+        torch.testing.assert_close(imagined, real)
+        delta = real - self.score(state)[0]
+        self.assertTrue((delta < 0).all())
+        reward = torch.compile(scope["_causal_alternating_reward"], backend="eager", fullgraph=True)
+        for student in (False, True):
+            use = torch.full((6,), student)
+            extra = use, torch.tensor(.15), False
+            collected = scope["_p2_real_score"](*inputs, self.cmd, contacts, *extra)[0]
+            predicted = reward(*inputs, self.cmd, contacts.float(), *extra)[0]
+            torch.testing.assert_close(collected, predicted)
+            args.contact_reward = 0.
+            base = scope["_p2_real_score"](*inputs, self.cmd, contacts, *extra)[0]
+            args.contact_reward = .6
+            torch.testing.assert_close(collected - base, delta)
+        self.cmd[:, 0] = 0.
+        changed = scope["_p2_real_score"](*inputs, self.cmd, contacts, *extra)[0]
+        args.contact_reward = 0.
+        base = scope["_p2_real_score"](*inputs, self.cmd, contacts, *extra)[0]
+        self.assertTrue(((changed - base)[:3] > delta[:3]).all())
+
+    def test_32_step_clearance_through_fk(self):
+        # A controlled joint increment isolates the FK path from other WM and tracking gradients.
+        length = 32
+        f = self.f[1].expand(length)
+        state = [s[f] for s in self.state]
+        state[0][:, 2] += .06 - self.motion.body_p[1, self.task.feet[0], 2]
+        state[2][:, 0] = .25
+        increments = torch.zeros_like(state[4], requires_grad=True)
+        state[4] = state[4] + increments.cumsum(0)
+        contacts = torch.tensor([[0., 1.]]).expand(length, 2)
+        _, terms = self.mdp.reward(state, f, increments, self.a[f], terms=True, kinematic_terms=True,
+                                   w_contact=.6, foot_contacts=contacts)
+        r = terms["gait_clear"][:, None] * CONTROL_DT
+        mask = torch.arange(length)[:, None] < 27
+        objective, _, _ = actor_objective_varlen(r, torch.zeros_like(r), None, .99, mask)
+        grad, = torch.autograd.grad(objective.sum(), increments)
+        self.assertTrue(grad.isfinite().all())
+        self.assertTrue(grad[0, self.knee].abs() > grad[26, self.knee].abs() > 0.)
+        self.assertFalse(grad[27:].any())
+
+    def test_direct_contacts_without_wrist_rewards(self):
+        tri = object.__new__(TriLatentUpdates)
+        tri.teacher_foot_contact, tri.teacher_wrist_contact = True, False
+        tri.policy = SimpleNamespace(command=lambda x, _: x)
+        logits = torch.randn(6, 16, requires_grad=True)
+        tri.world = SimpleNamespace(joint_contact_modes=True, step_depth=lambda *a: self.a)
+        tri.world.contact_probabilities = lambda x: WorldModel.contact_probabilities(tri.world, x)
+        tri.step_carry_dynamics = lambda *a: (self.state, logits)
+        result = tri._direct_step(self.state, self.a, self.a, self.a, self.a, None, self.scene, None)
+        contacts, wrists = tri.world.contact_probabilities(logits)
+        torch.testing.assert_close(result[4], wrists)
+        torch.testing.assert_close(result[5], contacts[:, :2])
+        self.assertTrue(torch.autograd.grad(result[5].sum(), logits)[0].abs().sum() > 0)
+
+    def test_version_defaults(self):
+        resolve = load_entrypoint_functions("train", ("resolve_sugar_gait",), math=math)["resolve_sugar_gait"]
+        for joint, resume, prior, default in ((True, False, {}, True), (False, False, {}, False),
+                                               (True, True, {}, False), (True, True, {"sugar_gait": True}, True)):
+            args = SimpleNamespace(sugar_gait=None, wm_joint_contact_modes=joint, tri_variant="direct_body_p2",
+                                   contact_reward=.6, resume=resume)
+            resolve(args, prior)
+            self.assertEqual(args.sugar_gait, default)
+
+
+if __name__ == "__main__":
+    unittest.main()
diff --git a/tools/test_tri_latent.py b/tools/test_tri_latent.py
index 0c6b813..0bf0bd3 100644
--- a/tools/test_tri_latent.py
+++ b/tools/test_tri_latent.py
@@ -2939,26 +2939,26 @@ def check_alternating_reward_and_replay(device):
     assert cs.held_velocity[:, 0].tolist() == [5., 5.] and start["is_student"].tolist() == [False, True]
     assert hist["body"][:, :, 0].tolist() == [[3., 4., 5.], [4., 4., 5.]]
     print("OK: carry box axis and hold pose, place shaping, physical endpoints and replay command holds")
 
 
 def check_p2_reward_cap_and_floor_place(device):
     task = CarryStudentTask.__new__(CarryStudentTask)
     mdp = MDP.__new__(MDP)
-    mdp.cfg = RewardCfg(w_foot_pos=.5, w_box_ori=1.2, w_action_rate=-.05)
+    mdp.cfg = RewardCfg(w_foot_pos=.5, w_box_ori=1.2, w_action_rate=-.05, sugar_gait=True)
     mdp.feet = [0, 1]
     scene = torch.zeros(4, 10, device=device)
     scene[:3, :4] = scene.new_tensor([1., .15, .15, .15])
     mdp.motion = SimpleNamespace(object_state=True, scene=lambda frames: scene[frames])
     task.mdp = mdp
     frames = torch.arange(4, device=device)
     cap = task.track_cap(frames)
     torch.testing.assert_close(cap, mdp.step_reward_limit(frames))
-    torch.testing.assert_close(cap, MAX_STEP_REWARD + (.5 + 3.7 * scene[:, 0]) * CONTROL_DT)
+    torch.testing.assert_close(cap, scene.new_tensor([.174, .174, .174, .110]))
 
     root = scene.new_tensor([0., 0., .8]).expand(4, -1)
     box = scene.new_tensor([[0., 0., .18], [0., 0., .18], [0., 0., .20], [0., 0., .18]])
     velocity = torch.zeros_like(root)
     box_velocity = velocity.clone()
     box_velocity[1, 2] = -.16
     rotation = torch.eye(3, device=device).expand(4, -1, -1)
     state = (root, rotation, velocity, velocity, velocity, velocity, box, rotation, box_velocity, velocity)
@@ -3082,16 +3082,19 @@ def check_p0_contact_and_reward(device):
     mdp.term_bodies = frames
     mdp.kin = SimpleNamespace(forward=lambda *_: (bp, bR, bv, bv))
     mdp.motion = SimpleNamespace(object_state=True, root_p=plane, root_R=rotation, body_p=target, body_R=bR,
         body_v=bv, body_w=bv, box_pos=plane, box_rot=rotation, ref_foot_offset=target[..., 2] - .035, scene=lambda f: scene[f],
         box_state=lambda f: (plane[f], rotation[f], plane[f], plane[f]))
     q = torch.zeros(2, 29, device=device)
     mdp.soft_lo, mdp.soft_hi = q[0] - 1, q[0] + 1
     state = plane, rotation, plane, plane, q, q, plane, rotation, plane, plane
+    mdp.cfg = replace(cfg, sugar_gait=True)
+    torch.testing.assert_close(mdp.step_reward_limit(frames), plane.new_tensor([.110, .174]))
+    mdp.cfg = cfg  # P0 keeps the calibrated foot target on both frames.
     torch.testing.assert_close(mdp.step_reward_limit(frames), plane.new_tensor([.110, .184]))
     upgraded, calibrated = mdp.reward(state, frames, q, q, terms=True)
     corrected = plane.new_tensor([0., .0473**2 / 2])
     torch.testing.assert_close(calibrated["e_body_pos"], corrected)
     torch.testing.assert_close(calibrated["e_key_body_pos"], plane.new_full((2,), .055**2))
     term = mdp.termination(state, frames, terms=calibrated)
     assert term.all() and torch.equal(term, mdp.termination(state, frames))
     offset = mdp.motion.ref_foot_offset
diff --git a/tools/test_zero_stand.py b/tools/test_zero_stand.py
new file mode 100644
index 0000000..492c3c8
--- /dev/null
+++ b/tools/test_zero_stand.py
@@ -0,0 +1,183 @@
+"""ABCD acceptance, zero-command augmentation and differentiable reward regression tests."""
+import unittest
+from types import SimpleNamespace as NS
+
+import numpy as np
+import torch
+
+from g1_stand import measure, first_run
+from blinkmimic.carry_task import CarryStudentTask, UnifiedFiveTaskStats, stop_stability
+from blinkmimic.cmd_gen import CommandLib, CommandMode, CommandState
+from blinkmimic.online_cmd import OnlineCommands, stop_target
+from blinkmimic.tri_training import static_dwell_mask
+
+
+class Windows(unittest.TestCase):
+    def test_confirmation_and_deadlines(self):
+        self.assertIsNone(first_run(np.ones(14, bool)))
+        self.assertEqual(first_run(np.ones(15, bool)), 0)
+        for kind, last in zip("ABCD", (26, 26, 60, 75)):
+            a = np.zeros((181, 5))
+            a[:last, 3] = .06
+            result = measure(kind, a)
+            self.assertTrue(result["passed"], result)
+            self.assertEqual(result["stop_step"], last)
+            self.assertEqual(result["confirm_step"], last + 14)
+            a[last, 4] = .06
+            self.assertIn("unsettled", measure(kind, a)["failures"])
+
+    def test_drift_is_peak_and_yaw_is_continuous(self):
+        a = np.zeros((300, 5))
+        a[:, 2] = np.pi - .01
+        a[80:, 2] = -np.pi + .01
+        self.assertTrue(measure("A", a)["passed"])
+        a[81, 0] = .024
+        a[82, 2] = -np.pi + .04
+        self.assertTrue(measure("A", a)["passed"])
+        self.assertEqual(measure("B", a)["failures"], ["drift_xy", "drift_yaw"])
+        a[10, 1] = .055
+        self.assertIn("brake_exceeded", measure("A", a)["failures"])
+        a[15, 3] = np.nan
+        self.assertIn("nonfinite", measure("A", a)["failures"])
+
+    def test_slow_drift_and_short_windows(self):
+        a = np.zeros((181, 5))
+        a[:, 3] = .03
+        self.assertIn("unsettled", measure("C", a)["failures"])
+        a[75:, 3] = 0.
+        self.assertIn("incomplete", measure("D", a[:150])["failures"])
+        self.assertTrue(measure("D", a)["passed"])
+        a[-100:, 3] = .016
+        self.assertIn("rms_failed", measure("D", a)["failures"])
+        a[:, 3] = .01
+        a[:, 0] = np.arange(len(a)) * .0002
+        self.assertEqual(measure("D", a)["failures"], ["drift_xy"])
+        self.assertIn("unsafe", measure("C", a, safe=False)["failures"])
+
+
+def motion_fixture(device):
+    n = 300
+    f = torch.arange(n, device=device)
+    p = torch.zeros(n, 3, device=device)
+    p[:, 2] = .778
+    v = torch.zeros_like(p)
+    v[:150, 0] = .30
+    m = NS(names=["05_zero_stand/C_04"], clip_id=f * 0, clip_start=f[:1], clip_end=f[-1:],
+           clip_len=f[-1:] + 1, num_frames=n, clip_stage=f[:1] + 4, is_recovery_stage=f[:1].bool(),
+           root_p=p, root_R=torch.eye(3, device=device).expand(n, -1, -1), root_v=v, root_w=p * 0,
+           scenes=torch.ones(1, 10, device=device))
+    m.commands = CommandLib(m, f * 0 + int(CommandMode.CARRY_MOVE), cmd_dim=10)
+    return m
+
+
+class Integration(unittest.TestCase):
+    def test_extension_only_changes_tracking(self):
+        m = motion_fixture("cpu")
+        m.recovery_complete = torch.tensor([False])
+        m.stage_names = ("01", "02", "03", "04", "05_zero_stand")
+        m.scenes[:, 1:4] = .1
+        m.box_pos, m.box_rot = m.root_p.clone(), m.root_R
+        task = NS(mdp=NS(motion=m), recovery_clips=m.is_recovery_stage, stages=m.clip_stage,
+                  upright=CarryStudentTask.upright, box_bottom=CarryStudentTask.box_bottom)
+        stats = UnifiedFiveTaskStats(task, torch.tensor([0, 0]))
+        xyz = torch.zeros(2, 3)
+        p = m.root_p[:2].clone()
+        R = m.root_R[:2]
+        box = p.clone()
+        state = (p, R, xyz, xyz, xyz, xyz, box, R, xyz, xyz)
+        stats.begin(state)
+        self.assertEqual(stats.stand_length, 330)
+        for t in range(330):
+            frame = torch.full((2,), min(t, 298))
+            cmd = m.commands.sample_cmd(frame, train=False)
+            contacts = torch.full((2, 4), t < 299)
+            if t == 299:
+                box[1, 2] = 0.
+            stats.add(state, contacts, cmd, frame)
+        result = stats.summary(torch.zeros(2, dtype=torch.bool))
+        for key in ("S2", "P", "T_A"):
+            self.assertEqual(result["per_world"][key], [True, True])
+        self.assertEqual(result["per_world"]["post_acquire_steps"], [297, 297])
+        self.assertEqual(result["per_world"]["Y"], [True, False])
+        self.assertEqual(result["stand_by_kind"]["D"]["failures"], {"unsafe": 1})
+
+
+class Training(unittest.TestCase):
+    def test_quiet_overrides_hold_and_replay(self):
+        m = motion_fixture("cpu")
+        state = CommandState.from_replay(torch.tensor([149]), torch.ones(1, 10), torch.tensor([[8, 1, 1, 13]]))
+        for f in range(150, 165):
+            cmd = m.commands.sample_cmd(torch.tensor([f]), state)
+            self.assertFalse(cmd[:, :3].any())
+            self.assertEqual(state.hold_left.item(), 0)
+            if f == 150:
+                first = cmd
+            torch.testing.assert_close(cmd, first, atol=0., rtol=0.)
+            self.assertAlmostEqual(cmd[0, 7].item(), .778, places=5)
+        self.assertFalse(m.commands.sample_cmd(torch.tensor([150]), train=False, eval_hold=True)[:, :3].any())
+        frame = torch.tensor([224, 225, 240, 254])
+        s = torch.zeros(4, 84)
+        s[2, 7], s[3, 12] = .04, .08
+        self.assertEqual(static_dwell_mask(m, frame, s, cmd.expand(4, -1)).tolist(), [False, True, False, False])
+
+    def test_height_distribution_and_hold_budget(self):
+        torch.manual_seed(8)
+        n = 4096
+        f = torch.zeros(n, dtype=torch.long)
+        p = torch.zeros(n, 3)
+        p[:, 2] = .778
+        scene = torch.ones(n, 10)
+        contacts = torch.zeros(n, 4, dtype=torch.bool)
+        state = (p,) * 7 + (torch.eye(3).expand(n, 3, 3),)
+        _, target = stop_target(state, scene, contacts, f)
+        self.assertTrue(((.70 <= target[:, 0]) & (target[:, 0] <= .785)).all())
+        self.assertAlmostEqual((target[:, 0] == .778).float().mean().item(), .50, delta=.03)
+        motion = NS(clip_end=f + 499, clip_stage=f, clip_id=f, scene=lambda _: scene)
+        env = NS(f=f, motion=motion, ep_step=f, max_episode_steps=500, state=lambda: state)
+        args = NS(online_zero_cmd_prob=1., online_zero_hold_steps=180, causal_ramp_aug_prob=0.)
+        live = OnlineCommands(env, None, args)
+        live.command(env, torch.zeros(n, 10), ~f.bool(), None, contacts)
+        self.assertTrue(((live.trigger >= 249) & (live.trigger <= 320)).all())
+
+    def test_gradients(self):
+        for load in (False, True):
+            speed = torch.tensor([0., .002, .02, .079, .08, .09, .099, .10, .11, .25, .5], requires_grad=True)
+            zero = torch.zeros_like(speed)
+            value = stop_stability(speed.square(), zero, zero[:, None], zero, zero + 1, zero.bool() | load)
+            grad, = torch.autograd.grad(value.sum(), speed)
+            self.assertTrue((value <= 0.).all() and (value.diff() < 0).all())
+            self.assertTrue(torch.isfinite(grad).all() and (grad[1:] < 0.).all())
+            self.assertEqual(grad[0].item(), 0.)
+            if not load:
+                empty = value
+            else:
+                self.assertGreater(value[-1], empty[-1])
+                self.assertLess(value[2], empty[2])
+
+    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
+    def test_graph(self):
+        m = motion_fixture("cuda")
+        f = torch.full((8,), 150, device="cuda")
+        state = m.commands.new_state(len(f))
+        speed = torch.full((8,), .01, device="cuda", requires_grad=True)
+        def step():
+            cmd = m.commands.sample_cmd(f, state)
+            zero = torch.zeros_like(speed)
+            value = stop_stability(speed.square(), zero, zero[:, None], zero, zero + 1, f > 0)
+            return cmd, torch.autograd.grad(value.sum(), speed)[0]
+        stream = torch.cuda.Stream()
+        stream.wait_stream(torch.cuda.current_stream())
+        with torch.cuda.stream(stream):
+            for _ in range(3):
+                step()
+        torch.cuda.current_stream().wait_stream(stream)
+        graph = torch.cuda.CUDAGraph()
+        with torch.cuda.graph(graph):
+            cmd, grad = step()
+        graph.replay()
+        self.assertFalse(cmd[:, :3].any())
+        self.assertTrue((grad < 0.).all())
+
+
+if __name__ == "__main__":
+    unittest.main()
```
