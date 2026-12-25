# G1 搬箱 Sim2Sim

在仓库根目录运行。默认使用 `deploy/models/g1_student_8500_v3.onnx`、`table_carry` 和 `hardware_500hz`。运行时只需仓库的 G1 XML、网格、NumPy、MuJoCo、PyYAML 和 ONNX Runtime。DDS 只定义接口，当前版本仅用于仿真。

## 单终端

```bash
bash deploy/deploy.sh sim --transport inproc --input-type keyboard
```

初始为悬吊柔顺状态。按 `]`，等 2 秒后按 Enter 启动策略，确认 HUD 显示 `POLICY_ACTIVE`，再按 `9`。双脚触地或下降完成后，吊架逐渐松绳。在仿真窗口确认吊带松弛后再尝试移动。可加 `--auto-engage` 在锁姿结束后自动启动策略。

## 双终端

先启动仿真器，看到等待连接的提示后再启动控制器。以下每组的两行分别在两个终端执行。

**本机 TCP**

```bash
.venv/bin/python -m deploy.sim.run_sim_loop --transport tcp --endpoint tcp://127.0.0.1:8765
bash deploy/deploy.sh sim --transport tcp --endpoint tcp://127.0.0.1:8765 --input-type keyboard
```

**Unix 域套接字**

```bash
.venv/bin/python -m deploy.sim.run_sim_loop --transport unix --endpoint "unix://$PWD/deploy/g1.sock"
bash deploy/deploy.sh sim --transport unix --endpoint "unix://$PWD/deploy/g1.sock"
```

仿真端可选 `--headless`、`--scene table_carry|floor_box|empty`、`--physics-mode hardware_500hz|train_parity_200hz` 和 `--safety-harness`。在控制端用 `--onnx PATH` 指定模型，`--log-dir deploy/blackbox` 指定记录目录。两端用同一份 `--config deploy/configs/g1_box_carry_sim2sim.yaml`。进程内模式可同时传入两端的选项。

物理步长为 2 ms 显式力矩 PD 或 5 ms 隐式位置 PD。策略和深度均为 50 Hz。双终端按墙钟调度，键盘 100 Hz、独立命令心跳 500 Hz、HUD 10 Hz。实际频率受 CPU、渲染和系统调度影响。进程内模式每个物理步交换一次状态和指令，脚本按仿真时间计时。双终端使用小端长度前缀和固定字段的二进制消息，只连接受信任的本机进程。

`LowState.gyro` 表示骨盆坐标系角速度，单位 rad/s，对应 MuJoCo 自由关节的 `qvel[3:6]` 和 SDK2 的 `imu_state.gyroscope`。直接写入观测的 `[58:61]`。训练端先将角速度转换到世界系，再由 `MDP.obs()` 转回骨盆系。投影重力 `[61:64]` 仍取 `-R[2, :]`，四元数顺序为 wxyz。

HUD 的 `alpha_d` 表示深度门控值，首次推理前显示 `--`。`pose=[z,pitch,dz]` 显示当前姿态指令，单位依次为 m、rad、m。`load` 显示腕部估计和起箱确认后的持箱状态。开启 `--safety-harness` 后，松绳时若倾角超过 50°，吊带使用 0.62 m 的竖直保护高度，并施加轻度回正力矩和角阻尼。正常站立验证默认关闭吊带。

## 键盘

终端和查看器都可收键，字母不区分大小写。非 TTY 输入自动忽略。可用 `--input-type none` 关闭键盘。

| 按键 | 功能 |
|---|---|
| O | 最高优先级急停，纯阻尼 0.3 秒，保存黑匣子并退出 |
| [ / ] | 软阻尼停止 / 锁定默认姿态，软停后可重新锁姿 |
| Enter | 锁姿完成后启动策略，运行中切换 Auto 和 Manual |
| 9 / 8 | 下放并松绳 / 以当前位置和朝向重新起吊 |
| 0 / B | 完整复位并重新锁姿 / 在机器人前方重置场景物体 |
| W / S、A / D、Q / E | 调整前后、横移、偏航速度目标，松键后保留目标 |
| X 或空格 | 速度目标归零，按加速度限制减速 |
| 1 / 2 / 3 / 4 | 自由移动 / 接近提箱 / 持箱移动 / 下放 |
| R / F、T / G、Y / H | Manual 下调整高度 ±0.03 m、俯仰 ±0.08 rad、相对高度 ±0.02 m |
| P | 向躯干施加随机水平方向的单步冲量 |

### V3 感知与模式许可

默认配置中 `planner.perception_onnx` 和 `planner.calibration` 均为空。Auto 拒绝模式 2、3、4，速度请求清零，仍可遥控行走。Manual 的模式和姿态由操作者显式指定。控制端只接收时间、复位序号、29 维关节位置、速度和力矩、四元数、陀螺仪与带时间戳的深度图。状态帧类型为 `V`，深度为 `I`，两端需同步升级。仿真器独立记录真实接触、位置和请求力矩。

在仿真中使用经过验证的配对模型时，`--onnx` 指向策略，`planner.perception_onnx` 指向感知图，`planner.calibration` 指向本机 JSON。文件需包含感知图的 `sha256`、双腕残差阈值 `residual_nm` 和由标定给出的腕距上下界 `wrist_distance_m`（米，两个数）。感知图内嵌策略摘要。缺任一路则关闭自动搬箱，显式配置错误或摘要不一致则拒绝加载。不要使用测试夹具作标定。

感知头使用同一幅 18×32 图像，预测箱体、目标台面与置信度。规划器将高置信几何与相机射线还原的近水平面交叉验证。只有 VALID 且进入距离门限（起箱 0.85 m，放箱 0.90 m）才允许开始下蹲。STALE 最多冻结 8 个周期，过期回到 UNKNOWN。深度超时 250 ms 切入阻尼。机器人自身 FK 提供站高、腕距和双腕高度，逆动力学偏置用于估计负载。双腕连续 2 帧承载后回正，箱底与腕高均上升 5 cm 并完成 60 帧举升后进入搬运。连续 3 帧失载回退，放置时需稳定支撑和双腕连续 4 帧卸载。该接口未接入实机驱动。

## 无界面验证

```bash
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo empty_stand
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo empty_stand --physics-mode train_parity_200hz
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo full_cycle
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo estop
```

最后一行是 JSON。`empty_stand` 默认停放箱桌，完全松绳后记录 10 秒。`full_cycle` 依次发出接近、持箱零速和下放指令，默认未标定时检查自动请求被拒绝，阶段名只代表脚本输入。每阶段的 `wrist_contacts` 是左右腕各自接触的物理步数，`both_wrists_steps` 是同时接触步数。用 `box_pos` 核对搬运结果。用 `box_z_max` 查看每阶段箱心的最高位置。零速站立也有水平漂移，见 `xy_delta`。`estop_latency_ms` 从脚本发键计至首次应用制动指令，以仿真时间计，不含终端或网络延迟。

### 历史 full_cycle 实测（旧仿真真值规划器）

以下记录仅供旧版对照。当前默认配置关闭自动搬箱。

检查点 8500，`hardware_500hz`，`table_carry`（默认 `20×20×20 cm` / `2.0 kg` 箱体，初始箱心 `z = 0.530 m`），使用骨盆系陀螺仪。脚本运行完毕，零摔倒、零非有限值、`fault = null`。修复距离门控与起箱 1.2 秒保持时序后，接近阶段完成双手抓箱并净抬升 **+0.291 m**（最高 `0.821 m`，双腕同时接触 1005 步）且自动过渡进入模式 3；持箱零速阶段全程 **1500/1500 步（100%）** 双腕稳定夹持于 `z = 0.803 m`，最大倾角仅 `0.078 rad`（4.5°）；下放阶段受控下降至 `0.769 m`。

| 阶段 | 骨盆高度 最低 / 最高 / 均值 (m) | 最大倾角 (rad) | 左 / 右腕接触步数 | 双腕同时接触步数 | 阶段末箱心 x, y, z (m) |
|---|---|---:|---:|---:|---|
| hover | 0.879454 / 0.881390 / 0.880324 | 0.007999 | 0 / 0 | 0 | 0.700000, 4.08e-14, 0.529928 |
| lock | 0.877387 / 0.882378 / 0.879881 | 0.047508 | 0 / 0 | 0 | 0.700000, -2.80e-08, 0.529928 |
| activate | 0.879551 / 0.880882 / 0.880183 | 0.048507 | 0 / 0 | 0 | 0.700000, -3.68e-08, 0.529928 |
| release | 0.784682 / 0.880578 / 0.824163 | 0.050147 | 0 / 0 | 0 | 0.700000, -6.69e-08, 0.529928 |
| empty_stand | 0.780520 / 0.786683 / 0.783116 | 0.046432 | 0 / 0 | 0 | 0.700000, -8.46e-08, 0.529928 |
| approach_lift | 0.720380 / 0.788562 / 0.766207 | 0.799436 | 1010 / 1189 | 1005 | 0.529124, -0.024842, 0.806011 |
| carry_move | 0.785812 / 0.786879 / 0.786475 | 0.077795 | 1500 / 1500 | 1500 | 0.482581, -0.008770, 0.803000 |
| lower_place | 0.774067 / 0.787422 / 0.785438 | 0.115206 | 1722 / 1723 | 1719 | 0.554097, 0.050925, 0.769179 |
| estop | 0.768457 / 0.784692 / 0.779307 | 0.463108 | 9 / 13 | 8 | 0.603219, 0.074439, 0.536090 |

## 导出与复验

仅对可信的本仓库检查点运行导出和测试。它们会加载 PyTorch 训练代码。

```bash
.venv/bin/python -m deploy.export.export_student_onnx \
  --ckpt logs/alternating_p2_deploy_v2_r3_s0/ckpt_008500.pt \
  --out results/verified_8500_v3.onnx --compare-legacy
bash -n deploy/deploy.sh
.venv/bin/python -m unittest deploy.tests.test_deploy_sim2sim -v
```

默认取 `pi`。当前默认图使用原 8500 权重，未通过 V3 双频长驻留验收。两输出图 `g1_student_8500.onnx` 仅用于离线对比，运行时拒绝加载。导出器用 64 组输入检查 `actions`、`latent_z_b`、截幅前的 `raw_finite` 和 `raw_max_abs`。`--compare-legacy` 仅用于 8500 发布权重。历史输入为未缩放的 10 帧本体观测，相机先将 27×48 平面深度裁去四边各 2 像素，再缩放至 18×32。

原始动作或潜变量非有限、原始动作绝对值超过 20，或同一关节请求力矩连续 5 个策略周期超过额定值的 1.25 倍时进入阻尼。只有动作通过校验并发出后才更新动作历史。故障日志包含会话、序号、传感器时间、请求力矩峰值、饱和占比和连续超限计数。低层状态的线协议已加入递增序号，两端须同步更新。同一会话的过期帧不会刷新看门狗。重生箱体或复位会切换会话。

仿真默认使用可与机器人和箱体碰撞的薄桌板，旧配置对照可在 YAML 设置 `solid_tables: false`。事故复现及对照评测均为仿真测试。未完成感知标定时禁止自动盲蹲。

### V3 配对导出

使用包含 14 维感知头的同一学生检查点，导出到新路径。策略有四个输入和四个输出，感知图单独输出 `geometry[1,14]`。通过父组隔离验证及双频驻留的 V3 检查点可加 `--use-best-deploy` 导出同一轮的策略和感知头。缺少配套快照时导出失败。

```bash
export PYTHONPATH=src:.
.venv/bin/python -m deploy.export.export_student_onnx --ckpt "$STUDENT" \
  --out results/student.onnx --perception-out results/geometry.onnx
.venv/bin/python tools/audit_v3_deploy.py results/student.onnx results/geometry.onnx
```

## 排障

- 无图形显示时使用 `--headless`。终端没有激活时先确认焦点、TTY 和 `--input-type`。终端输入已过滤 `ESC` / CSI（方向键、`Delete` 等）和 SS3（`F1~F4`、`Home` / `End`）转义序列，避免误触 `[` 软阻尼或 `O` 急停；裸 `ESC` 超时 50 ms 后恢复普通按键识别。
- 连接失败时核对两边的地址、端口和启动顺序。Unix 地址被占用时可换一个路径。沙箱禁用套接字时使用 `--transport inproc`，测试会跳过受限的绑定子项。
- 控制器从首条 LowState 开始计时。默认状态超时为 60 ms，首帧和后续深度超时均为 250 ms。TCP/Unix 发送端对非阻塞部分写入（partial write）使用内部发送缓冲续传并在拥塞时整帧跳过周期性 `LowState`/`LowCmd`（优先保留带深度帧与离散控制键），不会因瞬时抖动断开连接。离散控制键最多等待 15 ms 完成刷新。
- 收不到有效 LowCmd 超过 60 ms，仿真器切到纯阻尼。检查控制器是否退出、CPU 是否过载。控制器遇到姿态、骨盆高度、非有限值或持续过载扭矩（连续 5 个策略周期超过 `1.25 × EFFORT`）也会切入阻尼；单帧轻度超限仅计入告警。按 `0` 复位时控制器先切回柔顺 `PASSIVE`，等待仿真端确认新状态已处于 `HOISTED` 后再锁定默认姿态。确认原因后用 `8` 和 `]` 恢复，或按 `0` 重置。
- 急停记录位于 `deploy/blackbox/g1-*.jsonl`，最多保留最近 500 帧。Ctrl+C 和 SIGTERM 在运行循环内也会请求急停。模型电机参数不匹配时请核对导出所用训练版本。
