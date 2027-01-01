# G1 搬箱 Sim2Sim

在仓库根目录运行。默认使用 `deploy/models/g1_student_v4_9450.onnx`、`table_carry` 和 `hardware_500hz`。运行时只需仓库的 G1 XML、网格、NumPy、MuJoCo、PyYAML 和 ONNX Runtime。DDS 只定义接口，当前版本仅用于仿真。

## 单终端

```bash
bash deploy/deploy.sh sim --transport inproc --input-type keyboard
```

初始为悬吊柔顺状态。按 `]`，等 2 秒后按 Enter 启动策略，确认 HUD 显示 `POLICY_ACTIVE`，再按 `9`。双脚触地或下降完成后，吊架逐渐松绳。等 HUD 显示 `SLACK` 再尝试移动。可加 `--auto-engage` 在锁姿结束后自动启动策略。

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

HUD 的 `alpha_d` 表示深度门控值，首次推理前显示 `--`。`pose=[z,pitch,dz]` 显示当前姿态指令，单位依次为 m、rad、m。`W=1/0` 表示左腕接触箱子、右腕未接触。开启 `--safety-harness` 后，松绳时若倾角超过 50°，吊带使用 0.62 m 的竖直保护高度，并施加轻度回正力矩和角阻尼。正常站立验证默认关闭吊带。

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

Auto 使用可见箱心和放置桌上预期箱心的高度与水平距离，遮挡时保留末次测量。接近起箱与下放阶段带距离门控（`box_range <= 0.85 m` 才下蹲起箱，`place_table_range <= 0.90 m` 才下蹲放箱；接近阶段距箱心 `<= 0.38 m` 时自动截断正向速度 `approach_stop_range_m = 0.38`）；默认场景箱体为 `20×20×20 cm`（`box.half_size: [0.10, 0.10, 0.10]`，`2.0 kg`），可通过 `deploy/configs/g1_box_carry_sim2sim.yaml` 调整。模式 2 双腕连续接触 2 个策略周期后先停步并保持 `APPROACH_LIFT` 完成 1.2 秒（60 周期）起箱回正，再切入模式 3；模式 4 在有过接触且处于下蹲门控内双腕连续脱离 4 个周期后保持 `LOWER_PLACE` 完成 1.2 秒起身回正，再切回模式 1。姿态用 1.2 秒五次曲线过渡。速度由操作者给定。用 `1` + `X` 检查空载站立，确认已提箱后用 `3` + `X` 检查负载站立。

## 无界面验证

```bash
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo empty_stand
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo empty_stand --physics-mode train_parity_200hz
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo full_cycle
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo estop
```

最后一行是 JSON。`empty_stand` 默认停放箱桌，完全松绳后记录 10 秒。`full_cycle` 依次发出接近、持箱零速和下放指令，检查状态切换及接触响应。每阶段的 `wrist_contacts` 是左右腕各自接触的物理步数，`both_wrists_steps` 是同时接触步数。用 `box_pos` 核对搬运结果。用 `box_z_max` 查看每阶段箱心的最高位置。零速站立也有水平漂移，见 `xy_delta`。`estop_latency_ms` 从脚本发键计至首次应用制动指令，以仿真时间计，不含终端或网络延迟。

### 默认 full_cycle 实测

Joint16 v4 检查点 `ckpt_009450.pt`，`hardware_500hz`，`table_carry`（默认 `20×20×20 cm` / `2.0 kg` 箱体，初始箱心 `z = 0.530 m`），使用骨盆系陀螺仪、Orbbec Gemini 335（35° 下倾，`depth_crop_pad = 0`）深度视角与 `approach_stop_range_m = 0.38` 自动停步门控。脚本运行完毕，零摔倒、零非有限值、`fault = null`、`estop_latency_ms = 0.0`。接近阶段完成双手抓箱并净抬升 **+0.271 m**（最高 `0.801 m`，双腕同时接触 901 步）且自动过渡进入模式 3；持箱零速阶段双腕稳定夹持 **`1463/1500` 步（97.5%）**（最高 `0.820 m`，最大倾角 `0.1514 rad` / 8.7°）；下放阶段全程 **`1750/1750` 步（100%）** 受控下降至 `0.702 m`。

| 阶段 | 骨盆高度 最低 / 最高 / 均值 (m) | 最大倾角 (rad) | 左 / 右腕接触步数 | 双腕同时接触步数 | 阶段末箱心 x, y, z (m) |
|---|---|---:|---:|---:|---|
| hover | 0.879441 / 0.881390 / 0.880335 | 0.008898 | 0 / 0 | 0 | 0.700000, -5.93e-16, 0.529928 |
| lock | 0.877705 / 0.881170 / 0.879913 | 0.047837 | 0 / 0 | 0 | 0.700000, 2.75e-08, 0.529928 |
| activate | 0.879589 / 0.880572 / 0.880059 | 0.029194 | 0 / 0 | 0 | 0.700000, 3.62e-08, 0.529928 |
| release | 0.776462 / 0.880309 / 0.817399 | 0.021629 | 0 / 0 | 0 | 0.700000, 6.75e-08, 0.529928 |
| empty_stand | 0.771751 / 0.776441 / 0.773605 | 0.010212 | 0 / 0 | 0 | 0.700000, 8.49e-08, 0.529928 |
| approach_lift | 0.741806 / 0.789711 / 0.771720 | 0.768558 | 901 / 923 | 901 | 0.607681, -0.039163, 0.765498 |
| carry_move | 0.777539 / 0.789204 / 0.786874 | 0.151417 | 1464 / 1465 | 1463 | 0.584264, -0.038529, 0.803731 |
| lower_place | 0.784656 / 0.789710 / 0.788969 | 0.219331 | 1750 / 1750 | 1750 | 0.604940, -0.001188, 0.701873 |
| estop | 0.770484 / 0.784630 / 0.779795 | 0.438163 | 18 / 11 | 9 | 0.634318, 0.004068, 0.534243 |

> `empty_stand`（10 s）单独测试零摔倒、零非有限值、`fault = null`，放绳触地平稳（`settle_time_s = 0.20 s`, `brake_m = 0.0127 m`, `brake_deg = 0.14°`, `tilt_max_rad = 0.0472`, `drift_deg = 1.60°`, `rms_mps = 0.00035 m/s`, `locked_seconds = 9.70 s`, `drift_m = 0.0264 m`）。

## 导出与复验

仅对可信的本仓库检查点运行导出和测试。它们会加载 PyTorch 训练代码。

```bash
PYTHONPATH=src .venv/bin/python -m deploy.export.export_student_onnx \
  --ckpt logs/v4_student_s1/ckpt_009450.pt \
  --out deploy/models/g1_student_v4_9450.onnx
bash -n deploy/deploy.sh
.venv/bin/python -m unittest deploy.tests.test_deploy_sim2sim -v
```

默认取 `pi`。检查点含 `best_deploy_policy.weights` 时可选 `--use-best-deploy`。导出器检查两路 FP32 输出在 64 组输入上的最大绝对误差。历史输入为未缩放的 10 帧本体观测，上一动作保存裁剪后的策略输出。Gemini 335 深度相机将 27×48 原始深度图直接双线性缩放至 18×32（`depth_crop_pad = 0`）。

## 排障

- 无图形显示时使用 `--headless`。终端没有激活时先确认焦点、TTY 和 `--input-type`。终端输入已过滤 `ESC` / CSI（方向键、`Delete` 等）和 SS3（`F1~F4`、`Home` / `End`）转义序列，避免误触 `[` 软阻尼或 `O` 急停；裸 `ESC` 超时 50 ms 后恢复普通按键识别。
- 连接失败时核对两边的地址、端口和启动顺序。Unix 地址被占用时可换一个路径。沙箱禁用套接字时使用 `--transport inproc`，测试会跳过受限的绑定子项。
- 控制器从首条 LowState 开始计时。默认状态超时为 60 ms，首帧和后续深度超时均为 250 ms。TCP/Unix 发送端对非阻塞部分写入（partial write）使用内部发送缓冲续传并在拥塞时整帧跳过周期性 `LowState`/`LowCmd`（优先保留带深度帧与离散控制键），不会因瞬时抖动断开连接。离散控制键最多等待 15 ms 完成刷新。
- 收不到有效 LowCmd 超过 60 ms，仿真器切到纯阻尼。检查控制器是否退出、CPU 是否过载。控制器遇到姿态、骨盆高度、非有限值或持续过载扭矩（连续 5 个策略周期超过 `1.25 × EFFORT`）也会切入阻尼；单帧轻度超限仅计入告警。按 `0` 复位时控制器先切回柔顺 `PASSIVE`，等待仿真端确认新状态已处于 `HOISTED` 后再锁定默认姿态。确认原因后用 `8` 和 `]` 恢复，或按 `0` 重置。
- 急停记录位于 `deploy/blackbox/g1-*.jsonl`，最多保留最近 500 帧。Ctrl+C 和 SIGTERM 在运行循环内也会请求急停。模型电机参数不匹配时请核对导出所用训练版本。
