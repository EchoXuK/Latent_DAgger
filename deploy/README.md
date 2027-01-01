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

仿真端可选 `--headless`、`--scene table_carry|floor_box|empty|multi_box|box_34_30_29|long_table`、`--box-preset default|small|wide|tall|large|box34_w30|box34_w34|box34_w29`、`--table-preset default|low|mid_low|mid_high|high`、`--physics-mode hardware_500hz|train_parity_200hz`、`--viewer control|native` 和 `--safety-harness`。在控制端用 `--onnx PATH` 指定模型，`--log-dir deploy/blackbox` 指定记录目录。两端用同一份 `--config deploy/configs/g1_box_carry_sim2sim.yaml`。进程内模式可同时传入两端的选项。

- **多桌多箱同场（`--scene multi_box`）**：按训练集域随机化范围（箱体 `15–35 cm / 0.8–4.5 kg`，桌面高 `0.105–0.702 m` + 地面）在同场布置 6 张不同高度桌子（`0.24 / 0.33 / 0.43 / 0.46(空桌) / 0.54 / 0.62 m`）与 6 个不同尺寸箱子（`default 20×20×20 cm`、`small 16×16×16 cm`、`wide 20×30×20 cm`、`tall 20×24×30 cm`、`large 26×28×24 cm` 及地面箱）。
- **`34×30×29 cm` 三朝向同场（`--scene box_34_30_29`）**：同场布置 10 个 `34×30×29 cm`（`1.5 kg`）箱子覆盖 3 种夹持朝向（`box34_w30`: 宽 30/高 29 橙、`box34_w34`: 宽 34/高 29 橘红、`box34_w29`: 宽 29/高 34 黄棕），分布在 `0.33 / 0.43 / 0.54 / 0.62 m` 单柱桌、1 张 `0.50 m` 空置放桌、1 张 **高 `0.75 m` 四角四腿长条桌（`0.70×1.80 m`）** 与 3 个地面工位：
  ```bash
  bash deploy/deploy.sh sim --transport inproc --scene box_34_30_29 --input-type keyboard
  ```
- **`0.75 m` 四角四腿长条桌专场（`--scene long_table`）**：机器人正前方直接放置一张高 `0.75 m`、`0.70×1.80 m` 四角四腿长条桌（前沿距原点 `0.56 m`），桌沿并排摆放 3 个不同朝向的 `34×30×29 cm` 箱子（缩进约 `2 cm`）：
  ```bash
  bash deploy/deploy.sh sim --transport inproc --scene long_table --input-type keyboard
  ```
- **单箱预设循环**：在 `table_carry` / `floor_box` / `empty` 下可用 `--box-preset`、`--table-preset` 指定（含 `box34_w30|box34_w34|box34_w29`），或在运行时按 `N` 循环箱子尺寸/质量、按 `M` 循环桌高（`0.22 / 0.32 / 0.43 / 0.52 / 0.62 m`）。

物理步长为 2 ms 显式力矩 PD 或 5 ms 隐式位置 PD。策略和深度均为 50 Hz。双终端按墙钟调度，键盘 100 Hz、独立命令心跳 500 Hz、HUD 10 Hz。实际频率受 CPU、渲染和系统调度影响。进程内模式每个物理步交换一次状态和指令，脚本按仿真时间计时。双终端使用小端长度前缀和固定字段的二进制消息，只连接受信任的本机进程。

`LowState.gyro` 表示骨盆坐标系角速度，单位 rad/s，对应 MuJoCo 自由关节的 `qvel[3:6]` 和 SDK2 的 `imu_state.gyroscope`。直接写入观测的 `[58:61]`。训练端先将角速度转换到世界系，再由 `MDP.obs()` 转回骨盆系。投影重力 `[61:64]` 仍取 `-R[2, :]`，四元数顺序为 wxyz。

配置中默认启用 `zero_lock: true`，在空载/负载零速指令且双脚稳定支撑时通过双足正运动学死推算提供死区内漂移补偿（不接触仿真世界根坐标 XY）。

HUD 的 `alpha_d` 表示深度门控值，首次推理前显示 `--`。`pose=[z,pitch,dz]` 显示当前姿态指令，单位依次为 m、rad、m。`W=1/0` 表示左腕接触箱子、右腕未接触，`H=0.25m` 为基于 `state.q` 正运动学（`HandFK`）计算的左右手掌内垫间距（真机可直接复用）。开启 `--safety-harness` 后，松绳时若倾角超过 50°，吊带使用 0.62 m 的竖直保护高度，并施加轻度回正力矩和角阻尼。正常站立验证默认关闭吊带。

## 键盘

默认控制窗口（`--viewer control`）使用 MuJoCo 渲染和 GLFW 键盘事件，机器人按键不会触发 MuJoCo 自带的显示快捷键。窗口和终端都可收键，字母不区分大小写。非 TTY 输入自动忽略。可用 `--input-type none` 关闭机器人键盘控制。

两个窗口默认从机器人左后上方以 42° 俯视，画面中心位于机器人前方 0.40 m。相机会平滑跟随移动和转向，保持水平，避免随步态上下抖动。可以在 `deploy/configs/g1_box_carry_sim2sim.yaml` 的 `viewer_camera` 中调整俯仰角、相对方位角、距离和前视距离。这些设置只影响显示，不改变策略使用的深度图。

控制窗口中，鼠标左键拖动旋转，右键拖动平移，按住 Shift 可切换拖动方向，滚轮缩放。手动调整后仍会跟随。`Backspace` 恢复当前机器人位置的默认跟随视角，`F1` 隐藏或显示状态和速度。需要 MuJoCo 原生菜单时，在仿真端加 `--viewer native`，此时原生窗口的按键只操作 MuJoCo，请在终端控制机器人。

| 按键 | 功能 |
|---|---|
| O | 最高优先级急停，纯阻尼 0.3 秒，保存黑匣子并退出 |
| [ / ] | 软阻尼停止 / 锁定默认姿态，软停后可重新锁姿 |
| Enter | 锁姿完成后启动策略，运行中仅在模式 1 或 3 切换 Auto 和 Manual |
| 9 / 8 | 下放并松绳 / 以当前位置和朝向重新起吊 |
| 0 / B | 完整复位并重新锁姿 / 在机器人前方重置场景物体（并清空旧地面箱记忆） |
| N / M | 单箱场景下循环切换箱子尺寸质量预设 / 循环切换桌面高度预设（同时清空箱子记忆） |
| W / S | 按住前进 / 后退，目标速度 ±0.22 m/s |
| A / D | 按住左移 / 右移，目标速度 ±0.25 m/s |
| Q / E | 按住左转 / 右转，目标角速度 ±0.50 rad/s |
| U / J | 增加 / 降低前后速度，每次 0.02 m/s，范围 0.02–0.80 m/s |
| I / K | 增加 / 降低横移速度，每次 0.05 m/s，范围 0.05–0.50 m/s |
| + 或 = / - | 增加 / 降低转向角速度，每次 0.10 rad/s，范围 0.10–1.00 rad/s |
| L | 恢复三项默认速度 |
| X 或空格 | 速度目标归零，按加速度限制减速 |
| 1 / 2 / 3 / 4 | 自由移动 / 接近提箱 / 持箱移动 / 下放 |
| R / F、T / G、Y / H | Manual 下在提箱和起身以外的阶段调整高度 ±0.03 m、俯仰 ±0.08 rad、相对高度 ±0.02 m |
| P | 向躯干施加随机水平方向的单步冲量 |

**按住移动，松开归零。** 按键长按和连发都不会叠加速度。比如同时按住 `W+Q` 前进左转，松开 `Q` 后继续直行，松开 `W` 后前进指令归零。同一轴的反向键同时按下会抵消，松开一个就恢复另一个方向。按 `X` 或空格停止、自动提箱或放箱停步后，先松开方向键再重新按下。可在 `deploy/configs/g1_box_carry_sim2sim.yaml` 的 `velocity.hold` 中依次调整前后、横移和转向速度。终端 `v` 显示策略收到的速度指令，机器人实际运动会有响应延迟和漂移。

**边走边调速。** 按住 `W` 时点按 `U`，前进指令从 0.22 增至 0.24 m/s。松开 `W` 后前进指令归零，再按时仍为 0.24 m/s。静止时调速也有效，不会触发移动。控制窗口左下角和终端 `hold` 显示三个速度设定。复位、重新锁姿时保留设定，按 `L` 或重启恢复默认值。步长和上限分别由 `velocity.adjust` 和 `velocity.limit` 控制。

控制窗口直接接收按下和松开事件，切走窗口会清除方向键。本机 X11 终端也可检测松键。无法使用本地 X11 时，普通终端依靠按键连发续期，约 140 ms 没收到该键就清零。长按首次连发前可能短暂停顿，多键控制建议使用控制窗口。

### 数字键与动作锁

等窗口显示 `POLICY_ACTIVE` 和 `SLACK` 再按数字键。默认 Auto 下，按 `2` 并用方向键接近箱子，接近至 `box_range <= 0.38 m`（`planner.approach_stop_range_m`）时自动截断正向速度防撞箱，提稳后自动进入 `3`。重新按住方向键搬运，到放置位置按 `4`，松手起身后自动回到 `1`。重复按当前模式不会重置动作。提前按键会被拒绝，窗口左上角和终端短暂显示 `LOCK`、按键和原因。被拒绝的请求不会排队。

| 当前阶段 | 允许的操作 | 锁定条件 |
|---|---|---|
| 1 空手 `FREE` | 站稳后按 `2` 开始接近 | 不能空手切入 `3` 或 `4` |
| 2 接近 `APPROACH` | 双腕都未接触箱子时按 `1` 取消 | 任一腕接触时禁止取消，不能跳过提箱；距箱心 `<= 0.38 m` 自动截断正向速度 |
| 2 提箱 `LIFTING` | 双腕连续接触 2 帧后停步提箱，提稳后进入 `3` | 至少提箱 1.2 秒，且双腕接触并站稳连续 30 帧 |
| 3 持箱 `CARRY` | 站稳且双腕稳定接触时按 `4` | 不允许切回 `1` 或重启 `2` |
| 4 就地停步 `STOPPING` | 按 `4` 自动停步，双腕仍稳定接触时按 `3` 可取消 | 双腕抓稳且站直连续 15 帧（0.30 秒）后开始下放 |
| 4 下放 `LOWERING` 和起身 `RISING` | 双腕连续离开 4 帧后停步起身，站稳后回到 `1` | 至少起身 1.2 秒，且双腕无接触并站稳连续 25 帧 |

Manual 也遵守动作锁。提箱和起身仍自动停步并回正，出现 `READY [3]` 或 `READY [1]` 后按对应数字确认。模式 2 和 4 期间无法用 Enter 切换控制方式。任何阶段都可用 `X` 或空格停止移动，`[` 软停，`0` 复位，`O` 急停。

策略以 50 Hz 计帧。站稳判据与训练端一致，骨盆高度至少 0.60 m 且 `R22 >= 0.80`。稳定帧与动作计时同时累计。提箱、持箱或放箱前停步期间，双腕连续失去接触 15 帧（0.30 秒）视为掉箱；此外，下蹲接近、提箱、持箱与放箱前停步期间，若 `HandFK` 双手内垫间距连续 `planner.missed_grasp_ticks`（默认 `15` 帧 / `0.30 s`）小于 `planner.min_hand_distance_m`（默认 `0.15 m`，设为 `0` 可禁用），视为未抱到箱子/空抱，自动清除移动指令并退回 `1`（提示 `Missed box`）。开始下放后使用正常松手和起身流程。时长可在 `deploy/configs/g1_box_carry_sim2sim.yaml` 的 `planner` 中调整。

### 按 2 从地面抓箱

针对 Orbbec Gemini 335（35° 下倾）在 `< 0.60 m` 处对地面箱体存在近距盲区的问题，地面箱抓持做了以下优化：

- **深蹲姿态映射**：`crouch(height)` 将骨盆高度下限由 `0.42 m` 放宽至 `0.28 m`、最大俯仰限幅由 `1.50 rad` 调至 `1.20 rad`（`h = 0.10 m` 时为 `[0.28, 1.20, -0.18]`），匹配训练集中 20 cm 地面搬箱的深蹲动作，桌面抓取（`h >= 0.30 m`）保持不变。
- **地面目标记忆与锁定**：在 3.0 秒（150 帧）内连续两帧确认近距无支撑低箱（`box_range <= 0.85 m`、`support_height <= 0.02 m`、`box_height <= max(1.8 * half_z, half_z + 0.08)`），或在刚完成 `LOWERING FLOOR` 放箱后自动种子化记忆，即可在进入相机近距盲区后继续保持地面抓箱判定；一旦锁定，单腕碰翻箱体导致箱心抬高或手臂遮挡不会清除锁定。按 `B` 重置场景物体时会清空记忆。
- **接触前动态重规划**：若 `APPROACH` 初期基于旧缓存高度或盲区默认值下蹲，随后在接触前发现真实箱心高度差超过 `8 cm`，会自动更新下蹲目标高度。

### 按 4 就地放箱

在 Auto 持箱模式按一次 `4`，机器人停步、下放、松手、起身。无需走到指定桌子前。停步时策略仍维持持箱姿态，从开始下放到起身完成都暂时忽略方向键。回到模式 1 后松开并重新按方向键即可移动。

正常完成放箱、从 `4` 回到 `1` 时，双臂会在 1 秒内平滑过渡到空手行走姿态，避免起身后手臂仍维持抱箱姿态、双脚无法迈步。前 0.4 秒逐渐将双臂关节目标向默认姿态靠拢，权重最高 60%，保持 0.2 秒后再用 0.4 秒退出。腰腿始终由策略控制，过渡期间即可移动、转向或停车。Auto 和 Manual 均生效。初始启动、取消接近和意外掉箱不会触发这段动作。

- `LOWERING FLOOR` 表示目标为地面，目标箱心高度取配置中的箱体半高，默认 0.10 m。
- `LOWERING TABLE` 表示按桌面高度下放。仿真器先检查箱心正下方是否有取箱桌或放置桌，考虑桌面的实际朝向。即使箱体遮住桌面，也能识别正下方的支撑。若正下方没有桌面，但前方能看到 0.90 m 内的放置桌，按桌面高度起始下放，以免伸手时撞到桌沿。若要放在桌上，请先让箱心对准桌面。
- 开始下放后锁定本次目标，转身前看到的远处桌面不会阻止放地上。停步时长和可见放置桌的距离阈值分别由 `planner.place_settle_ticks` 和 `planner.place_range_m` 控制。

### 原生自碰与桌面碰撞（Joint16 v3 / v4）

Joint16 v3 / v4 的 `data/g1_carry/g1_29dof.xml` 与 `deploy/sim/scene_builder.py` 直接采用与训练端一致的原生几何基元自碰与刚体桌面/中心立柱碰撞掩码（`foot_body: (16, 30)`、`foot_sphere: (32, 1)`、`hand_box: (64, 71)`、其余身体碰撞基元 `(2, 95)`、`ground: (1, 102)`、`box_geom: (4, 91)`、`table/pedestal: (8, 22)`），不再在部署端额外注入视觉网格外壳接触对。双腕抓箱和脚底着地仍按 `hand_box ↔ box_geom` 与 `foot_sphere ↔ ground` 判断。

## 抓箱和放箱时的双层前倾保护

默认骨盆倾角保护阈值为 `55°`。只有在 Auto、吊架已松绳（`SLACK`）、至少一只脚着地且身体向前弯（`R20 <= -0.20`、`|\,R21\,| <= 0.55`）时，允许短时超过普通阈值。Manual 和普通移动始终按普通阈值判断。

- **中度前倾层（`R22 >= 0.35`，约 `69.5°`）**：覆盖 Auto 接近桌面或尚未确认地面目标时的 `APPROACH` / `LIFTING`。
- **深度前倾层（`R22 >= -0.30`，约 `107.5°`）**：覆盖已锁定的地面抓取（`picking_floor`）以及本次下放连续两帧确认双腕接触后的放箱（`placing_box`），与训练端 `src/blinkmimic/carry_task.py` 对齐。

定时与恢复机制：

- 每个动作从首次超过普通阈值开始计时，默认最多 3 秒（`safety.pickup_bend_timeout_s` / `safety.place_bend_timeout_s`，设为 `0` 可禁用对应放宽）。
- **回正迟滞**：倾角在 `55°` 与 `36.9°` 之间震荡不会重置计时器；只有骨盆高度 `>= 0.60 m` 且 `R22 >= 0.80` 持续至少 `0.30 s` 才会复位。
- **单向阶段切换**：`approach → lift` 或 `lower → rise` 的单向提交转换会获得独立的起身超时窗口。
- **深蹲恢复保护**：骨盆最低高度保护中，仅当姿态指令接近直立（`cmd[7] >= 0.72` 且 `|cmd[8]| <= 0.15`）时启用 `stand_floor`（`0.38 m`），深蹲起身过渡期间使用 `hard_floor`（`0.25 m`），避免误触发 `pelvis`。

黑匣子的 `mode`、`phase`、`bend_phase` 和 `notice` 记录模式、阶段和按键提示。`quat`、`tilt_deg`、`contacts` 记录骨盆四元数、实际倾角和双脚及双腕接触。`approaching_crouch`、`picking_floor` 和 `placing_box` 标记保护分层状态。箱子可见时还记录箱心高度 `box_height` 和水平距离 `box_range`（米）。

## 无界面验证

```bash
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo empty_stand
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo empty_stand --physics-mode train_parity_200hz
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo full_cycle
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo full_cycle --scene floor_box
.venv/bin/python -m deploy.run_sim2sim --headless --scripted-demo estop
```

最后一行是 JSON。`empty_stand` 默认停放箱桌，完全松绳后记录 10 秒。`full_cycle` 依次执行接近、提箱、持箱零速和下放，回到模式 1 后按 14 次 `U` 并按住 `S` 后退 1.5 秒（`resume_move`，`-0.50 m/s`），松开后观察 0.5 秒（`stop`）。`estop_latency_ms` 从脚本发键计至首次应用制动指令，以仿真时间计，不含终端或网络延迟。

### 默认 `table_carry` full_cycle 实测

Joint16 v4 检查点 `ckpt_009450.pt`，`hardware_500hz`，`table_carry`（默认 `20×20×20 cm` / `2.0 kg` 箱体，初始箱心 `z = 0.530 m`），Orbbec Gemini 335（35° 下倾，`depth_crop_pad = 0`）与 `approach_stop_range_m = 0.38`。零摔倒、零非有限值、`fault = null`、`estop_latency_ms = 0.0`。`resume_move` 后退 `-0.398 m`，松键后净位移 `0.010 m`。

| 阶段 | 骨盆高度 最低 / 最高 / 均值 (m) | 最大倾角 (rad) | 左 / 右腕接触步数 | 双腕同时接触步数 | 阶段末箱心 x, y, z (m) |
|---|---|---:|---:|---:|---|
| hover | 0.879441 / 0.881390 / 0.880335 | 0.008898 | 0 / 0 | 0 | 0.700000, -0.000000, 0.529928 |
| lock | 0.877705 / 0.881170 / 0.879913 | 0.047837 | 0 / 0 | 0 | 0.700000, 0.000000, 0.529928 |
| activate | 0.879589 / 0.880572 / 0.880059 | 0.029194 | 0 / 0 | 0 | 0.700000, 0.000000, 0.529928 |
| release | 0.776462 / 0.880309 / 0.817399 | 0.021629 | 0 / 0 | 0 | 0.700000, 0.000000, 0.529928 |
| empty_stand | 0.771751 / 0.776441 / 0.773605 | 0.010212 | 0 / 0 | 0 | 0.700000, 0.000000, 0.529928 |
| approach_lift | 0.741806 / 0.789711 / 0.771720 | 0.768558 | 901 / 923 | 901 | 0.607681, -0.039163, 0.765498 |
| carry_move | 0.777539 / 0.789204 / 0.786874 | 0.151417 | 1464 / 1465 | 1463 | 0.584264, -0.038529, 0.803731 |
| lower_place | 0.667402 / 0.789592 / 0.743971 | 0.832441 | 1373 / 1720 | 1301 | 0.747318, 0.048001, 0.529922 |
| resume_move | 0.756559 / 0.782119 / 0.766358 | 0.049590 | 0 / 0 | 0 | 0.747319, 0.048003, 0.529922 |
| stop | 0.755569 / 0.760926 / 0.757445 | 0.042330 | 0 / 0 | 0 | 0.747320, 0.048003, 0.529922 |
| estop | 0.714961 / 0.757189 / 0.739823 | 0.058037 | 0 / 0 | 0 | 0.747320, 0.048004, 0.529922 |

### `floor_box` full_cycle 实测

`v4_9450` 吊架放绳触地平稳，脚本在 `floor_approach` 阶段以 `0.45 m/s` 接近地面箱 `1.0 s` 后停止并完成抓箱、持箱、地面放箱、`resume_move`（后退 `-0.241 m`）与 `stop`（`0.009 m`）。零摔倒、零非有限值、`fault = null`、`estop_latency_ms = 0.0`。

| 阶段 | 骨盆高度 最低 / 最高 / 均值 (m) | 最大倾角 (rad) | 左 / 右腕接触步数 | 双腕同时接触步数 | 阶段末箱心 x, y, z (m) |
|---|---|---:|---:|---:|---|
| hover | 0.879441 / 0.881390 / 0.880335 | 0.008898 | 0 / 0 | 0 | 0.700000, -0.000000, 0.099928 |
| lock | 0.877705 / 0.881170 / 0.879913 | 0.047837 | 0 / 0 | 0 | 0.700000, 0.000000, 0.099928 |
| activate | 0.879589 / 0.880572 / 0.880059 | 0.029194 | 0 / 0 | 0 | 0.700000, 0.000000, 0.099928 |
| release | 0.776462 / 0.880309 / 0.817399 | 0.021629 | 0 / 0 | 0 | 0.700000, 0.000000, 0.099928 |
| empty_stand | 0.771751 / 0.776441 / 0.773605 | 0.010212 | 0 / 0 | 0 | 0.700000, 0.000000, 0.099928 |
| floor_approach | 0.759101 / 0.781378 / 0.769630 | 0.065436 | 0 / 0 | 0 | 0.700000, 0.000000, 0.099928 |
| approach_lift | 0.442472 / 0.787476 / 0.705010 | 0.936750 | 2011 / 2083 | 2008 | 0.584817, 0.018714, 0.764097 |
| carry_move | 0.777828 / 0.790214 / 0.788420 | 0.136578 | 1464 / 1465 | 1461 | 0.559708, 0.036299, 0.822422 |
| lower_place | 0.440776 / 0.790277 / 0.695961 | 0.885959 | 1598 / 1552 | 1491 | 0.661183, 0.148891, 0.099928 |
| resume_move | 0.738764 / 0.758985 / 0.750243 | 0.080735 | 0 / 0 | 0 | 0.661183, 0.148891, 0.099928 |
| stop | 0.742598 / 0.749648 / 0.746175 | 0.028715 | 0 / 0 | 0 | 0.661183, 0.148891, 0.099928 |
| estop | 0.700692 / 0.749674 / 0.729666 | 0.055147 | 0 / 0 | 0 | 0.661183, 0.148891, 0.099928 |

> `empty_stand`（10 s）单独测试零摔倒、零非有限值、`fault = null`：`hardware_500hz` 下 `settle_time_s = 0.20 s`、`brake_m = 0.0127 m`、`brake_deg = 0.14°`、`tilt_max_rad = 0.0472`、`drift_m = 0.0264 m`、`drift_deg = 1.60°`、`rms_mps = 0.00035 m/s`、`locked_seconds = 9.70 s`（`train_parity_200hz`：`settle_time_s = 0.14 s`、`brake_m = 0.0121 m`、`drift_m = 0.0265 m`、`drift_deg = 1.62°`、`locked_seconds = 9.70 s`）。

## 导出与复验

仅对可信的本仓库检查点运行导出和测试。它们会加载 PyTorch 训练代码。

```bash
PYTHONPATH=src .venv/bin/python -m deploy.export.export_student_onnx \
  --ckpt logs/v4_student_s1/ckpt_009450.pt \
  --out deploy/models/g1_student_v4_9450.onnx
bash -n deploy/deploy.sh
.venv/bin/python -m unittest deploy.tests.test_deploy_sim2sim -v
```

默认取 `pi`。检查点含 `best_deploy_policy.weights` 时可选 `--use-best-deploy`。导出器检查 FP32 输出在 64 组输入上的最大绝对误差（若模型包含 `roi` 头则一并校验）。历史输入为未缩放的 10 帧本体观测，上一动作保存实际下发的动作偏移。放箱后的手臂过渡计入历史，安全检查仍使用原始模型输出。Gemini 335 深度相机将 27×48 原始深度图直接双线性缩放至 18×32（`depth_crop_pad = 0`）。

## 排障

- 无图形显示时使用 `--headless`。终端没有激活时先确认焦点、TTY 和 `--input-type`。终端输入已过滤 `ESC` / CSI（方向键、`Delete` 等）和 SS3（`F1~F4`、`Home` / `End`）转义序列，避免误触 `[` 软阻尼或 `O` 急停；裸 `ESC` 超时 50 ms 后恢复普通按键识别。
- 连接失败时核对两边的地址、端口和启动顺序。Unix 地址被占用时可换一个路径。沙箱禁用套接字时使用 `--transport inproc`，测试会跳过受限的绑定子项。
- 控制器从首条 LowState 开始计时。默认状态超时为 60 ms，首帧和后续深度超时均为 250 ms。TCP/Unix 发送端对非阻塞部分写入（partial write）使用内部发送缓冲续传并在拥塞时整帧跳过周期性 `LowState`/`LowCmd`（优先保留带深度帧与离散控制键），不会因瞬时抖动断开连接。离散控制键最多等待 15 ms 完成刷新。
- 收不到有效 LowCmd 超过 60 ms，仿真器切到纯阻尼。检查控制器是否退出、CPU 是否过载。控制器遇到姿态、骨盆高度、非有限值或持续过载扭矩（连续 5 个策略周期超过 `1.10 × EFFORT`）也会切入阻尼；单帧轻度超限仅计入告警。按 `0` 复位时控制器先切回柔顺 `PASSIVE`，等待仿真端确认新状态已处于 `HOISTED` 后再锁定默认姿态。确认原因后用 `8` 和 `]` 恢复，或按 `0` 重置。
- 急停记录位于 `deploy/blackbox/g1-*.jsonl`，最多保留最近 500 帧（约 10 秒）。排查放箱后无法移动时，可对照 `cmd` 的前 3 项速度指令、`arm_return` 的双臂回正权重和 `contacts` 的双脚着地状态。Ctrl+C 和 SIGTERM 在运行循环内也会请求急停。模型电机参数不匹配时请核对导出所用训练版本。

## 实机以太网部署（Unitree G1 EDU U8）

本机运行策略并通过网线 `enp46s0`（CycloneDDS `domain=0`）收发 `rt/lowstate` / `rt/lowcmd`。配置位于 `deploy/configs/g1_box_carry_real.yaml`（`zero_lock: false`，`direct_mode_select: true`，`ramp_motion: true`，`backward_limit: 0.35`，`watchdog: 0.25 s`，`blackbox_frames: 2000`）。

### 前置系统配置（需交互式输入 sudo / ssh 密码）

```bash
# 1. 提高本机 UDP 收发缓冲区至 16 MB（>= 8388608，防 DDS 丢包）
sudo bash deploy/tools/setup_host_network.sh

# 2. 修复 Orin 上因缺少 Revo2 灵巧手串口 1a86:55ec 反复崩溃的 g1-onboard-teleop.service
#    默认 --camera-only：保留 Gemini 335 深度服务（:8765）并新增轻量 /cameras/depth.png
bash deploy/tools/fix_orin_onboard_service.sh --camera-only
#    或纯空手行走不需要相机时直接停用：
#    bash deploy/tools/fix_orin_onboard_service.sh --disable
```

### 只读干跑与上机启动

```bash
# 只读验证（跳过 ReleaseMode，不发布任何 rt/lowcmd）
bash deploy/deploy.sh real --iface enp46s0 --dry-run --duration 3.0 --input-type gamepad

# 实机空手 locomotion（无相机时自动锁定模式 2/3/4 防止盲弯腰）
bash deploy/deploy.sh real --iface enp46s0

# 接通 Orin Gemini 335 深度服务后启动完整模式
bash deploy/deploy.sh real --iface enp46s0 --camera-url http://192.168.123.164:8765
```

可选参数：`--no-release`（已在 Debug Mode 时跳过 `ReleaseMode`）、`--allow-blind-modes`（无深度流时允许切入 2/3/4）、`--input-type gamepad|keyboard|both`、`--onnx PATH`、`--log-dir DIR`。

### 手柄映射（Unitree `wireless_remote` 40 字节协议）

| 按键 | 功能 |
|---|---|
| `START` | 进入准备状态（`LOCK_DEFAULT_POSE`，2 秒五次多项式插值至 `Q0` 并保持，期间在吊架上缓慢下放机器人至双脚触地） |
| `A` | 准备就绪后加载并激活策略（`POLICY_ACTIVE`；运行中再次按下无副作用） |
| 左摇杆（拉满 `>= 0.85`，松手回差 `< 0.70`） | 持续发送前后/左右速度（默认前 `+0.70` / 后 `-0.35`（`backward_limit` 防后仰踉跄）/ 横移 `±0.50 m/s`），回中归零 |
| 右摇杆（拉满 `>= 0.85`，松手回差 `< 0.70`） | 持续发送偏航角速度（默认 `1.00 rad/s`），回中归零 |
| `L1 / L2 / R1 / R2` | 模式 `1 / 2 / 3 / 4`（`FREE_MOVE / APPROACH_LIFT / CARRY_MOVE / LOWER_PLACE`） |
| `B` | **最高优先级**强制切换阻尼模式（覆盖 `L2+B` 组合键，立即下发 `REAL_DAMPING_KD`） |
| `SELECT` / `Ctrl+C` | 硬急停 `ESTOP`（纯阻尼 0.30 s，落盘黑匣子后退出） |

### 实机分关节阻尼 `KD`（`REAL_DAMPING_KD`）

| 关节组 | 阻尼 `KD` (Nm·s/rad) |
|---|---|
| 腿部（左/右 `hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll`） | `[8.0, 8.0, 6.0, 8.0, 4.0, 4.0]` |
| 腰部（`waist_yaw, waist_roll, waist_pitch`） | `[5.0, 4.0, 4.0]` |
| 手臂（左/右 `shoulder_pitch/roll/yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw`） | `[3.0, 3.0, 3.0, 3.0, 2.0, 1.5, 1.5]` |

`PASSIVE` 柔顺待机使用 `REAL_PASSIVE_KD`（上述各值的一半）。Sim2Sim 默认 `damping()` 仍为 `1.5 * KD`。
