# Latent DAgger 全局代码审查与实验诊断

## 先定位证据

本分支供 Gemini Web、Google AI Studio 和人工审查使用。
源码取自 `main` 的 `2fa614d45d7148f8c5bd9d6bdc655466816d30c6` 加本地修复。
`geminicheck` 是孤立快照。根提交的 diff 会把所有文件显示成新增。
下方文件表按原工作区相对该基线的状态标注，方便只读修复涉及的文件。
现有 Python、Shell、配置和物理描述保留原字节与行号。

| 优先问题 | 首读文件 | 复核点 |
|---|---|---|
| 修复后哪些指标改变 | [修复前后对照](ai_review_evidence/01_fix_verification_summary.md) | 更新数、分母、置信区间 |
| 课程为何回退 | [训练与门控](ai_review_evidence/02_training_telemetry_sampled.md) | before、after、reason |
| 接触、梯度或损失异常 | [训练窗口 CSV](ai_review_evidence/02_training_telemetry_sampled.csv) | 用 run 和 iteration 联合定位 |
| 模型和接口是否匹配 | [权重与图](ai_review_evidence/03_checkpoint_and_onnx_manifest.yaml) | 来源、参数量、RunningNorm、张量形状 |
| 搬运失败、漂移或腕部饱和 | [闭环与硬件](ai_review_evidence/04_eval_rollout_and_hardware_spec.md) | 关节编号、物理子步、控制周期、片段 |

### 先分清四组实验

1. 发布的 V2 教师 8000 和学生 8500 是历史策略。README 的全库成绩有自己的评分口径。
2. `results/p56_v3` 包含冻结权重复测、双频驻留和 200 次更新的诊断分支。
3. `results/p56_v3_r2` 对应后续修复后的 400 次更新。教师以 8400 收尾，学生以 8900 收尾。
4. `logs/teacher_joint16_v3_f0_s0` 是从头训练的主折教师。快照时的 CSV 和 last.pt 可能止于不同轮次。

01 记录目录、有效参数和最后读数。02 中的 T3 代表主折教师。
02 中的 S1、S2、S3 是 V2 学生训练目录顺序，课程阶段另由 stage 指定。
fixture 系列通过指定输入覆盖不同分支，不能视为自然晋级。
主折教师的训练进度不能由旧学生的闭环结果推断。
四输出 ONNX 的源模型仍是 V2 学生 8500。它没有通过双频驻留。
本分支未包含二进制模型、网格、动作数组、环境锁文件和原始日志。
原 README、历史审计 HTML 和文档中部分链接指向完整仓库或本机记录。
`SHA256SUMS` 是旧版发布资产的摘要，仅保留作来源核对。
含网格引用的 XML 可静态阅读，直接运行场景还需要完整仓库资产。
保留主任务 manifest.csv 以校验四折分区，读取分区无需加载 NPZ。

## 项目与架构

BlinkMimic 的 G1 搬箱扩展使用 mjlab、MuJoCo-Warp 与 PyTorch。
训练包含并行物理采集、可微世界模型拟合、想象轨迹上的策略优化及 Latent DAgger 蒸馏。
SONIC 风格部署使用 ONNX Runtime 和 CPU MuJoCo，当前面向 Sim2Sim。
50 Hz 对应策略更新，500 Hz 对应显式 PD 和默认心跳。另有 200 Hz 隐式驱动对照。
以下训练文件简称均相对 `src/blinkmimic/`。

### 一次训练迭代

1. `train.py` 合并命令行、预设和恢复参数。检查实际 args、DR 配置、fold 和任务名。
2. `box_carry.py` 读取动作片段和场景，`env.py` 配置并行物理和传感器。
3. `TrackingSim.observe` 产生可送达观测。`collect_tri_step` 管理深度、命令和策略分支。
4. `TrackingSim.step_core` 将动作变成关节目标，循环物理子步并返回源状态与后继状态。
5. `buffer.py` 保存回放行。追踪当前帧、下一帧、重置前末帧与实际送达图像。
6. `joint_replay.py` 建立候选窗口。`TriLatentUpdates.fit` 用有效掩码与重要性权重拟合动力学。
7. `actor_update` 从合法起点展开想象。`objective.py` 计算带存活乘积和末端价值的回报。
8. `critic_update` 拟合价值。`fit_cmd` 更新指令分支。阶段决定哪些参数参与更新。
9. `GateController.observe` 检查课程指标。`check_stage3_safety` 另做专门化后的安全检查。
10. `train.py` 记录窗口并保存轻量策略或完整训练状态。检查点内容依赖保存路径和阶段。

### 三路输入和共享 Actor

| 路径 | 数据流 | 检查边界 |
|---|---|---|
| 本体 | 10 × 93 历史 → 10 × 99 Actor 历史 | 学生剥离真实相对根姿态 |
| 深度 | 1 × 18 × 32 → 64 维 | FREE_MOVE 门控与镜像图像交付同步 |
| 教师 A | 特权场景与未来目标 → 256 维 z_a | 限于训练和参考对照 |
| 学生 B | 历史、深度、10 维命令 → 256 维 z_b | 推理侧禁止未来参考和仿真真值 |

三路指本体、深度和任务表示。A 与 B 分别提供任务表示，按样本选路。
`TriLatentPolicy.act_dual` 将所选特征送入同一个 Actor。
`actor_from_student_latent` 复用 `actor_from_priv` 的拼接和解码路径。
`teacher_pi` 是蒸馏参考副本。检查冻结范围时还要读 `command_alignment` 的目标 Actor 选择。
本体 93 维由 29 个关节位置偏差、29 个速度、3 维陀螺、3 维投影重力和 29 个前动作组成。
学生对最近五帧预测 6D 相对旋转残差，其余帧按单位旋转填充。
`student_relative_root` 使用最新本体和 z_b。`student_actor_body` 控制是否截断 z_b 梯度。
`_command_supervision` 将预测和目标相对根比较。02 给出可反推的均方误差及公式。
`encode_cmd` 分开处理连续命令和四模式位。检查深度特征的 detach 位置。
10 维命令依次含三速度、四模式位、目标根高、俯仰和箱体相对高度。
`alpha_d` 是外部深度门控。重置后由 FREE_MOVE 初始化，每次策略更新最多改变 0.1。
三路拼接在 direct_body_p2 下共 990 + 64 + 256 维，Actor 输出 29 维动作。
相关定义可从 `tri_latent.py` 的常量、构造函数及第 394～461 行复核。

### Joint16 的两套计数

- `networks.py::contact_mode_id` 将左足、右足、左腕、右腕编码为 8、4、2、1。
- 无箱时双腕位清零。世界模型的联合分类头仍为 16 类。
- `joint_replay.py::window_events` 可把无箱样本分入 16～19 四个足态层。
- 候选窗口、抽取窗口、去重转移、重要性权重和 ESS 的单位不同。
- `proposals` 混合均匀、模式和事件提案。低频样本数量须与权重一起读。
- `WorldModel.step_carry` 和 `_step_physics` 连接接触预测、物理增量与状态更新。
- `TriLatentUpdates.fit` 监督真实接触模式并屏蔽无效行，检查 prior 和事件辅助头。
- `wrist_schedule.py` 用更新窗口、伴随分位值和连续失握决定几何梯度系数。
- 02 的分布取自日志采样。抽样次数和训练自然接触率不可混用。

### 学生三阶段和四级课程

阶段名称、决策规则和默认值见 `alternating.py::GateController`，实际覆盖见 `scripts/presets.sh`。

| 阶段 | 主要动作 | 审查入口 |
|---|---|---|
| 1 | 跟随教师收集并学习指令对齐 | fit_cmd、command_alignment |
| 1.5 | 过渡期预热模型和价值估计 | critic_warmup_rollout、deploy_gate |
| 2 | 在采集和想象中逐级提高学生比例 | schedule、imagined_dagger |
| 3 | 学生专门化及安全复核 | p2_stage_transition、release_gate |

Model B 的四级概率对按想象、采集排序。
第 0 级为 0.15 和 0.05。
第 1 级为 0.30 和 0.15。
第 2 级为 0.50 和 0.30。
第 3 级为 0.80 和 0.60。
阶段 3 两项概率均为 1。查看阶段 2 的 DAgger 权重衰减和阶段 3 独立权重。
V2 记录里 1700 进入过渡期，1800 进入阶段 2。
2100、2400、2700 升级，3900 回退，4200 再次晋级，5400 进入阶段 3。
逐次原因、存活、对齐和跟踪量见 02 的门控表。
这条时间线仅对应原始学生和两次续训。

### 终止与评分

- `env.py` 的 term 表示终止，片段末尾或时间预算可导致 timeout，done 为两者并集。
- cut 还覆盖推搡或外力导致的截断。检查回放是否跨过 cut。
- `_gae_targets` 和 `actor_update` 中的自举还要核对停止预算与物理失败。
- `CarryPhysicalStats` 的完成、物理存活、安全存活和双腕持续接触分别统计。
- `UnifiedFiveTaskStats.scores` 给出 P、T_A、T_B、Y、unsafe、C_S2 和 S2。
- `tools/p56_results.py::summarize` 的严格 Y 还要求严格通过与 T_B。
- `release_gate.py::score` 逐组检查安全和完成。通过组均值不能代替逐组通过。
- `release_gate.py::hold_pass` 要求两种频率的完整工况和驻留时长。
- 审查时请标出片段数、帧数或子步数。分母不同时不要直接相减。


## 相对旧版的修复与证据索引

### P1/P2 的足底、对称和零速

对照 [P1/P2 审计](docs/P1_P2_V3_审计与验证.md) 了解早期实现及原权重的静止问题。
审查 `sole.py` 的碰撞球、参考高度与软硬梯度。
在 `v3_control.py` 追踪步态、零速锚点、动作二阶变化和 Critic 上下文。
通过 `v3_mirror.py` 检查镜像策略的动作对称性和独立的价值目标。
检查 `buffer.py` 与 `dr.py` 如何保持传感器观测和配对镜像同步。
结合 02 的 drift_m、swing_quality、eq_mse 与 04 的驻留统计，保留训练与部署的时间尺度。

### P3/P4 的起箱、持箱和接触动力学

对照 [P3/P4 审计](docs/P3_P4_V3_审计与验证.md) 识别历史门槛与旧权重迁移。
在 `carry_events.py` 检查回放保存事件源状态和想象递推的目标状态。
对照 `carry_task.py` 的真实锁存、失败定义和 `train.py` 的可微奖励。
在 `networks.py` 核实联合概率、腕部边缘分布与先验头是否匹配。
检查 `tri_training.py` 的模式监督、事件目标、可见性和无箱掩码。
02 的 contact_ce16、prior_ce、event_bce 与 04 的逐片段失握结果回答不同问题。
先按片段号核对 01 起箱是否发生，再判断 02 搬运或 05 静止失败。

### P5/P6 的采集、回放和选模

核对 [P5/P6 审计](docs/P5_P6_V3_审计与验证.md) 与最新 01。早期文档主要记录 200 次更新。
`cmd_gen.py` 与 `online_cmd.py` 将因果速度与运动覆盖分开。检查命令冲突时的监督掩码。
`carry_task.py` 按场景和命令匹配正奖上限，固定及比例正则有不同消融组。
`carry_reset.py` 在有箱重置中检查握持间隙并尝试全幅、半幅及回退。
`box_carry.py` 和 `deploy/sim/scene_builder.py` 共同决定桌板碰撞。
`joint_replay.py`、`dr.py` 与 `buffer.py` 涉及去重、过期历史与真实送达帧。
`parent_splits.py` 从 manifest 递归恢复父组，`release_gate.py` 用签名锁定验证集。
在 `tools/p56_results.py` 复核每次比较的参照物，尤其是跨轮与同轮差异。
01 中同一行的前后差包含训练步数差。不能直接当作单项修复的因果效应。
全库、主折验证和独立测试三种集合分别报告。
主折按父组为训练 175、验证 22、测试 22。按片段为 820、122、120。
空载 05 在主折验证里只有四条。小组通过率对单条失败敏感。

### 感知、记忆和部署

检查 `tri_training.py::fit_perception` 在重置前获取对应深度与标签。
`tri_latent.py` 的几何标签和 `tools/migrate_v3.py` 的初始化需要成对核查。
`train.py::cmd_update` 与 `TriLatentUpdates.fit_cmd` 将相对根监督和命令动作对齐纳入同一损失。
`buffer.py` 的紧凑历史由传感延迟和跨环边界共同决定，检查最老可用行之前的历史。
`tools/test_v3_p56.py` 的 Replay.test_teacher_depth_history 比较两种存储布局和两类指针。
这项用例在分支构建时单独通过，旧预检的 p56 记录未列出它。
同次单独通过的 Deployment.test_manifest 覆盖父组分区。
`deploy/controller/perception.py` 依赖感知头和标定。检查默认 YAML 中哪些能力关闭。
`deploy/controller/safety.py` 先判断原始有限性和请求力矩，再看最终关节目标。
`deploy/controller/onnx_runner.py` 的 candidate 与 commit 分离。沿消息发送失败路径核实回滚。
`deploy/protocol/` 的序号、会话与时间戳用于判断消息新鲜度。
03 列出控制图与历史图的签名，04 列出腕部实际饱和、PD 需求和驻留时长。

## 文件地图及变更清单

下列“改”和“新”覆盖相对 main 的修改及新增文本文件，含测试和文档。
“原”用于定位未改的依赖，“审查”仅属于本分支。包内空的 __init__.py 省略。
不在清单中的新图 `deploy/models/g1_student_8500_v3.onnx` 由 03 的元数据代替。


### 训练与任务

| 相对 main | 路径 | 主要职责 |
|---|---|---|
| 改 | `src/blinkmimic/train.py` | 训练主循环、参数恢复、采样、更新、门控和保存 |
| 改 | `src/blinkmimic/alternating.py` | 课程概率、晋级与回退、想象 DAgger 有效域 |
| 改 | `src/blinkmimic/tri_latent.py` | 三路策略、深度门控、指令编码、根姿态预测及辅助头 |
| 改 | `src/blinkmimic/tri_training.py` | 动力学、感知、命令损失和参数迁移 |
| 改 | `src/blinkmimic/networks.py` | RunningNorm、接触世界模型、动作延迟路由及双分支 Critic |
| 原 | `src/blinkmimic/objective.py` | 想象回报和存活权重 |
| 原 | `src/blinkmimic/optim.py` | 有限性检查、掩码更新、优化器状态和 EMA |
| 改 | `src/blinkmimic/teacher_route_a.py` | 特权分支的腕部几何、力矩和持箱风险 |
| 新 | `src/blinkmimic/wrist_schedule.py` | 按伴随统计调整腕部几何梯度 |
| 原 | `src/blinkmimic/wrist_replay.py` | 腕部辅助监督的可选采样提案 |
| 改 | `src/blinkmimic/joint_replay.py` | 联合接触窗口、事件、混合提案和有效样本量 |
| 改 | `src/blinkmimic/buffer.py` | 环形回放、源状态、深度历史与起点查询 |
| 改 | `src/blinkmimic/env.py` | MuJoCo-Warp 环境、扰动、重置、子步执行和截断 |
| 改 | `src/blinkmimic/robot.py` | RobotSpec、关节顺序、动作尺度和延迟能力 |
| 原 | `src/blinkmimic/g1/g1_constants.py` | G1 电机参数、增益、初始姿态和 MJCF 入口 |
| 改 | `src/blinkmimic/dr.py` | 物理随机化向量、延迟、丢帧与传感状态 |
| 原 | `src/blinkmimic/sensing.py` | 原始状态到本体观测的滤波与噪声处理 |
| 改 | `src/blinkmimic/mdp.py` | 状态打包、参考跟踪、RewardCfg 和终止 |
| 改 | `src/blinkmimic/motion.py` | 通用运动库、帧索引与物理控制周期 |
| 原 | `src/blinkmimic/kinematics.py` | 可微正向运动学和连杆变换 |
| 改 | `src/blinkmimic/rotations.py` | 旋转表示、航向退化和恢复 |
| 原 | `src/blinkmimic/mirror.py` | 物理状态与随机化上下文的左右反射 |
| 新 | `src/blinkmimic/v3_mirror.py` | 学生动作等变监督和镜像价值目标 |
| 新 | `src/blinkmimic/v3_control.py` | 连续稳定、停止锚点、步态代价与价值上下文 |
| 新 | `src/blinkmimic/sole.py` | 足底球间隙、接触代理和参考标签 |
| 改 | `src/blinkmimic/box_carry.py` | 搬箱机器人、场景构造、动作清单与关节重排 |
| 原 | `src/blinkmimic/carry_camera.py` | 躯干深度相机、遮挡和几何监督来源 |
| 新 | `src/blinkmimic/carry_events.py` | 支撑、起箱、释放和失握事件 |
| 改 | `src/blinkmimic/carry_reset.py` | 阶段采样边界、碰撞检查和抓持扰动 |
| 改 | `src/blinkmimic/carry_task.py` | 局部终止、奖励、物理统计与五任务判据 |
| 原 | `src/blinkmimic/carry_metrics.py` | 按阶段归集跟踪、动作和交换深度统计 |
| 原 | `src/blinkmimic/table_geom.py` | 桌板、桌腿距离与参考可行性检查 |
| 改 | `src/blinkmimic/cmd_gen.py` | 指令模式、参考速度提取、镜像和状态机 |
| 改 | `src/blinkmimic/causal_planner.py` | 因果速度、姿态引导及支撑几何 |
| 改 | `src/blinkmimic/online_cmd.py` | 在线速度覆盖、停止指令和监督适用范围 |
| 新 | `src/blinkmimic/parent_splits.py` | 校验动作清单和父组隔离，构建四折计划 |
| 改 | `src/blinkmimic/evaluate.py` | 离线评测入口、工况选择与逐轨迹 JSON |
| 改 | `src/blinkmimic/phase0_eval.py` | 零速与腕部诊断共享的闭环运行器 |
| 改 | `src/blinkmimic/carry_gate.py` | 分层短片段探针、对齐与存活评分 |
| 改 | `src/blinkmimic/deploy_gate.py` | 教师世界模型引用、配对生存校准和证据写出 |
| 新 | `src/blinkmimic/release_gate.py` | 验证集选模、双频驻留与候选资格 |
| 原 | `src/blinkmimic/torque_audit.py` | 子步腕部饱和、垂向支撑力和恢复接触冲量 |

### 运行与提取

| 相对 main | 路径 | 主要职责 |
|---|---|---|
| 改 | `scripts/presets.sh` | 预设叠加顺序及 P1/P2、P3/P4、完整 V3 开关 |
| 改 | `scripts/train.sh` | 通用训练启动参数与环境 |
| 改 | `scripts/train_teacher_joint16.sh` | 教师通用日程和登记检查 |
| 原 | `scripts/train_teacher_joint16_v2.sh` | 旧 Joint16 教师入口 |
| 新 | `scripts/train_teacher_joint16_v3.sh` | V3 教师预设包装 |
| 新 | `scripts/parent_folds_v3.json` | 按父采集组分配四折及清单校验值 |
| 原 | `scripts/reproduce.sh` | 上游跟踪训练和时间基准流程 |
| 审查 | `scripts/build_gemini_evidence.py` | 从完整本地记录只读提取五份证据 |

### 仿真部署

| 相对 main | 路径 | 主要职责 |
|---|---|---|
| 改 | `deploy/README.md` | 操作、进程关系与部署边界 |
| 改 | `deploy/config.py` | 模型默认路径、G1 关节、电机契约与参数 |
| 改 | `deploy/configs/g1_box_carry_sim2sim.yaml` | 频率、场景、规划、龙门架和保护阈值 |
| 原 | `deploy/deploy.sh` | 部署启动脚本 |
| 改 | `deploy/run_sim2sim.py` | 进程内仿真和控制调度 |
| 改 | `deploy/export/export_student_onnx.py` | 导出学生及几何头，核验输入和参考输出 |
| 改 | `deploy/controller/g1_deploy_onnx.py` | 控制周期、看门狗、状态更新与命令提交 |
| 改 | `deploy/controller/command_manager.py` | 速度、模式、姿态目标与规划控制 |
| 改 | `deploy/controller/fsm.py` | 控制状态切换和保护分支 |
| 原 | `deploy/controller/keyboard_input.py` | 人工命令和按键输入 |
| 改 | `deploy/controller/onnx_runner.py` | 本体历史、门控、模型接口和动作反归一化 |
| 新 | `deploy/controller/perception.py` | 感知图、标定及几何估计检查 |
| 改 | `deploy/controller/safety.py` | 输入、原始输出和 PD 请求检查及故障记录 |
| 改 | `deploy/protocol/messages.py` | 控制和反馈消息结构 |
| 改 | `deploy/protocol/transport.py` | 进程内、TCP 和 Unix 通信 |
| 改 | `deploy/sim/scene_builder.py` | CPU MuJoCo 场景、执行器和碰撞位 |
| 改 | `deploy/sim/run_sim_loop.py` | 状态采集、命令处理、力矩计算与物理推进 |
| 改 | `deploy/sim/depth_sensor.py` | 相机安装和深度预处理 |
| 原 | `deploy/sim/gantry.py` | 悬挂、放绳和复位辅助 |
| 改 | `deploy/tests/test_deploy_sim2sim.py` | 模型契约、协议、控制与场景回归 |

### 复核与工具

| 相对 main | 路径 | 主要职责 |
|---|---|---|
| 新 | `tools/regression_v3.sh` | 回归入口、结果目录和退出码 |
| 新 | `tools/migrate_v3.py` | 迁移旧权重、接触先验、感知头与训练状态 |
| 新 | `tools/run_p56_postfix.sh` | 修复后 14 分支训练和汇总调度 |
| 新 | `tools/p56_ablation.sh` | 诊断分支配置及训练长度 |
| 新 | `tools/p56_evaluate.sh` | 各分支的配对验证工况 |
| 新 | `tools/p56_results.py` | 优化器步数、严格判据和父组配对区间 |
| 新 | `tools/audit_v3_carry.py` | 搬箱事件、几何差分和历史失败复核 |
| 新 | `tools/audit_v3_deploy.py` | 固定输入序列、双频及导出一致性 |
| 新 | `tools/audit_v3_equivariance.py` | 动作雅可比的对称与反对称分块 |
| 原 | `tools/audit_loaded05_torque.py` | 负载站立腕部力矩审计入口 |
| 新 | `tools/eval_v3_gait.py` | 步态起伏与参考比较 |
| 新 | `tools/eval_v3_library.sh` | 全库重测组合 |
| 新 | `tools/eval_v3_stability.py` | 驻留、制动、滑降与保护事件 |
| 原 | `tools/eval_zero_cmd_40s.py` | 较短的运动转静止闭环 |
| 原 | `tools/eval_batch.py` | 批量检查点评测 |
| 原 | `tools/eval_metrics.py` | 跟踪精度和接触统计 |
| 原 | `tools/time_to_target.py` | 达到目标表现所需时间 |
| 原 | `tools/build_zero_stand_stage.py` | 构造空载和负载静止片段 |
| 原 | `tools/prepare_box_carry_assets.py` | 准备搬箱模型与碰撞资产 |
| 原 | `tools/download_data.sh` | 上游数据获取入口 |
| 原 | `tools/urdf_to_mjcf.py` | 机器人描述转换 |
| 原 | `tools/export_onnx.py` | 上游导出工具，当前学生部署入口在 deploy/export |
| 原 | `tools/play_onnx.py` | 上游 ONNX 回放 |
| 原 | `tools/render.py` | 通用渲染入口 |
| 原 | `tools/render_carry_video.py` | 搬箱轨迹可视化 |
| 原 | `tools/record_carry_video.py` | 搬箱录制入口 |
| 原 | `tools/reset_check.py` | 检查重置后的仿真状态 |
| 改 | `tools/test_tri_latent.py` | 跨阶段、世界模型、传感器和优化器综合测试 |
| 改 | `tools/test_joint16.py` | 联合接触基础测试 |
| 改 | `tools/test_student_joint16.py` | 学生与 Joint16 接口 |
| 改 | `tools/test_student_joint16_gpu.py` | GPU 学生路径与梯度 |
| 改 | `tools/test_phase1_routeb.py` | 替代训练路径回归 |
| 原 | `tools/test_phase1_wm.py` | 世界模型迁移和兼容性 |
| 改 | `tools/test_repair_stage3.py` | 专门化阶段修复回归 |
| 改 | `tools/test_stage2_alignment_yaw.py` | 对齐与航向修复 |
| 原 | `tools/test_stage3_approach_fixes.py` | 接近和起箱修复 |
| 改 | `tools/test_stage4_loaded05_fixes.py` | 负载静止、扰动及接触恢复 |
| 原 | `tools/test_stage6_transient_regrasp.py` | 短暂脱手与重新抓持 |
| 新 | `tools/test_v3.py` | 足底、镜像和运动稳定 |
| 新 | `tools/test_v3_carry.py` | 搬箱事件、世界模型及接触梯度 |
| 新 | `tools/test_v3_p56.py` | 采样、Critic、深度历史、分区和部署保护 |
| 原 | `tools/test_cmd_gen.py` | 指令生成与状态转换 |
| 原 | `tools/test_env.py` | 并行环境约定 |
| 原 | `tools/test_carry_camera.py` | 搬箱深度相机与配对图像 |
| 原 | `tools/test_reset.py` | 场景重置与随机扰动 |

### 项目元数据与物理资产

| 相对 main | 路径 | 主要职责 |
|---|---|---|
| 改 | `README.md` | 项目说明、旧实验结果及 V3 命令 |
| 原 | `README.blinkmimic.md` | 上游代码说明 |
| 原 | `pyproject.toml` | 依赖和软件包配置 |
| 原 | `THIRD_PARTY_NOTICES.md` | 第三方来源与许可 |
| 原 | `data/g1_carry/g1_29dof.xml` | 搬箱自由基座、关节和手腕碰撞体 |
| 原 | `data/g1_description/g1_29dof.xml` | 通用 G1 MJCF |
| 原 | `data/g1_description/g1_29dof_rev_1_0.urdf` | 原始连杆、惯性和关节限制 |
| 原 | `box_carry_three_stage_v2/README.md` | 数据集来源、阶段和布置说明 |
| 原 | `box_carry_three_stage_v2/augmented_zero_stand_v2/manifest.csv` | 当前 1062 条片段及递归来源，按需检索 |
| 新 | `docs/P1_P2_V3_审计与验证.md` | 前两组修复和历史验证 |
| 新 | `docs/P3_P4_V3_审计与验证.md` | 起箱事件、接触动力学和迁移审计 |
| 新 | `docs/P5_P6_V3_审计与验证.md` | 奖励、分区、部署和第一轮消融 |


## 超过 1000 行的 Python 文件

行号从 1 起，包含两端。每个区间把功能相近的定义、装饰器或调用放在一起。
先按表定位，再通过符号跳到具体定义。行号只适用于此快照。

### src/blinkmimic/train.py

| 行号 | 关注入口和职责 |
|---|---|
| 1–316 | argparse 声明，检查运行时哪些值仍待解析 |
| 317–415 | parse_local_stages、validate_route_b 和教师配置校验 |
| 416–568 | merge_resume、write_effective_args、日程及接近与负载设置 |
| 569–630 | cpu_snapshot、部署快照、锚点捕获和恢复 |
| 631–757 | CUDA、恢复权重、任务和训练模式选择 |
| 758–940 | 深度恢复、阶段日程、指令结构与兼容性检查 |
| 941–1099 | resolve_dr_profile、动作延迟和分支 A 奖励配置，任务准备 |
| 1100–1301 | 观测与回放布局、门控状态、世界模型及策略构造 |
| 1302–1422 | 专门化参数、命令优化器、腕部 LayerNorm 迁移 |
| 1423–1609 | load_opt_states、恢复与模型更新准备 |
| 1610–1686 | _wm_actions、模型推演、训练权重选择与多步误差 |
| 1687–1762 | 想象转移、传感更新、命令推进与事件失败 |
| 1763–1815 | student_pd_cost、branch_a_pd_cost 和学生得分 |
| 1816–1878 | _causal_alternating_reward 的 A/B 路径和保持掩码 |
| 1879–1919 | _p2_real_score，真实采集与想象分支对照 |
| 1920–1979 | _gae_targets、价值损失、Critic 输入和编译边界 |
| 1980–2055 | 归一化、学习率、指令梯度、镜像与 WM8 指标 |
| 2056–2139 | wm_update、合法起点和 Graphed 图封装 |
| 2140–2350 | actor_update 的起始批次、传感历史和分支选择 |
| 2351–2556 | 多步想象、航向递推、代价、价值上下文和自举 |
| 2557–2664 | 策略损失、梯度裁剪、有限性、腕部调度与指标 |
| 2665–2758 | critic_warmup_rollout 和 critic_update |
| 2759–2882 | 重置批次、课程、回放字段和传感缓冲配置 |
| 2883–2967 | _collect_core、采集图和深度读取 |
| 2968–3218 | collect_tri_step 的命令、动作、观测、标签和事件写入 |
| 3219–3312 | collect、cmd_update 与各阶段 Actor 图 |
| 3313–3378 | p2_gate_scores、评测探针与环境切换 |
| 3379–3508 | p2_stage_transition、record_p2_pass 和恢复状态 |
| 3509–3649 | 课程判定、记录原因及阶段 3 安全检查 |
| 3650–3899 | 旧门控与 eprobe 同步、异步执行 |
| 3900–3981 | 箱体权重标定、日志文件与列定义 |
| 3982–4072 | 检查点写入准备、教师门控、速率和统计容器 |
| 4073–4219 | 主循环采集和世界模型、策略、价值网络更新 |
| 4220–4310 | CSV、JSONL 指标来源、聚合口径与计时 |
| 4311–4421 | 课程证据、阶段切换、额外评测和保存条件 |
| 4422–4544 | 轻量和完整检查点、原子替换与写入收尾 |

### src/blinkmimic/env.py

| 行号 | 关注入口和职责 |
|---|---|
| 1–116 | 状态清理、仿真参数、make_scene_cfg、make_sim 和采样统计 |
| 117–206 | CommonDisturbanceSchedule、EvalDisturbanceAudit 及可配对的扰动摘要 |
| 207–381 | TrackingSim 初始化、关节断言、传感器、采样和延迟开关 |
| 382–503 | 自由体状态、箱体和杂物重置 |
| 504–602 | 学生课程、教师接触统计、重置概率与参考帧抽取 |
| 603–688 | reset、随机化、初始动作和静态关注权重 |
| 689–766 | reset_masked、step_tail_masked 的图内条件重置 |
| 767–830 | refresh、IMU 位点、observe 和配对扰动初始化 |
| 831–892 | 扰动尺度、推搡和外力 |
| 893–969 | step、step_core 的目标延迟、子步、奖励及 term/done/cut |
| 970–1001 | step_tail 处理回合结束和自动重置 |

### src/blinkmimic/carry_task.py

| 行号 | 关注入口和职责 |
|---|---|
| 1–111 | CarryStudentTask 初始化、箱底、直立与失败检查 |
| 112–186 | local_termination、stop_safety 和 student_tracking |
| 187–235 | 跟踪上限、reward_caps、soft_scale 和薄桌板距离 |
| 236–330 | reward 的阶段掩码、参考项、姿态稳定和停止代价 |
| 331–420 | 速度命令、任务奖励、姿态高斯、上限和奖励混合 |
| 421–439 | physical_success 的阶段终点判据 |
| 440–563 | CarryPhysicalStats 统计量、参考和重置 |
| 564–621 | 负载 05、双脱手、短暂再抓取和事件记录 |
| 622–698 | add 的逐帧更新及安全与物理失败锁存 |
| 699–786 | 起箱失败分类与负载统计汇总 |
| 787–839 | _audit_frame 和 safety_summary，穿透与双腕接触分母 |
| 840–914 | LocalTrackingLimits、UnifiedFiveTaskStats 初值与抓取跟踪 |
| 915–1001 | 参考和指令误差、速度滞后、逐帧更新 |
| 1002–1076 | scores 和 summary，P、T、Y、C_S2 与失效原因 |

### src/blinkmimic/tri_training.py

| 行号 | 关注入口和职责 |
|---|---|
| 1–78 | UnifiedCommandGradients、命令参数分组与优化器校验 |
| 79–204 | 上下文切片、输入层重映射、教师热启动 |
| 205–269 | 继承 P2 世界模型、准备 Critic 与冻结教师 |
| 270–330 | 多步误差、潜变量损失、自然校准、模式锚点和事件损失 |
| 331–451 | TriLatentUpdates 初始化、参数完整性与梯度分组裁剪 |
| 452–509 | 不同策略变体的想象单步与动力学动作路由 |
| 510–561 | 因果策略、阶段 2/3 BPTT 与观测重新编码 |
| 562–648 | direct_window、潜变量目标和诊断特征 |
| 649–738 | 失败头、深度监督和独立感知更新 |
| 739–824 | 指令监督、相对根、标签、尺度校准与深度相似度 |
| 825–899 | fit_cmd 的采样、等变、损失分解和命令梯度 |
| 900–1057 | record_stage 与 fit，回放重要性、接触与多步预测 |
| 1058–1073 | clean_windows 清理无效位置 |

### tools/test_tri_latent.py

| 行号 | 关注入口和职责 |
|---|---|
| 1–268 | 入口函数抽取、check_networks 和扩展网络 |
| 269–509 | 回放、直接本体输入与影子分支梯度 |
| 510–727 | 教师采集、几何镜像、本体与深度、辅助几何目标 |
| 728–984 | 命令更新、尺度校准和旧检查点兼容 |
| 985–1142 | 影子回放、训练域与初始门控夹具 |
| 1143–1524 | 部署门控反例、预算、迁移与 P2 控制器 |
| 1525–1763 | WM8、M3、想象 DAgger 和结构延迟雅可比 |
| 1764–1921 | 因果交替、教师 dropout 和相对根更新 |
| 1922–2185 | 回滚、命令辅助头及阶段切换 |
| 2186–2415 | 片段末尾、阶段 2 级内安全和阶段 3 周期复核 |
| 2416–2683 | 快速探针、原始动作有限性与负载 05 安全 |
| 2684–2943 | 学生评估、交替梯度、奖励和回放 |
| 2944–3227 | 奖励上限、落地放置、P0 接触与 P1 几何监督 |
| 3228–3540 | 重置回退、腕部几何、梯度分组和第 3 级修复 |
| 3541–3814 | 阶段 3 编译梯度与 10 维指令 |
| 3815–4079 | 优化器步数、指令恢复、学习率和动量隔离 |
| 4080–4407 | 教师、预设、热启动和零速站立 |
| 4408–4654 | 传感回放、部署 Actor 图和域随机化 |
| 4655–4981 | 命令行、杂物、相机以及测试包装函数 |
| 4982–5211 | 学生 Critic 归一化、课程掩码、起点和门控渐变 |
| 5212–5360 | 安全审计与主测试入口 |

## 复核证据和报告发现

完整训练仓库保留在本机。仅凭本分支即可检查参数、逻辑、分区和快照统计。
重新提取需要能读取原始 logs、results 和 deploy/models 的本地环境。
在本分支根目录使用含项目依赖的解释器，执行以下命令。

```bash
python scripts/build_gemini_evidence.py --source ../Latent_DAgger
```

提取器只向本分支的 ai_review_evidence 写出五个文件。
模型检查使用 CPU 和受限的 weights_only 读取，ONNX 另执行固定合成输入。
采样截止点会随源训练进度改变。比较两份报告时核对 saved_at、iteration 和 SHA-256。
CSV 中的空白表示缺失或不适用。没有记录的子奖励占比和逐更新裁剪率应保持未知。
报告发现时给出相对路径、函数或行号、触发条件、观察到的指标和影响范围。
如证据只能支持相关性，请列出仍未排除的训练长度、数据划分或闭环随机性因素。
区分可从代码确认的问题、日志已出现的故障，以及仍需实验验证的假设。
