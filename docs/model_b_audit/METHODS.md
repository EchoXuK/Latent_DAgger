# Model B 跟踪审计方法与复现

[返回结论](README.md) · [交互看板](index.html) · [测量文件](measurements.zip)

## 1　证据范围与阅读路线

本工程将 G1 和箱体作为同一个受控场景，教师与学生是同一机器人可选择的控制分支。当前训练入口、模型变体和分支由 [args.json](../../logs/model_b_alternating_10d_2h_s0_20261216_1352/args.json) 确定。父目录下的其他算法仓库没有参与本次对照。审计覆盖这次 Model B 的实际执行路径，未评审其他变体或展示视频。

| 阶段 | 目标 | 需要阅读的文件 | 预期产物 |
|---|---|---|---|
| 0 | 锁定实验 | `args.json`、`start.sha256`、权重、manifest | [来源指纹](sources.sha256) |
| 1 | 区分正常、保持、特权分支 | `evaluate.py`、`carry_gate.py`、四份评估 JSON | [逐条联表](clips.csv) |
| 2 | 重建失败与完成判据 | `mdp.py`、`carry_task.py`、`env.py` | [首败清单](failures.csv) |
| 3 | 区分机器人偏航和局部箱位变化 | `motion.py`、`box_carry.py`、`cmd_gen.py`、`tri_latent.py` | [干预表](probes.csv) |
| 4 | 验证监督、采样与预测误差 | `train.py`、`tri_training.py`、`buffer.py`、`alternating.py`、`networks.py` | [预测误差](world.csv)、[趋势](trend.csv) |
| 5 | 同协议配对复核 | 三个审计工具、原始复测 CSV | [差异区间](paired.csv)、[决策建议](README.md) |

## 2　控制与学习链路

初读时可以沿图的中间路径看一个动作如何生成。训练时另有真实接触和参考信息产生学习信号。部署时策略只执行下图中从本体、相机和高层指令到动作的学生分支。

```mermaid
flowchart LR
  Ref["参考动作与场景"] --> Cmd["10 维指令生成"]
  Ref --> Priv["未来 10 帧与箱体特权信息"]
  Sim["MuJoCo Warp 真实仿真"] --> Body["10 帧本体"]
  Sim --> Cam["深度图"]
  Cam --> Depth["64 维视觉表示"]
  Sim --> Priv
  Body --> B["命令编码器与相对旋转预测"]
  Depth --> B
  Cmd --> B
  Priv --> A["A 特权编码器"]
  A --> Actor["当前 Actor"]
  B --> Actor
  Body --> Actor
  Depth --> Actor
  Actor --> PD["29 维位置指令"]
  PD --> Sim
  Sim --> Replay["回放缓冲"]
  Replay --> WM["世界模型拟合 8 步"]
  WM --> Imag["想象 32 步与价值引导"]
  Imag --> Actor
  Priv --> Teacher["冻结教师与监督目标"]
  Teacher --> B
  Teacher --> Imag
  Ref --> Judge["严格阈值与物理任务并行计分"]
  Sim --> Judge
```

### 执行路径索引

| 重要性 | 模块、类和方法 | 本次核查的接口 |
|---|---|---|
| 核心 | [train.py](../../src/blinkmimic/train.py#L470) · `collect_tri_step`、`actor_update`、`critic_update`、`check_alternating_gate` | 师生概率、控制、回放、优化器和评估 |
| 核心 | [env.TrackingSim](../../src/blinkmimic/env.py#L112) · `reset_probabilities`、`sample_frames`、`reset`、`observe`、`step_core`、`step_tail` | 随机重置、物理步进和难例更新 |
| 核心 | [mdp.MDP](../../src/blinkmimic/mdp.py#L134) · `obs`、`reward`、`termination`、`soft_termination`、`critic_features` | 观测、训练评分、严格边界及价值输入 |
| 核心 | [carry_task](../../src/blinkmimic/carry_task.py) · `CarryStudentTask.failure/reward/physical_success`、`CarryPhysicalStats.add` | 物理判定及与严格判定的差异 |
| 核心 | [tri_latent.TriLatentPolicy](../../src/blinkmimic/tri_latent.py#L222) · `encode_cmd`、`student_actor_body`、`actor_from_priv`、`command_encoded`、`forward_deploy` | 学生剥离特权、旋转头、共享 Actor |
| 核心 | [tri_training.TriLatentUpdates](../../src/blinkmimic/tri_training.py#L101) · `fit`、`fit_cmd`、`_causal_alternating_step` | 真实监督与想象中教师标签 |
| 核心 | [networks](../../src/blinkmimic/networks.py#L84) · `WorldModel.step_carry/step_depth`、`Critic.forward`、`evaluation_weights` | 物理、接触、预测深度、价值和 EMA |
| 核心 | [buffer.py](../../src/blinkmimic/buffer.py#L199) · `prepare_command_sampling`、`sample_commands`、`starts_at` | 命令监督与想象起点使用的不同样本 |
| 核心 | [alternating.py](../../src/blinkmimic/alternating.py#L88) · `GateController.schedule/due/observe`、`imagined_dagger`、`cmd_domain_exit` | 课程、晋级、域标记 |
| 重要 | [cmd_gen.CommandLib](../../src/blinkmimic/cmd_gen.py#L100) · `lookahead_continuous`、`sample_cmd`、`_training_velocity` | 指令时序、保持与噪声 |
| 重要 | [box_carry.CarryMotionLib](../../src/blinkmimic/box_carry.py#L96)、[motion.MotionLib](../../src/blinkmimic/motion.py#L22) · `goal`、`ref_state` | 训练集、全局帧索引、未来目标 |
| 重要 | [carry_camera.CarryCamera](../../src/blinkmimic/carry_camera.py#L221) · `contacts`、`eval_depth`、`images` | 深度与物理接触的取值时间 |
| 辅助 | [kinematics.Kinematics.forward](../../src/blinkmimic/kinematics.py#L73)、[carry_reset.CarryResetNoise](../../src/blinkmimic/carry_reset.py#L161)、[wrist_replay.WristReplay](../../src/blinkmimic/wrist_replay.py) | 身体点 FK、重置扰动和腕部样本加权 |
| 工具 | [evaluate.evaluate](../../src/blinkmimic/evaluate.py#L141)、[carry_gate.CarryGateProbe](../../src/blinkmimic/carry_gate.py#L45) · `_reset`、`_predict`、`_simulate`、`_run_chunks`、`run` | 全库评估与门控分批 |
| 工具 | [audit_model_b.py](../../tools/audit_model_b.py)、[audit_model_b_world.py](../../tools/audit_model_b_world.py)、[summarize_model_b_audit.py](../../tools/summarize_model_b_audit.py) | 独立诊断，在原始日志目录以外落盘 |

### 仿真、观测与终止

- 单机器人部分可观测控制。仿真状态包括根部和箱体世界位置、姿态、线角速度、29 个关节位置与速度。目标帧、上一动作、随机化参数、历史和指令状态也影响后续决策。一个环境内只执行一个动作，切换 A/B 在重置时抽样，想象按轨迹抽样。[mdp.py L20–84](../../src/blinkmimic/mdp.py#L20) · [train.py L1227–1234、L1705–1728](../../src/blinkmimic/train.py#L1705)
- [G1 搬箱 MJCF](../../data/g1_carry/g1_29dof.xml) 经 [task_robot 和 scene_entities](../../src/blinkmimic/box_carry.py#L43) 装配。自由箱质量 2 kg，默认摩擦 `1 .005 .0001`，接触维数 4。两支撑板半尺寸 `0.2,0.2,0.01` m。按片段改箱体半尺寸并计算均质长方体惯量，支撑板写到 mocap 坐标。[env.py L237–257](../../src/blinkmimic/env.py#L237)
- 50 Hz 控制，4 个 5 ms 子步。模型构造时设置 Euler，`make_sim` 给仿真器的配置为 implicitfast、pyramidal、Newton，未额外读取运行时最终 integrator。29 个内置位置执行器含电机惯量、刚度、阻尼和力矩限制。动作截到 ±20，目标为默认角加随机偏置加各关节尺度乘动作。[env.py L64–95、L506–525](../../src/blinkmimic/env.py#L506) · [g1_constants.py L62–138](../../src/blinkmimic/g1/g1_constants.py#L62)
- 训练随机采样 1 秒分箱内的参考起点，重置用碰撞检查并扰动，平面位移最大 ±2 cm、横滚俯仰和关节扰动最大 ±0.04 rad。学生阶段的重置概率上下限按五类依次为 17–24%、36–46%、24–30%、6–9%、7–8%，这些是重置比例约束，不能当作帧占比。[env.py L259–358](../../src/blinkmimic/env.py#L259) · [carry_reset.py L11–81、L202–239](../../src/blinkmimic/carry_reset.py#L11)
- 本体每帧 29 关节偏角、29 速度、3 角速度、3 重力分量、29 上一动作。网络有运行归一化，深度为 18×32，指令只标准化六个连续分量。A 有 24 维箱体与支撑物特征，加 881 维未来目标，经编码得 256 维表示。Actor 输入为 10×99+64+256＝1,310。真实世界传感器漂移和状态估计精度未绑定到本审计数据。[tri_latent.py L230–278、L305–359](../../src/blinkmimic/tri_latent.py#L230) · [networks.RunningNorm](../../src/blinkmimic/networks.py#L25)
- `step_core` 分别计算 `term` 和 `timeout` 后取并集 `done`。片尾或训练步限属于截断，评估步限被设到极大值。训练重置统计对非失败回合用均值补回报。想象则将剩余可用步数之后的奖励屏蔽，最后可用步将终止概率置 1。评估从各片头开始、无域随机化和训练噪声，`failed_eval` 只累计首次严格失败。物理指标另有活动掩码。[env.py L498–588](../../src/blinkmimic/env.py#L498) · [train.py L1306–1324](../../src/blinkmimic/train.py#L1306)

### 训练目标和术语

1. **WM** 是可微世界模型。P2 从无全局航向的状态特征、动作、仿真参数和相对箱体特征预测物理增量、双足与双腕接触，另用残差网络预测深度潜变量。回放 320 步×4,096 环境，批量 2,048，窗口 8 步。损失含归一化物理误差、0.3 倍接触损失和潜变量损失。交替训练中该路径的重建项为零，深度和特权编码器冻结。[networks.py L169–176、L252–258、L329–334](../../src/blinkmimic/networks.py#L252) · [tri_training.py L495–575](../../src/blinkmimic/tri_training.py#L495)
2. **Actor** 用短时可微想象优化。`J` 是折扣和软生存率加权的 32 步奖励之和，加末端价值自举。`critic` 使用仿真状态、参考误差、环境参数和目标，B 价值分支额外读指令。目标用 GAE 递推，γ＝0.99、λ＝0.95，价值误差为有效样本均方差。每组设置 5 次 WM 更新、1 次 Actor 更新，策略和 WM 使用 MuonAdam，价值使用 Adam。[objective.py](../../src/blinkmimic/objective.py) · [train.py L502–619、L953–975、L1293–1376、L1462–1515](../../src/blinkmimic/train.py#L953)
3. **DAgger** 在此实现中包括学生访问的真实状态上的教师监督和想象动作模仿。真实指令损失为潜变量标准化平方差加 0.25 倍余弦距离、8 倍动作 MSE、0.25 倍辅助损失及 2 倍旋转 MSE。阶段 3 Actor 损失是 `−mean(J)+0.15×imagined_dagger`。后项按关节求均值、按时间求和，并非每步 RMS。阶段 3 保留冻结教师，不再用 A 分支锚定损失。[tri_latent.py L89–110](../../src/blinkmimic/tri_latent.py#L89) · [tri_training.py L367–389、L446–492](../../src/blinkmimic/tri_training.py#L446) · [alternating.py L244–266](../../src/blinkmimic/alternating.py#L244)
4. **奖励**中参考身体位置、姿态、线速度、角速度分别按误差平方的负指数给分，根位置和旋转各乘 0.5。训练额外脚位 0.5、箱位 1.5、箱姿 1.2、箱线速度和角速度各 0.5。B 按正文的混合方式另加持稳、平面速度、转速、姿态和阶段技能，正则包含动作变化 −0.05、关节软限 −2 与接触防滑。默认评估权重不同，归一化回报不能和训练日志直接比。[mdp.py L40–65、L197–263](../../src/blinkmimic/mdp.py#L197) · [train.py L474](../../src/blinkmimic/train.py#L474) · [carry_task.py L52–146](../../src/blinkmimic/carry_task.py#L52)
5. **EMA** 是策略参数和缓冲量的指数移动平均，系数 0.995。本次 `pi` 是用于评估的权重，`pi_live` 是在线权重。`live_a` 表示当前策略的特权路径，与 `--online` 是两个不同选项。[train.py L1099–1105、L1926–1931、L2824](../../src/blinkmimic/train.py#L1926) · [networks.py L463–468](../../src/blinkmimic/networks.py#L463)

## 3　复现

从仓库根目录执行，先按[项目说明](../../README.md)安装依赖并拉取权重。本次环境为 Python 3.12、Torch 2.10.0+cu128、MuJoCo 3.11.0、Warp 1.14.0。GPU 步进采用项目中的 MuJoCo Warp 和 mjlab。以下命令只读原始记录，新文件写至临时目录。

### 只重算统计与看板

```bash
run=logs/model_b_alternating_10d_2h_s0_20261216_1352
out=$(mktemp -d)
sha256sum --check docs/model_b_audit/sources.sha256
.venv/bin/python tools/summarize_model_b_audit.py --run "$run" \
  --raw docs/model_b_audit/measurements.zip --out "$out"
```

统计使用 `pandas` 和 `numpy`。反馈的 CPU 单元测试可单独执行 `PYTHONPATH=src .venv/bin/python tools/test_model_b_audit.py -v`，覆盖 8 帧时序、符号、限幅和局部模式重置。需要同一工程的原始 JSON、CSV、权重及源文件才能核验来源。无需 GPU 重算。看板本身可离线打开，不会发起网络请求。原始文件不随报告复制，哈希清单覆盖启动清单的 38 个文件、主运行关键输入、主评估、趋势 JSON 及 manifest，没有逐一哈希 1,036 个 NPZ。

### 重新跑推理和仿真对照

下列命令用当前可见的第一张 GPU。默认给出与本次相同的分组。门控按长度降序，最长 32 条单独运行，余下按 512 分批。持箱单项则按 manifest 排序后的 501 条原顺序同时运行。所有推理均禁用梯度。两组全库对照顺序有意相反，以检查次序敏感性。

```bash
run=logs/model_b_alternating_10d_2h_s0_20261216_1352
out=$(mktemp -d)
export PYTHONPATH=src OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
"$py" -m blinkmimic.evaluate --run_dir "$run" --ckpt "$run/last.pt" \
  --seed 0 --eval_branch student --pair_details --output "$out/official_repeat.json"

for modes in "base repeat xy yaw xy_yaw true_rel" \
             "true_z live_a vel40 post10 hold vel10 online" \
             "gyro gyro_repeat gyro_bias gyro_hold" \
             "sync sync_repeat sync_bias sync_hold"
do
  "$py" tools/audit_model_b.py --run "$run" --output "$out/probes" --modes $modes
done
"$py" tools/audit_model_b.py --run "$run" --output "$out/probes" --full --modes sync base
"$py" tools/audit_model_b.py --run "$run" --output "$out/probes" --full --modes repeat sync_repeat
"$py" tools/audit_model_b_world.py --run "$run" --output "$out/wm.csv"
"$py" tools/summarize_model_b_audit.py --run "$run" --raw "$out" --out "$out/report"
```

正式基线数字取已有 `eval_student_full.json`，上面 `official_repeat.json` 是可选的新的独立复测，不被自动替换成基准。`evaluate.py` 的分支默认是教师，复现 B 必须显式指定 `--eval_branch student`。程序中 `teacher_openloop` 的文件名并不代表学生闭环。GPU 重跑可能改变临界样本结果。本次有两次仿真进程被外部终止，原因未确认。重试补齐了所有分支，统计仅使用完成一整批且检查通过的 CSV。

### 数据字典和边界

| 文件 | 字段和解释 |
|---|---|
| [clips.csv](clips.csv)、[failures.csv](failures.csv) | `clip_id` 从 0 开始。`student_full/live_a/teacher_openloop/student_hold` 为原始严格通过位，1 表示通过。`bits/step` 为原始学生首败位和首败步，成功为 0 和 −1。`gate_*` 为历史相同权重分批结果，`late_passes_of_6` 为最后三轮各两次的通过数。`full_*_track/physical` 是本次全库复测 |
| [trend.csv](trend.csv) | 每轮单次统计。`_b` 表示另一次相同种子复测，非另一个模型。`carry_long` 为 >500 帧的持箱严格通过数 |
| [probes.csv](probes.csv) | `full_` 用于门控分批的全库复测，其余均为单批持箱。`track_only` 和 `physical_only` 排除双通过。`pos_only/ori_only/simultaneous` 为首败位 16、32、48 的条数。单项下 `long_track` 分母 111 |
| [paired.csv](paired.csv) | `gain/loss` 为严格配对的变好、变坏数。`paired_mean` 每条先平均两次，故为平均分发生变化的条数。`delta_pp/lo_pp/hi_pp` 用百分点。区间按录像编号整组有放回重采样，保留每组的条数权重，随机种子 7704 |
| [measurements.zip](measurements.zip) 内 `probes/*.csv` | 共 21 次持箱单项和 4 次全库结果。单项的无步号后缀误差取首败或末帧。`box09/16/20_step` 为首过指定厘米数的步号。`*_50` 等是固定时刻观测。−1 表示未触发或未观测到。长度按帧，首帧之后的第一个转移为第 1 步 |
| 同一压缩包内 `wm.csv` 及 [world.csv](world.csv) | `start` 为起点已走步数，`init_*` 为初态相对参考，`hat_heading_abs` 为预测参考方向绝对误差。`replay_*` 和 `closed_*` 比较预测与 MuJoCo。`*_max_box` 为这条路径窗口内相对参考的最大箱位误差。长度单位 m，角度 rad。项目 `rot_angle_sq` 对反余弦限幅，零误差附近约有 0.0014 rad 下限。`wrist_brier` 为两腕接触概率与对应标签的平均平方差 |

### 覆盖检查

| 项目 | 结论与证据 |
|---|---|
| 环境、物理、重置、动作、观测、奖励、终止与截断 | 已核对本次路径，见第 2 节和正文第 1、3 节。无多机器人协同 |
| 学生信息边界、监督、时序、课程与门控 | 已审阅代码并做输入替换。训练改动收益尚未验证 |
| 同权重闭环与 WM 分步误差 | 已实测。只对持箱做输入分解与 32 步世界模型对照。全库验证转速反馈 |
| 评价口径、哈希与逐条索引 | 以 1,036 条片名、阶段、帧数对齐，原始指标与独立分批分开 |
| 训练干预、真实机器人、未见录像、不同训练种子 | 未做。报告的区间不能代替这些实验 |
