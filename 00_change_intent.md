# Joint16 V2 步态与 ABCD 零速驻留 · gemini-round-2 · main 2fa614d45d71 · 源码 7a87a4639b76

对照 `gemini-round-1`（`f870f8e950f6f080b959dd2555d31484365b122a`），本次增量包含 24 个文件。审查锚点 `7a87a4639b76665bbb235ad62897e67cd7d79170` 记录当前源码，包含未提交和新增文件。`main` 基线为 `2fa614d45d7148f8c5bd9d6bdc655466816d30c6`。本次只发布 codediff 与 [trainlog](https://github.com/EchoXuK/Latent_DAgger/tree/trainlog)，远端 geminicheck 仍为上一轮。应用 01 需使用上一轮源码，02 给出累计统计及训练预设变化。

## 1 · 缓解贴地小碎步

- `mdp.py` 与 `box_carry.py` 在 01–03 为双膝和双踝增加向上 0.055 m 的跟踪免罚区。场景有箱时不再单独计足位奖励，归一化上限随有效正奖励变化。02 和 04 的腿部终止判定保留高度，忽略水平相位误差。
- `tri_training.py` 将 Joint16 下一状态的脚接触边际传入教师奖励。`carry_task.py` 的学生奖励复用相同的运动学项。防滑使用停止梯度的接触权重、0.18 m/s 核宽和 0.6 权重。01–03 的摆脚目标为踝心 0.090 m，教师用参考速度，学生用因果指令。04 保留接触相位，05 和在线急停关闭摆动净空与相位项。
- 本轮采用无状态方案。没有引入滞空递推、回放字段或 Critic 扩维。手箱抓持和腕部过载奖励沿用原有设计。`tools/test_sugar_gait.py` 覆盖梯度和分段条件。

## 2 · 区分制动、停稳和驻留漂移

- `src/g1_stand/__init__.py` 统一训练评测、40 秒评测与部署测试的判据。A/B 原地站立在第 50 帧固定锚点，C/D 行进切零后以首段连续 15 帧静稳确定停稳时刻。测量过渡位移、偏航、锚后最大漂移与末 100 帧 RMS。仅评测延长 C/D 零速回放至 180 步。
- `carry_task.py`、`carry_gate.py` 和 `evaluate.py` 将驻留判据接入 T_B、Y 和排名。Stage 2 的有箱 05 物理门槛保留原始 299 步口径及 0.75 阈值。通过该门槛不能说明已达到驻留标准。
- `scripts/presets.sh` 和 `scripts/train.sh` 启用连续零速奖励 0.7、静态相对根姿态正则 0.05 和在线保持 180 步，关闭旧零速奖励。`cmd_gen.py` 与 `online_cmd.py` 抑制零速姿态抖动并覆盖 0.70–0.785 m 站高。制动和驻留核按有无箱区分。
- `deploy/controller/zero_lock.py` 用双足接触、足部正运动学和惯导偏航确认 300 ms 静稳。速度死区后叠加限幅纠偏，运动指令或模式切换解除锁定。静态代码审查不能替代新学生的闭环验证。

## 3 · 对照实验

[教师 8000](https://github.com/EchoXuK/Latent_DAgger/tree/trainlog/current_round/logs/teacher_joint16_v2_sugar_s0) 和 [学生 8500](https://github.com/EchoXuK/Latent_DAgger/tree/trainlog/current_round/logs/alternating_p2_deploy_v2_sugar_abcd_s0) 都启用 `sugar_gait` 和 32 步想象。先训练教师，再加入 ABCD 修复训练学生。教师 8000 的配对数据只比较两版教师。学生需区分 6750 全库晋级、阶段三 192 段抽样排名和 8500 最终训练窗口。

请重点核对接触梯度与静止掩码、C/D 追加帧是否影响旧物理门槛、排名时的安全条件，以及双足共同滑移时足部里程计的局限。没有新学生的训练后全库或实机验收结果。
