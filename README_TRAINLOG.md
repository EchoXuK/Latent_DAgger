# SUGAR 教师 8000 与 ABCD 学生 8500

gemini-round-2 · main 2fa614d45d71 · 源码 7a87a4639b76 · [本轮修改意图与增量](https://github.com/EchoXuK/Latent_DAgger/tree/codediff) · [上一轮摘要](history_ledger/round_01_summary.md)

**训练终点是学生 8500。阶段三已记录的三次抽样中，7750 的排名最高。** 8500 只有训练窗口和检查点，最后一次抽样门控在 8250。现有结果无法证明 8500 已通过 ABCD 驻留或部署验收。

## 两次正式训练

| 运行 | last.pt 轮次 | 末次完整窗口 | 仿真步数 | WM 损失 | 策略梯度范数 | 仿真奖励 | nonfinite |
|---|---:|---:|---:|---:|---:|---:|---:|
| [教师](current_round/logs/teacher_joint16_v2_sugar_s0) | 8000 | 8000 | 41,222,144 | 0.603293 | 4.45399 | 0.82596 | 0 |
| [学生](current_round/logs/alternating_p2_deploy_v2_sugar_abcd_s0) | 8500 | 8500 | 43,782,144 | 0.459963 | 4.07754 | 0.555824 | 0 |

- [教师参数](current_round/logs/teacher_joint16_v2_sugar_s0/args.json) 和 [学生参数](current_round/logs/alternating_p2_deploy_v2_sugar_abcd_s0/args.json) 均记录 `sugar_gait=true`、`horizon=32`、`contact_reward=0.6`、种子 0 和 4096 个环境。教师先完成步态训练，学生从其 `full_I008000.pt` 启动。该文件与教师 `last.pt` 的 SHA-256 相同。
- 学生启用 ABCD 修复。在线急停保持 180 步，连续稳定奖励权重 0.7，静态相对根姿态正则权重 0.05，旧零速奖励权重为 0。教师的 100 步与 0.0 是之前的配置。训练阶段和奖励不同，仿真奖励不能直接比较。
- 两次训练分别收录 [80 个教师窗口](current_round/logs/teacher_joint16_v2_sugar_s0/train_log.csv) 和 [102 个学生窗口](current_round/logs/alternating_p2_deploy_v2_sugar_abcd_s0/train_log.csv)。所有训练窗口的 nonfinite 计数均为 0。学生 depth_geometry.csv 仅有表头。
- [检查点索引](current_round/checkpoints.json) 和 [文件摘要](current_round/model_SHA256SUMS) 给出 6 个文件的轮次、步数、字节和 SHA-256。权重、部署图、原始轨迹及视频保留在本机。

## 学生阶段与驻留结果

[54 条门控记录](current_round/logs/alternating_p2_deploy_v2_sugar_abcd_s0/alternating_gate.jsonl) · [门控时间表](current_round/student_gate_timeline.csv) · [1800 轮预热门控](current_round/logs/alternating_p2_deploy_v2_sugar_abcd_s0/deploy_gate_eval_001800.json) · [控制台日志](current_round/logs/alternating_p2_deploy_v2_sugar_abcd_s0/stdout.log)

1700 轮进入 Stage 1.5，1800 轮进入 Stage 2。3000、3900 和 4650 轮均从第 3 档退到第 2 档。对应 a_drop 为 1.883、1.883、1.563 个百分点，超过 1.5 个百分点阈值，评测规模依次为 1062、1062、192 段。6750 轮在 1062 段上通过晋级，unified_loaded05_passed 为 14/16，student_tracking_success 为 69.59%。该有箱物理门槛沿用原始 299 步口径。

下面取 `metrics.five_task_score` 的安全率与 mean_Y，A–D 为 `metrics.five_tasks.stand_by_kind` 的 T_B 通过数和样本数。A/B 为无箱和有箱静站，C/D 为无箱和有箱刹停。门控时间表的空单元格表示该次没有对应字段。

| 轮次 | 抽样段数 | 安全率 | mean_Y | A | B | C | D | 安全门槛 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 7250 | 192 | 92.71% | 0.54461 | 0/12 | 3/12 | 0/4 | 3/4 | 通过 |
| 7750 | 192 | 92.19% | 0.57306 | 0/12 | 4/12 | 3/4 | 3/4 | 通过 |
| 8250 | 192 | 88.54% | 0.55472 | 0/12 | 5/12 | 1/4 | 2/4 | 未通过 |

7750 轮的 A 类仍为 0/12。上述抽样不能替代最终权重的全库评测。未把既有 V2 学生的离线评测或部署图归到本轮学生。

## 教师步态对照

[两版 8000 教师的配对口径](current_round/results/teacher_sugar_8000_vs_v2_8000/comparison/README.md) · [汇总表](current_round/results/teacher_sugar_8000_vs_v2_8000/comparison/summary.csv) · [两次教师训练窗口](current_round/results/teacher_sugar_8000_vs_v2_8000/comparison/training.csv)

已有 1062 段教师配对结果中，02 持箱行走的双脚平均峰值净空从 1.77 cm 增至 2.84 cm。全库物理完成从 740 段降至 727 段。该对照使用本次 SUGAR 教师和旧 V2 教师。对照清单中的源码摘要来自当时的分析，早于学生 ABCD 修复。

## 来源与完整性

本轮本地审查锚点 `7a87a4639b76665bbb235ad62897e67cd7d79170`，main `2fa614d45d7148f8c5bd9d6bdc655466816d30c6`，增量起点 `gemini-round-1`。锚点记录打包时的源码。远端 geminicheck 保持第 1 轮。V2 工作区缺少 `scripts/parent_folds_v3.json`、`results/p56_v3`、`results/p56_v3_r2` 和 V3 fixture 原件，沿用 V2 训练记录格式，未生成 V3 五件套。

[原件索引](current_round/record_index.csv) 收录 19 份训练记录和 12 份教师对照及片单原件。使用 UTF-8 和 LF，训练记录中的仓库绝对路径改为相对路径，隐去本机主目录。按 `published_files_in_order` 以 `|` 分割文件名，依序连接各卷，CSV 从第 2 卷起去掉重复表头。按 `published_sha256` 校验还原文本。两份日志中的教师运行名和学生运行名均以目录为准。

<!-- command -->
## 生效参数出处

任务已经退出，以下命令片段按各自 args.json 摘录，仅供识别运行。完整参数与默认值差异见各运行目录的 effective_args_diff.json。

```sh
python -m blinkmimic.train --log_dir logs/teacher_joint16_v2_sugar_s0 --task box_carry --policy_mode tri_latent --tri_variant direct_body_p2 --num_envs 4096 --iterations 8000 --seed 0
python -m blinkmimic.train --log_dir logs/alternating_p2_deploy_v2_sugar_abcd_s0 --task box_carry --policy_mode tri_latent --tri_variant direct_body_p2 --num_envs 4096 --iterations 8500 --seed 0
```
