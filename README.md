# Latent DAgger · G1 搬箱教师

本分支单独保存三组教师的核心实现、运行参数、训练所需的 G1 资产与参考动作、最终权重和配对评测摘要。三组均使用 4096 个并行环境、`deploy_v1` 随机化和训练种子 0。

| 教师 | 轮次 | 起点与预热 | 接触预测与采样 |
|---|---:|---|---|
| [old](teachers/old) | 8000 | 原始 2h 教师热启，WM 预热 200 轮 | 脚部四模式、左右腕独立预测，`importance` |
| [v3a](teachers/v3a) | 3500 | old 热启，冻结编码骨干，WM 预热 400 轮并通过门控 | 脚部四模式、腕部四态联合预测，`importance` |
| [joint16](teachers/joint16) | 8000 | 从头训练，WM 预热 400 轮 | 双脚和双腕联合 16 态，`joint_importance` |

v3a 与 Joint16 使用结构性动作延迟、双手抓持保持奖励和腕部 PD 惩罚。Joint16 用接触模式概率融合机器人与箱体共 82 维动力学增量。回放窗口采样时，均匀、接触模式和接触转换三个分布的混合比例为 50%、25%、25%，损失应用重要性权重。实现见 [世界模型](src/blinkmimic/networks.py)、[采样](src/blinkmimic/joint_replay.py)、[教师奖励与门控](src/blinkmimic/teacher_route_a.py) 和 [训练循环](src/blinkmimic/train.py)。

## 查看结果

[配对对比表](teachers/paired_3x.csv) 仅列出上述三个快照。全长评测使用 `augmented_zero_stand_v2` 的 train 划分，1062 段动作各重复 3 次，每个工况 3186 回合。评测种子与共同扰动种子均为 42。这些是训练动作上的表现，不能据此判断对新动作的泛化能力。

- `clean` 关闭随机化，`mass13` 启用自身随机化并将箱体质量限制为 1–3 kg，`deploy_v1` 使用原始训练随机化。
- 5 ms 腕部力矩审计覆盖 `02_carry_move` 和负重 `05_zero_stand`，使用 1–3 kg 箱体。表中空值表示原评测未记录该指标。
- 各目录中的 `evaluation.json` 保留分阶段、跟踪、物理成功率、手腕接触、安全及力矩摘要。配对校验使用动作顺序、初始随机化和扰动向量序列的 SHA-256 摘要。
- `train_log.csv` 与 `tri_metrics.csv` 是训练曲线。另存 v3a 预热门控和 Joint16 回放统计。未存逐帧轨迹、逐回合明细、终端日志或中间快照。

## 环境与自检

建议在 Linux x86-64 上使用 Python 3.12、uv 和 Git LFS。保留仓库中的相对符号链接，两套动作清单共用第 01–04 段。训练和全长复评需要 NVIDIA GPU。

```bash
git lfs install --local
git lfs pull
uv sync --locked --python 3.12
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 .venv/bin/python -m unittest tools.test_joint16 tools.test_teachers
```

## 复评和训练

在仓库根目录运行。选择单张可用卡，共享集群按本地规则登记。示例使用 GPU 0。可将名称换成 `old`、`v3a` 或 `joint16`，附加 `--dry-run` 可仅打印命令。输出写入新的 `logs/<名称>_<操作>` 目录，也可以用 `--out` 指定新目录。

```bash
GPU_ID=0 .venv/bin/python scripts/teacher.py eval joint16
GPU_ID=0 .venv/bin/python scripts/teacher.py train joint16
GPU_ID=0 .venv/bin/python scripts/teacher.py train v3a
GPU_ID=0 .venv/bin/python scripts/teacher.py train old --base logs/direct_body_p2_2h_s0/last.pt
```

评测默认读取对应的归档权重，指定 `--ckpt` 可复评新训练的模型。重新训练 old 需要额外的 [2h 初始权重](https://github.com/EchoXuK/Latent_DAgger/blob/c818047e53de8db594eab6d980c7f1179aa052bd/logs/direct_body_p2_2h_s0/last.pt)，该文件只存在于原仓库历史，本分支没有复制。旧教师使用第一版零站立动作，v3a 和 Joint16 使用 v2。旧教师还保留原始 1.2 小时上限，机器速度会影响实际完成轮数。

每组只有一份 Git LFS `weights.pt`，保留正式评测的 EMA 策略、世界模型、解码器、Critic、失败预测头及所需布局。支持正式复评和兼容架构的热启。未保存在线策略副本、优化器或完整训练控制状态，不能用来精确 `--resume`。模型参数未经量化。原检查点与归档文件各自的 SHA-256 见 `provenance.json`。共享训练与仿真模块保留原有依赖，实验入口和结果只提供表中三组。

原项目的授权与引用信息见 [LICENSE](LICENSE)、[第三方说明](THIRD_PARTY_NOTICES.md) 和 [CITATION.cff](CITATION.cff)。
