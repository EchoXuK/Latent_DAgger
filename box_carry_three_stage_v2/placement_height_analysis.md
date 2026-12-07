**再次 init 清理后：支撑面分档沿用已推断的几何；裁尾轨迹的末端高度/足部稳定指标已用当前保留末端重算。旧图和原始稳定窗口分析为历史记录。**

# 放置高度分析

本报告针对 `box_carry_three_stage_v2` 的 812 条 `03_lower_place` 轨迹。`01_approach_lift` 和 `02_carry_move` 在逐轨迹 CSV 中保留为 `not_placement_stage`，不强行计算放置高度。

## 读取和计算规则

- 遵循 OmniContact NPZ 约定：`body_pos_w` 的 body 25/26 是左右脚踝，body 11 是躯干；四元数使用 `wxyz`；`object_quat_w` 已包含箱体 XML 几何旋转。
- 用 `source_recovery_stable_window_start` 映射到输出的 `source_frame_index`，只分析放下后起身稳定窗口。
- NPZ 没有脚底接触力。脚支撑高度使用双脚踝都稳定时的运动学代理：水平速度 ≤0.15 m/s、竖直速度 ≤0.04 m/s，取左右脚踝世界 z 的中位数。
- 先按箱体尺寸和 `object_quat_w` 计算箱体的世界竖直半尺寸，再用 `object_pos_w.z - 竖直半尺寸` 得到箱体底面（放置面）高度。
- `placement_height_above_ankle_m` 是箱体底面相对于脚踝支撑参考的高度，适合比较不同轨迹；它不是脚底接触力意义上的绝对地面高度。

## 结果

| 版本 | 轨迹数 | 桌面字段 | 低支撑面代理 ≤0.08 m | 有记录桌面支撑 | 未解析的高支撑 | 放置面高度中位数 | 相对脚踝高度中位数 |
|---|---:|---|---:|---:|---:|---:|---:|
| source | 469 | 不可用 | 272 | 0 | 197 | 0.0594 m | 0.0251 m |
| augmented | 343 | 全部可用 | — | 342 | 1 | 0.0816 m | 0.0407 m |

source 中 197 条的相对脚踝高度超过 0.08 m；因为 source 没有 `table1/table2` 的可靠位置，这些只能标记为 `elevated_or_unresolved`，不能直接命名为“桌面”。source 的相对脚踝高度范围为 −0.0144–0.6517 m，箱体底面世界 z 范围为 0.0471–0.6858 m。

增强版中 342/343 条同时满足：终点箱体与 `table2_pos_w` 水平距离 ≤5 cm，且箱体底面与 `table2` z 的残差 ≤12 cm，因此标记为 `recorded_table_support`。这些轨迹的 `table2` z 范围为 −0.0194–0.6937 m；箱体底面与 `table2` z 的残差中位数为 0.0100 m。剩余 1 条不满足该几何匹配，保留为 `elevated_or_unresolved`。

有 43 条 source 和 62 条 augmented 轨迹的双脚踝稳定比例低于 50%，另有 4 条 source、6 条 augmented 轨迹使用了整个末端窗口作为脚支撑代理。这些行在 CSV 中标为 `height_quality=low`，应优先人工复核。

## 接触标签限制

`contact_info` 的顺序是左脚、右脚、左手、右手，但本库 812 条放置轨迹的脚部两列全部为 0。因此结果中的脚支撑来自双脚踝的稳定运动学代理，并在 CSV 中保留了 `official_foot_contact_fraction` 供审计；不能把它解释成已经记录了脚底接触力。

逐轨迹结果见 [placement_height_analysis.csv](placement_height_analysis.csv)，汇总见 [placement_height_summary.json](placement_height_summary.json)，可复现脚本见 [analyze_box_carry_placement_height.py](../tools/analyze_box_carry_placement_height.py)。

## 后处理：显式支撑面赋值

为便于下游按支撑面分层采样，新增 `support_surface_*` 字段。原始证据分类保留在 `initial_inferred_support_type`，因此不会把推断标签误当成 NPZ 中已有的接触力标签。

- source 中相对高度 ≤ 0.08 m 的 272 条统一赋为 `support_surface_z_m=0`（`floor_0m`）。
- source 其余 197 条用 1D k-means 从箱体底面高度识别 8 个高度挡位，并用增强版匹配样本的箱底—table2 中位差 0.0100 m 校正为支撑面高度。
- augmented 的 342 条保留记录的 `table2_z_m`；唯一未匹配轨迹按同一校正得到原始估计，再取最近的已记录 table2 高度。

| source 挡位 | 支撑面 z (m) | 箱底观测范围 (m) | 条数 |
|---:|---:|---:|---:|
| 1 | 0.109 | 0.114–0.124 | 14 |
| 2 | 0.218 | 0.196–0.280 | 39 |
| 3 | 0.325 | 0.321–0.352 | 14 |
| 4 | 0.383 | 0.377–0.400 | 24 |
| 5 | 0.463 | 0.436–0.479 | 40 |
| 6 | 0.513 | 0.501–0.539 | 17 |
| 7 | 0.612 | 0.598–0.641 | 34 |
| 8 | 0.675 | 0.683–0.686 | 15 |

详细机器可读结果见 [support_surface_assignment_summary.json](placement_height_support_assignment_summary.json)。这些 source 高度挡位和 augmented 异常轨迹的支撑面是依据分布推断的，不能替代原始场景中的桌面模型或接触力。
