# 导入完整性检查

gemini-round-1 · 大于 45 KB 的源码及脚本，1 KB = 1000 B。
网页请将 Max file size 至少设为 500 KB，覆盖全部静态数据时请按本表末尾的最大文件设置。

|路径|字节|行数|SHA-256|
|---|---:|---:|---|
|`tools/test_tri_latent.py`|309885|5336|b8cbb53b060890fa4de8ddae445b6d4cdcdb380b5aa3d9b74a4ea32db73a69df|
|`src/blinkmimic/train.py`|238183|4075|bc5f567d8b342a22c22c2c2b8cbb8fcc9274887b7829eca280007ab31a9156dc|
|`src/blinkmimic/tri_training.py`|59649|1003|e8b180edca68b24043b53f19963883343ad7d5bb3a4ef832e96a8a08db1f184b|
|`src/blinkmimic/carry_task.py`|59098|956|49a6926ed55f798aba1421eabed117123f839c3ca504e32ac5da997844228d00|
|`src/blinkmimic/env.py`|55121|987|a45dc7d66ca61e986e33d3f6ca239cf19950f87704255f01625ba3daa4bc8fc7|

## 数据清单

V2 全库按 manifest.csv 原件校验了 1,062 条记录和 314,807 帧，split 均为 train。LF 发布版哈希可能不同，超限明细用 .summary.json 替代。

|路径|记录数|原件 SHA-256|规范化 SHA-256|
|---|---:|---|---|
|box_carry_three_stage_v2/augmented/manifest.csv|1036|f19ff89c78042ae3bf076a16913997470508a7c278b66a3b5c9f6cff07c9549d|ac7804ec64fa387c6b2c27c3610de76338c8efc72757a8c086e8d509812c98b7|
|box_carry_three_stage_v2/augmented/manifest.json|1036|8dad5e40cc293da20ff5cd54f89910a7609456320be806ede906b8a7b042864c|8dad5e40cc293da20ff5cd54f89910a7609456320be806ede906b8a7b042864c|
|box_carry_three_stage_v2/augmented_zero_stand_v2/manifest.csv|1062|c826d48ad1f6a793321d369fc7d159517df4c6f70140f60e6c2443fc625ea09d|c0ffa914eb3ae53ee1ac234a77521335ffa16fb6d35a310d406fcdbedfb66e2b|

## 其他大文件

- `box_carry_three_stage_v2/augmented/manifest.csv` · 731149 B · 1037 行
- `box_carry_three_stage_v2/augmented_zero_stand_v2/manifest.csv` · 741682 B · 1063 行
