# v9：分层扩散编辑与局部时序回接

代码基线：`research/worldsim-v8.2-drivingeditor-v44` 的 `b281da048d86ac4a0a932cb91e243ae1752f05fb`。

| 内容 | 入口 |
|---|---|
| 场景 065 · 原始时间单变量编辑 | [自车变速与跟车响应](../../deliverables/research/scene065_edit_20261213/ego/index.html) · [三目对照](../../deliverables/research/scene065_edit_20261213/gpu/index.html) · [单变量接口](../../deliverables/research/scene065_edit_20261213/gpu/single/README.md) · [接口复验](../../deliverables/research/scene065_edit_20261213/README.md) |
| 场景 065 三目编辑 · CPU 验证 | [交互对照](../../deliverables/research/scene065_edit_20261213/index.html) · [接口和复验](../../deliverables/research/scene065_edit_20261213/README.md) |
| 三目与前视删车 · 当前选用 | [199 帧同步回放](../../deliverables/research/S1_front3_recam199_20261211/interim_20261212/index.html) |
| 正前视时序约束 | [同帧对照](../../deliverables/research/S1_front3_recam199_20261211/temporal_auto_20261212/index.html) |
| 三摄原机位199时刻与前视分层编辑 | [逐帧工作台](../../deliverables/research/S1_front3_recam199_20261211/index.html) · [A/B/C入口](../../deliverables/editable_abc_20261128/evaluation_ABC/index.html#s1-recam199) |
| S1 最佳基线与最新新视角结果 | [LATEST_RESULTS](LATEST_RESULTS.md) · [结构化结果](LATEST_RESULTS.json) |
| 组件、保护区域与合成公式 | [METHOD](METHOD.md) |
| 冻结 57 帧结果与失败对照 | [RESULTS](RESULTS.md) |
| CPU 命令、Qwen 环境与发布验证 | [REPRODUCE](REPRODUCE.md) |
| 图像、几何与来源字段 | [INPUT_CONTRACT](INPUT_CONTRACT.md) |
| 仓库外资产定位 | [ASSETS.json](ASSETS.json) |
| 实际 Qwen 推理配方 | [QWEN_RECIPE.json](QWEN_RECIPE.json) |
| 固定提示词、共享外观与因果历史 A–D 入口 | [REFERENCE_PROBE](REFERENCE_PROBE.md) |
| A–D 完成结果、阶段诊断与细纹理负例 | [REFERENCE_RESULTS](REFERENCE_RESULTS.md) |
| 历史图失败、同噪声重用与 GPU 核验 | [HISTORY_CONDITION_DIAGNOSIS](HISTORY_CONDITION_DIAGNOSIS.md) |
| 固定参考 C 的108帧扩展与执行入口 | [FIXED_REFERENCE_108](FIXED_REFERENCE_108.md) |
| 固定57帧评价、局部历史与独立记忆负例 | [HISTORY_LOCAL57](HISTORY_LOCAL57.md) |
| 原始预测、CPU 逐视图资产与报告归档 | [REFERENCE_ASSETS.json](REFERENCE_ASSETS.json) |
| CPU 算法及命令入口 | [worldsim_v9](../../motion_proj/worldsim_v9/) |
| 同帧独立层扩散入口 | [qwen_static.py](../../scripts/worldsim_v9/qwen_static.py)、[qwen_a20.py](../../scripts/worldsim_v9/qwen_a20.py) |

该版本包含逐帧双层编辑、区域保护与运动补偿，以及生成阶段的参考条件、分阶段追踪和原生可见权重合成。训练器继承基线分支；冻结 57 帧 CPU probe 与后续 19 帧 A–D 实验分别记录。
