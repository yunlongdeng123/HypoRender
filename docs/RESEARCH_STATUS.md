# 当前研究状态

2026-12-13 · [场景 065 三目编辑](../deliverables/research/scene065_edit_20261213/index.html) · [接口与复验](../deliverables/research/scene065_edit_20261213/README.md)

车辆命名统一采用场景候选页。35K 的 raw070 锚点已完成 31 个状态的三目 CPU 对照、双车起停和自车联动回放。93 张输入通过官方预处理，编辑轨迹的 GPU 推理待启动。

2026-12-12 18:59 UTC+8 · [正前视时序对照](../deliverables/research/S1_front3_recam199_20261211/temporal_auto_20261212/index.html) · [原三摄工作台](../deliverables/research/S1_front3_recam199_20261211/index.html)

[三目与前视删车工作台](../deliverables/research/S1_front3_recam199_20261211/interim_20261212/index.html) 已采用时序修复版正前视删车 199 帧，ReCam raw103→104 车尾 MAE 41.64 → 1.07。

固定外观参考与提示词，Qwen 40 步，种子 42。车辆按当帧尾灯间距放大，生成后投回原位，保留车顶与尾灯。静态层及前 57 帧沿用同一 35K 结果，后 142 帧重新评估。ReCam 每窗 121 帧、50 步，种子 0，保留原接缝。完整来源与采样统计见 [数值回执](../deliverables/research/S1_front3_recam199_20261211/temporal_auto_20261212/summary.json)。

免责声明　指标反映二维时序和局部外观。前 57 帧中有 7 帧沿用原生车辆。左右前视删车未进入本轮。
