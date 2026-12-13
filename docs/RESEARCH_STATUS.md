# 当前研究状态

2026-12-13 · [自车变速与跟车响应](../deliverables/research/scene065_edit_20261213/ego/index.html) · [接口与核验](../deliverables/research/scene065_edit_20261213/ego/README.md)

同一 S1 35K 与原始曝光时钟。新增 17 组轨迹、51 张三目关键帧以及正前视变速与跟车对照，每组 199 帧。跟车控制使用物理状态。新一轮 GPU 采样待启动。

2026-12-13 · [场景 065 三目编辑](../deliverables/research/scene065_edit_20261213/gpu/index.html) · [单变量接口与复验](../deliverables/research/scene065_edit_20261213/gpu/single/README.md)

场景 065 按原始时间逐帧查询同一 S1 35K。a9 变速、a7 删除和自车右移均有 199 × 3 帧原生画面及 199 帧正前视 ReCam。另有 a9 正负速度对照、a7 固定参考补全和两组前景局部合成。

## 已选参考

2026-12-12 18:59 UTC+8 · [正前视时序对照](../deliverables/research/S1_front3_recam199_20261211/temporal_auto_20261212/index.html) · [原三摄工作台](../deliverables/research/S1_front3_recam199_20261211/index.html)

[三目与前视删车工作台](../deliverables/research/S1_front3_recam199_20261211/interim_20261212/index.html) 已采用时序修复版正前视删车 199 帧，ReCam raw103→104 车尾 MAE 41.64 → 1.07。

固定外观参考与提示词，Qwen 40 步，种子 42。车辆按当帧尾灯间距放大，生成后投回原位，保留车顶与尾灯。静态层及前 57 帧沿用同一 35K 结果，后 142 帧重新评估。ReCam 每窗 121 帧、50 步，种子 0，保留原接缝。完整来源与采样统计见 [数值回执](../deliverables/research/S1_front3_recam199_20261211/temporal_auto_20261212/summary.json)。

免责声明　指标反映二维时序和局部外观。前 57 帧中有 7 帧沿用原生车辆。已选固定参考扩散只覆盖正前视。新增三目编辑使用离线参考，尚未执行新运动序列的 GPU 推理。
