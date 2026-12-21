# scene-065 · a17 画面与近距感知对照

[交互报告](../../../../deliverables/research/scene065_cut_20261219/architecture.html) · [可核对数据](evidence.json) · [开卡前核验](precheck.json)

```mermaid
flowchart LR
  A[原轨实拍与原位 35K] --> D[相机输入与历史快照]
  B[加塞正前画面微扰] --> D
  C[固定时刻移动 a17] --> E[三目 35K 渲染] --> D
  D --> U[UniAD 与 VAD]
  D --> S[SparseDrive]
  U --> T[BEV 采样与时序对照] --> R[候选框与最终输出]
  S --> R
  R --> M[定位误差与匹配]
  W[物理真值] --> M
```

## 如何区分三个原因

1. **画面敏感性。** [正前输入](pixels.json)取自固定 L1 的 raw060、070、075、085。逐个恢复相同历史与随机状态，原图和重新编码的无损副本验证零差异。用清理版 35K 减实际 ReCam，按 σ=1.25 像素拆分高低频。高频原位、随机相位、低频三项在 8 位图上匹配为 RMS 2±0.02。随机相位组只在量化前保留功率谱。原图与原位细节的配对效应如果明显超过无损复现误差，再与同能量随机相位、低频和[实拍对照](real.md)比较。相位对照同样引发变化时，不能把反应归因于一种重建瑕疵。
2. **距离、时序与采样。** [距离扫描](range_probe.md)先以冷启动的 12→6 米配对比较完整入画组，8、15 米检查趋势，1、2、4 米观察裁断。固定历史组中车辆突然跳位会改变运动先验，单独报告。每个模型内比较，不混用各自的冷启动坐标约定。若两个稠密模型在多时刻都出现近距劣化，实拍同样复现，才增加对结构局限的支持。再用[六层空间采样](encoder.md)、[时序参考点](shift.md)定位变化。以 [BEVFormer 的空间和时间注意力](https://arxiv.org/abs/2203.17270)为机制依据，按现场各自权重和配置复验。时序干预保留模型其他状态，交叉切换历史 BEV 和当前参考点。记录中的 `prev_bev` 表示干预前可用，`temporal.history` 表示实际读取。历史被断开时两槽都来自当前。
3. **几何与跨摄。** 核对身份、标定、车身归属、车底边界和 BEV 柱覆盖。raw075 净距 5.606 米，虚拟 LiDAR 坐标系下车中心前向 12.119 米。原生车体归属只在正前，底余 31 像素。两套编码器足迹柱都有投影，原始参考点落入车体矩形的比例不同。a17 双摄共视改用原轨早段，再用 a3 的原轨近距作为补充。三路带相同的黑色后视占位。未编辑实拍不能充当加塞时的同位姿真值。

按原 `benchmark.classify` 选最近真值归属为对应车辆的轿车框，优先选择中心误差不超过 2.5 米的最高分候选，0.30 为离线计分门限。超距时展示该归属的最强候选，单列无框；仅局部置信度统计将无合格位置的分数计零。定位差只在双方均有合格位置时求均值，同时报配对数和丢失数。UniAD 另看 0.35 门限前的候选与最终输出，VAD 没有持续 ID。各模型的分数尺度不同。

## 已完成的 CPU 推理

| 试验 | 实际前向 | 观察 |
| --- | ---: | --- |
| raw075 冷启动 | 8 | VAD 四组均超出 2.5 米，SparseDrive 四组均命中 |
| raw060 起步并在 raw075 分叉 | 19 | VAD 原图 0.3152，细节扰动 0.2991，随机相位 0.3924，九帧 Qwen 引导 0.4276。SparseDrive 四次均命中 |
| 原轨 4 个留出时刻、实拍与原位 35K | 16 | SparseDrive 对 a3 在 raw084、114 均由命中变为低分，VAD 在实拍及原生组均未匹配这批冷启动目标 |

CPU 脚本只在 `trackerlab/diag` 下启动，使用优云原有解释器。所有 PNG、模型、完整运行日志与缓存留在服务器。同一目录已存在的含计时回执保留原始字节，重新计时应使用独立工作副本。

```bash
cd /root/autodl-tmp/_wsjob/scene065_cut_20261219/trackerlab/diag
PY=../../uniad/venv/bin/python
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" pixels.py
"$PY" range_probe.py
"$PY" range_check.py
"$PY" score_study.py --selftest
"$PY" precheck.py --seal
"$PY" audit_results.py
```

新建副本时，先按各子报告分别生成 real、encoder、shift 回执，核验 real_parser。分别对 sd 和 vad 执行 `bash run.sh cpu 模型名 cold`、`bash run.sh cpu 模型名 heldout`、`bash run.sh cpu 模型名 history`。保留推理输出再汇总。旧模型的输入解析器和权重保持冻结。

## 后续 GPU 入口

同一目录，每阶段单独调用。先核验 GPU、启动身份、占用、剩余显存与 SSD。前四个时刻的工程对照通过后，再做距离及连续回放。CLI 不会自动开卡或关机。运行期间每个阶段的日志和每次恢复检查保存在 `gpu/<run-id>`，原位渲染需与归档三路逐像素一致。部分渲染可按相同合同再执行，遇到内容冲突会停止。同设备同启动周期完成完整与短历史配对。每次重新做模型阶段用新编号，旧编号完整且核验通过的阶段可接续。

```bash
unset CUDA_VISIBLE_DEVICES
PY=../../uniad/venv/bin/python
"$PY" launch_study.py pilot --run-id d01
"$PY" launch_study.py image --run-id d01
"$PY" launch_study.py prefix --run-id d01
"$PY" launch_study.py render --run-id d01
"$PY" launch_study.py range --run-id d01
"$PY" launch_study.py log --run-id d01
"$PY" score_study.py d01
```

计划 957 次前向，含 66 次 pilot、204 次图像与时序、39 次短历史、258 次距离与 390 次原轨实拍和原生配对。调度预演使用替身检查时刻、图源、历史与评价路径，GPU 前向计数为 0。连续组按实拍历史切换单帧，另从相同起点独立回放整段 35K。先核对无损副本与恢复结果，再按同一模型的配对差统计。四个干预时刻和相邻帧高度相关，按时刻列出原始结果，不作独立样本显著性推断。

**免责声明**　CPU 使用现有低内存算子，SparseDrive 的 CPU 和 GPU 内核不同。此次未重训、未更新驾驶动作，未复现新的 GPU 全历史或闭环。结果只用于排序假设，无法单独证明某种架构存在固有缺陷，也不能排除近距重建偏差。
