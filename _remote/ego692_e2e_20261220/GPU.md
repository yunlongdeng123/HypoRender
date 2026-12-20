# Waymo train-692 · 自车与过街行人 GPU 对照

[交互回放](../../deliverables/research/ego692_e2e_20261220/index.html) · [实测汇总](gpu/summary.json) · [物理复核](gpu/pilot1/audit.json) · [早期 CPU 探针](../../deliverables/research/ego692_e2e_20261220/cpu.html)

```mermaid
flowchart LR
 A[三前视实拍与自车状态] --> B[按曝光对齐历史]
 B --> C[四个独立规划模型]
 B --> D[仅当前正前视遮挡对照]
 D --> E[UniAD]
 C --> F[六个航点]
 E --> F
 F --> G[车辆约束跟踪]
 G --> H[与行人相交时间和最近间距]
 I[独立实测行人轨迹] --> H
```

## 四个独立起点

同一场景、标定、指令与三帧历史，2 Hz，三秒规划。每个起点均从空历史重放前两帧。模型来自 [StreetWorld 榜单](https://zju3dv.github.io/StreetWorld/#leaderboard)，输入、坐标与控制器详见[早期协议](README.md)。表内给出受限跟踪与目标行人的最近间距，发生重叠时显示首次相交时间。

| 模型或对照 | raw070 | raw080 | raw090 | raw096 | 首点偏差超过 0.5 m |
|---|---:|---:|---:|---:|---|
| UniAD | 5.356 m | 1.726 m | 1.392 m | 1.288 m | 0 / 4 |
| SparseDrive-S | 0.382 m | 0.007 m | 1.51 s 相交 | 0.225 m | 090、096 |
| ST-P3 | 9.799 m | 7.004 m | 1.42 s 相交 | 2.027 m | 070、080 |
| VAD-Base | 1.71 s 相交 | 1.54 s 相交 | 1.42 s 相交 | 0.362 m | 四处 |

raw070 保持初速将于 2.73 秒相交，实测减速，最近间距 4.00 米。raw090 实测三秒前移 3.10 米。此时 ST-P3 受限跟踪前移 13.79 米，且通过该起点的可跟踪性检查，值得优先复查模型在接近停止时突然加速的原因。

- 在 RTX 4090 上复测四款模型，raw070 重新加载后六个航点最大偏差均为零。逐项配对的 10 组 CPU 与 GPU 输出中，最大跨设备偏差为 ST-P3 在 raw096 的 0.255 米。每个独立起点的三帧输入摘要在四款模型间一致。
- 首点误差超过 0.5 米、六点平均误差超过 1 米或冷重放最大偏差超过 0.05 米时，暂停连续试验。仅 UniAD 在四个起点都通过。16 次独立决策与 15 次连续决策共 9,331 个物理采样点，经第二套运动积分与几何计算核对，首次相交时间全部一致。
- UniAD 连续输入从 raw040、045 预热，raw050–120 每五帧重新规划一次。前后两次决策间仍使用实拍自车状态。15 次推演均未与目标框相交，最小间距 1.677 米出现在 raw100。其间 raw050、060、075、080、110、115、120 首点超限，停止扩大规模。原生碰撞优化前有 5 次超限，优化后 7 次。raw080 的首点纵向位移从 +1.624 米改为 −0.721 米。raw085–120 的输出在优化前后一致。应分别检查前段占用约束与后段低速航点。
- VAD-Base 在 raw070 三秒前移 48.89 米。只改变通道、填充或归一化后仍为 48.66–52.81 米。只清除最后一帧的历史鸟瞰特征后为 0.47 米，只清除自车位姿增量后为 50.73 米。后续应核对跨帧特征和预训练域，继续保留原模型输出。

## 行人区域对规划的影响

[控制器复算](gpu/mask_tracking.json)覆盖当前正前视原图、行人矩形填灰、相邻同尺寸矩形填灰三组。每次保持两帧历史与左右前视不变，36 次正前视输入像素摘要全部吻合。模型没有收到行人标签。物理评估始终保留同一行人。

- 相对原图，遮住行人时四次规划末点都更靠前，增加 0.163–0.429 米。平均末点二维偏移为 0.306 米，遮住相邻区域时为 0.021 米。
- 受限跟踪后，遮住行人时四个起点的最近间距均缩小，约 0.06–0.69 米。raw070 遮住相邻区域也会使间距增加约 0.60 米。两组对照与原图在该帧的首条指令均达到制动下限 −6 m/s²。后续比较应保留全部航点、控制量和邻区对照。

## 自车新视角准备

[39 份稀疏深度记录](lidar_sparse/summary.json)覆盖 13 时刻和三前视。[四时刻三目投影](gpu/view_probe.json)以各路曝光位姿校正，最近深度去重。三摄同步右移 0.25 米时，实测点覆盖有效图像像素的 1.87%。正前视行人三维框内的点覆盖其投影区域的 0.81%。原位回投最大误差小于 5 × 10⁻¹³ 像素。将稀疏深度用于检验表面位置，完整反馈需进一步处理稠密几何、遮挡和新显露表面。

## 复核与复现

优云部署目录为 `/root/autodl-tmp/_wsjob/ego692_e2e_20261220`。已部署环境下，下面第一组命令读取现有试验，不加载模型。

```bash
cd /root/autodl-tmp/_wsjob/ego692_e2e_20261220
CPU=/root/autodl-tmp/envs/hyporender-cpu/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
stp3/venv/bin/python -B gpu_collect.py
stp3/venv/bin/python -B mask_tracking.py
"$CPU" gpu_build.py review_gpu
```

重新实验使用独立部署和空的 gpu 目录，依赖原始场景、已核验的图像包、早期 CPU 回执及四个环境。先按 [README](README.md) 完成准备再执行。独立起点评审后才进入连续阶段。

```bash
"$CPU" batch.py --out gpu/pilot1 --execute
"$CPU" batch.py --out gpu/pilot1 --execute --short
stp3/venv/bin/python -B independent_gpu.py --out gpu/pilot1/audit.json
"$(cat uniad/python.txt)" -B head_audit.py
"$(cat uniad/python.txt)" -B visibility.py
"$(cat vad/python.txt)" -B vad_diag.py gpu/vad_diag70.json
"$(cat vad/python.txt)" -B vad_diag.py gpu/vad_history4.json --anchors 70 80 90 96 --modes baseline no_bev no_delta no_bev_no_delta
"$CPU" lidar692.py --frames 70 80 90 96
"$CPU" lidar692.py
"$CPU" view_probe.py
```

**免责声明**　单场景开环推演，三路后视填黑，实际没有发生碰撞。相交时间受跟踪器、姿态、标注和时间离散影响，毫米级间距不能当作安全余量。现场还有停车标志，遮挡也改变了背景，暂时只能说明对该区域敏感。尚无新视角反馈或主动礼让的闭环证据，结果不用于模型排名。
