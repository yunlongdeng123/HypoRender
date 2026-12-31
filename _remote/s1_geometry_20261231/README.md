# 场景 065 · 静态几何、曝光与车辆细化

G10 从头训练到 10,000 步并停在诊断阶段。S10 是沿用扫描时刻校正的上一版，Omni40 是 OmniRe 40,000 步。三个模型均使用 199 个时刻、三台相机、597 张训练图。主比较对共同的 14 个独立车辆先逐车平均，再对车辆等权。建议保留 G10 为后续 10K 对照，暂缓 25K。

```mermaid
flowchart LR
  A[三路实拍与轨迹] --> B[按畸变列估计读出时间]
  L[多时刻激光] --> C[静态种子重分配与道路监督]
  B --> D[独立车辆与背景联合训练 10K]
  C --> D
  D --> R[原图与删除、横移渲染]
  O[S10 与 OmniRe] --> E[同车同框评分]
  R --> E
  E --> M[核心和边缘归因]
  D --> F[高斯谱系与投影]
  F --> P[等数量复制与分裂]
  M --> Q[10K 诊断]
  P --> Q
```

## 结果

|项目|S10|G10|Omni40|
|---|---:|---:|---:|
|车身 PSNR ↑|24.01|24.49|22.19|
|车身 SSIM ↑|0.800|0.820|0.695|
|车身 LPIPS ↓|0.08220|0.07255|0.06531|
|核心 LPIPS ↓|0.05695|0.04900|0.04919|
|整框 LPIPS ↓|0.26190|0.22606|0.13006|
|车外 PSNR ↑|25.37|26.69|28.07|
|车外灰斑 ↓|1.276%|0.263%|0.034%|
|跨相机配准通过数 / 242 ↑|162|226|182|
|删除后稀疏参照 RGB 平均绝对误差 ↓|15.17|8.51|10.80|
|左移时前景颜色变化占比 ↓|36.73%|32.66%|6.05%|

- 静态点初始预算 495,874。保留每个已占用的 6 厘米体素和受保护道路点，重分配 120,441 个重复位置到有多次实测的空缺区。新增静态支持通过 6,824,954 条有效测距射线核查。道路静态权重达 0.5 的占比由 69.70% 升至 93.86%，同时深度误差不超过半米的占比由 64.24% 升至 87.48%。
- 三相机按每个高斯中心在原传感器上的畸变列估算曝光时间，同步自车运动、车辆平移和角速度。配准沿用宽 832 像素网格、双向纹理位移至多 2 像素。黑车 a3 的通过数由 2/30 增至 30/30。全车身 LPIPS 仍落后 OmniRe。RGB 从第 500 步升至 960×640，几何维持 480×320。
- 210 个预定车辆视图中 83 个满足原车核心要求，35 个有跨时刻静态参照。左右各横移 0.75 米。按逐列读出复核，原车位置的共同有效光线左 30,204、右 33,456 条，均无目标权重达到 0.5。a10 两帧疑点靠近新车框，未纳入该结论。左移前景颜色仍有较大扰动。

## 为什么关注左前视图

2,079 条同车观测最终复算 6,237 个车身 LPIPS，最大偏差 2.98×10⁻⁸。在原始世界轨迹中，用相邻时刻水平速度至少 4 m/s、存在下一帧轨迹的 555 条观测作为运动组。左前有至少 128 个有效标签像素而同时正前不达标的 75 条占净差 65.67%，占仅累计正差的 44.37%。其中 72 条正前无有效标签，3 条不足 128。车身平均 LPIPS 为 0.18916 对 0.10323，75 条均落后。按同车、面积比至多 1.10、速度差至多 1 m/s 一对一匹配后仅 14 对，组间差距差由 0.06719 缩至 0.01080。

两种顺序依次把车身核心和内边带替换成实拍，平均边际变化分别为 +0.06338、+0.02256。a10 占困难组净差 54.66%，尤其集中于核心。a23 则是边带贡献更大。AlexNet 五层差图的掩膜外响应来自卷积感受野跨界。区域回填、层级差距和空间落点是同一差距的三种分解。

## 从点数到可见细节

16 个动态节点的 259,659 次合格父点决策中，原位复制 258,729 次，空间分裂 930 次。场景归一化的 0.01 对应长轴标准差 0.5305 米。第 6,700 步后再无增密事件。左前困难组按可见权重取投影长轴标准差中位数、再对观测平均为 12.53 像素，共视组为 8.84。

1. 固定几何。对每车每组用奇数时刻拟合、偶数时刻评分，再交换。沿长轴的正负半区按条件高斯概率分色，合成权重之和不变。困难组原图、统一颜色残差、半区对比残差的 LPIPS 依次为 0.18916、0.18475、0.18258。后者 69/75 改善，增量填补原始差距约 2.53%。
2. 改变几何。逐车选择不透明度乘长轴标准差最高的四分之一，复制组两个同位子点各取半透明度，分裂组沿长轴平移 ±0.6σ、轴长缩至 0.8、透明度乘 0.625。重算球谐颜色、遮挡和投影，按原车总权重合成。两组新增点数相同，均用 16 步拟合颜色。复制组由 0.18488 降至 0.17884，分裂组由 0.20260 降至 0.18821，分裂只在 4/75 胜出。建议优先检验训练中依照多帧残差和投影尺度选择父点，在相同动态预算下从头对照 10K。

## 复核入口

远端工作目录为 /root/autodl-tmp/_wsjob/s1_geometry_20261231。模型、优化器、原始序列、密集张量和实验目录保留在原主机。完整状态为 fit1/10000/complete_010000.pt，摘要见 evidence.json。训练与对照沿用同一图像采样顺序。GPU 短测 2,001 步约 1,220 秒，恢复重放 11 步 8.17 秒、预览 18 张。正式 10K 使用 9,678 CUDA 秒。逐帧回填和两组诊断在无卡环境完成。

- 运行时生成顺序为 rolling_build.py、build_runtime.py、eval_build.py。静态覆盖由 cover_beams.py、cover_build.py、cover_test.py 生成与核对，传感器校正见 rolling.py 和 rolling_test.py。identity_gate.py 核对输入、覆盖、硬件和短测，queue.sh 与 sequence.py 对应 q31、pilot1、fit1。保留 STOP_AT_10000.json 与 PAUSE_AFTER_STAGE。
- cpu_eval.sh 的 core、score、edit 对应状态与道路、全量评分、配对编辑。edit_readout.py 复核逐列几何。examples/samples.json 与 attribution/attribution_panel.json 记录抽帧和校验值。
- 新实验可直接使用 paired_lpips.py grid.json trial.json reference.json。输入为三个 JSON 数组，使用同一冻结车辆集合，字段见文件头。程序按车辆、时刻、相机核验区域哈希、裁剪和面积。它报告观测均值、逐车均值、正差和有符号差，净差抵消时不输出伪比例。

在本目录无卡复核已有实验时运行以下命令。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
N=/root/autodl-tmp/_wsjob/s1_geometry_20261231
df -B1 -T / "$N"
"$P" -IBu test_paired_lpips.py -v
for m in cohort_groups cohort_score cohort_overlap; do "$P" -IBu "$m.py" --verify; done
for m in attribution_summary attribution_panel color_eval spatial_eval; do "$T" -IBu "$m.py" --verify; done
"$P" -IBu evidence.py --verify
```

重建诊断缓存时先按顺序运行 cohort_groups、cohort_score、cohort_overlap，再以 T 执行 attribution_maps、attribution_summary、attribution_panel。高斯诊断按 refine_extract、refine_ledger、refine_projection、refine_compare、color_extract 顺序在 P 环境运行。用 g++ -O3 -std=c++17 -shared -fPIC color_weights.cpp -o "$N/color/kernel.so" 编译，再用 P 运行 color_split.py、spatial_split.py a1、spatial_split.py others。用 T 运行两项 eval 后执行 evidence.py --assemble。生成器遇到不一致的已有回执会停止。

**免责声明**　本场景为全量训练重建。几何覆盖与读出校正联合修改，无法分离各自增益。编辑曝光区缺少稠密实拍真值。CPU 消融以独立车辆近似投影，在原图上叠加颜色残差，未重新优化位置与姿态。奇偶分组仅隔离新增拟合，原模型看过全部图像。结果不能外推为从头改变增密机制后的 10K 收益。
