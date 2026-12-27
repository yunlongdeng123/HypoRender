# Scene-065 三目几何与配准诊断

[逐例工作台](index.html) · [配准表](cases.csv) · [车辆深度](records/depth.json) · [路面逐束变化](road/road_960.json)

```text
Waymo 回波、车辆标注、曝光标定 → 运动补偿与共视筛选 → 54 个观测 → 48 个可测样本
                                                         ↓
实拍、D15、H15、OmniRe 40K → 物理相机 960 × 640 → 832 × 480 双向配准 → 逐例热图
                          └→ 原分辨率深度与可见贡献 → 同束深度、独立车身、近场遮挡
原路面固定样本 → 890 束双目判定 → 对 27 束变化按渲染深度分解权重
```

## 结论

保留 15K 两个检查点。优先排查近场静态遮挡，再单独检查右前车尾边缘。本轮冻结三套模型，训练、蒸馏和教师调用均为零。研究分支 D15 与 H15 仅最后 5K 的 RGB 监督分辨率不同，几何、身份与覆盖监督保持 480。S1 单独拟合三项校色，OmniRe 直接用模型输出。

| 指标 | 实拍 | D15 | H15 | OmniRe 40K |
| --- | ---: | ---: | ---: | ---: |
| 双向匹配成功 / 48 | 47 | 32 | 31 | 41 |
| 四方共同 28 例平均偏移 px | 1.100 | 3.116 | 3.000 | 1.058 |
| 同一交集 P95 px | 1.341 | 6.135 | 5.977 | 3.655 |
| 成功且偏移 ≤2 px / 48 | 47 | 14 | 14 | 35 |
| 同束双目深度达标 / 6359 | — | 3802 | 3751 | 5023 |
| 合成期望深度 MAE m，48 例等权 | — | 1.713 | 2.115 | 0.947 |
| 剔除 a11 后 MAE m，44 例等权 | — | 0.960 | 0.947 | 0.839 |

原报告只计实拍与两套 S1 共同成功的 29 例，平均偏移 3.193 → 3.084 px。本轮沿用原阈值和样本，全量复现 48 例的状态及有效偏移。成功表示灰度平移有足够可靠的相关峰。每个时刻、车辆和相机对各算一次。候选落在边界、最大相关低于 0.55、5 × 5 邻域外次峰差低于 0.015、纹理标准差低于 5，任一方向触发即判失败。其余取双向亚像素偏移模长的均值。2 px 只作补充观察。

### 17 个失败样本

- a7 的 raw124、129、139、149、154、159、174、179、189、194 均为峰差不足。159 与 179 为新增失败。H15 正前配 OmniRe 右前恢复 17/17，反过来只得 7/17。右前局部梯度减弱，白皮卡尾灯和保险杠边缘出现拖影。换用实拍右前也恢复 17/17。扩大模糊核不足以在 OmniRe 单独重现失分。H15 相比 D15 双目深度少过 41 束，车身独立 MAE 均约 0.204 m。
- a11 的 raw044 是第三个新增失败，左前出现近场灰色遮挡，峰值与纹理均偏低。车身独立误差 0.237 → 0.234 m，静态贡献 62.1% → 83.8%，合成误差 38.23 → 51.68 m。0.2–3 m 的静态贡献估算为 61.6% → 83.6%。全静态层以 GPU 结果为准。raw039、049、054 同一车辆配准通过仍须核对深度。
- a17 的 raw044 峰差不足，049、054 触及边界，三套重建均失败。共同内区把 ±8 改成 ±16，H15 仍未恢复。
- a10 的 raw119 有 32 个有效点，峰差不足且反向触边。a1 的 raw139 和 a19 的 raw184 峰差不足，后者连实拍也失败。
- 两个恢复样本是 a10 的 raw114 和 a7 的 raw119。a3 六次全部通过，平均偏移 4.75 px，OmniRe 为 2.43 px。
- 路面 18 束新失分中有 16 束偏远，全部仍有双目覆盖。raw069 净减 9 束。17 个偏远相机观测的平均偏差增加 12.46 cm，其中 8.76 cm 来自近侧错误贡献减少后的抵消减弱。优先增强正确表面覆盖和检查远侧残留。

## 复核

在优云项目目录 `_remote/s1_registration_20261227` 执行。实验资产在 `/root/autodl-tmp/_wsjob/s1_registration_20261227`。权重、全图、原始点、深度场和训练状态保留在实例。工作台借助同级 figures 入口读取外置诊断图，Windows 本地位于 `D:/worldsim_artifacts/s1_registration_20261227/figures`。Git 只保留轻量数据、代码和图像校验摘要。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=/root/HypoRender/_remote/s1_d_hires_20261227
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
# The archived renders and ray indices are sufficient for a CPU replay.
$P registration.py final
$P depth.py
$P checks.py
$P figures.py
$P build.py
```

首次复现前置步骤为无卡运行 `$P rays.py`、`$P road/audit.py`、`bash omni/prepare.sh`、`bash omni/run.sh cpu`，然后在独立空输出目录留出对照路径并在带卡模式执行 `bash gpu.sh`。该入口跳过已完成模型。主输出校验见 [重放记录](records/replay.json)。无卡进一步复核使用 `$T poses.py` 和 `$T foreground.py`。对照数据与公式见 [单路替换](records/checks.json)、[曝光时刻姿态](records/pose.json)、[前景静态层](records/foreground.json)、[路面权重](road/weights.json)。

**免责声明**　OmniRe 40K 训练覆盖全部 199 时刻，S1 测评采用 39 个留出时刻。单场景、单种子，车辆观测多次重复。期望深度包含前后层混合。近场分段为 CPU 数值近似，未对具体高斯执行删除干预。单路换图只用于定位观测瓶颈，未建立特定训练损失与失分间的因果关系。