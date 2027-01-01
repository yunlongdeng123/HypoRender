# 场景 065 · 20K 重建验收

建议保留 20K 作为当前编辑底座。车辆重建的主要目标已经达到，周边背景仍有差距。训练已暂停，25K 尚未完成。

```mermaid
flowchart LR
  A[10K 完整状态] --> B[15K → 20K]
  B --> C[冻结 20K 断点]
  C --> D[597 张原生渲染]
  E[实拍与固定掩膜] --> F[同帧同车比较]
  G[10K 与 OmniRe 40K] --> F
  D --> F
  F --> H[14 车等权与分组指标]
  C --> I[高斯投影与车身归属]
  I --> J[20K 验收报告]
  H --> J
```

## 同口径结果

199 个时刻，三相机。全部图像参与训练。共同独立建模的 14 辆车共 2,079 条观测，先车内平均再等权。困难组与运动组各按观测平均。原生渲染分辨率 960 × 640。

| 指标 | 10K | 20K | OmniRe 40K |
|---|---:|---:|---:|
| 车辆 LPIPS ↓ | 0.07255 | 0.04630 | 0.06531 |
| 车辆 PSNR ↑ | 24.49 | 26.05 | 22.19 |
| 车辆 SSIM ↑ | 0.820 | 0.876 | 0.695 |
| 车辆及周围 LPIPS ↓ | 0.22606 | 0.16318 | 0.13006 |
| 555 条运动观测 LPIPS ↓ | 0.09826 | 0.06159 | 0.08057 |
| 75 条左前困难观测 LPIPS ↓ | 0.18916 | 0.10150 | 0.10323 |
| 整图 LPIPS ↓ | 0.21599 | 0.16538 | 0.16556 |
| 车外 PSNR ↑ | 26.69 | 27.73 | 28.07 |
| 车辆附近灰斑占比 ↓ | 0.872% | 0.449% | 0.046% |
| 跨相机通过数 / 242 ↑ | 226 | 231 | 182 |

20K 车身 LPIPS 比 10K 降低 36.2%，比 OmniRe 降低 29.1%。14 辆车的车身 LPIPS 均值均优于两组。按连续 10 个时刻分块重采样，20K 减去 OmniRe 的 95% 区间为 [−0.02238, −0.01529]。a1、a10、a11、a12、a23 的单车区间包含零。车辆及周围的 LPIPS 只有 4 辆车优于 OmniRe，平均差值的区间为 [0.02665, 0.04272]。整图 LPIPS 区间为 [−0.00517, 0.00564]。

原困难组中，a10 和 a23 的 LPIPS 仍高于 OmniRe。黑车 a3 全序列的车身 LPIPS 为 0.04802，10K 为 0.08362，OmniRe 为 0.07188。第 79 帧正前相机中，20K 与 OmniRe 分别为 0.06895 和 0.06824。

## 状态与开销

- `audit.json` 校验截至 20K 的完整前缀。其 `complete=false` 表示预设的 25K 全计划未完成。`through=20000`、`status=PASS` 记录本次验收边界。
- 先前 `decision.json` 记录原始计划，当前状态见 `done.json` 的 `pause`。旧队列在暂停要求前已写到 21,710 步，20K 后 1,710 步训练 CUDA 用时 2,472.56 秒，全部排除在此次评测外。21K 滚动断点单独保留并核验摘要。此次渲染无参数更新。
- 10K 至 20K 两段累计训练 CUDA 时间为 14,061.13 秒。600 步短测 803.06 秒，11 步重放 13.81 秒与 18 张冷启动预览另计。
- 旧控制器在 `../s1_scale_20261231`。远端 `scale25/PAUSE_AFTER_STAGE` 保持生效，复核无需运行控制器。

## 复核

在优云实例项目内本目录使用现有实验卷。大文件保留在实验目录，Git 收录脚本与轻量记录。

```bash
N=/root/autodl-tmp/_wsjob/s1_geometry_20261231
G=../s1_geometry_20261231
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -IB "$G/check_steps.py" "$N/fit1" 20000 --kind fit --verify-sha
"$P" -IB seal20.py
"$T" -IBu accept.py --verify
"$P" -IB ownership.py
"$P" -IB report.py "$N/review20/report" --verify
```

逐车与高频明细见 `summary.json`、`cohorts.json`、`details20.json`，几何对照见 `geometry20.json`。高频与几何使用上一轮冻结的观测清单，投影模型与定义见 [机制诊断](../s1_surface_20261231/README.md)。原生渲染位于实验目录的 `F20`，单车贡献位于 `F20_contributions.json`，只读导出证据见 `F20.json`。需要在已有资产上重建报告时，去掉报告命令末尾的 `--verify`。对照抽帧使用 `review20/figures` 中的六张无损图。

免责声明　结果衡量同场景、未编辑训练图像的拟合。两套方法步数不同。删除检查衡量对车身以外区域的扰动，不衡量新暴露背景的真实性。单车区间未作多重比较校正。
