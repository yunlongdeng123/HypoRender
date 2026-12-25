# Scene 065 三目重建诊断

[研究报告](index.html) · [物理 FOV 研究底座](records/panel.json) · [三维同点回查](records/history.json) · [相机固定色差检验](records/response.json)

```text
实拍 / LiDAR / 实例与语义
       ↓
投影与时间对齐 ──→ 训练观测筛选 ──→ 静态 / 车辆梯度
       ↓                  ↓                    ↓
留出点重投影 ────→ 同表面观测检索 ──→ 对照物理 FOV 5K
                                               ↓
                                  整图误差 / 共视残差 / 配准
```

本轮将物理 FOV 5K 定为下一轮研究底座，旧版 5K 仅作历史参照。实际使用 scene-065 的已存模型输出、训练日志及远端检查点。无卡验证观测与损失，新增训练 0 步。没有修改原模型、原训练代码和原始评测。

## 证据入口

- [15 张图原表与分区](records/five.json)、[39 个时刻的变化](records/verified.json)、[右前极端样本](records/extrema.json)。前者使用两个原交付的相交样本，S1 留出、OmniRe 拟合。PSNR 以逐图 dB 平均，MSE 分区以全图像素数作分母。
- [同点回查](records/history.json) 以已验证的物理 FOV 5K 输出作预测，用右前留出深度定位。原训练图筛选只要求可用的非天空背景并检验正深度与距离一致。新增证据须来自相差超过 10 个原始时刻的训练图。同点比较使用 480×320，整幅画质和原共视残差沿用 832×480。每时刻至少 30 个点，组内误差按点平均，跨时刻配对比较按帧等权。不同组点数、位置和观测条件不同。
- [固定相机偏移对照](records/response.json) 只以训练实拍估计参数，未保存改色图。真实的相机亮度与颜色差异不应被强制抹平。共视残差是前视减侧视的 RGB 有符号差与对应实拍差之差，再取绝对值。
- [掩码](records/routing.json)、[路面候选](records/road.json)、[CPU 梯度检查](records/loss.json)、[深度和读出](records/transfer.json)、[静态点着色](records/seed.json)、[采样](records/sampling.json)、[增密预算](records/budget.json)。动态点投影只计算中心，未执行 CUDA 栅格化。
- [精选图位置和校验](records/sheets.json)。优云目录为 `/root/autodl-tmp/_wsjob/s1_side_audit_20261225/road_figures`。本机网页的 `figures` 指向 D 盘同名项目目录。Git 只发布代码、网页和轻量记录。

## 实际代码路径

优云根目录为 `/root/autodl-tmp/_wsjob`。下列行号对应 [源码摘要](records/verified.json) 和 [损失代码摘要](records/loss.json)。

| 环节 | 文件与位置 | 行为 |
| --- | --- | --- |
| S1 观测准备 | `s1_multiview_a9_20261204/code/prepare_views.py` 37–54，`prepare_masks.py` 25–39，`prepare_lidar.py` 22–37 | 原图直接双线性去畸变、按轴扩大 0.25 m 的框投影、先排除外扩 0.20 m 的标注框回波再生成静态深度 |
| S1 侧视 | `S1_front3_vehicle_box_only_20261210/base_code/front3_data.py` 68–114，`pair_losses.py` 17–75 | 车辆需语义和框同时匹配，静态还要求框标号 0。有效掩码外真值置零 |
| S1 参数更新 | 同项目 `base_code/ablation_models.py` 141–150，`code/train.py` 60–69、140–150、183–200 | 静态梯度由独立损失控制，动态和环境各有路径。补充项必须读取原始相机颜色 |
| S1 投影 | `base_code/pair_render.py` 14–27，`engine/scene/cameras.py` 69–104 | 正 FOV 改变屏幕协方差所用参数。质心投影单独由投影矩阵计算 |
| S1 初始化与预算 | `engine/scene/waymo_loader2.py` 598–608，`code/models.py` 36–52，`base_code/train_pair.py` 156–177 | 普通点初始 RGB 为零，另加带颜色道路点。到达动态点上限后停止增密及剪枝 |
| OmniRe 配置 | `scene065_consistency_20261221/omni/runtime/vendor/drivestudio/configs/omnire_extended_cam.yaml` 5–108 | 分辨率日程、深度 L1、绝对梯度、点云着色与逐实例上限 |
| OmniRe 数据 | 同目录 `datasets/base/pixel_source.py` 235–258、490–502、624–627，`datasets/driving_dataset.py` 623–706 | 先缩放后去畸变，激光点可用观测着色 |
| OmniRe 训练与复评 | `models/trainers/base.py` 279–340，`omni/legacy_deps/gpu_engine.py` 73–91 及项目 `_remote/scene065_consistency_20261221/omni/render40.py` 67–72 | 训练位姿优化与物理视图复评路径分开，5K 原表使用 yaw+0 |

## 复现

Windows 原工作区执行 `python deliverables/research/s1_side_audit_20261225/five.py .`。15 张 OmniRe 原图在优云本轮实验目录的 `omni5` 下，按三位 raw 编号加下划线及 left、front、right 命名。重算时逐图核对 RGB 摘要。不同平台的换行字节可能影响 JSON 文件 SHA，原回执使用提交前的文件字节。

在优云原无卡环境，使用本目录的副本重放。原数据、既有训练记录和代码依赖保持原路径。使用 Python 关闭缓存，逐份复核 CPU 状态。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
"$P" sampling.py
"$P" transfer.py
"$P" panel.py
"$P" routing.py
"$P" road_probe.py
"$T" loss_check.py
"$P" seed_color.py
"$T" budget.py
"$P" history_probe.py
"$P" response.py
"$P" sheets.py
"$P" extrema.py
"$P" verify.py
```

`road_rgb.py` 是独立候选函数，只用于测试静态颜色梯度。将来训练时应从训练掩码清单核验并解包对应的布尔掩码，只对侧视训练图调用。使用物理 FOV 分支，在静态梯度路径中加入该项，保持完整损失、深度、标签、环境目标与车辆状态不变。候选送入训练前还需独立运行保存、恢复和评测验证。

**免责声明**　单场景、单种子。各项无卡检查仅验证数据、梯度或已有预测的变化。匹配点计数不是独立物理表面的数量，观测检索使用了留出几何定位，不能代替重建模型推理。
