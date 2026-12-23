# Scene-065 三目前视 · S1 单项替换

[查看结果和同帧对照](index.html) · [取舍记录](records/decision.json) · [训练和归档复核](records/validation.json)

```text
旧版 S1 初始化 + 三目 RGB + 点云 + 车辆轨迹
          │
          ├─ 仅使用标定视场 ───────┐
          ├─ 仅对正前训练 RGB 加畸变 ┤
          ├─ 仅修正车辆曝光时平移 ──┤
          └─ 仅用最近的稀疏深度目标 ┘
                               ↓
                各自从零训练到 5K → 物理机位渲染
                               ↓
  实拍与旧版留出图 → 同一 117 张图与 LiDAR 共视点
                               ↓
                  保真度、色差残差、局部配准
```

沿用旧版默认配置。物理视场组的 LPIPS 和配准偏移改善，静态共视区的整体色偏加大，保留作单独候选。其余三组各自保留实验记录。没有叠加改动，也没有续训 35K。

## 复核已有结果

- 优云代码位于 `/root/HypoRender/_remote/s1_ablate_20261223`，实验根目录为 `/root/autodl-tmp/_wsjob/s1_ablate_20261223`。四个独立目录为 `fov`、`camera`、`clock`、`prior`。每份 `records/*-result.json` 都含训练、回放、归档路径、字节数和 SHA-256。完整权重、恢复状态和原始输出保留于优云。
- 报告的四张局部对照图来自实验根目录下的 `review/`。使用 `records/review.json` 中的坐标、文件名与摘要定位。查看图片时将这四张文件放到网页同级 `figures/`。仓库只保留轻量记录。
- 同一标定场景使用 [上轮代码](../s1_unified_20261223/) 和 [共视协议](../scene065_consistency_20261221/)。`score.py` 固定实拍与旧版预测、校验 117 张图、对齐点集和 LPIPS 权重。评测使用 AlexNet LPIPS、PSNR、SSIM、相对实拍的有符号色差残差以及双向相关搜索偏移。

在已挂载原资产的优云无卡环境，从本目录复核旧结果。以下命令依赖实例上的两个 Python 环境，无需模型训练。

```bash
set -eu
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
"$P" operator_audit.py
"$P" depth_audit.py
"$T" raster_args.py
"$P" review.py
"$P" evidence.py
"$P" report.py
```

## 复现实验的入口

新实验应复制本目录中的 Python 源码到同级新目录，使用新的目录名分配独立输出。原有结果目录和关机回执保持原样。各组单独设置 `arm`，原始输入来自 `S1_front3_vehicle_box_only_20261210`。每个阶段的实际脚本与配置绑定见 `records/*-build.json`。

1. 无卡运行 `"$P" isolate.py "$arm"` 和 `"$T" preflight.py "$arm"`。输出配置、单项代码差异和算子检查结果。
2. 带卡模式清除前述 CUDA 屏蔽并验证显存、SSD、挂载和调度锁。在同一目录并发运行 `"$P" source_transform.py "$arm"` 与 `"$T" worker.py "$arm"`。将后者的退出码写入本组实验目录的 `worker.exit`。前者保存加载器重写的变换矩阵，核对单精度一致后恢复原始输入字节。四组共 28 次重写，最大绝对差约 8.3 × 10⁻¹³。
3. `worker.py` 检查短跑、恢复、重放、阶段切换、留出图和车辆删除。独立的正式预算为 2,000 + 3,000 步。确认两进程退出、正式图和断点已写完。运行 `"$P" release.py "$arm"` 核查空闲与身份，再由实例控制器关机并保存 Stopped 回执。
4. 切到无卡模式，按上文屏蔽 GPU。运行 `"$P" finish.py "$arm"` 并把退出码写入该组的 `finish.exit`。先完成物理视场组，后三组都将 5,000 个采样条目与它逐一比对。新一轮报告需按新实验标识单独归集关机回执、评测和取舍记录。

**免责声明**　本轮在单场景和单种子上测试四个明确的单项改动。旧版对照为历史 5K 留出图。接口记录采用一致的测试输入，未进行第二次 CUDA 内核对照。相机曝光、滚动快门、其他监督路径和多项组合的作用仍待分别验证。
