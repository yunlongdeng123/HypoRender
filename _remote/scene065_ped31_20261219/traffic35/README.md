# scene-065 行人训练与车队起步

```mermaid
flowchart LR
  A[带行人骨架的 5K 完整状态] --> B[冷恢复与重放检查]
  B --> C[原优化器续训到 35K]
  D[原实验两条交通策略] --> E[成对世界状态]
  E --> F[三维框接触检查]
  E --> G[相机曝光与车辆、行人位姿]
  C --> H[三维高斯原生渲染]
  G --> H
  H --> I[三目和独立观察位]
  F --> J[同步回放]
  I --> J
```

## 训练

在优云同一工作根目录下使用 `scene065_articulated31_r2` 与 `scene065_traffic35_20261220`。训练脚本在后者执行，使用原 drivingeditor 环境。旧 5K 所在目录为 `scene065_articulated31_r2/runs/1797700222344123998`。新训练、工程短跑和恢复记录写入其同级目录 `traffic35_v1`。原始高斯、训练数据和优化器只留优云。

首次部署使用下列次序。每条命令均需核对已有进程。存量任务只需查看 `queue.json` 和 `post.json`，不要并发启动第二份。

```bash
export PY=/root/autodl-tmp/envs/drivingeditor/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$PY" -B -u worker.py smoke smoke_001 parent > smoke_001.log 2>&1
"$PY" -B -u queue35.py >> queue.log 2>&1
"$PY" -B -u after35.py >> after35.log 2>&1
```

正式延续 5K 的采样、学习率、增密及阴影监督。从第 5001 步开始，目标为第 35000 步。额外工程短跑使用同一训练路径，单独存储，禁止用作正式训练的起点。训练日程不重置。每 200 步轮换保存并校验摘要，另保留 10K、20K、30K 及 35K。显存紧张时在更新边界保存并等待，异常退出时优先选本次正式序列中最近已核验的完整状态，重放开销记录在 segments.json 中。

## 交通对照

`physics/extract.py` 复现网页展示的种子 113 第 0 回合，`physics/verify.py --replay` 验证两种起步、两组策略、两个种子各 32 次。原轨迹复算使用 Ubuntu 20.04、NumPy 1.26.4。已导出的 `pair.json` 可直接通过 `physics/verify.py` 复核。车辆统一按候选页标记。两组行人路径相同，接触检测步长 10 毫秒，回放间隔 100 毫秒。

`after35.py` 等待完整训练回执，核对人体参数，在 960 × 640 分辨率先渲染 4 个独立时刻，再渲染 17 个连续时刻，最后渲染 81 个时刻。检查车队及行人位置、遮挡、删除恢复和时序后，在 `native35_v4` 中分别写入 `four_visual.json` 和 `clip_visual.json`，记录当前 `manifest` 摘要、`pass` 和观察结果。核验失败时停止该轮，保留原始结果并重新验证。详见 [渲染器](renderer/README.md)。

本轮第 35,000 步保存后，左前视原始浮点颜色在 9 张评估图上超出初始检查范围。专用复评入口 `review35.py` 绑定本次权重和失败记录。复评从完整状态冷加载，核对浮点类型、形状和有限性，在未裁剪的输出上比对删除恢复，显示误差沿用原定义。随后运行 `paired_metrics.py` 复算原机位指标。已完成的队列直接查阅 `formal.json`，无需重跑。

`cloud_archive.py --mode watch` 归档五个里程碑，`--mode results` 保存三轮原生结果，`--mode verify` 从挂载的优云对象存储重新读取并校验。各版本的回执及摘要列于 [交付清单](../../../deliverables/research/scene065_ped31_20261219/traffic35/checks/delivery.json)。恢复时按回执定位目标版本，完整状态与同名元数据文件一并放在实例 SSD 上独立目录，逐项检查大小和摘要。

用 `python -B viewer/build.py --out <报告目录>` 生成离线轨迹回放。在本机提供核验后的图片及清单时另加 `--manifest <playback.json> --media <图片目录>`。运行 `python -B delivery.py full` 可由已核验的原生输出生成回放图片与 playback.json。Git 仅包含代码、实验记录和轻量网页。训练与渲染脚本均不执行电源操作。

**免责声明**　这组实验重放项目页已有的物理策略。策略没有读取新渲染的图像。原生三目 81 个时刻单列，199 帧 ReCam 编辑验收另计。
