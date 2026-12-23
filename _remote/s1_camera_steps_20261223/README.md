# Scene-065 正前相机时间校正的独立 5K 对照

[查看结果](index.html) · [逐样本指标](records/joint.json) · [OmniRe 差距分解](records/gaps.json)

```text
旧版三目输入、原始深度和标定
  ├── 仅逐列补偿相机运动 ──→ 独立训练 5K ──┐
  └── 仅调整整帧曝光位姿 ──→ 独立训练 5K ──┴→ 物理机位 117 张
                                                  ↓
实拍、旧版 5K、物理视场 5K、S1 35K、OmniRe 40K ──→ 共视点色差与局部配准
```

两项均不采用。逐列组静态残差从 9.18 升至 10.45。整帧组车身残差从 28.22 升至 29.35。保持旧版默认，物理视场仍单列为候选。S1 35K 在相同时刻比 OmniRe 40K 的车身残差高 3.02，主差距集中在正前与右前的 a7 和 a19。下一项优先检查右前左边缘的可见高斯与实际训练支持。

## 复核

优云代码目录为 `/root/HypoRender/_remote/s1_camera_steps_20261223`，实验目录为 `/root/autodl-tmp/_wsjob/s1_camera_steps_20261223`。两组标识分别为 `readout` 与 `pose`。每个 `records/*-result.json` 包含训练和归档证据。完整断点、数据和图像序列保留在优云，六张对照图在实验目录的 `review_readout_pose/`。将 `records/review.json` 指定的这六张图放在报告同级 `figures/` 即可查看对照。页面和全部数值可通过 `python report.py` 从轻量记录重建。

1. 在新的实验目录用无卡模式运行 `isolate.py ARM`、`probe.py ARM cp` 和 `probe.py ARM torch`，其中 ARM 为单个组名。前两步用 hyporender-cpu，后一步用 drivingeditor。保持源数据和旧实验只读。用于训练的校正网格由 `grid.py`、`variants.py` 生成，160 个哈希固定在各自的 `runtime/base_code/grid_seal.py`。首组完成后再构造第二组，按 `records/cache.json` 的 wrapper 格式将当前 stage_space.py 和 pose/build.json 摘要写入 pose/wrapper.json。
2. 在带卡状态检查实例身份、任务、调度锁、SSD 和挂载。运行 `source_transform.py ARM` 跟踪原生加载器的变换矩阵写回。同时用 drivingeditor 运行 `worker.py readout` 或 `stage_space.py pose` 并保存退出码至该组 worker.exit。后者完全沿用同一训练接口，仅在阶段结束后对已验证相同的两份只读采样缓存建立硬链接。旧模型、恢复状态和训练日志各自保留。
3. 每组独立做完整 GPU 短跑、恢复、重放、阶段切换和 18 张预览，正式组从独立初始化到 5K。用 `release.py ARM` 检查断点、117 张正式预测的清单、启动身份和空闲状态。通过 CompShare 关机，保存 Stopped 回执。无卡启动后依次执行 `finish.py ARM`、`compact.py ARM`、`evidence.py ARM`，保存 finish.exit 与 verified.exit 回执。前者同步云端并校验正式 2K、5K 断点与元数据，同时调用 `score.py` 评分。
4. 复核已有两组时，在无卡环境中屏蔽 CUDA，使用 hyporender-cpu 执行 `review.py readout pose`、`attribution.py` 和 `support.py`。将复核目录 vehicle.json 作为轻量逐单元记录，运行 `report.py`。共视点筛选沿用 scene065_consistency_20261221，图像与投影沿用 s1_unified_20261223 的历史对照。首次逐列组的临时回顾包含 4 张图，最终报告改为 6 张图，全部对照重新汇总。

**免责声明**　旧版 5K 使用历史预测，原始留出图有校验记录。两组采用训练期 RGB 采样变换，保留原始深度目标及相机参数用于其他运算。S1 留出 117 张，OmniRe 拟合全部图像。单场景结果反映该段图像的表现，二维配准未覆盖全部车辆，不能直接推断闭环效果。
