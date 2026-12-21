# Qwen 全帧正式入口

```mermaid
flowchart LR
    I[三目 35K 597 张] --> C[来源与两轮审阅]
    C --> S[独立单图与冷恢复]
    S --> T[工程前向累积 600 秒]
    T --> F[正式 597 次独立调用]
    F --> M[Qwen 清单]
    M --> A[同点一致性评估]
    M -->|源与条件| R[ReCam]
```

原生 35K 输入与 [Qwen 小样](qwen_full.md) 相同。正式运行不读取实拍像素，不输入上一帧或其他视角。每张图固定 seed 42，使用 Turbo 的 8 步噪声调度。保留原始 RGBA 和独立 RGB 通道，透明度单列。

```bash
cd /root/HypoRender/_remote/scene065_consistency_20261221/generation
PY=/root/autodl-tmp/envs/qwen-image21/bin/python
J=/root/autodl-tmp/_wsjob/scene065_consistency_20261221/generation
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -Bu qwen_formal.py check
"$PY" -Bu test_qwen_formal.py
```

`check` 仅检查输入。在 GPU 环境另核实并行任务、实际挂载与空间。四时刻、连续 13 时刻的三目输出都需审阅。两个目录下均使用 `review.json`，字段为 `reviewer`、`notes`、`outputs_sha256`、`approved_cameras` 与 `verdict`。按左前、正前、右前记录相机名，判定为 `pass` 后才能进入工程验证。以下命令按顺序执行工程与正式阶段。

```bash
"$PY" -Bu qwen_formal.py all --run-gpu-for-input-sha256 b1d9e89717ef5ab9be607df1a374e1fca65c3c3a17f910b3b26190cca10650c1
```

- 可将 `all` 单独换为 `smoke` 或 `formal`。可选 `--model-dir` 指向优云实例上的同版本已暂存模型。对非原始路径文件顺序复核哈希。与 ReCam 共用 `gpu.lock`。
- 首张工程图为 raw000 左前。以独立进程保存输入、固定采样器和初始随机状态。另一进程重载模型后完整重放同一调用，核验 RGB、RGBA、评价及初态。以该结果进入实际 ReCam 源与条件预处理。每次调用不含时序历史，恢复粒度为整张图片。
- 独立统计文本编码、VAE 编码、8 次 DiT 和 VAE 解码的 CUDA 事件时间，含模块内部等待和卸载传输。加载模型、显存驻留阶段切换、输入预处理、写盘和正式样本不计入工程前向 600 秒。保留逐帧时间、峰值显存、有限值检查和相对输入的 MAE、PSNR。
- 正式阶段执行 597 次独立调用，共 4,776 次 DiT 前向。重启后用相同命令逐帧核验输入、完整状态、输出和评价。未完成的帧在新目录重算，保留此前尝试。启动身份或 GPU 改变时先重做工程验证。代码或输入版本变更隔离到不同目录。
- 正式清单在 `$J/qwen/manifest.json`，同时保留 `$J/qwen_full/formal/<版本摘要>/manifest.json`。使用 `prepare.py qwen_recam` 接续同一张 Qwen 图作为 ReCam 的源与条件。未通过工程验证时不生成正式清单。
