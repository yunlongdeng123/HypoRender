# Qwen 全帧修复候选 · 原轨三目

原轨使用同一机位、同一时刻的单张 35K 原生图。每次独立处理一张，不输入实拍、其他视角、历史帧或掩码，不调用提示词增强模型。先检查各路车身、遮挡、位置、路面和清晰度，再看跨镜和连续时刻。实拍只在单独的评估环节出现。

```mermaid
flowchart LR
    N[35K 单幅 832×480] --> T[Qwen Turbo 8 步]
    T --> P[四时刻三目复核]
    P --> C[连续 13 时刻三目复核]
    C -. 通过并另做正式短跑 .-> Q[全量 597 帧]
    Q --> E[共视评估]
    Q -->|源和条件相同| R[ReCam]
    R --> E
```

## CPU 验证

- 模型为 Qwen Image 2.1 Turbo，使用模型内置 8 步噪声调度、seed 42、CFG 1。固定提示词见 [qwen_full.py](qwen_full.py)。画布与输入保持 832 × 480。条件预处理按 632 的平方计算目标面积，官方函数按 32 对齐后仍为 832 × 480。默认 1024 会把条件图变为 1344 × 768。
- `qwen/assets.json` 在优云挂载上完成 17 个文件哈希复核，包含 4 个权重共 32,440,133,648 字节。早期 `qwen/inventory.json` 只检查文件大小与轻量文件摘要。
- `qwen_full/inputs_597.json` 按 199 个时刻、三目逐图核对 35K 来源与像素。四帧组每路 raw045、078、118、145，短片组每路 raw039–051。两组分别完成 12 次和 39 次官方处理器、VAE 输入和调度检查，raw045 独立计入两组。
- VAE 输入为 1 × 4 × 1 × 480 × 832，透明度通道全部为 1。视觉网格为 1 × 30 × 52。CPU 检查仅执行预处理，不加载生成模型。

```bash
cd /root/HypoRender/_remote/scene065_consistency_20261221/generation
PY=/root/autodl-tmp/envs/qwen-image21/bin/python
J=/root/autodl-tmp/_wsjob/scene065_consistency_20261221/generation
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -Bu qwen_assets.py
"$PY" -Bu qwen_full_index.py
"$PY" -Bu qwen_full.py
"$PY" -Bu qwen_full_pilot.py four
"$PY" -Bu qwen_full_pilot.py clip
```

## GPU 小样入口

核实 GPU、可用内存、云挂载、SSD 空间和并行任务后，才在获准的 GPU 会话中使用 `qwen_full_pilot.py four --run-gpu-for-input-sha256 <本次四帧输入摘要>`。仅传阶段名称时只读检查。原始 RGBA 及 RGB 通道分别落盘，保留透明度统计，不用实拍填充透明区域。

连续短片还要求逐帧审查四时刻三路全部结果。复核通过后，在 `qwen_full/four/review.json` 记录 `outputs_sha256`、`reviewer`、`notes`、`verdict` 和 `approved_cameras`。只有摘要匹配、结论为 `pass`、左前正前右前均通过才允许使用 `clip` 与对应输入摘要。失败时保留结果，调整后从四帧重新验证。

短片通过后再安排正式任务前至少 600 秒的工程短跑、保存、评价、完整冷恢复和下一阶段入口测试。本次只提供两轮小样入口。正式 597 个合格输出需单独形成 `qwen/manifest.json`，所需字段在 `qwen_full/inputs_597.json` 中。组合组沿用 `prepare.py qwen_recam`，以同一张 Qwen 输出同时作为 ReCam 源和条件。

**免责声明**　本次未启动 GPU。权重哈希、输入预处理、调度和复核入口已在 CPU 验证，真实模型加载、单帧生成、样本质量和时序一致性尚未验证。
