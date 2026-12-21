# scene-065 原轨三目补充组

```mermaid
flowchart LR
    N[35K 原轨三目] --> A[纯重建双输入]
    N --> Q[Qwen 全帧单图修复]
    Q --> B[Qwen 双输入]
    A --> R[ReCam 双窗]
    B --> R
    R --> M[raw099 切窗]
    Q --> E[同一批共视点评估]
    M --> E
```

## 已准备的输入

三路各 199 张 832 × 480 PNG。纯重建组把历史实拍引导组的同机位 35K 条件同时交给源视频和条件视频。保留相同的原生预处理、零偏移、seed 0、50 步、两段 121 帧上下文和 raw099 切换位置。实拍只用于核对排重，纯重建推理不读取实拍像素。原生模型对零偏移发出训练分布外提示。

优云智算的代码和数据目录分离。旧的 keep 目录仅提供原始清单、只读输入及已核验的公共函数。新任务不会读取旧设备许可或启动原有队列。无卡环境可执行下列命令。

```bash
cd /root/HypoRender/_remote/scene065_consistency_20261221/generation
W=/root/autodl-tmp/_wsjob
PY=$W/NovelView_video_priors_20261209/env/bin/python
J=$W/scene065_consistency_20261221/generation
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" "$PY" -Bu prepare.py recon_recam
CUDA_VISIBLE_DEVICES="" "$PY" -Bu run.py recon_recam check
CUDA_VISIBLE_DEVICES="" "$PY" -Bu check_inputs.py
```

- `recon_recam/cpu.json` 记录逐帧官方预处理、相机条件、ReCam 和 VAE 权重摘要。此阶段只做流式预检。
- `recon_recam/stack.json` 记录随后独立执行的六窗原生张量堆叠、129 个重复时刻的逐字节对照、597 个窗口选择结果和重复帧拒绝测试。窗口选择使用元数据测试，未生成图像。
- `qwen/inputs.json` 为同一批 35K 输入索引。`qwen/inventory.json` 检查已有 Turbo 模型回执、17 项文件大小和 13 项小文件摘要，后续 `qwen/assets.json` 已完成全部文件的 SHA-256 复核。

## 获准启用 GPU 后

确认实际启动身份、GPU、云挂载、SSD 空间和并行任务。先在上述目录设置相同的 W、PY、J 和环境变量，然后运行以下入口。脚本自身不进行电源操作。

```bash
"$PY" -Bu run.py recon_recam check
"$PY" -Bu run.py recon_recam smoke
"$PY" -Bu run.py recon_recam formal
```

工程验证在正前首窗执行 12 步，保存两路编码张量、评价和无损图，冷启动重载模型后从相同编码输入完整重放 12 步，逐帧比较 121 个 RGB 摘要。去噪 CUDA 事件累计不足 600 秒时追加独立 12 步工程窗口。再以真实第二窗输入执行 1 步，检查加载、解码、有限值和评价。此处为推理任务，模型不更新。恢复单位为固定种子全窗重放，未实现扩散步内续算。

正式入口先重新检查当前启动身份、GPU、代码、输入、权重和工程回执。三路各两窗，合计 300 次正式去噪前向。输出路径由程序打印，位于 `$J/recon_recam/<身份摘要>/manifest.json`，只按索引引用远端 PNG。将该路径交给上一级 `evaluate.py` 的 `--extra` 参数。同一身份重启会校验并复用完成的窗口，未完成窗口从头重放，保留此前尝试。更换启动身份或 GPU 后在新目录重新做工程验证。

## Qwen 接续

[原轨全帧修复与小样命令](qwen_full.md)使用同路同帧 35K 单张输入，Turbo 8 步、seed 42，无实拍参考、掩码、历史帧或提示词增强。597 个输入均已核验，四时刻及 13 时刻短片共 51 个输入调用完成 CPU 预处理。两轮均需三路图像逐帧复核通过后才进入下一阶段。正式生成前另做真实工程短跑。

原轨 Qwen 输出清单放入 `$J/qwen/manifest.json`。顶层包含 `route=qwen`、`recipe`、`provenance`、`canvas_wh=[832,480]`、`source_manifest_sha256` 和 597 行 `rows`。每行包含 `raw`、`camera`、`source_condition_sha256`、`frame_path`、`frame_sha256`、`frame_rgb_sha256`。原轨输入摘要来自 `qwen_full/inputs_597.json`。拒绝缺帧、重复、错误来源和复制现有三组图像。Qwen 本身单独评分，然后将 `prepare.py`、`run.py` 的 `recon_recam` 参数换为 `qwen_recam`。`check_inputs.py` 的独立堆叠测试仅适用于纯重建组。组合组的源和条件均为同一张修复结果。

**免责声明**　本轮只核验 CPU 输入及依赖。真实 GPU 前向、工程恢复、显存、正式输出和两条 Qwen 路线尚未验收。
