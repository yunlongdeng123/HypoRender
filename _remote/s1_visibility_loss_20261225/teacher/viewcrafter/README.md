# ViewCrafter-16 扩散教师

```text
16 帧高斯 RGB ───→ 逐帧 VAE 编码 ──────────────┐
      第 0 帧 ──→ OpenCLIP 图像 → 投影 ──────┤
      固定文本 ─→ OpenCLIP 文本 ──────────────┤
                                              ↓
                           16 帧时空 U-Net + DDIM
                                              ↓
                          逐帧 VAE 解码 → RGB 与回执
                                              ↓
                            外部几何、身份、时序筛选
```

采用 [ViewCrafter 源码](https://github.com/Drexubery/ViewCrafter/tree/97cdb8634b28708cbd50912d57c52f23c5ffbf09) 的 `image_guided_synthesis` 和 [16 帧高分辨率权重](https://huggingface.co/Drexubery/ViewCrafter_16/tree/c89ced4a6d256429d7ab7a5907c838160388266f)。输入由学生渲染提供，同一相机 16 张 1024×576 RGB PNG，依次命名为 `000.png` 至 `015.png`。仅第 0 帧进入图像编码器，全部 16 帧都进入 VAE 条件分支。此接口跳过 DUSt3R 和点云生成。教师只生成候选 RGB，车辆状态及监督掩码由外部系统维护。

## 使用

在优云执行，先定义 `in` 为输入目录、`out` 为全新输出目录。

```bash
P=/root/autodl-tmp/envs/drivingeditor/bin/python
A=/root/HypoRender/_remote/s1_visibility_loss_20261225/teacher/viewcrafter
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" "$P" -Bu "$A/run.py" --dry-run --input "$in"
CUDA_VISIBLE_DEVICES="" "$P" -Bu "$A/run.py" --verify --probe
CUDA_VISIBLE_DEVICES=0 "$P" -Bu "$A/run.py" --input "$in" --output "$out" --steps 10 --seed 123
```

`--dry-run` 检查输入、网络结构和注意力算子。 `--verify` 校验权重 SHA-256 并严格加载，附加 `--probe` 可扫描数值并运行缩小空间尺寸的 CPU 前向。默认采样 50 步，10 步用于快速试跑。采用官方文本、`fs=10`、CFG 7.5、重标定 0.7、DDIM eta 1.0、`uniform_trailing` 和逐帧编解码。固定种子在采样前重新设置。读取结果前检查 `receipt.json` 中 `status=inference_complete` 与 16 个输出哈希。

## 环境

隔离目录 `/root/autodl-tmp/_wsjob/s1_visibility_loss_20261225/teacher_env` 下含 `vendor`、`deps` 和 `model.ckpt`。可用 `VC16_ENV` 指定相同结构的其他位置。复用 drivingeditor 的 Python 3.9 与 PyTorch 2.2.2+cu118，额外依赖仅在 `deps` 内。安装版本见 `requirements-extra.txt`，附加安装使用 `--target` 和 `--no-deps`，保持旧环境不变。源码与权重单独保留在服务器。

空间注意力使用 PyTorch SDPA，保留原生文本与图像分支及时间注意力。加载时先建 meta 参数、保留 CPU 缓冲区，再用 `mmap`、`weights_only=True` 与 `strict=True, assign=True` 绑定官方全部参数。两个 OpenCLIP 编码器均从同一权重加载。PyTorch 2.2 的内存映射加载使用字符串路径。每次独立进程启动都重新校验 10,437,386,879 字节的权重，回执中 `total_seconds` 涵盖校验、装载和图像写入，`sampling_seconds` 单列生成阶段。

## CPU 验收

`cpu_receipt.json` 记录合成 16 帧输入的 PNG 哈希、注意力算子误差、软件版本、官方检查点哈希与严格加载结果。原始下载和首次兼容性复验日志保留于隔离目录。

免责声明：CPU 结构和加载验收不覆盖 GPU 全分辨率采样、三目一致性、外观筛选和学生训练。PyTorch SDPA 与原版 xFormers 的逐像素等价性尚未验证。

