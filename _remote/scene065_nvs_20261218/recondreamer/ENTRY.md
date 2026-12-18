# 右移 1 米再回正 · S1 训练前输入核验

```mermaid
flowchart LR
    A[原生 35K 与标定] --> D[逐帧绑定]
    B[已有 ReCam PNG] --> C[反查裁剪与缩放]
    C --> D
    D --> F[可信区域相交]
    E[静态多帧深度与动态保护区] --> F
    F --> G[独立几何及任务复核]
    G --> H[本版禁止 RGB 回训]
    E --> I[三目共享的高斯行筛选]
    I --> J[待 GPU 核对的 FullRenderer 接口]
```

## 真实数据

[四时刻实测回执](real_inputs.json) 记录 raw039、051、058、077 的 12 对图像。原生 35K 为 480 × 320。最终 ReCam 的预处理为缩放至 832 × 555 后上裁 38 行、下裁 37 行。以原生像素中心为基准，在 832 × 480 图双线性取样，越过有效边界的位置完全排除。

62,575 个静态深度支持像素次中有 60,580 个在有效裁剪内。候选集没有进入训练。右前视在高峰区段的同点位移比例为 72.3%，来源为本机 `D:/worldsim_artifacts/scene065_edit_20261213/progressive/right10_review_20261218/metrics.json`，文件 SHA256 为 `efeeba3ab66a02da65bc38c77258c22f9219c76ad7b01b9ab90125593703487b`。正前视 raw051 和 raw058 有行人 31 漏显风险。三路都缺少独立像素审批与配对驾驶评测结果。程序固定当前发布版 SHA 并拒绝其所有 RGB 监督。低 RGB 平均误差不能替代外部审核。

## 入口

在 AutoDL `/root/autodl-tmp/_wsjob/scene065_nvs_20261218/recondreamer` 执行以下 CPU 命令。仅向标准输出打印回执。

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /root/autodl-tmp/envs/drivingeditor/bin/python -B real_inputs.py
```

后续启动 GPU 时，先用对应版本的 `scene065_edit_20261213/metric/progressive/native_adapter.py` 在独立进程中创建原生适配器。以下是已有实例的参数接线，调用者负责持有 S1 原有运行锁，禁止并发编辑同一实例。

```python
from real_inputs import geometry, packets, bind_s1

scene = geometry()
batch = packets(scene, 39)
bundle, views, row_masks, merge = bind_s1(adapter, batch)
camera, support = views["front_right"]
```

- `bundle` 是原生 S1 的 `FullRenderer`。相机使用 `rig._physical` 的逐曝光标定与 `native._Exposure._camera` 的模型坐标变换。共享的高斯行支持仅对当前时刻有效。
- 首先检查冻结模型的三目回放与原生 PNG 的对齐误差，完成零增量回归后再分阶段开放适配。模型归一化尺度按已加载的 35K 自动读取。
- 缺少独立非地面三维行标签时，`verified_non_ground=None` 锁定所有中心。后续如要开启几何分支，标签必须与同一 checkpoint 的静态行顺序、数量和版本一致。几何分支仅从多帧实测深度获取梯度。
- `scope` 只表示深度支持和裁剪有效。不能把它传给 RGB 损失的 `accepted`。当前 `require_rgb` 拒绝该版所有候选。新版本须单独绑定每个原始时刻、相机、源图哈希、可信掩码和独立评测回执。

**免责声明**　已运行的仅为 CPU 图像与数据核验，未创建 CUDA 实例、前向推理、优化高斯或改动 35K 原件。完整可微光栅接线与实际质量提升尚待 GPU 验证。
