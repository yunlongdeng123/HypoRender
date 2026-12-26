# 物理相机颜色接入

[基线 A 的运行时复核](baseline_test.json) · [原始标定实验](../../s1_median_seam_20261226/README.md)

```text
               每组冻结的高斯断点
                        ↓
             三台物理相机按各自位姿渲染
                        ↓
        合成 RGB、环境颜色 E、不透明度 α
               ↙                    ↘
   480 个训练观测的采样统计          117 个留出视图
      ↓        ↓                         ↓
  RGB 误差   同图天空差分       原始 RGB   共享天空方向修正
      ↘        ↙                            ↓
       联合标定 ──────────────────→ 各相机独立颜色响应
             绑定断点 SHA-256                ↓
                                      显示 RGB 与评分
```

每个模型单独重标定。固定原始 RGB、深度、不透明度、语义与场景状态，显示图使用独立的 `display_rgb` 字段。训练 C、D、E 时不把颜色分支的梯度传回几何。

## 输入与输出

`capture.collect(b, p, out)` 放在正式物理视图导出末尾的无梯度阶段。输入依次为当前渲染器、断点、原生留出目录。在 `out.parent.parent / "appearance"` 保存各机位训练充分统计量、原图摘要、留出图的浮点合成 RGB 及有效环境透过率。每组单独的后处理读取该目录，输出 `pred/`、`fit.json`、`supported.npz`、`predictions.json` 和 `metrics.json`。模型和缓存留在优云。

1. 固定原生 480×320，实际训练时刻为 raw000–198 中除以 5 余数不为 4 的 160 个时刻。每幅图在固定的 4×4 网格内采一处，三目共 4,605,324 个有效位置。天空用同图相隔 12 像素的成对位置共 1,470,195 对。只在训练阶段读取有效区域和天空语义来构建拟合量。
2. 模型分别给左前、正前和右前使用固定的 3×3 矩阵和偏置。全视角共享 1° 球面修正网格。令 T 为 (1 − α) 乘以 E 至少一通道偏离 0.5 的指示值。显示颜色等于合成 RGB 加 T 乘天空修正，再以 0.5 为中心施加当前相机的仿射变换。
3. 每台相机累加显示 RGB 误差的平方和，并加入同图天空差分误差的平方和。差分权重为该机位采样像素数除以两倍像素对数。保留前轮方向网格与响应的正则项，交替解线性系统。使用训练充分统计量独立求解后再读留出图进行评分。
4. 右前、正前两个方向分别用标定边界、实拍对应样本和邻域对照测接缝。色差统计保留预测与实拍的有符号差残差。详细定义沿用前一轮报告。输出的 `metrics.json` 中，亮度指标按实拍、原生、校色排列，PSNR 按原生、校色排列。差值为校色减原生。

## 复核命令

从 `_remote/s1_surface_20261226` 执行，各实验输出目录由正式导出器创建。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
G=/root/autodl-tmp/_wsjob/s1_surface_20261226
"$T" -B appearance/replay.py
"$P" -B appearance/post.py "$G/appearance/A" --replay-A
"$T" -B appearance/test_runtime.py
# 每组只在正式捕获和原生导出均完成后执行
for name in B C D E; do
    "$P" -B appearance/post.py "$G/$name/appearance"
done
```

B 由 `mass.py B` 写入新采样目录。后处理按断点摘要匹配[旧版 B 的原生留出清单](B_source.json)，复核清单与全部 117 张原生图的 SHA-256。C、D、E 分别读取同组的 `job/holdout`。仅更新采样目录中的衍生文件，原生图与断点保持只读。

## 渲染器接口

```python
from appearance.runtime import Appearance

op = Appearance(model_dir, checkpoint_sha256).to(device)
view = b.scene.get_physical(raw, camera_name)
output = op.render(b, view, training=False, aux=False)
native_rgb = output["render"]
display_rgb = output["display_rgb"]
```

`op.render(..., enabled=False)` 直接透传原生渲染结果。启用时共用相机生成的同一次射线采样，经源世界旋转逆变换查询方向修正，避免随机采样抖动与纹理错位。输入应为真实物理查询，若调用方已完成自定义渲染，可直接提供 `op(package, source_dirs, camera_name)`。默认隔离图像梯度。若要在独立颜色优化中更新响应及方向场，可按 `trainable=True` 实例化。`training_terms` 在训练图上提供像素项和差分项，完整训练集累加后再加一次 `prior()`。只有显式设置 `scene_grad=True` 才允许从校色结果向原图和透明度反传。

## 基线复核结果

基线 A 的 597 个原始视图使用归档浮点分层重放，原生 RGB 最大像素差为零。重新标定的方向网格、响应和 117 张输出 PNG 的散列值逐项一致。三目 PSNR 为 24.337 → 24.589 dB，右前绝对接缝 9.705 → 3.386，正前反向 3.551 → 3.474。实际相机 FP32 射线与双精度基准共有 51 / 53,913,600 个通道相差 1 个码值。480 张训练图的可微损失之和与独立求解器相差 4.87 × 10⁻¹⁰。两个损失项的梯度均有限且非零，单机位梯度只进入其独立响应和共享方向场。

**免责声明**　基线复核使用生产版物理标定、CPU 相机数据容器和原始方向生成函数，光栅化结果来自已冻结的 GPU 浮点分层。A 的重放及训练梯度测试不代表新断点的效果，也不代表联合更新几何后的效果。
