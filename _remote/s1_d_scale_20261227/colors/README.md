# D 续训图像与共视评价

```text
 每个断点 → 三目物理渲染 ───────────────→ 原生 117 图 ──┐
                 │                                    │
                 ├→ 480 个训练观测 → 联合颜色标定      │
                 │                     ↓              │
                 └→ 117 份留出合成层 → 校色 117 图 ───┤
                                                      ↓
 实拍、OmniRe 40K、A 与 D 的 5K 结果 ────────→ 同帧评分与配对比较
```

10K、15K 在各自冻结的断点上复用[首轮校色方法](../../s1_surface_20261226/appearance/README.md)。训练时刻、机位、光线和采样协议保持一致。每个断点用 160 个训练时刻标定三台相机的独立响应与共享天空方向场，保留同图相距 12 像素的天空颜色差分项。校色不写回高斯，不读取留出图拟合参数。

## 正式入口

在无梯度物理导出阶段，将 117 张原生 PNG 写入 `out/pred` 后执行以下代码。目录 `out` 为 `10k/job/holdout` 或 `15k/job/holdout`。输出包括 `appearance/capture.json`、`appearance/stage.json`、训练统计量和留出图的浮点合成层。

```python
from colors.capture import collect
collect(b, p, out)
```

从 `_remote/s1_d_scale_20261227` 运行。若已算过原生或校色评分，可复用通过校验的相应目录。

```bash
set -eu
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
G=/root/autodl-tmp/_wsjob/s1_d_scale_20261227
S=../s1_surface_20261226/score.py
for arm in 10k 15k; do
    base="$G/$arm"
    "$P" -Bu colors/post.py "$base/appearance"
    "$P" -Bu "$S" "$base/job/holdout/pred" "$base/score_pred"
    "$P" -Bu "$S" "$base/appearance/pred" "$base/score_color"
done
"$P" -Bu colors/evaluate_views.py
```

`records/visual.json` 同时汇总 A5K、D5K、D10K、D15K 的原生及校色结果和同帧 OmniRe 40K。加号表示校色。S1 各组统一保留 39 个时刻用于评价，OmniRe 40K 拟合过全部 199 个时刻。

- `visual_labels` 对应图像指标。共视指标按 `labels` 排列，第一项是实拍。
- `groups` 的配准偏移只统计实拍与全部方案均成功的样本，`success` 保留各自成功数。除逐车、左右相机对与静态区域外，另列剔除 a19 的结果。
- `differences` 的偏移仅使用实拍和当前两个方案都成功的样本，差值为后项减前项。95% 区间以连续 10 个原始时刻为块，配对重采样 5,000 次。配准偏移单位是像素。

## CPU 复核

```bash
"$P" -Bu colors/post.py --replay-D5K
"$P" -Bu colors/evaluate_views.py --self-test
```

[重新标定 D5K](refit_5k.json) 与原始方向场、响应参数和 117 张 PNG 的 SHA 逐项相符。[A5K、D5K 与 OmniRe 对照](visual_5k_check.json) 复用原始图像评分，核对 15 组统计及此前共同的 6 组配对差异。两个复核入口均不生成正式 10K、15K 的汇总文件。
