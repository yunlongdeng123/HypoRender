# 场景 065 的 20K 同步分层诊断

```mermaid
flowchart LR
 A[冻结断点] --> B[只读分层渲染]
 C[实拍与原有两组渲染] --> D[同帧核验]
 B --> D
 E[实例标签与激光回波] --> F[贡献与深度复核]
 D --> F
 D --> G[双向光流对齐]
 G --> H[异常索引与时序图]
 F --> H
 D --> I[三路九宫格]
 H --> J[离线播放器与报告]
 I --> J
```

场景含 199 个时刻，每时刻正前、左前和右前各一个视角，视频按 10 fps 编码。保留原始零基帧号。诊断未执行优化器更新。597 张 20K 合成图均在编码前与既有结果逐像素哈希一致。索引选取 133 个回看点，完整记录保留 597 份观测和 594 对相邻帧。对数深度、动态权重与热图取自原始数值。

## 主要观测

右前黑车 a3 从 68 至 198 帧连续有近车疑似错挡。全部相机 6,777,039 个深度可比网格中有 72,443 个满足筛选条件。32,975 个在 9 格以外。58,138 个可明确归于 a3。左前与右前的近车灰斑平均动态权重分别为 92.73% 和 82.52%，正前平均静态权重为 84.05%。各类指标定义、分母与全序列入口见生成的 report.html。

## 在原实验机核对与复现

从本目录运行。环境沿用同项目的几何训练与 20K 评测。工作目录相对实验根为 s1_geometry_20261231/review20/health20。清单定位见 evidence.json，包括断点、图像清单、原生分层清单、脚本及各路成片的 SHA-256。已产出的分层数组仅存实验盘。只需重新生成报告时直接运行最后的构建命令。

```bash
N=/root/autodl-tmp/_wsjob/s1_geometry_20261231
D="$N/review20/health20"
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
df -B1 -T / "$N"
test -f "$N/scale25/PAUSE_AFTER_STAGE"
mkdir -p "$D/layers"
# Only for a fresh output area on the original experiment host.
if ! test -f "$D/layers.json"; then
  "$T" -IBu capture20.py --check &&
  CUDA_VISIBLE_DEVICES=0 "$T" -IBu capture20.py --gpu || exit 1
fi
for k in 0 1 2; do
  file=(front left right)
  if ! test -e "$D/${file[$k]}.mp4"; then "$P" -IBu movies.py "$k" || exit 1; fi
  "$P" -IBu probe.py "$k" || exit 1
done
"$P" -IBu build.py "$D"
```

## 离线复核

播放器依赖 index.html、data.js 和 front.mp4、left.mp4、right.mp4。报告依赖 report.html 和相邻的轻量指标记录。若需在工作站构建，使用三路成片及对应的同名 JSON 和 -probe.json。脚本从文件目录解析依赖。媒体、训练数据、分层张量及权重均留在 Git 之外。

```bash
python -B build.py "$D"
python -B qa.py "$D" "$QA"
python -B report_qa.py "$D" "$QA"
python -B temporal_qa.py "$D" "$QA/timing.json"
python -B sync_qa.py "$D" "$QA/playback.json"
```

浏览器测试使用 Playwright 和本机 Edge。timing.json 核对短程播放、实际绘制与深链接。playback.json 记录三机完整播放时播放器和各画布的帧号。probe 结果中的 -1 表示四个子像素未能同时由同一车辆贡献至少 50%。实例编号为写入通道编码减一。

免责声明　全序列来自同一训练场景。帧、相机和像素之间存在相关性。几何候选来自模型输出与已复核回波的冲突，可能受成像与分割误差影响。仅静态渲染同时移除了全部动态车辆，无法替代逐车删除、横移与仿真闭环验收。
