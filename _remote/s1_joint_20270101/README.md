# 动态高斯可见性损失与局部中心联合优化

[实验报告](report.html) · [逐车指标与校验记录](evidence.json)

```mermaid
flowchart LR
  A[车身身份与轮廓] --> D[原有可见性损失]
  B[多帧背景与激光] --> D
  D --> E[两组均更新尺度和不透明度]
  D --> F[仅位置组更新局部中心]
  G[原 RGB 与几何目标] --> H[联合场景优化]
  E --> H
  F --> H
  H --> I[冷加载与原景删除横移]
  I --> J[几何与实拍评分]
```

## 试验设计

场景 065，199 个时刻，三相机全量训练。两组从同一组原始种子开始，各 611 步，原有位置学习率、动态增密与剪枝保护、静态背景、逐列曝光和采样配置相同。使用真实训练器 R 阶段的短测模式。首轮采到全部 597 张图。第 500 步 RGB 从 480 × 320 升至 960 × 640，几何网格保持 480 × 320。第 600 步覆盖首次动态拓扑更新与完整保存。另用独立进程从位置组第 600 步恢复，验证完整状态并重放第 601 至 611 步。重放只作工程校验。

- `shape` 为对照组。继承 [可见性约束](../s1_visibility_20270101/README.md) 的车身覆盖、边缘保护、回波前排斥和无可靠深度时的软轮廓约束。只把这项损失的尺度及不透明度偏导接到原优化器。常规 RGB 等损失继续更新位置。
- `center` 为位置组。只增加可见性正项与负项对车辆局部坐标的偏导。两组均计算这两个分量，只有位置组回传。沿用原有身份权重 0.1 及 2,000 步线性预热。使用原始优化器的坐标约束。上轮代理的 20 厘米额外位移限制未移植，避免限制原有 RGB 梯度。
- `position.py` 复用冻结适配器，在单进程训练调用内替换偏导提取函数并立即还原。保留原屏幕梯度缓冲，新增路径与颜色、静态参数和位姿断开。增密仍读取原生屏幕梯度。后续场景状态会随位置变化。无新增优化器状态，推理沿用原始渲染器。
- `run.py` 在独立短测目录中调用原训练器。检查原始输入、身份准入回执、各暂停标记和脚本校验值。只接受两组短测及同组恢复，正式训练入口和旧停止标记保持原样。所有试验中间状态留在服务器。

## 评价

- `measure.py` 在独立进程加载原始短测第 611 步完整断点。在同一组 14 车、90 个物体观测上渲染原景、删除，以及 166 次通过预检查的 0.75 米横移。按目标车在实际场景中的合成权重计算车身与车外贡献。激光指标另用目标车独立渲染，21 个深度界限，回波前保留 0.25 米加深度 1.5% 的余量。未知区和轮廓外近区均保留。横移区域按原评价合同采样左上子像素。`blocked` 表示遮挡检查区域的合成可见贡献，与旧代理中计算的回波前贡献不同。
- a17 右前第 55–61 帧及 a1 左前第 167–173 帧读取冻结 20K 标出的原灰斑位置。两组比较全部原生坐标，分母分别是 524、758。灰斑误差指这些固定坐标与实拍间的 RGB 平均绝对误差。移除后误差仅在原灰斑上评价。报告中的黄框是这些坐标外接矩形加 4 像素留白。
- `photo_pairs.py` 使用原场景的 CPU 评分程序和已校验本地权重，按真实物理相机图像评价。每个观测至少 128 个几何格。核心掩膜小于 8 格时跳过核心评分。每个对象先对画面取均值，再对车辆等权平均。几何指标在每辆车内按有效像素数合并。区间按车辆配对、有放回重采样 10,000 次，种子 20270101。
- `centers.py` 在服务器内读取两个断点，按原始唯一编号取交集，校验身份，排除新生子点，计算局部三维坐标的欧氏距离，转换为毫米。该距离衡量两组最终位置的差异，训练日志里的位移则相对同一初始位置。梯度强度比为两项都非零时同一步的全局范数之比，取中位数。
- `collect.py` 验证样本顺序、训练分辨率、断点 SHA-256、完整恢复、重放、评分区域和最终冻结权重。原始账本位于实验目录下的 `shape/smoke`、`center/smoke` 和 `center/replay`。逐组渲染回执见各组 `render/metrics.json`。原始三维参数、图像序列和完整状态均留在远端。

灰斑的直接监督统计在每帧内去除重复网格。第 611 步回放在标注时刻、训练分辨率上使用原始车辆特征、激光前缀、轮廓与分级预算。仅计算权重大于零且超过容许值的格数。该项记录的是断点回放中的超限情况，训练日志中的梯度统计则来自带随机时间偏移的实际更新。

## 复现命令

在包含冻结依赖的等价实验环境运行。保留已完成的现场。在新的实验卷创建与下列命令一致的空目录，保留几何阶段的 `runtime`、原始场景、传感器数据、指标权重、历史掩膜、逐车协议和停止标记。启动目录为本文件所在目录。

```bash
set -eu
export T=/root/autodl-tmp/envs/drivingeditor/bin/python
export P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
export N=/root/autodl-tmp/_wsjob/s1_geometry_20261231
export D="$N/joint01" H="$PWD" G="$PWD/../s1_geometry_20261231"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir "$D"
df -B1 -T / "$D"
"$T" -IBu run.py check
"$T" -IBu photo_pairs.py check
"$T" -IBu - <<'PY'
import os,sys,tempfile
from pathlib import Path
sys.path[:0]=[os.environ['H'],os.environ['G']]
import render_new as rr
with tempfile.TemporaryDirectory(dir=os.environ['D']) as d:
    tr,cap=rr.route(Path(d))
    import measure
    print(measure.check())
PY
bash short.sh shape-smoke center-smoke center-replay shape-render center-render
"$P" -IBu centers.py
"$T" -IBu photo_pairs.py score
"$P" -IBu collect.py
"$P" -IBu report.py
```

仅 `short.sh` 中的训练、重放与渲染进程使用 GPU。报告直接读取同目录的 `evidence.json`。本地展示图片为 `shape/{a1,a17}.png` 与 `center/{a1,a17}.png`，对应实验卷同名组别 `render` 下的关键帧。图片校验值见 `render[组别].cases[车辆].image`。未附图片时报告仅显示数值。时间戳、执行时长与打包状态可能随复现变化。

**免责声明**　此次短测仅检验可见性梯度在真实场景中的早期行为。两组使用同一场景与单个随机种子。评测画面参与了训练，未评估新视角泛化或下游仿真闭环。
