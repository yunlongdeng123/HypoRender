# 动态高斯可见性约束的几何对照与冻结回放

[查看实验报告](report.html) · [逐车结果和校验摘要](evidence.json)

```mermaid
flowchart LR
  A[多帧背景与激光] --> B[逐列曝光投影]
  C[车辆轮廓与身份] --> B
  B --> D[几何拟合与分裂对照]
  B --> E[冻结场景光学厚度优化]
  D --> F[越界与横移检查]
  E --> G[逐帧合成与实拍误差]
```

## 数据与结论

- 单车几何代理使用上一轮的 `limited` 参数、校验后的多帧轮廓证据及固定时刻清单。每车 24 个拟合观测，另有共 90 个检查观测。两次完整运行的单车记录和参数摘要完全一致。沿用前一轮逐车配对筛查，中心可调通过小规模试验筛查，定向分裂相对随机方向未通过。
- 对每个高斯分别统计车身正证据与车外负证据。分数按投影面积归一化，同一原始时刻的多相机只算一次时序命中。两侧命中都至少跨两个时刻，按累积量的调和平均排序，最多取每车种子数的 15%。原位复制、随机方向、冲突方向共用候选。子点不透明度取 1 − √(1 − α)，重合时保持峰值。分裂时子点沿相反方向各移 0.6 个标准差，最多 12 厘米，尺度乘 √0.88。可调组局部中心对初始位置的偏移上限为 20 厘米。
- `frozen.py` 使用已知灰斑坐标选出累计可见贡献达到 95% 的高斯，临时移除以测量后层遮挡。`optics.py` 独立按传感器证据拟合，每条射线计算 τ = Σ −log(1 − rᵢαᵢ)，rᵢ ∈ [0,1] 由全车所有观测共享。有效深度前保留 0.25 米加深度 1.5% 的余量，缺测时按上轮软轮廓预算。车身以原始覆盖和 98% 两者中较小者作软下限。每 2 × 2 个几何格轮换采一个原生像素，40 步有界优化。分别使用窗口外 24 个观测及合并窗口后 31 个观测，从全保留状态解算。灰斑与 RGB 误差均不参与求解。
- 原生回放按冻结场景联合透射率计算，使用相同的原灰斑坐标。七帧汇总先累加分子和像素数。几何占用覆盖全部对应像素，RGB 误差仅比较移除目标后其余场景覆盖至少 98% 的对应像素。每车逐帧记录见 `optics.results`，位置与贡献见 `summary`。位置微调、直接删除、临时光学衰减是不同干预。

## 复现

使用同一服务器的场景 065，保留 `s1_visibility_20270101`、`s1_health20_20270101`、`s1_review20_20270101` 和几何阶段原始依赖。原始实验卷相对路径为 `_wsjob/s1_conflict_20270101`。复现时在同级目录复制本目录源码至新目录，目录名与新实验卷末级名称一致。原现场只读。保持 `scale25/PAUSE_AFTER_STAGE` 存在。下列命令在新源码目录执行。

```bash
set -eu
export P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export Y=/root/autodl-tmp/_wsjob/$(basename "$PWD")
mkdir "$Y"
df -B1 -T / "$PWD" "$Y"
g++ -O3 -std=c++17 -shared -fPIC spatial.cpp -o "$Y/spatial.so"
"$P" -Bu coordinates.py
for stage in pilot test_complete sensitivity replay; do
  "$P" -Bu study.py "$stage"
done
"$P" -Bu frozen.py
"$P" -Bu optics.py
"$P" -Bu bundle.py
"$P" -Bu report.py
sha256sum evidence.json "$Y/a1.png" "$Y/a17.png"
```

原冻结断点 SHA-256 为 `084ec2511c6e08eecdd118aa2e64953a1ded7a675f2c37085754d31afc74b4b5`。原始指标 SHA-256 为 `dbc76185b74e6e2fab40a8dd3f656a839cbbeb33034ac3809b9c7f9a11598581`。计时及运行回执随复现变化。比较 `means`、`pairs`、`summary` 与逐车结果。两张说明图留在实验卷，摘要在对应关键帧的 `stats.image`。与 HTML 放在同一目录可查看黄框对照。Git 只保存代码、报告和指标。

四车先导、四车样本内敏感性检查和 14 车复跑分别计时。首次完整试验因投影浮点差异中断，历史结果改在原投影上精确核验，新投影另设 0.003 格精度检查。两次光学试运行触及内部容量保护，最终使用统一交错采样。汇总只读取完整通过的结果，未更新正式权重。

**免责声明**　这组实验只检验几何机制和临时外观变化。冻结 20K 已使用全部训练时刻，合并窗口的结果为样本内检查。正式训练和编辑后的画质仍需单独验证。
