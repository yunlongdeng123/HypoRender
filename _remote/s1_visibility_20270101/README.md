# 动态高斯可见性约束

[查看机制与逐车结果](report.html) · [轻量记录](evidence.json)

```mermaid
flowchart LR
  A[轮廓和相邻实拍] --> C[背景证据分级]
  B[激光与逐列曝光] --> C
  C --> D[深度前缀或可见轮廓]
  E[车辆高斯] --> D
  D --> F[欠覆盖边缘冲突检查]
  F --> G[尺度与不透明度梯度]
```

## 机制

- `witness.py` 读取已核实的相邻激光扫描。当前回波优先。缺测时使用前后时刻各一张同相机观测，按逐列曝光重投影，逐像素取最近样本，检查深度一致性、颜色和更近的遮挡。深度证据覆盖全幅。相邻回波的预筛选依赖同一数据源，不当作独立统计样本。
- `contour.py` 只在可靠背景语义、有效光学范围、避开身份冲突且无更强几何证据的区域补充软轮廓预算。训练标签不改写。可见车辆与其他车的重叠、无法确认的未知区域沿用原始目标。距离轮廓不足 3 格按距离平方降低权重。
- `visibility_runtime.py` 在隔离进程中于 `tr = child597.bind(out, training=True)` 后调用 `visibility_runtime.install(tr)`。沿用 480 × 320 的几何网格和 500 步后的 960 × 640 RGB 监督。正前训练用原始光学坐标，正前物理评测重新投影，左右相机直接对应。额外一次动态渲染共享相机、时间和逐列曝光，21 个通道分别累计深度界限前的前向透射贡献。一个像素只取一个深度上限，避免惩罚回波后方。缺少合格深度时只约束合成画面中的可见贡献。
- 正项按整车和边缘计算负对数可见概率。负项为 `0.12 Σ w max(0, log((1.001−allow)/(1.001−A))) / max(128, N_body)`。优先级为当前回波、多帧深度、双向光流背景与局部背景，权重和容许值见报告。时序色差阈值为 18 个 8 位色阶，光流往返阈值 1.5 格。激光容差为 0.25 米加深度的 1.5%。
- 对尺度和不透明度逐分量计算梯度。负项与低于 98% 覆盖的车身边缘梯度方向相反时，从负项幅度中扣除最多三倍该边缘梯度幅度，最小为零。新增梯度只接入这两个参数。与原始身份目标共同使用原有预热调度。正式配置、渲染路径和冻结断点均未改写。
- 单车代理固定中心，只拟合各向同性尺度和不透明度。原型中的负项在前 48 步渐入，车身与已知背景监督保持一致。正式训练适配器使用场景总车身面积归一化，单车试验按当前车辆面积归一化。正式场景包含多车竞争与静态遮挡。

## 复现

执行目录为本目录，实验根目录由对应的阶段目录名确定。需要同机的几何阶段、身份种子、编辑支持、20K 分层结果和校验清单。细节见 `prepare.py` 和 `witness.py`。优先复用远端已校验的输入。在新的实验卷复现时可按以下顺序从头生成。保留已有实验现场。

```bash
export P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
export T=/root/autodl-tmp/envs/drivingeditor/bin/python
export X=/root/autodl-tmp/_wsjob/s1_visibility_20270101
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$X"
df -B1 -T / "$X"
"$P" -Bu prepare.py
"$P" -Bu witness.py
"$P" -Bu contour.py
"$P" -Bu validate.py
"$T" -IBu check_adapter.py --cpu
"$P" -Bu gates.py
for stage in 0 2; do
  export REPLAY="$stage"
  root="$X"
  if [ "$stage" = 2 ]; then root="$X/verified"; fi
  for arm in paired guarded limited thin; do
    mkdir -p "$root/$arm"
    g++ -O3 -fPIC -shared -std=c++17 prefix.cpp -o "$root/$arm/support.so"
    args=()
    if [ "$arm" != paired ]; then args=("--$arm"); fi
    "$P" -Bu trial.py "${args[@]}"
  done
done
REPLAY=2 "$P" -Bu collect.py
"$P" -Bu report.py
```

`plan.json` 固定输入选帧和种子，其旧实验臂字段仅留作来源校验。实际实验臂、启动参数及筛查分别以 `policy.py`、`trial.py`、`gates.py` 为准。原先中断的初探未进入任何汇总。首次执行与最终代码重放在单车数值和筛查上完全一致，执行时间与清单另记。报告中的监督覆盖指同位置是否存在这一类证据，检查窗口不用于拟合。单车层面的方向统计与重采样区间基于相同车次配对。

仅在空闲 CUDA 实例做短程真实图验证时调用 `CUDA_VISIBLE_DEVICES=0 "$T" -IBu check_adapter.py --gpu`。它从新初始化构造四个训练观测，检查参数偏导、原始图反向、分辨率切换以及参数版本，跳过优化器步骤。回执位于实验卷的 `gpu_check.json`。生成报告时与汇总记录放在同一目录。

**免责声明**　本轮是几何代理与梯度验证。灰斑、横移与遮挡指标均有各自的评估域，不据此推断整场景画质或仿真闭环验收已通过。
