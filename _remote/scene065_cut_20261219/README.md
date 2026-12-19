# Scene 065 · a17 左切与感知反馈

[交互回放](../../deliverables/research/scene065_edit_20261213/progressive/gpu/full.html#recam) · [复核数据](../../deliverables/research/scene065_cut_20261219/checks/diagnosis.json) · [同位姿对照](../../deliverables/research/scene065_cut_20261219/checks/matched.json)

```mermaid
flowchart LR
    W[已提交世界状态] --> S[35K 三目标定渲染]
    S --> C[可选原车位路面清理]
    C --> D[可选正前视 ReCam]
    D --> U[UniAD 轨迹]
    U --> T[跟踪控制器]
    T --> E[自车运动学]
    W --> H[最近 11 个状态]
    H --> P[固定加塞或意图约束 SMART]
    H --> A[a3 日志或 SMART]
    P --> N[下一个世界状态]
    A --> N
    E --> N
    N --> X[车框接触与终止]
    N --> W
```

## 观察

冻结 scene-065 的 S1 35K，统一使用车辆候选表。自车从 raw010 起受 UniAD 驱动，前两次决策预热。世界 10 Hz，策略 2 Hz，终点 raw115 或首次接触。所有对照均用同一套直行指令、车辆动力学和端到端模型接口。

| 输入或干预 | raw065 至 095 的 a17 匹配 | 首次接触时刻 | 终帧自车速度 |
|---|---:|---:|---:|
| 原生三目 | 0/7 | 9.675 s | 2.99 m/s |
| 清理 a17 原位置 | 0/7 | 9.670 s | 3.05 m/s |
| 原生三目，降低跟踪门限 | 0/7 | 9.690 s | 3.00 m/s |
| 清理后按决策实时修复正前视 | 2/7 | 9.735 s | 2.99 m/s |

1. 固定轨迹在 raw018 开始侵入，raw028 车心跨线，raw040 完全越线。未加塞自车也从 raw010 减速。L1 回放未加塞组控制量在 raw098 接触，L1 自由闭环在 raw097 接触。
2. L2 仅将 SMART 所见的自车历史换为未加塞轨迹，原世界在 raw030 前后向 a3 提供相同的其余条件。raw030 选出的动作不同，raw031 首次出现位置和画面差异。到 raw035 两组自车位姿仍相同，UniAD 首次收到不同像素并改变控制。完整配对见 paired.json。
3. L3 以候选重排实现左切意图，其他相关车辆先只接 a3。到 raw115 未接触，a17 距自车纵向净距约 7.51 m。raw097 时 a17 比固定轨迹多向前约 12.2 m。同难度的避让能力需另行比较。
4. 原生 L1 在 raw065 的 a17 候选仍接近目标，分数 0.285 低于 0.35。全局降低保活与输出门限至 0.12 后，轨迹 0 在后七次都到达运动预测模块。统一事后匹配仍要求车辆分数至少 0.30 且最近物理车辆为 a17，中心误差不超过 2.5 m。跟踪内部 ID 只用于诊断。
5. 原生组从 raw070 的 6 个规划点投影到固定的未来 a17 位置，最后一个点已与车框重叠。按自车当前朝向和路径切向分别检查，raw100 两种投影分离量均为负。该检查只在回合结束后执行。raw090 起把控制改为按每秒 6 m/s² 的变化率增加制动至 3 m/s²，并逐步回正，最小纵向净距约 0.17 m，到 raw115 未触车。更早制动可能被照日志行驶的 a0 追尾。
6. 同位姿对照复用扩散组的实际世界状态和三目标定，独立重置模型并重放历史。原始扩散输入、框与规划逐值重放通过。仅替换正前视固定下方中央区域也能恢复 raw065、070 匹配，只替换外围不能恢复。画面区域按固定像素定义，包含邻近路面。
7. 实拍与 35K 的独立原轨迹试验见 uniad/road_pair.json。保持三前视和三后视黑图补位，18 个评测时刻里分别有 8 次和 9 次半秒规划距离小于按 −6 m/s² 直线制动计算的下界。驾驶接口、迁移域与控制目标的适配值得继续排查。

## 执行与物理含义

- 主对照选用与规划时间累积轴匹配的 [UniAD v1.0.1](https://github.com/OpenDriveLab/UniAD/releases/tag/v1.0.1)，启用历史位姿差分。main1 和 pose1 记录旧权重在原始输入和历史修正下的排查。版本与对齐见 [UniAD](uniad/README.md)。
- 路面清理由 [传感器](sensor/README.md) 单独启用。在线 [ReCam](recam/README.md) 从 raw060 到 raw095 分别在八次决策处理正前视，左右前视取本轮重渲染。每次读取截至当前的连续 17 帧，端点重复到 121 个位置，12 步，seed 0，只读取最后一个真实时间位置。扩散耗时约 305.5 秒。无未来 RGB 输入。初始 raw000 的自车速度由原始 000 到 001 估算，固定横移轴预先由日志方向确定。
- 位置、速度、角速度和相机曝光按每步实际自车状态构造。自车位姿采用后轴参考，车辆中心前移 1.458 m。跟踪器使用前 1.5 秒轨迹，纵向加速度限幅 −6 至 2.5 m/s²，前轮转角上限 0.40 rad。车框碰撞由物理状态的分离轴检查和帧间细分决定，细分首次命中的时间采样间隔约 5 ms。表中速度为接触所在仿真步的终点速度。
- [SMART](smart/README.md) 在 CPU 运行。附带合成控制实验只测意图响应，起点与完整闭环不同。Qwen 目录仅有 CPU 准备，未接入此次反馈。

## 复验

优云智算工作目录为 `/root/autodl-tmp/_wsjob/scene065_cut_20261219`。使用同级项目资产以及各服务说明中的运行环境。大文件、原始画面及中间状态留在优云。已有结果目录不可覆盖，以下命令在独立空目录执行，默认调用原生传感器。需要先验证四个离散时刻，随后验证 17 帧，再运行短回合。模拟时钟固定，等待模型的墙钟耗时不计入世界时间。

```bash
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -B world.py
"$PY" -B run.py sensor clip1
"$PY" -B run.py loop pilot1 --end 30
"$PY" -B run.py loop v101 --v101 --counter --late --log-context
"$PY" -B run.py loop road101 --v101 --clean
for d in v101 road101; do "$PY" -B audit.py "$d"; done
"$PY" -B run.py loop native115 --v101 --end 115 --all-views --resume v101 --counter --late --log-context
"$PY" -B run.py loop clean115 --v101 --end 115 --all-views --resume road101 --clean
"$PY" -B phase.py gate115 --gate --levels L1,base
"$PY" -B phase.py diff115 --diffuse --grid hold121 --start 60 --levels L1
for d in native115 clean115 gate115 diff115; do
  "$PY" -B audit.py "$d"
  "$PY" -B review.py "$d"
done
"$PY" -B frozen.py diff115
"$PY" -B compare_front.py
"$PY" -B paired.py all >paired.json
"$PY" -B diagnose.py native115 clean115 gate115 diff115 >diagnosis.json
```

每个回合保存逐帧状态及图像回执。扩展时对 raw000 至 raw080 重新执行策略、动作与世界更新，仅在世界姿态完全相同的情况下复用已核验图像。逐步核对重放的物理状态、已执行动作、SMART 决策、规划与模型输入摘要。界面用本地 D 盘的轻量预览，`pack.py --require-video` 校验媒体摘要。在线 ReCam 标签页只播放策略读取的三目和终帧，其余连续原生与清理回合可按 10 Hz 逐帧查看。

**免责声明**　这是单场景的短回合实验。三后视缺失、近景高斯误差、生成细节和路面插值均可能影响模型。匹配数不能直接代表召回率。该对照未单独识别后三路缺失的贡献，也未证明 UniAD 在训练域内存在同样问题。无接触只统计到观察终点。
