# HypoRender · 原生三目闭环接入

[系统协议](../../../docs/v91/PROTOCOL.md) · [接口实现](../../../motion_proj/hyporender/) · [实验汇总](checks/summary.json) · [资源记录](checks/resources.json)

2026-12-14，Waymo scene-065。**自车动作已经能改变下一步世界状态和重新渲染的三目画面。** 在 a9 制动分支中，执行视觉策略与固定自车动作重放的最大位置差为 3.41 厘米。改变 a20 起步后，单独隔离 a9 跟车反馈对自车位置的影响，最大差为 3.41 毫米。

```mermaid
flowchart TB
    Traffic("StreetWorld 下游仿真<br/>IDM · 自行车运动学 · 时钟")
    subgraph HR["HypoRender"]
        State("不可变世界快照<br/>在场名单 · 绝对位姿")
        S1("S1 35K 三目原生渲染<br/>逐路曝光 · 遮挡 · 阴影")
        State --> S1
    end
    Driver("SSDLite 与纵向控制<br/>正前车辆框 · 自车速度")
    Audit("独立核验<br/>道路 · 接触 · 观测摘要")
    Traffic -->|完整交通状态| State
    S1 -->|三目 RGB| Driver
    Driver -.->|加速度| Traffic
    Traffic -->|占用与扫掠碰撞| Audit
    S1 -->|深度与实例归属| Audit
    classDef ext fill:#161b22,stroke:#64748b,color:#f8fafc
    classDef core fill:#0a2520,stroke:#10b981,color:#ecfdf5
    class Traffic,Driver,Audit ext
    class State,S1 core
    style HR fill:#051412,stroke:#10b981,stroke-width:2px,stroke-dasharray:6 4,color:#10b981
    linkStyle default stroke:#8193a8,stroke-width:1.5px
```

## 接入范围

- [外部交通适配器](../../../motion_proj/hyporender/traffic.py)复用现有 StreetWorld 下游 World、TrajectoryIDMPolicy、运动学自行车积分和已有物理环境。原生 StreetWorld 版本为 `73846ed4`。道路、占用、扫掠碰撞和时钟由外部实现维护。a20 为黑色皮卡，a9 为白色 Mazda，a3 为右侧黑色轿车，a0 为后车。
- [状态接口](../../../motion_proj/hyporender/state.py)冻结每步完整交通快照。按场景与轨迹 ID 绑定车辆。分支、仿真步、仿真时间和 raw 分开记录。重复查询不推进时钟。身份冲突、错误位姿、缺失对象或过时的反馈会触发错误。
- [三目渲染器](../../../motion_proj/hyporender/s1.py)在每个 raw 用受控车框相对同帧日志车框的刚体变换，联合更新三维资产和关联阴影。三路使用自己的曝光位姿与内参，地图原点按 raw 对齐。每路返回 480 × 320 原生 RGB、深度、透明度、归属和标定。raw070 的 26 个在场交通对象中 13 个仅保留物理状态，包含 a0。
- [视觉跟车](../../../motion_proj/hyporender/vision.py)对三路逐张运行预训练 SSDLite。正前视选择覆盖主点横坐标、底边最低的车辆框，以 1.9 米宽度先验估距，结合自车速度输出纵向加速度。侧路只统计检测。策略接口隔离车辆真值、实例归属、深度、未来轨迹和干预名单。
- [闭环调度](../../../motion_proj/hyporender/loop.py)先查询观测，再计算并执行动作。外部仿真以 0.1 秒推进，主试验 raw070–086 共 1.6 秒。受控车辆用当前步的干预量，各路沿用自身资产曝光位姿。离线双窗 ReCam 不进入该策略。

## 配对实验

同一初态启动，a20 初速度为零。五个主分支的世界摘要、三路 RGB 和几何摘要、策略输出及物理记录在 raw070–073 完全相同。raw073 观测之后施加第一条不同指令。表中为外部仿真器给出的最小前向净距。

| 分支与逐步记录 | 自车动作 | 交通干预 | 状态 / 决策 | 最小净距 |
|---|---|---|---:|---:|
| [基线](checks/baseline.json) | 视觉跟车 | a20 保持静止，a9 采用 IDM | 17 / 16 | 7.108 m |
| [a9 制动](checks/brake_a9.json) | 视觉跟车 | a9 加速度设为 −3 m/s²，速度下限为零 | 17 / 16 | 6.468 m |
| [固定自车动作](checks/replay_ego.json) | 执行基线动作，另算视觉动作 | 同一 a9 制动轨迹 | 17 / 16 | 6.433 m |
| [a20 起步](checks/start_a20.json) | 视觉跟车 | a20 加速度设为 2 m/s²，a9 采用 IDM | 17 / 16 | 7.310 m |
| [固定 a9 轨迹](checks/replay_a9.json) | 视觉跟车 | a20 同样起步，a9 重放基线加速度并核对实际位置 | 17 / 16 | 7.099 m |
| [删除 a3](checks/delete_a3.json) | 视觉跟车 | 起始时从控制、日志和碰撞名单同步移除 | 4 / 3 | 10.784 m |
| [恢复](checks/restore.json) | 视觉跟车 | 从未删除状态复位 | 3 / 2 | 11.135 m |

**a9 制动与动作反馈**　相对基线，raw074 正前 RGB 和策略动作首次变化。固定自车动作时，基线与制动分支的自车位置逐步相同。保持 a9 制动轨迹相同，改为执行视觉动作后，raw075 自车位置与三路 RGB 均发生变化，raw077 后车 a0 的位置开始变化。最大分支差分别为 34.11 毫米与 5.50 毫米。

**a20 起步与 a9 跟随**　相对基线，a20 前移 1.690 米，a9 最大位置差 0.207 米。即使固定 a9，raw074 的自车动作也会变化。要隔离 a9 跟车反馈，应比较上表的两组 a20 起步试验。两组 a20 的轨迹完全相同，raw075 的 a9 位置、正前图像与自车动作开始不同，raw076 的自车位置与两侧图像随后改变。最大自车位置差为 3.41 毫米。

**世界删除与视觉缺失**　删除 a3 后，raw070 参与占用检查的对象从 26 减至 25。正前与右前的 a3 归属从 5,847 和 1,485 像素降为零，4 个状态中三路均无该实例归属。仅将基线正前输入置黑时，策略加速度从 −0.065 变为 +2.500 m/s²，未执行该诊断动作。世界名单保持不变。

| raw070 正前 · 保留 a3 | raw070 正前 · 删除 a3 |
|---|---|
| ![保留右侧黑色轿车](../../../docs/v9/review_samples/loop070_baseline_front.png) | ![删除后右侧路面上的残影](../../../docs/v9/review_samples/loop070_delete_a3_front.png) |

删除后的右侧路面仍有明显车体残影和暗斑。**物理删除通过，显露区域外观未通过。** 该项后续需检查静态层污染与阴影，并在因果约束下修复。

## 验证与资源

- 7 组共 92 个状态，85 次决策。另做 1 次对象顺序交换查询，共 93 组三目、279 张原生画面。85 次视觉决策与 1 次置黑诊断共 258 张检测器输入。全部状态在道路内，初始及后续接触为零。3 个恢复状态和交换顺序后的图像、几何与标定摘要均与对应基线一致。
- raw070 三路原生图相对已核验的 35K 图像，最大通道平均绝对差 0.000356 灰阶。独立按实际加速度、车速与直行积分重算 85 个状态转换，单步位移最大误差 2.28 × 10⁻¹³ 米以内。
- 单线程 CPU，三路整组渲染 P50 / P95 为 1.147 / 1.867 秒，策略为 0.146 / 0.231 秒，外部推进为 0.053 / 0.089 秒。各段单独计时，未达到 10 Hz 实时目标。
- 峰值进程 RSS 3.46 GiB，采样最小 cgroup 余量 36.98 GiB。启动器限制地址空间 12 GiB、监测 RSS 6 GiB、预留共享内存 16 GiB。CUDA 未初始化，新增训练更新和 OOM 事件均为零。
- 工程检查单列。真实接线先跑 4 步，再执行 6 组 75 状态、69 次决策的首轮接入检查。正式复验增加固定 a9 轨迹、前视置黑和原生参考核对。两轮共有的 75 个状态去除耗时后逐字段一致。首次接线和首轮检查均未重复计入上表。

## 复现

在 v91 仓库根目录执行以下命令，检查轻量记录与实现摘要。Python 单测使用 NumPy 与 Pillow。

```bash
python -B -m unittest discover -s tests -p 'test_hyporender*.py'
python -B scripts/check_hyporender.py deliverables/research/hyporender_closed_loop_20261214/checks
```

真实运行依赖 AutoDL 原有资产和 Linux AVX512F。以 `/root/autodl-tmp/_wsjob` 为根，复用 `streetworld_recam_20261212/{loop,official}`、`hugsim_alignment_20261206`、`scene065_edit_20261213/metric`、`streetworld_iteration_20261212` 和 `S1_front3_vehicle_box_only_20261210`。检测权重保留在远端 Torch 缓存。现场为 `hyporender_v91_20261214/1797238475274436800`。环境、权重及输入摘要见[汇总](checks/summary.json)。

```bash
J=/root/autodl-tmp/_wsjob
PY="$J/streetworld_recam_20261212/official/venv/bin/python"
"$PY" -B scripts/run_hyporender_cpu.py --output "$J/hyporender_v91_20261214/replay_$(date +%s)" --steps 16
```

**免责声明**　以上为单场景、直行、短程原生闭环接入验证。固定宽度估距对车型和截断敏感，缺失前视时策略仍会加速。受控车辆未做亚帧物理积分。结果不能证明通用驾驶能力、长时安全性、实时性能或三路各 199 帧 ReCam 交付完成。
