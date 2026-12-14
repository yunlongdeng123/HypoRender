# HypoRender

**Compositional Counterfactual Rendering for Closed-Loop Driving Simulation**

**面向自动驾驶闭环仿真的高保真反事实编辑与传感器渲染引擎**

[v9.1 系统协议](docs/v91/PROTOCOL.md) · [原生闭环接入](deliverables/research/hyporender_closed_loop_20261214/README.md) · [离线三目报告](deliverables/research/scene065_edit_20261213/progressive/gpu/README.md) · [控制量与间距](deliverables/research/scene065_edit_20261213/progressive/README.md) · [相机和车辆接口](deliverables/research/scene065_edit_20261213/README.md) · [固定参考方法](docs/v9/METHOD.md)

当前车起步、侧方车辆并线、自车制动时，三台相机各自应该看到什么？HypoRender 从同一份世界状态生成各路观测，研究如何在大规模、多实例干预后保持高画质，让车辆身份、遮挡关系、路面和阴影在不同视角和连续时刻相互吻合。

## 闭环中的职责

```mermaid
flowchart TB
    Sim("外部交通仿真引擎<br/>行为 · 动力学 · 碰撞 · 时钟")
    subgraph HR["HypoRender"]
        direction TB
        Recon("三维场景重建与资产表示<br/>S1 · 静态环境与独立实例")
        Edit("反事实世界编辑<br/>多实例增删 · 绝对位姿")
        Render("高保真传感器渲染<br/>生成式补全 · 多目一致性")
        Recon --> Edit --> Render
    end
    Policy("外部驾驶策略与评估<br/>感知 · 预测 · 规划 · 控制")
    Sim ~~~ Recon
    Sim -->|完整世界状态| Edit
    Render -->|多目传感器观测| Policy
    Policy -.->|驾驶动作| Sim
    classDef ext fill:#161b22,stroke:#64748b,color:#f8fafc,stroke-width:1.5px
    classDef core fill:#0a2520,stroke:#10b981,color:#ecfdf5,stroke-width:1.5px
    class Sim,Policy ext
    class Recon,Edit,Render core
    style HR fill:#051412,stroke:#10b981,stroke-width:2px,stroke-dasharray:6 4,color:#10b981,rx:12,ry:12
    linkStyle 0,1 stroke:#10b981,stroke-width:2px
    linkStyle 3,4,5 stroke:#8193a8,stroke-width:1.5px
```

外部仿真器维护唯一的物理世界状态并推进时间。HypoRender 把同一份状态映射到三维资产，联合求解各视角的可见性并生成观测。驾驶策略将动作交回仿真器。即使策略漏检，仍在场的车辆也继续参与碰撞检测。

## v9.1 实验基线

Waymo scene-065 使用 S1 35K。[动态联合查询](motion_proj/hyporender/loop.py)接收外部仿真器的完整快照，按三路曝光重算车辆、阴影与可见性。现有 StreetWorld 下游实现负责 IDM 跟车、自行车运动学、道路与碰撞。视觉策略根据原生 RGB 和自车速度控制纵向加速度。下一步用新状态重新渲染。

[CPU 接入实验](deliverables/research/hyporender_closed_loop_20261214/README.md)验证短程因果反馈、同状态跨镜查询和删车恢复。全程三目 ReCam 仍按离线协议单独验收。新资产插入、实时性能和生成式在线观测仍待验证。

<details>
<summary>scene-065 离线三目实验流程</summary>

```mermaid
flowchart LR
    A[轨迹与标定] --> B[同帧世界状态]
    B --> C[占用与净距核验]
    B --> D[S1 35K 三目渲染]
    D --> E[运动编辑原生图]
    D --> F[a3 双路独立静态层]
    F --> G[固定参考 Qwen]
    E --> H[左前、正前、右前各 199 帧 ReCam]
    C --> I[同帧核验]
    D --> I
    G --> H
    H --> I
    I --> J[跨视角验收]
    J --> K[离线观测接口]
```

</details>

### 离线三目验收

按场景统计 [三路覆盖和验收结果](deliverables/research/scene065_edit_20261213/progressive/gpu/README.md)。每个场景需要三路各 199 帧真实 ReCam 输出，包括原生画面与原轨迹相同的机位。对齐世界状态、相机、曝光和视频时刻，再比较相邻机位重叠区域。通过后开放 [离线观测接口](_remote/scene065_edit_20261213/progressive/tri_observation.py)。[逐路记录](deliverables/research/scene065_edit_20261213/progressive/gpu/checks/tri_delivery.json) 与 [按场景汇总](deliverables/research/scene065_edit_20261213/progressive/gpu/checks/tri_summary.json) 分开保存。

在线闭环另验时间因果性。[a9 两档起步对照](deliverables/research/scene065_edit_20261213/progressive/gpu/checks/compared.json)中，正前原生图在 raw131 首次分叉，双窗 ReCam 却在 raw099 就出现差异。该版本生成的图像仅用于离线分析。

### a3 同帧删除

下图使用同一世界状态和两路独立静态层。raw080 原始画面中 a3 在正前、右前分别占 6,600 和 10,354 个归属像素，删除后两路均为零。正前皮卡车底阴影偏弱。三组成对结果中，raw090 右前另有新增斜白线。

| 正前 · raw080 | 右前 · raw080 |
|---|---|
| ![正前删除结果](docs/v9/review_samples/a3_front_080.png) | ![右前删除结果](docs/v9/review_samples/a3_front_right_080.png) |

[199 帧同步删除与曝光核验](deliverables/research/scene065_edit_20261213/progressive/gpu/checks/a3_sequence.json) · [双路生成与重放记录](deliverables/research/scene065_edit_20261213/progressive/gpu/checks/a3_pair.json) · [白线成因](deliverables/research/scene065_edit_20261213/progressive/gpu/checks/bands.json)

## 代码和记录

- [编辑与复验脚本](_remote/scene065_edit_20261213/progressive/) 使用 [候选车辆映射](_remote/scene065_edit_20261213/candidates.json)。a9 为白色 Mazda，a20 为前方黑色皮卡，a3 为右侧黑色轿车。
- [9 组 199 帧三目运动核验](deliverables/research/scene065_edit_20261213/progressive/gpu/checks/motion.json) 和 [a3 同帧双路删除](deliverables/research/scene065_edit_20261213/progressive/gpu/checks/a3_pair_native.json) 分开计量。实际调用和恢复记录见 [核验目录](deliverables/research/scene065_edit_20261213/progressive/gpu/checks/)。
- [固定参考实现](motion_proj/worldsim_v9/) 与 [三目原始重建流程](_remote/S1_front3_recam199_20261211/) 保留既有模块名和输入约定。代码基准为旧分支的 `13b2cf71a7dd94dcc6496307354ff92ada19707d`，新分支采用独立历史。
- AutoDL 现场位于 `/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric/progressive`。按方案查看 `gpu_runs/<方案>_full01/review/review.json`。a3 观察记录在 `gpu_runs/delete_a3_probe01`。仓库内的 HTML 可在本机挂载对应精选媒体后回放，在线审阅请使用上面的 Markdown 和 JSON。

## 发布检查

在仓库根目录运行 `python _remote/scene065_edit_20261213/progressive/check_v9_publish.py HEAD`。检查使用 Git、Python 和 Pillow，按 300,000,000 字节上限核算每个版本的文件树和全部可达 Git 对象。图片限少量单帧插图，逐个核对格式和帧数。

只向 `research/worldsim-v91-controllable-scene-editing` 发布。本机专用发布仓库的 pre-push 钩子以 `--pre-push --dedicated` 读取推送清单，拒绝其他分支、删除及非快进更新。新克隆需自行安装钩子，或在发布前针对实际候选提交运行上述检查。

**免责声明**　独立仓库包含编辑项目的核心代码与轻量实验记录。权重、数据集、视频、完整帧序列、CUDA 环境和第三方运行时均保留在实验环境。单帧视觉检查不能代替完整时序与驾驶策略验收。
