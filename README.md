<div align="center">

# HypoRender

**Compositional Counterfactual Rendering for Closed-Loop Driving Simulation**

面向自动驾驶闭环仿真的反事实编辑与传感器渲染引擎

[**交互演示**](https://yunlongdeng123.github.io/HypoRender/)　·　[系统协议](docs/v91/PROTOCOL.md)　·　[核心代码](motion_proj/hyporender/)　·　[闭环实验](deliverables/research/hyporender_closed_loop_20261214/README.md)　·　[三目结果](deliverables/research/scene065_edit_20261213/progressive/gpu/README.md)

[![HypoRender 系统示意图。外部仿真器提供世界状态，联合编辑生成三目观测，驾驶策略将动作反馈给仿真器。下方展示独立核验与离线外观修复。](docs/v91/hyporender.png)](docs/v91/hyporender.png)

</div>

前车起步、邻车并线或自车制动时，三台相机各自会看到什么？HypoRender 从同一份三维世界状态生成左前、正前和右前观测，研究车辆身份、遮挡关系和阴影如何随视角与时间变化。

**世界状态是唯一的物理事实来源。** 外部仿真器维护车辆名单、占用、碰撞与时钟。视觉观测影响驾驶决策，动作再由仿真器执行。即使视觉策略漏检，场内车辆仍会参与碰撞检测。

| 查看内容 | 入口 |
| --- | --- |
| 同步回放 | [三目与俯视轨迹](https://yunlongdeng123.github.io/HypoRender/#drive) · [前车移除](https://yunlongdeng123.github.io/HypoRender/?edit=119#editing) · [交通交互](https://yunlongdeng123.github.io/HypoRender/#feedback) |
| 编辑与渲染 | [相机与车辆接口](deliverables/research/scene065_edit_20261213/README.md) · [控制量与间距](deliverables/research/scene065_edit_20261213/progressive/README.md) · [固定参考方法](docs/v9/METHOD.md) |
| 闭环复核 | [原生三目接入](scripts/run_hyporender_cpu.py) · [实验记录校验](scripts/check_hyporender.py) · [汇总数据](deliverables/research/hyporender_closed_loop_20261214/checks/summary.json) |

## v9.1 实验基线

Waymo scene-065 使用 S1 35K。[动态联合查询](motion_proj/hyporender/loop.py)接收外部仿真器的完整快照，按三路曝光重算车辆、阴影与可见性。现有 StreetWorld 下游实现负责 IDM 跟车、自行车运动学、道路与碰撞。视觉策略根据原生 RGB 和自车速度控制纵向加速度。下一步用新状态重新渲染。

[CPU 接入实验](deliverables/research/hyporender_closed_loop_20261214/README.md)验证短程因果反馈、同状态跨镜查询和删车恢复。三目 ReCam 序列按离线协议单独验收。新资产插入、实时性能和生成式在线观测仍待验证。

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
- [固定参考实现](motion_proj/worldsim_v9/) 与 [三目原始重建流程](_remote/S1_front3_recam199_20261211/) 保留既有模块名和输入约定。代码基准为旧分支的 `13b2cf71a7dd94dcc6496307354ff92ada19707d`，v9.1 研发分支采用独立历史。
- AutoDL 现场位于 `/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric/progressive`。按方案查看 `gpu_runs/<方案>_full01/review/review.json`。a3 观察记录在 `gpu_runs/delete_a3_probe01`。仓库内的 HTML 可在本机挂载对应精选媒体后回放，在线审阅请使用上面的 Markdown 和 JSON。

## 版本与历史资料

[**v9.1 研发分支**](https://github.com/yunlongdeng123/HypoRender/tree/research/worldsim-v91-controllable-scene-editing) 保留独立提交历史。主分支集成该版本，并保留原有 Python 导入路径。

<details>
<summary>早期研究与实验记录</summary>

[研究记录](docs/RESEARCH_STATUS.md) · [文档导航](docs/README.md) · [实验索引](docs/EXPERIMENTS.md) · [失败分析](docs/RESEARCH_FAILURES.md) · [历史报告](docs/archive/README.md) · [协作规则](AGENTS.md) · [研究原则](auto-research_scaling_law.md)

</details>

**免责声明**　图中展示系统设计。当前原生三目闭环与离线生成实验分别验收。权重、数据集、视频、完整帧序列和第三方运行环境保留在实验服务器。
