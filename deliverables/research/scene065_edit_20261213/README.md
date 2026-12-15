# 场景 065 三目编辑接口

[三目 ReCam 同步回放](progressive/gpu/index.html) · [逐组验收与耗时](progressive/gpu/README.md) · [近距起停与邻车编辑 · CPU 关键帧](progressive/index.html) · [分组与开卡前检查](progressive/README.md)

[原始时间单变量实验](gpu/index.html) · [调用与验证](gpu/single/README.md) · [固定 raw070 历史工作台](index.html) · [接口源码](../../../_remote/scene065_edit_20261213/renderer.py) · [候选车辆轨迹表](../../../_remote/scene065_edit_20261213/candidates.json)

```mermaid
flowchart LR
    A[仿真时刻与自车位姿] --> C[同一世界状态]
    B[候选页车名与车辆位姿] --> C
    C --> D[S1 35K 三目渲染]
    D --> E[车体与显露区域筛选]
    F[已有外观与实测路面] --> E
    E --> G[候选 RGB]
    D --> H[深度与实例归属]
    G --> I[ReCam 时序处理]
    D --> J[独立静态和车辆图层]
    J --> K[固定参考 Qwen 探针]
```

## 从原始时刻开始

[单变量接口](../../../_remote/scene065_edit_20261213/single/editor.py)按 raw000–198 重新查询原始三目相机和交通轨迹。每次只调整 a9 速度、删除 a7，或让自车三目机位向右平移。查看 [a9 变速](gpu/index.html?case=a9_speed&raw=030)、[删除 a7](gpu/index.html?case=a7_delete&raw=119) 和 [右移 1 米](gpu/index.html?case=ego_right_1&raw=119)。旧版固定时刻多车实验收在历史工作台。

## 车辆与时间

车名依据 `context/reference_actor_candidates/actor_aliases.csv` 的 `waymo-val-065` 行。用原始轨迹 ID 关联物理盒和三维资产，复核 raw070 车身中心及朝向。29 个别名中有 13 个在此时刻具备独立渲染资产。[核对清单](checks/registry_check.json) 包含对应名称。[历史页面修订记录](checks/local_aliases.json) 保存本机核对结果。v9 缺少部分本地页面或使用不同版面，相应的[展示文件](../../../_remote/scene065_edit_20261213/legacy_views.json) 按路径和修改前后摘要单独归档，避免覆盖不同版本的页面。

| 候选页车名 | 对象 | 本轮覆盖 |
|---|---|---|
| a9 | 白色 Mazda | 逐帧变速、删除、前移、起步与停车 |
| a7 | 右前白色皮卡 | 删除与显露区域修复 |
| a20 | 前方黑色皮卡 | 独立前移、先起步、停车和遮挡变化 |
| a3 | 右侧黑色轿车 | 三目删除、纵向、横向、偏航与联合运动 |
| a0 | 后车 | 物理轨迹。调用独立渲染会明确报错 |
| ego | 自车 | 三目刚体同步变换、与车辆联合运动 |

场景锚定原机位 raw070。仿真时间为 0 至 12 秒，每 0.1 秒一个状态。每次调用独立指定状态，未指定的车辆保留锚点位姿。传入地图坐标系车辆包围盒中心的 4 × 4 齐次变换，米制、列向量、Z 轴向上。便捷函数 `local` 从原车位沿自身纵轴前进、向左平移，偏航用度。

```python
from renderer import Renderer

engine = Renderer("cpu")
w = engine.world
frame = engine.render(
    timestamp=0.0,
    ego_pose=w.local("ego", forward=1, yaw_deg=2),
    actors={
        "a9": {"pose": w.local("a9", forward=1)},
        "a20": {"pose": w.local("a20", forward=2)},
        "a3": {"active": False},
    },
    cameras=["front_left", "front", "front_right"],
)
front = frame["views"]["front"]
rgb, depth_m, owner = front["rgb"], front["depth"], front["owner"]
```

`native_rgb` 和 `rgb` 分别是 480 × 320 原生编辑图与外观处理图。可用 `appearance=False` 只返回原生外观。另有相机轴向深度、透明度、按候选页名称标记的实例归属、可见像素与外接矩形、相机内参和地图位姿。GPU 的 `layers=True` 另返回静态、a9、a20、a3 的独立层和联合渲染时的可见颜色贡献。

## 已完成的 CPU 验证

- [几何复核](checks/geometry.json) 覆盖 31 个状态、93 张视图。恢复原位后逐像素验证 RGB、透明度、深度与归属，并复核显式阴影。三摄相对变换最大矩阵元素误差约 7.15 × 10⁻¹³。用物理包围盒投影外扩 2 像素诊断，a9 和 a20 越界为零，a3 有 291 / 345,015 个归属像素越界。
- [接口复测](checks/live_check.json) 覆盖 10 次真实 CPU 请求、15 项非法输入、别名兼容和恢复原位。原位 CPU 渲染对选定 35K 原图的三个视角通道平均绝对误差均低于 0.00036 灰阶，最大差 2。
- [静态对照](checks/snapshots.json) 中，a9 单独前移 1、3 米后，沿分离轴的间距约为 2.65、0.65 米。单车前移 5 米的车盒穿透约 1.35 米，只作压力测试。双车各前移 5 米后间距约 3.65 米。
- [运动对照](checks/motion.json) 使用已有仿真位姿重渲染。a20 在 3.1 秒首现位移，6.5 秒后保持原位，累计 4.57 米。a9 对应为 3.7 秒、7.3 秒、4.91 米。两车起停期间最小间距约 3.30 米。正前视连续 51 帧，另有双车起步及自车联动各 19 帧三目视频。
- 车辆表面按编辑后的深度和归属反投影，迁移已有 ReCam 图的颜色残差。正前视移除 a9 后的参考采用同一 35K 固定参考 Qwen 分层合成图。a3 使用 raw020–069 的实测路面，按时间去重投票、估计地面高度，再从新视角求交。旧阴影过渡区单列统计。93 张视图允许区域外的 RGB 改动均为零。
- [ReCam 官方预处理](checks/preparation.json) 逐张核对 93 张候选图，张量差为零。[独立解码](checks/preflight.json) 使用已归档三目重建中的正前视 121 帧视频，复验时间戳与画幅。

## 固定 raw070 的历史 GPU 对照与运行入口

[查看历史 GPU 对照](gpu/history.html) · [检查点与依赖](gpu/checks/release.json)

首次 GPU 对照在自车移动 4.2 秒时发现，旧 CPU 排序只读取浮点深度的低 30 位，无法区分跨过 2 米边界的部分近远点。改成三个 11 位排序步骤后，保持同一份 GPU 输出和原阈值，正前视深度差 P99 从 0.112315 米降至约 0.000103 米。三路 CPU 对照均已重渲染。旧结果保留在 selected，修订版采用 metric。新环境使用 `gpu_eval/metric_sort.py` 从已校验的 StreetWorld 原始代码独立构建 CPU 动态库。

远端目录为 `/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric`。[冻结清单](checks/release.json) 记录 107 项文件摘要，包括原始 35K 权重、三目资产、轨迹、参考、预处理、模型和控制脚本。运行依赖保留在 AutoDL 上的原场景和环境。轻量代码在 `_remote/scene065_edit_20261213/`。本地收图、页面生成和浏览器测试脚本独立于远端清单。

```bash
cd /root/autodl-tmp/_wsjob/scene065_edit_20261213/metric
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
"$PY" -Bu preflight.py --verify
"$PY" -Bu gpu_queue.py run scene065_02
"$PY" -Bu gpu_queue.py status scene065_02
"$PY" -Bu gpu_queue.py verify scene065_02
```

先核实实例启动身份、显卡、进程和共享锁。同一次启动、同一显卡与输入摘要下可用同一运行名复核并续跑。只复用验收完整的阶段，未完成阶段保留现场并另建目录。队列按以下顺序执行。

1. 两次独立加载 35K，分别验证 8 个状态 × 3 路，检查层合成、a20 显露、恢复原位和 CPU 对照。
2. 生成工程用双车起停正前视 121 帧，执行 12 步 ReCam 与冷重放。按相同种子和保留的编码输入从头复算，逐帧比较。工程采样累计至少 600 秒，再验证下一次采样入口、评价和独立视频解码。
3. 已执行 256 个非穿透状态 × 3 路。原计划双车起停和自车联动各送入三路 ReCam。按用户新范围完成双车起停正前 121 帧后停止其余窗口，改做原始时间的单变量实验。每路 50 步，种子 0。同一时刻的候选图同时作为源和条件，避免将原始未编辑轨迹重新引入画面。工程结果与正式结果分开计数。

**免责声明**　复用的离线先验可能包含锚点以后的信息，不能视作因果在线观测。路面局部偏平滑，残影和大位移视角仍有问题。双车正前视固定区域相邻帧平均绝对色差由 0.55 升至 0.67，含真实运动，尚无时序改善结论。零相对偏移超出 ReCam 发布模型列出的训练档位。GPU 工程和正式结果按相机分别计数。
