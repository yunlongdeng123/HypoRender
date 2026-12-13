# Scene-065 自车变速与跟车响应

[打开工作台](index.html) · [原单变量实验](../gpu/index.html) · [车辆身份](../checks/registry_check.json)

## 先看哪几帧

1. [raw036](index.html?case=slow4&view=video&raw=036) 比较自车速度。落后组、原轨迹、提前组分别为 6.70、8.14、9.58 米/秒。试验只改变自车沿车头方向的位移，三摄同步，周车和行人沿原始时间运动。
2. [raw062](index.html?case=fast4&view=video&raw=062) 比较累计位移。此时自车三组速度接近相同，但落后与提前两组的位置相差 8 米。之后两组反向调整速度以回到原轨迹。
3. [raw080](index.html?case=fast4&view=video&raw=080) 看前车大小。三组至白色 a9 的车身净距为 11.33、8.54、5.75 米，a9 占据的像素分别为 2,824、4,374、7,614。raw108 起三组位置重合。
4. [同一前车，两种自车策略](index.html?case=idm_brake&compare=contrast&view=video&raw=119) 看停车间距。[同一策略，两种前车轨迹](index.html?case=idm_brake&compare=paired&view=video&raw=038) 看响应何时出现。

旧版 a9 在 raw030 的标注纵向速度约 2.56 米/秒，减速后约 1.81 米/秒，当时原车距仍有 34.92 米。前视三维车框的投影宽度只变了 0.64 像素。到 raw060，a9 已接近停止，画面主要体现累积的 1.6 米位置差。

## 系统组件

```mermaid
flowchart LR
    A[199 帧车框与相机标定] --> B[原始时钟回放]
    B --> C[自车速度曲线]
    B --> D[a9 减速]
    D --> E[延迟观测与跟车控制]
    E --> F[更新自车位置]
    F -->|下一帧车距| E
    C --> G[三摄位姿与车辆状态]
    F --> G
    G --> H[车框间距与曝光核验]
    H --> I[S1 35K 原生渲染]
    I --> J[正前视视频与三目关键帧]
    I -.下一阶段.-> K[ReCam 两个窗口]
```

## 幅度与反馈

单变量轨迹以原始时间戳计算五次平滑位移，两个端点的附加速度与加速度均为零。位移按每帧自车水平前向投影到地图，保留高度和姿态。±2、±4 米组在 raw010–062 累积位移，在 raw062–108 消除位移。另有 ±1.2 米停车组在 raw080 后保留位移。所有距离按观测车框计算。本次以 2 米作为前后向筛选阈值，横向车辆另查有向框相交及帧间净空。

跟车对照只外加 a9 的原版减速。自车从 raw010 接管，智能驾驶员模型（IDM）从物理状态读取车距和自车速度，沿过去最多三帧估计前车速度，输出有变化率限制的加速度，按传感器时钟推进到下一帧。主组观测延迟 3 帧，另设 0、6 帧。原轨迹回放直接复用自车位置，残差组把两条轨迹上的控制差叠加到原行程。

| 策略 | a9 原速最小前距 | a9 减速最小前距 | a9 减速最小后距 |
|---|---:|---:|---:|
| 轨迹回放 | 3.65 米 | 2.05 米 | 3.37 米 |
| IDM 延迟 3 帧 | 3.25 米 | 3.25 米 | 2.22 米 |
| 轨迹残差延迟 3 帧 | 3.65 米 | 3.64 米 | 1.79 米 |

原轨迹与 IDM 的基准停车距离不同。分别与各自未干预组比较，a9 减速使回放的最小前距缩短约 1.60 米，IDM 的最小前距基本不变。主组控制差首次非零在 raw014，超过 0.05 米/秒² 在 raw025，自车位置差超过 10 厘米在 raw038。截断轨迹与扰动未来状态各验证 140 次，既往控制均不变。

开发时 IDM 停车净距设为 3.50 米，三个延迟组干预后后距都小于 2 米。主组改用 3.25 米，保留原参数的残差组作压力对照。17 条轨迹均无已观测车框相交，16 条达到前后距阈值。后距 1.79 米的残差分支不进入正式渲染。

## 时序与可见性

变速组在 raw011–107 改变自车位置。97 个时刻里，有 88 个时刻的 a9 可见像素数严格满足落后组小于原轨迹、原轨迹小于提前组。其余 9 个时刻均在起止附近，至少两组像素数相同。raw000–010 和 raw108–198 的三组原生画面逐像素一致。raw036、062、070、080、099、103 的两组独立重放共 12 张均与正式帧一致。

六条序列在干预前的 11 帧相同。在 480 × 320 原图中，取 x∈[170,310)、y∈[178,313) 的前车附近固定区域。IDM 跟车且 a9 减速时，raw101→102、102→103、103→104 的 RGB 平均绝对帧差分别为 9.14、5.53、4.98。该指标同时包含相机和车辆运动。

## 渲染来源与复验

- 最新 S1 35K 的 SHA-256 为 `1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33`。远端目录为 `/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric/ego`，本地代码在 [ego 目录](../../../../_remote/scene065_edit_20261213/ego/longitudinal.py)。
- 先从已验真的推理状态按 597 次曝光恢复对象姿态和是否在场。raw070 缺席的三个实例补入规范空间高斯，逐曝光控制可见性。每次查询同时更新三维几何、视角相关颜色和对应的显式阴影。
- 三目静图为 raw070 的 17 × 3 次 CPU 查询。视频中变更自车位姿的帧在无卡实例上重渲染，原位帧沿用相同 35K 的既有原生图。固定原轨迹、仅改 a9 的对照沿用同一干预的原生 GPU 输出。每一栏按帧显示来源。
- 跟车组初次读到 raw011 时遇到旧文件名不匹配。归档的编辑实例图使用 `owner.png`。修正读取后从 raw000 重放跟车组，原先已完成的变速组保留独立执行摘要。
- 八段交付视频含六条单路片和两条同步对照，独立复解 1,592 帧，双端 RGB 一致。右侧画面和中间画面在 raw119 都能看到 a9 车尾，前距分别为 3.34、3.35 米，但自车位置相差约 1.58 米。原轨迹回放的 a9 更接近相机，车身下缘超出画面，车尾和后方皮卡间仍有形变。
- [轨迹参数](checks/profiles.json) · [反事实分支](checks/causal.json) · [控制验证](checks/causal_check.json) · [几何验证](checks/geometry.json) · [相机与位姿](checks/poses.json) · [接口覆盖](checks/rig.json) · [三目图](checks/cpu.json) · [视频与解码](checks/video.json) · [时序指标](checks/replay.json) · [本机复核](checks/decode.json) · [浏览器验证](checks/dashboard.json)
- [下一阶段准备记录](checks/ready.json) 与 [ReCam 输入核验](checks/preprocessing.json) 只覆盖启动前环境、参数和预处理。自车纵向变化进入实际相机位姿，ReCam 的横向参数固定为零，参考和条件都来自同一编辑后的 35K 原生帧。

## 接口与实验入口

在本机完整工作区的 `_remote/scene065_edit_20261213/ego` 中复算。自定义配置写入全新目录，保留已验收的分支。

```powershell
python -B motion_test.py
python -B causal_check.py --check
python -B geometry.py --check
python -B rig_check.py --check
python -B custom_profile.py D:/worldsim_artifacts/scene065_custom_example --peak-speed-delta-mps -1.0
```

`longitudinal.build` 支持第一段峰值速度差或位移幅度两种输入。调整 `start_raw`、`peak_raw` 和 `return_raw` 即可改变生效时间，`return_raw=None` 表示保留停车位置差。独立用户配置通过验证后，将四个轻量文件放在独立目录，用 `Rig(目录).render("custom", raw)` 查询。标准配置使用同一接口。

```python
from rig import Rig

engine = Rig("checks")
views = engine.render("fast4", 80)
front = engine.render("idm_brake", 119, cameras=("front",), layers=True)["front"]
```

GPU 组分为 `speed` 与 `following` 两组，各含两条轨迹。组内先验证所有物理相机与原生图，再执行 12 步真实采样、12 步冷重放、另一窗口 1 步入口验证。工程采样与冷重放累计 CUDA 时间不足 600 秒时，追加独立窗口复验。每个窗口都需通过 121 帧逐像素一致性检查，达标后才进入 50 步正式采样。每个分支有 199 × 3 张原生图，正前视 ReCam 使用 raw000–120 和 raw078–198，配对组在 raw099 同步切换，另存 43 帧重叠误差。未安装定时任务或开机自启动。

```bash
cd /root/autodl-tmp/_wsjob/scene065_edit_20261213/metric/ego
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
"$PY" -Bu gpu_experiment.py check
# 带卡启动后才按组运行
"$PY" -Bu gpu_experiment.py run speed_01 --group speed
"$PY" -Bu gpu_experiment.py run following_01 --group following
```

**免责声明**　跟车使用物理状态，IDM 参数在本场景试选。只有自车控制响应前车，后车和横向交通沿记录运动。a0 从 raw050 才有标注，帧间检查覆盖连续两帧均可观测的对象。投影框不扣除遮挡，单变量速度取位姿差分，跟车速度取控制积分或历史差分。当前图像是原生 35K 结果，未运行新 GPU 采样、Qwen 或 ReCam，视觉策略闭环效果待验证。ReCam 可跨帧使用信息，下一阶段的离线修复结果要与实时控制的输入分开评估。
