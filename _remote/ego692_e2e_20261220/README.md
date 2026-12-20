# Waymo train-692 · 自车与过街行人

[GPU 复核与遮挡对照](GPU.md) · [四模型回放](../../deliverables/research/ego692_e2e_20261220/index.html) · [场景来源](../ego_ped_search_20261220/README.md) · [投影检查](calibration.json) · [评分](cpu/results.json) · [开卡前检查](cpu/preflight.json)

```mermaid
flowchart LR
 A[三前视实拍] --> B[去畸变与曝光位姿对齐]
 B --> C[自车历史与直行指令]
 C --> D[四个独立规划模型]
 D --> E[六个航点]
 E --> F[车辆约束跟踪]
 F --> G[离线间距与接触]
 H[实测行人三维轨迹] --> G
```

## 输入和方法

选择 [StreetWorld 榜单](https://zju3dv.github.io/StreetWorld/#leaderboard) 的四个策略，参照 [官方启动器 fcf47b3](https://github.com/lllcccfff/policy-launcher/tree/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95) 的预处理、指令和输出。每个适配器的代码来源、权重、兼容改动和实测记录见 [UniAD](uniad/README.md)、[SparseDrive-S](sparsedrive/README.md)、[VAD-Base](vad/README.md) 和 [ST-P3](stp3/README.md)。

- 三路实拍来自 Waymo 训练场景 7458568461947999548_700_000_720_000。场景共 198 帧，本轮取 raw035–130 的 96 个时刻。图像校正到 1600 × 900，等比保留纵向视场，后视三个占位相机提供全黑图和虚拟外参。RGB 与接口定义一致。后视缺失会影响迁移表现。
- 每次使用过去 1 秒、0.5 秒及当前时刻。只输入自车状态、观测、标定和直行命令。用过去 6 个位姿拟合二次曲线，估计当前速度和加速度。相机最晚位姿取右前。依据 [Waymo 数据定义](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/dataset.proto#L366-L374) 核对 198 帧，车身位姿逐项等于正前视相机记录。按对应曝光时刻插值后，最大定位差由 0.430 米降至 0.00104 米。标签只供评价。
- 六点间隔 0.5 秒，前向、左向为正。保留原始输出并减去虚拟激光雷达的平面安装偏置 (0.943713, 0) 米。模型航点用于展示和跟踪。控制器每 0.5 秒以当前目标点计算加速度和纯追踪转角，预留 30 毫秒相机读出。轴距 2.8 米，纵向加速度 −6 至 +3 m/s²，转角 ±0.45 弧度，速度下界 0。自车长宽 5.224 × 2.05 米，中心前移 1.458 米。每 10 毫秒按有向矩形计算与同一行人的间距。该控制器用于比较三秒单次计划的可跟踪性，未回传新观测。
- 探针使用四个不连续起点，CPU 已完成 10 组。raw070 四款同包，另三处仅 ST-P3 和 SparseDrive-S。校验时间、完整性、点位、位移、接触与可跟踪性。初始三模型执行入口摘要 81cbe014…，登记 SparseDrive 选项后为 106cbb60…，两者仅相差命令行选项。VAD 的回执在退出时读取了后者。没有把同一回合的历史帧作为额外独立样本。

## 早期 CPU 观察

| raw070 | 规划前移 | 受限跟踪前移 | 与行人最小间距 |
|---|---:|---:|---:|
| 实测 | 9.24 m | — | 4.00 m |
| UniAD | 8.42 m | 8.03 m | 5.356 m |
| SparseDrive-S | 12.90 m | 12.90 m | 0.325 m |
| ST-P3 | 2.49 m | 2.49 m | 9.799 m |
| VAD-Base | 48.86 m | 27.64 m | 1.71 s 相交 |

raw090 的 ST-P3 和 SparseDrive-S 受限路线分别在 1.42 秒、1.50 秒相交。raw080 的 SparseDrive-S 间距仅 1.3 厘米。raw070 时 ST-P3 第一个航点要求的位移小于制动约束下的可达值，VAD 首点跟踪偏差达 5.34 米。VAD 使用同一张 raw070 去掉历史后末点为 0.34 米。保留两帧历史只切换居中裁剪和内参后为 50.86 米。优先复查历史特征、里程计与模型输入域。

## 优云复现

当前部署目录为 `/root/autodl-tmp/_wsjob/ego692_e2e_20261220`。与 `ego_ped_search_20261220` 同级，保留读取脚本和 t692 轨迹。模型权重位于云存储，源码依赖和高频 RGB 输入在实例 SSD。下列命令使用优云现有环境。若需新建部署，先按各模型说明配置依赖。运行时保留 Python 断言。

```bash
cd /root/autodl-tmp/_wsjob/ego692_e2e_20261220
CPU=/root/autodl-tmp/envs/hyporender-cpu/bin/python
test "$(findmnt -no FSTYPE -T /cloud/cloud-s3fs)" = fuse.s3fs
# 已部署的观测可直接复验。需要从原始数据生成时，依次运行下面四行。
"$CPU" prepare.py
"$CPU" prepare.py --center
"$CPU" clocks.py
"$CPU" calibration_audit.py
"$CPU" batch.py --out cpu
"$CPU" verify.py
"$CPU" collect.py
```

单组 CPU 复测使用空输出路径。在无卡实例串行执行，防止并发进程挤占 5 GiB 内存。示例给出 UniAD，以 70、80、90、96 作为独立起点。VAD 两个额外对照的入口为 `history_probe.py` 和 `crop_probe.py`。

```bash
m=uniad
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
flock /tmp/ego692_model_load.lock "$(cat "$m/python.txt")" -Bu policy.py "$m" 70 repeat/uniad70.json
"$CPU" score.py repeat/metrics.json repeat/uniad70.json
```

## GPU 入口

先复核 SSH、启动身份、GPU 型号、显存、活动任务和挂载。以下为开卡前准备的命令。已完成的 GPU 结果见 [GPU 复核](GPU.md)。每个模型独立进程，先四个起点与冷重放，再做黑图敏感性及 VAD 历史对照。CPU 与 GPU 同包位移差单列，关注 UniAD 分割头、SparseDrive 注意力和自定义聚合在设备间的漂移。正式 GPU 仍需真实短跑和冷恢复检查。

```bash
"$CPU" batch.py --out gpu/pilot1 --execute
# 复核各组输入与位移后，满足门限的组再用同一目录跑连续短段。
"$CPU" batch.py --out gpu/pilot1 --execute --short
```

首点跟踪偏差大于 0.5 米、六点平均偏差大于 1 米或冷重放最大偏差大于 5 厘米，暂停该组连续短段。这些是本地工程阈值。短段为 raw040、045 预热，raw050–120 每五帧规划一次，共 15 次。各段保存日志、配置与输入摘要。中断从最近完成的独立回合边界恢复，当前回合从空历史重放。已完成文件严格复核，变更代码或输入后另开目录。GPU 入口不自动运行全量训练、重建或闭环实验。

**免责声明**　这些是同一段 Waymo 训练集上的 CPU 开环试验，实拍中无碰撞。单次规划跟踪结果不能说明闭环事故率。现场有停车标志，尚未用独立行人干预分离停车动因。模型来自 nuScenes，后视缺失和算子适配使结果不宜与官方榜单数值直接比较。
