# Scene 065 三目 UniAD 接口

```mermaid
flowchart LR
    A[当前三目 BGR 与标定] --> D[UniAD_SIM 数据解析]
    B[后轴位姿与速度] --> C[相邻位姿差核验]
    C --> D
    D --> E[时序 BEV 与跟踪]
    E --> F[UniAD v1.0.1 规划头]
    F --> G[六个右前坐标点]
    G --> H[控制器与下一世界状态]
    H --> A
    H --> B
```

## 推理合同

在优云的 `scene065_cut_20261219/uniad` 目录执行 `bash launch_pose101.sh`。标准输入与输出逐行交换 JSON，标准错误保留加载与位姿核验记录。父进程按 10 Hz 更新世界，按 2 Hz 请求模型。每回合先发 `{"op":"reset","token":"唯一标识"}`，同一回合时间戳必须递增。

`step` 包含 `raw`、秒制 `timestamp`、后轴到地图的 `T_map_ego`、米每秒 `speed`、弧度每秒 `yaw_rate`。三路 `views` 按 `front_left`、`front`、`front_right` 传入，每路给出服务器 PNG 绝对路径 `path`、像素中心内参 `K` 和相机到地图的 `T_map_camera`。模型仅接收图像、标定、自车运动与直行指令。三路后视输入用黑图补位。前视图按源宽高映射到 1600×900，沿用 UniAD_SIM 的 BGR 归一化。

回复 `plan` 为未来 0.5 至 3 秒的六个位置，单位米，第一轴向右，第二轴向前。虚拟激光雷达在后轴上方 1.8 米，平面原点与后轴重合。坐标约定见 [UniAD_SIM 的规划标签](https://github.com/hyzhou404/UniAD_SIM/blob/5fb279e39912a5ac7f58e00d56b065cadcd0a749/projects/mmdet3d_plugin/datasets/data_utils/trajectory_api.py#L225-L281)。`tracks` 返回模型跟踪框，`id` 为当前回合内部编号。服务不向模型提供候选车辆名、三维真值或控制器配置。

## 版本核验

| 入口 | 权重 | CAN 历史 | 用途 |
| --- | --- | --- | --- |
| `launch.sh` | v1.0 | 原版 | 重放历史故障 |
| `launch_pose.sh` | v1.0 | 已接通 | 单独核查历史影响 |
| `launch_pose101.sh` | v1.0.1 | 已接通 | 与规划累积轴匹配的评测组 |

旧 `35250408…` 按项目留存的转换回执源自官方 `6ff75dfa…`，剔除优化器后保留全部 2462 个状态条目。本次读取官方完整文件，逐张量确认模型使用的 2457 项相等。另 5 项未被模型使用。[官方问题 #92](https://github.com/OpenDriveLab/UniAD/issues/92) 和 [v1.0.1 发布说明](https://github.com/OpenDriveLab/UniAD/releases/tag/v1.0.1) 记录了规划累积轴修复和配套权重。新文件 `0ad0c2f5…` 的 2457 项均匹配，当前规划头沿时间维度累加。

原版跟踪器将历史保存在 `self.prev_bev`，位姿差分读取另一字段。对同一批历史输入做 12 对前向，10 对有历史的原版输入全部收到零位移、零偏航。修复版在已有历史时同步两字段，并在进入 BEV 编码器前逐步检查本回合局部横纵位移和有符号偏航差。若与独立计算相差超过 0.0001 米或 0.0001 度，当前请求失败并要求重置。结果见 [配对复测](ab1.json) 和 [独立核验](receipt.json)。

## 重放

新建环境时，`prepare.sh` 从优云已有的 drivingeditor Python 3.9 继承基础包，用独立 venv 安装匹配的推理依赖。源码与模型保留在服务器。该脚本记录本次构建步骤，已有环境直接运行启动器。复测在已完成同名传感器探针与上游回合的新目录执行。

```bash
export U="$PWD" PYTHONDONTWRITEBYTECODE=1
venv/bin/python probe.py >probe.jsonl
bash launch.sh <probe.jsonl >s1.out 2>s1.err
bash launch_pose101.sh <probe.jsonl >s101.out 2>s101.err
export PYTHONPATH="$U/mmdetection3d-1.0.0rc6:$U/repo"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="$U/numba" MPLCONFIGDIR="$U/mpl" TMPDIR="$U/tmp" XDG_CACHE_HOME="$U/cache" CUDA_CACHE_PATH="$U/cache/cuda"
(cd repo && "$U"/venv/bin/python "$U"/audit_pose.py) >ab1.json 2>ab1.log
venv/bin/python check.py --runs pose1 v101 >receipt.json
```

**免责声明**　独立冷启动只核验接口与同图差异。闭环需先预热，再用未加塞组衡量相对响应。原始训练域、后方视野缺失、控制器约束及图像质量均可能影响规划。直线半秒距离下界只用于排查首个规划点与仿真纵向制动约束的冲突。
