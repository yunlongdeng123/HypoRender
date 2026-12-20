# SparseDrive-S 在 scene-065 的在线闭环

```mermaid
flowchart LR
    A[当前世界状态<br/>a17 固定轨迹，其余车辆回放] --> B[35K 三前视与标定]
    B --> C{正前视 ReCam}
    C -->|关闭| D[SparseDrive-S 时序实例库]
    C -->|开启，过去 17 帧末帧| D
    D -->|每 0.5 秒规划| E[局部相对位移与跟踪控制]
    E -->|每 0.1 秒推进| F[自车动力学]
    F --> A
    A --> G[接触判定与事后计分]
    D --> G
```

原生 L1 在 raw053 接触 a17。保持 a17 原始运动的对照也在 raw054 接触。两组均有 11 次决策，按 `benchmark.py` 对 a17 的类别、归属、2.5 米和 0.30 分数规则均为 11/11，组内跟踪 ID 一致。两次接触不能归因于丢失匹配。

## 坐标与控制

三前视、位姿、时间、车速与偏航角速度由 `run.sense` 筛选。服务严格检查字段、图片编号与已缓存上一帧位姿。模型只读取当前图像、标定、位姿历史和直行指令，后三路为黑图。调用 [StreetWorld 的解析器](https://github.com/lllcccfff/policy-launcher/blob/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95/sparsedrive/dataparser.py)，模型和 CUDA 扩展由同级 `sparsedrive` 提供。真值位置仅用于渲染、接触和事后匹配。

原始网络输出在 `sparsedrive.plan_native`，按 [官方轨迹函数](https://github.com/lllcccfff/policy-launcher/blob/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95/common/trajectory.py) 变换到右、前坐标后的点为 `sparsedrive.plan_streetworld`。对照 [SparseDrive 训练目标](https://github.com/swc-17/SparseDrive/blob/ec0225d4b7a2dd7e6ce10179a2b7660dcb74b2f1/tools/data_converter/nuscenes_converter.py)，累计位移只旋转，去掉约 0.944 米前向常数后记入 `plan`，从后轴跟踪。三维框始终保留平移。模型输入中的加速度和方向盘角沿用统一零值，这一模型只在[训练损失](https://github.com/swc-17/SparseDrive/blob/ec0225d4b7a2dd7e6ce10179a2b7660dcb74b2f1/projects/mmdet3d_plugin/models/motion/motion_planning_head.py)读取对应的外部状态，推理时缓存网络预测。

### 右偏复核

在刚开始施加控制的 raw010，两组网络规划都给出约 0.12 米的 1 秒右向位移。换算后为向右 0.104 米，控制器给出约 −0.008 弧度的右转角。三路相机对前方 20 米处的点均满足右移后像素向右增加。按官方函数核对全部决策的坐标变换，最大差 1.72×10⁻⁶ 米。

对每个决策单独输入相同的规划、当前速度和上次转角，用 [StreetWorld 的 iLQR 控制器](https://github.com/zju3dv/StreetWorld/blob/73846ed44eadf3767f59d4fd08a7e6ef86f91d0b/streetworld/policy/env_input_ilqr_policy.py) 复算首条指令。保留官方求解器，使用本场景轴距 2.8 米、后轴至车身中心 1.458 米和最大转角 0.40 弧度。原轨迹组有 9/9 次与当前控制器同向，L1 为 8/9，唯一例外在 raw040，两个转角分别约 +0.0003 和 −0.0025 弧度。

| 保持原规划记录并重放控制 | 对照 raw054 右偏 | L1 raw053 右偏 |
|---|---:|---:|
| 当前控制 | 1.748 米 | 1.648 米 |
| 加回常数前向平移 | 1.556 米 | 1.463 米 |
| 规划横向置零 | −0.302 米 | −0.299 米 |

右偏随模型多次小幅右向规划累积。固定规划重放与逐步结果见 `steering_check.json`。两个对照都在原终止时刻取数，未重算图像、规划或碰撞。

## 运行

在 `scene065_cut_20261219` 目录使用以下入口。每轮使用独立的新目录。

```bash
uniad/venv/bin/python -B trackerlab/live/cpu_check.py
bash trackerlab/live/loop.sh native_new --levels base,L1 --end 115
bash trackerlab/live/loop.sh clean_new --clean --end 115
bash trackerlab/live/loop.sh recam_new --diffuse --start 20 --grid hold121 --end 115
uniad/venv/bin/python -B trackerlab/live/export_live.py native_new/base native_new/L1 clean_new/L1 recam_new/L1
uniad/venv/bin/python -B trackerlab/live/steering_check.py
```

最后一条复算已记录的 `sd_live_native`。原生 GPU 模型使用官方算子。开启正前 ReCam 自动启用路面清理。每个 ReCam 决策仅取过去 16 帧和当前帧，并将生成末帧送入模型。输出按 10 Hz 编排左前、正前、右前，模型每 5 帧决策一次，非决策时刻及终止帧保留渲染图。视频为观看用有损编码，图片和模型输入摘要在同名 JSON 中。完整媒体仅存远端 `trackerlab/live/review`。

**免责声明**　上述控制对照只比较相同状态下的单步指令和已保存的计划。尚未以官方 iLQR 重跑完整闭环。三前视输入与后摄缺失造成的影响、预测朝向与真实车身的差异仍需单独验证。
