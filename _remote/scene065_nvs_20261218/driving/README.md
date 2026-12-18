# scene-065 原位驾驶任务筛选

本轮在原轨同位姿上比较实拍、S1 35K 原生渲染和已有未编辑 ReCam。三组使用相同的时间、曝光位姿、内参和裁剪。原位 ReCam 直接使用实拍作源图，后续应与不读取目标时刻实拍的留出组分列。

```mermaid
flowchart LR
    A[实拍三目] --> D[位姿、时钟和画幅核验]
    B[原位 35K] --> D
    C[原位 ReCam] --> D
    D --> E[检测和跟车目标速度]
    D --> F[UniAD 规划预检]
    E --> G[按实拍配对筛查]
    F --> G
    H[世界状态和独立几何检查] --> I[联合复核]
    G --> I
```

## CPU 四帧实测

不连续时刻各自重置历史。每个时刻、每种输入都使用同一份冻结的 SSDLite 和 RGB 跟车策略。全图检测阈值 0.30，同摄同类按交并比从高到低一对一匹配，门槛 0.50。额外三个正前视中心裁片只用于跟车策略。人形检测独立审查。每一列的速度单位为 m/s。

| 时刻 | 实拍检测数 | 35K 匹配 | ReCam 匹配 | 实拍目标速度 | 35K | ReCam |
|---|---:|---:|---:|---:|---:|---:|
| raw039 | 4 | 1 | 2 | 8.56 | 8.26 | 8.64 |
| raw051 | 7 | 3 | 6 | 7.19 | 7.28 | 7.87 |
| raw058 | 3 | 1 | 2 | 6.29 | 6.25 | 6.74 |
| raw077 | 5 | 4 | 5 | 4.72 | 5.17 | 5.79 |

ReCam 对实拍检测的匹配数从 9/19 增至 15/19，跟车目标速度相对实拍的平均绝对误差从 0.217 增至 0.571 m/s。raw039 右前视有一个实拍人形检测在两种输出中均未匹配。raw051 和 raw058 的实拍图上，检测器自身也没有检出人。世界状态、独立三维可见性与人工图审均须保留。四帧诊断有待复核，未进入连续 17 帧。

### 同位姿筛选规则

每个时刻分别列出检测匹配、漏配、新增、跟车决策模式和目标速度差。实拍参考不足、行人疑似丢失、某一项相对原生回退均单独告警。任何一项检查都不能自动批准发布。运动编辑和新机位必须另做几何投影、目标存在性和遮挡检查，禁止将原轨实拍的感知框或规划作为新机位真值。视觉筛查只读，不改在场名单或碰撞标签。

在原工作区运行 `python -B _remote/scene065_nvs_20261218/driving/guard_world.py` 可重新生成[逐帧筛选建议](task_screen.json)。本次按每项都不差于原生的严格规则，四帧均拒绝整帧替换。raw039 的新增未配对检测由 1 增至 2，其他三帧的目标速度误差扩大。可单独复核局部改善。

四个时刻正前视都有 31 号行人的物理投影，中心均未被其他标注框遮住。实拍检测器四次都未能匹配该投影，raw039 的人形检测位于右前视。即使任务分数持平，依然需要复核该行人，禁止直接把对应区域当作背景伪标签。raw058 与 raw077 的 41 号行人投影中心受阻，保留遮挡复核。静态深度只对有观测的射线提供遮挡线索。

### UniAD 后续四帧入口

通过检查点与依赖核验、36 张原始 RGB 输入核验、三摄外参回算和官方解析器的内参缩放自检。实际前向次数为 0。原有 UniAD_SIM 客户端通过私有 FIFO 连接，每条输入使用全新进程和空历史，后视三路置零，直行命令固定。输出相对实拍六个规划点的平均及末端欧氏距离。速度通过原轨相邻姿态的后向差分计算，保留各自相机曝光时刻。所有分支复用同一套里程计字段。

## 复现

在 AutoDL 的 `/root/autodl-tmp/_wsjob/scene065_nvs_20261218/driving` 下运行。每次选择新的结果路径。下方均为 CPU 命令。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
W=/root/autodl-tmp/_wsjob
PY=$W/streetworld_recam_20261212/official/venv/bin/python
FOLLOW=$W/scene065_edit_20261213/metric/progressive/full_vision01/full_vision_rgb.py
"$PY" -Bu keep_probe.py --follow "$FOLLOW" --stage validate --out repeat/validate.json
"$PY" -Bu keep_probe.py --follow "$FOLLOW" --stage four --out repeat/four.json
/root/autodl-tmp/envs/drivingeditor/bin/python -Bu uniad_four.py --out repeat/uniad_preflight
```

后续 GPU 获准启动并分配空闲设备后，单独调用 `uniad_four.py --gpu-four 0 --out uniad_gpu_probe01` 做四帧小样。该命令不会接续长跑。连续片段需要先审核原始四帧及问题处置，单帧规划不能评估时序历史。

在本目录执行 `python -B test_screen.py` 可复核配对与七项拒绝用例。在含历史资产的工作区根目录执行 `python -B _remote/scene065_nvs_20261218/driving/test_screen.py --archive-root .` 还可重放 12 个跟车动作、10 条历史规划读数自检及两项额外拒绝用例。

轻量回执为 [输入核验](validate.json)、[四帧检测与跟车](four.json) 和 [UniAD 预检](uniad_preflight.json)。远端对应第三份回执在 `uniad_preflight/summary.json`。

**免责声明**　检测匹配数仅表示相对同一检测器实拍输出的一致性。跟车目标速度属于图像策略的代理量，不能证明真实规划效果。历史自检不计入本轮 UniAD 推理。原位 ReCam 结果不直接反映横移、StreetCrafter 或 ReconDreamer++ 的新视角表现。
