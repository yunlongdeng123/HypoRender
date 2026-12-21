# Scene-065 · 无编辑闭环与仿真可信度

[交互报告](../../../../deliverables/research/scene065_cut_20261219/trust.html) · [四组实测](../../../../deliverables/research/scene065_cut_20261219/checks/trust_live.json)

```mermaid
flowchart LR
    L[日志周车] --> W[世界状态]
    W --> S[35K 三前视]
    S --> P[SparseDrive-S]
    P --> T[六点轨迹跟踪]
    T --> D[10 Hz 后轴运动学]
    D --> W
    W --> A[车框连续接触复核]
    C[原始相机速度与角速度] --> V[独立运动学验证]
    R[原轨实拍] --> I[官方预处理与适配器配对]
    I --> P
```

## 主要结果

未施加加塞，所有周车按日志运动。原接口、等比裁剪、继承控制和两项同时使用的首次接触依次为 5.303、5.360、5.450、5.465 秒。raw050 相对日志右移依次为 1.776、1.887、1.717、2.134 米。四组均未通过无编辑基线，保留原设置。测试止于首次相关接触或 raw080。

raw010 首次执行时的 1 秒目标，在实拍和 35K 输入下分别向右约 10.2 和 10.4 厘米。实际日志后轴位移向右 3.0 厘米。从当前平面车心减去轴距参考偏移后，向相同日志目标计算得到 1.4 厘米。两种后轴定义相差约 1.8 厘米，来自三维姿态投影和平面车体约定。四组均从日志车心和速度起步。

日志有曝光时刻的速度、角速度与位姿，缺少转向和制动指令。反推控制重放可在每步使用当时的新观测。独立预测只用起点及之前的信息。前十帧校准时间偏移，32 个后续起点与 5 个不重叠时间窗分开计量。延迟扫描属于人工干预。

## 优云智算复现

使用现有 `/root/autodl-tmp/_wsjob/scene065_cut_20261219` 部署，保留其场景、官方源、模型、相机回执与 Python 环境。实验源在 `trackerlab/sdtrust`，同级依赖为 `bev065`、`diag`、`sdvalid`、`sparsedrive` 和 `inputs.py`。先确认设备、挂载及现有任务。以下命令在已准备好的现场执行。

```bash
cd /root/autodl-tmp/_wsjob/scene065_cut_20261219/trackerlab/sdtrust
PY=../../uniad/venv/bin/python
mkdir -p state
"$PY" -B dynamics.py
"$PY" -B baseline.py
"$PY" -B official.py
"$PY" -B exposure.py prepare
# 仅在新的 state 目录中使用以下标识。每次独立加载后重置历史。
bash ../diag/run.sh cuda sd ../sdtrust/layers probe "$PWD/state/probe03"
bash ../diag/run.sh cuda sd ../sdtrust/layers reference "$PWD/state/reference01"
bash ../diag/run.sh cuda sd ../sdtrust/compare "$PWD/state/sequence01"
bash ../diag/run.sh cuda sd ../sdtrust/exposure "$PWD/state/time01"
bash ../diag/run.sh cpu sd ../sdtrust/port "$PWD/state/port01"
bash launch.sh server05 live02
"$PY" -B summary.py
```

已完成现场只需执行 `../../uniad/venv/bin/python -B audit.py live02` 和 `../../uniad/venv/bin/python -B summary.py`。新回合使用独立输出，例如 `bash launch.sh server11 live11`。重启同一批次时使用新服务名和相同回合目录。保留已完成回合，未完成分支保留现场并从 raw000 重建历史。launch.sh 是本轮手动启动 resident.sh、queue.sh 和 audit.py 后补的组合入口。汇总脚本引用本轮固定的输入回执目录。

- CPU 接口检查调用 SparseDrive-S Stage 2 官方测试数据流，与项目适配器使用相同的 Waymo 外层输入、黑图后摄、相同的命令与历史。两种起始相位，各 27 个时刻，实拍和 35K 各一组。
- GPU 对照为四个独立时刻 31 次、官方当帧及完整历史 30 次、16 个连续时刻的四组推理 64 次、曝光位姿对照 56 次。连续组按类别比较骨干、特征金字塔、检测、地图、运动和规划输出。原始候选索引可能交换，逐元素峰值只用于定位分歧。另有 11 次 CPU 后端交叉检查。
- 四条原生 CUDA 闭环各 11 次决策。每次由已提交的当前世界状态重渲染，网络只接收相机与自车信息。终止帧额外渲染一次，合计 144 张图。178 个执行步逐步复核。独立多边形连续扫掠在相同物体名单上验证接触者与所在步。实际时间戳用于积分，报告秒数按名义 10 Hz 插值。
- 现场 `work/sdtrust/live02` 保存四条轨迹和三目原图。渲染只读现有 35K 检查点，复用同尺寸像素网格，跳过优化器状态，在光栅化前释放合并前的两个临时层。raw000、010、025、050 的 RGB、深度、归属、内外参逐项匹配存档。与已有 scene-692 任务共用卡时，slot.py 等待其低显存阶段。服务在本轮结束后释放。
- 接线失败和成功结果分开保存。probe01 缺少本地模块路径，probe02 比较不同长度的冷启动缓存失败。r1 至 r3 触发进程显存上限，r4 的校验变量覆盖了运行时对象，live01 未进入在线规划。修复后使用 server05 和 live02 从头运行。225 次有效 GPU 推理仅计完成回执，未把中断前向算入实验。

**免责声明**　单场景、每组一次。未接入同场景真实后摄，未用实际油门、制动或转角命令验证执行器。曝光对照改变外参并保持图像不变。后摄、时序与单帧干预只能反映敏感性。结论不代表真实道路碰撞率或加塞应对能力。
