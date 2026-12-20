# scene-065 · ST-P3 当前占据对照

```mermaid
flowchart LR
    A[已核验三前视] --> B[三时刻相机与自车位姿]
    R[可选三路黑色后摄] --> B
    B --> C[ST-P3 车辆和行人分割]
    C --> D[当前时刻 BEV 占据]
    D --> E[a17 足迹覆盖率与连通区域偏移]
    G[仿真真值] --> E
```

[官方模型](https://github.com/OpenDriveLab/ST-P3/tree/69aabefd2610951d9e34238142776ed2228673be)使用[官方 nuScenes 规划权重](https://drive.google.com/file/d/1fPAzrgohTVeFfyXSUh5wUHB_US8v9HFa/view?usp=sharing)。实验固定 L1 的三目观测和自车运动，前两次观测预热，模型每 0.5 秒读取最近三次观测。每个窗口独立计算。主组只传三前摄，对照增加三路黑图与已有后摄标定。两组都读取同一份前摄 RGB，保留各时刻相机曝光位姿。

## 远端复现

在优云智算 `scene065_cut_20261219/trackerlab/stp3` 使用已有 `hyporender-cpu` 环境，先核对上一级 `inputs.json` 和渲染资产。只在优云远端准备模型文件。

```bash
bash prepare.sh
PY=/root/autodl-tmp/envs/hyporender-cpu/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash run.sh cpu --cams 3 --phase probe
bash run.sh cpu --cams 3 --phase sequence
bash run.sh cpu --cams 6 --phase probe
"$PY" validate_warp.py
for trial in cpu_stream_actual_3_probe.json cpu_stream_actual_3_sequence.json cpu_stream_actual_6_probe.json
do
    "$PY" score.py "$trial"
    "$PY" diagnose.py "$trial"
    "$PY" geometry_audit.py "$trial"
done
"$PY" compare.py
"$PY" checks.py
```

仅有轻量记录的本地副本可执行 `python checks.py --local`。CPU 使用独立图片与二维卷积分批，时序模块保留全长，解码器读取前三个时刻。前三帧原始输入和四个时刻复跑的输出均有独立摘要。未来可在已开卡且允许执行时用新的 shell 运行 `bash run.sh cuda --batch original --cams 3 --phase probe`，通过后将 `probe` 改为 `sequence`。原版批处理结果需要独立核验。

## 坐标与评价

- [官方相机与标签](https://github.com/OpenDriveLab/ST-P3/blob/69aabefd2610951d9e34238142776ed2228673be/stp3/datas/NuscenesData.py#L190-L235)使用在激光雷达采样时刻的水平自车坐标系。ST-P3 的 BEV 行号向前增加，列号向左增加。UniAD 侧的列号向右增加。对照统一在世界坐标测量车辆轮廓，栅格中心间隔 0.5 米。
- [官方训练标签](https://github.com/OpenDriveLab/ST-P3/blob/69aabefd2610951d9e34238142776ed2228673be/stp3/trainer.py#L278-L303)保留两个历史时刻并从当前时刻开始拼接。推理读取下标 2 的车辆、行人两组分割，分别取概率较大的类别，再对两组前景求并集。
- `score.py` 在推理结束后计算 a17 足迹中的占据格数。车辆区域和并集分别保留。`diagnose.py` 另列所有与 a17 相交的八连通车辆区域。`geometry_audit.py` 提供独立标定、静态点和其他车的候选比较，不平移预测。
- `validate_warp.py` 以官方投影和标签变换函数测试静态点、射线还原及最后一项运动量是否影响当前结果。

**免责声明**　ST-P3 输出的语义区域可与相邻车辆相连，无法仅凭重叠确认目标身份。实验使用同一段已录制观测，不涉及新的驾驶闭环、控制决策或碰撞结果。
