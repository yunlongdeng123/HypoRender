# scene-065 · SparseDrive-S 物体级复核

[交互回放](../../../../deliverables/research/scene065_cut_20261219/bev.html) · [逐组实验记录](../../../../deliverables/research/scene065_cut_20261219/checks/bev065.json)

```mermaid
flowchart LR
    A[车辆日志 / 固定 a17 加塞] --> X[物体状态]
    B[SparseDrive 历史六点规划] --> C[原控制器 / iLQR]
    T[日志后轴路径] --> C
    X --> D[IDM 跟驰与车道跟踪]
    C --> E[后轴运动学]
    D --> E
    E --> X
    X --> F[车框扫掠与多边形复核]
    F --> G[首次接触 / 最小间距]
```

## 复验

在优云的 `/root/autodl-tmp/_wsjob/scene065_cut_20261219` 执行。保留现有 `work/sd_live_native/{base,L1}`、原始物理日志、候选表和同级的 StreetWorld 源码。脚本仅读取姿态、规划、动作与核验记录。使用新的空目录，重复运行得到相同结果后才能生成数据页。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
PY=uniad/venv/bin/python
D=trackerlab/bev065
"$PY" -B "$D/evaluate.py" "$D/check_a"
"$PY" -B "$D/evaluate.py" "$D/check_b"
"$PY" -B "$D/review.py" "$D/check_a" "$D/check_b" "$D/bev_data.js"
```

摘要对应 `final01/summary.json`，与独立重放 `final02/summary.json` 相同。完整逐帧状态留在优云。报告使用轻量关键车轨迹，坐标和角度按显示精度舍入。每个时刻按实际时间差更新动力学。未来轨迹评分每五帧对应一个规划点，五帧与 0.5 秒间最大偏差为 0.192 毫秒。

## 试验设计

base 和 L1 各有 44 个配置，包含一致性检查和共享前缀。主对照保持各自的原规划，交叉组互换规划来源。测试按首次相关接触或配置上限结束。接触帧为包含相交时刻的步末索引，步内比例在上一帧与当前帧之间。每个测试均用分离轴和独立 Shapely 车框复核。原日志内无关框重叠单列。

| 配置 | 自车输入 | 时段上限 |
|---|---|---|
| log | 日志姿态 | raw198 |
| teacher / teacher_local | 日志后轴路径，地图目标 / 局部位移 | raw170 |
| plan / cross / no_lateral | 冻结六点规划，原组 / 交叉 / 取消横向规划 | raw055 |
| ilqr_local / ilqr_world | StreetWorld iLQR 跟踪相对 / 地图目标 | raw055 |
| follow / rear1 / rear2 | 真值跟驰与车道控制，后车响应 0 / 1 / 2 辆 | raw198 |
| atN_1 / atN_5 | rawN 起改用真值控制，纵向每 1 / 5 帧更新 | raw198 |
| longN / latN | rawN 起只换纵向 / 转向，其余执行量逐帧冻结 | 原接触帧 |
| delayN / lagN | 自车 / 两后车读取延迟 N 帧的物体观测 | raw198 |

原控制器与替代控制器均采用后轴坐标。iLQR 关闭墙钟限时，迭代上限 100，保留其自身的 3 m/s² 加速度尺度。实际转角与加速度及变化率继续受仿真限制。原始几何评分使用当前姿态与未来点的切线航向，另测固定航向、仅六点采样、传感器转动杆臂及较小车框。保留所有模式原读数。

真值跟驰使用 1.38 秒时距、2.1 米间距参数和 13.4 m/s 自车期望速度，按横向车框和纵向前缘实时选择跟随对象。自车沿地图 182 号车道引导。后车分别在 raw050 和 raw100 首现，使用当前及历史轨迹作为路径，必要时沿当前切向延长，逐组记录最大外推距离。物体级策略不读取未来轨迹。

**免责声明**　SparseDrive 的输入来自已存档的视觉推理。物体跟驰是独立参照，切换后不再运行网络。日志后轴参考与未来 a17 车框仅用于离线标定和风险评分。单场景对照不能测出真实世界的碰撞概率。