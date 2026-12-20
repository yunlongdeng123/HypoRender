# scene-065 · a17 固定加塞的视觉跟踪对照

[GPU 闭环与后续诊断](gpu20/README.md) · [CPU 感知对照页](../../../deliverables/research/scene065_cut_20261219/trackers.html) · [原回合](../../../deliverables/research/scene065_cut_20261219/tracking.html) · [StreetWorld 榜单](https://zju3dv.github.io/StreetWorld/#leaderboard)

```mermaid
flowchart LR
  A[自车位姿与三前视] --> B[按时间校验像素和标定]
  B --> C[SSDLite 固定检测]
  C --> D[IoU / SORT / ByteTrack]
  B --> E[UniAD / SparseDrive]
  B --> F[VAD / ST-P3]
  D --> G[身份、中心误差、车身内占据]
  E --> G
  F --> G
  H[世界真值] --> G
```

## 比较目标

选择 [StreetWorld nuScenes 2 Hz 全部 650 场景](https://zju3dv.github.io/StreetWorld/assets/project-page-dist/leaderboard/nuscenes.json)的四个模型。[榜单快照](leaderboard.json)保留公开的路线完成率、来源与文件摘要。这里研究 Waymo scene-065 单一场景。固定 UniAD L1 产生的自车位姿、时间、标定和图像，使用原生预处理。所有模型输出仅用于离线比较。

| 模型 | 输入和状态 | 观测 |
|---|---|---|
| [UniAD v1.0.1](https://github.com/OpenDriveLab/UniAD) | 先前 GPU 推理，重新核对 20 个决策输入和输出 | a17 输出匹配 13/20。raw075 内部查询 0.255、误差 1.156 米，低于活动门槛 0.35。连续五步未匹配 |
| [SparseDrive Small Stage 2](sparsedrive/README.md) | CPU，20 步连续回放，16 步独立冷重放 | 全段匹配 20/20，ID 7，中心误差均值 0.499 米。raw075 误差 0.898 米 |
| [VAD Base](vad/README.md) | CPU，raw045、060、075、095 分别重置历史 | 三维匹配 0/4。距离放宽至 3 米后 1/4。raw075 最近车类框误差 2.804 米，分数 0.324。无持久 ID |
| [ST-P3](stp3/README.md) | CPU，三帧历史。4 组探针、18 个连续窗口及 4 组补黑对照 | 车身内车辆占据总计 156/762 格。raw075 有 12/50 格，与车身相交的连通域中心偏近 3.39 米 |

[三维逐步读数](scores_cpu.json)使用统一的后轴右、前坐标。车类分数至少 0.30，中心距离不超过 2.5 米且最近的真实车辆为 a17。ID 为各模型内部编号。模型输出端已有筛选会影响此后可计分的候选。跟踪历史、检测分数和语义占据分别分析。ST-P3 输出的车类格按车身内 0.5 米格心计，画面上的凸包仅用于展示。

原回合 raw000–055 采用清理后 35K。raw060–095 正前视采用因果 ReCam，左右前视沿用清理后 35K。正前视只在 raw075 换为 Qwen 引导的 ReCam 时，后续时刻不参与对照。SparseDrive 两次回放的前 15 步逐项一致，raw075 仍为 ID 7，中心误差降至 0.811 米，首个半秒规划点纵向位移从 1.504 增到 1.669 米。位移已扣除 StreetWorld 坐标转换的安装平移。原 UniAD 查询分数由 0.255 变为 0.261。

[后摄配对](stp3/paired.json)在相同三前摄上增加空白后三摄。raw075 前方 30 米、横向各 6 米的 1,440 格中，ST-P3 预测车辆占据 193 → 307 格，124 格改变类别。a17 内 50 格逐位一致。UniAD 另备后摄空间注意力屏蔽对照。该对照保留六路输入张量和原归一化，只关闭后路查询的可见性，让原有融合分母随有效视角更新。[CPU 单测](rear_attention_test.json)执行上游注意力聚合逻辑，以常量采样替代可变形注意力，覆盖前后重叠、单前和单后区域。

## 固定检测和关联

[二维逐帧读数](assoc.json)采用 torchvision 的 SSDLite320 MobileNetV3 Large COCO，分别用 0.17.2、0.22.1 实测。两版本合计 228 次 CPU 前向，复用相同像素的推理，检测结果逐项一致。先把正前视按策略输入放缩至 1600 × 900，检测框还原到 480 × 320。原分辨率另设对照。真实车身区域只在关联完成后评分。

[IoU 贪心](assoc.py)、[SORT](https://github.com/abewley/sort/blob/2236dff5019565958b84df7d871d41cc1db58ac7/sort.py) 和 [ByteTrack](https://github.com/FoundationVision/ByteTrack/blob/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99/yolox/tracker/byte_tracker.py) 在 raw060–095 分别连续跟住 8/8 次。全段匹配 16、15、10 次。ByteTrack 初始保留分数 ≥ 0.05 的检测供算法筛选，关联高分门槛 0.30，保活两次决策。只传高分框时这 8 次仍保持原 ID。另用低分合成检测验证二次关联分支。参考 [Autoware 组件](https://github.com/autowarefoundation/autoware_universe/tree/main/perception/autoware_bytetrack) 的选择，执行上游 Python 实现。

## 复核

在优云的 `/root/autodl-tmp/_wsjob/scene065_cut_20261219/trackerlab` 内运行。当前环境和原始记录保留在实例。三维模型准备见各自目录，三摄输入摘要见 [inputs.json](inputs.json)。已有检测、测评结果可直接核验。

```bash
P=/root/autodl-tmp/envs/drivingeditor/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$P" preflight.py
"$P" detections_verify.py --full
"$P" assoc.py
"$P" benchmark.py
"$P" review_data.py
```

首次准备时先执行 `inputs.py`。在 hyporender-cpu 和 drivingeditor 环境各运行 `detections.py --probe`、`detections.py`，再执行 `detections_verify.py --write`、`bash prepare_assoc.sh`。环境校验和所有源文件核对后，以 `preflight.py --freeze` 生成该版回执。核验失败时先追查变化来源。重放页面引用既有本地媒体 `media/diff115_L1.mp4`，对应实例 `../work/diff115/export/diff115_L1.mp4`，SHA-256 为 `0d47d283f5a93b78ce29e817b03b1337c550a7db67654ff9c03ead92da3d4085`。

## GPU 阶段入口

只在带卡阶段逐条执行。先校验原生 SparseDrive 20 步的匹配、ID 和误差，再跑仅替换 raw075 的冷重放。VAD 补齐历史，UniAD 先复现原输入再屏蔽后摄注意力。ST-P3 比较原生批处理与 CPU 分块。每个进程结束后单独验收，控制器和物理状态保持冻结。

```bash
"$P" preflight.py --gpu sparsedrive --arm actual
"$P" preflight.py --gpu sparsedrive --arm nine
"$P" preflight.py --gpu vad --arm actual
bash reargpu/run.sh --rear
bash reargpu/run.sh --arm clean
"$P" preflight.py --gpu stp3 --cams 3 --phase probe
"$P" preflight.py --gpu stp3 --cams 6 --phase probe
```

**免责声明**　本页为前期 CPU 记录，SparseDrive、VAD 和 ST-P3 使用 CPU 分块或等价算子。原生 GPU 结果另见上方闭环与后续诊断。VAD 四次冷启动不能代替完整历史。占据连通域可能与邻车合并，补黑导致的变化需要独立真值判别。固定观测下的跟踪和规划点变化不能证明新的闭环刹车或碰撞结果。
