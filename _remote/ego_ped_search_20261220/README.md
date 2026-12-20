# Waymo 自车与过街行人

[交互回放](../../deliverables/research/ego_ped_search_20261220/index.html) · [原始标签筛选](../../deliverables/research/ego_ped_search_20261220/screened.json) · [间距与敏感性](../../deliverables/research/ego_ped_search_20261220/geometry.json) · [停车后起步](../../deliverables/research/ego_ped_search_20261220/after_stop.json) · [35K 存储核验](storage/README.md)

```mermaid
flowchart LR
 A[WaymoQA 训练记录] --> B[12 段原始标签]
 B --> C[实拍框与三维轨迹关联]
 B --> D[自车位姿和实测路程]
 C --> E[行人能见度与遮挡]
 C --> F[有向框间距和首个接触对象]
 D --> G[保持初速、制动或停车后起步]
 G --> F
 E --> H[实拍与轨迹对照]
 F --> H
```

## 场景选择

采用 [DriveStudio 的零基编号](https://github.com/ziyc/drivestudio/blob/e59bda4fa681f829dbb1d65f0de582b0f633c450/data/waymo_train_list.txt#L693)。从 [WaymoQA](https://github.com/heesangh/D3VL-and-WaymoQA) 的 762 段训练记录中初选 12 段，使用 [Waymo 感知数据](https://waymo.com/open/about/) 的实测自车位姿、激光标注与相机标注复核。取前 5 个间隔的平均速度，筛选初速至少 1 m/s 的起点，沿实测路线保持初速，最多检查 7 秒，止于剩余实测路程。692 与 766 均有行人首先与车身相交的起点。优先选择直行、单人过街的 692，766 留作转弯和多人测试。

主案例为 `7458568461947999548_700_000_720_000`，三前视各 198 个时刻。raw070–104 的目标行人 `9tWcSOmR5vZDNsHHEMTrJA` 连续关联 35 帧，自车沿实测路线保持 5.13 m/s，2.555 秒首次相交。延迟 0.7 秒后以 2 m/s² 制动可留出 3.18 米。在 STOP 标志处，另设两组车均已停稳的对照。推迟行人 3 秒后，立即起步在 1.79 秒相交，多等 1 秒再起步保留 0.97 米。

自车使用项目统一的 5.224 × 2.05 米车身，框中心在定位原点前方 1.458 米。原时刻与 10 毫秒采样同时检查。首次相交时刻再按 1 毫秒检查，显示帧采用首个相交的相机时间戳。后续测试应单独初始化 692，用自车传感器驱动规划，世界坐标真值仅用于渲染和独立评价。参考 [ControlPed](https://arxiv.org/abs/2610.06171) 生成多视角观测，按 [NavHumans](https://arxiv.org/html/2612.24126v1) 分开记录识别与制动。

## 复核

在优云本次工作目录中运行。单段读取须有挂载的云存储、对应数据访问权、Waymo protobuf、NumPy 和 Shapely。文件名、来源版本和 SHA-256 见筛选记录。

```bash
cd /root/autodl-tmp/_wsjob/ego_ped_search_20261220
CPU=/root/autodl-tmp/envs/hyporender-cpu/bin/python
DATA=/cloud/cloud-s3fs/HypoRender-065-20261219/datasets/waymo_v1_4_3/individual_files/training
SRC="$DATA/segment-7458568461947999548_700_000_720_000_with_camera_labels.tfrecord"
"$CPU" candidate.py 692
"$CPU" screen_tracks.py t692
"$CPU" evaluate.py t692 70 104 9tWcSOmR5vZDNsHHEMTrJA
"$CPU" after_stop.py
"$CPU" visual_check.py t692 "$SRC" front --frames $(seq 70 104)
"$CPU" viewer/build.py --data t692/case.json --out preview --media front
```

完整页面使用随报告提供的 `case.json`，其中包含停车后对照、参考文献和筛选记录。以下示例在本地仓库根目录执行。显示实拍时增加 `--media`，指向经过摘要核验的 35 张图片所在目录。

```bash
python _remote/ego_ped_search_20261220/viewer/build.py --data deliverables/research/ego_ped_search_20261220/case.json --out preview
```

**免责声明**　原始记录未发生碰撞。时间调整与速度对照属于探索性几何验证。训练集片段用于开发，未运行新场景重建或 UniAD 闭环。图像仅展示原始观测，Git 版只含轨迹。
