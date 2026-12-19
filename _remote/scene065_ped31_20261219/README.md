# Scene 065 · 行人 31 独立高斯

本轮固定原位三目、160 个训练时刻、39 个验证时刻。验证条件为 `raw % 5 == 4`。旧版 35K 只用于评价。当前运行在优云智算，服务器保留数据与完整运行状态。路径中的 `autodl-tmp` 是为兼容旧版保留的目录名。

```mermaid
flowchart LR
  A[三目实拍与同帧 LiDAR] --> B[训练帧分离与遮挡检查]
  B --> C[静态层与道路取色]
  B --> D[车辆局部高斯]
  B --> K[正前视关键点与同帧点云]
  K --> E[24 关节蒙皮与共享可变形高斯]
  F[物理轨迹与相机标定] --> G[同一深度排序的 S1 渲染]
  C --> G
  D --> G
  E --> G
  G --> H[RGB 深度和身份监督]
  H --> E
  G --> I[三目保留 删除 恢复]
  J[原机位旧 35K] --> I
```

## 当前入口

行人 31 当前采用共享的关节高斯，见[复现实验](articulated/README.md)和[训练及对照页](../../deliverables/research/scene065_ped31_20261219/articulated/index.html)。下方保留旧版逐时刻点层的部署与 CPU 复验记录。旧版训练入口已停用，本轮只使用其冻结的场景初始化与数据加载逻辑。

## 旧版逐时刻点层与优云智算迁移

部署源目录为 `/root/autodl-tmp/_wsjob/scene065_ped31_20261219`。相邻的 `scene065_ped31_20261219_lean` 是独立训练目录，仅修改配置内的四个私有路径与正前图像缩放时机。原始观测、旧权重、缓存和原运行清单只读。当前使用 [CPU 复验回执](../../deliverables/research/scene065_ped31_20261219/checks/youyun_cpu.json)，原始运行清单与新清单的关系见[加载器记录](../../deliverables/research/scene065_ped31_20261219/checks/youyun_lean.json)。

以下命令可在无卡模式执行。默认核对上一次复验凭据、实际输入与当前代码，只打印计划。加 `--refresh` 会在新目录顺序重跑四组 CPU 测试，保留旧凭据。

```bash
cd /root/autodl-tmp/_wsjob/scene065_ped31_20261219
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
CUDA_VISIBLE_DEVICES="" "$PY" -B youyun/ready.py
```

重建迁移目录时，将本仓库的 `youyun/*.py` 部署到上述源目录的同名子目录。保留已验证的原始 211 项，不把仓库测试代码覆盖到运行包。优云的 `/root/HypoRender` 提供独立的评价测试文件。仅在全新部署时按顺序运行下列命令。已有副本用 `create_lean.py --verify`。

```bash
CUDA_VISIBLE_DEVICES="" "$PY" -B youyun/paths.py --restore
CUDA_VISIBLE_DEVICES="" "$PY" -B youyun/create_lean.py --create
CUDA_VISIBLE_DEVICES="" "$PY" -B youyun/ready.py --refresh
```

1. `paths.py` 按 G1 原始清单比对 1,990 份输入，缺失时只补回 `frozen_evidence/observations` 链接。核对旧 35K 评价文件、恢复比较器、时间轴与缓存的结果见[路径记录](../../deliverables/research/scene065_ped31_20261219/checks/youyun_paths.json)和 CPU 复验回执。
2. `repeat.py` 验证初始身份、独立删除与恢复、留出投影及评价逻辑。`baseline_sweep.py` 解码 597 组对照并重算 117 张验证图。相机集合按原生时间索引构建，旧标记中的 20 个冲突时刻只作记录。
3. `seed_replay.py` 复算原始点云顺序、车辆和行人过滤、道路取色。`loader_cpu.py` 在 CPU 测试中将相机数组映射到临时文件，重定向张量分配，在 199 个时刻比对缩放前后送入模型的张量。通过后核对 480 个训练观测、117 个留出观测、静态道路证据与采样器恢复。常驻图像数组减少 93.75%，计算范围只含正前实拍、动态 RGB、天空和实例四类。
4. 旧版启动脚本为 `youyun/ready.py`。运行前复核主存至少 16 GiB、可用显存至少 20,000 MiB、磁盘至少 22,000,000,000 字节。三份扩展仅含 sm_86 cubin，无 PTX。按 [NVIDIA 兼容规则](https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html) 检查实际算力，兼容示例见[设备列表](https://developer.nvidia.com/cuda/gpus)。如需不同架构，在隔离环境重建三份扩展并重新核验，保留原环境及 24 通道光栅化配置。
5. 训练日志位于 `scene065_ped31_20261219_lean/runs/<时间戳>`。先做至少 600 秒真实训练短跑，恢复第 600 步、重放至 611，检查 2K 切换和评价，随后正式从零到 5K 停止。手动评价在该独立目录执行。

## 原始实验与复建说明

在 `/root/autodl-tmp/_wsjob/scene065_ped31_20261219` 执行。使用 `/root/autodl-tmp/envs/drivingeditor/bin/python`。依赖相邻目录 S1_front3_vehicle_box_only_20261210 的冻结源码、点云、标定、道路缓存与旧版原位三目图。原 S1 输入和代码保持只读。`assemble.py` 为本实验生成隔离副本，验源、修改副本，再锁定文件清单。已有现场直接核验即可。

```bash
cd /root/autodl-tmp/_wsjob/scene065_ped31_20261219
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" "$PY" -B launch.py
```

`launch.py` 默认只校验并显示运行计划。优云训练由上方 `youyun/ready.py` 在独立副本中调用，短跑和正式训练分开记账，训练入口不接受旧 35K 或外部检查点。按原方法先完成 R 几何阶段的 2,000 步，再交给 SH 关联阴影分支，正式第 4,000 步启用阴影。工程短跑另行提前触发。首阶段在 5,000 步结束，默认不续训。

## 复建及核查

1. 复用经过脱离验证集检查的初始点云。全新准备时在空现场按顺序运行 `observations/build.py four`、`observations/build.py clip`、`observations/build.py full` 和 `observations/verify.py`。逐帧点集与监督分属 train.npz 和 val.npz，poses.npz 只含物理位姿、尺寸与时刻信息。不要把留出图片或回波加入训练。车辆与行人身份以原始轨迹 ID 为准。
2. 依次运行 initial 下的 `preflight.py`、`masks.py`、`support.py`、`road_replay.py`、`road_color.py`。这些脚本在新现场生成独立的校验记录。道路重算表只在服务器使用，旧版道路颜色逐项核回后再剔除保护区取色。远端输入含原始相机及轨迹索引，背景清理采用原始车辆剔除顺序和训练时刻行人扫掠范围。现场路径固定，重建请使用隔离目录并同步相应路径。
3. 在无卡环境按顺序运行 `assemble.py`、`cpu_check.py` 和 `launch.py`，环境设置同上。评价单测在仓库源码根目录运行，优云通过 `repeat.py` 从仓库加载。轻量结果位于 [CPU 核验](../../deliverables/research/scene065_ped31_20261219/checks/cpu.json) 和 [运行文件摘要](../../deliverables/research/scene065_ped31_20261219/checks/manifest.json)。完整清单以远端现场为准，本地检查脚本不参与训练。
4. GPU 阶段检查 `runs/<时间戳>/status.json`。工程短跑恢复第 600 步并核对全部状态，重放 601–611，走通 R 到 SH 切换和评价。累计训练迭代至少 600 秒，需通过损失、梯度、观测覆盖、显存、采样器与删人恢复核验。正式从第 0 步重新开始，产物位于 `sh_5k`。检查 `review_four`、`review_holdout`、`review_a27`。四帧人工审查通过后用 `python -B -m core.review runs/<时间戳>/sh_5k --stage sequence` 做连续 17 帧检查。短段通过后才考虑同一入口的 full 评价及 10K。
5. 页面用 D 盘原有三目条带及单张实拍。网页的 samples.js 只记录文件定位、摘要、投影框和稀疏点坐标。Git 不发布原图序列、视频、权重、训练目录与点云。

## 模型边界

车框边缘补点在基础观测完成后、组装前执行。依次运行 `occlusion/audit.py four`、`occlusion/audit.py clip`、`occlusion/audit.py full`。四帧使用 raw136、138、140、176，连续段为 raw128–144。候选必须在人体框内，有独立的行人语义与同像素最近回波，无已分配的车辆实例或更近的实测静态深度，且不与旧点重复。保留原版种子，在加载时以 0.55 权重单独接入 477 个补点，另外 121 个仅供评价。训练相机二次检查深度和车辆像素，三维车辆位姿不变。raw139 对照在 `review_edge_val`，独立时间段复核用 `--stage edge_clip`。

行人身份绑定轨迹 `hwjbzpqVKF5st6Cw21qCyg`，独立编辑标签 1031。以每个训练时刻的单次扫描为局部形体，学习受限位置、颜色、尺度和透明度残差。相邻训练帧的双向近邻在 0.16 米内形成局部对应，插值时只保留一份形体。没有匹配时使用两帧以内的单帧数据，超出范围单列形体缺失。身体六个高度段共享外观修正。颜色可信度低于 0.5 的点只用于弱几何监督，颜色初始值由同高度可靠训练观测的中位数给出。独立梯度不更新道路和车辆。行人可见贡献由总有效透明度减去所有现有对象和静态贡献得到，保留原始 CUDA 通道数。实例提供 `edited(active=False)`、`edited(translation_m=...)` 和 `edited(pose_source=...)`，退出上下文即恢复。

**免责声明**　CPU 实测范围包括原始数据、原生入口加载、相机投影、点层查询、行人初始状态重载和解析梯度测试。旧版试跑在 600 步后结束，正式更新为零。逐时刻局部点没有人体骨骼约束，仅原机位正前有直接观测。三维框覆盖区域可能含背景。无独立背景真值时，删除残影需单独复核。
