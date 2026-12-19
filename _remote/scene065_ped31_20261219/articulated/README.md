# Scene 065 · 行人 31 关节高斯

[训练与编辑对照](../../../deliverables/research/scene065_ped31_20261219/articulated/index.html) · [原始观测](../../../deliverables/research/scene065_ped31_20261219/index.html)

```mermaid
flowchart LR
  A[160 个训练时刻] --> B[正前实拍关键点与同帧 LiDAR]
  B --> C[局部坐标系拟合 24 关节]
  B --> D[457 个人体高斯共享外观]
  C --> E[关节蒙皮与时变形变]
  D --> E
  W[物理轨迹与编辑指令] --> E
  A --> F[场景初始化与静态排除]
  E --> G[按深度合成]
  F --> G
  G --> H[三目 RGB 与分层可见贡献]
  H --> I[保留 删除 移动 恢复]
```

## 表示和训练

参考 OmniRe 的 [DeformableNodes](https://github.com/ziyc/drivestudio/blob/main/models/nodes/deformable.py) 与 [SMPLNodes](https://github.com/ziyc/drivestudio/blob/main/models/nodes/smpl.py)。本实现采用手工定长骨架及 SMPL 关节顺序。三维根位姿来自行人 31 的物理轨迹。正前视 Keypoint R-CNN 在实拍中提供二维观测。对关节角进行受限拟合，使用训练时刻插值或短时保持。每个训练位置的速度上下文只取相邻训练时刻。同一物理时刻的三路相机共享一次人体状态。

沿骨段放置局部椭球，可靠彩色点初始化共享外观。线性混合蒙皮变换中心，主关节驱动旋转。局部位置、时间编码和实例向量输入两层隐藏层的形变网络，修正中心、旋转和尺度。人体使用独立标签 1031。静态层移除行人残留，保留道路点。人体单独优化，正前视可见贡献约束覆盖，低置信帧减弱覆盖权重，外观仅用置信度至少 0.5 的点。遮挡采用 S1 统一光栅化，24 通道内用剩余贡献表示行人。分层 RGB 单列 `ped31`，`bundle.independent(cam,1031)` 提取单独人体。

```python
with bundle.person.edited(active=False):
    deleted = bundle.render(cam, aux=False)
with bundle.person.edited(translation_m=(0.4, 0, 0)):
    shifted = bundle.render(cam, aux=False)
with bundle.person.edited(pose_source=77):
    other_pose = bundle.render(cam, aux=False)
```

平移在场景原始坐标系中以米为单位。姿态替换使用另一个训练时刻的局部身体状态，保留当前根位姿及外观。离开上下文恢复。物理在场与视觉支撑分开，缺少姿态支撑时不输出人体高斯。

## 优云复现

保留 [原始点层初始化](../README.md) 和已校验的 `scene065_ped31_20261219_lean`。当前运行位于 `/root/autodl-tmp/_wsjob/scene065_articulated31_r2`，编号 `1797697599953892924`。姿态拟合和预览材料在同级 `scene065_smpl31_20261219`，当前训练组装与复测在 `scene065_articulated_prep_r2`。这些名称中的 autodl 为迁移保留路径。所有命令在服务器执行，复现实验请使用独立的新目录和新编号。以下以 r3 为例，需先把本目录的 Python 文件、`../youyun/review_pack.py` 和已校验的 torchvision 检测器放到新准备目录，检测器路径为 `assets/kp.pth`。推理与训练均用迁移保留的 drivingeditor 环境。

```bash
set -e
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
W=/root/autodl-tmp/_wsjob
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
A="$W/scene065_articulated_prep_r3"
Q="$W/scene065_articulated31_r3"
cd "$A"
"$PY" -B detect.py four detect4
"$PY" -B fit_pose.py --input detect4/pose.json --out fit4
"$PY" -B probe.py --stage four --fit fit4/rig.npz --out probe4
```

核对四帧身份、动作与投影后再进入短段。两组原图与人体预览保存在对应目录的 `preview.jpg`。

```bash
"$PY" -B detect.py clip detect17
"$PY" -B fit_pose.py --input detect17/pose.json --out fit17
"$PY" -B probe.py --stage clip --fit fit17/rig.npz --out probe17
```

短段检查通过后拟合全部训练姿态。从原始三目数据初始化，与旧 S1 35K 的对照仅用于评价。训练和验证按 `raw % 5 == 4` 划分，验证图像和回波不进入训练。

```bash
"$PY" -B detect.py all detect_train
"$PY" -B fit_pose.py --input detect_train/pose.json --out fitall
"$PY" -B make_job.py scene065_articulated31_r3
cd "$Q"
CUDA_VISIBLE_DEVICES="" "$PY" -B cpu_check.py
CUDA_VISIBLE_DEVICES="" "$PY" -B launch.py
"$PY" -B -u launch.py --execute
```

短跑在第 600 步保存，独立进程恢复并重放 601–611 步，比较完整状态和采样序列。检查几何阶段 2K 后的阴影分支和实际三目评价。累计训练迭代至少 600 秒后，只有全部工程检查通过才会重新从零启动正式训练。正式 5K 后停止，按实拍、旧 35K、新模型、删除四列评价。无 Qwen、ReCam 或扩散监督。

```bash
F="$Q/runs/实际运行编号"
"$PY" -B "$A/check_body.py" "$F/r_smoke/complete_000600.pt" "$A/body600.json"
"$PY" -B "$A/check_body.py" "$F/sh_5k/complete_005000.pt" "$A/body5000.json"
"$PY" -B "$A/review_pack.py" --run "$F/sh_5k" --job "$Q" --output "$A/key5k"
```

首轮在正式队列运行时用 `"$PY" -B "$A/after_train.py" "$F"` 绑定当前进程和短测回执，队列成功退出后自动执行上述导出和检查，并加载正式 5K 检验分层与编辑。若采用自动方式，跳过重复导出。与旧 5K 的对照读取原始评分表，复核 raw039、044、049、139 三路相机有效区域与旧 35K 记录一致，逐视图计算 PSNR 与 SSIM 后取平均。

## 共享显存与正式恢复

首轮正式训练在第 2,000 步反向传播时显存不足，保留了 1,999 步日志和第 1,000 步完整保存文件。恢复目录为同一场景下的 `runs/1797700222344123998`。`recover.py` 建立并核验恢复用目录后，在等待显存时被新控制器接替。原队列停止、完整保存文件通过校验且目标目录没有已启动的分段时，使用 `"$PY" -B -u "$A/durable.py" "$F"`，F 指向新恢复目录。这个入口专用于本次恢复，首轮新训练仍走原生入口。

`durable.py` 生成并记录独立入口摘要。只改周期保存和显存不足时的退出逻辑，沿用原训练器的采样、优化器、学习率和阶段日历。每 200 步写一次滚动完整状态，永久节点为第 2,000 和 5,000 步。每 20 步检查一次设备剩余显存加本进程可复用缓存，低于 2,500 MiB 时尝试提前保存并释放进程。显存突发耗尽时使用最近一次校验通过的完整状态，损失的计算单列，绝不把未完成的更新算作已保存进度。启动前每 20 秒检查一次，连续三次可用显存达 20,000 MiB 才加载。连续三次从同一步启动均无进展时停止并保留日志。原验证回执、旧现场、恢复信息、分段记录和正式指标分别见 `smoke_passed.json`、首轮数据、`recovery.json`、`segments.json`、`formal.json`。原目录和恢复目录均保留在优云。

先目视检查四帧和留出帧。独立编辑用 `"$PY" -B "$A/edit_review.py" "$F/sh_5k"`，需要复验窗口时只对表现合格的组追加 `--clips sequence edge_clip` 中对应项，工程记录位于新建的 `inspect_*` 目录。将对应的 `layer_edit.json` 复制到准备目录，再将对照导出到全新 `$A/review5k`。本机 `refresh.py --version 3 --attempt 实际运行编号` 仅读取轻量回执和明确列出的预览。报告的媒体由本机 D 盘提供，服务器保留原始训练状态。

**免责声明**　该实现借鉴 OmniRe 的建模思路，未加载官方 SMPL 网格。单目关键点不能提供三维姿态真值。衣物轮廓与随身物件没有独立建模。行人只有正前视直接观测，左右前视用于排查误生成。无行人背景缺少同一时刻的实拍真值。
