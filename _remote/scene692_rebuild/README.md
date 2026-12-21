# Waymo train-692 · 三维重建准备

[本轮核验](../../deliverables/research/scene692_rebuild/index.html) · [CPU 回执](cpu.json) · [行人拟合](pose/README.md) · [UniAD 对照](../ego692_e2e_20261220/uniad_check/README.md)

```mermaid
flowchart LR
 A[原始三前视与 LiDAR] --> B[曝光校正与近点筛选]
 B --> C[静态场景和刚体点云]
 B --> D[行人独立观测与背景排除]
 E[训练帧关键点] --> F[24 关节拟合]
 F --> G[蒙皮与时变残差]
 D --> G
 C --> H[三维高斯联合光栅化]
 G --> H
 H --> I[独立留出与删人复核]
```

## 数据与模型

使用 Waymo 训练集 7458568461947999548_700_000_720_000，目标轨迹 9tWcSOmR5vZDNsHHEMTrJA。三路来自同一个时刻，存储顺序为正前、左前、右前。原生 1920 × 1280 图像去畸变并缩至 480 × 320。198 个时刻，raw 编号除以 5 余 4 的 39 个时刻留出，477 张训练图、117 张留出图。留出观测只用于评价，运动与姿态按训练邻居插值。

- [相机](sensors.json)与[滚动快门](rolling.json)按每路曝光位姿重投影。对应关系的逐视图 P95 中位数从 1.817 降至 1.007 像素。577 路次改善或持平，最大回退为 0.018 像素。模型使用中心曝光相机和校正图。
- [三维初始化](init_all.json)从训练时刻实测点中划分出 490,000 个静态点、14 个其他运动实例的 93,115 个局部点，目标行人有 53,601 条彩色点观测。剔除目标扫过体积内的 3,920 个残留静态候选，同时保留下层道路证据。[高处补点](facade_all.json)使用 53 个训练锚点，两帧跟踪辅助三角化、第四帧检查。增加 34,960 个稀疏静态点。激光重叠带内 1,821 个匹配点的深度相对误差中位数 1.38%。
- 从 065 已验证且固定摘要的 actor.py 复用人体布点、骨骼权重、局部颜色初始化、位置编码、残差网络和局部采样方法。692 独立初始化 457 个人体高斯，按 1.70 米人体尺度缩放。135 个时刻有直接姿态观测，35 个短间隙插值，7 个短时沿用，21 个低置信占位。占位仅提供可渲染姿态，禁止其观测初始化人体颜色或更新人体参数。人物时序正则只用训练邻居。
- 使用 065 同一套可微高斯光栅器。为 692 单独实现三目场景、静态点与动态点的优化和评估入口。固定点数先做 5K 试验，联合监督颜色、稀疏深度和覆盖度。行人单独接收局部颜色、可见性、溢出与时序约束。渲染接口支持隐藏目标、世界平移及切换局部姿态。首轮不继承 065 场景权重，不迁移其路面与显式阴影参数，不加 Qwen 或 ReCam。
- [CPU 检查](cpu.json)包括四个锚点、连续 17 个时刻和跨摄像头四个时刻，核对切换、隐藏、投影、静态保留、按训练集采样、正前与左前两个优化探针及恢复后重复下一次更新。测试使用简化投影损失和临时状态，正式训练从第 0 步开始。独立的初始画面用深度排序、黑色环境和最大 13 像素半径生成。

## 优云入口

默认部署为 `/root/autodl-tmp/_wsjob/scene692_rebuild`，已备好训练与留出输入。源数据与 065 行人关键点模型保留原位置。当前实际命令如下，第一组只检查文件、绑定和计划。

```bash
cd /root/autodl-tmp/_wsjob/scene692_rebuild
CPU=/root/autodl-tmp/envs/hyporender-cpu/bin/python
D=/root/autodl-tmp/envs/drivingeditor/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$CPU" -B launch.py
# 需要重新执行 CPU 梯度和恢复验证时
"$D" -Bu preflight.py
"$D" -Bu gallery_check.py
```

下一阶段先确认 GPU 身份、其他作业和剩余显存，在持久会话中执行第一条命令。后续阶段按打印出的运行编号分开执行，保留各阶段检查点。

```bash
"$CPU" -Bu launch.py --execute smoke
# 真实 CUDA 更新累计至少 600 秒，独立冷恢复 200 → 212，核对工程评价与下一阶段
"$CPU" -Bu launch.py --execute 5k --folder "$RUN"
# 5K 四帧通过画质复查后执行连续短段，短段通过再评价独立留出
"$CPU" -Bu launch.py --execute clip --folder "$RUN"
"$CPU" -Bu launch.py --execute validation --folder "$RUN"
```

[CPU 导出复验](gallery.json)共解码 75 张临时对照图，其中 28 个含目标的视图恢复前后像素差为零。四帧、连续段和跨摄交接阶段均逐路保存实拍、重建、删除三栏对照，连续段和交接阶段共检查 63 张对照图的尺寸与完整性。

短跑与正式训练分账。SSD 保存完整网络、优化器和随机状态，每 200 步轮换两个断点，保留 200、2000、5000 步以及完成状态。正式训练中断时同一条 5K 命令增加 `--recover`，按哈希选择同一版本最近完整状态并新建输出目录。工程试验失败从新目录重新验证。GPU 复验 UniAD 的入口及门槛见上方对照说明。

## 从原始数据重建输入

按相同相对位置新建空部署，与 ego692_e2e_20261220 和 scene065_smpl31_20261219 同级。确保 data/source.tfrecord 指向现场的 692 源文件。脚本使用同级 lidar692.py 和优云项目中的 065 人体定义。严格按四帧、短段、全量的顺序验证，每一阶段失败时停止。

```bash
set -e
"$CPU" -B sensors.py
"$CPU" -B rolling.py
"$CPU" -B data/check_geometry.py
"$CPU" -B pose/prepare_actor.py
"$CPU" -B tracks.py
for stage in four clip all; do
    "$CPU" -B pose/detect.py "$stage"
    "$CPU" -B pose/fit_pose.py --input "pose/$stage/pose.json" --out "pose/$stage/fit"
done
"$CPU" -B pose/audit.py
for stage in four clip cross all; do "$CPU" -B initialize.py "$stage"; done
for stage in four clip all; do "$CPU" -B facade.py "$stage"; done
"$D" -Bu preflight.py
"$D" -Bu inspect_scene.py
"$CPU" -B launch.py
```

**免责声明**　当前是开卡前的 CPU 结果。已验证关键点与激光观测的内部对应关系，未验证真实 CUDA 数值与显存、训练后的人体和包袋外观、删除残影或新视角。上部无激光区域的三角化仍有空洞。曝光校正采用局部运动近似，重叠带误差不代表所有高处表面的真实深度。
