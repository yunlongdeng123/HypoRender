# Waymo 692 上的 VAD-Base

```mermaid
flowchart LR
  A[三路实拍与三路占位图] --> B[StreetWorld 图像与标定解析]
  C[自车状态和直行指令] --> B
  B --> D[VAD 时序鸟瞰特征]
  D --> E[按指令选择位移序列]
  E --> F[自车前向和左向轨迹]
  F --> G[统一评价]
```

## 服务器入口

采用 [StreetWorld 的 VAD 接口](https://github.com/lllcccfff/policy-launcher/tree/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95/vad) 和 [VAD 发布的 R50 Base 权重与配置](https://github.com/hustvl/VAD/tree/1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8)。`setup.sh` 在优云校验两套源码和云端权重，权重缺失时下载到临时文件，比对固定 SHA-256 摘要。复用 `python.txt` 所指的既有环境，含 Python 3.9.25、Torch 2.1.0+cu118、MMCV-full 1.7.2、MMDetection 2.28.2、MMSegmentation 0.30.0 与 MMDetection3D 1.0.0rc6。既有环境已将 MMDetection3D 的 MMCV 版本上限放宽至 1.7.2。旧数据集导入路径在进程中映射到 MMCV 的 points_in_boxes_part。

```bash
cd /root/autodl-tmp/_wsjob/ego692_e2e_20261220
bash vad/setup.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
V="$(cat vad/python.txt)"
flock /tmp/ego692_model_load.lock "$V" -B vad/test_attention.py
flock /tmp/ego692_model_load.lock "$V" -B vad/audit.py
flock /tmp/ego692_model_load.lock "$V" -B -u policy.py vad 70 vad/70-replay.json
# GPU 开机后执行
"$V" -B -u policy.py vad 70 vad/gpu-70.json --device cuda
```

## 输入与复验

- 原图按 StreetWorld 的 RGB 通道顺序输入。归一化采用其启动器和权重内嵌配置中的均值 103.53、116.28、123.675，标准差均为 1。执行时缩放到 1280 × 720，同步缩放内参。后向三个槽位为黑图。所有视图先共同进入鸟瞰图编码器，再接规划头。
- 原生解码器输出包含虚拟激光雷达到自车坐标转换引入的前向 0.943713 米偏置，统一评价入口只扣除一次。每次新起点使用全新进程。连续推理沿用同一场景的鸟瞰特征。CPU 前向按每批两台相机提取独立图像特征，按每批 384 个查询计算可变形注意力。GPU 走原有 CUDA 分支。源代码和优化器状态保持不变。
- [注意力核验](attention.json) 比较两种 FP32 输入下的分块计算和完整 MMCV 算子。[早期接线探针](probe.json) 仅用于无历史的旧裁剪，使用旧包 `packets/raw070.json`，运行时未采用注意力的内存布局优化。当前统一测试改用 `full/` 下的完整视野，冷启动、预热与正式帧分别记录。

## 预热后的异常

[raw070 开环回执](70.json) 在 raw060、065 预热后给出半秒前进 8.08 米、三秒前进 48.86 米的预测。当时车速约 4.8 米每秒。预测明显偏离当前运动状态，保留原输出并标为异常。总共执行三次完整神经前向。脚本运行中，公共入口的命令行候选增加了 SparseDrive。回执中的脚本摘要对应写入结果时的版本。输入与解码[校验记录](audit.json)同时保留两版摘要。

[上游标签生成](https://github.com/hustvl/VAD/blob/1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8/tools/data_converter/vad_nuscenes_converter.py#L430-L459)约定直行对应第三分支，目标为相邻激光雷达位置的位移。复验时保留相机名称、标定、CAN 状态、方向与尺度。测试轨迹在每个时间间隔前进 2 米、左移 0.25 米。后续应对照 CPU 与 GPU 的同包输出，并单独检查图像通道、后视缺失和时序历史的影响。

**免责声明**　CPU 接线与实拍开环预测仅验证模型输入、历史状态和规划输出。后向三路为空，跨域性能与原榜单分数不可直接比较。当前异常的原因尚未确认。
