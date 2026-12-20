# SparseDrive-S · Waymo train-692

[上游模型](https://github.com/swc-17/SparseDrive/tree/ec0225d4b7a2dd7e6ce10179a2b7660dcb74b2f1) · [官方权重](https://github.com/swc-17/SparseDrive/releases/tag/v1.0) · [StreetWorld 策略](https://github.com/lllcccfff/policy-launcher/tree/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95/sparsedrive) · [环境校验](runtime.json) · [视场核验](projection.json)

```mermaid
flowchart LR
  A[三前视和三个空后视] --> B[相机标定与图像预处理]
  B --> C[稀疏目标和地图特征]
  D[自车状态与历史位姿] --> E[跨帧实例关联]
  C --> E
  E --> F[运动预测与规划]
  G[直行命令] --> F
  F --> H[未来3秒的六个航点]
```

## 输入约定

- 使用第二阶段 nuScenes 权重和 StreetWorld 的 `SparseDriveNativeAgent`，统一按前向、左向输出坐标。安装平移为前向 0.943713 米，公共入口在模型返回后扣除。模型自己的虚拟激光雷达高度为 1.24523 米。
- 公共实拍输入读取 `full/`。自车加速度字段映射到 `accelerate`，历史时间用相对秒。raw060–104 的 45 个 Unix 时间戳直接转成 float32 会合并成同一个值，改用相对秒能保留全部间隔。场景切换时官方策略重置实例队列，并把 PyTorch 种子重置为 0。
- 每摄将 1600 × 900 缩至 704 × 396，去顶部 140 像素。把正前视 35 帧独立标注框按同样的图像变换投影，全部位于 704 × 256 画布内。审计脚本与策略推理分开执行。
- 模型依赖与已有实验共享，只读使用优云环境、上游源码和权重。项目内保留轻量加载器 `model_runtime.py`，优云云存储保存模型权重，当前目录的 `anchors/` 只缓存从权重提取并复核的四组锚点。加载时严格匹配模型张量并检查有限值。推理仅接收本场景的图像、历史位姿、自车运动和命令。

## CPU 单点复核

[原始回执](70.json) · [算子小例](ops.json)

raw060 和 raw065 提供历史，raw070 作为单次决策。模型严格加载 1,324 个有限状态，进程峰值常驻内存约 2,067 MiB。扣除安装偏置后，首个 0.5 秒航点前移 2.390 米，3 秒末前移 12.900 米、右移 0.300 米。双线性聚合和注意力的小输入测试与独立双精度公式对照，最大绝对误差分别约为 1.22 × 10⁻⁶、3.77 × 10⁻⁷。

## 复现

优云运行目录内需要已有的 Python 3.9 环境、`scene065_cut_20261219/trackerlab/sparsedrive/src`、同级源码归档、云权重及 `stp3/vendor/policy_launcher`。依赖位置与版本见 `runtime.json`。在无卡环境串行检查，复跑时更换输出文件名。

```bash
cd /root/autodl-tmp/_wsjob/ego692_e2e_20261220
PY=$(cat sparsedrive/python.txt)
"$PY" -B sparsedrive/bootstrap.py
"$PY" -B sparsedrive/projection.py
"$PY" -B sparsedrive/check_ops.py
flock /tmp/ego692_model_load.lock env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES='' \
  "$PY" -B -u policy.py sparsedrive 70 cpu/repeat/sparsedrive-070.json --device cpu
```

**免责声明**　单次规划不能证明实际车辆是否碰撞。当前加载器用 PyTorch 双线性采样实现可变形聚合，用缩放点积注意力替代外部 FlashAttention 内核，CPU 骨干网络逐摄运行。原生 CUDA 算子的逐值对照与 GPU 前向仍待实测。
