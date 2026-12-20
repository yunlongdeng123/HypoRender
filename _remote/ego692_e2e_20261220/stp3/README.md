# ST-P3 · Waymo train-692

[模型及 nuScenes 权重](https://github.com/OpenDriveLab/ST-P3/tree/69aabefd2610951d9e34238142776ed2228673be) · [StreetWorld 策略入口](https://github.com/lllcccfff/policy-launcher/tree/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95/stp3) · [环境校验](runtime.json) · [视场核验](fov.json) · [早期接线记录](engineering_cpu.json)

```mermaid
flowchart LR
  A[三前视和三路黑图] --> C[缩放与裁剪]
  B[历史位姿与相机标定] --> D[时序鸟瞰特征]
  C --> D
  D --> E[车与行人占用、地图与代价]
  F[自车速度、转角与直行命令] --> G[采样1800条候选]
  G --> H[轨迹选择与修正]
  E --> H
  H --> I[未来3秒的6个点]
```

## 复现

在优云的项目运行目录执行。共享 PyTorch 2.7.1+cu126，模型专用包安装到独立 venv。首次部署按固定版本取回两份源码和官方权重。脚本先核对挂载和摘要，权重只驻留优云云存储。省略 `--install` 可只核验安装。复跑时使用新的输出路径。

```bash
cd /root/autodl-tmp/_wsjob/ego692_e2e_20261220
/root/miniconda3/bin/python stp3/bootstrap.py --install
/root/autodl-tmp/envs/hyporender-cpu/bin/python stp3/check_fov.py
flock /tmp/ego692_model_load.lock env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES='' \
  "$(cat stp3/python.txt)" policy.py stp3 70 cpu/repeat/stp3-070.json --device cpu
```

- 保留上游 `STP3NativeAgent` 的预处理、候选采样、预测和规划。加载时直接创建上游模型，按训练器注册五个损失权重，严格加载全部 1,117 个模型张量。两项验证指标缓存保留在权重文件中。EfficientNet 从同一检查点恢复。兼容处理限定在旧 Lightning 元数据和编码器的 NumPy 整型别名。
- 每 0.5 秒一个观测。独立探针输入当前和此前 0.5、1 秒的实拍。前两次调用预热，第三次返回六个轨迹点。独立探针和配对实验使用相同的 NumPy 种子 692。连续实验按回合初始化随机数流。
- 上游返回前向、左向米制坐标，其中包含前向 0.943713 米的激光雷达安装偏置。公共评估入口统一去除该常量。传感器数据中只有前三路是真实观测，缺失后视按公共协议填黑。
- 核验使用独立标注通道。将正前行人二维框的四条边各采样 101 点，使用实测畸变参数与新内参校正，再按网络配置缩放至 480 × 270，去掉顶部 46 像素。raw070–104 的 35 帧均完整保留关联框，框高 50.58–103.45 像素。
- 旧输入 `packets/` 的工程验证在 CPU 完成一次真实前向，峰值常驻内存 3.31 GiB。正式对照统一读取 `full/`，测量时采用共享文件锁串行加载。

**免责声明**　标注框留在视场内只能说明输入没有被裁掉。是否识别行人、是否因行人减速及是否避免碰撞需分开评估。
