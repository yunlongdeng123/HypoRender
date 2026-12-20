# UniAD · Waymo train-692

```mermaid
flowchart LR
    A[实拍三前视与标定] --> B[StreetWorld 六路输入]
    C[后视填黑与实测自车状态] --> B
    B --> D[UniAD 感知与历史 BEV]
    D --> E[预测与规划]
    E --> F[六个半秒轨迹点]
    F --> G[转自车前左坐标和统一原点]
    G --> H[独立几何评分]
```

采用 [StreetWorld 策略启动器](https://github.com/lllcccfff/policy-launcher/tree/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95/uniad)、[UniAD_SIM](https://github.com/hyzhou404/UniAD_SIM/tree/5fb279e39912a5ac7f58e00d56b065cadcd0a749) 和 OpenDriveLab [Stage 2 v1.0.1 权重](https://github.com/OpenDriveLab/UniAD/releases/tag/v1.0.1)。安装脚本复用优云上既有隔离环境，直接从云存储读取权重。每次构造网络都先检验文件摘要，再比较 2,457 项状态的逐张量数值和有限性，随后执行卷积与批归一化融合。

输入按官方顺序传 RGB，前、右前、左前均为独立图像，均采用本站统一的 1600 × 900 全高投影。后、左后、右后为缺失视角填黑。每回合单独启进程，取目标前两次观测预热。规划头每次给出 0.5–3.0 秒的六点轨迹，按官方虚拟激光雷达到自车的变换转为前、左坐标，由统一接口扣除横纵坐标原点偏置 (0.943713, 0) 米。

## 接口与复核

- [适配器](adapter.py) 保留官方图像归一化、标定投影、虚拟激光雷达坐标系和轨迹变换，匹配公开版 UniAD_SIM 的单张量图像、秒制标量、无批维激光雷达位姿及前向参数。同步跟踪器和里程计使用的历史 BEV 状态，并在编码器入口核对相邻位姿差与有符号偏航。可用 `build(pose_fix=False)` 做原始里程计消融。
- CPU 逐相机处理图像主干，按查询分块执行可变形注意力。旧权重的分割头学习四个尺度，实际 BEV 只有一层，原生 CPU 分支会遇到 [#108](https://github.com/OpenDriveLab/UniAD/issues/108) 描述的张量冲突。兼容逻辑参照 [MMCV 1.7.2 的 CUDA 地址计算](https://github.com/open-mmlab/mmcv/blob/v1.7.2/mmcv/ops/csrc/pytorch/cuda/ms_deform_attn_cuda.cu#L237-L268)，按实际层数解释连续数组。四层模型参数保持原样。[单元测试](test_attention.py) 对照原生 CPU 和独立标量双线性采样。GPU 使用原生 CUDA 算子。
- 在优云工作目录执行下列命令，每次复测使用未占用的输出名。公共入口和传感器包由上层项目准备。

```bash
bash uniad/setup.sh
bash uniad/checks.sh
bash uniad/cpu_probe.sh 70 uniad/cpu_repeat70.json
```

开卡后先对同一窗口做真实 GPU 复测。比较每步的平均、最大与末点位置差，检查遮挡和时序，再决定是否进入后续步骤。

```bash
P=$(cat uniad/python.txt)
CUDA_VISIBLE_DEVICES=0 "$P" -B policy.py uniad 70 uniad/gpu70.json --device cuda
"$P" -B uniad/paired_check.py uniad/cpu_repeat70.json uniad/gpu70.json
```

**免责声明**　三路后摄缺失、训练域变化及公开代码接口适配会影响规划。CPU 数值与 CUDA 一致性需要真机复测。实拍帧输入的候选轨迹只用于离线诊断。
