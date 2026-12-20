# Scene-065 · SparseDrive-S Stage 2

```mermaid
flowchart LR
    A[三前视 RGB、相机标定<br/>同一段自车历史] --> B[StreetWorld 图像与位姿预处理]
    Z[后三摄黑图] --> B
    B --> C[SparseDrive-S<br/>图像骨干与时序实例库]
    C --> D[三维框、置信度、实例 ID]
    C --> E[预测与规划头<br/>6 个半秒规划点]
    D --> F[统一到右、前、上坐标]
    E --> F
    F --> G[固定回放评估]
    T[a17 真值位置] --> G
```

采用 [StreetWorld 的 SparseDrive 启动配置](https://github.com/zju3dv/StreetWorld/blob/73846ed44eadf3767f59d4fd08a7e6ef86f91d0b/documentation/en/launchers/sparsedrive.md)、[输入解析器](https://github.com/lllcccfff/policy-launcher/blob/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95/sparsedrive/dataparser.py) 和 [SparseDrive 官方 Stage 2 小模型](https://github.com/swc-17/SparseDrive/blob/ec0225d4b7a2dd7e6ce10179a2b7660dcb74b2f1/projects/configs/sparsedrive_small_stage2.py)。[官方发布权重](https://github.com/swc-17/SparseDrive/releases/tag/v1.0)含 4 组实际训练锚点。严格加载全部 1324 项状态，检查有限性。

## 开卡前结果

CPU 端到端前向在 `actual` 的 raw000–095 共 20 步完成。按三维中心距离找出离 a17 最近的类别 0 检测框，每步均为 ID 7。中心误差均值 0.499 米，最大值 1.179 米。raw070、075、095 的分数依次为 0.724、0.732、0.670。各模型置信度未作统一标定。原始模型解码输出前 300 个候选，评估保留其原始排序与 ID。位置真值仅供后验匹配。

另一次独立冷启动复现了前 15 步的全部输出，包括每步 300 个框与 6 个规划点。只在 raw075 替换正前视后，a17 仍匹配 ID 7。

| raw075 | 检测分数 | 中心误差 | 前半秒规划纵向相对位移 |
|---|---:|---:|---:|
| 原始策略输入 | 0.7321 | 0.898 米 | 1.504 米 |
| 正前视九帧方案 | 0.7370 | 0.811 米 | 1.669 米 |

前半秒纵向相对位移增加 0.164 米。原始回放 20 步耗时 879.9 秒，九帧方案另行回放 16 步耗时 464.9 秒，均使用共享无卡实例的单线程 CPU。耗时包含输入、前向与写出。

CPU 模型保持检测、地图、实例库、运动预测和规划权重。图像骨干按相机逐路求值，PyTorch 双线性采样与缩放点积注意力替代两处 GPU 专用内核。独立双精度公式交叉检查最大绝对误差依次为 8.05×10⁻⁷ 和 2.28×10⁻⁷。GPU 入口保留官方可变形聚合扩展及 FlashAttention 2.5.8。无卡环境已重新构建扩展并完成原生导入、权重严格加载和有限性检查。

## 复现

工作目录为优云上的 `scene065_cut_20261219/trackerlab/sparsedrive`。复用相邻 `../../uniad/venv` 环境、`../../uniad/rear.json` 和 `../inputs.json`。模型、源仓库、编译链和全量输出仅在远端保存。新建环境需先在实例上运行准备脚本，当前实例已备妥。

```bash
../../uniad/venv/bin/python prepare.py --gpu-deps
bash compile.sh
bash run.sh check actual
bash run.sh cpu actual
bash run.sh cpu nine
../../uniad/venv/bin/python validate.py --nine
```

仅在 GPU 可用并另行安排后执行以下命令。每组从空实例库开始，固定历史逐步推进。

```bash
bash run.sh gpu actual --steps 2
bash run.sh gpu actual
bash run.sh gpu nine
```

`actual` 使用原始策略实际收到的图像。对照 `nine` 沿用完全相同的前 15 步，仅更换 raw075 的指定视图并在该步结束。输入按相机读取 BGR 摘要，每帧验证三前视缩放至 1600×900 后的联合摘要，再交给官方解析器。后摄像头为黑图。直行指令、加速度和方向盘初值按既有回放接口设置为 2、0 和 0，模型使用记录的速度及偏航角速度。

## 坐标与回执

- `cpu_actual.json` 和 `gpu_actual.json` 中的 `steps[].tracks` 包含 `box, score, id, label`。前三维为重心。顺序为右、前、上、长、宽、高、偏航角、向右速度、向前速度、原生垂直速度。偏航角用弧度表示，从右轴朝前轴逆时针为正。最后的垂直速度保留原生值。
- `steps[].plan` 为 [StreetWorld 规划点换算](https://github.com/lllcccfff/policy-launcher/blob/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95/common/trajectory.py) 后的右、前坐标。参照 [训练标签生成](https://github.com/swc-17/SparseDrive/blob/ec0225d4b7a2dd7e6ce10179a2b7660dcb74b2f1/tools/data_converter/nuscenes_converter.py)，计算相对位移需减去 `lidar_to_common[:2,3]`，即约 [0, 0.943713] 米。检测框中心需保留此平移。
- `cpu_receipt.json` 汇总 CPU 内核和逐步核对，`native_import.json` 记录 GPU 原生扩展无卡加载。`actual_cpu.patch` 根据首轮之后的改动逆向还原初版 CPU 封装。后续增加 GPU 分支及源码摘要核验，CPU 公式未变。初版封装摘要为事后还原值。
- 逐帧多点投影误差最大 0.000333 像素，仅验证两个坐标系统的实现一致性。

**免责声明**　本轮采用固定历史，模型未控制自车，不能确定会否碰撞。CPU 前向与 GPU 原生前向的数值一致性尚未实测。最近中心匹配只用于 a17 单目标诊断，未做多目标身份真值评测。
