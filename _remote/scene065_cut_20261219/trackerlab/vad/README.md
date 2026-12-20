# scene-065 L1 · StreetWorld VAD-Base

[StreetWorld](https://zju3dv.github.io/StreetWorld/#leaderboard) 的 [VAD 策略实现](https://github.com/lllcccfff/policy-launcher/tree/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95/vad) 使用 [hustvl/VAD 的 VAD-Base](https://github.com/hustvl/VAD/blob/1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8/README.md) 与 [第 12 轮检查点](https://drive.google.com/file/d/1FLX-4LVm4z-RskghFbxGuYlcYOQmV5bS/view)。本实验用固定的 UniAD 自车历史比较可见性和规划。VAD 输出逐帧检测和轨迹，跨帧关联需单独评价。

```mermaid
flowchart LR
  A[固定三前视与标定] --> B[三路黑色后视占位]
  B --> C[StreetWorld 输入适配]
  D[自车状态和直行指令] --> C
  C --> E[ResNet50 与 FPN]
  E --> F[时序 BEV]
  F --> G[检测框与置信度]
  F --> H[直行规划六点]
```

## 复现

在优云现场 `scene065_cut_20261219/trackerlab/vad` 使用既有的 `../../uniad/venv`、`../../uniad/rear.json` 和 `../inputs.json`。源码和检查点仅留在优云，`prepare.sh` 按 SHA-256 验证。运行各命令前应单独确认服务端有足够的剩余内存。

| 命令 | 输出 |
| --- | --- |
| `bash prepare.sh` | 验证两份源码包和官方 VAD-Base 权重 |
| `bash run.sh cpu` | `input_check.json` 记录逐帧输入，`cpu_check.json` 记录全参数严格加载、有限值、合成解码自检 |
| `bash run.sh cpu-probe actual` | `out/cpu-probe_actual.json` 为 raw045、060、075、095 分别重置历史的独立前向 |
| `bash run.sh cpu-replay actual` | `out/cpu-replay_actual.json` 为 2 Hz 固定序列，从 raw000 至 raw095 |
| `bash run.sh gpu actual` | 已有 GPU 时按未分块的 VADNative 运行，写入 `out/actual.json` |

连续回放可替换为 `native`、`clean`、`nine`。`nine` 仅到 raw075。各组单独启动进程，保留完整前缀。先对照 `steps[i].bgr` 与 `inputs.json` 中的合并 BGR 摘要，再核对各组同一时刻的标定和自车状态。前三路依次为正前、右前、左前。输入先统一为 1600×900，再由 StreetWorld 缩放到 1280×720。权重元数据和 StreetWorld 均使用 BGR 减均值、标准差为 1，仓库配置的 RGB 归一化仅记入差异清单。

`steps[i].tracks` 来自原生 CustomNMSFreeCoder 解码后的每帧候选，按置信度最多保留 100 条，`id=null`。坐标以虚拟 LiDAR 为原点，x 向右、y 向前，单位米，z 为框底面高度。类别 0 表示轿车。直行分支的六个增量累加为 `plan`，坐标同检测框，间隔 0.5 秒。匹配 a17 的评价信息在模型执行后单独使用。

CPU 前向只在独立相机批次和注意力查询维度分块。分块保留全部像素、所有特征图和 BEV 分辨率。两个设备分别输出，CPU 中间状态为 `*.partial.json`，必须读取 `complete` 确认是否覆盖预定帧。

## CPU 实测

真实模型在 raw045、060、075、095 各独立推理一次，每次得到 100 个解码候选和六个规划点。四次合计 970.334 秒，中位数 244.484 秒，进程峰值 RSS 为 1.73 GiB。计时包含读取和准备输入、前向、检测解码与规划输出，模型首次装载另计。按此估算，20 步约需 81 分钟，实际开销会随主机负载和历史更新而变。连续实验保留入口，未自动执行。

`python3 summarize.py` 复核四帧结果并生成 [轻量回执](cpu_probe.json)，完整检测框留在优云。候选车辆归属由父目录的 `benchmark.py` 在前向结束后独立判定。

免责声明　固定历史下的逐帧检测不能直接说明身份保持、闭环自车动作或碰撞结果。后视占位保留了当前评测接口的限制，CPU 自检不代表实际 GPU 前向通过。
