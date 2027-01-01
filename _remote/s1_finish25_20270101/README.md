# 场景 065 · 原训练方案 25K 对照

[查看结果](report.html) · [断点来源](lineage.json) · [原景指标](results.json) · [反事实编辑](pair.json)

```mermaid
flowchart LR
  I[改进静态初始化] --> R[原训练方案 20K]
  R --> T[21K 完整恢复到 25K]
  T --> A[597 张原景] --> E[14 辆车等权比较]
  T --> B[83 组车辆编辑] --> C[几何置信度与待修掩膜]
  C --> D[保留颜色或隐藏颜色] --> F[跨时刻参考评分]
```

本组保持原训练目标。第 0 步已重分配 120,441 个静态点，使用逐列曝光模型。611 步可见性短测从未并入本组。[新约束的独立实验](../s1_vis10_20270101/README.md) 从相同初始化训练至 10K。

## 训练和验证

实验目录为服务器 `/root/autodl-tmp/_wsjob/s1_geometry_20261231`，以下路径以该目录为基准。依赖已有传感器资料、运行环境及原场景的固定评测数据。使用 `/root/autodl-tmp/envs/drivingeditor/bin/python` 运行 GPU 入口和 LPIPS，其他分析使用相邻的 `hyporender-cpu/bin/python`。Shell 脚本设置环境变量和线程限制。

1. 核对 `fit1/20000`、`fit1/25000/rolling` 与 `review20`，保存所有原记录。原队列跑到 21,710，最后完整可恢复状态为 21,000。未落盘的 710 步与独立短测的 460 步分别记账，不增加正式步数。
2. 仅在具备上述依赖的独立新工作区运行 `bash launch.sh check`。GPU 上用 `bash launch.sh run "$boot" "$gpu"`，参数依次为本次启动 ID 与 GPU UUID。队列独立校验恢复的张量和数组、460 步短测及 18 张预览，再从 21K 正式继续。用 `bash after.sh "$boot" "$pid"` 等待该进程并导出编辑，第二个参数为运行中队列的进程号。已完成的目录保留原样。
3. 25K 断点在 `finish25/formal`，原景在 `F25`，编辑在 `finish25/edits`。切到无卡后运行 `bash cpu.sh`，依次验收渲染、配对数据、背景参考及评分摘要。已有结果可用相同环境下的 `accept.py --verify`、`lineage.py --verify`、`pair.py --verify`、`results.py --verify` 重验。
4. `python -IBu report.py` 根据 JSON 和人工结论生成离线报告。复现抽帧可将实验卷的 `finish25/cards` 作为报告旁的 `cards`，每个文件的 SHA-256 在 `results.json` 的 cards 字段。训练权重、输入、逐帧输出和几何数组均留在实验卷。

## 修复模型接口

`handoff.load_packet` 返回原始 RGB、目标贡献、静态贡献、总不透明度、深度以及掩膜。待修区域要求原目标贡献至少 0.50，移除车辆后静态贡献低于 0.80、缺少有效深度或估计深度落在旧车框内部。排除横移到达的车辆、其他动态对象、近处遮挡及一格保护带。

在相同掩膜上用 `condition(packet, 'keep')` 保留原色或用 `condition(packet, 'hole')` 将待修颜色置零并显式传递无效掩膜。原高斯和几何状态保持不变，`composite` 仅写回掩膜内。几何置信度是连续输入，未经概率校准。未编辑区域、遮挡与碰撞由原三维状态决定。

**免责声明**　编辑颜色误差使用车身核心区域内可核对的跨时刻背景，按射线加权。局部颜色估计用于检验输入敏感性，生成式修复效果与闭环表现需在下游单独验证。
