# scene-065 · a17 加塞的图像修复与感知对照

[近距离感知诊断](../../../../deliverables/research/scene065_cut_20261219/architecture.html#qstudy)　[逐项记录](../../../../deliverables/research/scene065_cut_20261219/checks/qstudy.json)

```mermaid
flowchart LR
 A[固定世界状态与三目标定] --> B[35K 正前视]
 B --> C[原位路面清理]
 C --> D[PE + Qwen 8 步]
 R[按姿态对齐的 raw010 参考] --> D
 D --> E[车身门控与分层合成]
 C -->|条件及基线源图| F[ReCam]
 E -->|替换源图| F
 C --> H[固定历史的单次观测]
 E --> H
 F --> H
 S[相同左右前视] --> H
 H --> I[UniAD / VAD / SparseDrive]
 I --> J[身份、定位与规划差异]
 T[世界真值] --> J
```

## 比较规则

在同一轨迹上每次只替换一个决策时刻的正前视。模型以 2 Hz 累积原回合观测，分叉时保存模型状态和随机数状态。每次恢复后重放同一输入，再用原输入推进历史。所有分支的动作执行次数均为零。raw075 的完整历史为 raw000–070 共 15 次，短历史为 raw060、065、070。真值只在预测结束后参与评分。

| 输入 | 正前视 | 识别的变化 |
|---|---|---|
| native_front | 35K 原生 | 路面清理前的参考 |
| clean | 35K 清理 a17 原位残影 | 固定 Qwen 和视频扩散共用的几何底图 |
| qwen | 清理后 35K + PE 逐帧改写 + Qwen Image 2.1 Turbo 8 步 | 只合成 a17 可见区域 |
| actual | 原回合 ReCam | 源图和条件图都用清理后 35K |
| last | Qwen 引导 ReCam | 只替换当前源图 |
| four / nine / seventeen | 连续 4 / 9 / 17 帧引导 | 只替换窗口末尾对应帧数的源图 |

视频窗口由 10 Hz 的当前及过去 16 个时刻构成。ReCam 保持原来 121 个位置的填充协议，读取位置 68，12 步，种子 0。raw075 的单帧和九帧组分别读入 raw075、raw067–075 的 Qwen 结果。独立单帧重复的 raw060 旧结果触发额外红色区域检查，禁止代替因果窗口。只在已通过门控的共同输入上做成对比较。

## 重放与核验

优云智算现场位于 `/root/autodl-tmp/_wsjob/scene065_cut_20261219/trackerlab/qstudy`。运行时依赖同一工作区的分层渲染、固定参考、ReCam 和感知适配器，原图和权重保留在实例。代码版本按各清单和回执校验。CPU 预检不发起推理。

```bash
bash queue.sh preflight
```

本轮 CPU 用三次独立加载完成。以下示例使用新目录，避免覆盖旧记录。审计脚本读取已完成的 cpu1、cpu2、cpu3。

```bash
bash ../diag/run.sh cpu vad ../qstudy/paired short verify_short
bash ../diag/run.sh cpu sd ../qstudy/paired full verify_sd
bash ../diag/run.sh cpu vad ../qstudy/focus verify_full
../../uniad/venv/bin/python -B audit.py cpu
```

开卡后优先用 window 完成五个决策点和 raw075、080 全窗口对照。image 可独立跑 1、4、9 帧引导的子集，window 已包含该子集。两者不必重复运行。distance 单独执行净距 6 米和 12 米的各四个状态。参数末尾为新的运行名，脚本不提供实例开关机操作。

```bash
bash queue.sh --gpu window qwindow01
bash queue.sh --gpu distance qdistance01
```

- 完整窗口需补 raw059–066。新前缀经逐帧门控后，还要与旧 raw067–080 连续复核，检查 raw066 到 raw067 的连接。缺失帧会阻断这组实验。每次最多申请三轮 Qwen，未通过则留在当前阶段。
- 距离对照取 raw060、070、075、085 的实际新位姿重建，用该位姿自己的车辆归属、深度与参考投影。当前 35K 原生图同时承担几何条件与原始对照，单图重复输入读取位置 60。四个分支为原生、直接 Qwen、原生引导 ReCam 和 Qwen 引导 ReCam，两档共同通过的时刻才计入汇总。
- `runs/<label>/verified.json` 记录完整回放、匹配结果和候选覆盖。CPU 聚合回执为 `cpu_comparison.json`。本机保留六张必要抽帧，校验路径为 `media/qstudy/<arm>.png`，对应摘要在 `inputs.json`。本机从仓库根目录运行本目录的 `review.py` 核对回执及三种页面宽度。

**免责声明**　这是同一场景冻结轨迹的输入敏感性实验。三后摄以黑图补位。单帧重复只评价空间修复，距离组的带历史分支在当前时刻改变车辆位置。稀疏关键帧不能代替整段闭环、三目编辑验收或模型架构的普遍结论。
