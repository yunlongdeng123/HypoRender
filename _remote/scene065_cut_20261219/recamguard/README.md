# a17 加塞的 ReCam 参考与输出检查

**raw075 的真实决策输入**由正前视 raw059–075 共 17 个时刻生成。两路视频都来自清理后的 35K。保留原 ReCam 的 121 帧网格，首尾重复，取第 68 号位置（从 0 开始）。raw060–095 共 8 次决策的输入、顺序、权重、代码与输出摘要均已复核。

```mermaid
flowchart LR
  T[同一时刻与自车位姿] --> N[35K 及路面清理]
  N --> C[清理后的几何条件]
  N --> Q[逐帧 Qwen 与视角校正]
  Q --> K{单帧与时序检查}
  K -->|失败| Q
  K -->|合格| S[外观源视频]
  S --> R[ReCam]
  C --> R
  R --> A{灯组 车牌亮区 残影 时序}
  A -->|失败| X[隔离并保留失败记录]
  A -->|合格| V[离线复核最新时刻]
```

## 旧结果中的两个失败例子

原先的单帧配对试验以清理前 35K 为条件，改变外观源视频。四个时刻独立重复单帧，统一 121 帧网格、12 步、seed 0。下表的差异是 8 位 RGB 平均绝对差，按 35K 实例可见像素划分区域。

| 时刻 | 输入端 Qwen 与清理图在 a17 内的差异 | 输出端两组合成在 a17 内的差异 | 输出端在 a17 外的差异 |
|---|---:|---:|---:|
| raw045 | 6.994 | 7.058 | 0.407 |
| raw060 | 16.933 | 17.304 | 0.514 |
| raw075 | 3.680 | 4.104 | 0.524 |
| raw095 | 18.838 | 25.072 | 1.382 |

- raw060 车尾亮色车牌区在清理图中的亮度 P95 为 158.4，Qwen 合成后降到 83.0，进入 ReCam 后为 82.1。未使用 Qwen 的 ReCam 对照为 161.1。新检查在视频扩散前就会拦截这张 Qwen 图。
- raw095 清理图的车体内红色像素为 0。普通 ReCam 单帧对照新增三处红色区域，共 435 像素。后窗引导组和实际 17 帧历史决策图均为 0。
- raw075 实际决策图中，a17 两尾灯中心相对 35K 的偏移为灯间距的 2.62%。原生亮度低于 75、路面清理后至少增亮 30 且达到 75 的非目标区域共 5,885 像素，输出中降回 75 以下的数量为 0。该帧目标亮区、红灯组及旧暗区均未报警。
- raw045 和 raw060 在不同入口还存在同源单帧、只更换条件图的近似对照。a17 内差异分别为 0.705、0.569。本轮统一入口，分别测试清理图和 Qwen 外观源与两种条件图的四种组合。
- 已有 17 帧序列 raw044–060 的两种填充对照在 raw047 均触发时序检查。该检查比较两帧等尺寸车框中的修复增量。该组使用矩形框，正式检查改为实例可见区域。此前直接缩短至 17 帧网格的 6 个输出均触发整图相关性报警。

## 优云智算复核

从 `/root/autodl-tmp/_wsjob/scene065_cut_20261219` 执行。主进程使用 drivingeditor 的 OpenCV，工作器单独使用原 ReCam 环境。技术记录见 [历史输入与输出](archived.json) 和 [防错测试](regression.json)。

```bash
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
"$PY" -B recamguard/audit.py | cmp - recamguard/archived.json
"$PY" -B recamguard/tests.py | cmp - recamguard/regression.json
"$PY" -B recamguard/runner.py probe --name v1
```

CPU 排查覆盖 22 个错误接线样例，另测亮度脉冲、旧路面回退、黑图、车牌亮区丢失和新增尾灯。无卡阶段读取 `cutgate/<stage>/admitted/rawNNN/` 的回执及图像。缺少已批准的输入时预检返回 2。脚本还会检查实际 PE、图对、Qwen 记录、传感器和实例归属。已完成输入检查的时刻可用 `guard.py probe` 逐帧查看。

## 开卡后的顺序

同一名称下保留阶段结果。每一级的 Qwen 单独完成后再运行对应的 ReCam。已验收的结果按摘要复核恢复。更改代码、图像或配方后另起名称保留旧记录。

```bash
"$PY" -B recamguard/runner.py probe --name v1 --gpu
"$PY" -B recamguard/runner.py short --name v1 --gpu
"$PY" -B recamguard/runner.py smoke --name v1 --gpu
"$PY" -B recamguard/runner.py episode --name v1 --gpu
```

- probe 运行四个时刻、四种组合。候选固定为 Qwen 外观源配清理后 35K 条件。失败样本保留在独立路径，禁止自动替换为对照图。
- short 对 raw067–083 共 17 帧做双组时序检查。前 16 帧包含未来信息，只能离线评图。smoke 在新进程重新加载并重放 17 帧，逐帧比对输出。正式扩展前累计真实执行至少 600 秒。
- episode 每个时刻仅读取当前及最多 16 个过去时刻。raw010–098 共 89 张正前视候选，18 个决策时刻截至 raw095，接触展示帧 raw098 单列。若驾驶策略改变自车位姿，须在新状态重渲染并重新调用生成流程。


## GPU 四帧配对

[16 个输出](probe_gpu.json)以同一渲染和时间为条件。raw095 不经过 Qwen 的两种输入均新增灯组，Qwen 两种输入均保留了后窗截断。raw060 四种组合均增强了后窗的暗红区域。预定候选 Qwen 配清理图的原始成绩为 3 / 4，原始失败记录保留。

[颜色保护实验](probe_chroma.json)在 a17 归属内用输入图的局部红色色度上界限制额外的红色增量，保留视频模型的亮度细节。复查原有门限，并阻止原结构性失败通过。此路径只开启连续短片验证，不放行正式推理或驾驶输入。

```bash
"$PY" -Bu recamguard/chroma.py probe
CUTGATE_UNIQUE=1 bash cutgate/run.sh short --gpu 2
"$PY" -Bu recamguard/clip.py --gpu
"$PY" -Bu recamguard/prefix075.py --gpu
"$PY" -Bu trackwhy/matched075.py --gpu
"$PY" -Bu recamguard/gpu_audit.py
```

短片逐帧复核 raw067–083。单独测试 raw075 决策时再取原始 raw059–075，各组条件始终相同，外观源分别替换 0、1、9 张。只读第 68 位的结果。前 15 个决策和侧摄不随对照变化。

**免责声明**　颜色保护是针对四帧发现的故障做的开发集修复。没有对应的真实车辆灯光标签。短片前 16 帧带未来信息，仅用于回看。
