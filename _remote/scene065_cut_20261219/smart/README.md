# scene-065 周车控制接口

```mermaid
flowchart LR
  W[最近 11 帧已提交世界状态] --> N[SMART 预测 0.5 秒]
  M[场景地图与周车日志历史] --> N
  N --> A[a3 原生采样]
  N --> B[a17 前 128 个动作]
  G[左切目标与自车间距] --> R[候选重排]
  B --> R
  A --> C[主仿真逐帧提交]
  R -->|L3| C
  F[a17 指定轨迹] -->|L2| C
  C --> W
```

优云智算运行目录为 `/root/autodl-tmp/_wsjob/scene065_cut_20261219/smart`。启动 `bash launch.sh` 后，标准输入、输出各一行 JSON 对应一次决策。使用相邻的 `simagent_20261218` 工作目录与现有 CPU 环境，权重为 `weights/bosch_nuplan/epoch=07_1180.ckpt`。

- 请求包含 `level`、`seed` 和 `history`。只读末尾连续 11 帧，每帧含 `raw` 和 `actors`。三个必填对象 `ego`、`a3`、`a17` 分别传入三元组 `[x,y,yaw]`。坐标为绝对地图系车框中心，单位米与弧度。其余对象沿用当前时刻及过去的日志。
- 从 raw010 起每 5 帧调用一次。响应 `steps` 含 5 帧 10 Hz 候选轨迹，L2 只返回 a3，L3 同时返回 a3 与 a17。仿真端负责裁切末段、碰撞判断及提交实际运动。启动后复用模型及静态地图缓存，每个决策依据传入的当前分支历史和固定种子重新计算。
- `decisions` 含被选动作、原生采样、候选数、排序位置和分布摘要。新出现的车辆或行人若在前 1 帧和前 5 帧均缺少运动参考，则暂不进模型，记录于 `unanchored`，物理层仍保留该对象。
- a3 沿用 SMART 原生前 5 个动作采样。a17 的 L3 外部意图为向左并入自车所在 182 号车道。取 SMART 前 128 个动作，根据与同一步预测车框的重叠、车道偏移、朝向、运动连续性和模型概率排序。仍在右侧且 1.5 秒外推后净距小于 2 米时，目标切回右侧 186 号车道。所有候选均重叠时退回模型原生采样。主仿真保留实际碰撞结果。

## 复核

```bash
J=/root/autodl-tmp/_wsjob/scene065_cut_20261219/smart
bash "$J/launch.sh" --check > "$J/check_replay.json"
source /root/autodl-tmp/_wsjob/simagent_20261218/youyun_cpu/boot.sh
export TMPDIR="$J/tmp" MPLCONFIGDIR="$J/tmp/mpl" XDG_CACHE_HOME="$J/tmp/cache" HOME="$J/tmp"
python -Bu "$J/response.py" > "$J/response_replay.json"
```

`check1.json` 记录 raw010、025、040、055 四次独立探针，另含从 raw010 开始的 20 帧分叉。检查同输入跨级 a3 完全一致、截去未来观测后输出不变、后续分支不会污染首次响应。比较时忽略耗时字段。

`response2.json` 对比匀速与 −3 m/s² 两种自车干预。每组共享初始历史和随机种子，记录分布差异、所选动作、位置差异和三车之间的逐帧车框相交。L2 的 a17 使用独立预设轨迹，沿日志纵向位置叠加 3.5 秒五次横移曲线。L3 的 a17 只给定意图。

**免责声明** 这些 CPU 受控测试不包含相机、渲染或 UniAD。车道与间距阈值为该场景的外部实验设定，SMART 权重来自 nuPlan。预测框筛选不保证实际无碰撞，逐帧车框相交检查未覆盖帧间接触。原生离散动作在 0.1 秒差分下存在较高瞬时加速度。
