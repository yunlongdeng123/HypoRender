# 场景 065 · a17 跟踪、规划与闭环接触

[同步回放与诊断](../../../../deliverables/research/scene065_cut_20261219/gpu_live.html) · [六组回执](gpu_results.json) · [固定观测评分](../scores_gpu.json)

```mermaid
flowchart LR
  W[仿真世界状态] --> R[35K 三前视]
  R --> C[按组清理路面与正前 ReCam]
  C --> S[SparseDrive 2 Hz]
  S --> T[规划跟踪与动力学 10 Hz]
  T --> W
  W --> M[接触与跟踪事后评价]
  S --> M
  A[固定 UniAD 历史] --> B[四模型离线复验]
  B --> M
```

## 结果与因果范围

- 固定历史为原 UniAD 加塞回合，raw000–095 每五帧一次。SparseDrive-S 匹配 20/20，UniAD 匹配 13/20，VAD-Base 匹配 8/20。ST-P3 以三个连续观测为窗，18 个窗口内覆盖目标车身 156/762 格。逐模型检查见 [UniAD](../reargpu/README.md) 和 [VAD、ST-P3](../twogpu/README.md)。
- [同状态单步实验](fork.json)保留 raw000–070 的输入历史、实例库、地图缓存、规划队列及随机状态。普通正前 ReCam、九帧 Qwen 引导 ReCam、清路面三组只换当前正前，原生组还换了右前。每组交替取 6 次。3 秒位移按每次 plan 最后一点的第二坐标求均值。Qwen 相对普通 ReCam，定位误差减小 8.85 厘米，规划前移增加 3.74 米。
- [闭环控制](../live/README.md)每次按新位姿渲染，GPU 使用原生算子。两组原生、一对共享历史的清路面与正前 ReCam、两组零转角，共 378 个世界状态、76 次推理。每次从 raw010 起应用控制。正前 ReCam 以当前及过去 16 张清路面图为输入，12 步，hold121，只在 raw020–050 间的七个决策点替换当前正前帧。共享传感器直到 raw020，分叉前四次模型输出一致。两组首次接触在 raw053、054。首次尝试因子进程继承不兼容的库路径中断，正式分叉使用隔离后的 sd2 输出。
- [视角检查](visibility.json)先核对标定与策略输入，按原生像素归属选共视决策。raw050 在左前、正前同时看到近距离截断的 a17。用车框表面近似共视点，正前 ReCam 令平均颜色差由 10.28 升至 12.27。保护车辆的背景校正把 14 对背景视图的加权平均误差从 14.54 降至 11.12。
- [控制重放](control_audit.json)逐步复现每个闭环，再比较转角清零、改变制动起点。车辆加速度变化率限幅 6 m/s³。单独的立即制动实验取消该限幅。对原生 L1 来说，raw050 才以 −6 m/s² 制动仍会碰到 a17。
- [420 次制动扫描](braking.json)固定两种转向记录，改变纵向制动。原记录结束后沿用最后的转角及加速度目标。截至 raw115 未接触的 4 例均来自零转角组，[延长后](braking_tail.json)首次接触均为自车与 a0。
- [a0 跟驰](rear_response.json)及[双后车跟驰](rear_chain.json)保持这 4 组自车动作与 a17 轨迹。a0 从 raw050、a4 从 raw100 出现，初始速度使用各自第一次有效差分。按原路径弧长前进，超出已观测弧长时沿末端航向外推，最大 0.131 米。IDM 仅使用 5 帧前的车间距和速度。只让 a0 响应，首次接触转为 raw151–152 的 a0 与 a4。两车都响应则至 raw198 未接触。对全部三组都额外核对 a0、a4 与其他车辆的接触。

## 复核

优云实验目录为 `/root/autodl-tmp/_wsjob/scene065_cut_20261219/trackerlab`。仅有无卡实例时使用以下入口。保留已有结果，原有回执变更时应先核查差异。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=../uniad/venv/bin/python
"$P" -B gpu20/summary.py
"$P" -B gpu20/control_audit.py
"$P" -B gpu20/braking.py
"$P" -B gpu20/replay_tail.py
"$P" -B gpu20/rear_response.py
"$P" -B gpu20/rear_chain.py
```

`replay_tail.py` 重放四例并生成 `braking_tail.json`。控制与跟驰脚本按 Git 的 LF 行尾规范另在同一实验的 `trackerlab_lf/gpu20` 复验，原 `trackerlab/gpu20` 记录保留。两次的动作、状态、接触和所有分组数值一致。跨视角核验入口为 `gpu20/visibility.py`，依赖上级目录的 mvcheck。IDM 取自相邻实验的 `streetworld_iteration_20261212/wosac/idm.py`，依据回执摘要锁定。同步页面从 `gpu_view.js` 加载轻量轨迹。各视频从 `live/review` 按 `gpu_results.json` 中的文件名及 SHA-256 对应本机报告的 media 目录。

带卡复跑使用新输出目录。固定输入见 `pilot.sh`、`../reargpu/run.sh` 和 `../twogpu/run.sh`。GPU 单步分叉使用与 branches.sh 相同的 SparseDrive Python 路径及动态库路径运行 `gpu20/fork.py`。共享历史闭环入口为 `bash gpu20/branches.sh --prefix sd2 --start 20`。原生和零转角分别见 `../live/loop.sh` 与 `straight_queue.sh`。先前已跑过的输出路径应保持只读。

**免责声明**　固定轨迹实验、原生视觉闭环和物理层动作替换分别计分。单时刻 6 次重复只反映数值波动。模型使用三前视和缺失后摄的适配输入，控制器为本项目实现。闭环正前 ReCam 未串联逐帧 Qwen，背景校正没有送入模型。四条后车对照来自筛选，未重渲染或调用 SMART，不能据此推断一般事故概率或完整端到端避碰能力。
