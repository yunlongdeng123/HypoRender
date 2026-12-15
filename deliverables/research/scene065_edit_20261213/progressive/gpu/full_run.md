# Scene 065 三目横移与闭环控制

[本机交互页](full.html) · [22 项需求](../../../scene065_closed_loop_matrix_20261214/index.html) · [队列快照](checks/tri_full_status.json) · [固定参考 8 步对照](qwen_turbo_ab/index.html)

```mermaid
flowchart LR
    W[原始时钟与世界状态] --> C[同一车辆名单与三目曝光位姿]
    C --> N[S1 35K 三目原生渲染]
    N --> V[按延迟投递三目 RGB]
    V --> A[视觉策略与执行器]
    A --> W
    N --> Q[偏移时固定参考 Qwen 8 步]
    I[原位当帧实拍] --> S[按当前机位选外观源]
    Q --> S
    S --> R[每摄独立双窗 ReCam]
    N -->|几何条件| R
    R --> T[离线同步检查与回放]
```

## 三目交付口径

一组覆盖 raw000–198、10 Hz，共 597 张。共享世界状态与物理时钟，每摄保留实际曝光、标定与时间偏移。分开核对原生图、源图、两窗采样、独立视频解码、时间错位、跨视角重叠和下游读回。原版与校正版分别保留。人工画质评价独立记录。

| 组别 | 干预 | 外观与采样 |
| --- | --- | --- |
| right10 | raw020 从原轨开始，raw058 右移 1 米，raw096 回正 | 75 个偏移时刻 × 3 摄生成新静态层，其余 124 个时刻按同一曝光取实拍 |
| right025 | 同时钟，峰值 0.25 米 | 同一采样合同，另保留原 35K 双输入对照 |
| fixed10 | 随原车姿态全程右移 1 米 | 原生轨迹对照，单列 |

固定参考始终来自同一相机，8 步、seed 42。静态层按可见贡献重组合成，非静态归属与零权重像素保留原值。送入 ReCam 的两路图位姿已对齐，辅助位移为 0。原生条件独立保留。raw000–120 与 raw078–198 各 121 帧，每路 50 步、seed 0，原版在 raw099 起取第二窗，核验 43 帧重叠区。每个相机均自行生成双窗，包括回正后的尾段。

[横移 1 米的原生回执](checks/full_rig_right10.json) · [固定 1 米](checks/full_rig_fixed10.json) · [0.25 米](checks/full_rig_right025.json) · [原始 35K 层与左前视对照](checks/tri_full_appearance_right025_native.json)

## 复验与恢复

执行目录为 AutoDL 的 `/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric/progressive`。代码在仓库 `_remote/scene065_edit_20261213/progressive`。现场 `full_<case>_01` 记录物理计划、三目原生摘要、Qwen 批次、原始窗口、视频、核验与读回。按时刻和相机的源图与条件摘要写入 `tri/<camera>/<start>/pair.json`。采样门槛按同一 GPU、代码和依赖绑定。工程时间与正式推理分账。Qwen 使用同步推理耗时，ReCam 使用 CUDA 事件耗时。

- 通过 `full_audit.py right10 --native-only` 复验原生时钟、相机变换和逐帧回执。执行环境为 drivingeditor Python，CPU 复查隐藏 CUDA。
- 在原现场用 `full_turbo.py verify four`、`full_turbo_smoke.py verify replay`、`full_turbo.py verify clip`、`full_turbo.py verify full` 依次校验已生成阶段。另一组追加 `--case right025`。三目固定参考首批与冷重放的有效生成时间须达到 600 秒。原始三路预测与重合成源图须完全一致。
- 已排队作业以 `logs/full_series02/status.json` 为准，最初 12 项 CPU 预检来自 `logs/full_series01/steps.json`。新队列验证每份脚本、日志、原生图和条件回执摘要。GPU 单卡互斥，免去上一组 CPU 验收占用 GPU 的等待。恢复时先核验进程、启动标识和 GPU 身份，保留旧日志，使用新任务名，勿并行重启同一作业。ReCam 入口为其原环境中的 `python -Bu full_queue.py <新任务名> right10 right025`。
- 每组从 12 步起做双输入保存与冷重放，核验 121 帧逐像素一致，另测第二窗入口，合计 CUDA 事件至少 600 秒后进行正式推理。遇到中断时保留原尝试，重放未完成的窗口。正式结果完成后运行 `full_audit.py right10` 复核已选结果，`full_audit.Observations(case, version)` 提供离线读回。告警组只能显式指定 `review_only=True`。
- 本机按 `python -Bu full_progress.py --job full_series02` 刷新。可用 `--watch` 追踪到队列结束，`--offline` 按本机回执重建数据。用 `full_browser.py` 验证播放、同步滑块、屏幕宽度与需求筛选。仅取回必要的回放与小型 JSON，媒体放在 D 盘。

## 闭环验收

[状态与标定](checks/tri_full_state.json) · [仅改变传感器或世界状态](checks/tri_full_counter.json) · [车距和未来输入隔离](checks/tri_full_controls.json) · [a3 并线与放弃](checks/tri_full_merge_render.json) · [后车、行人与联合重放](checks/full_rig_physics.json)

先调用 `full_state.Scene.request(raw)`，对参与者提交明确的位姿或删除请求，再由 `Scene.compile(request)` 一次性生成不可分割的世界状态。原始曝光和世界名单由同一状态绑定。标准分支使用 `full_state_cases.Plans().commit(key,raw)`，R15 使用 `full_actors_merge.Merge().commit(branch,raw)`。在 `full_state02` 下运行原生 CPU 对照的先后顺序为 `full_state_cpu.py probe`、`full_state_cpu.py audit`、`full_state_render.py`、`full_state_grid.py`。对所有控制分支只复用同一原始时刻、位姿、标定、删除名单和实例变换完全一致的原生查询。每个独立查询保存五层摘要。

R11 在 `full_vision01` 单独复验。策略进程只读取延迟三目 RGB。实例归属与真值距离只用于评分。各运行目录保留原始结果，重放使用同层新目录，依赖原 `full_state02` 和远端 SSD 权重。运行前关闭 CUDA，限制 BLAS 为单线程，按空闲核设置两核亲和性。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
run_cpu() { taskset -c 90,91 nice -n 15 /root/autodl-tmp/envs/drivingeditor/bin/python -Bu "$@"; }
for arm in brake base; do run_cpu full_vision_loop.py --branch "$arm"; done
run_cpu full_vision_assess.py 17
run_cpu full_vision_assess.py 199 --paired
run_cpu full_vision_verify.py
for arm in brake base; do
  for delay in 0 3 6; do run_cpu full_vision_trial.py buffer "$arm" "$delay"; done
done
run_cpu full_vision_report.py
run_cpu full_vision_guard_report.py
run_cpu full_vision_fault.py
run_cpu full_vision_fallback.py
```

[首版策略](checks/tri_full_vision.json) · [改进策略](checks/tri_full_vision_guard.json) · [失图与恢复](checks/tri_full_vision_cold.json)

免责声明　横移缺少目标机位实拍真值，1 米偏移不代表完整换道。静态层修复不直接重建 a10 车体。ReCam 使用未来图像，不能用于因果闭环评分。视觉跟车为这个场景的诊断策略，改进版同时调整近车选择和制动余量，首版接触后轨迹只作诊断。物理指标和三目原生复验不替代每个场景的 ReCam 生成与画质验收。
