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
    R --> H[同帧灯杆修复与重叠区校正]
    H --> T[离线同步检查与回放]
```

## 本轮选用结果

[三组最终回执](checks/tri_full_delivery.json) 绑定 9 路视频、1,791 张 ReCam 输出及其三维状态。每组均完成 199 次三目读回和 398 对相邻视角检查。下表首版指本轮 8 步链路生成的首版横移结果，跨视角按规则触发次数计数，同一时刻可能触发多项。

| 场景与入口 | 同步告警涉及的时刻数 | 跨视角告警项数 | 第二窗起点 | 离线读回 |
| --- | ---: | ---: | --- | --- |
| [R04 右移 1 米再回正](full.html?case=right10&raw=58) | 5 → 0 | 129 → 0 | 三摄 raw109 | [199 组](checks/tri_full_guard_joint_readback.json) |
| [R04 右移 0.25 米再回正](full.html?case=right025&raw=58) | 7 → 0 | 103 → 0 | 三摄 raw109 | [199 组](checks/tri_full_guard025_joint_readback.json) |
| [R16 删除 a7](full.html?case=a7_delete&raw=93) | 0 → 0 | 154 → 0 | 左右 raw099，正前 raw100 | [199 组](checks/tri_full_a7_overlap_readback.json) |

1 米组与右侧 a17 的扫掠间距下界为 0.274 米。两组均采用同一 35K 权重，摘要为 `1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33`。每组 225 次正式生成，加 3 次冷重放。Qwen 首批与重放的同步推理用时分别为 838.65 和 775.88 秒。五组 ReCam 真实预检分别为 702.2、701.3、699.9、700.1 和 754.4 秒，对应两档首版、两档右前修复和 a7 右前。每组均核对冷重放的 121 帧。场景与扩散模型训练更新为零。

| 横移 | 左前 raw058 杆轴误差 | 右前 raw048–064 参考构图锁定 | 墙沿最大额外跳动 | 屋顶最大额外跳动 | 回正后 raw145 的 a10 青色像素 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 米 | [11.71 → 0.08 px](checks/tri_full_guard_left.json) | [8 → 0 帧](checks/tri_full_guard_review.json) | 19 → 2 px | 17 → 2 px | 2.27% |
| 0.25 米 | [29.10 → 0.22 px](checks/tri_full_guard025_left.json) | [5 → 0 帧](checks/tri_full_guard025_review.json) | 24 → 2 px | 20 → 2 px | 2.33% |

位置以同帧目标 35K 为参照。墙沿、屋顶以相邻两帧的位移差扣除目标本身的运动，两个版本均有 16 对可测。原始 0.25 米旧链路在回正后仍把渲染作为源，a10 青色像素占 22.35%，未编辑版占 2.35%。新链路回正后使用同曝光实拍，Qwen 本轮只处理静态层。该例支持原位实拍作为外观源的选择。

右前构图错误在 8 步合成源中已经出现。两组分别有 35 和 32 帧需要修正。先按原生静态区的光流传递同机位细节，邻帧过远时迁移同曝光实拍相对原位 35K 的外观差异。两档的 75 个偏移时刻各自全部通过配准。新右前源独立重跑两个 121 帧窗口，保留同组左前和正前完整双窗。右前原 raw099 接点的运动检查均出现一帧偏差，三摄在 43 帧重叠区内按共同跳变误差选取同一 raw109 接点。采样时间、原生条件和世界状态均保持不变。

左前修复以同帧 35K 和 Qwen 锚定灯杆位置，保留当前 ReCam 杆身纹理。第一版杆后出现暗线。第二版排除旧边界后重建静态背景，1 米组只改动 raw045–059，0.25 米组只改动 raw046–059。动态物体与处理范围外的变化均为零。其后按三目标定限制重叠区校正，用同摄原生条件约束低频偏移和结构。两项校正的逐帧作用范围见 [1 米](checks/tri_full_guard_joint.json) 和 [0.25 米](checks/tri_full_guard025_joint.json)。

首版队列的 `review_only` 保留其历史含义。当前默认选择由上表独立审计、解码摘要和冷读回共同决定。中间版本折叠在对应场景中。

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

## 1 米峰值与时序复核

[左前 17 帧](checks/tri_full_right10_motion_clip_front_left.json) · [亮度对照](checks/tri_full_right10_exposure_front_left.json)

在同一组 35K 条件上用双向 DIS 光流估计帧间对应关系，只保留往返误差不超过 1 像素、远离实例边缘的静态像素。逐对统计运动补偿后 RGB 平均绝对差，按 8 位图报告。左前 raw048–064 的 16 对中位数为原生 1.71、Qwen 合成源 3.84。raw054–058 的灯杆中心相对目标偏移最大 0.97 像素。

1 米左前 raw049、050、051 的合成源全图 RGB 均值为 117.39、128.12、114.75。独立 CPU 试验只取同摄像头实拍的全图均值，计算每帧曝光差值与五帧中位数的偏差。用 17 帧的中位绝对偏差估算波动幅度，超过 4 倍波动幅度和 4 个灰阶才处理。静态像素使用同一标量，离受保护对象 3 到 8 像素逐渐增加修正比例。左前只有 raw050 触发，均值降至 115.22，峰值残差从 12.97 降至 7.85，中位数不变。正式采样保留原合成源，以便直接检查 ReCam 对该问题的影响。

在远端使用 CPU 执行 `full_clip_audit.py right10 front_left clip` 和 `full_exposure.py right10 front_left`。完成采样后用 `full_clip_audit.py right10 front_left release` 对照最终结果。另两路分别替换为 `front` 和 `front_right`，小幅对照使用 `right025`。

### 右前视的固定参考构图

[三目初筛](checks/tri_full_right10_geom_clip.json) · [特征和地标](checks/tri_full_right10_zoom_soft.json) · [同网格运动残差](checks/tri_full_right10_soft.json)

1 米右前视 raw048–055 的生成图更接近原参考裁剪的构图。raw055 与参考图有 394 个一致特征点，与同帧 35K 只有 6 个。先用原生图与合成源的低频颜色、双向边缘重合度初筛。遇到错位时以原生几何为底，仅在可信静态区域按相邻原生图光流传递外观差值。运动不确定处降低传递量，车辆周围保留保护带。两次扫描使用过去和未来各最多十帧。

在 `full_geom_soft.py right10 front_right clip` 的 17 帧试验中，8 帧触发修复，其余 9 帧的 RGB 不变。配准复核使用 `full_geometry_probe.py --candidate full_right10_01/geometry02/clip/front_right`。从 raw055 到 raw056，扣除 35K 目标本身的位移，墙体下沿和屋顶上缘额外跳动的绝对值由 23 和 31 像素降到 1 和 1 像素。8 帧中位相对尺度 0.99961，动态像素和保护带与条件图一致。第一轮直接按阈值决定是否传递，天空与路面出现明显分界，单列为 [早期对照](checks/tri_full_right10_zoom.json)。

使用 `full_geom_study.py watch full_series02` 跟随原始合成批次，分别复核两组 3 摄像头的 17 帧与 75 个偏移时刻。独立执行 `full_geom_check.py watch`，在 1 米组正式视频交付后比对相同 17 帧的构图与位移。两者均限 CPU、读取签署记录。平滑修复尚未写入原始推理输入。

### 全段的右前视对照

[75 个时刻初筛](checks/tri_full_right10_geom_full.json) · [同帧四图](checks/tri_full_right10_color_pilot.json) · [连续 17 帧](checks/tri_full_right10_color_clip.json) · [整段候选](checks/tri_full_right10_color_full.json)

1 米组中右前视 raw021–055 共 35 帧触发构图告警，左前和正前未触发。相邻原生图最多传递 10 帧，最初 25 帧缺少足够近的可信锚点。第二条链路在静态内部，把同摄实拍与原位 35K 的外观差值沿原位到目标的 35K 光流转移，按往返流误差、亮度一致性、实例边界距离和局部颜色差降低权重。距离可信邻帧越来越近时逐步切回邻帧传递。raw039 树冠仍有淡影。

75 个偏移时刻均可与 35K 配准。按同一静态掩膜的 74 对运动补偿残差，合成源最大值从 34.40 降至 7.19，中位数从 6.93 降至 3.50。重新组装的 199 时刻中只改 35 张右前源图，597 张几何条件和左前、正前源图保持一致。右前重新采样两个完整的 121 帧窗口。左前、正前直接绑定本轮同一个 1 米实验的正式双窗结果。两组的原版与校正版各自验收，分别保留。

远端 CPU 在 `full_geom_study.py` 写出全段诊断后按顺序对 `full_geom_donor.py` 和 `full_geom_color.py` 分别执行 `right10 pilot`、`right10 clip`、`right10 full`。然后用 ReCam 环境的 `full_guard_stream.py prepare` 准备原版与修复版配对输入，在 drivingeditor 环境执行 `full_guard_audit.py --preflight`。独立控制器 `full_guard_stream.py run` 等待 R16 后获取 GPU 锁，执行 12 步采样与冷重放、第二窗验证、双窗独立的 50 步正式采样和三路读回。状态见 `full_guard01/status.json`。

### 重放本轮选用版本

1. 原始 1 米右前双窗完成后，在 CPU 环境执行 `full_guard_summary.py`。0.25 米修复用 `full_quarter_guard.py`，按 `upstream`、`prepare`、`preflight`、`run` 顺序执行。第二、四步用 ReCam 环境，其余用 drivingeditor CPU 环境。最后一步传入 [1 米复核](checks/tri_full_guard_zoom.json) 的文件 SHA256。
2. 左前灯杆单独运行 `full_pole_eval.py` 和 `full_pole_clean_eval.py`，分别按 `four`、`clip`、`full` 验证。CPU 调用下列命令复核现有版本。已有回执绑定第二版灯杆摘要。首次在准备齐全的原始双窗上生成时，用 `all --pole full_pole02 --pole-sha256 d21dbcdb2fe566e95afdbf5779389825d8d0d49a4f0e05ae8c753c2f07b69733` 替换 `read`。
3. 三组输出均由 `full_delivery.py` 在独立进程中验证。轻量回执随 Git 发布，原始 PNG、视频和模型均由实验服务器保留。本机播放器使用 D 盘的解码核验副本。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -Bu full_overlap_joint.py full_guard01 read
python -Bu full_overlap_joint.py full_guard025_01 read
python -Bu full_a7_overlap.py read
python -Bu full_delivery.py
```

对两档依次用 `full_final_review.py right10 joint01`、`full_final_left.py right10 joint01` 复验右前构图和左前外观。0.25 米的场景参数为 `right025`。下游可读取 `full_overlap_joint.Observations("full_guard01")[58]`、`full_overlap_joint.Observations("full_guard025_01")[58]` 和 `full_a7_overlap.Observations()[93]`。

## 闭环验收

[全段五层核对](checks/tri_full_grid.json) 已核对 51 条分支，每条 199 个世界状态，合计 30,447 路相机请求、16,950 次独立渲染。变速四档从 raw108、三档原横移从 raw096、a9 恢复从 raw101、a3 位姿四档从 raw105 起，颜色、深度、归属、透明度和阴影摘要均与同环境原轨一致。逐项证据见 [需求矩阵](../../../scene065_closed_loop_matrix_20261214/index.html)。本机执行 `full_matrix.py` 同步 22 项实测，追加 `--check` 可只读回验。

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
run_cpu full_vision_margin.py pilot
run_cpu full_vision_margin_check.py remaining
run_cpu full_vision_margin_check.py report
run_cpu full_vision_midpoint.py run
```

[首版策略](checks/tri_full_vision.json) · [改进策略](checks/tri_full_vision_guard.json) · [失图与恢复](checks/tri_full_vision_cold.json)

停车余量 3.60 米、[3.50 米](checks/tri_full_vision_margin.json) 和 [3.55 米](checks/tri_full_vision_midpoint.json) 均使用三档延迟、原轨和制动两种轨迹。三个固定余量分别有 5、5、6 组达到 2 米。3.55 米组共完成 1,194 个三目状态、1,176 个可用三目输入和 1,128 次实际执行。三次连续失图后指令归零，恢复三步与正常输入对照一致。

## R16 · a7 删除

[三路输入](checks/tri_full_a7_inputs.json) · [右前双窗计划](checks/tri_full_a7_binding.json)

首版有 80 个时刻出现跨视角告警。经 4 帧、17 帧试验后，用 `full_a7_overlap.py all` 校正三摄重叠区，保持 597 张图中心 424 列与其余非重叠区域逐像素不变。正前与左前平均重叠误差从 11.48 降到 9.64，正前与右前从 21.14 降到 13.79。参见 [首版](checks/tri_full_a7_audit.json) 和 [校正后](checks/tri_full_a7_overlap.json)。

左前两窗的源和条件与删后 35K 逐像素相同，沿用已有完整 ReCam。正前复核旧整图 199 帧，使用原始的 raw100 接窗。右前 106 帧来自 5 个同摄静态层锚点和既有正前道路参考，余下 93 帧取删后原生，源与条件相同。左前、右前从 raw099 取第二窗。预检与正式检查分开记录，三路均按实际 raw 和曝光时间核对。

在 drivingeditor 环境先执行 `full_a7_inputs.py prepare` 与 `full_a7_inputs.py verify`。切到 ReCam 环境依次执行 `full_a7_run.py prepare`、`full_a7_run.py bind`。后者以 CPU 运行 `full_a7_audit.py --preflight`。已登记的独立控制器 `full_a7_run.py run full_series02` 等待两个横移组结束，使用相同 GPU 锁及独立的 600 秒真实试跑、保存、冷恢复和第二窗验证。正式窗口各 50 步、seed 0。随后对 597 张图执行 `full_a7_audit.py`，逐路解码回放并验证读回。进度在 `full_a7_windows01/status.json`。

免责声明　3.55 米由同场景调参得到，最窄裕量为 2.99 毫米。失图验证针对指令与恢复。右前视修复仍存在近车拖影和显露区画质问题。光流以原生图估计，新增纹理和对应误差均会改变残差。曝光试验使用相邻帧和整段统计，仅供离线诊断。横移缺少目标机位实拍真值，1 米偏移不代表完整换道。静态层修复不直接重建 a10 车体。ReCam 使用未来图像，不能用于因果闭环评分。视觉跟车为这个场景的诊断策略，改进版同时调整近车选择和制动余量，首版接触后轨迹只作诊断。物理指标和三目原生复验不替代每个场景的 ReCam 生成与画质验收。
