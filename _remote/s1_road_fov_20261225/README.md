# Scene 065 三目监督追溯与物理视场 5K 对照

[训练及评测](index.html) · [历史设计与加载器分叉](architecture.html) · [逐图与共视记录](records/pair.json) · [单独删除 a3 的诊断](records/deletion.json)

```text
三目 160 个训练时刻 → 原联合 RGB、身份和深度监督 ───────────────┐
两侧实拍与框、语义、激光 → 可信路面掩码 → 新增静态 RGB 梯度 ──┤
                                                             ↓
三目 39 个留出时刻 → 画质与跨相机评测 ← 物理视场高斯 5K ← 同一采样日程
                          ↓
             同点颜色回查、分区误差、a3 删除诊断
```

右前平均提高 0.52 dB，后半段 19 帧均改善。三目画质和静态残差改善，左前 LPIPS 略升，车身残差配对区间跨零。保留候选，继续用物理视场原版作对照。

## 环境与复核

在优云 `/root/HypoRender/_remote/s1_road_fov_20261225` 工作，实验根为 `/root/autodl-tmp/_wsjob/s1_road_fov_20261225`。父版本为 `51633a2cdc430232ad513949c53c45d0e4595adc`。使用 drivingeditor 的训练 Python 和 hyporender-cpu 的分析 Python。原始点云、渲染、断点及恢复状态留在优云。云端保存两份正式里程碑及恢复元数据，共 27 项，位置、字节数与校验值见 [训练回执](records/trial.json)。

1. 本机从 WorldSim 工作区根执行 `python deliverables/research/s1_road_fov_20261225/trace_history.py` 可核历史源码。远端运行 `policy.py`、`gap.py`、`texture.py` 复核规则和基线。12 月 4 日与 6 日的筛选重放采用相同标定和训练划分，仅比较规则。正前使用侧摄逻辑一行是反事实。
2. 已有输入掩码取自相邻目录 s1_side_audit_20261225 的 road_probe.py。320 份仅训练帧的掩码逐文件绑定，模型摘要与 12 月 10 日合同见 [构建记录](records/build.json)。新实验须使用独立路径，禁止覆盖当前现场。无卡下 `CUDA_VISIBLE_DEVICES='' python -B isolate.py road` 构建，再运行 `preflight.py`。正式运行前核对分支、启动标识、显卡、进程、挂载和空间。
3. GPU 入口为 `bash start.sh`。stage_space.py 在每阶段完成后只合并字节一致的固定输入缓存。worker.py 将 2K 短测、600→611 重放、跨阶段入口、18 张验证图和独立 5K 训练分账。训练完成后重新加载并渲染 117 张图。release.py 检查完整性和资源占用。实例控制由本地 CompShare 执行。
4. 关卡后在无卡环境执行 finish.py、score_pair.py、history_pair.py、five_pair.py、gap.py --full、texture.py --full、figures.py --full、vegetation.py、delete_probe.py、consolidate.py 和 report.py。finish.py 的单组摘要以旧 S1 作对照，最终研究结论使用 score_pair.py 计算的物理 FOV 对照。绘图和表格可用轻量记录独立重建。
5. 远端 `figures/` 的六张对照图和 `diagnostic/sample.png` 分别对应本机 `figures/` 与 `figures/audit.png`。文件放在 D 盘，报告目录通过目录连接访问。Git 只收录代码、摘要与不含图像的页面。

## 工程核验

无卡首轮汇总在复算参考配准时发现 14 个数值有极小的浮点差，最大 8.44×10⁻¹⁵ px。仅对参考偏移值采用 10⁻¹² px 绝对容差，成功与失败判定、共视点和外观数值继续严格相同。历史回查的明细字段改名为 frame_records，消除了与计数字段的冲突。输入 PLY、静态保留索引及八组非坐标初值逐字节相同。两组坐标相对共同参考的最大差之和为 7.11×10⁻¹⁵ 模型单位。修正后只在无卡重算分析，训练与渲染未重跑。命令出口与文件校验记录分别保留。

**免责声明**　S1 三目 5K 指标取留出时刻，OmniRe 在这些时刻参与拟合。单场景结果不能代表跨场景泛化。局部配准只测图像偏移，删除 a3 还会改变阴影与遮挡。
