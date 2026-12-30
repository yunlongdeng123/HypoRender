# 场景 065 全量编辑底座

**本版已暂停，实例质量检查未通过。** 只读回顾见[逐车复核](../s1_mask_roster_20261230/README.md)和[准入协议](../../docs/v91/INSTANCE_QUALITY.md)。当前无 25K 结果，最后日志 22,199 步，最新完整恢复点 22,000 步。以下为历史实验设计。

正式协议从第 1 步使用全部 199 个时刻的 597 个视图，留出数为 0。主评测是物理相机原色重建。旧 480 和旧 117 只用于同图分组复查。早期 10K 选型记录中的 U25 计划已由本协议取代，旧划分的 B6 在 15K 暂停，保留状态。

```text
三目实拍与激光雷达 → 时间与轨迹对齐 → 正前实例及动态区域修补
                                             ↓
既有初始几何及道路先验 → 199 时刻监督缓存 → B6 从头训练
                                             ↓
  逐车与全图指标 ← 同坐标原色渲染 ← 10K 断点与历史评测
  归属及删车深度 ← 同场合成权重与删除黑车复渲 ↵
```

## 训练与核验

- 服务器作业根目录为 `/root/autodl-tmp/_wsjob`。同名作业目录保存运行时、图像、训练日志、状态和轻量回执。旧模型和原始输入只读。模型、优化器及批量媒体不进入代码仓库。
- `../s1_blackcar_20261230/` 中的 continuity、supervision 和 attribution 分别检查实例连续性、实际监督与稀疏光线。repair 只给原实例和原动态标记均为空的像素补入黑车。verify_repair 复核全序列标签和同一束激光的双目命中。历史帧 079 用于检查，不参与原 480 张训练。
- 在新目录中以 data_all 的 prepare、apply-fixed 建立独立数据，重建颜色、侧视道路、道路目标、右视中值与监督缓存。保留原始初始高斯与基于 160 时刻的道路先验。只有训练观测和监督覆盖扩至 199 时刻。边界不确定处采用收缩后的手工轮廓。
- child597 在隔离目录安装原版 B6 的位置学习率、分段动态高斯预算和第 500 步起的高分辨率颜色目标。从 R 阶段 2K 完整状态切到 SH 阶段。SH 沿用原有阴影目标。运行时不调用原先依赖留出列表的评测入口。
- sequence 控制互斥、磁盘复查、试跑、正式训练及重渲。offline_queue 使用远端已校验的 AlexNet 缓存。每次队列采用独立编号。原始试跑和重放不计入正式训练步数。check_steps 独立重建整条相机抽样与时间偏移序列，校验每一行损失、分辨率、计时与恢复关系。
- 历史模型标记 L10、K10、P10、Q10、U10、V10、U15 分别对应 B0、B1、B2、B1+B2、B6、逐车保护版和 B6 的 15K。F10 为全量版 10K，F25 仅为原计划的标记。Omni40 为既有 OmniRe 无人体骨架版本 40K。Q10 使用已核验的独立恢复记录。

## 复核入口

在本目录中使用远端现有环境。以下只核验已有产物，不更新参数。每个视图的记录与预测文件保留在服务器。将阶段目录替换为实际作业编号。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
F=/root/autodl-tmp/_wsjob/s1_vehicle_full_20261230
"$T" -IB child597.py --check
"$P" -IB check_steps.py pilot1 test_SH --verify-sha
"$T" -IB render_new.py --check
cd ../s1_mask_roster_20261230
"$P" -IB test_preflight.py
"$P" -IB report.py
```

**免责声明**　当前方案同时改变训练覆盖和黑车标签。全量同图评分适用于单场景重建，无法推断独立的掩膜因果效应或新视角表现。
