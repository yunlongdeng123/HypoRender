# scene-065 三维监督预检

```mermaid
flowchart LR
    A[训练帧实测深度] --> B[跨时刻投影与遮挡过滤]
    C[相机标定与物理在场名单] --> B
    B --> D[静态深度支持与动态禁写区域]
    E[已筛选的新视角生成图] --> F[外观残差]
    D --> F
    D --> G[非地面位置残差]
    H[35K 冻结场景] --> I[新视角高斯渲染]
    F --> I
    G --> I
    H --> J[原轨直接渲染]
```

## 方法来源与实施范围

- [ReconDreamer++ 官方仓库快照](https://github.com/GigaAI-research/ReconDreamer-Plus/tree/1bebb1b5e6da5d500df5859e0952037790b583b2) 只有 README，查询时无标签和正式发布。未找到作者公开的 ++ 训练实现或预训练权重。[前代 ReconDreamer](https://github.com/GigaAI-research/ReconDreamer#scenario-selection) 把本场景的 raw000–039 列为评测段，README 的场景权重表仅链接另一场景 103593…。
- [ICCV 2025 论文 3.3–3.5 节](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhao_ReconDreamer_Harmonizing_Generative_and_Reconstructive_Models_for_Driving_Scene_Representation_ICCV_2025_paper.pdf#page=4) 将地面、其余静态背景和局部动态物体分开，地面中心和高斯数量固定。新视角用相对位姿、时间与高斯属性预测增量，原轨跳过形变网络。多帧融合点云向新机位投影，去除动态区域，以颜色、结构相似度和深度共同监督。
- 此处是 S1 的独立小样适配。保持 35K 原件冻结，先验证颜色和位置两个隔离分支，实测深度只指导有可信三维标注的非地面中心，生成 RGB 只指导静态预计算颜色。两个网络分别优化，在同一原始时刻为三目共享行级选择与位置增量。没有外部非地面标注时，所有中心默认锁定。为便于诊断，位置残差限制在 5 cm，颜色每通道最大变化 0.05。损失采用稀疏 Smooth L1 深度和局部 RGB L1，未加入 SSIM。以上限值和训练拆分属于本项目的试验选择。

## 证据

- [35K 参数](counts.json) 经 SHA256 核实后在服务器流式读取。静态 1,740,825 行，动态 997,952 行，16 个车辆身份。a18 仅 7 行，位姿表覆盖 2 帧。该表给出可用时间和存储数量。
- [实测静态支持](support.json) 对 raw039、051、058、077 的三目共 12 张目标视图，从同一场景前后各两帧内的训练时间戳取静态深度。排除目标帧，检查输入哈希、相机曝光、原始位姿和 35K 目标回执。每个原始时刻各摄取最近深度，至少两个不同时刻深度一致且极差不超过 20 cm。用物理框、原始实例和当前渲染归属过滤运动区域，包括缺少视觉资产的行人。共保留 62,575 个像素次，其中地面保护 28,075。raw058 正前仅有 598 个候选像素。行人 31 的正前投影在 raw051、058 均已加入禁写区域。深度候选与已标出的动态禁写区域交集为零。
- [本地 CPU 测试](cpu_test.json) 以真实 35K 比例和合成张量模拟 S1 接口。覆盖零初始化、原轨旁路、共享三目禁写、地面和未知位置锁定、生成颜色与几何梯度隔离、拒绝未授权像素、Adam 状态恢复后下一步逐项相等。

## 复验与后续入口

AutoDL 目录为 `/root/autodl-tmp/_wsjob/scene065_nvs_20261218/recondreamer`。仅输出轻量回执到标准输出。两个命令各自的 Linux 峰值常驻内存约 64 MiB 和 75 MiB。

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/root/autodl-tmp/envs/drivingeditor/bin/python
"$py" -B s1_stream.py
"$py" -B support.py
```

在本地安装 PyTorch 的 Python 中执行 `python -B probe.py`。测试只读取同目录的两个轻量回执。计划先检查右前视，四帧通过后再转到 raw048–064。目标训练输入必须由外部校验提供原生网格与可信掩码，不能用生成图反向补录实例名单。

真实分支应直接调用可微的 `FullRenderer.states` 与 `_pass`，保持 35K 手动恢复和原样投影。使用 `support.geometry()`、`support.fuse(*scene,raw,camera)` 准备各目独立条件，`s1_residual.select_rows` 同时检查三台相机，行级位置必须匹配原始静态高斯顺序。把生成结果按其真实内参和裁剪映射到 S1 像素坐标，排除裁剪缺失区。写入 RGB 之前还应拒绝低几何置信度或感知任务风险区域。训练仅将 `S1Residual.parameters()` 交给新优化器，不执行 S1 原训练器的增删点或优化器步骤。

**免责声明**　此目录完成官方公开物核对、真实训练资产读取、静态深度筛选与合成张量接口测试。尚未运行真实 CUDA 光栅、官方 ReconDreamer++、StreetCrafter 生成图回训或完整科学验收。投影框可覆盖部分背景，稀疏支持不能推断完整三维真值。原有主体漏建仍须独立解决。
