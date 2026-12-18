# scene-065 · 35K 横移诊断与可控修复

[查看四帧工作台](../../deliverables/research/scene065_nvs_20261218/index.html) · [交通参与者回放](coverage/index.html) · [输入核验](recondreamer/ENTRY.md) · [驾驶任务](driving/README.md)

```mermaid
flowchart LR
 A[标定和在场名单] --> B[35K 三目目标视角]
 P[真实观测和 LiDAR] --> C[分层投影及遮挡]
 A --> C
 B --> D[已有 Qwen 和 ReCam]
 D --> E[同点视差和任务差异]
 C --> E
 C --> F[实测静态深度]
 E --> G[可选外观残差]
 F --> H[可选非地面位置残差]
 G --> I[冻结 35K 的新视角分支]
 H --> I
```

## 实施范围

目标为 right10 右移 1 米再回正，保留原轨曝光旋转和 35K 权重 1430ef8b…。这次复用既有输出，未启动新模型。StreetCrafter 的独立推理暂停，下面的入口不读取其权重或调用其代码。

- [StreetCrafter §3](https://arxiv.org/html/2412.13188v1) 以彩色点云投影提供像素条件，再将高质量新视角用于动态高斯优化。本项目先将颜色来源和几何依据分离。物体按身份还原到目标位姿，行人种子仅用同帧点。路面用多时刻测量，以标定定位置。
- [ReconDreamer++ §3.3–3.5](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhao_ReconDreamer_Harmonizing_Generative_and_Reconstructive_Models_for_Driving_Scene_Representation_ICCV_2025_paper.pdf#page=4) 启发的 [S1 适配](recondreamer/README.md) 把静态颜色与受实测深度约束的位置更新隔离。原轨直接旁路。所有优化仅限外接参数，当前无准入的生成像素。
- 参考[实拍与渲染的下游差距](https://arxiv.org/abs/2403.16092)，先在完全同位姿下比较检测匹配、额外检测与跟车速度。横移时需要将任务投影至编辑后的自车坐标系，避免强迫新视角复现原位策略。识别结果不能增删世界中的目标。

## CPU 复验

AutoDL 工作根目录为 `/root/autodl-tmp/_wsjob/scene065_nvs_20261218`。依赖原始传感器记录、35K 回执、相邻训练时刻和历史全量回放。检查脚本绑定输入摘要，复验时保持相同文件字节、目录名与环境。模型、原始数据和候选 PNG 只在实验资产目录。报告只引用本机 D 盘的少量独立抽帧。

```bash
cd /root/autodl-tmp/_wsjob/scene065_nvs_20261218
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
"$PY" -Bu ops/prepare.py
"$PY" -Bu ops/audit_lock.py
"$PY" -Bu ops/heldout.py
"$PY" -Bu ops/texture_only.py
"$PY" -Bu ops/road.py
"$PY" -Bu recondreamer/real_inputs.py
```

1. `prepare.py` 把 83 个扫描时刻的实测点按实例分开，核验真实图像、标定和轨迹。四帧独立检查 raw039、051、058、077。多帧刚体叠加仅供几何诊断。行人使用 [ped31_seed.py](coverage/ped31_seed.py) 同帧分支。
2. `audit_lock.py` 绑定实际源图、条件、ReCam 原输出及交付图。稀疏位移在相同角点上比较，目标位移小于 2 像素及触及动态框的窗口剔除。不同比较组的点集会改变。当前 (screen/aa1a9ed9a488) 使用受约束的平滑场，首版 (screen/55e770a60df7) 对应留档代码 `lock_v1.py`，已淘汰。
3. `heldout.py` 固定当帧原位实测深度点，过滤遮挡、动态物体、深度跳变和低纹理。采用原生 480 × 320 网格，在重投影位置计算带通亮度的平均绝对误差和余弦相似度。测试不根据候选图是否匹配删点，测点彼此相关。检测到的固定位置误差包括曝光、材质和几何因素。
4. `texture_only.py` 在邻帧深度支持附近保留目标布局，注入对齐的 ReCam 细节。指标改善但出现模糊，保留为失败样例。路径 `screen/9c366213a274`。
5. `road.py` 单独验证前视路面。估计近处平面，至少两个训练时刻的投影提供相容颜色。原始时刻仅用于评分、保护与保留区。未引入新的模型。路径 `screen/5d86deae7671`。下一步应将支撑点和纹理放到扩散前，用独立标线连续性验证遮挡边界，避免在交付图上叠加两套标线。

## 验证顺序

- 先处理 31 号行人的身份和未确认的静态残留，再处理回正后入画的 a27。见 [34 条轨迹](coverage/priority.json)。远处车辆要逐项查标注投影、实测遮挡、身份及主归属，缺主归属不自动判为漏车。
- 只对已知的缺陷层运行固定参考 Qwen，几何条件保持目标 35K。冻结 ReCam，分别比较新输入和已有输入。将画面、实测位移、道路边界、三目同物体和下游任务单独验收。已知问题未解决时保持拒绝。
- 四帧通过后再测 raw048–064。连续片段通过后再安排真实 GPU 短跑、恢复与下一阶段检查，随后才考虑每目 199 帧。先用零残差回归验证原轨不变。严禁直接把未筛选的输出作为几何真值。

**免责声明**　邻帧投影使用未来观测，适用范围为离线实验。当帧测点未参与邻帧路面拟合，但可能参与既有 35K 训练，不能视为完全留出的新视角真值。右移结果仍处于独立四帧探索阶段。
