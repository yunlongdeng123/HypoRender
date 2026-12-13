# 实验索引

<!-- SCENE065_EDIT_BEGIN -->
## scene-065 候选车辆的三目动态编辑

- [自车变速与跟车响应](../deliverables/research/scene065_edit_20261213/ego/index.html) · [原生视频、接口与启动前复验](../deliverables/research/scene065_edit_20261213/ego/README.md) · [时序核验](../deliverables/research/scene065_edit_20261213/ego/checks/replay.json)

- [原始时间与单变量对照](../deliverables/research/scene065_edit_20261213/gpu/index.html) · [CPU 编辑](../deliverables/research/scene065_edit_20261213/index.html) · [接口和运行配置](../deliverables/research/scene065_edit_20261213/README.md) · [文件校验](../deliverables/research/scene065_edit_20261213/checks/release.json)
- 历史 task/run=(scene065_edit_20261213/metric, scene065_02) · S1 35K · raw070 · 既有仿真位姿 · E4 仅正前视已完成 · 其他窗口停止 · [工程验证](../deliverables/research/scene065_edit_20261213/gpu/checks/smoke_gate.json)
- task/run=scene065_edit_20261213/metric/single/r1 与 r2 · [单变量实验与参数](../deliverables/research/scene065_edit_20261213/gpu/single/README.md) · [完整运行记录](../deliverables/research/scene065_edit_20261213/gpu/single/checks/experiment.json)
- human_verdict=null · failure_ledger_refs=[] · failure_ledger_delta=none

<!-- SCENE065_EDIT_END -->

<!-- S1_TEMPORAL_AUTO_BEGIN -->
## scene-065 正前视分层删车与时序约束

- [正前视时序对照](../deliverables/research/S1_front3_recam199_20261211/temporal_auto_20261212/index.html) · 正前视删车 199 帧已生成，ReCam raw103→104 车尾 MAE 41.64 → 1.07。
- task/run=`S1_front3_recam199_20261211/temporal_auto_20261212` · human_verdict=null · failure_ledger_refs=[] · failure_ledger_delta=none
<!-- S1_TEMPORAL_AUTO_END -->

<!-- S1_RECAM199_INDEX_BEGIN -->
## scene-065 三摄原机位199时刻（2026-12-11）

- `S1_front3_recam199_20261211`：[逐帧工作台、组件与媒体来源](../deliverables/research/S1_front3_recam199_20261211/index.html)，[同raw的A/B/C入口](../deliverables/editable_abc_20261128/evaluation_ABC/index.html#s1-recam199)。输入为车辆框版S1 35K、三摄原机位与同摄实拍参考；前视删 a9 沿用原C固定参考双层Qwen后接ReCam。当前阶段与执行范围见[RESEARCH_STATUS](RESEARCH_STATUS.md)。human_verdict=null；failure_ledger_delta=none。
<!-- S1_RECAM199_INDEX_END -->

## scene-065 新视角重建与视频修复（2026-12-09）

- `OmniRe_scene065_gpu_20261208`：OmniRe-noSMPL 官方扩展配置 40K；三摄、同机位 5K／25K／40K 横移与连续路径对照。见 [结果汇总](v9/LATEST_RESULTS.md) 与 [固定提交归档](https://github.com/yunlongdeng123/Motion-Proj/blob/78627c4df7cbe3b766c771dc00a19668ff64acce/research/omnire_final40k_20261209/README.md)。
- `NovelView_video_priors_20261209 / key40`：现成 ReCamDriving 权重，原视频＋OmniRe 40K，横移 ±1m／±2m，各 40 帧；正式 4 片段、工程 3 片段，模型及场景训练更新 0。见 [结果与代表图](v9/LATEST_RESULTS.md)、[推理与诊断源码](https://github.com/yunlongdeng123/Motion-Proj/tree/fab2c999d55c3aa3d0b25f742dd2ab3a8623ad20/research/novel_view_video_priors_gpu_20261209)。human_verdict=null；failure_ledger_delta=none。


## 固定外观参考108帧补齐（2026-12-05）

- `WS-V9-FIXED-REFERENCE-108-COMPLETE-20261205`：[同一108帧范围的精确续作与验收](v9/FIXED_REFERENCE_108_COMPLETE.md)、[资产与阶段](v9/FIXED_REFERENCE_108_COMPLETE_ASSETS.json)。复用96次预测，补59帧、117次编辑；原范围外23帧保留，完成后累计131帧。failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=updated:V82-F06。

## 固定57帧与局部历史条件诊断（2026-12-05）

- `WS-V9-HISTORY-DUAL57-20261205`：[局部输入先验、独立seed与独立记忆的强控制](v9/HISTORY_LOCAL57.md)、[资产与回执](v9/HISTORY_LOCAL57_ASSETS.json)。三组五帧历史小样未超过生产C，H57未运行；C57完成，低频/轮廓收益与高频/单帧形状负例并列，累计72帧C已汇总。failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=updated:V82-F06。

## 固定外观参考基线扩展（2026-12-04）

- `WS-V9-FIXED-REFERENCE-108-20261204`：[108帧范围、共享显存预检与固定生成协议](v9/FIXED_REFERENCE_108.md)。原C19复用；新增89帧、178次编辑，工程smoke另记。failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=none。

## 历史图条件失败追查（2026-12-04）

- `WS-V9-HISTORY-FAILURE-DIAGNOSIS-20261204`：[代码链路、外部复现与固定 seed 核验计划](v9/HISTORY_CONDITION_DIAGNOSIS.md)。31/31历史调用命中同seed/目标网格；GPU正式8次与工程重放2次完成，噪声重用解释获支持，保真仍退化。用户指定 C 为当前最佳扩散、S1影域修正为最佳重建。failure_ledger_refs=[V82-F01,V82-F06]，failure_ledger_delta=updated:V82-F06。

## 生成阶段的参考条件对照（2026-12-03）

- `WS-V9-S1-REFERENCE-CONDITIONS-20261203` / `S1_reference_conditions_20261204`：[固定协议与入口](v9/REFERENCE_PROBE.md)、[完成结果与资源](v9/REFERENCE_RESULTS.md)、[原始预测和 CPU 资产](v9/REFERENCE_ASSETS.json)。B/C/D 正式 105 次编辑，smoke 与两个工程控制另记 10 次；新增训练 0。failure_ledger_refs=[V82-F01,V82-F06]，failure_ledger_delta=updated:V82-F06。

## 分层扩散编辑与局部时序回接（2026-12-03）

- `WS-V9-S1-LOCAL-TEMPORAL-20261203`：[组件与方法](v9/METHOD.md)、[冻结 57 帧 / 46 对结果](v9/RESULTS.md)、[复现与发布验证](v9/REPRODUCE.md)。新扩散 / 训练 0；`repair` 保守选中，`luma` 可选；failure_ledger_refs=[V82-F01,V82-F06]，failure_ledger_delta=updated:V82-F06。

## Scene008 a6 插入成像诊断与连续表面（2026-11-05）

- `scene008_a6_insert_artifacts_20261105`：[实际颜色载体、C2 深度与前景 RGBA、viewport 和固定域评价](autoresearch/scene008_a6_insert_artifacts_20261105/README.md)。配置、资源、完整结果与输入角色见报告；failure_ledger_delta=none。 · [49帧拖动与静态双状态图集](autoresearch/scene008_a6_insert_artifacts_20261105/frame_compare/README.md)

## Scene008 启发式接管验证（2026-11-05）

- [固定裁剪、实测面正对照及原始第一回波核查](autoresearch/scene008_a6_heuristic_validation_20261105/README.md)。方法未通过保护验收。

## Scene008 a6 射线排序与局部接管（2026-11-05）

- [深度顺序对照、逐行接管和 49 帧复核](autoresearch/scene008_a6_depth_order_20261105/README.md)。

## Scene008 a6 局部接管（2026-11-05）

- [同域黑底显露和两种编辑状态复核](autoresearch/scene008_a6_continuous_takeover_20261105/README.md)。

## Scene008 道路颜色校正（2026-11-05）

- [共享世界坐标颜色场与 49 帧双状态复核](autoresearch/scene008_ray_road_quality_20261105/README.md)。

## Scene008 a6 车体半空间裁剪（2026-11-05）

- [scene008_a6_ray_switch_20261105](autoresearch/scene008_a6_ray_switch_20261105/README.md)。隔离 CUDA 前向、同位替换、49 帧黑底及街景。

## Scene008 a6 保留侧高斯重表达（2026-11-05）

- [scene008_a6_truncated_support_20261105](autoresearch/scene008_a6_truncated_support_20261105/README.md)。单高斯与三片配对、逐帧保护及街景复核。

## Scene008 a6 剩余遮挡复查（2026-11-05）

- [scene008_a6_residual_replay_20261105](autoresearch/scene008_a6_residual_replay_20261105/README.md)。零训练共享退役、双重保护与 49 帧街景复核。

## Scene008 a6 下部局部融合（2026-11-05）

- `scene008_a6_local_fusion_20261105`。[零训练黑底对照及逐帧保护检查](autoresearch/scene008_a6_local_fusion_20261105/README.md)。

## Scene008 原生 10K + 道路恢复 1K（2026-11-05）

- `scene008_native_road1k_20261105_r1`。[R3 接线与 49 帧固定域对照](autoresearch/scene008_native_road1k_20261105_r1/README.md)。

## Scene008 原生 10K 实例监督（2026-11-05）

- `scene008_native_ownership_20261105 / run_r3`。[原生训练、早期验收和 49 帧同域对照](autoresearch/scene008_native_ownership_20261105/README.md)。

## Scene008 双实例恢复与局部替换（2026-11-05）

- `scene008_instances_20261105_r1`。[实验合同、组件图和 CPU 回执](autoresearch/scene008_instances_20261105/README.md)。
- 真实 GPU smoke 与正式 B 1,200/C 800 步完成。四组全 49 帧配对评价见报告。工程验收和重建质量分别记录。
- `failure_ledger_refs=[V82-F01,V82-F06]`，`failure_ledger_delta=none`。

## scene008 C2车辆分支局部替换（2026-11-04）

- task/run：`scene008_a37_C2_vehicle_20261104_r1`；只删除a37、保留a6与其余车辆。
- [完整49帧报告、视频与组件图](autoresearch/scene008_a37_C2_vehicle_20261104/index.html)。固定PVD/道路/几何，仅局部RGB正式1k；额外32＋2更新，完整状态恢复通过。199帧观测核查与原生分层/深度诊断保留。
- 49帧读出采用率和已观测深度对齐指标改善；RGB仍弱于强基线，后段白斑/孔洞明显，质量未通过。未知隐藏几何无GT；全部输入BUILD。无编辑相等来自明确Native分支，不计重建算法提升。
- 最新checkpoint完整Adam/RNG、49帧新结果与必要诊断已取回核验；原场景和强基线保留。双机关机记录见本地交付回执。quality_accepted=false、human_verdict=null。
- failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=更新V82-F06证据，无新增ID。

本页按实验定位报告和原始证据；当前执行状态只见 [RESEARCH_STATUS](RESEARCH_STATUS.md)。完整历史过程保留在 [V7.4 实验历史](archive/2026-09/v74-0920/EXPERIMENT_HISTORY.md)及[V7.3 完整台账](archive/2026-09/pre-v74/V73_EXPERIMENTS.md)。

| task / run 或阶段 | 记录内容 | 入口 |
|---|---|---|
| SCENE008-A37-B10K-ROAD-20261103-R3 | 冻结单a37 B10k，2cm道路+RGB校准+投影范围修正；红框黑块消退，左车与标线固定域核对；最终1k，三版共3102新增更新，F06追加证据，GPU保持 | [组件、红框/保车与49帧](autoresearch/scene008_a37_only_B10k_road_20261103/result_report.html) |
| SCENE008-A37-ONLY-B10K-20261103-R1 | 输入仅a37，原B设置fresh10k；原30k LR时间表截断，完整49帧分层/仅删a37；smoke3k+恢复2步，新增13002更新；未叠加道路补丁，GPU保持开启 | [组件与49帧结果](autoresearch/scene008_a37_only_B10k_20261103/result_report.html) |
| SCENE008_A37_A6_R4_JOINT_20261103 | 冻结R4，a37/a6联合1k；补齐真实道路参考与残影贡献；有效参考域MAE降77.1%/83.1%，a5保持；后段缺参考仍有残留；新增1034更新，GPU保持开启 | [组件、原R4对照与49帧](autoresearch/scene008_a37_a6_r4_joint_20261103/result_report.html) |
| SCENE008_SHADOW_QUALITY_SINGLE_20261103 | a5/a37分别fresh1k也使黄线劣化；确认道路覆盖/表示迁移问题；2cm+RGB自适应候选改善黄线/接缝但阴影指标回升；本请求6204更新；GPU保持开启 | [组件、单车因果检查与49帧](autoresearch/scene008_shadow_quality_single_20261103/result_report.html) |
| SCENE008_V41_B30K_A5_A37_SHADOW_REAL199_FIX_20261103 | 修正保护域与道路覆盖接线；旧a5零更新精确复现；原生B最终1k，a5/a37阴影代理MAE降89.2%/86.5%；失败3k单列、累计4k；保留中央车形残影限制 | [修正版证据、组件图与49帧对比](autoresearch/scene008_shadow_real199_fix_20261103/result_report.html) |
| SCENE008_V41_B30K_A5_A37_SHADOW_REAL199_20261103 | 完整199帧证据、局部时间稳定道路、删五车；用户取消smoke，正式1000步；代理阴影MAE下降40.0%/23.2%，大块残影仍在，未通过去影；原静态时间保留 | [结果、49帧视频与组件](autoresearch/scene008_shadow_real199_20261103/result_report.html) |
| WS-V43-R4-FIVECASE-GPU-20261101-R1 | 5辆/3真实场景，1392三锚输出、7056登记整段输出；40项机制记录、28份E1控制，隔离未全完成、训练标签0；用户停止该方向并清理中间输出；F11/F12 | [实验与组件图](autoresearch/v43_ownership_20261028/fivecase_gpu_20261101/report.html)、[机制与禁用域](autoresearch/v43_ownership_20261028/fivecase_gpu_20261101/mechanisms/index.html) |
| WS-V43-ACTOR-DIAGNOSTICS-20261101 / fullclip-source-r1 | 15场2975帧、1228车辆的完整RGB/3D框与真实LiDAR；45准备车独立源证据，9车27锚26有效1缺pose，正式资格未知；零训练，展示修复F09/F10 | [独立说明与组件图](autoresearch/v43_ownership_20261028/actor_diagnostics_20261101/report.html) |
| WS-V43-R4-GPU-SMALL-20261031 / maskfix-coarse + actor-screen | 15 Waymo context、1,228车辆、45准备候选；修正RGBA输入后288原生主输出，M0/hybrid有限域改善0.000466/0.005754，保留rotate恶化与C未知；零训练，旧仿真192无效；失败V82-F07/F08 | [报告与组件图](autoresearch/v43_ownership_20261028/decision_r4_gpu_20261031/report.html) |
| WS-V43-HF-SOURCE-TRACE-20261031 / source-r1 | 11/11 展示场景原始首帧→具体 validation context，035 四锚时序；121 对比较、50 完整 raw 库存盘点、10 首记录共 57.318 MiB；未训练/重建 | [来源与库存报告](autoresearch/v43_ownership_20261028/HorizonForge_Waymo_Source_Trace_20261031/report.html) |
| WS-V43-R4-CPU-20261031 / run_r1 | 3 配置 / 2 已有祖先 / 12 任务；合法 LiDAR 邻域候选、三组八方案共享动作域与 CPU 完整输入合同；13 结构检查通过；GPU续验发现仿真RGBA候选错误，已勘误并由maskfix新域替代，真实候选不受影响；当时原生渲染/训练0 | [报告与组件图](autoresearch/v43_ownership_20261028/decision_r4_cpu_20261031/report.html) |
| WS-V43-EDITABLE-OWNERSHIP-20261030 / probe-anchors-r1 + child-refit-r2 | 49帧证据审计、3锚帧after贡献与空间支撑、7父14子保留双侧及200步短拟合；编辑后分离未改善，分类器/原模型训练0 | [报告与组件图](autoresearch/v43_ownership_20261028/editable_ownership_20261030/index.html)、[设计](autoresearch/v43_ownership_20261028/editable_ownership_20261030/V43_DESIGN.md) |
| WS-V43-UNKNOWN-WHITE-20261030 / native-color-r1 | 场景1六组204帧unknown白材质原生对照；原参数/几何保持，完整float审计和24次真实Canvas切换通过，训练0 | [报告与组件图](autoresearch/v43_ownership_20261028/unknown_white_20261030/index.html) |
| WS-V43-R2-RECOVERY-20261029 / inherited-r1 | 场景1真实R2三锚点逐值复现、49帧原生重放与同帧3D；零训练，独立审计通过，边缘残留待人工验收 | [报告与组件图](autoresearch/v43_ownership_20261028/r2_recovery_20261029/index.html) |
| WS-V43-TEMPORAL-MULTISCENE-20261029 / source-body-contact-r1 | 三场景147帧独立局部剥离；2/3场景10K原生编辑接入；冻结训练0，机械审计通过、视觉待验且保留badcase | [组件与记录](autoresearch/v43_ownership_20261028/TEMPORAL_MULTISCENE_20261029.html) |
| WS-V43-TARGET-DETECTION-20261028 / bounded-native-r1+local-r2 | 用户蓝框硬上限；真实中心候选剥离与纯白范围预览分开验收，仍有跨界支撑，训练0 | [范围与结果](autoresearch/v43_ownership_20261028/BOUNDED_WHITE_V1.md) |
| WS-V43-TARGET-DETECTION-20261028 / recall-ceiling-r1 | 三帧召回上界、规则漏检与after重算、环境源精确归因；背景仅记录、训练0 | [组件与结果](autoresearch/v43_ownership_20261028/RECALL_CEILING_V1.md) |
| WS-V43-TARGET-DETECTION-20261028 / frozen-evidence-r1 | 第一场景49帧独立阴影证据、3帧四设置原生剥离、背景见证与199源覆盖；训练0，仍未通过去影保背景 | [报告与组件](autoresearch/v43_ownership_20261028/TARGET_DETECTION_V3.md) |
| WS-V43-OWNERSHIP-STRUCTURE-20261028 | 三开发场景49帧语义与真实Gaussian贡献、静态车身深度支持及Actor局部结构10K探针；执行与质量分开 | [当前状态](RESEARCH_STATUS.md)、[协议](autoresearch/v43_ownership_20261028/EXPERIMENT_CONTRACT.md) |
| WS-V82-FULLCLIP-ROAD-CPU-20261026 | 相同20cm网格49/199帧重初始化，中心真实露出与49帧零更新GPU贡献；核心已补点但静态遮挡仍在 | [报告与组件](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v42_20261024/fullclip_20261026/README.md) |
| WS-V82-GN11-V42-FREEINPAINT-20261026 / 首轮协议 | 固定B、FreeInpaint中心候选、全洞撤源控制、三种子、四组合编辑归因；配置与smoke/恢复/交付合同，不代表实验结果 | [实验协议](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v42_20261024/EXPERIMENT_PLAN_20261026.md)、[路线组件](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v42_20261024/PRIORITY_ROADMAP_20261026.md) |
| WS-V82-GN11-V42-CPU-PROPAGATION-20261024 / 机制原型 | GaussianPro式平面提议、统一核验、来源深度修正；a37未优于图像平面对照、a6/中心0，GPU/更新0 | [CPU结果与边界](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v42_20261024/CPU_PROPAGATION.md) |
| WS-V82-GN11-V42-DESIGN-20261024 / CPU门限审计与设计 | 49帧九门精确重放、实际候选与保守性、原V1主副本＋独立编辑副本、补点与污染成对决策假设；GPU/优化更新0，非已验证方法 | [组件与设计](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v42_20261024/V42_DESIGN.md)、[复现入口](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v42_20261024/README.md) |
| WS-V82-R15-GN11-V4-20261022 / R→RP串行30K | 用户授权R后RP各fresh30K、stage2=0，10K/20K/30K五件checkpoint；V1原路径与独立道路，23项CPU回归和V1指标对照；实际进度统一见当前状态 | [组件与代码](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v4_20261022/README.md) |
| WS-V82-GN11-V3-RESOURCE-RECOVERY-R1-20261021 / serial_r1 | 后期双槽OOM后只改单槽准入、保留两批逻辑分组与全部科研配置；79项CPU与新full真实CUDA零更新通过。失败26,152更新单列；用户授权自主工程修复、四组和正式评价全部核验后关机，非现在关机 | [组件、资源证据与关机条件](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v3_20261020/resource_recovery_r1/README.md) |
| WS-V82-GN11-V3-PUBLICATION-R1-20261021 / publish_r2授权fresh重跑 | 七通道与完整继续状态发布/恢复合同、0步实际49帧保存集成准入、显式fresh 2+2；76项CPU通过。原失败10K单列、旧资产保留，新四组仍49/49、seed0、各30K；实际进度统一见RESEARCH_STATUS | [组件、证据与重跑合同](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v3_20261020/publication_fix_r1/README.md) |
| WS-V82-GN11-V3-PAIRS-R1-20261021 / 2+2调度 | 用户授权full+real_only→prior_only+ownership_only，live full3800步无重启交接；最大2槽、同伴/父进程准入与全局锁接管，68项CPU通过；10分钟心跳，稳定后30–60分钟。方法和120K总预算不变 | [组件与协议](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v3_20261020/README.md#四组固定对照) |
| WS-V82-GN11-V3-ROAD-REVIEW-R2-20261021 / 主四臂 | 单组授权/CLI绑定、3×3光栅alpha覆盖、上下文先验边界、曝光位置删除五车对照、三路mask恢复；63项CPU通过、首组真实CUDA零更新通过后开始fresh30K；49/49、seed0、四臂单路，实际进度见RESEARCH_STATUS | [组件与修订](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v3_20261020/README.md#2026-10-21-道路准入修订)、[CPU证据](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v3_20261020/road_review_r2/validation.json) |
| WS-V82-GN11-V3-RENDER-DENSIFY-ROAD-R1-20261020 | 屏幕路由与max/分母数值比较器、CUDA事件开销与容量账、道路独立/背景/联合T贡献、来源访问vs梯度诊断；57项CPU通过，真实CUDA/训练0；49/49四臂保持来源2×2 | [组件与协议](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v3_20261020/README.md#渲染增密与道路审计)、[CPU凭据](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v3_20261020/render_audit_r1/validation.json) |
| WS-V82-R15-GN11-STAGE1-V3-20261020 / supervision R2；WS-V82-GN11-V3-SUPERVISION-R2-SHORT-20261020仅登记 | 车身RGB排除背景时间/道路行，L1回到3HW，修复非叶子屏幕梯度重复累加；新增原生feature车前alpha*T/深度/体积/边界诊断。49项CPU测试；真实CUDA与独立短程对照待审批，GPU/训练0 | [组件与梯度责任](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v3_20261020/README.md#监督责任)、[CPU凭据](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v3_20261020/supervision_r2/validation.json) |
| WS-V82-GN11-ROAD-EXPOSURE199-20261020 / road_exposure199_005 | 独立CPU审计同场景raw0–198、固定V3世界单元；同口径49/199曝光配对与逐来源裁片。主实验仍49/49，扩展与完整199训练暂缓；无训练或GPU | [组件、真实统计与复现](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v3_20261020/exposure199/README.md) |
| WS-V82-R15-GN11-STAGE1-V3-20261020 / full、real_only、prior_only、ownership_only；road_cf_raw89_a37_drop_raw133仅登记 | v3世界道路多视角输入/共享薄层高斯/连续先验与逐单元来源工具已CPU部署；普通背景时间与三项正则保持V1。四臂共同道路表示/几何，仅来源权重变化；去来源对照独立审批另计预算。GPU/训练0，待审核 | [v3组件、协议与闸门](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v3_20261020/README.md) |
| WS-V82-R15-GN11-STAGE1-V2-ROAD-ABLATIONS-20261019 / real_only_seed0、prior_only_seed0、ownership_only_seed0 | 三组fresh第一阶段30K：仅跨帧真实观测、仅供体先验、仅归属修复；相同五身份49帧/seed0，最多两路并发 | [四组组件与实际队列](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_backend_restore_r15/gn11_stage1_v2_20261019/ablations/index.html) |
| WS-V82-R15-GN11-STAGE1-V2-20261019 / gn11_stage1_v2_seed0 | 五身份第一阶段v2：静动态归属与同世界道路查询；候选代码、全幅供体预览与固定30K协议 | [组件与证据](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_backend_restore_r15/gn11_stage1_v2_20261019/index.html) |
| WS-V82-R15-BASELINE-ENGINEERING-20261018 | A五身份30K＋30K与B交集20身份30K完成；完整画面结果与质量结论 | [最终报告与同步视频](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_backend_restore_r15/baseline_engineering_20261018/index.html) |
| WS-V82-R15-REPAIR-4K-20261018 / r15_repair4k_seed0 | 同原始输入4K及五身份49帧实际评估完成；累计几何预算、三次归属审计、FP64阴影；同步视频第三模型 | [组件与合同](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_backend_restore_r15/repair_4k_20261018/index.html) |
| WS-V82-R15-IDENTITY-COMPARISON-20261018 / owner5与tristate | 旧5完整30K；五身份49帧动态/静态/delete共用时间轴，五段合成总览MP4；三维中心与三值支撑为补充 | [旧5完整对照与视频](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_backend_restore_r15/identity_20261018/baseline_complete.html)、[三值交互](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_backend_restore_r15/identity_20261018/tristate/index.html)、[执行范围](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_backend_restore_r15/identity_20261018/status.json) |
| WS-V82-R15-OLD30K-A6-20261018 / old30k_a6 | 同一a6：旧基线49帧精确重放、3D入口及三锚帧alpha*T贡献；旧非局部表示不等于干净资产 | [a6直接对照、组件与范围](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_backend_restore_r15/old30k_a6_20261018/report.html) |
| WS-V82-R15-CLOSURE-20261018 / r15_closure_20261018 | R15数值/速度通过；a6实测3D证据不足；a37稀疏外观控制无区域残影收益，停止长训 | [组件图、范围与真实结果](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_backend_restore_r15/closure_20261018/report.html) |
| WS-V82-DRIVINGEDITOR-SHADOW-REBUILD-20261017 / backend_restore_r15 | 恢复后端后4k冻结诊断：阴影调度/FP32分块依赖，49帧a6/a37分层与3k空转归属审计；完整45k未完成 | [R15组件与历史证据](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_backend_restore_r15/README.md) · [暂停诊断与严重性表](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_backend_restore_r15/paused_diagnostic_20261017/README.md) |
| WS-V82-DRIVINGEDITOR-SHADOW-REBUILD-20261017 / ownership_rebuild_r14 | 区域有效域、IDSplat点集、持续归属/位姿阴影；3k审计与恢复证据；5k后用户暂停，后端容量/SH/环境图/道路监督继承审计，质量未接受 | [R14实现与证据](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_r14/README.md) |
| WS-V82-DRIVINGEDITOR-SHADOW-REBUILD-20261017 / idsplat_frontend_r13 | 用户停止B/C；固定GT和共同mask，真实mask/深度/DBSCAN前端、DINOv3独立配准；6车保体过、a12未过，新训练0 | [点集对照与适配边界](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_idsplat_frontend_r13/README.md) |
| WS-V82-DRIVINGEDITOR-SHADOW-REBUILD-20261017 / v3 | 从原始测量构建实例表面/材质/同几何阴影；CPU检查、真实输入与CUDA/梯度/吞吐记录；仅相机+LiDAR清楚的7 Actor准入，65流逐车编辑/动态分支协议 | [方法组件](v82/DRIVINGEDITOR_SHADOW_REBUILD_20261017.md) · [GPU与准入记录](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_gpu_r3/) · [动态分支修复](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_gpu_r4/) · [归属与边界⑥](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_ownership_r6/) · [实际源点与49帧](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_source_ownership_r7/) · [独立道路正证据](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_road_identity_r8/) · [相机遮挡与安全回退](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_camera_visibility_r9/) · [全场景车体可见身份](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_visible_identity_r10/) · [SAM3与真实三维归属输入](autoresearch/worldsim_v82/drivingeditor_shadow_rebuild_20261017/v3_sam3_frontend_r12/) · [源码](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/) |
| WS-V82-DRIVINGEDITOR-SHADOW-SEQUENCE-20261016 / r1 | 原30k初始化；49帧诊断与18k分阶段道路/阴影微调，最终13视频流及固定raw101正负编辑；支持道路改善，保留范围外黑片、大角度资产破面和原位阴影加权误差未改善 | [实验与组件图](v82/DRIVINGEDITOR_SHADOW_SEQUENCE_20261016.md) · [源码](../scripts/worldsim_v82/drivingeditor_shadow_20261016/) · [轻量结果](autoresearch/worldsim_v82/drivingeditor_shadow_20261016/r1/results.json) |
| WS-V82-DRIVINGEDITOR-INSTANCES-20261013 / r1 | GMC双刚体固定轨迹完整30k；三节点CPU结构与真实GPU模型/Adam/RNG恢复通过，118CPU检查；30k真实28帧/420PNG先接统一HTML，StreetCrafter优先让出，固定时间/六编辑待导出；保留道路patch与透明车体，不认证最终编辑质量 | [协议与组件图](v82/DRIVINGEDITOR_INSTANCE_EDITOR_20261013.md) · [状态](v82/DRIVINGEDITOR_INSTANCE_EDITOR_20261013.json) · [30k与预览证据](autoresearch/worldsim_v82/drivingeditor_instances_20261013/r1/final30k_partial_preview_20261014/) · [评价工程故障](research_failures/entries/V82-F04.md) |
| WS-V82-DRIVINGEDITOR-GN11-GATE-OTHER-SCENES-20261013 / r1 | 原四臂passed gate；GMC与红车GN11均完整30k/三节点/49帧深色页与实际分层、固定时间复核完成；总180k，仅两追加场景、无同scene C00。保留shadow/静态时变/固定时间局部伪影；18节点stat/header通过但完整恢复未测；3090仅容量初筛 | [红车结果与组件图](v82/DRIVINGEDITOR_RED_GN11_30K_RESULTS.md) · [GMC结果](v82/DRIVINGEDITOR_GMC_GN11_30K_RESULTS.md) · [规则和终态](v82/DRIVINGEDITOR_FOLLOWUP_20261013.json) · [最终证据](autoresearch/worldsim_v82/drivingeditor_followup_20261013/r1/final_followup_20261013/) |
| WS-V82-DRIVINGEDITOR-HYBRID30K-20261012 / r1 | 固定四臂各30k全部完成；12节点、30000配对步、FP32六指标复算通过；全49真实深色HTML，GN11全图+0.3254/车体−0.1287dB，保留连续局部车体代价；完整观测显存峰6.902GiB仅3090容量初筛 | [结果与组件图](v82/DRIVINGEDITOR_FOUR_ARM_30K_RESULTS.md) · [终态证据](autoresearch/worldsim_v82/drivingeditor_hybrid30k_20261012/r1/final_four_arm_20261013/) · [协议](v82/DRIVINGEDITOR_HYBRID30K_PLAN.md) |
| WS-V82-DRIVINGEDITOR-SV-20261012 / r1 | 用户重新授权继续DrivingEditor；新SV联合臂CPU源码准备，真实GPU训练0步；同30k起点与已有B1/S/V对照，保留车体及整体代价 | [组件图和固定协议](v82/DRIVINGEDITOR_SV_RESUME.md) · [准备工具](../scripts/worldsim_v82/drivingeditor_debug/resume_sv_20261012/) |
| WS-V82-DRIVINGEDITOR-OPACITY-FAILURE-20261012 / r1 | 工程failure与后续默认规则登记；依据既有B1/B2/V/S，新增GPU实验0，不修改历史receipt | [V82-F01](research_failures/entries/V82-F01.md) · [默认完整监督](v82/DRIVINGEDITOR_OPACITY_DEFAULTS.md) |
| WS-V82-DRIVINGEDITOR-DEBUG-HANDOFF-20261012 / r1 | 纯证据/代码交接，无新增实验。用户停止研究、自动化PAUSED、未关机；49帧B1/B2/V/S 30k→32k均完成，V/S静态道路改善但composite及actor有代价，完整debug与paper复现未完成；保留reset、depth、SGCM、temporal、初始化/M-detector/shadow审计 | [组件图、交接与边界](v82/DRIVINGEDITOR_DEBUG_HANDOFF.md) · [轻量结果](v82/DRIVINGEDITOR_DEBUG_HANDOFF.json) · [证据与恢复目录](autoresearch/worldsim_v82/drivingeditor_debug_20261012/r1/) |
| WS-V81-DGGT-WAYMO-INFERENCE-20261011 / r1 | 定时任务已删除。四帧Alpha精确配对仅小幅提亮；首帧五层校准0差、25+3图独立审核，静态缺连续道路、动态目标主体删后消失、白底暴露低覆盖；官方公开编辑亦有伪影，建议作为重建/速度对照而非高保真编辑主线，不外推整个前馈方法 | [流程、组件图与证据](v81/DGGT_WAYMO_INFERENCE_R1.md) · [轻量结果](v81/DGGT_WAYMO_INFERENCE_R1.json) |
| WS-V81-STORAGE-20261010 / r1 | 授权清理释放105.95GB；旧优化器退役、推理权重保留；当前P1继续运行 | [清单与恢复边界](v81/STORAGE_CLEANUP_20261010.md) · [实测](v81/STORAGE_CLEANUP_20261010.json) |
| WS-V81-SEEN-TO-SCENE-P1-20261009 / r1 | 用户暂停并转DGGT；最新完整14000已验证保留，最后日志14386，386尾部更新未落盘；父子退出、GPU释放，禁止自动续训/清理。最新已审结果仍12500六窗，旧20000计划停用 | [周期与暂停记录](v81/P1_REVIEW_CYCLES_R1.md)、[7500传播评估](v81/P1_STEP7500_EVALUATION_R1.md)、[协议](v81/YOUTUBE_VOS_P1_R1.md) |
| WS-V81-SEEN-TO-SCENE-20261009 / r1 | 原始nuScenes 6 train+2 val/200连续帧；两步真实优化+checkpoint恢复、独立val 25帧生成完成；显存/推理mask维度工程修复，18审核视频，非P1指标复现 | [协议与证据](v81/NUSCENES_P0_R1.md) · [实测](v81/P0_R1_RESULTS.json) |
| WS-V81-SEEN-TO-SCENE-20261009 / r0 | v7.7继承分支；Seen-to-Scene方法核对，CPU数据与传播原语准备；真实训练0步／推理0窗 | [报告](v81/SEEN_TO_SCENE_P0.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r53 | SAM3 ModelScope权重与真实轮廓CPU入口；旧矩形接口排查，推理0窗/训练0步 | [报告](v77/REAL_INSTANCE_MASK_R53.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r52 | R001原生主干3次64步；best1全尺寸回退，矩形proxy/伪标签全部退役，仅保留失败诊断 | [报告](v77/SINGLE_CASE_FINETUNE_R52.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r51 | 52景72例官方/r46/r47对照；104新窗，AI六列抽帧评分，504视频解码；训练0 | [报告](v77/REAL_DELETE_NATIVE_R51.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r50 | 20景40个固定真实DELETE完成；2例SAM吞邻车拒绝；独立f05结构粗分类及5.6-sol四列小数评分，训练0 | [报告](v77/REAL_DELETE_STRUCTURE_R50.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r49 | 实例/位置软绑定；64步/20新窗；两阶段5.6 Sol直接看图未见稳定升级；保留r46，GPU已空 | [报告](v77/TARGET_PROTECTED_SPATIAL_BINDING_R49.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r48 | 同指令消融；128步/20新窗；指定5.6 Sol独立图像review，保留r46；人工待评 | [报告](v77/TARGET_PROTECTED_SHORT_CYCLE_R48.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r47 | RGB/BEV条件接口；320步、48新窗＋12基线；合成条件增量，真实固定帧局部改善但仍失败；待人工 | [报告](v77/TARGET_PROTECTED_MULTI_PRIOR_R47.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r46 | SDK时间修复；160步、25新窗＋11复用，GPU已停 | [报告](v77/TARGET_PROTECTED_ONUQ_TIME_FIX_R46.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r45 | 160步、32窗；时间语义bug中止，保留旧结果 | [报告](v77/TARGET_PROTECTED_ONUQ_ADAPTER_R45.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r44 | 显式主B必要关系前置；4固定失败候选提前拦3，Q060保留；4测试通过，新数据／模型收益0 | [记录](autoresearch/worldsim_v77/target_protected_20260929/r44/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r43 | 取消固定16m距离代理后6个新scene满足元数据过程；保留全部实际空间门槛并前置到SAM之前；有界来源对照已完成；4候选独立QA为0/0/1/0，均未准入；新训练0 | [记录](autoresearch/worldsim_v77/target_protected_20260929/r43/progress.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r42 | 取消每scene前三截断后440→612窗口；原440及r41过滤逐条重现，但固定过程筛选仍0来源；停止将截断作为主因；新训练0 | [记录](autoresearch/worldsim_v77/target_protected_20260929/r42/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r41 | 旧440候选池中静止清楚B的7条可解析窗口，相机三秒行程均不足1m；固定视差过程筛选0来源，不提RGB/不放宽阈值；新增训练0 | [收口/状态](autoresearch/worldsim_v77/target_protected_20260929/r41/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r40 | 完成固定23例提示帧对照：{"nonvehicle_or_incomplete_protection": 8, "instance_identity_or_visibility_uncertain": 6, "insufficient_actual_occlusion": 1, "insufficient_other_frame_evidence": 2, "static_foreground": 1, "ordinary_background": 3, "actual_size": 2}；新增训练0 | [收口/状态](autoresearch/worldsim_v77/target_protected_20260929/r40/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r39 | 真实过去2秒位姿作A的20次候选尝试，2条空间可行，分别缺完整几何/其他帧证据，0准入；新增训练0 | [收口/状态](autoresearch/worldsim_v77/target_protected_20260929/r39/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r38 | 21空间轨迹/6scene，补齐39实例评价标签后仅3条同scene普通背景技术候选；冻结代表S016独立QA0，未准入；新增训练0 | [收口/状态](autoresearch/worldsim_v77/target_protected_20260929/r38/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r37 | 新18scene预登记后15scene/450帧可用；有序抽样与多地图分派修复，17条SAM轨迹15条技术通过；新增训练0 | [收口/状态](autoresearch/worldsim_v77/target_protected_20260929/r37/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r36 | 合法轮廓反证数值改善，但Q046仍QA1且损失正确投影；不推广、不调网格；训练0 | [收口](autoresearch/worldsim_v77/target_protected_20260929/r36/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r35 | 150投影拒绝中0例仅由水平截边导致；不放宽ego/尺度约束；训练0 | [收口](autoresearch/worldsim_v77/target_protected_20260929/r35/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r34 | Q046主B身份可用、邻车边缘溢出，条件1；修复审核图纵横比；训练0 | [收口](autoresearch/worldsim_v77/target_protected_20260929/r34/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r33 | 372固定静止A解只得同scene P001，独立QA0，停止同批位置搜索；训练0 | [收口](autoresearch/worldsim_v77/target_protected_20260929/r33/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r32 | 同87轨迹技术1→3；Q046输入QA2，Q035因小而模糊QA0；旧Q060保留；训练0 | [收口](autoresearch/worldsim_v77/target_protected_20260929/r32/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r31 | 同87候选拆分主显露B与轻触邻车，定位旧门槛语义错误；训练0 | [收口](autoresearch/worldsim_v77/target_protected_20260929/r31/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r30 | 同87轨迹20帧质量控制，仅增1未准入候选，不全局推广 | [收口](autoresearch/worldsim_v77/target_protected_20260929/r30/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r29 | Q060最终H遮后合法状态，30帧独立条件QA2；训练0步 | [收口](autoresearch/worldsim_v77/target_protected_20260929/r29/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r28 | 固定87候选补实例标签，1条输入QA2；修复首因与位姿元数据 | [收口](autoresearch/worldsim_v77/target_protected_20260929/r28/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r27 | 43条车道长度拒绝的拓扑/观测地面对照；实际轮廓仍遇未核验实例，训练0 | [报告](v77/TARGET_PROTECTED_VISIBLE_INPUT_R23_R27.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r26 | 8真实DEV×2臂；可见洞裁减导致A048/A034/A061退化，不推广，48视频验证 | [报告](v77/TARGET_PROTECTED_VISIBLE_INPUT_R23_R27.md) · [固定帧观察](autoresearch/worldsim_v77/target_protected_20260929/r26/assistant_output_review.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r25 | 3例输入90帧合同与独立AI2；不等于下游通过，12视频验证 | [报告](v77/TARGET_PROTECTED_VISIBLE_INPUT_R23_R27.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r24 | 空间Adapter30帧零等价/梯度；稀疏证据缩放丢失修复，训练0 | [报告](v77/TARGET_PROTECTED_VISIBLE_INPUT_R23_R27.md) · [探针](autoresearch/worldsim_v77/target_protected_20260929/r24/resampling_fixed/result.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r23 | 固定61scene/1830帧只1普通背景候选，reveal0；50条配方未形成，训练0 | [报告](v77/TARGET_PROTECTED_VISIBLE_INPUT_R23_R27.md) · [分母](autoresearch/worldsim_v77/target_protected_20260929/r23/factory_summary.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r22 | 遮后输入的actor-state合法性／可用性探针；不训练、不启surfel | [预案](autoresearch/worldsim_v77/target_protected_20260929/r22/plan.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r21 | 入口修复、去重与单次20/30帧工程探针；简单actor-state先于surfel | [预案](autoresearch/worldsim_v77/target_protected_20260929/r21/plan.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r20 | 两例四窗零训练舍入对照；未复现P019新增车，停止该工程诊断 | [诊断与证据](v77/TARGET_PROTECTED_ENGINEERING_AUDIT_R19.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r19 | 610帧合同；GT硬裁漏目标、初始化舍入、4train＋1val重复；CPU修复与人工记录 | [诊断与证据](v77/TARGET_PROTECTED_ENGINEERING_AUDIT_R19.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r18 | 160步完成／100步保护项，用户要求0新评价窗时停止；权重保留、效果未知 | [诊断与证据](v77/TARGET_PROTECTED_ENGINEERING_AUDIT_R19.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r17 | 训练未传B，87步工程中止；非有效三项损失对照，全部保留 | [纠正](autoresearch/worldsim_v77/target_protected_20260929/r17/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r16 | 40来源1200曝光；10独立AI2三秒候选、40视频交付；val扫过0、训练0 | [报告](v77/TARGET_PROTECTED_LONG_DATA_R16.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r15 | 相对合法路径，12独立AI2；6train扫过/4world、val扫过0，训练0 | [报告](v77/TARGET_PROTECTED_PATH_PROCESS_R15.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r14 | 同80张量/160步时间更新；新GT改善，真实8DEV无稳定收益，228视频验收 | [报告](v77/TARGET_PROTECTED_TEMPORAL_SCOPE_R14.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r13 | 同r7固定CFG1：10窗完成，P006额外生车/误差增加，真实无跨例收益；60视频交付，不推广 | [报告](v77/TARGET_PROTECTED_SAMPLING_R13.md) · [收口](autoresearch/worldsim_v77/target_protected_20260929/r13/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r12 | 同世界真实轨迹平移32来源0候选，raw地面修复未改善产量，训练0并停止该搜索 | [记录](autoresearch/worldsim_v77/target_protected_20260929/r12/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r11 | 新过程来源32世界，端点拟合0候选；保留拒绝、训练0，停止中点放置搜索 | [零产出](autoresearch/worldsim_v77/target_protected_20260929/r11/closeout.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r10 | 50train/25world，4扫过/3world，同80张量160步；19例四臂76窗与278视频交付；有限过程结果不推广 | [报告](v77/TARGET_PROTECTED_TEMPORAL_CONTROL_R10.md) · [结果](autoresearch/worldsim_v77/target_protected_20260929/r10/results_summary.json) · [审核](autoresearch/worldsim_v77/target_protected_20260929/r10/review_link.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r9 | 实测r7/r8扫过0；22候选18通过；覆盖缺额按预案训练0步，保留全部反例 | [计划与图](autoresearch/worldsim_v77/target_protected_20260929/r9/plan.md) · [独立QA](autoresearch/worldsim_v77/target_protected_20260929/r9/independent_data_reviews.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r8 | 50train/25scene/max3；同80张量160步，7合成+8真实三臂45窗完成；对r7洞MAE−1.05%、保护车+4.78%，真实固定帧未见明确迁移收益；不推广 | [报告](v77/TARGET_PROTECTED_DATA_CONTROL_R8.md) · [结果](autoresearch/worldsim_v77/target_protected_20260929/r8/results_summary.json) · [审核](autoresearch/worldsim_v77/target_protected_20260929/r8/review_link.md) |
| WS-V77-TARGET-PROTECTED-20260929 / r7 | 查r6训练缺106目标encoder；严格恢复，同80张量160步修复；数据/模块科学结论重新建立 | [报告](v77/TARGET_PROTECTED_DIAGNOSIS_R7.md) · [证据](autoresearch/worldsim_v77/target_protected_20260929/r7/diagnosis_summary.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r6 | 52技术AI2例/48train+4val；原结构80张量160步；4留出保护车MAE均变差，原模型保留；8有效任务+1空窗 | [报告](v77/TARGET_PROTECTED_FINETUNE_R6.md) · [证据](autoresearch/worldsim_v77/target_protected_20260929/r6/pilot_summary.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r5 | CPU连续规划4scene/40帧/16视频；精确准入4例waiting，推理/训练0 | [报告](v77/TARGET_PROTECTED_CPU_R5.md) · [证据](autoresearch/worldsim_v77/target_protected_20260929/r5/summary.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r4 | CPU固定10帧29/32；几何预案4例；SAM2队列4实例，未推理/训练 | [报告](v77/TARGET_PROTECTED_CPU_R4.md) · [证据](autoresearch/worldsim_v77/target_protected_20260929/r4/summary.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r3 | 连续来源3段；新合成24例/5场景；独立{'pass': 24}；训练0 | [GPU造数报告](v77/TARGET_PROTECTED_GPU_R3.md) · [证据](autoresearch/worldsim_v77/target_protected_20260929/r3/summary.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r2 | 37例训练输入重评{'train_usable_pending_human': 27, 'uncertain': 9, 'reject': 1}；630帧RGB泄漏0；2实例4视图待GPU；训练0 | [CPU合同与造数入口](v77/TARGET_PROTECTED_CPU_R2.md) · [证据](autoresearch/worldsim_v77/target_protected_20260929/r2/summary.json) |
| WS-V77-TARGET-PROTECTED-20260929 / r1 | 49合成case/11个receiver scene；独立{'reject': 7, 'pass': 28, 'uncertain': 14}，仅通过例人工逐帧全检；密集类缺额、零训练 | [GPU试产](v77/TARGET_PROTECTED_GPU.md) · [CPU来源](v77/TARGET_PROTECTED_CPU.md) · [质量协议v2](v77/TARGET_PROTECTED_QUALITY.md) |
| WS-V77-DELETE-AUDIT-20260928 / r1 | 45 val scene/70单车DELETE，280视频已交付；用户CSV已归档，human_score 0/1/2/未填=26/26/15/3；原助手抽帧观察保留 | [用户视频评分](v77/DELETE_AUDIT_USER_REVIEW.md) · [最终工程结果](v77/DELETE_AUDIT_RESULTS.md) |
| WS-V77-NINE-FULL-20260928 / r1 | 九例统一r30迁移配置完整DELETE完成，待用户视频审核；无训练/逐例修补 | [报告](v77/NINE_FULL_RESULTS.md) · [证据](autoresearch/worldsim_v77/nine_full_20260928/review_link.md) |
| WS-V77-EXPAND-EDIT-20260928 / r1–r7 | 固定新增六例，五例30帧生成/一例输入停止；r30回接Ω、INSERT、原位/接地控制，MOVE未放行；78监督候选、零训练 | [报告与组件图](v77/EXPANSION_EDIT_CHECKPOINT.md)、[登记/证据](autoresearch/worldsim_v77/expand_edit_20260928/review_link.md) |
| WS-V77-HYBRID-BG-20260927 / r36–r41 | 实测道路算子与后向证据控制；固定邻车修复车型、PBR失败停止，保留r18/r21 | [资产与证据报告](v77/HYBRID_RETAINED_ASSET.md)、[登记/观察](autoresearch/worldsim_v77/hybrid_bg_20260927/retained_asset/review_link.md) |
| WS-V77-HYBRID-BG-20260927 / r30–r35 | 首窗范围/羽化/邻车保护改善，长时序与来源几何反例；实际28帧 | [时序报告](v77/HYBRID_THIRD_TEMPORAL.md)、[证据](autoresearch/worldsim_v77/hybrid_bg_20260927/temporal_review/review_link.md) |
| WS-V77-HYBRID-BG-20260927 / r25–r29 | 第三例矩形条件改善；路面支撑与Poisson写回反例；保留r18/r28 | [第三例报告](v77/HYBRID_THIRD_SCENE.md)、[实际证据](autoresearch/worldsim_v77/hybrid_bg_20260927/third_scene/review_link.md) |
| WS-V77-HYBRID-BG-20260927 / r23–r24 | 可见对象2倍尺度与实际DELETE逐帧外观条件；保留r18，明确第三例协议 | [外观控制报告](v77/HYBRID_APPEARANCE_CONTROLS.md)、[实际输入与结果](autoresearch/worldsim_v77/hybrid_bg_20260927/appearance_controls/review_link.md) |
| WS-V77-HYBRID-BG-20260927 / r19–r22 | 保留用户优选r18；真实围栏来源失败控制、局部alpha写回与后续两个时间窗 | [修复报告](v77/HYBRID_FENCE_WRITEBACK.md)、[用户评价/证据](autoresearch/worldsim_v77/hybrid_bg_20260927/fence_writeback/review_link.md) |
| WS-V77-HYBRID-BG-20260927 / r14–r18 | 邻车真实证据正控制、首帧条件拆解、SV3D中间图与对应视角锚点修复 | [条件报告](v77/HYBRID_NEIGHBOR_CONDITIONS.md)、[实际来源/重放验证](autoresearch/worldsim_v77/hybrid_bg_20260927/neighbor_conditions/evidence_validation.json) |
| WS-V77-HYBRID-BG-20260927 / r10–r13 | 纠正隐藏邻车判据；首帧matting失败；局部深度改善但真实支持不足 | [身份/证据报告](v77/HYBRID_IDENTITY_EVIDENCE.md)、[来源验证](autoresearch/worldsim_v77/hybrid_bg_20260927/identity_audit/evidence_validation.json) |
| WS-V77-HYBRID-BG-20260927 / r3–r9 | 分段捕获与上下文/写回控制；再生车减少，结构与前景残留未通过；持续目标未完成 | [分阶段报告](v77/HYBRID_STAGE_AUDIT.md)、[证据](autoresearch/worldsim_v77/hybrid_bg_20260927/stage_audit/summary.json) |
| WS-V77-HYBRID-BG-20260927 / r2 | 两scene三mask + factual evidence + DiffuEraser各30帧；再生车/残影失败，停止候选、不进入Ω；原默认保留 | [实测与architecture](v77/HYBRID_BACKGROUND_RESULTS.md)、[收口](autoresearch/worldsim_v77/hybrid_bg_20260927/r2/closeout.json) |
| WS-V77-HYBRID-BG-20260927 / r1 | DiffuEraser最小权重、独立环境与三mask CPU合同准备；零模型前向，等待用户GPU；两开发scene | [方案与architecture](v77/HYBRID_BACKGROUND_PREP.md)、[登记](autoresearch/worldsim_v77/hybrid_bg_20260927/registration.json) |
| WS-V77-DELETE-FULL-20260927 / r1 | 完整5s/10s六相机DELETE：24补景窗、150次Ω、181原GLB层；后向再生成车形、长序列漂移、错误遮挡独立留证；22视频，人工null | [协议与architecture](v77/DELETE_FULL.md)、[登记](autoresearch/worldsim_v77/delete_full_20260927/) |
| WS-V77-DRIVEEDITOR-COMPARE-20260927 / r1,r2 | 官方训练后deletion零训练，3次/30帧；0230扩大mask失败、唯一范围控制去掉主要车形残影；0255直接改善；原生/合成/失败/标注11视频，人工null | [实测与architecture](v77/DRIVEEDITOR_RESULTS.md)、[登记](v77/DRIVEEDITOR_RUN.md)、[证据](autoresearch/worldsim_v77/driveeditor_run_20260927/)、[V77-F02](research_failures/entries/V77-F02.md) |
| WS-V77-DRIVEEDITOR-ASSESS-20260926 / r1 | 用户指定DriveEditor补景评估；官方deletion/blank数据分支核对、20帧CPU mask预检、checkpoint缺失确认；无生成/训练，优先现成权重再决定数据适配 | [评估与architecture](v77/DRIVEEDITOR_ASSESSMENT.md)、[预检证据](autoresearch/worldsim_v77/driveeditor_assess_20260926/) |
| WS-V77-PIPELINE-R3-20260926 / r1 | 131/181帧×6相机背景观测检查；0230悬浮GT框产生168个假可见核心查询，贴地后0；两例联合背景候选均0，停止伪观测复制；零模型前向、12测试、人工null | [报告与architecture](v77/PIPELINE_R3.md)、[run证据](autoresearch/worldsim_v77/pipeline_r3_20260926/)、[V77-F02](research_failures/entries/V77-F02.md) |
| WS-V77-PIPELINE-R2-20260926 / r1 | 静态LiDAR补充命令拒绝：0255旧2m及前移2m均100/100帧有静态占据；两路原RGB/mask冻结，196帧ProPainter长上下文仍留主要残影；零训练，六段完整原时间窗视频，人工null | [报告与architecture](v77/PIPELINE_R2.md)、[run证据](autoresearch/worldsim_v77/pipeline_r2_20260926/)、[V77-F02](research_failures/entries/V77-F02.md) |
| WS-V77-ACTOR-COMMAND-AUDIT-20260926 / r1 | 两目标完整50/100帧指令扫掠检查；0230碰邻车且车头反向，0255最小8.4cm、投影/缩放纠错；撤回资产失败/路线关闭归因，零新模型前向，人工null | [审计与architecture](v77/ACTOR_COMMAND_AUDIT.md)、[新run证据](autoresearch/worldsim_v77/actor_command_audit_20260926/)、[V77-F02更正](research_failures/entries/V77-F02.md) |
| WS-V77-EXPLICIT-POC-20260926 / r1 | 两开发场景 SAM2/ProPainter/冻结Ω背景/官方 Hunyuan3D-2.1 单图GLB；各10时刻×6相机、20次新增Ω前向、零训练；背景残影独立保留；旧资产失败/关闭归因经后续指令与放置审计撤回，人工null | [报告与architecture](v77/EXPLICIT_POC.md)、[run轻量证据](autoresearch/worldsim_v77/explicit_poc_20260926/)、[V77-F02](research_failures/entries/V77-F02.md) |
| WS-V77-VIDEO-REVIEW-20260926 / r1 | 用户要求人眼时序复核：三个完整连续场景191/196/196帧，六相机，原始/factual/固定2m平移九视频；新增574冻结前向、复用9时刻，零训练；人工判定空白 | [视频合同与architecture](v77/VIDEO_REVIEW.md)、[逐帧轻量证据](autoresearch/worldsim_v77/video_review_20260926/) |
| WS-V77-P0-24ACTOR-20260926 / r1 | 3场景24固定对象，冻结Ω六相机；预测相机与GT标定/背景尺度两读出，解析编辑672次检查、630次非空；完整评价采用纠错后的evaluation_v2 | [结果与architecture](v77/P0_RESULTS.md)、[登记/指标/来源](autoresearch/worldsim_v77/p0_20260926/)、[V77-F01](research_failures/entries/V77-F01.md) |
| WS-V77-P0-TEMPORAL-20260926 / r1 | 原24对象的0/20/40帧GT规范坐标并集，新增6次冻结前向，336次非空编辑；召回随并集不下降，缺面/重影仍在；后验开发控制 | [三时刻控制与边界](v77/P0_RESULTS.md)、[完整逐对象指标](autoresearch/worldsim_v77/p0_20260926/metrics_temporal.json) |
| WS-V77-BOOTSTRAP-20260926 | 从V7.6收口建立v77；VGGT系列重建基座、冻结Ω零训练结构化编辑协议及权重准备，P0实验未运行 | [P0协议与architecture](v77/P0_PROTOCOL.md)、[checkpoint来源与检查](v77/checkpoint_manifest.json) |
| WS-V76-CLOSEOUT-20260926 | 用户关闭V7.6：当前HUGSIM/VAD-GS对象资产不足以支撑高保真编辑；保留baseline，后续重建基座使用VGGT系列 | [收口与architecture](v76/CLOSEOUT.md)、[V76-F03](research_failures/entries/V76-F03.md) |
| VADGS-P0R1-000-TEST-30000 / 20260926 | 30k官方75视图25.2378/0.8028/0.1717；Camera5共61视图单列；横移actor变换断言失败，未完成且不再续跑 | [最终记录](v76/CLOSEOUT.md)、[原始指标与状态副本](autoresearch/worldsim_v76/closeout_20260926/) |
| VADGS-P0R1-000-TEST-16000 / 20260926 | 同一75官方test：22.8532 / 0.7496 / 0.2303；保存张量与75张原始RGB/depth/acc均有限，继续30k | [执行报告](v76/P0R1_EXECUTION.md)、[指标/图像/有限值审核](autoresearch/worldsim_v76/p0r1_exhaustive/official_test_16k/) |
| VADGS-BACKGROUND-COMPLETE-20260926 | 两场景各366背景SAM完成，732张逐一解码/编码与文件名核验，CPU进程退出；动态身份仍未准入 | [输入报告](v76/MATCHED_SCENE_PRIORS.md)、[文件清单/日志](autoresearch/worldsim_v76/matched-scene-priors/background-completion/) |
| VADGS-P0R1-000-TEST-8000 / 20260926 | 同一75官方test：22.7086/0.7520/0.2348，较4k三项改善；固定五相机图和9k日志风险留证，继续30k | [报告与architecture](v76/P0R1_EXECUTION.md)、[指标/图像/审核](autoresearch/worldsim_v76/p0r1_exhaustive/official_test_8k/) |
| VADGS-P0R1-000-GATE-4000 / 20260926 | 4k新权重75官方test：21.7392/0.7300/0.2727；六横移×32actor世界变换零变化；近树遮挡方向对照，工程通过但非30k结论 | [报告与architecture](v76/P0R1_EXECUTION.md)、[指标/图像/几何](autoresearch/worldsim_v76/p0r1_exhaustive/engineering_4k/) |
| VADGS-VISIBLE-SAM-CROSSFRAME-20260926 | 固定36视图47投影对象关联28个；可见公交车因truck检测漏标，唯一fallback扩展按停止规则收口，完整动态输入未准入 | [适配边界](v76/MATCHED_SCENE_PRIORS.md)、[全部结果与审核](autoresearch/worldsim_v76/matched-scene-priors/crossframe-gate/)、[V76-F02](research_failures/entries/V76-F02.md) |
| VADGS-P0R1-000-INITIALIZATION-CONTROL；VISIBLE-DETECTION-GATE-20260926 | 穷举完成并开始全新训练；15,475个COLMAP点的55,557条保存可见性边全部正确；同场景可见检测→SAM固定6正/4遮挡控制通过，未准入完整场景训练 | [初始化核验](v76/P0R1_EXECUTION.md)、[可见身份控制](v76/MATCHED_SCENE_PRIORS.md) |
| VADGS-MATCHED-PRIORS-20260926；SAM-OCCLUSION-20260926 | 两场景各366深度/法线，官方六视图验证编码；SAM固定12视图发现V76-F02遮挡身份错误，动态标签保留并退出训练入口 | [数据合同与architecture](v76/MATCHED_SCENE_PRIORS.md)、[生成代码与门禁证据](autoresearch/worldsim_v76/matched-scene-priors/)、[V76-F02](research_failures/entries/V76-F02.md) |
| VADGS-P0R1-000 / 20260926 | 修复track映射，独立exhaustive匹配/新初始化/从零30k；官方test与Camera5外推分开，有限自动队列和最终收口关机授权 | [执行记录与architecture](v76/P0R1_EXECUTION.md)、[配置与控制器](autoresearch/worldsim_v76/p0r1_exhaustive/) |
| VADGS-P0-000-COLMAP-AUDIT；TEST-16000 / 20260926 | 两项复现诊断：COLMAP <0.6px剩33,930/138,944点；官方时间test75视图22.7010/0.7486/0.2313；发现并修复V76-F01图像ID错绑，旧run停止并保留 | [复现审计与architecture](v76/P0_REPRODUCTION_AUDIT.md)、[证据与修复](autoresearch/worldsim_v76/reproduction-audit/)、[V76-F01](research_failures/entries/V76-F01.md) |
| VADGS-P0-000 / 早期诊断 | 官方nuScenes 000，VAD-GS从零训练；4k/8k几何及相机5外推；相机0的61帧是混合训练/留出对照。旧初始化后证实有工程错误，不作方法判决 | [V7.6工程记录与architecture](v76/P0_ENGINEERING.md)、[4k/8k数据](autoresearch/worldsim_v76/p0-8k-evidence.json) |
| WS-V75-OMNI-REVIEW-02 / 20260923-proposal-r9-all-approved | 24个10秒case获人工批准，6个ego、18个对象；获批清单与原始参考保留。r9批准快照不是新的OmniDreams生成成绩 | [V7.5 r9收尾与architecture](autoresearch/worldsim_v75/downstream_bench/r9-closeout/README.md)、[机器可读索引](autoresearch/worldsim_v75/downstream_bench/r9-closeout/summary.json) |
| WS-V75-FIVE-BASELINES-01 / 20260923-r1，HUGSIM r9 | 7场景ground/scene各30k与导出；24/24 case各100帧事实/反事实和自动指标；10Hz适配与两个场景质量风险单列；训练checkpoint后已退役 | [收尾数量、证据与恢复边界](autoresearch/worldsim_v75/downstream_bench/r9-closeout/README.md) |
| WS-V75-FIVE-BASELINES-01 / 20260923-r1，DriveEditor r9 | 18对象case原生10帧事实/反事实；11个完成10秒迭代反事实；6个ego接口不支持、7个对象迭代未完成，不合并分母 | [收尾](autoresearch/worldsim_v75/downstream_bench/r9-closeout/README.md)、[V75-F02](research_failures/entries/V75-F02.md) |
| V7.5 r9 证据保留 / 20260925 | 保留119个MP4、逐case指标、配置和两份人工评分工作簿，119/119哈希核验；旧模型、七场景checkpoint及中间输入退役，可用空间约141→378GiB | [保留与重建限制](autoresearch/worldsim_v75/downstream_bench/r9-closeout/README.md) |
| WS-V75-OMNI-REVIEW-02 / 20260923-proposal-r1至r7-insertion-review | 历史待审提案：r7替换INSERT-02/04/05，原始参考有视频，当时生成与评分留空。后续以r9获批清单为准，不将旧待审状态当现状 | [r7历史提案](autoresearch/worldsim_v75/downstream_bench/review-20260923/insertion-review-r7.md)、[r6历史提案](autoresearch/worldsim_v75/downstream_bench/review-20260923/human-feedback-r6.md) |
| WS-V75-DOWNSTREAM-FULL-01 / 20260923-r1 | 我们固定24case：OmniDreams 24对/48段3696帧，原始参考24段、自动读出与固定五帧AI初评；ReSim单卡chunk17+offload真实ego队列；三个pilot高斯重建输入准备。静帧诊断非闭环评测，人工null、六维无总分 | [记录与architecture](autoresearch/worldsim_v75/downstream_bench/full-20260923/README.md)、[轻量证据](autoresearch/worldsim_v75/downstream_bench/full-20260923/summary.json) |
| WS-V75-DOWNSTREAM-GPU-SMOKE-01 / 20260923-r1 | 单 RTX3090：OmniDreams ego 减速2×61帧，GaussianDWM QA兼容版1条合成回答，HUGSIM移除2×9帧×6相机；ReSim VAE OOM停止，StreetGS checkpoint缺失；工程 smoke，正式bench 0 case | [报告与architecture](autoresearch/worldsim_v75/downstream_bench/gpu-smoke-20260923/README.md)、[日志/结果](autoresearch/worldsim_v75/downstream_bench/gpu-smoke-20260923/summary.json) |
| WS-V75-DOWNSTREAM-CFBENCH-PREP-02 / 20260923-r1 | GPU-free 全量准备：24/24 CPU geometry pass、24张人工审阅图；ReSim/DriveEditor/GaussianDWM/HUGSIM 输入与公开资产物化；GaussianDWM loader 合同问题、DriveEditor reference mask 风险及 HUGSIM release 路径问题；10项本地测试与55项上游测试通过；0模型前向 | [设计、发现与边界](v75/DOWNSTREAM_COUNTERFACTUAL_BENCH.md)、[manifest/qualification/assets/env/preflight/plan](autoresearch/worldsim_v75/downstream_bench/) |
| WS-V75-DOWNSTREAM-CFBENCH-PREP-01 / 20260922-r1 | 下游导向 paired-edit pilot：四类各6个共24个候选；六模型能力/资源 registry、CPU preflight、fail-closed planner、六维无总分 evaluator；0模型调用 | [设计与边界](v75/DOWNSTREAM_COUNTERFACTUAL_BENCH.md)、[manifest/preflight/plan](autoresearch/worldsim_v75/downstream_bench/) |
| WS-STORAGE-OLD-RUNS-RETIRE-01 / 20260922-r1 | 历史研究脉络与产物退役；保留轻量证据、当前 V7.5 依赖核验；0 模型调用 | [清单与恢复边界](autoresearch/old_runs_retirement_20260922/README.md) |
| WS-V75-CF-DEFINITION-01 / 20260921-r1 | WorldSim反事实质量定义、参考层级与有限实验设计；0模型调用，非新科学结果 | [定义](v75/PROBLEM.md)、[评价协议](v75/COUNTERFACTUAL_EVALUATION.md)、[审阅图](autoresearch/worldsim_v75/counterfactual_definition/) |
| WS-V75-ACTOR-REMOVAL-QUALIFY-01；GENERATION-01 / 20260921-r2；r1 | 两个曝光开发源中冻结首个A遮挡B对象对；三状态×未编辑/移除共6段702帧；reference通过，类别先验残留候选 | [对象移除报告](v75/ACTOR_REMOVAL_COUNTERFACTUAL.md)、[轻量证据](autoresearch/worldsim_v75/actor_removal_counterfactual/summary.json) |
| WS-V75-ACTOR-REMOVAL-CONFIRM-SOURCES-01 / 20260921-r1 | 固定8个未曝光日志、每个一个+6.5s窗口；第5个首次通过后停止；24次CPU检测、0重建/生成 | [对象移除报告](v75/ACTOR_REMOVAL_COUNTERFACTUAL.md)、[来源结果](autoresearch/worldsim_v75/actor_removal_counterfactual/confirmation-source-result.json) |
| WS-V75-ACTOR-REMOVAL-CONFIRM-QUALIFY-01 / 20260921-r1,r2,r3 | r1/r2为raster前环境失败、0生成；r3复用同一单次DVGT，三状态raster通过，科学输入不变 | [工程与资格边界](v75/ACTOR_REMOVAL_COUNTERFACTUAL.md)、[资格摘要](autoresearch/worldsim_v75/actor_removal_counterfactual/confirmation-qualification-summary.json) |
| WS-V75-ACTOR-REMOVAL-CONFIRM-GENERATION-01 / 20260921-r1 | 独立源三状态×两编辑6段702帧；reference/DVGT/class均A=10/10、B=10/10，reference gate失败，禁止重建排名 | [对象移除报告](v75/ACTOR_REMOVAL_COUNTERFACTUAL.md)、[评价](autoresearch/worldsim_v75/actor_removal_counterfactual/confirmation-evaluation.json) |
| WS-V75-ACTOR-REMOVAL-ONSET-01 / 20260921-r1 | A从f=0状态缺失的单段117帧机制诊断；A仍10/10，支持initial-image anchor；无闭环 | [对象移除报告](v75/ACTOR_REMOVAL_COUNTERFACTUAL.md)、[机制评价](autoresearch/worldsim_v75/actor_removal_counterfactual/onset-evaluation.json) |
| WS-V75-ACTOR-REMOVAL-G1-SCREEN-01 / 20260921-r1 | 下一批8个未曝光日志的中远距/小占比输入窗口；第5个首次通过后停止，8次CPU检测、0重建/生成 | [显著性候选](v75/ACTOR_REMOVAL_COUNTERFACTUAL.md)、[来源摘要](autoresearch/worldsim_v75/actor_removal_counterfactual/g1-salience-screen.json) |
| WS-V75-ACTOR-REMOVAL-G1-QUALIFY-01；G1-GENERATION-01 / 20260921-r1 | reference raster通过；仅未编辑/移除2段234帧，A=10/10→7/10仍未通过G1，DVGT未准入 | [门控结果](v75/ACTOR_REMOVAL_COUNTERFACTUAL.md)、[评价](autoresearch/worldsim_v75/actor_removal_counterfactual/g1-reference-evaluation.json) |
| WS-V75-ACTOR-REMOVAL-G1-FAR-SCREEN-01 / 20260921-r1 | 下一批8个未曝光日志的远距小投影窗口；0个合格A→B对、0 detector/重建/生成，门槛未放宽 | [对象移除收口](v75/ACTOR_REMOVAL_COUNTERFACTUAL.md)、[空窗口](autoresearch/worldsim_v75/actor_removal_counterfactual/g1-far-screen.json) |
| WS-V75-ACTOR-SLOWDOWN-G1-QUALIFY-01；G1-GENERATION-01 / 20260921-r1 | OmniDreams中距来源未来0.5×减速；前5帧输入严格一致，reference-state未编辑/减速各1段，后段5/5服从编辑，G1通过 | [轨迹报告](v75/ACTOR_TRAJECTORY_COUNTERFACTUAL.md)、[主图](autoresearch/worldsim_v75/actor_trajectory_counterfactual/main-state-error-figure.png) |
| WS-V75-ACTOR-SLOWDOWN-STATE-QUALIFY-01 / 20260921-r1,r2；STATE-GENERATION-01 / r1 | r1在状态误差样本读出前缺iopath结束；r2同输入完成1次官方DVGT读出及三状态资格；同一个OmniDreams新增depth-shift/depth+shape未编辑与减速4段468帧，13.27m输入误差对应55.61/32.08px生成响应误差 | [完整结果](v75/ACTOR_TRAJECTORY_COUNTERFACTUAL.md)、[轻量摘要](autoresearch/worldsim_v75/actor_trajectory_counterfactual/summary.json) |
| WS-V75-ACTOR-SLOWDOWN-CONTROL-QUALIFY-01；CONTROL-G1-01；CONTROL-STATE-01 / 20260921-r1 | 复用独立小误差源与既有未编辑序列；同一个OmniDreams新增reference/depth-shift/depth+shape减速3段351帧，0.380m输入误差下生成响应未退化 | [正反对照](v75/ACTOR_TRAJECTORY_COUNTERFACTUAL.md)、[响应图](autoresearch/worldsim_v75/actor_trajectory_counterfactual/response-error-contrast.png) |
| WS-V75-ACTOR-SLOWDOWN-CONFIRM-SCREEN-01 / 20260921-r1,r2；CONFIRM-QUALIFY-01 / r1 | r1为投影/场景字段工程错误、0检测；r2同一8日志在第6个选首个目标、1次CPU检测；reference raster后段变化139/64/0/0/0，G0失败，0重建/生成且不替换来源 | [停止结论](v75/ACTOR_TRAJECTORY_COUNTERFACTUAL.md)、[来源结果](autoresearch/worldsim_v75/actor_trajectory_counterfactual/confirmation-screen.json) |
| WS-V75-VELOCITY-PRIOR-CONTROL-01 / 20260920-r1 | 两日志20流CPU回放、世界速度零均值普通控制；主项退化、未准入生成 | [收口与全部证据](autoresearch/worldsim_v75/velocity_prior_control/README.md) |
| WS-V75-QUALIFY-01 / 20260920-r1 | 官方接口契约与资源来源核对 | [问题协议](v75/PROBLEM.md)、[V75-F01](research_failures/entries/V75-F01.md) |
| WS-V75-PREFLIGHT-01 / 20260920-r1 | 环境、真实初帧与条件、输入编码和权重预检 | [运行准备](v75/PREFLIGHT.md)、[证据](autoresearch/worldsim_v75/preflight) |
| WS-V75-BASELINE-01 / 20260920-single3090-r1 | 单卡首段、完整clean及同seed完整重复；资源与视频核验 | [单卡基线](v75/BASELINE.md)、[证据](autoresearch/worldsim_v75/baseline) |
| WS-V75-LOCALIZE-01 / 20260920-r1 | 单目标±0.5m条件干预与恢复；两seed有限实验 | [定位实验](v75/LOCALIZATION.md) |
| WS-V75-COHORT-01；NATIVE-COHORT-01 / 20260920-r1 | 来源目录与访问核验、3开发+3保留冻结、三例原生clean | [原生样例基线](v75/NATIVE_COHORT.md) |
| WS-V75-AV2-BRIDGE-01 / 20260920-r1 | Argoverse显式三维条件适配、真实未来RGB与单卡clean | [输入桥接](v75/AV2_BRIDGE.md) |
| WS-V75-NATURAL-01；NATURAL-SOURCES-01 / 20260920-r1 | 旧目标参考排除；八日志冻结、四个清楚可见目标的DVGT距离读出与普通控制 | [自然状态读出](v75/NATURAL_STATE.md) |
| WS-V75-NATURAL-ROLLOUT-01 / 20260920-r1 | 一个自然残余发现候选的五组生成、真实视频检测与额外观测修复 | [生成比较](v75/NATURAL_STATE.md)、[证据](autoresearch/worldsim_v75/natural_state/) |
| WS-V75-NATURAL-ROLLOUT-01 / 20260920-seed43 | 同一自然候选、固定输入的四组随机性复核；三项对照与实际状态链条图 | [有限复核](v75/NATURAL_STATE.md)、[逐时刻结果](autoresearch/worldsim_v75/natural_state/replication/replication_result.json) |
| WS-V75-OBSERVATION-01 / 20260920-r1 | 已有视频的固定点观测、缺失支持与普通投影控制 | [观测边界](v75/NATURAL_STATE.md)、[结果](autoresearch/worldsim_v75/natural_state/observation/result.json) |
| WS-V75-CONFIRM-SOURCES-01 / 20260920-r1 | 四日志前瞻来源窗口；真实可观测性未通过，无模型推理 | [来源与排除](v75/NATURAL_STATE.md)、[记录](autoresearch/worldsim_v75/natural_state/observation/confirmation_visual_review.json) |
| WS-V75-VISIBLE-DEV-01 / 20260920-r1 | 四日志可见性前置、八候选两读出、完整排除与普通尺度控制 | [可见性窗口](v75/VISIBLE_COHORT.md) |
| WS-V75-VISIBLE-ROLLOUT-01 / 20260920-r1 | 一例四组生成、实际二维正反结果、条件刚体比较不合格 | [报告](v75/VISIBLE_COHORT.md)、[证据](autoresearch/worldsim_v75/visible_cohort/) |
| WS-V75-CLOSEDLOOP-CONTRACT-01 / 20260920-r1 | 真实场景39帧动作→相机→条件契约；无世界模型生成或策略结论 | [闭环接口](v75/CLOSED_LOOP.md) |
| WS-V75-FOLLOWING-BASELINE-01 / 20260920-r1；20260920-natural4 | 任务来源与真实RGB策略；两个通过、一个相机不可观测 | [反馈报告](v75/FOLLOWING_CLOSED_LOOP.md) |
| WS-V75-FOLLOWING-CLOSEDLOOP-01 / 20260920-r1 | 一任务四组真实生成反馈，468帧/60决策，普通尺度与参考修复 | [报告](v75/FOLLOWING_CLOSED_LOOP.md)、[证据](autoresearch/worldsim_v75/following/) |
| WS-V75-BRAKING-TASKS-01 / 20260920-r1 | 固定12日志48起点，9个记录减速窗口，原持续前车入口0合格 | [制动任务](v75/BRAKING_TASKS.md)、[分母](autoresearch/worldsim_v75/braking_tasks/task_sources.json) |
| WS-V75-BRAKING-INTERFACE-AUDIT-01 / 20260920-r1 | 一次事后真实RGB入口诊断，5次感知；距离/速度状态误差通过同一IDM抵消，无生成 | [报告](v75/BRAKING_TASKS.md)、[证据](autoresearch/worldsim_v75/braking_tasks/interface-audit/) |
| WS-V75-RASTER-POLICY-01；APPROACH-BASELINE-01 / 20260920-r1；20260920-association-r2 | 官方高程＋真实历史的普通基线；实际关联反例修复与保存输入回放 | [接近任务](v75/APPROACH_CLOSED_LOOP.md)、[工程证据](autoresearch/worldsim_v75/approach/) |
| WS-V75-APPROACH-CLOSEDLOOP-01；APPROACH-REFERENCE-01 / 20260920-r1；20260920-association-r2 | 5组585帧含原GT工程失败；最终四组完整反馈、一次DVGT与42点截止前参照，几何修正未稳定恢复动作 | [报告](v75/APPROACH_CLOSED_LOOP.md)、[四组结果](autoresearch/worldsim_v75/approach/comparison.json) |
| WS-V75-APPROACH-STATE-CONTROL-01 / 20260920-r1 | 四组CPU直接状态反馈；468帧旧轨迹精确复现、468帧新控制，几何响应与生成/策略接口边界 | [报告](v75/APPROACH_STATE_CONTROL.md)、[结果](autoresearch/worldsim_v75/approach_state_control/result.json) |
| WS-V75-IOU-ASSOCIATION-CONTROL-01 / 20260920-r1 | 原策略175次回放访问精确复现；固定IoU关联平均改善但额外制动恶化，未进入新生成 | [控制报告](v75/APPROACH_STATE_CONTROL.md)、[结果](autoresearch/worldsim_v75/approach_state_control/iou_control/result.json) |
| WS-V75-BRAKING-DEV2-01；APPROACH-BASELINE-02 / 20260920-r1 | 新有限6×3窗口18→2→1，真实35次检测与固定策略基线通过 | [任务发现](v75/BRAKING_TASKS.md)、[分母](autoresearch/worldsim_v75/approach_dev2/screen/result.json) |
| WS-V75-APPROACH-CLOSEDLOOP-02；APPROACH-RECONSTRUCTION-02；APPROACH-REFERENCE-02 / 20260920-r1 | 第二制动任务四组468帧反馈、1次DVGT与55点额外参照；保留自然误差影响小的好案例 | [接近任务](v75/APPROACH_CLOSED_LOOP.md)、[结果](autoresearch/worldsim_v75/approach_dev2/comparison.json) |
| WS-V75-APPROACH-STATE-CONTROL-02 / 20260920-r1 | 第二任务468帧旧动作精确回放与468帧直接状态控制；双任务统一对比图 | [接近任务](v75/APPROACH_CLOSED_LOOP.md)、[状态控制](autoresearch/worldsim_v75/approach_dev2/state_control/result.json) |
| WS-V75-TEMPORAL-STATE-AUDIT-01 / 20260920-r1 | 官方时间接口、两任务过去观测与静止/CV强控制；两组234帧精确复现、四组468帧新CPU反馈，无模型调用 | [时间状态范围](v75/APPROACH_CLOSED_LOOP.md#时间状态审计近静止任务的范围边界)、[证据](autoresearch/worldsim_v75/temporal_state_audit/result.json) |
| WS-V75-MOVING-FOLLOWING-SCREEN-01 / 20260920-r1 | 复用固定6日志18起点的真实运动跟车资格；18→15→2→1近静止→0，无模型调用，窗口关闭 | [任务覆盖边界](v75/BRAKING_TASKS.md#同一固定来源的真实运动跟车资格)、[完整分母](autoresearch/worldsim_v75/moving_following_screen/result.json) |
| WS-V75-SHAPE-PRIOR-AUDIT-01 / 20260920-r1 | 两任务五组普通形状/距离适配；1170帧CPU控制，目标GT形状移出拟合、额外LiDAR单列，0次新模型调用 | [形状输入边界](v75/APPROACH_CLOSED_LOOP.md#普通形状先验与生成闭环相近间距不保证相同制动)、[完整审计](autoresearch/worldsim_v75/shape_feedback/audit/result.json) |
| WS-V75-SHAPE-FEEDBACK-01 / 20260920-r1；20260920-conditioning-r2 | 首轮目录预检错误保留；两任务两普通形状导出共468帧实际反馈，936帧新旧精确回放；2.757/0.301m配对进度差、先验部分缓解非完整恢复 | [结果与真实对比图](v75/APPROACH_CLOSED_LOOP.md#四段实际生成反馈)、[结果](autoresearch/worldsim_v75/shape_feedback/comparison.json)、[完整来源](autoresearch/worldsim_v75/shape_feedback/provenance.json) |
| WS-V75-SHAPE-CONFIRM-01 / 20260920-r1 | 唯一额外seed43：两GT通过后四配对分支，702帧生成/精确回放；主候选2.757→−0.324m、三个判据反向而关闭；第二任务小效应由普通先验恢复 | [复核结论](v75/APPROACH_CLOSED_LOOP.md#唯一额外seed复核主候选反向小效应可由普通先验恢复)、[事前规则](autoresearch/worldsim_v75/shape_confirmation/protocol.json)、[完整比较](autoresearch/worldsim_v75/shape_confirmation/review/comparison.json) |
| WS-V75-DVGT-CONTRACT-01 / 20260920-r1 | 两个旧调用的CPU契约检查：官方像素、坐标代数、原生方向与已有PnP；0次模型调用 | [接口范围](v75/NATURAL_STATE.md#原生点图契约与有限时间上下文控制)、[结果](autoresearch/worldsim_v75/native_contract/single_frame_audit/result.json) |
| WS-V75-DVGT-TEMPORAL-CONTRACT-01 / 20260920-r1 | 两次固定3时刻2Hz前向；14视角13改善1退化，严重单帧方向错位大幅减轻，余差未通过原生使用筛查；0次生成 | [完整对比](v75/NATURAL_STATE.md#两次冻结的普通历史观测控制)、[事前协议](autoresearch/worldsim_v75/native_contract/protocol.json)、[结果](autoresearch/worldsim_v75/native_contract/result.json) |
| WS-V74-P0-* / 20260910 | 数据、资源与输入角色准备 | [P0](archive/2026-09/v74-0920/WORLDSIM_V74_P0_HANDOFF.md) |
| WS-V74-METHOD-TOURNAMENT-01 | H1 WEX / RIF / DCS 与强控制 | [结果](archive/2026-09/v74-0920/WORLDSIM_V7_4_RESULTS.md)、[失败](archive/2026-09/v74-0920/WORLDSIM_V7_4_FAILURES.md) |
| H2 CPU / GPU P1 | 数据与学习能力实验、实现关闭 | [CPU](archive/2026-09/v74-0920/WORLDSIM_V7_4_H2_CPU_HANDOFF.md)、[GPU](archive/2026-09/v74-0920/WORLDSIM_V7_4_H2_GPU_P1_REPORT.md) |
| WS-V74-H2-P15-01 / switching-margin-r1 | 失效轨迹审计 | [P1.5](archive/2026-09/v74-0920/WORLDSIM_V7_4_H2_P15_FORENSICS_REPORT.md) |
| WS-V74-H2-P16-01 / 20260913__physical-metric-r2 | 普通几何控制 | [P1.6](archive/2026-09/v74-0920/WORLDSIM_V7_4_H2_P16_DIAGNOSTIC_REPORT.md) |
| WS-V74-H2-REDISCOVERY-01 / 20260915-cpu-r1 | 旧案例 CPU 回放与来源核对 | [重新取证](archive/2026-09/v74-0920/WORLDSIM_V7_4_H2_FIRST_RETURN_REDISCOVERY.md) |
| WS-V74-MAINFIG-01 / 20260915-first-return-r1；SECONDARY-01 / 20260915-secondary-r1 | 4主模型48前向、第二批24前向及表面参照 | [官方模型主图](archive/2026-09/v74-0920/WORLDSIM_V7_4_MAIN_FIGURES.md) |
| WS-SIM-IMPACT-01 / 20260915-r1 | HUGSIM-LTF 与碰撞表示 | [报告](archive/2026-09/v74-0920/WORLDSIM_SIMULATION_IMPACT.md) |
| WS-SIM-LIDAR-01；INTERACTION-01 / 20260915-r1 | LiDAR、策略/PDM 与六日志交互 | [LiDAR](archive/2026-09/v74-0920/WORLDSIM_SIMULATION_LIDAR_IMPACT.md)、[交互](archive/2026-09/v74-0920/WORLDSIM_SIMULATION_INTERACTION_FINDINGS.md) |
| Pi3X 局部资产审计 | 路面修复未消除残余 | [因果审计](archive/2026-09/v74-0920/WORLDSIM_SIMULATION_PI3X_CAUSAL_AUDIT.md) |
| WS-SIM-NATIVE-CLOSEDLOOP-01 / scene0004-step030000-full1 | SplatAD完整预算、反馈与感知控制 | [完整预算](archive/2026-09/v74-0920/WORLDSIM_SIMULATION_FULL_BUDGET_PERCEPTION.md) |
| WS-SIM-FF-LOCAL-ASSET-01 / r2 | Ω 与 Pi3X 网格编辑、重新投射与检测 | [局部资产](archive/2026-09/v74-0920/WORLDSIM_SIMULATION_LOCAL_ASSET_CAUSAL_AUDIT.md) |
| WS-SIM-FF-COHORT-PERCEPTION-01 / 20260915-r1 | 82新增+20复用检测；全部分母 | [六日志](archive/2026-09/v74-0920/WORLDSIM_SIMULATION_SIX_LOG_PERCEPTION.md) |
| WS-SIM-FRESH-NATIVE-01 / 20260915-r1 | 16组真实驾驶基线/路线控制 | [新来源](archive/2026-09/v74-0920/WORLDSIM_SIMULATION_FRESH_BASELINE.md) |
| WS-SIM-SPARSE-NATIVE-CLOSEOUT-01 / 20260920-r1 | 导入缺 terminaltables；0/40前向；依赖任务跳过 | [终态与日志](autoresearch/worldsim_simimpact/closeout_20260920/README.md) |
| WS-V74-DOCS-CLEANUP-01 / 20260920 | 文档职责、旧 failure 检索与归档链接修复；无新实验 | [整理记录](archive/2026-09/v74-0920/CLEANUP.md) |

每个 run 的真实完成数量、配置、seed、数据角色、成本和失败边界以该报告及对应 manifest 为准。不同类型执行次数不合并为独立样本。更早版本的实验从[历史归档](archive/README.md)进入。

- `WS-V77-DELETE-REPAIR-20260927/r1`：三场景入口试验失败并回退；实际数量与边界见[报告](v77/DELETE_REPAIR.md)、[登记](autoresearch/worldsim_v77/delete_repair_20260927/registration.json)、[收口](autoresearch/worldsim_v77/delete_repair_20260927/closeout.json)。

- 2026-10-24 V4.2 CPU内部教师：固定道路方向高斯先验，49帧内部软目标和35648补点请求；9处整块撤源孔洞（5开发/4验证），验证核心MAE0.02330/PSNR27.725，开发MAE未胜简单插值；真实标签优先，GPU更新0。5项来源隔离/遮挡梯度检查通过；生成式仅调研与输入准备。参见V4.2 INTERIOR_ROAD_TEACHER.md；不宣称最终编辑质量通过。

- 同轮更严格1.7m撤源halo复核：算法参数未改；验证核心RGB MAE0.03152/PSNR26.015/高度MAE0.01197m，几何优于各向同性0.06969m而颜色差异小，开发颜色MAE仍较差。以此为主要CPU证据，旧非halo指标保留。

- WS-V82-GN11-V42-CONTROLLED-SMOKE-20261026：[199帧真实观测、独立编辑透射与FreeInpaint短程控制](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v42_20261024/controlled_smoke_20261026/EXPERIMENT_REPORT.md)；原生B/正式更新0；质量待人工评审。

- WS-V82-GN11-V42-C-MECHANISM-20261026：[历史误绑定：强透射版本归因](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v42_20261024/controlled_smoke_20261026/VISIBILITY_VARIANT_AUDIT.md)；零更新，10种固定状态×49帧，非重训消融。

- WS-V82-GN11-V42-SELECTED-C-MECHANISM-20261026：[用户选定保背景C的正确归因](../scripts/worldsim_v82/drivingeditor_shadow_rebuild_20261017/r15/gn11_stage1_v42_20261024/controlled_smoke_20261026/C_MECHANISM.md)；纠正前条C绑定，新增训练0，强透射仅保留为未选对照。

- WS-V82-PERSISTENT-WORLD-20261027：[4D编辑评测驱动研究](autoresearch/persistent_world_20261027/PLAN.md)；阶段二按场景交错30K训练与多操作诊断，CPU准备异步，5K保存、多编辑复用；质量未接受，周剩余<20%快速保存关机。

- WS-V43-JOINT-DIRECTION-R4-20261030：[联合分解方向、机制上界及环境固定控制](autoresearch/v43_ownership_20261028/joint_direction_r4_20261030/index.html)；design-only，新增训练/渲染0，机制实验待执行。

- WS-V43-WORLD-GT-PROTOCOL-R5-20261030：[世界表面GT、真实重建污染与部署输入隔离](autoresearch/v43_ownership_20261028/gt_protocol_r5_20261030/index.html)；R5设计修订，文档生成训练/场景渲染0，M1/M2为真值辅助参考。
- WS-V43-SIM-RECON-M0-20261030：[最小普通场景实际重建与独立参考核验](autoresearch/v43_ownership_20261028/sim_mechanism_20261030/index.html)；具体状态、预算和边界以该报告及运行记录为准。

- WS-V43-SIM-M1-M2-20261030：[真值辅助归属与同集合表示修复实际对照](autoresearch/v43_ownership_20261028/sim_m1m2_20261030/index.html)；3关键帧、1留出相机、两臂各200步局部拟合；有限删除收益，未编辑/横移仍失败，不是数学上界或泛化证明。

- WS-V43-SIM-SOURCE-EVIDENCE-20261030：[删后来源与同世界观测控制](autoresearch/v43_ownership_20261028/source_evidence_20261030/index.html)；全行αT、16观测回查、固定旧模型桥接及新观测10K重建。区分选点、表示与观测缺口；不将旧M1/M2实现失败推广为方向失败。

- WS-V43-CASE15-ISOLATION-20261101-R1：[15例机制隔离、CPU证据与剩余待办](autoresearch/v43_ownership_20261028/case15_isolation_20261101/index.html)；735源case-frame、588完整G case-frame、复用24原生浮点记录、147候选mask；新增训练/GPU查询0。输入与资源见同目录run_contract.json，正式资格仍unknown。

- `scene008_a37_C2_20261103_r1` — [冻结PVD补全＋局部优化1k，未超过身份10k＋道路1k基线](autoresearch/scene008_a37_C2_20261103/result_report.html)：a6可见域误差与完整重建均未过门槛，完整状态/49帧/成像阻挡诊断保留。

2026-11-05，Scene008完成三组实测表面薄壳/贡献登记成对接管。两套规则均未通过，216分支重放及独立审计通过；全部登记行mixed且法线范围近2–3m，下一步先区分深度层。保留父资产，AutoDL开机。[实验与代码](autoresearch/scene008_a6_coupled_handoff_20261105/README.md)。

2026-11-05，Scene008完成近/同/远物理法向支撑9个对照，0个通过全部方法验收；324个保存指标重放及81条实际选择状态重载。物理支撑位置与原生中心排序深度需区分。AutoDL保持开机。[实验与代码](autoresearch/scene008_a6_layered_handoff_20261105/README.md)。

2026-11-05，Scene008完整下部C/CM资格与剂量匹配五臂验证未采用；mode增量很小，raw97略超累计outside预算。预检显示corridor仅覆盖7.97%原生前方责任；1502个双侧观测候选覆盖40.26%，转向完整重表达无退役控制。[实验/预检/下一步合同](autoresearch/scene008_a6_depth_consistency_20261105/README.md)。


2026-11-05，Scene008旧裁剪分支收尾，转向单一完整a6资产。完整2048 PVD固定几何＋BUILD可见RGB拟合，原生a6退出成像，49帧保存重载和统一遮挡验证通过；画质未验收，native/new黑底RGB .01873/.04951，空间与SH容量差异待独立拆分。AutoDL保持开机。[报告、完整资产与下一合同](autoresearch/scene008_a6_complete_asset_20261105/README.md)。


2026-11-05，Scene008完整单一资产完成材质/统一采样/实测法向校正三组49帧对照。M1受限SH3小幅增益，M2全车细采样RGB .04951→.03812、深度 .32646→.27498m；M3仅234中心支持，深度微改善但RGB略差。路面接缝已在1K道路插入中存在，全图冷色主要继承原图/native。AutoDL保持开机。[报告、资产与复核](autoresearch/scene008_a6_asset_controls_20261105/README.md)。

- `scene008_local_blue_road_seam_20261105_r1`：[局部偏蓝和道路颜色边界的49帧冻结诊断](autoresearch/scene008_local_colour_diag_20261105/index.html)；三帧删车与覆盖权重参考替换补充来源归因，训练更新0，修复收益未验证；failure_ledger_delta=none。


2026-11-05，Scene008车辆先验输入输出审计：PVD只输出XYZ，M2的10557/18432点无RGB损失支持，低于全199帧实测最低高度的8178/8407点保持全局蓝灰回退色；原图、单位、坐标、颜色解码链未发现确定bug。完成4x1000步冻结几何输入敏感性及同输入复现对照；PVCNN数值非逐位确定，结果不采用。资产新增显式外观来源合同，三帧黑底/街景渲染不变。暂不训练、不启动道路分支、AutoDL保持开机。[报告与证据](autoresearch/scene008_a6_io_audit_20261105/README.md)。


2026-11-05，Scene008道路先验前置诊断与计划完成：raw137独立720px道路alpha0，主要因旧road envelope不到目标world范围；295可信query中294在raw154–175有真实FRONT见证，优先实测恢复。当前199仅FRONT，未证明全相机nevervisible。M2冻结，未修路/训练，AutoDL开机。[报告与下一阶段合同](autoresearch/scene008_road_prior_assessment_20261105/README.md)。


2026-11-05，Scene008车辆外观严格伪遮挡完成：3case/5规则，HELD宏RGB误差默认色.17327、细图调和.17429、父面调和.17919，四候选未过质量门，不采用；49帧保护门均通过、alpha/depth/groups逐位不变。原200点均实测来源、199跨帧自洽，无大规模他车实体重叠证据。交付4个隔离的显式mask/米制camera外观模型输入包，PVD未训练，M2保留，AutoDL开机。[报告与重放](autoresearch/scene008_a6_material_validation_20261105/README.md)。


- `scene008_a6_appearance_formal_20261105`：[冻结PVD的车体外观补全、正式资产与49帧对照](autoresearch/scene008_a6_appearance_formal_20261105/README.md)；配置、资源、完整指标和边界均在报告；failure_ledger_delta=none。

- `RCR-1 / scene008_rcr1_20261105`：[当前delete交互报告](autoresearch/scene008_rcr1_20261105/index.html)、[用户采用决定](autoresearch/scene008_rcr1_20261105/evidence/user_acceptance_20261105.json)、[机制与原始账本](autoresearch/scene008_rcr1_20261105/research/index.html)、[源码归档](autoresearch/scene008_rcr1_20261105/source_archive/index.html)；用户采用异常蓝色RGB修复，亮片保留开放，完整画质无回退未作新结论；a5更早代码提交独立待查。HELD9仅道路RGB校准target留出。failure_ledger_refs=[V82-F13]（历史），本次failure_ledger_delta=none。

- `a5 followup / scene008_rcr1_20261105`：[实际报告直接复核](autoresearch/scene008_rcr1_20261105/followup_a5/index.html#report-crosscheck)、[原生六阶段对照](autoresearch/scene008_rcr1_20261105/followup_a5/index.html)；旧Full5选择性删除a6/a37仍保留a5，新报告Native10K已缺、M0/M2非起点；3fefd98仅首次归档配方，不是唯一因果提交。本次追加0GPU/0SGD、未修复，不新增失败卡；failure_ledger_delta=none。

- `v44 / scene008_v44_rgb_asset_20261107_r1`：[4帧pilot＋完整49帧双状态去蓝与冻结车体对照](autoresearch/scene008_v44_rgb_asset_20261107/index.html)；道路蓝偏差98/98帧状态改善，a6整体近稳定、局部回退保留；银残片用户指定延期，0训练，215次native前向。failure_ledger_delta=none。


- SCENE008-A5-IDENTITY-COUPLING-RESEARCH-20261107：[保留a5的原生重建、同10K缓存、补点与静态RGB对照](autoresearch/scene008_a5_regression_20261106/index.html)；原生single11977→30K与staticRGB2×2进行中，已完成结果、配置、输入角色、seed、资源和预算见报告及[实验合同](autoresearch/scene008_a5_regression_20261106/evidence/research_20261107_contract.json)。与a6资产/RCR-1画质采用结论分离；GPU保持开机。failure_ledger_refs=[V82-F06]，failure_ledger_delta=updated:V82-F06。

## MODULE2-ROAD-ASSET-TRAINING-20261116

[持久道路资产五帧重构与分阶段训练](autoresearch/module2_road_asset_20261116/README.md)。run=`road_asset_20261116_r1`；既存199帧观测用于资产BUILD，新增训练仅86/110/134/179/198，无留出。阶段0修正表面、射线与请求域接线，阶段1/2分别600/1200正式更新，额外72次工程更新单列。持久加载、冻结与恢复通过；道路色差/接缝/标线仍未通过图像检查，阶段3与199帧新运行未启动。failure_ledger_refs=[V82-F06]；failure_ledger_delta=updated:V82-F06；human_verdict=null，GPU保持开机。

## MODULE2-DIRECT-TEACHER-20261116

[协议、组件、配对训练与失败边界](autoresearch/module2_direct_teacher_20261116/README.md)。Scene065 raw86/110真实道路A+物理孔洞C，134/179/198仅诊断；direct-C和固定F目标对照各200/300/300，共1600正式、9工程更新。C伪教师拟合显著改善，覆盖/保留车辆/重载通过；颜色200步已引入跨视角水平细纹，多视角画质未通过，未默认替换场景。failure_ledger_refs=[V82-F06]，failure_ledger_delta=updated:V82-F06；GPU保持开机。

## MODULE2-CAPACITY-CPU-20261117

[三道道路上限检查的CPU准备](autoresearch/module2_capacity_cpu_20261117/README.md)：监督/目标影候选、25份理想世界目标与bounded-ci证书接口、共享4cm世界纹理对照代码。当前0真实场景更新/0native render/0新模型推理；用户要求准备好后停等GPU，无自动队列。旧影区损失缺失及低覆盖已量化，不据此判3DGS极限；历史TRELLIS单样本负例纳入，未新跑。failure_ledger_refs=[V82-F06]，failure_ledger_delta=updated:V82-F06。

## MODULE2-CAPACITY-GPU-20261118

[五帧三道检查与组件](autoresearch/module2_capacity_gpu_20261118/report.md)。真实I0/W4各200步、工程8，目标阴影photo监督有效，965低覆盖关联旧激活/请求错配，W4联合门失败。理想主组2500+已登记虚拟诊断2500次LS，工程LS3；三档误差包络保留，严格负证书未建立，尚无TRELLIS切换依据。候选未替换默认场景，GPU保持开机。failure_ledger_refs=[V82-F06]；failure_ledger_delta=updated:V82-F06。

## MODULE2-ROAD-ACTIVATION-20261118 / MODULE2-MARKING-SOLVER-20261118

[道路资产覆盖、来源与组件](autoresearch/module2_activation_20261118/report.md)。固定几何/尺度/不透明度，0训练重激活860真实来源+32教师来源既有道路点，原965低覆盖降至56thin，773原gap全部关闭；K77266与公共重载保持，覆盖主链169前向，另一次25前向/0更新材料组合单独记账。12cm理想标线L-BFGS-B500正式FG+3工程FG，目标f下降7.60%、对比度.82168仍未过，缺严格负证书。五帧探针，199BUILD继承，默认场景不替换，GPU保持开机。failure_ledger_refs=[V82-F06]；failure_ledger_delta=updated:V82-F06。

## MODULE2-MULTISCALE-MATERIAL-20261118

[固定覆盖的多尺度世界材质、匹配颜色对照与TRELLIS.2原生列](autoresearch/module2_multiscale_material_20261118/report.md)。run=`road_multiscale_material_20261118_r1`；A200共用后L800/ABC800共1400物理正式更新，匹配独立RGB800另列，工程开销独立。86/110训练、三帧诊断，继承199BUILD；几何/Σ/opacity/active全冻。权威场与公共重载、K/alpha通过；横纹增量下降约78%–80%，但六项拟合非劣门全失败，高频额外收益有限，联合不晋升。TRELLIS.2仅一次固定mesh推理，无微调；局部S改善但A/C退化，不切换默认场景，不作表示上限结论。failure_ledger_refs=[V82-F06]；failure_ledger_delta=updated:V82-F06；human_verdict/problem_solved=null，GPU保持开机。

## 2026-11-19 — MODULE2-TEACHER-DETAIL-CPU-20261119

- 状态：CPU_READY_STOP_BEFORE_GPU；[报告与组件图](autoresearch/module2_teacher_detail_cpu_20261119/report.md)、[结果](autoresearch/module2_teacher_detail_cpu_20261119/results.json)、[协议](autoresearch/module2_teacher_detail_cpu_20261119/protocol.json)。
- 独立教师高频许可、共同低频底色/89887 行候选范围、GH31 平均和逐像素共享材质读取已准备；H 统一 ±0.34，原来源/观测账本不改。37 项模块 CPU 测试通过，发布源另做隔离验收。
- 未来四组主对照 2800 物理更新，次要 TRELLIS.2 部分投影 HF 初始化另 600；本轮 GPU/native/场景优化/新推理均 0，默认场景未切换。实际 native 资格、生命周期及画质仍待 GPU。
- failure_ledger_refs：V82-F06；failure_ledger_delta：补充旧许可/幅度限制与 CPU 工程修复证据，不新增科学否定或 GPU 成功结论。

## 2026-11-19 — MODULE2-TEACHER-DETAIL-GPU-20261119

[教师细节许可、原生像素世界读取与固定对照](autoresearch/module2_teacher_detail_gpu_20261119/report.md)。run=`road_teacher_detail_cpu_20261119_r1/gpu_20261119`；同底色/89887 行资格/固定几何覆盖，平均与逐像素读取 × 两种高频许可四组，加部分 TRELLIS.2 高频初始化一组。每组 A200/B300/C300，共用前缀后正式 3400 物理/4000 逻辑更新，159.82 秒；原 17 次 smoke 工程更新、132 前向/2 反向原生前置及 0 更新源足迹诊断分别记账。唯一前瞻性 M12 从原 pixel A200 执行 B300/C300，额外 600 正式/7 工程、35.89 秒；六组共 4000 物理/4800 逻辑，工程 24 次。raw86/110 训练、三帧诊断，继承 199 帧 BUILD，不称盲测。

独立教师高频许可的 C/S 高频误差约改善 18%–27%，同时横向细纹增加；像素读取在理想 12/24cm 控制改善标线对比度，但真实高频未胜平均读取。部分 TRELLIS.2 初始化无增益。M12 来源足迹滤波进入反传后，C/S 颜色与高频拟合均退化，横纹只降约 7%–9%，未联合改善；不再增加分支或预算。机械/持久化通过不代替画质通过，默认场景不晋升，无表示极限结论；GPU 保持开机。failure_ledger_refs=[V82-F06]；failure_ledger_delta=updated:V82-F06；human_verdict/problem_solved=null。


## 2026-11-20：道路资产细节、覆盖与静态交接复评

`MODULE2-QUALITY-BENCH-20261120 / road_quality_bench_20261120_r1`：[报告与组件图](autoresearch/module2_quality_bench_20261120/report.md)、[轻量结果](autoresearch/module2_quality_bench_20261120/results.json)、[评价协议](autoresearch/module2_quality_bench_20261120/protocol.json)。只复评冻结M01/M11等道路资产，不训练或更新参数；同分辨率稳定道路R/α为主、旧预乘空间为辅助，完整pre-alpha域保留。1920×1280真实新相机与贡献分解共12次原生前向，51.65秒，峰分配约4.93GB；CPU指标、0更新梯度探针及其他只读诊断分别记账。

原生细节未匹配：raw110/86孔洞σ1像素HF对应度.0268/.00065、能量比24.64/40.88。世界材质输入已存在主要不匹配；RGB与HF梯度弱对齐，教师box4控制另确认分辨率传递损失，均不构成表示上限或新loss有效性证明。完整孔洞的道路覆盖、mesh缺口及静态遮挡分别失败；全标线真值未建立。新增可复用域安全指标13项合成测试、2项HF数值/伴随测试，完整真实输入与大结果留远端，来源代码和小收据选定归档。未接受当前画质、未晋升默认场景，不复跑训练、不切换生成模型；failure_ledger_refs=[V82-F06]，failure_ledger_delta=updated:V82-F06，human_verdict/problem_solved=null，GPU保持开机。


## MODULE2-NATIVE-CAPACITY-20261120

原生普通GS细节蒸馏、固定颜色容量与全标签BUILD：[报告与组件](autoresearch/module2_native_capacity_20261120/report.md)、[结果](autoresearch/module2_native_capacity_20261120/results.json)、[分阶段数据](autoresearch/module2_native_capacity_20261120/evaluation/results.json)。seed101；两帧教师/五视角，199BUILD继承不称盲测。原4臂7400更新保留；目标保持数值补证2000FG，固定方案BUILD1200Adam+2000FG，工程独立计账。总实际57419F/31678每视角B，CPU评分/归档另列。细节及只读下界有新证据，整体未验收；19.70%FW非上限证书。无超参搜索/新生成调用/默认晋升。按用户额度要求停止追加，GPU保持开机，failure_ledger_refs=[V82-F06]，failure_ledger_delta=updated:V82-F06。

## 2026-11-21：1152新教师三轮正式训练

`MODULE2-NEWTEACHER-1152-20261121 / road_common1152_20261121`：[报告与组件](autoresearch/module2_common1152_20261121/report.md)、[合同](autoresearch/module2_common1152_20261121/contract.json)、[指标](autoresearch/module2_common1152_20261121/bench/metrics.json)。固定legacy/T0 step600/seed101，86/110拟合、三帧诊断；11正式端点，共8000 Adam更新及2000FG数值预算，工程开销单列。实际新相机渲染1152×768，完整合法源分母保留；输入、读取与持久化通过不等于画质通过。旧几何覆盖冻结，黑缝仍在；无超参搜索、无额外生成推理、无默认晋升。failure_ledger_refs=[V82-F06]，failure_ledger_delta=updated:V82-F06，GPU保持开机。

## 2026-11-21：覆盖驱动的固定道路表面真增密

`ROAD-SURFACE-ADAPTIVE-20261121-R1 / road_surface_adaptive_20261121_r1`：[报告与组件](autoresearch/module2_surface_adaptive_20261121/report.md)、[固定合同](autoresearch/module2_surface_adaptive_20261121/contract.json)、[分阶段指标](autoresearch/module2_surface_adaptive_20261121/bench/metrics.json)。先启用3108旧inactive行，覆盖200步后一次固定残余选择追加6168个新高斯，再覆盖400、外观1200步；道路总行588861→595029，active151988→161264。历史892旧激活不计append。独立固定LiDAR证据和三角重心坐标限定新几何，K保护只对五帧验收；未认证编辑域与剩余认证道路缺口均保留。独立零更新诊断使用opacity1乐观放宽、5次前向，不改变正式结果。机械执行完成，整体画质与全黑缝关闭未获通过；failure_ledger_refs=[V82-F06]，failure_ledger_delta=updated:V82-F06，human_verdict/problem_solved=null，GPU保持开机。

## 2026-11-21：第二轮认证道路残余修复

`ROAD-SURFACE-RESIDUAL-20261121-R2 / road_surface_residual_20261121_r2`：[报告与组件](autoresearch/module2_surface_residual_20261121_r2/report.md)、[合同](autoresearch/module2_surface_residual_20261121_r2/contract.json)、[分阶段指标](autoresearch/module2_surface_residual_20261121_r2/bench/metrics.json)。直接父是第一轮外观终态；实际joint K门筛选后激活13个旧行、追加1071个新位置、按原R1许可上界复用107个新组父行，同中心副本不追加。覆盖纯hinge400与外观1200步；总596100、active162348，累计真append7239。所有安全动作源像素达到alpha>=.95；认证C仍有809/303低alpha像素，均来自拒绝的joint K候选，认证S低alpha清零。五帧K RGB/alpha exact0，不构成任意视角保护或3DGS全局容量证书。轻量归档含逐候选原VJP证据无损JSON/CSV、原cap许可、smoke恢复与逐字段父冻结证明；完整模型与恢复状态另行取回，不放Git。独立固定颜色区间诊断4F、0更新，正式资产及账本不变。failure_ledger_refs=[V82-F06]，failure_ledger_delta=updated:V82-F06，human_verdict/problem_solved=null；无画质晋升，GPU保持开机。

固定同一1191行、原normalizer及RGB/HF/Sobel目标的独立数值诊断实际2FG/1接受步，总loss6.040828327705→6.040828282598，绝对FW约8.39e-4。完整reverse-communication workspace与配对RNG磁盘恢复、公开重载通过；状态与ABI依赖另列，NPZ/PT不入Git。总目标包含不可调父区域常数，不能用相对停止门推导新覆盖颜色已收敛或全局容量证书；正式1200步资产不替换。

## 2026-11-21：统一主页恢复全部历史实验组

[统一浏览修复](autoresearch/module2_surface_residual_20261121_r2/ui_fix/README.md)恢复55项/8批次，原744条指标和150条覆盖记录不重算，数值诊断仍为独立附录。新目录QA覆盖1100组road/joint与275组alpha，原始科学记录及资产不变，无新增训练或GPU操作。

## VEHICLE-ROAD-JOINT-20261121

[首轮车辆/道路接入结果与组件](autoresearch/vehicle_road_joint_20261121_r1/report.md)，run=`vehicle_road_joint_20261121_r1`。Scene065删除a9白Mazda，保留并补全a20黑皮卡；原生GS对象刚体化＋624个显式下半形状先验，raw86/110训练、134/179/198诊断，继承已见全序列的原生模型，不称盲测。正式车辆200＋联合200步，另17次smoke/恢复probe单列；75行交接修复0更新。7阶段、49条固定域细节记录及实际合同/资源账/恢复入口均在归档。训练/保存/重载路径已验证，主要旧车残影与局部退化未消除，真实车辆footprint仍进入道路教师域，画质及贡献隔离未通过；不替换既有道路基线。human_verdict/problem_solved=null，failure_ledger_refs=[V82-F01,V82-F06]，failure_ledger_delta=updated:V82-F06。

## VEHICLE-COMPLETION-PRIOR-20261122

[诊断结果、组件与新版灰模门](autoresearch/vehicle_completion_prior_20261122/report.md)，run=`vehicle_completion_prior_20261122_r1`。raw86/110真实RGB/近似实例mask/1030实测点用于BUILD；三实拍诊断帧不是盲测。纯点Omni负例与单一amodal图像＋bbox候选、一次TRELLIS.2材质、25k近均匀表面高斯及固定200+200拟合均保留。409物理更新包含400正式与9 smoke（内含2 replay，不另加）；梯度隔离、冻结和五帧八输出重载max0通过，但灰模结构、真实可见几何保护及raw86其它车辆保护失败，当前 `diagnostic_rejected_geometry`、不可晋升。400步为初始化＋可见RGB拟合，尚非完整教师几何／轮廓／新视角蒸馏。前置灰模v2入口已CPU拒绝当前候选；历史actual-v1只读恢复另有索引。Amodal3R CPU规范输入已备，Amodal3R／MM-TRELLIS／RECAST未运行。旧车辆7组、道路55项/8批次及原scientific JSON保持；failure_ledger_refs=[V82-F06]，failure_ledger_delta=updated:V82-F06，human_verdict/problem_solved=null，GPU保持开机。

## Omni＋高质量车型参考灰模验收（2026-11-22）

`OMNI-HQ-VEHICLE-TEACHER-20261122` / `omni_hq_vehicle_teacher_20261122_r1`：[结果与组件](autoresearch/omni_hq_vehicle_teacher_20261122/report.md)、[报告HTML](autoresearch/omni_hq_vehicle_teacher_20261122/index.html)、[冻结灰模门](autoresearch/omni_hq_vehicle_teacher_20261122/audits/source/preregistered_gate.json)。后3/4单图条件，前3/4仅结构参照，sourcecrop仅CPU matte且RGB最大改动0。固定seed101/50步/CFG4.5/256，原bbox `[1,.416,.5]` 与实际raw轴序错配保留为工程诊断；唯一修正重放 `[.5,.416,1]` 单列计费，两次共100请求步、154.95秒进程墙钟、峰值7.68GiB。仅proper rotation／统一尺度／固定有界配准，无分轴拉伸。全部1030点均值／P90为.0992663／.3801679m，超过生成前固定.075／.15m；raw86/110核心召回98.46%／99.06%、未知区排除IoU同值、背景溢出0%、尺寸门通过。四轮、两轴和驾驶舱／货厢可辨，轮胎轮拱与底盘局部熔连；`GREY_GATE_FAILED_NO_MATERIAL_NO_STUDENT`，材质0、学生0，真实可见观测锁定融合尚未做。原始／修正模型、变换、灰图及43文件审计取回已保留验证，轻量源码与恢复指针归档；GPU保持开机。human_verdict/problem_solved=null，failure_ledger_refs=[V82-F06]，failure_ledger_delta=updated:V82-F06。

免责声明：车型参考不是a20隐藏真值；实测点为几何归属代理，86/110是注册拟合集，遮挡区域无完整轮廓真值；134/179/198未参与生成、配准或选择。单候选与坐标接线诊断不构成Omni能力上限结论。

## A20-SD15-SAMEVIEW-20261122

run `a20_sd15_sameview_20261122_r1`：[结果与组件](autoresearch/a20_sd15_sameview_20261122/report.md)、[交互对照](autoresearch/a20_sd15_sameview_20261122/index.html)、[阶段计数](autoresearch/a20_sd15_sameview_20261122/result.json)、[恢复](autoresearch/a20_sd15_sameview_20261122/restore_index.json)。固定SD1.5二维拒绝；Amodal/TRELLIS对象比较；失败24k学生40几何与独立410k支撑保留80观测DC控制，正式120、全部150更新，scene/road0。当前部分完成、场景未过，完整蒸馏未完成；补充既有V82-F06。

### A20-JOINT-RECONSTRUCTION-20261122：同一对象坐标高斯场重建

[报告](autoresearch/a20_joint_reconstruction_20261122/report.md) · [HTML](autoresearch/a20_joint_reconstruction_20261122/index.html) · [执行账目](autoresearch/a20_joint_reconstruction_20261122/actual_execution_ledger.json) · [恢复](autoresearch/a20_joint_reconstruction_20261122/restore_index.json)。共同初始化419005行，原始与教师两源共同可学。三次独立G40，另有3×14工程更新；最终选第三次40步+0更新移除检验，有效418194行。期望距离MAE/P90 0.006290/0.013866米，灰模REJECTED、场景未过；材质/联合正式0，道路/其他对象/背景0。完整恢复与取回SHA已核验，历史组选项保留。F06部分完成，GPU保持开机。

### A20-SCENE-RESIDUAL-CLEANUP-20261122：场景残影清理封存

[报告](autoresearch/a20_scene_residual_cleanup_20261122/report.md) · [14组对照](autoresearch/a20_joint_reconstruction_20261122/index.html) · [恢复](autoresearch/a20_scene_residual_cleanup_20261122/restore_index.json)。固定a20/道路，按来源贡献执行0更新上下文清退；959行sidecar为保守新增候选，亮红条基本去除但整体仍partial，原候选/默认不变。1468/1500/1754/2006保存为失败/部分改善消融，亮紫与新黑拖影显示硬删除揭露下一层残留；场景未通过。120步控制取消且未启动。本轮0优化器更新，F06仍部分完成，GPU保持开机。
