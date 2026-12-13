# 固定外观参考基线扩展

该现场将C从19帧向约100帧扩展。2026-12-05用户恢复57帧probe后，此队列暂停；当前执行范围见[研究状态](../RESEARCH_STATUS.md)。task `WS-V9-FIXED-REFERENCE-108-20261204`，远端 `/root/autodl-tmp/_wsjob/S1_fixed_reference_108_20261204`，本地 `deliverables/research/S1_fixed_reference_108_20261204`。

```mermaid
flowchart LR
  I[当前帧静态与车辆层] --> Q[冻结 Qwen-Image-2.1]
  R[固定道路与车辆身份参考] --> Q
  Q --> A[透明提取与同帧注册]
  A --> C[原生可见贡献合成]
  C --> O[保留与移除 a9 的逐帧回放]
```

raw000–099 与 raw112–119 共108帧；原C的19帧与35次编辑逐字节复用。新增89帧、178次编辑、7,120步。正式设置沿用模型 revision、两张有序条件、最终提示词、seed42、40步、CFG1和KV cache；不加入历史条件、不调用PE、不更新场景或模型。raw119保留认可整帧，raw000对象为空。

对象输入沿用原生成现场的组织：raw011–056为原ROI，raw057之后为原生完整RGBA。已有帧沿用其对象后处理版本；未进入旧队列的raw058–099显式继承raw057的全画布处理选项，来源记录标为算法策略继承，不作为旧预测或人工评价。raw056→057的路线边界需单列图审。

并行前要求空闲显存至少23GiB，推理进程上限22GiB；不暂停其他任务，显存不足便停止新调用。正式前独立6次、240步真实GPU smoke，覆盖两个ROI目标与一个完整RGBA目标、进程退出后的续跑、保存、原生合成、评价和正式入口像素重放。工程开销与正式调用分列。

入口：`python -m motion_proj.worldsim_v9.fixed_reference_extension --root RUN/run --original OLD_REFERENCE_ROOT --source OLD_DUAL_ROOT`；设置 `WORLDSIM_FIXED_REFERENCE_ROOT=RUN` 后运行 `scripts/run_worldsim_fixed_reference_108.py`。需使用冻结Qwen环境与runtime，完整记录见现场contract.json。完成帧通过SHA核验取回，逐步追加原evaluation_ABC，缺帧保持占位。

评价按manifest登记窗口，只连接真正相邻帧，raw119锚点边界单列。N明确表示S1原生重建而非旧逐帧扩散A。冻结原生道路与车辆支撑用于两组共同评分，实拍RGB仅在QUERY读取，不进入生成。当前最佳扩散仍为用户选定C，最佳重建为S1：D＋影域修正。

真实GPU预检已完成：6次、240步，约13.9分钟，峰值19.738GiB；两次进程之间续跑完成，原生合成与评价通过。首个正式raw011背景与smoke的RGBA最大像素差0；现有61次新增正式编辑。车辆处理器检索遗漏按SHA归档的目录，已补查原版本并CPU恢复6帧，合计49个完整帧；raw041仅有静态预测。该工程修复新增扩散0，原现场及修复回执保留。队列当前暂停，结果以[资产与现场索引](FIXED_REFERENCE_108_ASSETS.json)中的状态文件为准。

failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=none。GPU保持开机，原199帧队列不恢复。

免责声明：这是已有基线的覆盖扩展；单场景可见误差和轮廓代理不证明隐藏道路、物理接地或完整时序已解决。
