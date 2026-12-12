# 复现与发布验证

## CPU probe

在 `v9` checkout 根目录运行，输入、环境和输出均放到仓库外。CPU 入口只需要 NumPy、SciPy、Pillow；不需要安装根项目的旧 GPU 训练依赖。

```bash
python -m venv ../worldsim-v9-cpu
# Linux/macOS：source ../worldsim-v9-cpu/bin/activate
# Windows PowerShell：../worldsim-v9-cpu/Scripts/Activate.ps1
python -m pip install -r requirements/worldsim_v9_cpu.txt
python -m motion_proj.worldsim_v9 --help
```

将 [ASSETS.json](ASSETS.json) 对应的已有归档解压到仓库外，例如 `../worldsim-v9-data/`。该目录应直接包含 `inputs/manifest.json`。首次复现生成全部六个 CPU 变体：

```bash
python -m motion_proj.worldsim_v9 \
  --inputs ../worldsim-v9-data/inputs \
  --output ../worldsim-v9-replay \
  --evaluate
```

PowerShell 可将上述命令写为单行。`--evaluate` 额外读实拍 RGB 和清晰可见掩码进行评价；省略它可单独运行方法。`--link-inputs` 可减少同盘复制量，须保持冻结输入只读。

输出包括 `variants/{local8,local16,temporal,guarded,repair,luma}/帧号/`，每帧有静态图、保留 a9 联合图、移除 a9 图、a20 RGBA 及掩码。`evidence/frame_audits.json` 给出保护检查；评价输出为 `metrics/per_frame.json`、`adjacent_pairs.json`、`summary.json`。

代码固定原 S1 尺寸、帧号、道路域和已登记阈值，输入定义见 [INPUT_CONTRACT](INPUT_CONTRACT.md)。9 帧等子集可用于接线检查，校准与评价划分只取原协议交集。缺邻帧时减少供体，不跨缺口借帧；缺少有效评价样本时不自动选择候选。

历史归档 `metrics/summary.json` 的早期数值选择可能写 `temporal`，最终 `publication.json` 选择为 `repair`：数值选择后的全帧复核发现宽弱紫色残影回归。本版本保留早期候选与原图，自动晋升仅允许具备完整来源及弱色晕保护的 `repair/luma`。完整 57 帧校准中二者中位数相同，保持 `repair`；子集选择不覆盖完整 57 帧结论。

## 同帧双层 Qwen 编辑

以下为已有 GPU 推理入口的显式路径封装。准备独立 Qwen 环境，实际运行环境和模型 revision 见 [QWEN_RECIPE.json](QWEN_RECIPE.json)。根项目的 `diffusers==0.31.0` 训练环境保持原有配置；它与这里记录的 Qwen Image 2.1 环境分开使用。

模型收据最少包含 `complete: true`、`repo`、`revision`；提示词 JSON 最少包含 `image_sha256`、`input_prompt`、`rewritten_prompt`。图像与 PE 提示词收据必须匹配。模型由本地路径加载，脚本不下载模型。

```bash
python scripts/worldsim_v9/qwen_static.py \
  --model /data/models/Qwen-Image-2.1 \
  --model-receipt /data/models/qwen_download.json \
  --image /data/s1/static/model_inputs/raw166.png \
  --prompt-file /data/s1/static/prompts/raw166/prompt.json \
  --output /data/s1/static/edited/raw166.png \
  --seed 42 --resident-denoise

python scripts/worldsim_v9/qwen_a20.py \
  --model /data/models/Qwen-Image-2.1 \
  --model-receipt /data/models/qwen_download.json \
  --image /data/s1/a20/model_inputs/raw166.png \
  --prompt-file /data/s1/a20/prompts/raw166/prompt.json \
  --output /data/s1/a20/edited/raw166.png \
  --seed 42 --resident-denoise
```

静态输入为同帧独立静态层；a20 输入为同帧原生独立 RGBA。原生全透明 a20（raw000）在上游保持为空，raw119 已认可素材直接沿用。a20 脚本检查实际预处理张量四通道，避免丢失 alpha。调度、透明底整理、注册选中和完整来源仍按已有仓库外现场执行；CPU replay 直接读取其冻结选中结果。

## 参考条件：从原始预测到离线回放

[参考实验资产](REFERENCE_ASSETS.json)中的 `run/` 保存真实 A–D 原始预测、实际最终文本、有序条件和采样记录。将逐视图 CPU 资产包解压到 `native_assets/`，其下应含 `source_jobs/S1_dual_qwen_199_20261202` 和 `source_jobs/shadow_takeover_20261201`。它包含原处理器版本、原生 float 可见贡献、释放射线底板、冻结环境立方体和评价相机缓存；不包含完整高斯检查点或扩散权重。

```bash
python -m motion_proj.worldsim_v9.reference_replay \
  --run /data/S1_reference_conditions_20261204/run \
  --source-jobs /data/S1_reference_conditions_20261204/native_assets/source_jobs \
  --output /data/reference_cpu_replay \
  --matte-control
```

这条命令只调用 NumPy / SciPy / Pillow：重放 A–D 原处理版本与原生合成，另存透明提取和注册阶段，计算固定域色度 / 亮度 / 轮廓指标，并生成 `report/index.html`。`--matte-control` 额外保存事后的邻近前景块提取对照；省略时只做正式原流程。输出必须为新目录。缺少预测时先报缺资产，不生成替代帧；局部核验可用 `--groups A B` 或 `--groups C`。

A 的原始预测重放与 `run/groups/A/04_composite` 的历史已选展示是两个角色；后者的实拍道路后处理和额外对象时序处理保留原记录。数值评价读取实拍，生成和后处理不读取实拍 RGB。报告中的实拍视图也属于评价参照。

若只检查透明提取和注册：

```bash
python -m motion_proj.worldsim_v9.reference_postprocess_audit \
  --run /data/S1_reference_conditions_20261204/run \
  --source /data/S1_reference_conditions_20261204/native_assets/source_jobs/S1_dual_qwen_199_20261202 \
  --exports /data/reference_cpu_replay/native_exports \
  --output /data/actor_stage_replay
```

## C＋既有来源保护的事后对照

复用[原 57 帧资产](ASSETS.json)中的 `inputs`，只从中取冻结 a9 alpha；本次归档也将这 19 项复制到 `C_source_protection/inputs`，可用它替代下列 `--frozen` 路径。C 的原始预测与四个原生输出不变。该离线处理沿用原 `repair` 参数，支持过去和未来的邻帧，不进行新阈值选择。

```bash
python -m motion_proj.worldsim_v9.reference_writeback \
  --run /data/S1_reference_conditions_20261204/run \
  --exports /data/S1_reference_conditions_20261204/native_exports \
  --frozen /data/S1_local_temporal_probe_20261203/inputs \
  --output /data/C_source_protection --group C

python -m motion_proj.worldsim_v9.reference_evaluation \
  --run /data/S1_reference_conditions_20261204/run \
  --exports /data/C_source_protection/exports \
  --source-s1 /data/S1_reference_conditions_20261204/native_assets/source_jobs/shadow_takeover_20261201 \
  --output /data/C_source_protection/metrics --groups C
```

这项回写基于 PNG 差值与原生 `W/alpha`，在独立目录记录 `native_float_compositor=false`、`baseline_native_float_compositor=true`，不使用正式组的导出接收接口。核心、车辆与原生回接区逐像素检查，a20 文件保留，raw119 整帧旁路。实际结果见[分阶段报告](REFERENCE_RESULTS.md)。

另行计算事后的原始 RGB / 高频诊断，不改主指标或方法参数：

```bash
python -m motion_proj.worldsim_v9.reference_texture \
  --run /data/S1_reference_conditions_20261204/run \
  --exports /data/S1_reference_conditions_20261204/native_exports \
  --source-s1 /data/S1_reference_conditions_20261204/native_assets/source_jobs/shadow_takeover_20261201 \
  --output /data/reference_texture_diagnostic
```

## 新的参考条件 GPU 推理

重新推理须从[准备入口](REFERENCE_PROBE.md)创建新现场；已归档的完成预测会检查并跳过。`reference_inference` 直接使用固定最终文本，不再调用 PE。真实运行使用 32GB GPU、27GiB 进程上限和去噪期常驻 DiT；采样仍为原 40 步、seed 42、CFG 1。先完成真实 smoke，再执行整组。

```bash
python -m motion_proj.worldsim_v9.reference_inference \
  --run /data/new_reference_run --group C --limit 2 \
  --model /data/models/Qwen-Image-2.1 \
  --model-receipt /data/models/qwen_download.json --cap-gib 27
```

最大三图、开头 ROI 与删除窗口整帧对象、落盘恢复、历史选择、原生合成及评价需在 smoke 中覆盖。本次已用真实 8 次编辑覆盖这些路径，并以历史单图 raw112 逐像素重放核对采样接口；具体资源与失败尝试分别记录在结果页。

## 当前检查

```bash
python -m unittest discover -s tests -p 'test_worldsim_v9*.py' -v
git diff --cached --check
```

12 项数值和数据流检查通过。真实 A/B CPU 全流程的 224 张正式 PNG、224 张提取对照 PNG 相对既有结果最大像素差 0，四份数值输出分别一致；C、D 各 112 张正式 PNG 相对远端差 0，道路相邻对、对象相邻对和单帧指标行一致。C/D 的 CPU 邻近前景块对照均不改变对象。新准备入口的 120 项图像 / 数组 / JSON 资产与正式现场相同；缺帧位姿中的相同 NaN 按缺数据一致处理。原生逐视图回放与模型接口控制分开核对。

独立生成包含纹理诊断的阶段回放，可在 `reference_report` 命令中加 `--texture-metrics /data/reference_texture_diagnostic`；`--postprocess` 与 `--matte-postprocess` 分别指向正式和 CPU 提取阶段目录。最终报告的三图控制与来源保护链接由归档中的 `analysis/build_reference_final_report_20261204.py` 生成，换机器时先调整脚本顶部的 `BASE`。

## 初次 v9 CPU 发布的历史检查

```bash
python -m unittest discover -s tests -p test_worldsim_v9.py -v
git diff --cached --check
```

本次验证环境为 Python 3.11.9、NumPy 2.2.6、SciPy 1.15.3、Pillow 11.3.0。验证结果：

- 7 项数值检查通过，覆盖核心和外部回接、带符号可见权重、透明射线、深度遮挡、供体冲突、有界等 RGB 偏移及来源保护。
- raw166–174 完整连续段 9 帧，6 变体×4 输出字段，共 216 张 PNG；新入口相对已有 57 帧归档的最大像素误差为 0，CPU 构建与评价约 42.33 秒。
- 完整 57 帧输入合同通过；46 个相邻对重算的所有分组指标与原归档完全一致，最终选择为 `repair`，早期诊断候选未晋升。
- CPU 导入与命令帮助通过，未导入 torch、diffusers、transformers。
- 当时 Qwen 两个脚本只做语法检查，该次 CPU 发布新增 GPU 推理和训练均为 0。后续参考条件实验的 GPU 调用另记，不覆盖这份历史回执。

该次 57 帧 CPU 资产约 497 MiB，不随 Git 提交。归档文件名、大小、已有 SHA 和原工作区相对位置记录在 [ASSETS.json](ASSETS.json)；参考条件运行的资产另见 [REFERENCE_ASSETS.json](REFERENCE_ASSETS.json)。

免责声明：CPU 重放覆盖已归档的逐视图资产，不等于在新机器重训场景或生成任意新视角。完整模型权重、场景检查点与结果位于仓库外；本次 HTML 做离线 DOM、路径和图像检查，未完成真实 Chrome 布局验收。
