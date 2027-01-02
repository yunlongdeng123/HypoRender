# 场景 065 · 零样本反事实修复准备

[技术路线与掩膜对照](report.html) · [输入覆盖](cases.json) · [Wan 快照](wan.json) · [CPU 预检](preflight.json) · [Cosmos 元数据](cosmos.json) · [远端存储](storage.json)

```mermaid
flowchart LR
  A[冻结高斯与车辆编辑] --> R[颜色 深度 贡献]
  R --> M[待修与保护掩膜]
  M --> K[保留颜色]
  M --> H[隐藏颜色]
  K --> W[Wan VACE]
  H --> W
  W --> C[掩膜内合成]
  R --> C
  C --> E[配对评分与目视复核]
  S[跨时刻背景参考] --> E
```

## 数据与模型

主组沿用旧版 25K 的冻结渲染。按相同帧、相同掩膜、条件尺度 1、相同提示词与随机种子成对比较。新版可见性约束 10K 的黑车与近处深色轿车为独立诊断组。两种底座的训练长度和掩膜不同。新旧底座各自对照未修复、保留色和隐藏色。不同组不合并排名。

|入口|案例|用途|
|---|---|---|
|singles|s1、s2、s3、s4|四组删除输入，各一帧|
|visibility|alt3、alt17|分别匹配 s2、s4 的相机和时刻，使用 10K 的独立掩膜|
|clip|v1|a19 左前第 194–198 帧，中心帧与 s1 重复|
|motion|left、right|a9 正前第 141 帧左右横移|

[官方 Wan](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers) 固定版本 `ec4d2cb062b548996b179d493fdd05340de702a1`，位于 `/root/autodl-tmp/models/Wan-AI/Wan2.1-VACE-1.3B-diffusers/<版本>`。按仓库 LFS SHA-256 或 Git 对象摘要核验，另存各文件 SHA-256。下载和计算均直接在远端进行。仅当首次下载中断且剩余文件均为有前缀的 safetensors 时，才用 ranges.py 补齐。Cosmos 为待授权的深度单控对照，cosmos.py 只记录公开文件元数据和匿名请求状态。

## 远端复核

在 `/root/HypoRender/_remote/s2_zero_20270102` 执行。使用已有 PyTorch 2.9.1+cu128 与 Diffusers 0.36.0，额外依赖安装在独立子目录。首次在空环境准备时先建立 D，在无卡模式用 Z 运行 `-IBu -m pip install --no-cache-dir --no-deps --only-binary=:all: --target "$D/py" -r requirements.txt`，运行 weights.py 和两次 prepare.py（首次不加 --verify）。现有环境已就绪。

```bash
set -eu
cd /root/HypoRender/_remote/s2_zero_20270102
D=/root/autodl-tmp/_wsjob/s2_zero_20270102
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
Z=/root/autodl-tmp/envs/qwen-image21/bin/python
df -B1 -T / "$D" /cloud/cloud-s3fs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$Z" -IBu weights.py --verify
"$P" -IBu prepare.py --verify
"$P" -IBu prepare.py --visibility --verify
"$Z" -IBu vace.py
"$P" -IBu score_test.py
"$P" -IBu cases.py
```

无卡预检包含官方模型配置、权重键与形状、提示词清理与分词、调度器、输入检查、视频预处理、潜空间掩膜和合成。score_test.py 在远端临时目录以反色样例验证评分工具能拒绝无回执输入、保护区改动与摘要失配，且无参考的分数为空。测试结束清除临时样例。

## 后续生成入口

本轮只准备入口。另一次带卡任务先复核设备、内存和存储。保留上述 D、P、Z 环境变量，确保 GPU 可见。以下命令先生成四组单帧并在 CPU 上核算对应指标。

```bash
CUDA_VISIBLE_DEVICES=0 "$Z" -IBu vace.py --generate singles
for mode in keep hole; do
  for id in s1 s2 s3 s4; do
    CUDA_VISIBLE_DEVICES='' "$P" -IBu prepare.py --score "$D/predictions/$mode" --case "$id"
  done
done
```

模型输入为不缩放的 832 × 480 固定相机裁剪。白色表示允许写回，黑色表示保护。隐藏组把填充色设为归一化零值，保留几何和原始渲染。输出同时留存候选裁剪、960 × 640 合成 PNG、种子、耗时、峰值显存与摘要。评分验证每个像素的来源。检查掩膜外候选漂移、掩膜内 MAE、全部参考 MAE、改善与恶化射线数量、未改动标记、几何和车道线连续性。单帧通过后，在 D/predictions/review.json 记录 singles 字段为 singles.json 的 SHA-256、approved 为 true 及审核说明。后续按需将 singles 换为 visibility、clip 或 motion，按表中案例评分。visibility 评分额外加 --visibility。长时序和跨相机结论需另备连续共视样本。

## 资产位置与恢复

- 报告抽帧由 D/inputs/{s1,s2,s3,s4} 和 D/controls/{alt3,alt17} 各取 000.png 与 000_mask.png，放入报告同级的同名案例子目录。SHA-256 见 D 下两份 manifest.json。媒体不随 Git 发布。
- 云存储目录为 `/cloud/cloud-s3fs/HypoRender-065-20261219/ssd-tier/20270102-pre-vace`。storage.json 按包列出第一个成员、大小、文件数和摘要。云端对应同名 JSON 的 rows 保存每个成员相对 `/root/autodl-tmp/_wsjob` 的路径、属性和 SHA-256。按路径查对应包，在原机无卡模式执行 `"$P" -IBu cold.py restore 包名`。校验包、路径、文件摘要并拒绝覆盖冲突。ablation 为早期车辆实验、previous 为旧版完整车辆训练、controls 为历史对照、diagnostic20 为 20K 体检、states 为历史中间断点。
- linked-index.json 标明 7 个共享文件原路径与摘要，现可经云存储链接直接读。若特定阶段必须使用本地硬链接，执行 `"$P" -IBu linked.py restore 对象的SHA256`。已执行的迁移和释放操作无需重复。新可见性 10K、旧 20K 和 25K 三份在用或冻结断点核验见 storage.json。
- 2026-12-19 的 legacy 旧横移与早期接口试验已清理，原云存储 README 中的 legacy 恢复说明失效。其余云端场景、模型、数据、运行环境和恢复包未随之删除。

**免责声明**　本轮为单场景无卡接入检查。实际模型前向、去噪、显存占用和闭环效果尚待带卡验证。
