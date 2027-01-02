# 场景 065 · ArtiFixer 双向教师

[实验路线](report.html) · [机器可读方案](route.json) · [权重](assets.json) · [模型格式检查](teacher.json) · [输入](checks.json) · [管线](pipeline.json) · [评分覆盖](coverage.json)

本目录更新 [上一轮](../s2_zero_20270102/README.md) 的模型优先级。第一优先级是 ArtiFixer S1 1.3B。Wan VACE 留作基线。Cosmos Transfer 暂缓。

```mermaid
flowchart LR
    C[相机轨迹与可用参考] --> T[ArtiFixer S1 双向教师]
    R[冻结高斯 RGB 与不透明度] --> T
    R --> W[Wan VACE 基线]
    T --> E[同掩膜合成和评分]
    W --> E
    E --> D[驾驶配对数据与专项后训练]
    D --> A[专项教师]
    A --> G[跨帧跨视角通过后更新高斯外观]
    A --> S[在线需求明确后 S2 与 S3 因果蒸馏]
```

## 版本和复核

在优云实例的 `/root/HypoRender/_remote/s2_artifixer_20270102` 执行。实验目录已安装独立的 CPU 运行环境，保留 VACE 原环境。完整权重和输入只保存在远端。源代码为 [NVIDIA 固定提交](https://github.com/nv-tlabs/ArtiFixer/tree/753543c2b39090c54517b8ed59f7f7c72fffbd6d)，含对应的 3DGRUT 子模块。重建空环境时将该仓库置于 E/ArtiFixer，安装 cpu-requirements.txt 中的 Python 3.12 依赖，torch 从官方 CPU 索引获取。在无卡环境先执行 stage.py 和 prompt.py，再依次执行下方复核。运行前检查两个挂载和剩余空间。使用 CPU 隔离模式与单线程。

```bash
set -eu
cd /root/HypoRender/_remote/s2_artifixer_20270102
E=/root/autodl-tmp/_wsjob/s2_artifixer_20270102
Z=/root/autodl-tmp/envs/qwen-image21/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
Y=$E/cpu/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
df -B1 -T / "$E" /cloud/cloud-s3fs
"$Z" -IBu stage.py --verify
"$Y" -IBu teacher.py
"$P" -IBu pack.py
"$Y" -IBu adapter.py
"$Y" -IBu run.py
"$P" -IBu judge.py
```

- stage.py 对官方 Hub 提交中的 LFS 摘要、普通 Git 对象和文件大小逐一核对。S1 文件为 `artifixer-s1-1.3b.pt`，该版本的 SHA256SUMS 只列 Cosmos3 和授权文件，Wan S1 校验依据是仓库登记的 LFS SHA-256。相同 VAE 和分词器文件复用已有副本。未下载 Wan T2V 的重复生成主干。prompt.py 使用 T2V 分词器、本地 VACE 的 BF16 UMT5 文本权重和固定描述，生成 44 个词元的特征后补零至 512。文本权重来源与直接下载 T2V FP32 不同。
- teacher.py 在 CPU 用官方加载器校验所有键及形状，验证 FP32 有限值，转换为 model 命名空间的 DCP，并逐张量回读验证。默认释放这份临时副本。后训练前在无卡模式用 `"$Y" -IBu teacher.py --persist` 生成 E/warmstart/pytorch_model_fsdp_0。初始化分支用 [run_supervised_training](https://github.com/nv-tlabs/ArtiFixer/blob/753543c2b39090c54517b8ed59f7f7c72fffbd6d/model_training/utils/train_utils.py#L806-L862) 的 base_checkpoint_dir，采用新项目目录、全新优化器和步数。保持 mean 位姿对齐。真正训练前仍需准备驾驶训练加载器并用真实 GPU 短测保存、评测、恢复和下阶段入口。
- pack.py 从旧版 25K 和可见性约束 10K 提取同一组车辆的五帧删除结果。RGB 使用 960 × 640 的偶数采样点，严格对齐原生 480 × 320 的总不透明度。按原图去畸变内参和曝光位姿变换至 OpenGL，平移恢复米制后应用官方 0.01 尺度。每帧使用单一相机位姿。每个场景时刻与评分取色时刻禁止进入对应片段的参考库。筛选同相机、目标身份未出现、三个深度平面的视野重合均值至少 50% 的候选，最多 4 帧。此规则是离线筛选，未保证跨帧可见性或在线因果性。
- adapter.py 调用官方相机射线、不透明度打包和模型输入接口。仅在 CPU 隔离数据集包的初始化，以加载同一提交的相机数学实现。完整输入由 E/inputs.json 与 E/input 定位。run.py 默认为无卡组装全管线并绑定参数，不执行前向。judge.py 独立读取传感器标签，默认对原图做恒等测试及越界拒绝测试。coverage.json 只描述修复前数据。
- 首次带卡测试应另建与官方 CUDA 12 依赖匹配的 GPU 环境并确认设备。切到带卡环境后解除上述空的 CUDA_VISIBLE_DEVICES，先用 GPU Python 执行 `-IBu run.py --generate --actor a17 --base V10`。a19 和 a3 可增加 --refs。主对照固定种子 42，S1 采用 50 步，VACE 采用 30 步。adapter.vace 输出匹配的 RGB 与掩膜，用于替换旧版 832 × 480 单帧基线输入。两套环境通过同一批远端输入文件对齐。
- 按需完成八组无参考结果后在 CPU 用 judge.py --score unpaired 核验。带参考的四组用 --score anchors。保留未合成候选、掩膜内合成、独立评测和峰值显存。未观测区域不计算颜色误差。低分辨率短片的结论不得外推到最终画质。

**免责声明**　已验证 CPU 权重、DCP 往返、实际输入及模型装配。未执行 GPU 前向、驾驶专项后训练、因果蒸馏或三维写回。
