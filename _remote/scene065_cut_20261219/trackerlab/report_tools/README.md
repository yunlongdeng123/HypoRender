# scene-065 · a17 GPU 感知诊断

[查看交互报告](../../../../deliverables/research/scene065_cut_20261219/architecture.html)

```mermaid
flowchart LR
    A[加塞固定轨迹与三目标定] --> B[ReCam 当前帧微扰]
    A --> C[35K 距离扫描]
    D[原轨实拍与同机位 35K] --> E[固定或重置时序历史]
    B --> E
    C --> E
    E --> F[UniAD、VAD、SparseDrive]
    F --> G[候选、输出与定位]
    H[仿真世界真值] --> I[逐帧配对评分]
    G --> I
```

## 优云智算现场

- 项目内切入实验位于 `/root/autodl-tmp/_wsjob/scene065_cut_20261219`。
- 主回放使用 `trackerlab/diag/gpu/gpu1221a`，包含四个干预时刻、短历史复验、距离和实拍对照。模型、标定、真值和输入摘要来自原 CPU 预检的封存清单。
- 局部能量对照位于 `tmp/roi_control/gpu/roi2`，重新跑原图、原细节、原随机相位及三组匹配局部能量的随机相位。车框仅用来评分。
- `gpu_receipt.json` 定位完成回执与对应 SHA-256。图像和完整运行记录留在优云智算。

## 复现

首次运行依照 [GPU 入口](../diag/README.md) 执行。在冷机启动中若 35K 的第一次请求超过服务默认 220 秒，应保留失败日志。此次首次启动在返回图像前超时。恢复入口延长单次首请求等待，沿用固定世界状态和 35K 渲染参数。所有后续请求使用原超时预算。取得原位逐像素复验和 32 组渲染回执后，接距离评分。

```bash
cd /root/autodl-tmp/_wsjob/scene065_cut_20261219/trackerlab/diag
PY=../../uniad/venv/bin/python
PYTHONPATH="$PWD" "$PY" -B ../report_tools/render_retry.py "$PWD/gpu/gpu1221a"
"$PY" launch_study.py range --run-id gpu1221a
"$PY" score_study.py gpu1221a
"$PY" -B ../report_tools/diag_gpu_report_metrics.py gpu/gpu1221a gpu/gpu1221a/report.json
```

局部能量对照脚本在远端现场的 `tmp/` 下运行。先把本目录的两个 `diag_roi_*.py` 文件放到该位置，生成并复核对照。GPU 阶段复用同次启动的图像干预回执。

```bash
PY=../../uniad/venv/bin/python
"$PY" -B ../../tmp/diag_roi_control.py prepare
bash run.sh cuda sd ../../tmp/diag_roi_control gpu1221a roi2
bash run.sh cuda vad ../../tmp/diag_roi_control gpu1221a roi2
bash run.sh cuda uniad ../../tmp/diag_roi_control gpu1221a roi2
"$PY" -B ../../tmp/diag_roi_summary.py roi2
```

**免责声明**　评估使用固定轨迹、两组原轨采样相位及三前视输入，后三摄采用黑图占位。匹配条件和候选分数保持各模型原有计分口径。预测用于离线评分，碰撞与控制需要闭环复验。
