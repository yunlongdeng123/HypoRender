# scene-065 · ST-P3 与 VAD 的 GPU 配对回放

```mermaid
flowchart LR
  A[已核验的三前摄观测和自车位姿] --> B[ST-P3 三时刻原版前向]
  A --> C[VAD 按 2 Hz 连续更新历史]
  R[三路黑色后摄] -->|对照| B
  R --> C
  B --> D[车辆和行人占据]
  C --> E[车辆框和规划点]
  D --> F[事后评分]
  E --> F
  G[真实世界中的 a17 车身和中心] --> F
```

- `stp3_gpu.json` 比较左前、正前、右前三摄与另加三路黑色后摄的原版 GPU 输出。每个窗口使用最近三次真实观测。每组独立检查 raw045、060、075、095，三摄另从 raw010 连续评到 raw095。配对数组顺序为三摄、补黑六摄。车身范围按栅格中心计算，前方区域为纵向 0–30 米、横向 ±6 米，共 1,440 格。异或统计逐格变化，覆盖率按真实足迹内的占据格数量计算。
- `vad_gpu.json` 使用原生 VAD-Base 的候选框和规划输出，每组从空历史开始。`actual` 沿用原始闭环观测。`nine` 只在 raw075 更换前摄，评到该时刻为止。`clean` 固定相同位姿，全程使用清理后的高斯图。命中条件沿用公共评分逻辑，最近真实车辆为 a17，候选车中心误差不超过 2.5 米，分数至少 0.30。
- `runs.json` 和 `receipt.json` 记录设备、源码、权重及输出的校验信息。每个模型独立进程运行，CUDA 张量分配器限额 7 GiB，启动前至少需 8 GiB 可用显存。该限额不包含驱动上下文。

远端在优云 `trackerlab/twogpu` 使用已准备好的原生模型目录。以下命令适用于输出路径为空的重放环境，已有结果时仅运行验收命令。不要覆盖已存在的原始输出。

```bash
bash run.sh gpu1 3_probe 6_probe 3_sequence actual nine clean
/root/autodl-tmp/envs/hyporender-cpu/bin/python verify.py gpu1
```

本地轻量验收可用 `python verify.py --local`。官方模型见 [ST-P3](https://github.com/OpenDriveLab/ST-P3/tree/69aabefd2610951d9e34238142776ed2228673be) 和 [VAD](https://github.com/hustvl/VAD)。

**免责声明**　两组都使用已发生的自车轨迹。ST-P3 的连通区域和 VAD 的候选框都不提供持续的目标身份。这些结果不能直接说明碰撞是否会改变，补黑后摄也没有真实后方画面可作真值。
