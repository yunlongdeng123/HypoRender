# scene-065 车队与行人配对回放

两条策略使用项目页同一对轨迹。起点为 raw070，终点为 raw150，每组 81 个状态，时长 8 秒。物理引擎提供在场名单、运动与接触时刻。车载三目由 S1 独立成像，固定观察位单列。

```mermaid
flowchart LR
  W[配对仿真状态] --> T[按相机曝光插值]
  C[三目标定] --> T
  T --> V[车辆刚体与阴影]
  T --> P[31 号行人骨架与形变]
  B[35K 三维场景] --> R[统一深度排序]
  V --> R
  P --> R
  R --> O[三目 RGB 与可见性]
  O --> A[投影与删除复核]
```

## 运行

在优云的 `scene065_traffic35_20261220` 目录运行。环境变量 `Q` 指向训练工程 `scene065_articulated31_r2`，`PY` 指向训练所用 Python，`CK` 指向正式 35K 完整状态。训练工程与当前工程应位于同一服务器。结果目录首次使用须为空。

```bash
args=(--job "$Q" --states physics/pair.json)
"$PY" -B renderer/check_bridge.py "${args[@]}" --out checks/bridge_cpu.json
"$PY" -B renderer/render_pair.py "${args[@]}" --stage full --observer --check-only --out checks/geometry
```

训练进程释放锁后，逐轮核对车辆形体、行人遮挡、世界位姿、车辆阴影与时序。每轮通过后再运行下一条。

```bash
gpu=(--job "$Q" --states physics/pair.json --checkpoint "$CK" --observer)
"$PY" -B renderer/render_pair.py "${gpu[@]}" --stage four --scale 2 --out review/four
"$PY" -B renderer/render_pair.py "${gpu[@]}" --stage clip --scale 2 --out review/clip
"$PY" -B renderer/render_pair.py "${gpu[@]}" --stage full --scale 2 --out review/full
```

- `four` 检查 raw070、112、130、138。正前与辅助机位逐对象删除再恢复，分别记录像素变化、删除后目标残余、移除 a9 或 a20 后行人新增可见质量。
- `clip` 覆盖 raw130–146，检查接触前后、行人遮挡及姿态补段。全段覆盖每组 81 个状态。
- 中断后以相同参数加 `--resume`。绑定代码、输入、分辨率及 checkpoint，已写出的图像按 SHA-256 复核。
- `manifest.json` 逐帧记录 K、曝光位姿、三维框与投影、可见性和媒体摘要。`checks.json` 汇总时钟、投影、身份与成对对照。投影框是像素边界坐标，右侧和下侧端点不包含在框内。可见率取深度排序后的目标 alpha 总量除以独立渲染 alpha 总量，分母接近零时为空。
- 每辆车的中心、航向与在场状态均由物理轨迹决定。用仿真自车相对原轨迹的变换更新各相机实测曝光位姿。白色作业车 a19 与上装 a23 的相对位置在视觉层固定，保留原物理轨迹。相机时刻在 10 Hz 仿真状态间按实测曝光偏移插值，最后一步固定终点。车辆滚转与俯仰取同一原始时刻的姿态，原日志在该车离开后取最后可用值。
- `left`、`front`、`right` 使用三目标定。可选的 `observer` 固定在地图坐标，两个策略共用机位，单独检查遮挡关系。影像仅保留在实验服务器及获准的本地回放位置。

**免责声明**　原生 S1 回放用于检查这对物理轨迹的可视化结果。两组接触统计沿用物理实验，未用新 RGB 再次驱动策略。仅有独立资产的 13 辆车和行人 31 可按物理轨迹渲染，其余在场对象可能缺失或残留于静态背景。人体采用 24 关节骨架、线性混合蒙皮与可变形高斯，raw145–150 的姿态取自同人步相相近的 raw135–140，世界位姿保持仿真值。固定观察位取 raw110 正前相机的实测位姿和内参。该回放不计入 199 帧三目 ReCam 交付。
