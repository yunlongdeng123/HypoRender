# 场景 065 车辆身份复核

**当前结论为 BLOCK。** 597 幅训练图均已核查。旧投影对顺序敏感，右前 a2 连续 81 帧零命中。全量版第 22,199 步停止，最新完整恢复点为 22,000。暂停标记继续生效。详见[实例质量与训练准入协议](../../docs/v91/INSTANCE_QUALITY.md)。

```text
扫描与三维轨迹 → 时间对齐 → 可见回波 ───┐
原图与标定 → 训练加载器 → 实际身份核心 ─┤
源点与位姿 → 初始化点归属 → 逐点追溯 ───┼→ 准入回执 → 拒绝当前数据
评测标签与渲染 → 同框复评 → 逐车误差 ───┘
```

## 复核

在原实验服务器本目录执行。大文件保留在 `/root/autodl-tmp/_wsjob`。同名作业目录存放可见回波、隔离候选和可视化素材。相邻的全量作业目录保存训练输入、日志、预测和恢复状态。确认两处可用空间后再复核。

```bash
set -e
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
df -B1 -T / /root/autodl-tmp/_wsjob/s1_mask_roster_20261230
"$P" -IB ../../tests/test_instance_quality.py
"$P" -IB projection_guard.py --test
"$P" -IB test_preflight.py
status=0
"$P" -IB preflight.py || status=$?
test "$status" = 2
"$P" -IB report.py
```

- `initialization_audit.py --gate` 回查点云与源回波。通过原始种子核验只代表归属证据通过。对历史版本，完整性还依赖已封存的第零步回执。
- `projection_guard.py --verify` 在 597 个视图复核三种绘制顺序。训练真实标签由 `train_labels.py` 核对。激光回波由 `laser.py` 建立，`confusion.py` 核对身份。相机证据见 `focus_camera.json` 及 `clusters.json`。
- `fusion.py` 只用相邻时刻生成候选，`validate.py` 用当前时刻回波和图像轨迹检查。`side_only.py` 保留正前标签及静态区域。`postcheck.py` 只用于事后右前专项复核。
- `eval_overlap.py` 重算原框内三种 LPIPS，`rerank.py` 比较共同窗口与候选评分范围。U10 为原版 B6，F10 为全量且修补 a3 的 B6，Omni40 为已有 OmniRe 40K。紧凑结果与相对路径校验摘要见 `results.json`。本地交付在主报告旁放置 `masks.html`、`cases/`、黑车诊断页、历史快照、协议和回执。

## 新版本接入

本目录复核冻结的历史作业。新版本在独立目录建立训练前的扫描、点云与掩膜清单，不能依赖未来的训练输出。数据构建器按扫描合并静态与动态候选，写入前调用 `validate_initial_points` 并收集全部问题。保存后按行回读复核，实际加载器再核对全部视图。以原始扫描、候选数组及加载器回读的散列作为初始化证据。首个真实试跑还需核对第零步回执。

使用 `check_views`、`observation_findings`、`decide` 和 `require` 绑定当前版本。训练调用点必须同时核对独立重算、历史回执与暂停标记。任何新版本均需实例绑定、质量证据和重新试跑。禁止把复核旧输入的失败回执改写成通过。旧 worker 的只读兼容仅限已锁定的一次入口改动，正式训练仍要求全部散列完全一致。

**免责声明**　车身证据来自稀疏激光回波和二维轨迹，尚无完整的逐像素实例真值。候选方案只用于复核。
