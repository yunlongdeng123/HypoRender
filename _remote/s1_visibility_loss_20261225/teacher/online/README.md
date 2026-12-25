# Scene-065 在线蒸馏监督适配器

```text
训练时刻 + 未编辑世界 + S1 学生快照 → 新视角渲染 → 冻结教师 → RGB 目标 + 像素分区
                                              ↓
三目审核回执 + 来源摘要 → 完整版本发布 → SSD / latest.json → 当前版本读取
                                                       ↓
当前 S1 同位姿渲染 → 有效静态像素颜色 L1 → 静态球谐系数独立梯度 → 训练器合并
```

## 调用约定

`step` 是已完成更新数。用 `due(step)` 判断刷新时点，首代在 35000 步保存学生后、35001 次更新前生成。每代覆盖 3000 次更新。38000 步必须刷新，刷新未通过时不能使用过期目标。每个独立训练分支使用独立的本地 SSD 缓存目录。

- `review_request(spec)` 对已完成的三目数据生成待审 JSON。外部评审核对同一批次的共视关系、遮挡、编辑保真、时序稳定性后写入独立文件。五个判断项默认全为否，任何一项未通过均拒绝发布。
- `publish(root, spec, dry_run=False)` 校验并冻结本批目标，返回 JSON 可序列化的 receipt。完整版本写入后原子替换 latest.json。同一批重复发布幂等，刷新中断后可用同一份输入重试。旧版本字节保留作为审计依据。
- 训练器将 receipt 随 checkpoint 保存。恢复时调用 `restore(root, receipt, step, dry_run=False)` 并校验全部目标。若恢复时正到刷新点，使用该步冻结的学生快照发布或幂等重试。禁止自动把其他分支的最新版本挂给旧 checkpoint。
- `consume(root, receipt, step, ordinal, pred, static, raw=..., camera=..., index=..., pose_sha256=...)` 是正式训练入口。调用方提供当前学生对同一机位和位姿的渲染，RGB 为浮点 [3,H,W]，取值 [0,1]。返回无梯度标量、按参数名组织的独立梯度和有效像素数。正式入口禁止使用预览回执。
- `load_sample(root, receipt, step, ordinal, dry_run=True, device='cpu')` 和 `gradient(pred, target, masks, appearance)` 供单机位或 35K 前的工程预览。appearance 是参数名到可求导叶张量的映射，可选键为 `static._features_dc` 和 `static._features_rest`。

独立梯度使用 PyTorch autograd.grad 求得，不改变参数已有的 .grad。主训练器完成原生 backward 后，在优化器更新前将选定权重乘以返回的独立梯度并合入同名静态球谐系数。使用混合精度时先完成梯度反缩放。避免在辅助渲染上注册触发增密统计的反向钩子。训练器保留原有几何、位姿、车辆及真实观测更新路径。

## 输入清单

| 层级 | 字段 | 内容 |
| --- | --- | --- |
| 批次 | step, seed, origin, edited, samples | 已完成步数、非负整数种子、real、空数组、按消耗顺序排列的样本 |
| 批次 | student_file, student_sha256 | 原生完整状态文件及其 SHA-256，旁边附加 .json，校验 COMPLETE_STATE_SAVED、步数、大小及摘要 |
| 批次 | teacher_file, teacher_sha256, world_file, world_sha256 | 固定教师来源清单和未编辑世界清单及各自摘要，刷新时保持不变 |
| 批次 | review_file | 外部已审核的 JSON，正式发布时提供 |
| 样本 | raw, input_raws, camera, index | 原始时刻、全部输入时刻、相机名、该时刻的虚拟轨迹索引 |
| 样本 | pose_file, pose_sha256, reference_file, reference_sha256 | 位姿和内参记录、参考图或参考图清单及其摘要 |
| 样本 | target, masks | 单张 RGB PNG 和同画布 NPZ，发布时自动计算摘要 |

文件使用绝对路径，摘要为小写 64 位十六进制。输入时刻必须包含 raw，无重复，范围 0–198，排除除以 5 余 4 的留出时刻。正式发布要求每个 (raw, index) 都覆盖 CAM_FRONT_LEFT、CAM_FRONT、CAM_FRONT_RIGHT。训练数据提供方需如实列出教师所有参考时刻，记录教师版本、权重摘要及配置。预览允许只给来源摘要，合成单测仅可使用预览模式及 synthetic_test 标志。

NPZ 的 static、visible、reliable、accepted、vehicle、edit 均为 [H,W] 二值布尔或整数数组。前四项须同时为真，排除车辆及编辑区域。有编辑标志的整批输入或无可用静态像素的样本均拒绝发布。颜色 L1 按全部有效像素的三个通道等权取均值。

## 进程接口

```sh
export CUDA_VISIBLE_DEVICES=''
P=/root/autodl-tmp/envs/drivingeditor/bin/python
"$P" -B online_cache.py publish --root "$CACHE" --spec "$SPEC" --dry-run > "$PREVIEW_RECEIPT"
"$P" -B online_cache.py restore --root "$CACHE" --receipt "$PREVIEW_RECEIPT" --step "$STEP" --dry-run
"$P" -B online_cache.py review-request --spec "$PRODUCTION_SPEC"
"$P" -B online_cache.py publish --root "$CACHE" --spec "$REVIEWED_SPEC" > "$RECEIPT"
"$P" -B online_cache.py restore --root "$CACHE" --receipt "$RECEIPT" --step "$STEP"
```

每条命令成功时向标准输出写一份 JSON。调用方须检查子进程成功退出后再保存 receipt。预览和训练分别使用 preview/ 和 training/。上游负责冻结学生、渲染、教师推理、真值来源记录和审核，训练进程负责把有效 receipt 及采样游标持久化。

## 验证

```sh
CUDA_VISIBLE_DEVICES='' /root/autodl-tmp/envs/drivingeditor/bin/python -B test_online.py --work /root/autodl-tmp/_wsjob/s1_visibility_loss_20261225/online_tests
```

免责声明：本目录 test_receipt.json 仅记录 CPU 合成小样本的缓存、恢复和梯度验证。实际教师输出、三目审核、正式训练及重建效果须分别记录。

