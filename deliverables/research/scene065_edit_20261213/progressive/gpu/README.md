# Scene-065 单变量编辑 · GPU 回放

[三目回放](index.html) · [自车横移](index.html?group=side&raw=58) · [a3 同步删除](index.html?group=delete&raw=80) · [同车距对照](index.html?group=matched&size=10&raw=160) · [轨迹与间距](../README.md)

```mermaid
flowchart LR
    A[世界状态与三目标定] --> B[S1 35K 三目重渲染]
    B --> C[逐路原生图]
    B --> D[需要修复的独立静态层]
    D --> E[固定参考 Qwen 与可见贡献合成]
    E --> F[三路分别运行 ReCam]
    C --> F
    F --> I[保留三路原始结果]
    I --> G[同帧同步与跨视角验收]
    G -->|重叠异常| J[各机位局部配准和亮度校正]
    J --> K[按原阈值独立复验]
    K -->|通过| H
    A --> G
    A --> L[固定坐标系的编辑前后 BEV]
    M[未编辑实拍与 35K 渲染] --> N[未编辑三目 ReCam]
    N --> O[同一 raw 的两行四列回放]
    L --> O
    G -->|通过| H[离线观测接口]
    H --> O
```

S1 35K 模型 SHA-256 为 `1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33`。车辆名称按候选页映射。每个方案仅改变一个对象，其余车辆沿原始时间运动。原生视频每路 199 帧，480 × 320，10 Hz。三路共享 raw000–198 索引。

9 组运动编辑完成 5,373 张原生图，a3 删除另有三路 597 张。工作台包含 30 路编辑原生视频与 3 路原轨迹视频。本机解码后的 6,567 帧原生 RGB 与 YUV 摘要均和远端一致。

## 左前视横移的快速对照

[raw058 灯杆](qwen.html?raw=58&focus=roi) · [raw145 车辆](qwen.html?raw=145&focus=roi) · [量化记录](checks/tri_quick_qwen.json)

```mermaid
flowchart LR
    A[左前实拍] --> C[直接参考或重投影]
    B[目标 35K] --> D[独立静态层与 a10]
    D --> E[固定参考 Qwen]
    E --> F[可见贡献合成]
    C --> G[外观来源四选一]
    B --> G
    F --> G
    B -->|固定几何条件| H[ReCam 局部推理]
    G -->|外观| H
    H --> I[四个独立时刻]
    I -->|初筛通过| J[连续 17 帧]
```

右移 0.25 米，raw039、058、077、145。除未编辑校准组外，四种输入共用同一时刻目标 35K 条件图。静态层固定参考为左前 raw070 全图，a10 车辆层固定参考为同车 raw146，40 步，seed 42。车辆使用原生可见域。a10 仅在 raw145 出现，此时自车已回正。

| ReCam 外观来源 | raw058 灯杆轴线误差（像素） | raw145 车身平均绝对误差 | raw145 车身青色像素 |
|---|---:|---:|---:|
| 原位实拍 | 18.61 | 5.62 | 0.03% |
| 目标 35K | 5.06 | 24.83 | 8.05% |
| 实拍重投影 | 5.56 | 5.62 | 0.03% |
| Qwen 分层合成 | 3.75 | 18.58 | 0.31% |

灯杆轴线误差按输出和目标 35K 的逐行绝对差取中位数。车身误差在 a10 原生可见域内对比同帧实拍，范围 0–255。回正时重投影与实拍输入相同。直接实拍参考仅保留约 0.35% 的灯杆位移。Qwen 修复后向左偏移过多，进入短测进一步检查时序。

远端工作目录为 `scene065_edit_20261213/metric/progressive`。用 `quick_composite.py` 核验已保存的 5 次 Qwen 调用并重建 4 张合成图，用 `quick_patch_measure.py` 复算 `quick06` 的原位校准及四路局部对照。单帧实验复制同一时刻至 121 帧，使用原有时间网格，12 步，seed 0，保留中心裁块。裁切范围见 [运行清单](checks/tri_quick06_patches.json)。缩短时间网格的原位校准失败，保留[失败记录](checks/tri_quick_invalid_controls.json)，不计入比较。正式三目、换道和完整视频验收单独记录。

### 连续 17 帧与未编辑对照

[同步回放与未编辑对照](sequence.html?raw=58&ref=1) · [分阶段测量](checks/tri_quick_seq01_effect.json) · [原位校准](checks/tri_quick_controls.json)

raw048–064 使用同一左前视，静态层新增 16 次 Qwen。raw058 的图层、输入、位姿和参考均与四帧筛查相同，复用同一次预测。合成保护的车辆像素共 5,548 个，变化为 0。a10 在此区间没有入镜。

在 ReCam 前，raw054–059 按全高测得灯杆轴线中心相对目标 35K 最大误差 0.74 像素。将同一区域裁成 512 × 160 送进局部 ReCam 后，原位对照也出现断杆。灯杆在检测区内至少 70% 的图像行能够定位，才计为该帧可定位。

| 未编辑对照 | 仅视频编解码 | 局部 ReCam，12 步 |
|---|---:|---:|
| 两端各重复 52 帧 | 6/6 | 0/6 |
| 镜像延拓 | 6/6 | 1/6 |
| 逐帧重复 4 次并镜像延拓 | 6/6 | 2/6 |
| 逐帧重复 7 次并补齐两端 | 6/6 | 1/6 |

第一组完成原位对照和 4 种外观来源的局部生成。其余三组在原位对照处停止。既有未编辑 121 帧原始上下文、全幅、50 步版本，在相同区域可以定位 6/6 帧，灯杆中心相对实拍的平均绝对偏差为 12.59 像素。本轮暂停全量，保留 Qwen 分层结果。下一步优先对照既有原位正式输入，分别检查裁切、时间上下文和采样步数的影响。

远端目录为 `quick_qwen_clip01`、`quick_seq01` 至 `quick_seq04` 和 `quick_codec01`。用 `quick_clip_compose.py` 校验 17 个 Qwen 输入，用 `quick_seq_layers.py quick_seq01` 复算处理前后指标，用 `quick_controls.py` 复算原位对照。回放媒体单独保留在本机 D 盘。

## 编辑前后对照

[同一时刻对照 · raw160](index.html?case=creep05&view=recam&camera=triple&raw=160)　上排编辑后，下排编辑前。从左至右依次为 BEV 轨迹、左前视、正前视和右前视。单击任意画面可放大，共用时间轴。展开「查看 35K 原生」可排查编辑后的原生图，支持同视场和完整原图。

BEV 左侧显示全程轨迹，右侧显示局部。两排以未编辑 raw160 的自车中心和航向为共同坐标系。实线代表已经行驶的轨迹，虚线代表后续轨迹。车辆位姿、在场名单和前车净距来自三维世界状态。[轨迹导出与状态核对](../../../../../_remote/scene065_edit_20261213/progressive/tri_bev.py)

下排使用 12 月 11 日保留车辆的 [597 帧 ReCam](checks/tri_reference.json)，采用实拍源图与 35K 条件图。上排将 35K 重渲染图或 a3 固定参考修复图用于两路输入。两排共用 raw000–198，独立解码并按 10 Hz 逐帧定位。[基线接入脚本](../../../../../_remote/scene065_edit_20261213/progressive/tri_reference.py) 核对 35K 权重摘要、机位、两个完整窗口和每一帧的播放时间戳。

<!-- tri-start -->
## 三目 ReCam 验收

**10 / 10 组通过同步与跨视角检查**，10 组完成下游接口全段读回。已核验 30 / 30 路，合计 5,970 / 5,970 帧。每路为 832 × 480、10 Hz。表中数字链接至各路采样记录，横线表示尚无已核验的 199 帧结果。

| 方案 | 左前 | 正前 | 右前 | 同步 | 跨视角 | 读回时刻 |
|---|---:|---:|---:|---|---|---:|
| [a9 前进 0.5 米](index.html?case=creep05&view=recam&camera=triple&raw=160) | [199](checks/tri_stream_creep05_front_left.json) | [199](checks/tri_stream_creep05_front.json) | [199](checks/tri_stream_creep05_front_right.json) | 通过 | [校正通过](checks/tri_aligned_creep05.json) · [原始未过](checks/tri_audit_creep05.json) | [199](checks/tri_readout_creep05.json) |
| [a9 前进 1 米](index.html?case=creep10&view=recam&camera=triple&raw=160) | [199 复用](checks/tri_stream_creep10_front_left.json) | [199](checks/tri_stream_creep10_front.json) | [199 复用](checks/tri_stream_creep10_front_right.json) | 通过 | [校正通过](checks/tri_aligned_creep10.json) · [原始未过](checks/tri_audit_creep10.json) | [199](checks/tri_readout_creep10.json) |
| [自车少走 0.5 米](index.html?case=stop_back05&view=recam&camera=triple&raw=160) | [199](checks/tri_stream_stop_back05_front_left.json) | [199](checks/tri_stream_stop_back05_front.json) | [199](checks/tri_stream_stop_back05_front_right.json) | 通过 | [校正通过](checks/tri_aligned_stop_back05.json) · [原始未过](checks/tri_audit_stop_back05.json) | [199](checks/tri_readout_stop_back05.json) |
| [自车少走 1 米](index.html?case=stop_back10&view=recam&camera=triple&raw=160) | [199](checks/tri_stream_stop_back10_front_left.json) | [199](checks/tri_stream_stop_back10_front.json) | [199](checks/tri_stream_stop_back10_front_right.json) | 同帧配准通过 | [校正通过](checks/tri_aligned_stop_back10.json) · [原始未过](checks/tri_audit_stop_back10.json) | [199](checks/tri_readout_stop_back10.json) |
| [自车多走 0.5 米](index.html?case=stop_forward05&view=recam&camera=triple&raw=160) | [199](checks/tri_stream_stop_forward05_front_left.json) | [199](checks/tri_stream_stop_forward05_front.json) | [199](checks/tri_stream_stop_forward05_front_right.json) | 校正通过 · raw111 切窗 | [校正通过](checks/tri_aligned_stop_forward05.json) · [原始未过](checks/tri_audit_stop_forward05.json) | [199](checks/tri_readout_stop_forward05.json) |
| [自车多走 1 米](index.html?case=stop_forward10&view=recam&camera=triple&raw=160) | [199](checks/tri_stream_stop_forward10_front_left.json) | [199](checks/tri_stream_stop_forward10_front.json) | [199](checks/tri_stream_stop_forward10_front_right.json) | 同帧配准通过 | [校正通过](checks/tri_aligned_stop_forward10.json) · [原始未过](checks/tri_audit_stop_forward10.json) | [199](checks/tri_readout_stop_forward10.json) |
| [右移 0.25 米](index.html?case=right025&view=recam&camera=triple&raw=58) | [199](checks/tri_stream_right025_front_left.json) | [199](checks/tri_stream_right025_front.json) | [199](checks/tri_stream_right025_front_right.json) | 同帧配准通过 | [校正通过](checks/tri_aligned_right025.json) · [原始未过](checks/tri_audit_right025.json) | [199](checks/tri_readout_right025.json) |
| [右移 0.5 米](index.html?case=right05&view=recam&camera=triple&raw=58) | [199](checks/tri_stream_right05_front_left.json) | [199](checks/tri_stream_right05_front.json) | [199](checks/tri_stream_right05_front_right.json) | 通过 | [校正通过](checks/tri_aligned_right05.json) · [原始未过](checks/tri_audit_right05.json) | [199](checks/tri_readout_right05.json) |
| [左移 0.5 米](index.html?case=left05&view=recam&camera=triple&raw=58) | [199](checks/tri_stream_left05_front_left.json) | [199](checks/tri_stream_left05_front.json) | [199](checks/tri_stream_left05_front_right.json) | 同帧配准通过 | [校正通过](checks/tri_aligned_left05.json) · [原始未过](checks/tri_audit_left05.json) | [199](checks/tri_readout_left05.json) |
| [a3 删除](index.html?case=delete_a3&view=recam&camera=triple&raw=80) | [199 复用](checks/tri_stream_delete_a3_front_left.json) | [199](checks/tri_stream_delete_a3_front.json) | [199](checks/tri_stream_delete_a3_front_right.json) | 通过 | [校正通过](checks/tri_aligned_delete_a3.json) · [原始未过](checks/tri_audit_delete_a3.json) | [199](checks/tri_readout_delete_a3.json) |

各摄像头分别推理，使用两个 121 帧窗口，正式采样每窗 50 步、种子 0。原始版在 raw099 切换。对重叠区有时序告警的组，校正版在同帧双窗中选取三路共同的切换点，表中标注变更的位置。使用当帧已编辑图作为源图和条件图，额外横移为零。三路共享世界时刻与编辑状态，保留各自曝光时刻与标定。

已复用 3 路同摄完整双窗，另有 20 路共用同卡、同模型、同输入方法的冷重放检查。复用要求 199 帧原生 RGB、实例归属、相机与曝光一致，逐项核对两个窗口共 242 对模型输入。按各自的世界状态重新验收。

扣除重复项后，正式 CUDA 采样合计 21.31 小时，短跑及冷重放合计 1.43 小时。另有第二窗入口验证、中断和重放开销。表中数字基于未压缩结果逐帧核验及 H.264 双端解码，接缝帧间平均绝对差范围为 3.79–10.34 灰阶。[清单](checks/tri_delivery.json) · [汇总](checks/tri_summary.json)

### 重叠视野

先在原生相机的重叠区域寻找投影和实例归属一致的局部匹配，再固定对应点计算输入及输出 RGB 平均通道绝对差。表中各项按时刻汇总，单位为 8 位灰阶。详细记录保留逐帧检查、报警位置、相机互换和时间错位对照。

| 相机对 | 有匹配时刻 | 35K | ReCam 输入 | ReCam 原始 | 交付版 | 交付版额外差异 P95 |
|---|---:|---:|---:|---:|---:|---:|
| a9 前进 0.5 米 · 正前与左前 | 199 | 8.60 | 8.60 | 11.53 | 10.58 | 4.51 |
| a9 前进 0.5 米 · 正前与右前 | 199 | 12.60 | 12.60 | 24.43 | 16.38 | 6.09 |
| a9 前进 1 米 · 正前与左前 | 199 | 8.60 | 8.60 | 11.53 | 10.58 | 4.51 |
| a9 前进 1 米 · 正前与右前 | 199 | 12.60 | 12.60 | 24.41 | 16.37 | 6.09 |
| 自车少走 0.5 米 · 正前与左前 | 199 | 8.21 | 8.21 | 10.77 | 9.94 | 4.49 |
| 自车少走 0.5 米 · 正前与右前 | 199 | 12.63 | 12.63 | 20.31 | 16.31 | 6.42 |
| 自车少走 1 米 · 正前与左前 | 199 | 7.67 | 7.67 | 10.54 | 9.61 | 4.18 |
| 自车少走 1 米 · 正前与右前 | 199 | 11.84 | 11.84 | 17.61 | 15.13 | 6.48 |
| 自车多走 0.5 米 · 正前与左前 | 199 | 8.13 | 8.13 | 12.29 | 11.07 | 5.51 |
| 自车多走 0.5 米 · 正前与右前 | 199 | 12.88 | 12.88 | 27.03 | 16.44 | 6.42 |
| 自车多走 1 米 · 正前与左前 | 199 | 7.94 | 7.94 | 12.61 | 11.05 | 5.69 |
| 自车多走 1 米 · 正前与右前 | 199 | 12.79 | 12.79 | 26.57 | 17.98 | 6.61 |
| 右移 0.25 米 · 正前与左前 | 199 | 8.54 | 8.54 | 11.45 | 10.50 | 4.74 |
| 右移 0.25 米 · 正前与右前 | 199 | 12.66 | 12.66 | 24.67 | 16.49 | 6.40 |
| 右移 0.5 米 · 正前与左前 | 199 | 8.56 | 8.56 | 11.47 | 10.60 | 5.05 |
| 右移 0.5 米 · 正前与右前 | 199 | 12.68 | 12.68 | 25.33 | 16.72 | 6.75 |
| 左移 0.5 米 · 正前与左前 | 199 | 8.59 | 8.59 | 11.38 | 10.49 | 4.35 |
| 左移 0.5 米 · 正前与右前 | 199 | 12.54 | 12.54 | 24.96 | 16.29 | 6.42 |
| a3 删除 · 正前与左前 | 199 | 8.60 | 8.60 | 11.48 | 10.53 | 4.45 |
| a3 删除 · 正前与右前 | 199 | 11.88 | 12.20 | 19.24 | 15.64 | 7.00 |

### a3 右前边界复核

首版 ReCam 右前有 25 处时间告警，同帧配准后仍有 23 处。停车后，固定参考合成范围延伸至墙边植被。收紧后，每帧在原车和删除引起变化的像素上保留原合成，其余位置仅允许在核心区外 12 像素内渐退。原始 135 张 Qwen 预测、正前及左前两路输入保持不变。

在 raw124–198 的 208 × 120 输入上，帧间 RGB 差的均方根从 2.26 降至 1.08，对应原生值为 0.90。首版右前两窗另计 50.42 分钟，原短跑与重放另计 12.10 分钟。[修复与归属记录](checks/tri_a3_review.json) · [首版合成](checks/tri_a3_first_summary.json)

### 显存与推理耗时

实测时间 2026-12-15 22:15:13 +0800。[执行记录](checks/tri_speed_receipt.json) · [逐窗对照](checks/tri_batch_bench01.json) · [时序上下文检查](checks/tri_tail_test.json)

横移三档独立生成两窗。每次去噪仅在当前摄像头、当前窗口内缓存渲染条件自注意力。每层逐位比对输入和旋转位置编码，时间门控、交叉注意力、噪声更新逐步计算。源图和条件图都解码，张量完全相同时可省去第二次 VAE 编码。

| 两个窗口各执行第 1 步 | 合计 CUDA 用时 | 峰值预留显存 |
|---|---:|---:|
| 依次执行 | 60.62 秒 | 13.13 GiB |
| 双批次 | 60.54 秒 | 22.23 GiB |

双批次只用于测量，正式生成保留逐窗采样。

| 缓存重放 | 原始去噪 | 缓存去噪 | 预留显存峰值 | RGB 一致 |
|---|---:|---:|---:|---:|
| 首窗 12 步 | 363.93 秒 | 309.20 秒 | 21.89 GiB | 121/121 |
| 冷重放 12 步 | 364.11 秒 | 309.28 秒 | 21.20 GiB | 121/121 |
| 第二窗 1 步 | 30.26 秒 | 30.19 秒 | 21.89 GiB | 121/121 |

两次 12 步去噪合计用时减少 15.05%。首窗冷重放使用已保存的两路编码。第二窗重新读取并独立编码。正式 50 步结果按窗口单独计时。

| 同卡正式 50 步 | 独立窗口 | 每窗去噪均时 | 预留显存峰值 |
|---|---:|---:|---:|
| 常规执行 | 24 | 1516.03 秒 | 13.82 GiB |
| 窗内缓存 | 22 | 1271.25 秒 | 21.89 GiB |

按当前交付中同次开机的不同窗口统计，缓存组每窗少用 244.8 秒，平均耗时减少 16.15%。每个缓存窗均记录到 1,470 次逐层命中和一次重复编码省略。逐像素对照范围见上方短跑表。

a3 正前视通过 Qwen 去噪模型与 VAE 同时常驻测试。短跑常驻样本 2 张，每张平均 128.18 秒，预留显存峰值 25.04 GiB。仅复用相同的固定参考 VAE 编码。

a3 右前视通过 Qwen 去噪模型与 VAE 同时常驻测试。短跑常驻样本 2 张，每张平均 127.08 秒，预留显存峰值 25.04 GiB。仅复用相同的固定参考 VAE 编码。

图文编码器分阶段常驻测试耗时未改善，保留为对照。10 张已比对输出，含模型加载、预处理和搬运的平均耗时为 137.98 秒/张。

图文编码优化测试已通过。10 张已比对输出，含模型加载、预处理和搬运的平均耗时为 114.05 秒/张。

独立计时中，图像块投影耗时 62.44 秒。用线性层替代原始三维卷积时，首张对照的 3,938 个元素不同，已排除。保留原始三维卷积，每张独立计算当前静态层的 4,056 个图像块。固定参考的 4,096 个图像块逐位核对后，从显存读取其投影。两路分别验证 3 张预测和合成，另有每路 2 张冷重放。

| Qwen 运行阶段 | 首张数 | 缓存命中数 | 首张均时 | 命中均时 | 峰值预留显存 |
|---|---:|---:|---:|---:|---:|
| 短跑 | 2 | 4 | 127.78 秒 | 98.19 秒 | 25.08 GiB |
| 冷重放 | 2 | 2 | 128.52 秒 | 98.07 秒 | 25.08 GiB |
| 正式 | 2 | 249 | 128.34 秒 | 98.82 秒 | 25.08 GiB |

表内采用每张图的原始预测记录计时。每次重新启动均先完整处理首张，再决定是否命中。

Qwen 正式 251 张中有 249 次参考投影命中。含两路首张，预测均时 99.06 秒。与[先前 6 张探针](checks/tri_cost01.json)的 136.78 秒相比，均时减少 27.58%。

ReCam 独立测速与重放墙钟合计 16.8 分钟，单列于正式采样以外。Qwen 短跑与冷重放另计。

<!-- tri-end -->

<details>
<summary>复核显存优化与逐帧输出</summary>

```mermaid
flowchart LR
    A[本帧 35K 独立静态层] --> B[本帧全部图像块投影]
    C[同摄固定参考] --> D[逐位检查并读取参考投影]
    B --> E[当前帧图文编码与 Qwen 40 步]
    D --> E
    E --> F[可见贡献合成]
    F --> G[每摄独立双窗]
    H[无需修复的 35K 渲染] --> G
    G --> I[逐层验证与缓存渲染自注意力]
    I --> J[逐步门控与 ReCam 50 步]
    J --> K[三目同步验收]
```

进入 AutoDL 的 `scene065_edit_20261213/metric/progressive` 现场。生产采样运行时仅执行只读核验，独立测速使用空闲设备和同一把 GPU 锁。

1. 在 ReCam 环境运行 `python -B tri_batch_bench.py --check` 核对原始双窗。用 `python -B tri_cache_probe.py verify logs/tri_cache01` 复核缓存短跑、重放、第二窗入口与原版逐帧摘要。首次测速使用 `run` 和新的输出目录。生产入口 `tri_fast.py` 分别绑定基础采样器和显存执行记录，历史回执由 `tri_fast_v1.py` 核对。
2. 在 S1 环境运行 `python -B tri_speed_receipt.py` 汇总时间。a3 的 `tri_a3_01/gate.json` 对应双路常驻测试，`encoder_test/pass.json` 对应固定参考投影测试。逐图计时和首张算子对照保存在各路 `encoder_sessions` 之下。每个进程用自身的第一张图重新建立缓存。推理时保留原有条件顺序、种子、40 步和独立图层。
3. 首版 a3 位于 `gpu_runs/delete_a3_full01/tri_a3_01`。执行 [同帧边界修复](../../../../../_remote/scene065_edit_20261213/progressive/tri_a3_replay.py) 生成 `gpu_runs/delete_a3_full02/tri_a3_02`。查看 `summary.json` 和双路 `paired.json`。使用 [右前重跑入口](../../../../../_remote/scene065_edit_20261213/progressive/tri_a3_queue.py) 重新采样并按原阈值复验。各路 `stream.json` 绑定两个窗口，`execution` 字段标明缓存。只有三路到齐且通过读回的场景计入验收。

</details>

### 原始输出与重叠区校正

[a9 前移 0.5 米原始版](index.html?case=creep05&view=recam&camera=triple&raw=160&version=raw) · [同帧校正版](index.html?case=creep05&view=recam&camera=triple&raw=160&version=aligned) · [raw042 路灯杆](index.html?case=creep10&view=recam&camera=triple&raw=42&version=aligned)

两档 a9 的原始 ReCam 都通过时间核对。右前视在白色皮卡旁生成一块明显偏亮的路面，左前视在 raw041–043 附近出现细杆位置差异。每档记录到 186 项跨视角告警，同一帧可触发多项。两个方向的原始回执均保留。

重叠区校正根据标定旋转投影计算权重，用同摄像头、同一时刻的模型输入限制边缘位移和低频颜色漂移，保留 ReCam 纹理。两档 a9 的三路中央各 424 列逐像素不变。按原阈值再次检查重叠、时间与拼接来源，并从下游接口读回 199 个时刻。a9 组右前与正前的重叠区平均差由约 24.4 降至 16.4 灰阶，右前整图平均改动约 0.64 灰阶。路面残影和灯杆边缘仍可见。

当运动告警超出双窗重叠区时，对受影响的摄像头进行同帧光流配准。只在当前 ReCam 输出中取样，局部位移上限为 15 像素，按当前机位的输入图误差改善程度确定校正权重，在告警前后各 10 帧内渐入渐出。该步骤可以改动视野中央，时标、物理位姿和车辆在场名单保持不变。

原始结果位于各组的 `tri/`，校正结果位于 `tri/align04/`。校正版独立使用 [AlignedObservations](../../../../../_remote/scene065_edit_20261213/progressive/tri_aligned_observation.py)，调用 `AlignedObservations(root, root / "tri/align04/audit.json")[raw]`。原图、两版审计和世界状态摘要相互绑定，保留原始在场名单及实例归属。

[自车多走 0.5 米](index.html?case=stop_forward05&view=recam&camera=triple&raw=103&version=aligned) 的原始右前视在 raw099、102、103 更像后一时刻的输入。对照同一时刻的另一窗，运动提前的告警仅出现在原始切换后的第二窗。三路共同改在 raw111 切换，在 raw104–115 的候选位置中，此处三路跨窗平均帧差最小。校正后逐帧复验，三项时间告警均已消除。原始时标、曝光位姿、帧数和两个窗口的 50 步结果保持不变。[原始检查](checks/tri_audit_stop_forward05.json) · [切换位置与复核](checks/tri_aligned_stop_forward05.json)

### 哪些结果可以复用

对照 [六个未编辑窗口与十组原生输入](checks/tri_cost01.json)，12 月 11 日未编辑版本的 726 份条件图都与本轮未编辑 35K 一致，726 份实拍源图均与本轮 35K 源图不同。这里的计数包含双窗重叠。当前版本在同一机位分别以 35K 或固定参考修复图同时作为源图和条件图。

| 编辑 | 可复用的完整视角 | 编辑对双窗的影响 |
|---|---|---|
| a9 前移 1 米 | a9 前移 0.5 米的左前、右前 | 两个侧视完全相同，正前从 raw131 起产生变化 |
| a3 删除 | a9 前移 0.5 米的左前 | 正前和右前各有独立的修复输入 |
| 自车停车四档 | 无 | 三路在 raw011–198 都有变化 |
| 自车横移三档 | 无 | raw021–095 有变化，后窗的 raw078–095 仍受影响 |

在 [raw000–120 的正式输出对照](checks/tri_protocol_compare01.json) 中，固定 35K 条件图、模型、种子、机位和采样步数，旧实拍源与当前 35K 源的结果没有一帧逐像素相同。正前、左前的 RGB 平均绝对差分别为 5.97 和 5.13 灰阶，两路均约有 9.5% 的像素至少一个通道相差超过 15 灰阶。

两档 a9 的正前视也显示了时序上下文的影响。原生图到 raw130 仍相同，ReCam 在切到后窗的 raw099 已产生差异。因此，只复用输入完全相同的整路双窗。每个目标场景单独核对世界状态、时间、标定、图像与可见实例，保留来源和目标的两份回执。

优化前，Qwen 的 6 次静态层探针与 ReCam 正式窗实测峰值预留显存分别为 20,214 MiB 和 14,148 MiB，合计比单卡 32,760 MiB 多 1,602 MiB。优化后分别在单进程中缓存固定参考投影和当前窗口的注意力结果。GPU 串行采样，同时由 CPU 预处理输入、验证同摄复用、检查重叠视野并读回离线观测。

<details>
<summary>12 月 14 日 08:00 中断记录与恢复方法</summary>

控制台显示 AutoDL 实例已关机。正前 ReCam 已完成 a9 缓起两档和自车少走、多走 0.5 米，共 4 组 796 帧。自车少走 1 米的 [首窗](checks/diag_stop_back10_first_01.json) 已完成 50 步，后窗采样期间断线。该组、自车多走 1 米和 3 组横移仍待完成正前 ReCam。a3 原生删除的 199 帧正前、右前同步回放已全部可用。[中断记录](checks/pause_20261214_0800.json)

<details>
<summary>恢复顺序和复核方法</summary>

1. 先检查 SSH、实例、启动时间、GPU 标识、剩余磁盘及运行中和待启动的任务。检查原目录的日志和完成回执，保留已有输出。已验收的 4 组不重算。
2. 启动身份改变后，在新目录按原 35K 和旧探针重放未完成组。以下命令只覆盖一个方案的原生输入核验。在 AutoDL 的 `metric/progressive` 目录，使用与原实验相同的 S1 环境与 CUDA 配置，确认新目录可用后执行。

```bash
python -B ready.py verify
python -B capture.py full stop_back10 stop_back10_full02 --reviewed-probe stop_back10_probe01
python -B replay_check.py stop_back10 stop_back10_full02
```

3. 新旧 597 张原生图、实例归属、原始相机和轨迹逐项相同后再进入 [ReCam 分阶段入口](../README.md)。重新核验短跑、重放与另一窗口入口。两窗采用同一新运行的身份和回执，旧首窗与中断的后窗单独记账。执行次序为停车少走 1 米、多走 1 米、右移 0.25 米、右移 0.5 米、左移 0.5 米。
4. 在新回执和解码摘要同步后再汇总结果。已发布的输入一致性分析对应 `da2c96e` 的比较脚本。恢复版支持在新运行目录读取唯一一份完成的双窗结果。

</details>

</details>

## [a9 缓起](index.html?group=creep&view=video&raw=160)

0.5 米和 1 米已分别完成三路采集。两条轨迹在 raw130 及此前保持原位，正前视首个像素变化均在 raw131。左前和右前视频分别与原轨迹相同。白车在 raw160 的可见归属像素数从 12,545 降至 11,219 和 9,877。车尾下方可见原车位留下的深色纹理，1 米时更明显。

### 同一输入在两条序列中的表现

两档 a9 缓起直到 raw130 的原生 RGB 全部相同。原生图首次分叉在 raw131。正式 ReCam 前窗的全部 121 帧也逐像素一致。后窗覆盖了后续动作，拼接后从 raw099 起，两组画面已经出现差异。

| 回放区间 | 两组间正前 ReCam 平均通道绝对差 | 相同帧数 |
|---|---:|---:|
| raw000–098 · 动作前，前窗 | 0.000 | 99 / 99 |
| raw099–130 · 动作前，后窗 | 0.805 | 0 / 32 |
| raw131–160 · 缓起 | 2.652 | 0 / 30 |
| raw161–198 · 保持 | 4.166 | 0 / 38 |

两个窗口都使用 50 步、种子 0。输出可能受到同一窗口内未来帧的影响。需要因果隔离的策略实验应使用当步世界状态产生的观测，离线 ReCam 用于单列的画质评估。[逐帧比较](checks/compared.json)

## [自车停车与横移](index.html?group=side&view=video&camera=triple&raw=58)

自车少走或多走 0.5、1 米。车距相近时，对照 a9 缓起与自车少走，比较右侧车辆和两侧车道线的视差。右移 0.25 米、0.5 米与左移 0.5 米在 raw058 达到各自最大偏移，raw096 回到原轨迹。

三组横移的三路画面都只在 raw021–095 发生变化。raw096–198 共 927 个归位后画面与对应原位图逐像素一致。[查看最大偏移](index.html?group=side&view=video&camera=triple&raw=58) · [检查回正时刻](index.html?group=side&view=video&camera=triple&raw=96)

| raw160 控制 | 前车净距 | 正前 a9 归属像素 | 左前变化像素 | 正前变化像素 | 右前变化像素 |
|---|---:|---:|---:|---:|---:|
| a9 前进 0.5 米 | 4.193 米 | 11,219 | 0 | 15,216 | 0 |
| 自车少走 0.5 米 | 4.193 米 | 11,043 | 134,683 | 151,902 | 144,115 |
| a9 前进 1 米 | 4.693 米 | 9,877 | 0 | 15,392 | 0 |
| 自车少走 1 米 | 4.693 米 | 9,605 | 143,390 | 152,935 | 148,645 |
| 自车多走 0.5 米 | 3.193 米 | 13,264 | 138,651 | 151,219 | 145,428 |
| 自车多走 1 米 | 2.693 米 | 13,702 | 149,675 | 152,781 | 150,590 |

四组自车停车在 raw011–198 的三路画面均有变化。对照 [0.5 米](index.html?group=matched&view=video&size=05&camera=triple&raw=160) 和 [1 米](index.html?group=matched&view=video&size=10&camera=triple&raw=160)，raw160–198 两种控制来源的同档前车净距差均低于 0.01 毫米。每路共 153,600 个像素，变化按同帧原生 RGB 任一通道有差异计数。[全序列核对](checks/motion.json)

### 自车控制开始前的画面

[少走 0.5 米](index.html?case=stop_back05&view=recam&raw=10) 和 [多走 0.5 米](index.html?case=stop_forward05&view=recam&raw=10) 从 raw011 开始改变位置。raw000–010 的 11 对原生图和送入模型的 832 × 480 RGB 全部相同，但 11 对离线输出均有差异，平均通道绝对差为 0.619 灰阶。差异出现在第一次窗口切换之前。[同帧输入与输出](checks/temporal_controls.json)

## a3 删除与固定参考

[raw059 右前下缘](index.html?case=delete_a3&camera=triple&raw=59) 保留的是 a17。按 35K 原生归属图统计，a17 在该机位删除前后均占 29,619 个像素。a3 在右前 raw070 和 raw090 分别从 1,485 和 20,819 个归属像素降至 0。[原生归属核对](checks/tri_a3_review.json)

正前、右前均已完成 199 帧同步合成。两路共享物理删除名单，各自按曝光时间和标定读取 35K 独立静态层。235 张原图中有明确的 a3 实例归属，另有 16 张处于进出画面的边界。固定参考 Qwen 共生成 251 张，40 步、种子 42，平均每张 99.06 秒。两路处理时长合计 6 小时 55 分钟，包含模型加载和预处理。左前使用同摄像头的完整双窗等价结果。

| 进入 ReCam 前 | Qwen 修复区间 | 修复帧 | 原生帧 | 原车位暗像素累计 | 受保护区域改动 |
|---|---|---:|---:|---:|---:|
| 正前 | raw000–115 | 116 | 83 | 81,009 → 9,057 | 0 |
| 右前 | raw064–198 | 135 | 64 | 256,580 → 0 | 0 |

在 raw064–115 的 52 个重叠时刻，正前、右前均使用独立修复结果。可见贡献合成后，以车体投影、实例归属和路面范围约束生成区域。正前残留的暗像素集中于 raw055–062，人工复核时可优先查看 raw059。[全量合成](checks/tri_a3_summary.json) · [逐时刻配对](checks/tri_a3_paired.json) · [交接区域](checks/tri_a3_handoff.json) · [双路冷重放](checks/tri_a3_gate.json)

<details>
<summary>早期三对样例与标线问题</summary>

[实际图层的六图复核](checks/tri_a3_audit01.json) 中，正前 raw070 暗像素从 1,627 减至 162。右前 raw090 的 1,569 个错误白带像素全部恢复至原生值。六图的已保护邻车和可见动态区域中，发生额外改动的像素均为零。下方三对图记录第一版固定参考结果，供定位问题。

[199 帧双路同步](index.html?group=delete&view=video&camera=pair&raw=80) · [进入双路视野](index.html?group=delete&view=video&camera=pair&raw=66) · [离开正前视野](index.html?group=delete&view=video&camera=pair&raw=102) · [逐帧状态](checks/a3_sequence.json)

按原生可见归属统计，删除前的 a3 出现在正前 raw000–101、右前 raw066–198。两路共同可见 36 帧。同步删除后，每个时刻的两路 a3 归属像素均为零。左前全部 199 帧与原位图逐像素一致。正前 raw102 还有 712 个像素发生变化，右前 raw064 已有 43 个像素发生变化。可见归属和颜色变化的起止帧不同，删车按统一状态执行。

正前和右前共用每个 raw 的世界状态、原始时间和删除名单。两路分别保留传感器的曝光时刻、位姿、内参和新生成的静态层。三个探针的右前曝光比正前晚约 10 毫秒。两路均读取同一份物理状态，按相同 raw 配对。

| 同步对照 | 正前原 a3 归属像素 | 右前原 a3 归属像素 | 删除后两路 | 画面观察 |
|---|---:|---:|---|---|
| [raw070](index.html?group=delete&view=qwen&camera=pair&raw=70) | 5,847 | 1,485 | 0 / 0 | 右前边缘的车尾消失，正前车底阴影变淡 |
| [raw080](index.html?group=delete&view=qwen&camera=pair&raw=80) | 6,600 | 10,354 | 0 / 0 | 两路同时清除车体，正前白色皮卡接地感弱 |
| [raw090](index.html?group=delete&view=qwen&camera=pair&raw=90) | 3,320 | 20,819 | 0 / 0 | 右前双斜线误生成，标线检查未通过 |

6 次 Qwen 首跑累计 820.664 秒，6 次独立冷重放累计 816.617 秒。每次都核对原始静态层、模型输入、预测和合成 RGB。每一对的正前和右前都使用自己的图层，6 组重放分别与首次预测和合成逐像素一致。[同步记录](checks/a3_pair.json) · [非编辑区域变化](checks/paired_quality.json)

</details>

<details>
<summary>第一版固定参考的暗斑与道路标线诊断</summary>

| 位置 | 原 a3 归属像素 | 删车后暗像素 | Qwen 后暗像素 | 原车体外通道平均绝对差 |
|---|---:|---:|---:|---:|
| [正前 raw070](index.html?group=delete&view=qwen&camera=front&raw=70) | 5,847 | 1,627 | 112 | 7.56 |
| [右前 raw090](index.html?group=delete&view=qwen&camera=front_right&raw=90) | 20,819 | 3,439 | 0 | 7.88 |

上表对应最先采样的两个机位，计入上述六张图。两张图及其重放累计 544.37 秒，峰值显存预留 19.74 GiB。[正前记录](checks/qwen_front.json) · [右前记录](checks/qwen_front_right.json)

正前的大片暗斑消退，同时可见路面颗粒增强和白车车底阴影减弱。右前新增两条斜向白带。取右下角 240 × 80 区域，要求原始和原生删车图在 5 × 5 邻域逐像素相同，并避开已有亮线。52 个扫描行共检出 1,569 个双带像素，平均亮度上升 51.18 灰阶。两条新带方向约为 −39° 和 −41°，原两条车道线约为 +9° 和 +10°。该画面未通过标线检查，a3 的 Qwen 修复停在三对关键帧，未扩展至全段或送入 ReCam。[白线核对](checks/line_audit.json)

沿这 1,569 个像素回查独立静态层，模型输入的平均亮度为 96.51，Qwen 预测已升至 147.67。合成时每个像素的静态可见贡献与独立透明度之比均为 1。异常来自本次静态层生成，合成保留了这一变化。[逐阶段核对](checks/bands.json)

</details>

<details>
<summary>首批单路 ReCam 接缝诊断</summary>

<!-- recam-start -->
## 正前视 ReCam 时序检查

已独立解码 4 组正式结果，共 796 帧。片段按原生 RGB 比较。各行给出 raw098 到 raw099 的帧间平均通道绝对差，两列单窗结果分别只用同一个窗口的连续两帧。跨窗列对应实际回放。raw103 列比较 raw102 和 raw103。单位为 8 位灰阶。

| 方案 | 前窗内部 | 后窗内部 | 跨窗 | 跨窗减两窗均值 | raw103 | 复验 |
|---|---:|---:|---:|---:|---:|---|
| [a9 前进 0.5 米](index.html?case=creep05&view=recam&raw=99) | 4.00 | 3.94 | 6.62 | +2.65 | 3.91 | [明细](checks/diag_creep05_finish_01.json) |
| [a9 前进 1 米](index.html?case=creep10&view=recam&raw=99) | 4.00 | 3.93 | 6.51 | +2.55 | 3.86 | [明细](checks/diag_creep10_finish_01.json) |
| [自车少走 0.5 米](index.html?case=stop_back05&view=recam&raw=99) | 3.84 | 4.01 | 5.73 | +1.81 | 3.90 | [明细](checks/diag_stop_back05_finish_01.json) |
| [自车多走 0.5 米](index.html?case=stop_forward05&view=recam&raw=99) | 3.80 | 4.06 | 6.23 | +2.30 | 3.88 | [明细](checks/diag_stop_forward05_finish_01.json) |

正式采样共 400 步，CUDA 采样用时 12,381.0 秒。工程短跑、重载重放及另一窗入口另计 3,095.1 秒。每组检查全部 43 个重叠时刻。切换至完整原图可查看中心裁剪以外的车底。跨窗帧差同时包含物体运动和窗口切换带来的变化，数值只用于定位复查。[统计记录](checks/recam_summary.json)
<!-- recam-end -->

</details>

## 复核方法

- 三目原生探针共 171 张编辑图和 54 张原位对照。10 个方案都复核了同一时刻的 CPU 与 GPU 渲染，最大单帧通道平均绝对差低于 0.0013 灰阶。全量采集再次逐帧核对探针时刻的原生图和实例归属。
- a3 删车在 raw070、080、090 分别使用两路当帧独立静态层和同一张固定道路参考。Qwen 采用原组 C 的 40 步、种子 42。将静态层颜色增量按原生可见贡献和独立透明度合成。暗像素按 RGB 三通道均值低于 50 计数。
- [三路执行](../../../../../_remote/scene065_edit_20261213/progressive/tri_run.py) 分别核对模型、机位、世界状态、输入图和两窗身份。先做 12 步短跑、从保存的编码输入冷重放 12 步和另一窗的 1 步入口验证。短跑和冷重放累计至少 600 秒。[批量推理](../../../../../_remote/scene065_edit_20261213/progressive/tri_fast.py) 在同一启动实例、同一 GPU、采样器、权重及输入方法下沿用这次验证，35K 与 Qwen 输入分别核验。每个新窗口独立保存 50 步记录和图像摘要。[复用核对](../../../../../_remote/scene065_edit_20261213/progressive/tri_reuse.py) · [队列](../../../../../_remote/scene065_edit_20261213/progressive/tri_series.py)
- [同步和视野检查](../../../../../_remote/scene065_edit_20261213/progressive/tri_audit.py) 逐帧核对世界状态、图像摘要、拼接来源、视频时间戳并检测相机互换和时间错位。前视与两侧分别按标定用 17 个逆深度平面检查重叠区域。固定原生对应点后，对比扩散前后色差，使用预设工程报警阈值。低运动画面单列无足够运动信号的时刻。
- [下游读取](../../../../../_remote/scene065_edit_20261213/progressive/tri_observation.py) 使用 `Observations(root, root / "tri/audit.json")[raw]`，一次返回世界状态、三个 RGB、各路标定、曝光与原生归属图。同步或跨视角检查未通过时默认拒绝读取。现场为 AutoDL 的 `/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric/progressive`，每路回执记录运行目录、采样窗口、输入和校验摘要。
- [本机解码记录](checks/decoded.json) 逐项核对图片、视频字节及 199 帧解码摘要。同一字节流共用解码结果。像素统计均来自远端原生图，视频采用 H.264 供回放。

**免责声明**　短测的裁切区域、时间上下文和采样步数均与正式版不同。原位对照未通过，短测无法独立判定 Qwen 的全幅时序表现或多视角迁移效果。两排的差异包含源图和重叠区校正的影响。ReCam 双窗为离线观测，同窗内的未来画面可能影响先前时刻。额外横移零米位于模型训练偏移集合以外。同步与重叠区检查用于发现异常，缺少新视角实拍真值，不能单凭这些检查认定全图几何、阴影和时序完全正确。车辆在场、占用和碰撞由原生世界状态决定。
