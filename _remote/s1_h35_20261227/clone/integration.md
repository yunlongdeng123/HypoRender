# 逐时刻高程校正的接入与验收

本页是只读坐标审计。拟合由 space.json 的160个训练时刻提供，raw030 零点仅作参考。评测所需39个留出时刻在两侧训练时刻间按 raw 线性插值。所有数值实验只在 CPU 内存中进行。

```text
训练 TOP 回波 → 逐帧相对高程 → 唯一坐标表 Δ(raw)
                                 ├→ 正前与三目曝光相机 → 同帧 RGB、光轴深度不变
原始激光、点、框 ──────────────────┼→ 同源平移 → 重新筛点、拟合地面、融合路面
                                 └→ 车辆位姿与编辑 → 阴影、删除和可见性
                         冻结原世界到模型的变换 → 从零训练 → 同参考重评
```

## 统一变换

以米为单位定义 Δᵢ = (0, 0, −offset_m[i])。空间点与局部到世界矩阵的平移列加 Δᵢ，世界到局部矩阵右乘 Trans(−Δᵢ)。已在模型坐标的点只加 T[:3,:3] @ Δᵢ。T 的世界竖直轴为 [−0.0001395938, 0.0044146238, −0.0183251553]，直接改模型 Z 会同时错方向和尺度。只在一层执行。世界坐标调整后，局部点、相对旋转、同帧传感器外参、光轴深度和像素索引应保持不变。不要单独重定原点。

实际训练入口为 s1_surface_20261226/D/runtime，路径均相对该目录。先在新目录制作全套带版本的清单。inputs/pose 和 cache 现为历史符号链接，不能就地写。相机、PLY、观测框、表面图、证据、协议、恢复状态和评测输出分别记录原始摘要、坐标表摘要、源 raw、坐标版本。任何跨版本引用均须明确坐标域。

## 从初始化到编辑

| 入口 | 可原样沿用 | 需要重建或变换 |
|---|---|---|
| base_code/train_pair.py:63–88，engine/scene/waymo_loader2.py:334–390、540–599 | 历史正前图、K、相对外参、车体系 velodyne、时间、原 scale 及 T | TrackBank 在 Scene 前载入 T。对齐后重新 PCA 会再转 3.991°。冻结旧 T、原相机范围和旧尺度，禁止加载器覆盖；正前位姿加一次 Δ。同步修改 s1_d_hires_20261227/fixed.py 的加载导出校验和 source_transform.py 的绑定。 |
| base_code/front3_data.py:49–125 | 物理三目图、畸变映射、分辨率、掩码与时间戳 | 训练侧视和所有物理评测使用 T_source_world_from_camera。T_world_from_camera 和 T_world_from_ego_exposure 若被其他路径读取，同帧平移一次。每次修改后重建逆、c2w、投影缓存、camera_center 及清单。dual.py 仅放大视图，不再平移。 |
| base_code/editable_models.py:29–111、180–226 | 车辆身份、尺寸、局部朝向、可用性、运动残差约束 | 统一变换 editable_observations 的 ego_world、camera_pose_world、center_world、world_from_actor，包括非训练车辆以保护遮挡。按原方法补缺后再加各自 raw 的偏移，不能把最近有效帧的偏移搬到缺测帧。更新 body_boxes、fixed_body_samples 与 body_centers。 |
| engine/scene/waymo_loader2.py:298–326；engine/scene/gaussian_model.py:250、872 | 原 PLY 行、颜色、时间及同源车辆框判别 | 全部 482771 静态及 672078 动态点的 nx 与 time 一致，均来自训练帧。按源行 raw=round((nx+1.98)/.02) 加 Δ，先重算全时刻10cm动态点排除，再做全训练车体排除。车辆局部点在同源平移下应相等，初始尺度却在局部化前由多时刻 kNN 决定。若冻结车辆尺度，应显式从原同序输入计算，单独记录。 |
| code/models.py:36–52；code/capture_box_init.py:29–70 | capture_row_mask.npz 按 PLY 原行保存的同帧判别 | 按新筛选顺序重绑捕获掩码，并对新增路面补点追加 False。更新原生 UID、xyz_model、排除数、摘要与映射；保留坐标和优化器完整性断言。不能复用 native_capture_mask。 |
| engine/scene/paper_sgcm.py:331–393 | 拟合算法与超参 | 独立读取 pose 首帧、静动态 PLY 和 T。使用校正后的首帧锚点、源点、排除、车体范围和地面重建，检查 sgcm_transform_matrix.txt 优先级。 |
| joint_layers_shadow_20261129/ops/prepare_cpu.py:20–84 | 历史正前缓存的图、标签、sky、相机深度、K | 更新 camera_*.w2c。用新 SGCM 平面做 25cm 选择，重算 20cm 体素、法向、颜色、视角数、误差和 road_target 的可见、隐藏与近邻。source_raw 只是接近中值颜色的观测，不能代表融合坐标来源。旧脚本开头读历史 checkpoint，应改用本次 CPU 平面并在新目录重建。 |
| code/road_masks.py、median_depth.py、surface_loss.py | 两侧 RGB 掩码来自同帧观测，保持原数组并验证 | 右前中位深度跨时刻，须以校正的 world_support.xyz 与目标相机重算。s1_directed_split_20261226/pixel.py 和 build_targets.py 保持原投影、时间邻域排除和车体编号。更新 targets 清单及 MANIFEST。 |
| code/shadow_objectives.py:41–68、rendering.py:35–99 | SH / R / domain 设置 | 重算路面受光面、shadow_reference.light_tangent、shadow_domains 的 xyz、xy、actor10/21 和证据摘要。完整 shadow_targets 的 handoff 损失当前关闭。原制备程序在本地 _remote/shadow_takeover_20261201/verified_source_snapshot/ops/，依次 prepare_shadow_evidence.py、prepare_spatial_material.py、prepare_domain_points.py，先替换硬编码旧 ROOT。 |
| base_code/pair_witness.py:18–100，confidence.py:41–129，code/checkpoint.py:21–81 | 原采样日历、损失、训练随机种子 | 重新生成删除监督、保留车框遮挡、置信度、分裂与阴影邻域。旧固定续跑的 hardlink、2K 共享前缀、模型优化器状态、SGCM 与路面近邻缓存都不能跨坐标版本复用。 |

## 曝光查询与编辑

按同一 raw 分组的真实观测，所有传感器共享该帧 Δᵢ。TrackBank 若已对每帧中心加偏移，查询曝光时间 t 时，应对插值位置额外加 Δᵢ − lerp(Δ,t)，旋转、残差、身份和原曝光时间保持。可用 pose_for(camera) 与 base_pose_for(camera) 同步接入 editable_raster_state、投影约束、confidence、阴影和编辑。相机时刻不可通过四舍五入曝光时间推断。曝光偏移引入的最大配对误差可达 2.255cm。速度特征的时间差分在同一查询锚上取样，避免把偏移变化当成车体垂直速度。连续自由相机查询若没有 raw，应在统一的连续时间坐标系下同步插值自车与所有目标。

scene065_edit_20261213/gpu_backend.py 中的 map_to_model、calibration 和编辑共轭依赖固定地图偏移。历史 raw070、金图及固定35K状态只能用于旧版。接入新模型时更新地图与重建之间的原点定义，位姿绝对查询只平移一次，世界位姿变化矩阵采用同一坐标变换作共轭。删除名单、检测标签映射、交通事件、地图平面轨迹和碰撞状态独立；不能让渲染补偿改变世界中的实体。车体和阴影投射应使用同一位姿。

## 验收顺序

1. 零偏移重放要求原始训练划分、相机、筛选顺序和旧路面计数一致。非零偏移在 camera_shift.json 中复核历史199和物理597个视图，215796个点位投影的双精度最大差小于 4×10⁻¹³ px。漏移一侧中位偏差 7.56 px。该项约束同源投影，训练后的新图可变化。
2. entrances.json 验证普通点筛选。原版 427152 个，修正后 424883 个，少 3069 个、增 800 个。原 PLY 第429812行保持，原生行号394304变391761。ground_shift.json 验证候选平面和体素，原版 65100 个，校正后 75328 个。保存每个新缓存的视图、点数、坐标版本和摘要。
3. 训练与恢复在隔离目录验证。D 右前同帧直接激光仅审计中位目标，不能用于选标签。median_shift.json 直接对照210954个有实测激光的共享训练像素，中位监督目标的平均绝对误差由14.68cm降至8.44cm。正式比较保留原始 RGB 与固定颜色标定列，重新拟合颜色另列。
4. 同 raw 的 890 束共视光轴深度、原始配准窗口与可见性可复用，前提是投影与观测身份核对一致。跨帧局部匹配、外点、自由空间穿越与删除支撑均重算。s1_a3_visibility_20261225/world_support.npz 可按 raws 逐行平移，再用 s1_median_seam_20261226/support_pair.py:38–57 重投影。s1_h35_20261227/eval/road.py 的旧哈希与固定数量保留到旧列，新列另绑摘要，并用同一新参考重评全部模型。reveal_shift.json 给出只替换参考时的支撑与分数变化。
5. 对新模型重新建立未编辑、删除、平移和加塞的同步对照。先四个离散时刻，再连续片段，核对身份、未编辑区域、保留车辆遮挡和地面覆盖。

免责声明

这是针对当前坐标表的只读 CPU 诊断。未改训练、缓存或模型，未验证新模型渲染、编辑或仿真性能。世界高度偏移的成因仍待独立确认。
