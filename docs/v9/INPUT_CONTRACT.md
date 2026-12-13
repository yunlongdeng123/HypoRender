# S1 冻结输入合同

CPU 命令使用仓库外的 `inputs/`；所有图像固定为 480×320。公共数组保留原始 raw 帧号索引，当前完整数组含 199 帧；子集不重编号。

```text
inputs/
  manifest.json
  poses.npz
  ground.json
  vehicle_regions.npz
  observation_masks.npz       # 仅 --evaluate 需要
  frames/166/
    native_static.png        static.png
    native_joint.png         joint.png
    native_delete_a9.png     delete_a9.png
    native_a9_alpha.png
    native_a20_rgba.png      a20.png
    geometry.npz
    observed.png             # 仅 --evaluate 需要
```

| 字段 | 定义 |
|---|---|
| `manifest.frame_ids` | 升序、不重复的原始帧号，范围 0–198 |
| `manifest.frames[raw].baseline_contains_observed_rgb` | 必填布尔值；指明已有选中结果是否含实拍 RGB 后处理 |
| `native_static/joint/delete_a9.png` | 原生独立静态、联合图和移除 a9 图，8 bit RGB |
| `static/joint/delete_a9.png` | 本帧已有选中结果，8 bit RGB；构成同一个基线组合 |
| `a20.png` | 本帧已选皮卡素材，必须为 RGBA；所有变体保持文件内容 |
| `native_a20_rgba.png` | 原生皮卡独立 RGBA；用于原生支撑保护 |
| `native_a9_alpha.png` | 原生 a9 透明度，8 bit 单通道 |
| `poses.K_raster` | `[N,3,3]`，对应 480×320 像素网格的内参 |
| `poses.T_camera_from_world` | `[N,4,4]`，世界坐标到相机坐标的变换 |
| `ground.ground_proxy.plane_world` | 归一化法向的世界道路平面 `[nx,ny,nz,d]` |
| `vehicle_regions.regions_packed` | `[N,320,60] uint8`，沿宽度 `packbits` 的车辆区域 |
| `vehicle_regions.targets_packed` | 同形状，目标车辆区域 |
| `observation_masks.clear_packed` | 同形状，仅供固定实拍可见评价域使用 |

每帧 `geometry.npz` 包含四个 `[320,480]` 有限浮点数组：

| 数组 | 单位与约定 |
|---|---|
| `static_depth_m` | 米；已按独立静态 alpha 归一化的期望光轴 z 深度，非欧氏射线距离 |
| `static_alpha` | 独立静态层 alpha，范围 [0,1] |
| `keep_static_weight` | 保留 a9 的联合渲染中，静态核 alpha*T 的贡献和 |
| `remove_a9_static_weight` | 移除 a9 后对应的静态可见贡献和 |

权重须满足 `0 ≤ W ≤ static_alpha`；alpha 为零时 W 也须为零。`local_edit.py` 使用 0–255 灰阶，`visibility.py` 的联合 RGB 和差值使用 [0,1] 浮点。

命令会在生成输出前验证帧号、来源字段、图像尺寸和 RGBA 模式、可逆相机矩阵、归一化道路平面、几何有限值及权重范围。输出目录必须新建或为空，且与输入互不包含。原始输入不会被写入；`--link-inputs` 仅供将冻结输入视作只读时使用。
