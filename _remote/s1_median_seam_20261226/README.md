# Scene-065 三目亮度接缝和右前路面几何

[交互报告](index.html) · [颜色对照](records/evidence.json) · [OmniRe 对照](records/omni.json) · [共同配准](records/intersection.json) · [独立 5K 训练](records/depth.json)

```text
                  物理视场 ＋ 静态路面 RGB
                     ↙                 ↘
         冻结原 5K，重放三目           右前 a3 框内的静态道路
            ↓                            ↓
  共享场景 ＋ 天空方向场              多时刻深度中位数
            ↓                            ↓
   按物理相机独立合成 RGB             静态层深度损失
       ↙    ↓    ↘                       ↓
    左响应 正前响应 右响应              重新训练 5K
       ↘    ↓    ↙                       ↓
    三目 RGB、分层与删车检查  ←  共同留出帧和激光点  →  路面与车辆几何
```

## 判断

- 原底座的右前画面在正前共视边界出现竖向亮度跳变。天空方向的跨相机亮度差实拍 32.64、原底座 2.16。共享环境图向共视区写入了两路折中的颜色。按相机独立做全图颜色映射只能轻微压低接缝。
- 颜色候选 `supported` 在冻结场景上同时拟合共享天空方向修正和各相机响应。原底座、候选、OmniRe 40K 的右前绝对接缝为 9.71、3.39、6.10。相同三组的车辆局部配准成功数为 17、17、39，分母 48。当前选择保留颜色候选，继续单独验证几何和编辑。
- 右前路面中位深度监督的独立 5K 已完成。四时刻共同高覆盖深度 MAE 从 0.633 m 降到 0.278 m。与此同时，4,304 个实测点中深度准确且不透明度达到 0.5 的点数从 2,446 降到 1,699，删车后低覆盖区域增大。暂不采用该损失，保留监督目标。详见[逐点迁移](records/transitions.json)和[删车核验](records/four.json)。正式 5K 断点 SHA-256 为 `876ef09569e401dc2d8865d1250cd8269ba2bc7baf58dbe4bcf2b852c31b6390`。

## 输入和口径

主对照使用原始静态路面 RGB 版本 `s1_road_fov_20261225/road` 的 5K，SHA-256 为 `8f69fd748375f8bdd5a46ce7eb86cbf587988fc98c66e467ac0ded7973206be9`。训练抽样记录覆盖 160 个时刻的 480 个观测。留出时刻为 raw004 至 raw194，间隔 5，三前视共 117 张。OmniRe-noSMPL 拟合全部 597 张，40K 对照采用相同物理视图。5K 历史对照只有 raw004、039、119、134、194 共 15 张，列为独立小样。

1. 在原生 480×320 像素上，将相机射线旋转到邻机的成像平面，天空按无穷远计算。选实拍有效平坦天空行，沿水平方向对比两侧各 6 像素的亮度均值。由共视指向独享，先减实拍，再减相邻两处对照。取绝对值前的有符号量用于分层归因。右前有符号超额 +9.691 = 环境相对实拍 +18.927，加高斯颜色与衰减 −9.231，再加裁剪与量化 −0.004，数值有舍入。宽带核验采用同一批行，直接比较相距 43 像素的两条带与实拍的差异。
2. 画质在统一 832×480 画布上算 PSNR、SSIM、LPIPS。色差残差为共视点上预测的有符号 RGB 差减去实拍有符号 RGB 差，再按通道取绝对值并平均。车辆、静态分开，时刻、相机对、目标构成一个统计单元，每单元至少 30 点。天空方向单独计算 Y′，不混入激光点。
3. 图内接缝按时刻等权。以连续 10 个原始时刻为一块，重采样 5,000 次构成主对照的配对差区间。基线分层与宽带诊断为 20 时刻一块、3,000 次。颜色拟合只读训练图。留出帧用于本轮探索性筛选和复核。
4. 局部配准采用双向二维偏移，报告覆盖率与共同成功子集均值和 P95。三组同实拍共用 16 个成功单元。仅对比原底座和颜色候选时为 17 个，平均 2.293 → 2.278 px。删除 a3 的四时刻小样按 raw069、079、084、094 三目检查，后期右前五时刻单列。

## 颜色模型

合成前的高斯颜色贡献为 P，不透明度为 α，环境颜色为 E，输入为源世界射线 ω。在已学习的环境方向上双线性查询共享角度残差 D，其余方向保持原环境。对每台相机的合成图应用固定的 RGB 仿射响应。

```text
C = P + (1 − α) × (E + active(E) × D(ω))
display_rgb = C @ M[camera] + b[camera]
active(E) = any(E != 0.5)
```

0.5 是这份冻结环境立方体的未优化初值，原训练仅对天空区域路由环境梯度。用抽样的相机输出误差拟合矩阵，环境使用 1° 网格、经度环绕。每机位以固定相位每 4×4 像素取 1 个有效位置。像素与相距 12 像素的同图天空差分分别按样本数归一化，差分损失权重为 1/2。网格和响应正则强度分别为 1、0.005 × 机位样本数。先验分别为零修正和单位映射。通过交替求解共享场与相机线性系统最小化最终显示 RGB 误差。

`sky_response.SkyCamera` 输入 S1 的 `render`、`env_rgb`、`alpha` 和同一物理查询的源世界方向。输出新增 `display_rgb`，不覆写分层数据、车辆标签和深度。旋转过的训练世界射线需要先变回源世界。先调用一次该模块，再进行显示裁剪和量化。路面深度候选沿用原版颜色输出。

## 复现和存储

优云代码位置为 `/root/HypoRender/_remote/s1_median_seam_20261226`，SSD 根目录为 `/root/autodl-tmp/_wsjob/s1_median_seam_20261226`。权重、逐帧数据、分层数组和求解器状态留在服务器。报告图片按 `records/figures.json` 逐个校验后从 SSD 的 `figures/` 引用。发布版没有媒体时仍可交互查看真实剖面和曲线。

- 训练前先由前序 `s1_directed_split_20261226/build_targets.py` 生成深度目标。`isolate.py` 固定运行目录、训练合同和差异，`compact_io.py` 提前缩放前相机监督，`check_loader.py` 逐帧比较加载结果。原始场景缓存由优云共享。实际启动器 `start.sh` 绑定这次的构建摘要和启动身份，按顺序执行 `native.py`、`stage_space.py road`。带卡工作结束后执行 `release.py road` 核验，切换无卡执行 `post.sh` 归档、评分与交集检查。生成颜色图集和配对记录后执行 `transitions.py` 补充路面逐点统计与不透明度对照图。
- 复核颜色分支的依赖顺序为 `seam/seam.py` → `seam/layers.py` → `seam/layers.py --brief` → [单通道对照](color/README.md) → `angular.py` 和 `angular_eval.py` → `forward.py` 和 `forward_eval.py` → `control.py` 和 `control_eval.py` → `restrict.py` 和 `restrict_eval.py` → `no_diff.py`。角度模型依赖原 5K 重放的未量化分层。各脚本的模型输出使用独立目录，已有模型按 SHA-256 校验后直接复核。
- 单通道对照中的 `image_only` 经键序复核。早期 `joint` 是逆向拟合，`forward_eval.json` 中沿用的 `delta_joint_vs_*` 键存放正向拟合的配对差区间。最终对照使用 `restrict_eval.json`。`score_pair.py` 为之前遮挡实验的聚合器，本轮用 `compare_scored.py` 规范名称后再输出。四帧记录里的 `unchanged_left` 表示每个模型内部左前删车前后图像相同。
- CPU 复核顺序和配置如下。目录变量指向 SSD，`P` 为 hyporender-cpu，`T` 为 drivingeditor，均禁止 GPU 可见。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
V=/root/autodl-tmp/_wsjob/s1_median_seam_20261226
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
for a in env affine gradient forward sky_only tied supported no_diff; do
  "$P" score.py "$V/angular/$a" "$V/score_$a"
  "$P" compare_scored.py "$a"
done
"$T" omni.py
"$P" score.py "$V/omni40" "$V/score_omni40"
"$P" compare_omni.py
"$T" operator_test.py
"$P" wide.py
"$P" figures.py
"$P" evidence.py
```

**免责声明**　颜色矩阵为显示 RGB 的经验校正。环境初值判据与当前冻结底座绑定。删车复核使用归档 8 位图及透明度，原生画质用未量化分层。单场景同轨观测无法证明新视角泛化、可编辑世界几何和下游驾驶结果。
