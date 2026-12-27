# Scene-065 · a11 近场静态遮挡的追溯与冻结干预

[交互报告](index.html) · [计算记录](records/comparison.json) · [配准与几何原诊断](../s1_registration_20261227/README.md)

```text
训练回波与初始点 → 6 个断点的 UID、同源序号与出生步 → 近场累积遮挡
                                                   ↓
训练激光逐束穿越 → 真实回波、柱状结构、动态框保护 → 固定 717 个静态 UID
                                                   ↓
冻结 15K → 三目原值渲染 → 临时不透明度置零 → 恢复并逐值核验
                        ↓
       车辆可见贡献与配准、同束深度、连续性、删车路面
```

## 结论

原始 15K 模型保留。选定的 717 个高斯仅在内存中临时置零。共 12 路离散、48 路连续、13 路路面读出，离散与连续重叠 12 路，去重为 61 路。全部原值恢复后逐字段重放一致，留出 RGB 与历史输出最大通道差 0。未更新训练状态。

| raw044 左前 · a11 | H15 | 临时抑制 | OmniRe 40K |
|---|---:|---:|---:|
| 静态层贡献 | 83.80% | 31.66% | — |
| 车身可见贡献 | 16.17% | 68.28% | — |
| 正向 / 反向相关峰值 | 0.548 / 0.520 | 0.933 / 0.929 | 见交互页 |
| 双向配准偏移 | 未通过 | 1.321 px | 0.459 px |
| 左前合成深度绝对误差 | 51.676 m | 19.319 m | 7.795 m |
| 同束双目深度达标 | 0/51 | 0/51 | 36/51 |

四个留出时刻共 251 条有效几何束，三组依次达标 56、56、204。a11 的配准通过 3/4 → 4/4，三例共同成功样本偏移 1.447 → 1.456 px。颜色按正前减左前的 RGB 差与实拍差值的绝对残差计，时刻等权 18.52 → 15.87。raw039 颜色退化，raw049、054 不变。

### 机制

- [初始点](training/lineage394304.json)来自训练 raw001 的车顶激光第一回波，束号 78166，车道区域。其周边 30 cm 的稳定路面参考比种子低约 0.36 m。原始位置到 raw044 时已落在左前相机后方。
- [断点](records/trace.json)显示 2K 已有 70 个同源存活点，5K 达 2,089 个。相同视线下，该家族在 5K、10K、低分辨率 15K、高分辨率 15K 的近场累计遮挡估计为 39.3%、19.4%、61.4%、83.5%。全家族 19,252 个点中，只有 588 个直接命中这 51 束。另有一个不同来源的点。
- [出生方式](training/clone_proof.json)由程序顺序约束。普通增密依次分配克隆前缀和两段父序相同的分裂子代。允许后续剪枝留下任意空位，以两个都存活的配对子代源序号不同来排除不可能的分裂区。35 个批次合计枚举 813,415 种分配，1,110 种未被排除，全部解均将这 588 个点归入普通克隆。
- [存活机制](training/training.json)中两条训练分支都先清零累积半径再检查屏幕尺寸，119 次普通增密涉及该判断。同样的 50 px 合成高斯在 5 px 剪枝阈值下，经普通增密存活，直接剪枝则被移除。左前基础静态深度监督仍在，冲突区屏蔽深度，缺少沿射线自由空间项。12K 重置将不透明度封顶到 1%，此后出生的 503 个命中点占最终合成权重 65.1 个百分点。
- [激光筛选](lidar/summary.json)和[独立复核](lidar/verification.json)只用 160 个训练时刻。按真实位姿计算中心到射线段的距离，要求 6 cm 内穿越、跨位置与跨方向支持，近回波或竖向结构支持均否决。raw044 余下 89 个点中，45 个触发柱状保护，其余 44 个穿越证据不充分。剩余累计遮挡约 30.61%。
- [连续片段](control/clip_depth.json)在 RGB 变化区的 129,688 个传感器有效偶数格检查覆盖。1,415 格从 ≥0.5 降到 <0.5，路面 377 格。raw045 左前还出现一个 43 像素的高覆盖骤降区。没有新增低于 0.1 的空洞。raw044 白杆核心 69/69 仍有覆盖。[原删车对照](records/road_check.json)13 路数值不变。因局部覆盖下降，停止扩大抑制范围。

### 下一轮分开验证

保留原 H15，仅增加步数检验 a7 右前车尾、a3 偏移、a11 遮挡和双目深度。静动态增密、区域增密和不透明度重置均已结束，位置学习率在 30K 到达下限。[35K 入口](scale/continue35.py)已通过[无卡检查](scale/cpu.json)。真实短跑、状态恢复、35K 与新的三目复评均未执行。

错误遮挡独立从普通克隆处切入。为新增点记录父 UID、位置、半径、梯度、剪枝理由。只在多次激光穿越、无表面支持且群体遮挡高时限制新增克隆。同步验证后层覆盖，跟踪真实杆件和路面。屏幕剪枝修复单独做对照，保留当前阈值风险记录。

### 复现

优云代码根目录为 /root/HypoRender/_remote/s1_nearfield_20261227。数据根目录为 /root/autodl-tmp/_wsjob/s1_nearfield_20261227。使用同机归档的 s1_registration_20261227 射线和 s1_d_hires_20261227 的 H15。基线完整状态 SHA-256 为 1eea6c0cc2b2a48d542d68c899b43fedf537574e65c64bc7bd0c8b24b6cc0209。输入定位与筛选见 [同源记录](records/trace.json)，渲染清单 SHA 见 [capture 字段](records/comparison.json)。图像留在数据根目录 figures 下，[图像清单](records/plots.json)给出大小与 SHA，本机通过目录连接读取。

在已有归档上重建轻量报告，仅需最后的无卡评分段。从头复现时使用独立输出目录，保留既有渲染和清单。代码中的目录名取自脚本父目录。

```bash
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
J=/root/autodl-tmp/_wsjob/s1_nearfield_20261227
export PYTHONPATH=../s1_d_hires_20261227:../s1_registration_20261227
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p records
$T -B states.py
$T -B states.py D02 D05 D10 D15 H14 H15
$P -B lidar/extract.py
$P -B lidar/score.py
$P -B lidar/verify.py
cp "$J"/lidar/{summary,verification}.json lidar/
$P -B trace.py
$T -B training/audit.py
$P -B training/lineage394304.py
$P -B training/clone_proof.py
$T -B control/capture.py --stage check
```

带卡阶段在独立目录运行单次 `bash gpu.sh`。该脚本取得 GPU 互斥锁，并在子进程内重新设置可见设备和模块路径。四个离散时刻通过后才执行连续片段。工程执行与科学判定独立，本轮进程正常结束，短片保护检查未通过。

```bash
$P -B score_case.py
$P -B control/clip_depth.py
$T -B control/road_check.py --input "$J/road" --out records/road_check.json
$P -B attribution.py
$P -B plots.py
test -e figures || ln -s "$J/figures" figures
$P -B build.py
```

**免责声明**　本次为针对单场景已知失败样本的局部干预。OmniRe 在全部 199 个时刻拟合，H15 使用 160 个训练时刻。UID 只能约束最后一次出生方式，早期祖先可能分裂。直接干预验证了近场遮挡对当前图像的影响，初始高度差、剪枝缺陷、监督缺口各自的因果效应还需独立训练实验。
