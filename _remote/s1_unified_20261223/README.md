# S1 三目相机与动态时钟

[5K 三目配对评测](gpu5k.html) · [训练与复核](GPU5K.md) · [前置相机诊断](index.html) · [CPU 验收](records/cpu.json) · [运行环境绑定](records/ready.json)

```text
原始 RGB、雷达、标定、轨迹
          ↓
    按曝光对齐的针孔相机 ──→ 065 可编辑刚体、道路与阴影 ──┐
          └────────────→ 692 刚体、骨架与时变形变 ────┤
                                                    ↓
                                    统一投影与光栅化 → RGB、深度、可见性
```

本次合并标定、投影约定与高斯光栅化调用。保留两场景的外观、初始化与优化策略。065 使用三阶球谐函数、带有界残差的刚体车辆和道路阴影，692 使用视角相关颜色与 24 关节行人。065 采用基于扫描方位的逐车时间近似，692 以现有正前轨迹为时间锚点做插值。训练代码与数据在优云，原实验目录保持原样。

## 带卡验证与 5K 评测

scene-065 已完成独立短跑、正式 5K 训练和 597 幅原轨评价。117 幅留出图的 LPIPS 从旧版 0.3126 升到新版 0.3486，配准成功从 14/48 降到 13/48。保留旧 S1，暂缓更长训练。下文记录训练前的输入诊断与启动条件。

## 训练前验收

- [相机误差](records/optics_check.json)覆盖 597 个视图。主统计使用共同可测的 10,394,835 个 TOP 首回波点与相机对应。P95 按点汇总，依次为旧版 3.914 px、统一像素约定和去畸变 4.052 px、再统一曝光位姿 4.084 px、再校正逐列读出 0.724 px。详见 [Waymo 传感器定义](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/dataset.proto)和[相机投影实现](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/wdl_limited/camera/camera_model.cc)。
- [时钟审计](records/clock_check.json)按 0.1 × (0.5 − atan2(y,x)/(2π)) 秒估计每辆车的采样时刻。用世界水平速度推进至目标列，与同步框比较。同步框不进入训练。065 高速车 651 例含 S1 未建模车辆，按现有可编辑车辆筛选为 552 例，未补偿与按扫描补偿的均值分别为 6.99 和 1.48 厘米。
- [训练入口](records/test065.json)验证 199 时刻的标定、16 辆车、种子、可见性、采样顺序、位姿残差梯度、增密投影与道路证据。训练时仍用原加载器计算并核对世界归一化，优化器采样之前三路相机全部切换至物理输入。旧正前资格仅用于道路及编辑损失。通过 160 个训练时刻与 39 个留出时刻的分离检查。
- [道路与阴影](records/priors.json)沿用原始三维路面和光照初始化。静态颜色监督只采可信的可见路面。删除 a9 后，逐条检查其他保留车辆的盒体与观测视线是否相交。跨帧背景证据仅剩 2 像素，不能依赖该损失补全背景。对照测试发现，仅修剪近面或直接使用三目稀疏地面均无满足全部条件的样本。
- [692 适配](records/bridge692.json)复核原 35K 状态和两种分辨率的物理相机。复用已校正自车运动的观测，车辆、关节与形变分别查询各机位曝光时间。
- [历史对照](records/baseline.json)沿用 scene065_consistency_20261221 的实拍、S1 35K 和 OmniRe-noSMPL 40K。颜色和二维配准复算全部 597 幅。用 18 幅原 S1 做相同输入回归，新增评分入口与原入口一致。后续同时保留中心曝光校正图的 PSNR 和旧物理画布的独立评分。

## 复核和下一阶段

优云工作目录为 `/root/HypoRender/_remote/s1_unified_20261223`，现场为 `/root/autodl-tmp/_wsjob/s1_unified_20261223`。旧 S1 训练代码依赖同级的 `S1_front3_vehicle_box_only_20261210`。源文件、原始数据与准备后的资产使用 [装配清单](records/assembly.json) 和 [CPU 绑定](records/ready.json) 定位。每项检查均需保留 Python 断言。

已准备好现场，可直接重复以下只读输入核验。该操作仅刷新现场的 CPU 就绪回执。

```bash
cd /root/HypoRender/_remote/s1_unified_20261223
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
CUDA_VISIBLE_DEVICES='' "$T" -B launch065.py check
```

在保留原始依赖的空白实验现场重建时，按以下顺序执行。完整输出放在远端 SSD。原始数据和旧结果见相邻实验目录。装配器在产生训练目录后拒绝重建同一版本。

```bash
(
  set -eu
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
  for split in four clip all; do "$P" -Bu prepare065.py "$split"; done
  "$P" -Bu clock_check.py
  "$P" -Bu optics_check.py
  "$P" -Bu priors.py
  "$P" -Bu bridge692.py audit
  "$P" -Bu assemble.py
  "$T" -Bu test065.py
  "$P" -Bu compare065.py audit
  "$T" -Bu launch065.py check
  "$P" -Bu freeze.py
)
```

**原启动方案**　带卡时，先复核启动身份、GPU、挂载空间及排队任务。065 工程短跑的独立入口为 `"$T" -Bu launch065.py smoke`。从原始种子开始，600 步断点完整恢复、11 步重放，2K 进入阴影分支，累计至少 600 秒 CUDA 事件时间，再冷启动评价与评分。首轮工程损失差容限沿用旧版 0.002。训练和工程重放分开记账。正式入口按 5000、10000、20000、25000、30000、35000、40000 分段显式选择，仅接续已验收的正式断点。首轮只建议先看 5K。692 另有独立短跑入口，未列入 065 队列。

**免责声明**　相机对应和同步框反映输入几何与时间对齐。有关 5K 的结论以配对评测为准。旧 OmniRe 拟合所有时刻，旧 S1 有 39 个留出时刻，两者跨相机指标不能充当同训练条件的泛化比较。
