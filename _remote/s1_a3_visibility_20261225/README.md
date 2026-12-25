# Scene 065 · a3 车身、阴影与路面遮挡

[交互报告](index.html) · [同点比较](records/comparison.json) · [冻结输入](records/pre.json) · [投影分解](records/footprint.json)

```text
标注、轨迹 → 保留和删除名单 → 3D 有向框占用及自车碰撞查询
                ↓
冻结 5K 高斯 → 三目物理相机 → 保留、仅关 a3 阴影、删除 a3
                ↓                        ↓
      a3 单独限制尺度并复测 → 可见权重、深度与颜色 ← 补偿后的 LiDAR
```

## 复现入口

在优云 `/root/HypoRender/_remote/s1_a3_visibility_20261225` 工作。实验目录为 `/root/autodl-tmp/_wsjob/s1_a3_visibility_20261225`。P 指向 hyporender-cpu 的 Python，T 指向 drivingeditor 的 Python。使用项目已登记的环境和物理视场 5K 路面监督候选。父版本 eb96ad33235716bec71852f15984714751d20663，断点 SHA-256 见 anchor.py。复跑使用独立输出目录，保留原实验和原始输入。

1. 无卡运行 P pre.py。复核激光投影、曝光、原始共视点、名单与 3D SAT。P verify_run.py cpu 验证文件与活动任务。
2. 带卡运行 T probe.py probe p01，进程退出后运行 P verify_run.py p01。恢复训练器仅用于前向，按原版本复原加载器写回的变换矩阵。验收后立即关卡。
3. 无卡运行 P measure.py probe p01、P figures.py、T kernels.py。用 g++ -std=c++17 -shared -fPIC -O3 splat.cpp 构建共享库，输出到实验目录的 splat.so。P footprint.py 复核单车投影，P cpu_cap.py 计算尺度干预的单车对照。
4. 读取 records/hypothesis.json，仅对 a3 各主轴标准差做一次 0.10 m 上限干预。带卡运行 T cap.py probe c01 并用 P verify_run.py c01 验证，关卡。无卡运行 P compare.py、P extra.py、P reveal.py、P review.py、P report.py。图像在实验目录 figures 和 extra 下，本机通过 D 盘目录连接访问。Git 只存代码、页面和轻量记录。
5. 对应曝光时刻的相同激光束由接收相机各自的读出位姿和运动补偿决定。每条光线前景贡献为光栅器的有序可见权重之和。将 a3 高斯中心光轴深度划为 20 档，中间 18 档每档 0.30 m。只累加上界早于路面深度减容差的档，得到前景贡献下界。容差为 0.15 m 加实测光轴深度的 2.5%。双视角覆盖与可见性检查用 0.5 权重作诊断分界。分箱权重和与原光栅通道逐像素复核。车身深度为仅 a3 的可见权重归一化一阶矩。未对新露出区计算实拍误差。
6. 单车 CPU 分解在相同投影、姿态、2D 协方差和截断下，按各核的负对数透射率累加。在完整渲染已确认的强遮挡处，逐点归一后等权统计各组份额。单车分解忽略其他层透射，完整 GPU 渲染负责验证实际效果。

**免责声明**　单车诊断仅覆盖指定机位、时刻和模型。有限帧重复观测不代表独立场景。原生高斯的深度矩和遮挡权重是渲染诊断量。有向框占用查询不替代闭环驾驶验收。

