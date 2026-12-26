# Scene 065 · a3 定向分裂与路面深度目标

[交互报告](index.html) · [GPU 对照](records/paired.json) · [三组交集](records/triage.json) · [独立复核](records/replicate.json)

```text
S1 物理 FOV ＋ 静态路面 RGB 5K
   ├─→ a3 定向分裂 → 三目渲染与删车 → 车身覆盖和测距复核 → 不采用
   └─→ 固定静态层 ─────────────────────────────┐
训练集静态路面点 → 按时刻去重 → 跨时刻中位数 ─┴→ 右前静态深度候选 → 梯度测试
```

保留 8f69fd74 开头的 5K 基线。分裂在内存中临时生效。训练候选只新增右前静态深度项。两项相互独立。世界状态控制在场、删除与占用。

## 定位和复核

- 代码在优云 `/root/HypoRender/_remote/s1_directed_split_20261226`。SSD 目录为 `/root/autodl-tmp/_wsjob/s1_directed_split_20261226`。基线位于同级 `s1_road_fov_20261225/road/job/formal_SH/complete_005000.pt`。分裂方案云端副本见 [archive.json](records/archive.json)。
- 交互报告在工作区用 `figures` 目录连接到 D 盘的 6 张精选图。优云复现时在独立展示目录放入页面、脚本、样式和 records，再将该目录的 figures 指向上述 SSD 目录下的 figures。图像、权重、深度数组及原始渲染均不进入 Git。
- CPU 使用 `/root/autodl-tmp/envs/hyporender-cpu/bin/python`。PyTorch 测试和 GPU 使用 `/root/autodl-tmp/envs/drivingeditor/bin/python`。下列 CPU 核对命令在优云代码目录执行，仅读取既有投影和结果。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
"$P" -B paired.py --self
"$P" -B - <<'PY'
from pathlib import Path
import json,hashlib
h=json.loads(Path('records/verified.json').read_bytes())['files']
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==d for p,d in h.items())
print('verified',len(h))
PY
```

## 重放顺序

重放使用独立的代码和输出环境，保留原始固定路径的只读输入以及对应摘要。部分脚本将写入当前代码目录的 records。先复核挂载、磁盘、显卡、启动身份和活动进程。重放时不要覆盖已有文件或复用原输出目录。

1. 参考 5K 的观测序列来自 formal_R 和 formal_SH 的 steps.jsonl。旧标定清单中 train 字段使用 140 时刻协议，当前 S1 的实际抽样有 160 时刻，满足 raw % 5 != 4。训练和评测清单互斥。三组使用相同的保留点和深度容差。
2. 用 g++ 的 -O3 -std=c++17 -fPIC -shared 将 ellipse.cpp 和 bound.cpp 编译至新实验 SSD 目录中对应的 .so。fit.py 使用 raw % 5 为 0、1、2 的训练时刻选择轴。train_check.py 用余下 40 个训练时刻筛查单层投影。基线 5K 用过这 40 个时刻。guard.py、preserve.py、subset.py 只评估保护车身的备选筛选条件。保存清单包含文件内容和运行时间，重放须在新目录重建本次运行的摘要。
3. 保留实例启动核验。run.py --prepare 固定输入和脚本。新 GPU 启动使用 compact.sh，保留原图像缩放与标定，先比对四次基线重放。release.py 在 GPU 实例上核对文件、门槛和空闲状态。paired.py 用同一批实测点比较两组。只有全部通过才会接续短片。首次内存不足的回执单列在 archive.json。
4. 无卡下 diagnose.py 解析车身丢失位置，triage.py 使用既有两套 5K 的投影与分裂投影共同核对，figures.py 从真实渲染生成六张精选拼图。witness.py、pixel.py 评估激光目标，replicate.py 固定像素算法后复核另外 30 个留出时刻，direction.py 只比较输出深度的修正方向。
5. build_targets.py 从训练点云和训练掩码生成目标，每个目标排除同帧和相邻四帧。用 PyTorch 环境运行 adapter_test.py。overlay.py 生成两个独立入口的文件差异。控制组 train.py 与基线逐字节相同，候选增加 median_depth.py 和一次静态梯度分支调用，均未覆盖训练目录。下轮在全新 S1 运行目录里单独接入候选，保持原 RGB、相机和抽样，先做真实前后向、评测、完整断点恢复、阶段切换及约十分钟 GPU 短跑。
6. 梯度项将相机静态光轴深度除以静态不透明度及场景尺度，按原正前深度项的 0.25＋0.01Z 米归一化，使用 Smooth L1、0.05 权重和 1,000 步预热。自变量只走静态分支。单次反向中断开直接车辆梯度，未来训练仍需追踪共享场景和增密带来的间接变化。评价容差沿用 0.15＋0.025Z 米。

**免责声明**　30 时刻是同一场景中未用于设计本轮中位数方法的留出时刻。路面候选精度与冻结模型的输出方向检查均不代表新训练结果。分裂未通过车身门槛，新深度项完成了离线数据与 CPU 接线核对。
