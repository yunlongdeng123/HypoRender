# Scene-065 · 车辆误遮挡单项实验

[查看报告](index.html) · [训练证据](records/training.json) · [两组父状态](records/continuation.json) · [教师采样回执](records/teacher.json)

```text
侧视实测路面 → 对应车辆深度门控 → 合成可见权重损失 → 独立 5K → 三目与删车评价
                                                 ↓
                                     冻结学生渲染 16 个位置
                                                 ↓
          静态球谐梯度预览 ← 共视深度及外观筛选 ← ViewCrafter
```

保留物理 FOV ＋静态路面 RGB 的 5K。新候选右前 PSNR 提高 0.32 dB，四时刻 a3 误遮挡 145 → 33，但双路深度同时合格从 522 → 441 / 969，右前晚段复核道路的静态深度偏近从 2,176 → 3,226 / 5,261。暂停进入 35K。下一项建议在原路面基线上单独验证跨越车身边界的高斯定向分裂。暂缓按低透明度补点及全局限幅。

## 环境与复算

在优云 /root/HypoRender/_remote/s1_visibility_loss_20261225 下运行。实验现场在 /root/autodl-tmp/_wsjob/s1_visibility_loss_20261225。大文件保留在服务器，候选训练入口为 start.sh，禁止覆盖已有 job。需要复跑时先独立构建新现场并校验旧输入及代码摘要。两版均沿用 160 个训练时刻，旧日历及传感器处理不变。35K 的 scale35.py 提供源文件绑定和上限检查，正式扩训前单独验证 5100 步完整恢复与真实环境短跑。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
Z=/root/autodl-tmp/_wsjob/s1_visibility_loss_20261225
for job in audit four tradeoff support_pair score_pair; do "$P" -B "$job.py" || exit 1; done
"$T" -B scale35.py --bind
"$T" -B width.py extract && "$P" -B width.py
"$P" -B teacher/diagnose.py "$Z/road/query" "$Z/vc01" "$PWD/records"
"$P" -B gallery.py && "$P" -B pack.py && "$P" -B report.py
```

教师说明见 [推理](teacher/viewcrafter/README.md) 和 [缓存](teacher/online/README.md)。teacher.sh 对应单卡独立验证，要求新输出目录。teacher/online/bridge.py 提供换代、恢复游标与独立梯度合并接口。teacher/anchors.py 列出的 105 个锚点同时满足训练标记和三目曝光插值不触及留出时刻。正式训练只允许审核后目标，三维世界状态独立维护。预览缓存不可用于更新。本机 figures 指向 D 盘精选对照图，Git 仅保存清单。

免责声明　本轮未启动 35K 或真实在线蒸馏。教师仅测试正前单时刻空间横移，未形成可用于三目训练的伪标签。
