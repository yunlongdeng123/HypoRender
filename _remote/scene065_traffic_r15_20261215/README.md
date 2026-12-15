# Scene 065 · 右侧车辆并线与自车让行

[实验报告与架构图](reports/README.md) · [仿真参数](scenarios/r15.json) · [JupyterLab 回放入口](reports/查看回放.ipynb) · [正式验收记录](reports/receipt.json)

## 看回放

在 AutoDL 的 JupyterLab 打开 `autodl-tmp/_wsjob/scene065_traffic_r15_20261215/reports/查看回放.ipynb`，运行代码单元。也可用浏览器直接打开生成的单文件 `reports/index.html`。网页内含道路、轨迹和决策记录，支持离线播放、暂停、方向键逐帧、同步拖动、交换两组、点车查看曲线和按事件跳转。

- 「让行与保持」从 5.2 秒开始。向前拖到 1.4 秒并展开「决策依据」，查看同一信号下四种纵向动作的得分和 a3 的预计响应。
- 「锁定自车」保留自车提出的动作，把实际纵向加速度置零。比较 3.4 秒的间隙判据。
- 「禁止横移」保持原始灯光序列，比较 4.1 秒自车的恢复指令以及 4.2 秒后速度的分化。
- 「前方间隙」只调整白色 Mazda 的车位。「后方间隙」只调整自车位置。下拉框另有原始车位对照。

## 在 AutoDL 复现

工作目录为 `/root/autodl-tmp/_wsjob/scene065_traffic_r15_20261215`。从 Git 重建时，把本子目录部署到服务器的 `_wsjob` 下，保持相邻输入目录结构。仿真使用 drivingeditor 环境的 Python 3.9 标准库，直接读入以下两个文件并校验 SHA-256。

| 远端相对路径 | SHA-256 |
|---|---|
| `../hugsim_alignment_20261206/data/physics/map_tracks.json.gz` | `e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a` |
| `../scene065_edit_20261213/metric/candidates.json` | `e6f26d43c74b1c50fa0b94be21f2fe8b97d015d942547ccd6d994002ce836e80` |

完整复现实验使用新名称，保留旧运行目录，更新当前报告入口。脚本仅用 CPU 14、15，隐藏 GPU。网页验收复用同一服务器上 `../scene065_traffic_r12_20261215/.tools/` 的 Chromium 和中文字体，分别核对摘要。新服务器可先在相邻 R12 工程执行其 `bash tests/browser_setup.sh`。

~~~bash
bash run.sh replicate01
~~~

只想改变参数时，另存配置并运行以下命令。保留工况 ID 和顺序以便引用配对信号。实验允许结果变化，正式回归检查以仓库中的原配置为准。

~~~bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/root/autodl-tmp/envs/drivingeditor/bin/python
taskset -c 14,15 "$py" -B -m evaluation.run runs/custom01 --config scenarios/custom.json
taskset -c 14,15 "$py" -B visualization/build.py runs/custom01 reports/custom01.html
~~~

## 分支与恢复接口

~~~python
from engine import Simulator, compare

world = Simulator.load("scene065", raw=5)
anchor = world.snapshot()
cooperate = world.fork(anchor).intervene(cooperation=4.0)
keep = world.fork(anchor).intervene(cooperation=0.0)
print(compare(cooperate.run(), keep.run())["a3"]["y"])

world.run(1.6)
waiting = world.snapshot()
first = world.step()
world.restore(waiting)
assert world.step() == first
~~~

`run()` 返回起始帧、每步观测、联合动作、后继状态及首次接触。时刻 t 的决策在下一状态生效。位置以米、航向以弧度、时间以秒计。将局部位置按 `rotation_rad` 旋转后加 `origin` 可恢复到地图坐标。参考点为车身中心。脚本把干预分配在相同起始快照，运行中可随时取快照、复制及恢复。

## 留存范围

- `runs/formal01/` 在服务器保留各工况逐步 JSON、恢复快照、配置、回放数据、汇总和校验结果。
- Git 收录源码、配置、独立复核、指标、浏览器回执和一张回放示例。生成的独立 HTML 可用上面命令复现。
- [结果摘要](reports/summary.json) · [车距扫描](reports/sensitivity.json) · [几何与因果复核](reports/audit.json) · [交互验收](reports/browser_check.json)
