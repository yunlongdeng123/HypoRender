# WorldSim 车队仿真 · scene-065

[实验报告与架构](reports/README.md) · [工况配置](scenarios/r12.json) · [回放入口](reports/查看回放.ipynb) · [验收回执](reports/receipt.json)

## 在 AutoDL 查看结果

在 JupyterLab 中打开 `autodl-tmp/_wsjob/scene065_traffic_r12_20261215/reports/查看回放.ipynb`，运行其中的代码单元。页面从同目录的 `index.html` 读取全部数据，支持两组同步拖动、事件跳转、点击车辆切换曲线。先看「制动传播」，再看「阻断响应」与「后车回放」。首次响应以各工况指定的基准组为准，时间线标出参考组名称。

## 远端复现

在 AutoDL 上进入 `/root/autodl-tmp/_wsjob/scene065_traffic_r12_20261215`。Git 中只保留代码、轻量实验记录、报告和一张回放截图。若使用单独检出的代码，把整个代码子目录部署为上述 `_wsjob` 下的新同级目录，保留其内部结构。引擎直接读取以下两个同级工程的只读输入并校验摘要。

- `../hugsim_alignment_20261206/data/physics/map_tracks.json.gz`，SHA-256 `e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a`。
- `../scene065_edit_20261213/metric/candidates.json`，SHA-256 `e6f26d43c74b1c50fa0b94be21f2fe8b97d015d942547ccd6d994002ce836e80`。

仿真使用 drivingeditor 的 Python 3.9、NumPy 1.26.4 和标准库。Run 名称必须是新目录。脚本设置 14、15 两个 CPU 核的亲和性，禁用 GPU，保留原运行目录，生成当前工作台。运行参数由配置文件决定。修改配置可另存一份并传给第二个参数。正式记录已固定在 `runs/formal01/`。

~~~bash
# 仅首次在新目录中做浏览器验收时需要。依赖安装到项目的 .tools 目录。
bash tests/browser_setup.sh
# 单测 → 三车与阻断 → 四车 → 独立检查 → 回放生成 → 浏览器验收
bash run.sh replicate01 scenarios/r12.json
~~~

仅复核已存正式结果时使用以下命令。页面和浏览器回执与本次构建对应。

~~~bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/root/autodl-tmp/envs/drivingeditor/bin/python
taskset -c 14,15 "$py" -B -m evaluation.verify runs/formal01
taskset -c 14,15 "$py" -B visualization/build.py runs/formal01 reports/index.html
taskset -c 14,15 /root/miniconda3/bin/python -B tests/browser_check.py runs/formal01
~~~

## Python 调用

~~~python
from engine import Simulator, compare

world = Simulator.load("scene065", raw=175, rear=False, ego_delay=3)
snapshot = world.snapshot()
base = world.fork(snapshot).intervene("a20", "normal_start")
hard = world.fork(snapshot).intervene("a20", "hard_brake")
effects = compare(base.run(20), hard.run(20))
print(effects["ego"])

probe = world.fork().intervene("a20", "C")
probe.step()
mid = probe.snapshot()
probe.restore(mid)
~~~

`A/hold`、`B/slow_start`、`C/normal_start`、`D/hard_brake` 对应配置中的四条绝对仿真时间表。调用 `step()` 返回步首指令及其观测来源，`frame()` 返回已更新的状态。`run()` 返回起点、逐步状态、实际指令和首次接触。位置单位为米，时间为秒，角度为弧度。车框中心局部坐标加上 `road.meta["origin"]` 得到地图坐标。每个样本的 `a` 是刚结束区间的实测平均加速度，当前指令影响下一步。

`lock_reference` 只在阻断或后车对照中回放指定车辆此前记录的动作序列。常规跟车策略没有访问该序列的入口。碰撞处理入口为 `Simulator.stop_at_contact`，V1 在第一个接触时刻终止。地图查询由 `Road` 负责，可通过构造参数 `road` 替换兼容的地图适配器。

## 远端产物

- `runs/formal01/{工况编号}.json` 逐步轨迹、速度、策略观测、控制来源、事件与接触。
- `runs/formal01/*.snapshot.json` 为配对初态，`*.mid.json` 为独立中途恢复点。
- `runs/formal01/viewer.json` 含地图线和时序状态，`reports/index.html` 为独立回放。两者只存 AutoDL。
- [分支与指标](reports/summary.json) · [独立校验](reports/independent_audit.json) · [浏览器验收](reports/browser_check.json)
