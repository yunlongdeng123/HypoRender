# WorldSim × Eclipse SUMO · Scene 065

[实验结果和架构](reports/README.md) · [场景配置](scenarios/sumo.json) · [JupyterLab 入口](reports/查看回放.ipynb) · [交付回执](reports/receipt.json)

## 查看与复现

在 AutoDL 打开 `/root/autodl-tmp/_wsjob/scene065_sumo_20261215/reports/查看回放.ipynb`，运行代码单元。生成的 `reports/index.html` 可直接在浏览器打开，支持两组同步拖动、按钮逐帧、方向键、空格、曲线定位、点击车身切换曲线和展开车辆状态表。所有数据和绘制代码都在同一个 HTML 文件中。

建议先选「让行与保持」，暂停在 5 秒，检查自车的直接前车。然后选「原生与外部」，比较两种控制器的制动强度。最后选「并线后制动」，从 8 秒起看皮卡减速如何影响整支车队。时间线中的速度分化均相对事件中注明的参考分支。

### AutoDL 环境

工作目录为 `/root/autodl-tmp/_wsjob/scene065_sumo_20261215`。从 Git 复现时，将项目子目录放在同一服务器的 `_wsjob` 下，保持以下同级目录关系。

- `../hugsim_alignment_20261206/data/physics/map_tracks.json.gz` 提供地图和车辆轨迹。
- `../scene065_edit_20261213/metric/candidates.json` 提供车辆别名与轨迹 ID。两份输入均校验 SHA-256，见 [engine/road.py](engine/road.py)。
- `../scene065_traffic_r12_20261215/.tools/` 为浏览器验收提供 Chromium 和中文字体。若在全新服务器复现，先在相邻 R12 工程运行其 `bash tests/browser_setup.sh`。

执行 [run.sh](run.sh) 可依次完成依赖校验、单测、仿真、轨迹与因果复核、工作台生成和浏览器测试。使用新的运行名，旧运行目录保留，当前网页和回执随新结果刷新。

~~~bash
cd /root/autodl-tmp/_wsjob/scene065_sumo_20261215
bash run.sh replicate01
~~~

环境为 Python 3.9.25，Linux x86_64。首次运行将 [5 个带摘要的依赖](requirements.txt) 安装到项目私有的 `.tools/full/`。仿真和浏览器进程限制到 CPU 14、15，隐藏 GPU。脚本不修改共享 Conda 环境。

### 自定义实验

另存场景 JSON，调整 `merge` 的间隙、`delay` 观测延迟步数、`profiles` 皮卡指令或各工况参数。时间沿 0.1 秒网格，起点和终点需处于测绘走廊内。若删除工况，同步调整引用其 ID 的预设。正式回归验收使用原始 19 组配置。探索新工况时可以单独生成回放。

~~~bash
source env.sh
python -B -m evaluation.run runs/custom01 --config scenarios/custom.json
python -B -m evaluation.check_fcd runs/custom01
python -B visualization/build.py runs/custom01 reports/custom01.html
~~~

## 接入控制器

[engine/world.py](engine/world.py) 以 libsumo 驱动真实交通引擎。每进程只允许一个原生世界，用上下文管理器顺序跑反事实分支。下例在远端临时目录运行 1.5 秒，状态使用 Waymo 地图坐标和原始车辆 ID。

~~~python
from pathlib import Path
from tempfile import TemporaryDirectory
from engine.world import config, expand, Scene, World

p = config()
scene = Scene()
scenario = expand(p, next(c for c in p["cases"] if c["id"] == "yield"))
with TemporaryDirectory(dir="runs") as root:
    out = Path(root)
    scene.network(out)
    with World(scene, scenario, out) as sim:
        for _ in range(15):
            sim.step()
        state = sim.state()
        marker = sim.snapshot()
    with World(scene, scenario, out) as replay:
        replay.restore(marker)
        assert replay.state() == state
~~~

- 传入 `driver=` 可替换 [agents/ego.py](agents/ego.py) 的规则策略。控制器实现 `decide(observation)`，返回 `Command(speed, mode)`。速度单位为 m/s，空值交给 SUMO 原生跟驰。
- [engine/bridge.py](engine/bridge.py) 的 `SensorLoop(render, plan, track)` 可作为 `sensor_loop=` 参数。渲染回调接收只读平面状态，规划回调只接收渲染结果，跟踪器根据轨迹和自车状态返回下一步目标纵向速度。两类外部控制器互斥。实际视觉后端需另接入标定、曝光时刻与三维资产。
- `snapshot()` 保存步数、引擎版本和历史摘要。`restore()` 从同一初态确定性重放，并拒绝不匹配的历史。换用具有内部记忆的模型时，调用方需提供相同初始状态和可复现的模型输入。

## 结果与存储

`runs/formal01/` 保留各组完整状态、策略观测、动作、前缀摘要、路网、路线、原生 FCD 和换道日志。Git 仅收录源码、配置、轻量摘要和一张示例图。可在 [工况指标](reports/summary.json)、[原生轨迹复核](reports/fcd_audit.json)、[因果验证](reports/audit.json) 和 [回放验收](reports/browser_check.json) 中追溯正式结果。
