# Scene-065 近距起停与邻车编辑

[GPU 三目回放](gpu/index.html) · [GPU 实验记录](gpu/README.md)

[三目关键帧工作台](index.html) · [同车距对照](index.html?group=matched&raw=160&size=10&camera=triple) · [删车交接](index.html?group=delete&camera=triple&raw=090) · [实验入口](../../../../_remote/scene065_edit_20261213/progressive/)

2026-12-14。首两批共 10 个单变量方案。每条计划对应原始 raw000–198，10 Hz。工作台展示 18 个时刻的 225 张三目 CPU 原生关键帧，包含 54 张同机位对照。权重为 S1 35K，SHA-256 为 `1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33`。

```mermaid
flowchart LR
   A[原始轨迹与三目标定] --> B[单车或自车控制]
   B --> C[世界状态与间距核验]
   C --> D[S1 35K CPU 重渲染]
   D --> E[三目关键帧与实例归属]
   C -.开卡后.-> F[原生 GPU 探针]
   F -.a3 删除.-> G[独立静态层与固定参考 Qwen]
   F -.运动组.-> H[正前视 ReCam]
```

## 建议查看的画面

| 实验 | 控制 | 推荐时刻与检查重点 |
|---|---|---|
| [a9 缓起](index.html?group=creep&raw=160) | raw130–160 前进 0.5 或 1 米，随后保持 | raw145 看移动，raw160 看尾部、车底和阴影 |
| [自车停车](index.html?group=park&size=10&raw=160) | raw010–080 少走或多走 0.5、1 米，随后保持 | raw119、160 看近车裁切和背景视差 |
| [同车距对照](index.html?group=matched&size=10&raw=160) | 复用以上两组，比较前车前进与自车少走 | raw160、198 看白车大小、右侧 a7 和道路 |
| [三目横移](index.html?group=side&raw=058&camera=triple) | raw020–058 平滑横移，raw096 归位。右移 0.25、0.5 米或左移 0.5 米 | raw058 看横向视差，raw096 复核恢复 |
| [a3 删除](index.html?group=delete&raw=090&camera=triple) | 只移除 a3 车体、占用和对应的显式投影阴影 | raw070 看正前，raw080–090 看交接，raw119 看右前 |

周车沿原始传感器时间运动。控制量定义在每个时刻的水平车身坐标系中，保留相机高度、朝向及三目相对位姿。a9 的缓起使用独立的静止检查和五次平滑曲线，保留行驶变速接口的禁止倒车检查。

### 从实际渲染观察到的变化

- raw160 正前视的 a9 归属像素数从原始 12,545 降至前移 0.5 米的 11,219 和前移 1 米的 9,877。1 米组与 a20 的净距为 2.66 米，原车位下缘仍可见暗色残留。
- a9 前进 1 米与自车少走 1 米在 raw160 的车距均约 4.69 米。两组 a9 投影框宽度约 152.93 像素。相对原始图像，两组正前画面分别有 15,390 和 152,935 个 RGB 像素改变。右前视对应为 0 和 148,642 个。背景和邻车的视差可以用来检查控制来源。
- 右移 0.5 米时，最小车框间净空下界约为 0.774 米，出现在 raw058 与 a17 相邻的区间。左移 0.5 米对应最小值约 1.386 米。
- raw090 的 a3 在正前和右前分别占 3,320、20,819 个像素，删除后两路该实例的归属像素均为零。正前 raw070 及右前 raw090、119 仍可见暗斑或拉伸。原始与删车两张 CPU 正前 raw070 对各自历史 35K GPU 帧的通道平均绝对差均为 0.000234 灰阶。历史 GPU 图中，原车体范围内删后 RGB 通道均值小于 50 的 1,627 个像素中，1,507 个由静态层主导。该阈值用于定位问题。

## 开卡后的顺序

1. 先运行 a9 缓起 0.5 米的六个时刻，共 18 次三目图像查询。原位基准须与原始 GPU 图像逐像素相同。复核原位恢复、车身身份、尾灯、阴影与显露路面。通过后扩大到 1 米，再比较自车停车的两档幅度。
2. 三目横移先试右移 0.25 米，再试左右 0.5 米。a3 删除独立评估，先用正前 raw070 和右前 raw090 各自的静态层做固定参考探针。检查路面、车道线、行人和未编辑车辆。任一相机失败时先定位原因。
3. 运动组的三目全量原生采集按单方案执行。正前视 ReCam 使用同帧编辑后的原生图同时作源和条件，额外横移参数为零。两窗为 raw000–120 和 raw078–198。缓起组先查后窗，其他组先查前窗。每窗正式 50 步、seed 0。43 帧重叠区保存逐帧差异，raw099 切换，复核 raw098–104 及起停附近的连续性。
4. 每个长程扩散实验先独立计量真实 GPU 短跑。ReCam 用 12 步、重载模型与保存的编码输入后从头重放 12 步、另一窗口 1 步。累计 CUDA 采样至少 600 秒，检查全部帧摘要、有限值、显存、保存和视频解码，才进入正式窗口。Qwen 探针沿用固定参考组 C 的 40 步、seed 42，无历史输入。按同一相机的联合可见权重和独立透明度传递静态层颜色残差。检查真实调用、候选合成和冷重放后再决定是否扩大。

## 复验与手动入口

本机在 `_remote/scene065_edit_20261213/progressive` 中执行以下命令。

```powershell
python -B longitudinal_cases.py --check
python -B lateral_cases.py --check
python -B native_adapter.py --check
python -B -m unittest discover
python -B review_data.py
python -B review_check.py
```

AutoDL 现场为 `/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric/progressive`。代码依赖上级既有运行环境、场景和资产。开卡后先核实 SSH、启动身份、GPU 和其他作业，再使用下列手动入口。每步检查后单独推进。新实验用新名称，原名称只用于同一运行的校验或恢复。

```bash
cd /root/autodl-tmp/_wsjob/scene065_edit_20261213/metric/progressive
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$(dirname "$PY"):$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
"$PY" -B ready.py verify
"$PY" -Bu capture.py probe creep05 creep05_probe01
```

<details>
<summary>运动组后续阶段</summary>

```bash
"$PY" -Bu capture.py full creep05 creep05_full01 --reviewed-probe creep05_probe01
"$PY" -Bu capture.py verify creep05 creep05_full01
"$PY" -Bu recam_stage.py smoke gpu_runs/creep05_full01 --reviewed
"$PY" -Bu recam_stage.py first gpu_runs/creep05_full01 --reviewed
"$PY" -Bu recam_stage.py finish gpu_runs/creep05_full01 --reviewed
```

</details>

<details>
<summary>a3 删车与固定参考探针</summary>

```bash
"$PY" -Bu capture.py probe delete_a3 a3_probe01
ROOT=gpu_runs/a3_probe01
"$PY" -Bu a3_reference.py prepare "$ROOT/native/delete_a3/front" "$ROOT/q_front" --raw 70
"$PY" -Bu a3_reference.py prepare "$ROOT/native/delete_a3/front_right" "$ROOT/q_right" --raw 90
```

每个相机分别使用自己的目录。先在一帧上执行原始预测、完整冷重放与合成核验。

```bash
OUT="$ROOT/q_front"
"$PY" -Bu a3_reference.py infer "$OUT" --limit 1
"$PY" -Bu a3_reference.py replay "$OUT" --limit 1
"$PY" -Bu a3_reference.py compose "$OUT"
"$PY" -Bu a3_reference.py verify "$OUT"
```

</details>

[纵向核验](checks/longitudinal.json) · [横向及删除](checks/lateral.json) · [原生图像](checks/preview.json) · [历史分层核对](checks/anchor.json) · [固定参考](checks/qwen.json) · [视频预处理](checks/preprocessing.json) · [运行准备](checks/ready.json) · [本机解码](checks/delivery.json) · [浏览器](checks/browser.json)

**免责声明**　当前交付为开卡前的 CPU 关键帧和接口验证，新增 GPU 推理、模型训练和电源操作均为零。车距来自可观测三维车框，后车 a0 从 raw050 才有标注。机位横移保持原始姿态。a3 残影、a9 车底和新视角画质仍需专项验证。a3 暂接至独立固定参考探针，未接入全量 ReCam。跟车响应、a20 起停与多车联动留在后续阶段。
