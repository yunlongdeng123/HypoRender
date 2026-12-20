# scene-065 · a17 逐帧检查与重试

[跟踪诊断工作台](../../../deliverables/research/scene065_cut_20261219/tracking.html) · [15 组回合](../trackwhy/README.md) · [参考图校正](../poseguide/README.md) · [ReCam 输入输出](../recamguard/README.md)

## 实验范围

这次沿用已有的正前 ReCam 固定加塞回合及相机位姿。199 帧日志中，该回合 raw098 已接触。raw000、005 为策略历史，raw010 是加塞初始状态及固定实拍参考，raw011 开始偏离原轨迹。已验证 raw010–098 的 267 张三目图和 89 个传感器回执。a17 在这 89 个时刻的渲染归属均只出现在正前。程序遇到其他相机也有归属会中止，避免漏修。

```mermaid
flowchart LR
  A[固定的闭环轨迹] --> B[三目前视 35K 与路面清理]
  B --> C[当前可见车身]
  R[raw010 实拍及标定] --> D[按当前视角重投影]
  C --> D
  C --> P[逐帧 PE]
  D --> P
  P --> M[保留材质词并绑定可见部位]
  C --> Q[Turbo 8 步]
  D --> Q
  M --> Q
  Q --> T{几何与时序检查}
  T -->|退回本帧| Q
  T -->|合格合成图| V[ReCam 源视频]
  B -->|清理后几何条件| U[ReCam]
  V --> U
  U --> W{视频输出检查}
  W -->|合格| X[同位姿 UniAD 重放]
  W -->|退回| Y[隔离候选并写入原因]
```

## 目前的证据

- [跟踪分解](../trackwhy/audit.json)中，原生组 raw065 已低于输出阈值。ReCam 组 raw075 附近 5 米没有输出框，原生车体仍距底边 31 像素，到 raw082 才触底。raw075 实际输入来自过去至当前 17 帧的清理后 35K 双路视频，未使用固定外观参考或 Qwen。
- [参考校正](../poseguide/axis_check.json)已用车顶轮廓中心和车牌亮区中心的相对位置做辅助复核。前三个可测时刻，误差均值从车宽 15.66% 降至 0.91%。raw095 车牌出画，单独核查新增灯组。
- [回放检查](regression.json)对 13 张历史生图重新计算。固定文本 0/4 通过，旧 PE 1/4 通过，额外锚点 1/4 通过，截断后窗候选 1/1 通过。旧 PE raw045 触发额外红色连通区，可能包含反光。raw060 车牌亮区丢失。raw095 新增红灯。保留原评测，不将这些历史图片放入新生产目录。
- [CPU 预检](preflight.json)执行 8 个双图调用预览。对照组固定旧 PE 原文、主图、种子和采样配方，仅切换图二。另一组用旧文本演练材质词筛选，正式生图前必须重新对新图对运行 PE。4 个时刻各测试灰图、平移错位、原图直拷，共 12 项，均拦截。另测时序突变、待重试队列和缺失回执阻断。
- [下游检查](downstream_check.json)重算原回合 20 个决策输入的三前视 BGR 摘要。已准备单独替换 raw075、同原回合 8 个处理时刻、加塞全程 18 个决策三组同位姿重放。图像以 10 Hz 准备，模型按原有 2 Hz 决策。raw098 只用于接触展示。

## 门控

图一保留当前可见区域。图二来自固定实拍外观，经过车体坐标变换、深度投影和可见区域裁切。PE 独立接收两图及本帧指令。只把 PE 中的材质、颜色和玻璃纹理描述交给生图模型，视角、灯数、截断由当前几何和可观测颜色约束。每帧独立检查图像顺序和摘要，防止切换图二时复用旧视觉特征。

- 车身分割须通过原始质心检查、轮廓 IoU ≥ 0.85、覆盖率 ≥ 0.90。校验可见红色区域数量、双灯中心、亮色车牌区、对比度、颜色和异常平坦纹理。只在当前 a17 可见像素内合成。合成后另查相邻时刻修复增量。
- 失败帧携带失败原因更改提示词，种子从 42 起逐次加一。每次调用默认最多 3 轮，之后保留隔离状态和失败原因。可提高第三参数继续重试。合格帧不重跑。仅因前一帧未通过而等待的原预测在补齐后重新检查。
- ReCam 只读取已放行的逐帧产物并复查回执。正式候选用清理后的同位姿 35K 作条件，独立检查灯组、车牌亮区、路面残影及时间跳变。禁止用未编辑实拍、错误时间或双向短片代替策略观测。已保存的输入与回执只适用于对应位姿。

## 复现顺序

在优云智算的 `/root/autodl-tmp/_wsjob/scene065_cut_20261219` 内执行。脚本依赖该现场保留的环境、原图、模型与仿真状态。无卡阶段只复核历史产物。

```bash
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
bash cutgate/run.sh preflight
"$PY" -B trackwhy/verify.py
"$PY" -B recamguard/tests.py
```

开卡后各阶段分别执行。先看跟踪查询在阈值前的分数和坐标，再隔离视觉修复。单帧需要人工复核车身身份与几何，短序列另看时序。仅在上一阶段通过时推进。若输出有疑问，在当前阶段修正后复测。

```bash
bash trackwhy/gpu.sh exact
bash trackwhy/gpu.sh gate
bash trackwhy/gpu.sh pixels
bash trackwhy/gpu.sh cases

bash cutgate/run.sh reference_only --gpu
bash cutgate/run.sh probe --gpu
"$PY" -B recamguard/runner.py probe --name v1 --gpu

bash cutgate/run.sh short --gpu
"$PY" -B recamguard/runner.py short --name v1 --gpu
bash cutgate/run.sh cold --gpu
"$PY" -B recamguard/runner.py smoke --name v1 --gpu

bash cutgate/run.sh episode --gpu
"$PY" -B recamguard/runner.py episode --name v1 --gpu
bash cutgate/run.sh policy --gpu
```

四帧取 raw045、060、075、095。短序列为 raw067–083。已复核 20 个时刻的三目深度和像素归属。全程 raw010–098 还需要按原闭环位姿补采另外 69 个时刻，并逐项与旧摘要比对。长阶段前复核真实样本耗时、独立进程冷重放、图像摘要和下一阶段入口。短片中有未来信息的帧仅用于评图。


## GPU 实测

保持 8 步、seed 42、相同的车体与当前可见区域。仅更换姿态校正参考的[旧文本对照](control_gpu.json)有三张满足检查，raw095 新增灯组。该对照始终独立存放，不授予生产许可。重新运行 PE 并只保留材质词、由几何固定可见部位后，[四张首轮均通过](probe_gpu.json)。

PE 首次四张同批超出显存。独占大显存时改为单张常驻。Turbo 的 `CUTGATE_UNIQUE=1` 选项合并逐字节相同的视觉块，首图与原始卷积全量比对后才选用更快的路径。首图深度拼接版未通过比对，分批版通过。逐帧输入绑定保持独立。

raw067–083 连续 17 帧的 [首轮](clip_first.json) 在 raw082 检出第三个红色连通区，raw083 等待上一帧通过。[第二轮](clip_retry.json) 只对 raw082 更换提示词和种子重试，沿用原先 raw083，再检查两处相邻转场。17 帧均通过，轮廓 IoU 最低 0.9404，修复增量帧间平均绝对差最大 6.212。raw075 两次独立生图的 PNG 摘要相同。具体耗时与复核记录见 [GPU 记录](../recamguard/gpu_audit.json)。

**免责声明**　仅针对本场景的开发样本。可见区域和灯组符合检查不能证明外观完全正确。独立复测一帧与整段冷重放分别记录。
