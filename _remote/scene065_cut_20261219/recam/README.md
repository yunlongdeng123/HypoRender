# scene-065 正前视 ReCam 因果输入探针

```mermaid
flowchart LR
  A[当前与已发生的 35K 三目渲染] --> B[正前视路面清理]
  B --> C[复制端点并编码一次]
  C -->|相同 source、condition| D[ReCam 12 步]
  D --> E[最后一个真实时刻的输出]
  E --> F[可供驾驶模型读取]
  D --> G[中间图仅供离线评估]
```

优云现场为 `/root/autodl-tmp/_wsjob/scene065_cut_20261219/recam`。执行 `bash launch.sh` 启动常驻服务，每行一个 JSON，请求按顺序执行，关闭标准输入后退出。读取相邻的 `NovelView_video_priors_20261209` 环境和两个模型，只在启动时核验权重 SHA-256。运行时需显存余量，进程设置 PyTorch 分配器上限 7.35 GiB。

下例只在新输出目录运行。原始输入为 L1 已清理的原生正前视图，文件名必须含可核验的 rawNNN。流式接入时须由仿真器传入该分支刚产生的图像路径。复用固定回放帧只适用于同状态的离线探针。

```bash
cd /root/autodl-tmp/_wsjob/scene065_cut_20261219/recam
J=$(dirname "$PWD")
bash launch.sh <<EOF
{"raw":45,"frames":["$J/work/clean115/L1/raw045/front.png"],"out":"$J/recam/newprobe/raw045.png","steps":12}
EOF
```

- `frames` 可含 1、5、17 个非递减的时刻，必须以当前时刻结束。整帧 480×320，单个曝光对应一个输入，无空间裁切、外部实拍视频或目标位姿偏移。固定 seed 0，使用 Wan VAE 与相同的 ReCam 检查点。额外的首尾位置仅重复端点。服务返回 PNG 路径、文件与模型摘要、时长、显存和与末帧源图的差异。
- 默认 `grid="hold121"` 保持 31 个时间潜变量。另有 `short`、`hold17`、`hold33`、`hold61`，分别直接编码及补至 17、33、61 帧，短网格沿用前段时间嵌入与 31 格的源目标旋转编码间隔。
- 接受可选 `diagnostic` 目录。联合处理 raw044–060 时，中间 16 张图使用了相对其时刻的后续信息，因此单独写入 reviewNNN.png，禁止送入闭环。仅 raw060 对应的独立输出能用于当前时刻。三目同时回放时需单独说明哪些视角使用扩散。
- 实际运行的 `pilot.req`、`temporal.req`、`compact.req`、同名 JSONL 与图像均保留在服务器。首轮使用 `pilot_serve.py`，之后 `serve.py` 增加 61 帧和评估目录。用 `/root/autodl-tmp/envs/drivingeditor/bin/python -B review.py` 在现场复核输入和输出摘要，生成 `review.json`、`stills.jpg` 和 `seventeen.jpg`。其中 `clean` 为 35K 加历史道路清理，`four` 为 121 帧填充的四张独立输出，`clip121` 和 `clip61` 为同一 17 个时刻对应的两种填充。照片保留于服务器。

**免责声明** 这里测试了实验性低分辨率、零相对位姿和短输入适配。区域相关系数、局部平移、梯度和车框归一化时序差只度量相对输入的变化。hold61 存在车尾拉伸和背景变形，hold121 的 raw090 出现更显著的高位制动灯。车辆身份、制动灯物理状态、三维精度、三目一致性与实际驾驶效果需要独立验证。
