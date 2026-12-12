# Motion-Proj 项目页

[在线查看](https://yunlongdeng123.github.io/Motion-Proj/) · [实验记录与素材校验值](results.json)

首页在同一个 10 Hz 时钟下显示俯视轨迹、三目前视和车辆运动。选择地图中的 A9、A20 或 A3，在相机画面中查看同一物体的投影。点击相机放大，再次拖动进度条可逐帧检查。

- [驶近路口](https://yunlongdeng123.github.io/Motion-Proj/#drive) 显示原轨迹的三目 ReCam。第 70 帧的自车和周围参与者位置与两个闭环回合的首帧对齐。
- [制动响应峰值](https://yunlongdeng123.github.io/Motion-Proj/?trip=brake&frame=52#drive) 显示第 5.2 秒的三目前视和后车位置差。可在「视觉跟车」和「制动干预」之间切换，保留时间位置。
- [行人让行](https://yunlongdeng123.github.io/Motion-Proj/#feedback) 保持行人路径和跟车约束相同，只切换行人运动预测。图中选取一对轨迹，汇总包含两个种子各 32 次推演。
- [场景编辑](https://yunlongdeng123.github.io/Motion-Proj/#editing) 精选第 119–150 帧及第 004–028 帧。保留画面由 ReCamDriving 生成，移除 A9 的画面使用 Qwen 分层合成和时序修复版 ReCamDriving。

~~~mermaid
flowchart LR
  S[三维世界状态] --> R[三目渲染]
  A[ReCam 外观] --> R
  R --> D[视觉驾驶策略]
  D --> P[交通与物理]
  P --> S
  S --> M[俯视轨迹与投影]
  M --> V[同步回放]
  R --> V
~~~

## 本地预览

GitHub Pages 直接发布 `gh-pages` 分支根目录的静态文件。无需构建或运行模型。

```powershell
python -m http.server 8765 --bind 127.0.0.1
```

## 核验与重新生成

使用 Python 和 ffprobe 核验站点中的五段视频、时间戳、帧数据与配对轨迹。重新生成场景编辑片段还需要两路源视频、配套清单、NumPy 和 FFmpeg。

```powershell
python tools/check_player.py
python tools/prepare_assets.py --workspace "/path/to/workspace" --output "preview-gallery"
```

**免责声明**　单场景结果按[实验设置](https://github.com/yunlongdeng123/Motion-Proj/tree/01928bbc821accd387c16d6d13410ac8e6f235ba/research/streetworld_iteration_20261212)解释。投影框使用场景标签，A20 在首帧缺少标注。行人让行只检查物理轨迹。评测区折叠的制动曲线使用三维框辅助关联，与首页视觉策略分开统计。
