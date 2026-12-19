# HypoRender 项目页

[GitHub 源码](https://github.com/yunlongdeng123/HypoRender) · [在线查看](https://yunlongdeng123.github.io/HypoRender/) · [实验记录与素材校验值](results.json)

首页在同一个 10 Hz 时钟下显示俯视轨迹、三目前视和车辆运动。选择地图中的 a9、a20 或 a3，在相机画面中查看同一物体的投影。点击相机放大，再次拖动进度条可逐帧检查。

- [驶近路口](https://yunlongdeng123.github.io/HypoRender/#drive) 沿实测轨迹回放三目画面。3DGS 按原相机位姿渲染，扩散后处理参考同一时刻各相机的实拍图。第 70 帧的自车和周围参与者位置与两个闭环回合的首帧对齐。
- [制动响应峰值](https://yunlongdeng123.github.io/HypoRender/?trip=brake&frame=52#drive) 显示第 5.2 秒的三目前视和后车位置差。可在「视觉跟车」和「制动干预」之间切换，保留时间位置。
- [行人让行](https://yunlongdeng123.github.io/HypoRender/#feedback) 保持行人路径和跟车约束相同，只切换行人运动预测。图中选取一对轨迹，汇总包含两个种子各 32 次推演。
- [路口候行](https://yunlongdeng123.github.io/HypoRender/?edit=138#editing) 取第 119–150 帧，[驶近路口](https://yunlongdeng123.github.io/HypoRender/?edit=004#editing) 取第 004–028 帧。并排比较正前视相机实拍、保留前车的重建结果、反事实编辑移除前车的结果。两组重建均经过扩散后处理。「滑动」对比移除前后的画面。链接中的 edit 指定原始帧号。

~~~mermaid
flowchart LR
  S[三维世界状态] --> R[三目渲染]
  A[扩散后处理的外观] --> R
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

使用 Python 和 ffprobe 核验逐帧图片、预览图、视频、时间戳与配对轨迹。实拍单图与保留、移除前车的双联图按原始帧号同步。每列视野均为 832 × 480。实拍来自校正后的正前视相机，按原预处理方式缩放和中心裁剪。[实拍清单](assets/frames/actual/checksums.json)记录了校正图、裁剪图和网页预览的校验值。

重新生成实拍预览时，在实验服务器上运行 `actual_frames.py`，使用原实验的 `prepared/keep` 和 Pillow。脚本逐帧复核时刻、相机位姿及裁剪像素。重建与编辑画面使用两路源视频、配套清单、NumPy 和 FFmpeg。

```powershell
python tools/check_player.py
python tools/actual_frames.py "/path/to/prepared/keep" "assets/frames/actual"
python tools/edit_frames.py --workspace "/path/to/workspace" --output "assets/frames"
python tools/prepare_assets.py --workspace "/path/to/workspace" --output "preview-gallery"
```

**免责声明**　单场景结果按[实验设置](https://github.com/yunlongdeng123/HypoRender/tree/01928bbc821accd387c16d6d13410ac8e6f235ba/research/streetworld_iteration_20261212)解释。投影框使用场景标签，a20 在首帧缺少标注。行人让行只检查物理轨迹。评测区折叠的制动曲线使用三维框辅助关联，与首页视觉策略分开统计。
