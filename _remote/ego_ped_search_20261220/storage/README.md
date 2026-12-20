# 优云 · 35K 训练历史文件分层存储

```mermaid
flowchart LR
  A[SSD 26 个历史文件] --> B[校验摘要与元数据]
  B --> C[按内容去重 7 份]
  B --> D[复用 3 份里程碑]
  C --> E[云端回读与清单]
  D --> E
  E --> F[原路径换成软链接]
  F --> G[需要续训时还原 SSD 实体]
```

## 范围

版本 `traffic35_cold/v1-bc0f7eeb0d8c45d886c9c48b1710919e` 对应 [云端清单](verified.json) 和 [归档准备回执](prepared.json)。26 个 SSD 文件共 13,268,769,871 字节。两组各 9 份监督数据按内容去重，连同 5 份工程断点共写入 7 个对象、3,670,327,698 字节。10K、20K、30K 三个正式断点使用原有云端版本。清单保留 26 份原路径、摘要、大小、文件模式、时间戳及配套 JSON 内容。

5K 父断点及其硬链接、正式和滚动 35K、其他训练、日志和原路径的 JSON 均不切换。最早一批 `r_formal` 中只有训练开始时写完的两份监督数据列入范围。恢复时仅操作清单中的原路径。训练脚本会重新生成对应监督数据，原位读取和归档使用相同摘要。

## 操作

在原优云实例中执行。准备阶段由 `archive.py` 扫描明确列出的文件并写入独立云端版本。已有回执时再次执行将按该版本回读，无需重复上传。

```bash
cd /root/autodl-tmp/_wsjob/ego_ped_search_20261220/storage
PIN=6e8265f0ef0ce987326815094f45166749cb78208789a851fb9dff2f1255dfca
/usr/bin/python3 -Bu archive.py
/usr/bin/python3 -Bu transfer.py switch --sha256 "$PIN"
```

`transfer.py` 默认仅核验。实际切换时加 `--apply`。选项 `--group` 支持 `aux`、`engineering` 和 `milestone`。可用 `--step` 限定某个断点，或用 `--relative` 限定相对于 `scene065_articulated31_r2/runs` 的完整单文件路径。两个例子分别用于切换 10K、20K、30K 和在再次使用 20K 之前还原该文件。

```bash
/usr/bin/python3 -Bu transfer.py switch --group milestone --sha256 "$PIN" --apply
/usr/bin/python3 -Bu transfer.py restore --step 20000 --sha256 "$PIN" --apply
```

原训练和渲染程序会对断点做真实路径校验。使用已有历史断点续训或渲染前先执行 `restore`，确保 SSD 实体文件与配套 JSON 均在原路径。严禁向指向云端的软链接写入。切换只对本次 26 个老文件有效，下一批实验须单独核定目录与训练标识。

程序检查云端挂载、训练标识、源文件、目标对象和配套 JSON，使用 SSD 的 `renameat2(RENAME_EXCHANGE)` 原子交换，把原件暂存在同目录的 `.swap` 文件。再次从新原路径回读校验后才释放暂存原件。中断时可用同一命令重入。若还原前复制被打断，独立的 `.incoming-*` 文件保留供人工检查。每次实际执行都会在脚本目录生成逐项 JSONL 日志，全部完成时生成 JSON 回执。

## 已执行的核验

[切换回执](../../../deliverables/research/ego_ped_search_20261220/storage.json)确认 26 处原路径均已切换并回读校验。20K 断点另行完成了一次从云端还原到 SSD、核对摘要、再切换到云端的验证。5K 与两份 35K 的实体仍在 SSD 并重新计算了摘要。

**免责声明**　释放量按已移出 SSD 的文件大小计。并行任务也会改变系统盘可用空间。20K 验证覆盖文件恢复，未启动训练。
