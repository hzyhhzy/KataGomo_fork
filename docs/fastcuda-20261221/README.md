# 围棋 TF3 FastCUDA 实测 · 2026-12-21

在 19×19 棋盘上，三张实测卡的满批吞吐较本分支原版提高 **9.6%～13.7%**。各卡默认路径的两项损失增量均低于 0.005。

分支 `Go2026-fastcuda`，原版 `1b856e831`，实测代码 `3e1172f19`。同一个 Linux 可执行文件包含 SM86、SM89、SM120a 代码。

## 吞吐与配置

单位为局面/秒，配置为每线程 batch × 同卡推理线程数。两版分别取已测配置中的最高值，主表限定 batch ≤ 64、1～4 流。双流列给出仅用两个线程时的最高值和对应 batch。

| 模型 | RTX | 原版 · 配置 | 新版 · 配置 | 增幅 | 新版双流 · batch | 原版 / 新版组合数 |
|---|---:|---:|---:|---:|---:|---:|
| TF3 | 5090 | 6,580 · 24×2 | **7,309 · 40×2** | +11.1% | 7,309 · 40 | 118 / 118 |
| TF3 | 4070 | 1,932 · 15×2 | **2,196 · 10×2** | +13.7% | 2,196 · 10 | 120 / 120 |
| TF3 | 3080 | 1,760 · 56×3 | **1,929 · 55×3** | +9.6% | 1,925 · 56 | 104 / 103 |

组合数按 batch 和流数去重。先用早期版本选出候选，再用最终代码复测。部分模型在最终版本只复测了候选点，不能由此断定其他组合更慢。校验失败的运行、单独校验精度的短测试、手动精度模式和补充对照均不参加主表排名。

3080 固定为 16×2 时为 1,806，比其峰值低 6.4%。固定 batch 16 并在 1～4 流中择优，16×4 达到 1,848，低 4.2%。

### 交替复测

在每版各自选定的配置上，各跑四次，顺序为 AB、BA、AB、BA。表中为四次的中位数，配置选定后不再随新增测速点改变。

| 模型 | RTX | 原版 · 配置 | 新版 · 配置 | 中位数增幅 |
|---|---:|---:|---:|---:|
| TF3 | 5090 | 6,237 · 24×2 | 6,958 · 40×2 | +11.6% |
| TF3 | 4070 | 1,928 · 15×2 | 2,181 · 10×2 | +13.1% |
| TF3 | 3080 | 1,758 · 56×3 | 1,918 · 55×3 | +9.1% |

## 相对 FP32 的损失增量

每格依次为 **Δp0loss / Δvloss**，越小越好。原版和新版分别减去同一组数据上关闭 TF32 的 FP32 参考值。最后一列直接计算新版减原版，负数表示改善。每版按峰值的 batch、流数、内部分批和实际计算路径匹配验证记录。重复运行和多个线程各项取最大值。

| 模型 | RTX | 原版 − FP32 | 新版 − FP32 | 新版 − 原版 |
|---|---:|---:|---:|---:|
| TF3 | 5090 | +0.003717 / +0.002590 | +0.003036 / +0.002929 | -0.000681 / +0.000339 |
| TF3 | 4070 | +0.002761 / +0.003473 | +0.003519 / +0.002828 | +0.000758 / -0.000645 |
| TF3 | 3080 | +0.003005 / +0.002754 | +0.002085 / +0.002326 | -0.000920 / -0.000429 |

两项增量均 ≤ 0.005 才归入默认档。最大增量在 (0.005, 0.02] 的方案另列，任一超过 0.02 则淘汰。该判定仅覆盖表中权重和数据。

| 模型 | 权重 | 样本数 | FP32 p0loss | FP32 vloss |
|---|---:|---:|---:|---:|
| TF3 | `kata1-tf3-b11c768-s12802M-d6703M.bin.gz` | 4,096 | 1.553284730 | 0.512306390 |

验证集为 `go_tf3_val_4096.npz`，权重来自 [KataGo 官方网络](https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-tf3-b11c768-s12802M-d6703M.bin.gz)。3080 原版同一配置的其他调优路径中，Δp0loss 最大为 +0.003313。上表只取实际峰值路径。

备选 `KATAGO_FASTCUDA_MODE=fp8fast` 将全部 33 层的 OUT、Up/Gate 和 Down 改成 FP8。4070 在 18×2 达 2,225，比默认版快 1.3%，损失增量为 +0.009809 / +0.002473。5090 在 40×2 为 7,210，低于默认版，增量为 +0.008588 / +0.002681。两者均不默认开启。

策略交叉熵取通道 0 并包含 pass，价值交叉熵取前三个目标通道并乘 1.2。样本按全局目标第 25 列加权，策略另乘第 26 列，价值另乘 1 减第 35 列。列号从 0 开始，分母为样本权重之和。

## 哪些层改了精度

QKV 投影仍用 INT8，注意力里的 QKᵀ 和注意力权重乘 V 仍用 FP16，残差保留 FP16。下表的精度是矩阵乘输入的格式。FP8 指直接 E4M3、FP16 累加，MXFP8 使用额外的每 32 通道缩放和 FP32 累加。INT8 使用 INT32 累加。分组大小指激活缩放的通道数。静态 INT8 按 V 通道提前平衡并在 OUT 权重中抵消缩放。

| 模型 | RTX | OUT | Up/Gate | Down |
|---|---:|---:|---:|---:|
| TF3 | 5090 | 每块第 2 层由逐行 INT8 改为 FP8，其余保留逐行 INT8 | 保留 INT8 | MXFP8 → FP8 |
| TF3 | 4070 | 每块第 1 层保留逐行 INT8，第 2、3 层改为静态 INT8 | 每块第 1、3 层由 INT8 改为 FP8，第 2 层保留 INT8 | 分组 64 INT8 → FP8 |
| TF3 | 3080 | 每块第 1 层由逐行 INT8 改为分组 32 INT8，第 2、3 层改为静态 INT8 | 保留 INT8 | 保留分组 128 INT8 |

11 个外层块各有 3 个 Transformer 层，共 33 层。以上从 1 开始计数。外层 768↔384 投影保留 INT8。QKV 布局改为按头连续排列，调整共享内存排布，融合旋转位置编码、注意力归约和输出转换。沿用同卡权重共享，缓存键区分新的精度模式。

## 复测

Linux 三卡和 Windows RTX 4060 均通过实际 GTP 搜索检查。Linux 对本页模型完成 19 项引擎级 Compute Sanitizer 检查，全部通过。测试范围只覆盖所测形状与内核。

Linux 使用 CUDA 12.8.93。5090、4070、3080 的功率上限分别为 575、200、280 W。新版使用默认 AUTO，运行前清除手动设置的 `KATAGO_FASTCUDA_*`。下面以一张可见显卡为例，按表中配置修改 B 和 S。图捕获、权重打包、调优、预热和标签评估均在计时区间外。`actualWallNNEvalsPerSec` 等于每线程 batch × 线程数 × 每线程计时轮数，除以完整输入输出的墙钟秒数。单局搜索还受填批率和时延影响。

```bash
cmake -S cpp -B build-fastcuda -DCMAKE_BUILD_TYPE=Release -DUSE_BACKEND=FASTCUDA \
  -DNO_GIT_REVISION=ON -DKATAGO_AUTO_FETCH_DEPS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=OFF "-DCMAKE_CUDA_FLAGS=-gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_120a,code=sm_120a"
cmake --build build-fastcuda --parallel 4 --target katago
B=16
S=2
MODEL=kata1-tf3-b11c768-s12802M-d6703M.bin.gz
cfg=$(mktemp)
trap 'rm -f "$cfg"' EXIT
printf '%s\n' 'nnCacheSizePowerOfTwo = 18' 'nnMutexPoolSizePowerOfTwo = 15' 'nnRandomize = false' > "$cfg"
printf 'numNNServerThreadsPerModel = %s\nnnMaxBatchSize = 64\n' "$S" >> "$cfg"
for ((i=0;i<S;i++)) ; do printf 'gpuToUseThread%s = 0\n' "$i" >> "$cfg" ; done
./build-fastcuda/katago benchmarknn -config "$cfg" -model "$MODEL" -batch-size "$B" \
  -boardsize 19 -require-exact-nnlen -warmup 24 -iterations 128 -json
```

以上命令复测吞吐。损失增量另用相同的模型和内核，在计时后对各个线程运行带标签的样本，末批补齐部分不计入统计。

- [逐次记录](measurements.csv)的 `in_peak_search=1` 表示参与主表。`timing` 仅计时，`PASS` 通过精度门槛，`ALT` 为备选。`dp` 和 `dv` 分别表示两项增量。`abgo` 或 `ab21` 是交替复测，`repeat` 从 0 开始。
- [逐层对照](precision.csv)依据两版实际采用的计算路径和源码分派规则展开。`row` 是逐行动态缩放，`gN` 是每 N 通道一组，`staticV` 是按 V 通道预平衡。不同批量或调优结果可能改变分组方式。
