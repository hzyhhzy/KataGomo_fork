# 围棋 TF3 FastCUDA 实测 · 2026-12-21

在 19×19 棋盘上，三张实测卡的满批吞吐较本分支原版提高 **9.6%～13.7%**。各卡默认路径的两项损失增量均低于 0.005。

分支 `Go2026-fastcuda`，原版 `1b856e831`，实测代码 `3e1172f19`。同一个 Linux 可执行文件包含 SM86、SM89、SM120a 代码。

## FastCUDA 的 fastcudaNumStreams 和动态 batch

`fastcudaNumStreams` 是每个逻辑 NN server 启动的推理线程数，默认 2。每个推理线程使用独立的 CUDA 流。`numNNServerThreadsPerModel` 仍按配置里要列出的 GPU 数填写，每张卡指定一次。引擎先解析设备，再按流数重复整组映射。以下配置在两张卡上创建四个推理线程，设备顺序为 0、1、0、1。

```ini
numNNServerThreadsPerModel = 2
cudaDeviceToUseThread0 = 0
cudaDeviceToUseThread1 = 1
fastcudaNumStreams = 2
nnMaxBatchSize = 16
```

**迁移旧配置**时，如果之前已把同一张卡写了两次，请去掉重复项并改回每卡一个逻辑 server。也可直接加 `fastcudaNumStreams = 1` 保持原来的推理线程数。请将旧键 `stream` 改名为 `fastcudaNumStreams`。引擎不会读取旧键。省略新键时，每个逻辑 server 默认开启两流。展开后最多 1024 个推理线程。

GTP 启动时以 G 表示展开前的 `numNNServerThreadsPerModel`（默认 1），S 表示 `fastcudaNumStreams`，B 表示每流的 `nnMaxBatchSize`，T 表示 `numSearchThreads`。

| 显式设置 | 引擎补齐的值 |
|---|---|
| 都没设 | B = 16，再按下一行求 T |
| 只设 B | T = (S × G + 1) × B + 4 × G |
| 只设 T | B = (T − 4 × G) / (S × G + 1)，向下取偶数，最小 4 |
| B 和 T 都设了 | 原值生效 |

单卡双流默认使用 52 个搜索线程，示例中的双卡双流使用 88 个。如果沿用示例配置中已有的 `numSearchThreads`，该值仍然生效。要自动计算线程数，请注释掉这一行。推导出的线程数需在引擎允许的 1～4096 范围内。

`benchmark` 用本轮实际测试的线程数计算 B。设了 `nnMaxBatchSize` 时，各档沿用这个上限。启动日志中会打印每档的 T 和 B。围棋版的命令行选项 `-fixed-batch-size` 或 `-half-batch-size` 优先于配置文件。

围棋 FastCUDA 按实际送入的行数推理。对显式指定 batch 的 `benchmarknn`，每个展开后的推理线程独立处理该大小的批次。

可在仓库根目录执行 `python docs/fastcuda-20261221/check_batch.py /path/to/katago /path/to/model.bin.gz`，用一张卡检查 GTP 补齐规则、多个逻辑 server 的展开和 benchmark 切档。脚本运行短搜索，不比较速度。

### 配置与批次验证 · 2026-12-24

在 RTX 4060（Windows）和 RTX 5090（Linux）各用一张卡运行 GTP 和 `benchmark`，模型为围棋 B11，19×19。使用 `fastcudaTuneMode = 1`，双流配置下得到以下结果。5090 上有其他任务同时运行，只检查功能和输出。

| 输入 | 验证结果 |
|---|---|
| GTP 省略 T 和 B | T = 52，B = 16 |
| GTP 只设 B = 24 | T = 76 |
| GTP 只设 T = 64 或 20 | B 分别为 20 和 4 |
| GTP 同时设 T = 20、B = 32，另设 `fastcudaNumStreams = 1` | 保留两个显式值，启动一个推理线程 |
| `benchmark -t 12,34,64`，未指定 B | 依次使用上限 4、10、20 |
| 相同命令，配置中指定 B = 8 | 三档上限均为 8 |
| 配置 B = 8，另传 `-fixed-batch-size 6` | 三档上限均为 6 |

多卡部分单独用配置代码模拟了 1、2、6、8、10 个设备槽位，每槽 1、2、3 流，核对了设备映射顺序及 1～4096 个搜索线程的反算结果。本轮未实测多张物理显卡并行运行。

## CUDA Graph

FastCUDA 默认关闭 CUDA Graph。省略配置、写 `cudaUseCudaGraphs = false` 或 `cudaUseCudaGraphs = auto` 都直接执行推理。要开启，在 cfg 中写 `cudaUseCudaGraphs = true`，或在启动命令末尾加 `-override-config cudaUseCudaGraphs=true`。围棋 FastCUDA 构建的原生 CUDA 回退路径也默认关闭。参与分布式自对弈时，contribute 始终关闭此选项。

关闭时，FastCUDA 自动调优直接提交计算并使用 CUDA 事件计时。调优模式、流数和批量上限仍可独立设置。两种执行方式使用不同的调优缓存，第一次切换时可能重新调优。FastCUDA 专用路径的初始化日志显示实际的 `cudaUseCudaGraphs` 值。

## FastCUDA 调优模式

`fastcudaTuneMode` 是运行时配置。新版引擎在未指定调优选项时默认使用模式 2。可以在配置文件中写 `fastcudaTuneMode = 2`，或在启动命令末尾加 `-override-config fastcudaTuneMode=3` 临时切换，无需重新编译。

| 值 | 行为 | 磁盘缓存 |
|---|---|---|
| `1` | 使用预设和库的静态选择规则，跳过现场计时 | 不读不写 |
| `2`（默认） | 只对缺失或失效的项现场计时，结果供后续进程复用 | 读写 |
| `3` | 每次启动重新计时，同一进程内同型号的卡复用结果 | 不读不写 |

模式 2、3 都在推理线程初始化期间完成所需的计时选核。GTP 在所有线程就绪后才接收指令，测速前也会等待调优完成。每组由首个进入初始化的推理线程负责调优，无需指定 GPU 0。

引擎根据设备名称、计算能力、SM 数量、L2 和共享内存容量分组。不同组可以并行选核。同组只在模型布局、批量档位、遮罩和计算方式等匹配时共享适用的变体编号。GPU 指针、库句柄和 CUDA Graph 保留在各自的设备上。三种模式都需要加载权重和建立运行环境。

模式 2 沿用 TensorRT 后端定位主数据目录的方式，独立存入 `fastcudacache` 子目录。Linux 通常为 `~/.katago/fastcudacache`，指定 `homeDataDir` 后为该路径下的 `fastcudacache`。驱动、CUDA 或 cuBLASLt 版本变化、遇到新形状或文件校验失败时可能补测。缓存不可写时仍可推理，但无法保证下次启动能复用。

旧配置 `fastcudaAutoTune = false` 和 `true` 分别对应 1 和 3。两种键同时存在时以 `fastcudaTuneMode` 为准。第 3 档不更新第 2 档的文件。如需重新生成磁盘缓存，可用模式 2 指定新的 `homeDataDir`。

FastCUDA 缓存日志由引擎的 Logger 统一输出。模式 2 新建、保存、命中或忽略损坏的缓存时，日志会包含完整文件路径和文件名。可用 `logFile` 记录到文件，或用 `logToStderr = true` 在标准错误查看。关闭终端日志不会影响缓存读写。模式 3 开启 `KATAGO_FASTCUDA_VERBOSE=1` 后，进程内的 `[FC_CACHE] publish` 和 `reuse` 日志也由 Logger 输出。

## B11 启动与吞吐复测

调优开关控制 B11 专属路径。B10、通用路径和原生 CUDA 回退不使用这个调优器。初始化会按配置的最大 batch 从大到小准备执行计划，同一批量档位复用选核结果。例如 32×2 下，这台机器只计时 32、16、8、4、1 五个档位。每个线程仍需自己的执行计划。开启 CUDA Graph 后，普通 GTP 可按需创建图，计时选核不会延后到首手。

10 张 RTX 3080（每卡 200 W），19×19 B11，batch 32，每卡两流，750 搜索线程。每行启动独立 GTP 进程，等 `name` 返回后在空棋盘上执行 10000 visits 的 `genmove b`。单位为秒，默认启动均未指定调优选项。

| 模式 | 启动至 GTP 响应 | 就绪后首手 | 启动至首手返回 | B11 选核次数 |
|---|---:|---:|---:|---:|
| 2 默认，空缓存 | 22.45 | 1.12 | 23.57 | 5 |
| 2 默认，已缓存 | 16.49 | 1.06 | 17.56 | 0 |
| 3 第一次启动 | 22.64 | 1.15 | 23.80 | 5 |
| 3 再次启动 | 22.22 | 1.15 | 23.37 | 5 |
| 1 预设 | 16.42 | 1.16 | 17.58 | 0 |
| 修改前模式 3，逐卡按需调优 | 19.68 | 28.86 | 48.54 | 38 |

默认模式首次启动相对已有缓存多用约 6 秒。两次模式 3 分别由 GPU 0、GPU 6 独立完成全部选核。三种模式下 GTP 就绪后均未出现新的调优或缓存读写记录。模式 1、3 测试前后，模式 2 缓存文件的内容和修改时间均未改变。首手包含搜索，不能用于比较稳态推理速度。

同机运行模式 3 的 `benchmark`，5 次选核均出现在开始测速前。模式 2 的 `benchmarknn` 使用同一批缓存，每线程预热 30 次、计时 240 次，无新增调优，完整输入输出合计 12,081 eval/s。另用测试版将十张相同的卡标记为两组，确认两组调优时间区间重叠。该测试只验证分组逻辑，未使用物理异构显卡。

接入磁盘缓存前，另测了预设与现场调优两种策略的稳态吞吐。独立测试程序在各流上传固定输入，计时中只重放前向 CUDA Graph 并等待流完成。关、开、开、关四轮，每流预热 40 次，计时 320 次，按全部流的墙钟耗时计算各轮吞吐并取均值。现场调优与预设分别为 11,776 和 11,826 eval/s（+0.43%）。完整输入输出另用 `benchmarknn` 对比修改前版本与预设版本，每流预热 30 次、计时 240 次，分别为 11,907 和 11,875 eval/s（−0.27%）。本轮仅复测 SM86。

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
printf 'numNNServerThreadsPerModel = 1\ngpuToUseThread0 = 0\nfastcudaNumStreams = %s\nnnMaxBatchSize = 64\n' "$S" >> "$cfg"
./build-fastcuda/katago benchmarknn -config "$cfg" -model "$MODEL" -batch-size "$B" \
  -boardsize 19 -require-exact-nnlen -warmup 24 -iterations 128 -json
```

以上命令复测吞吐。损失增量另用相同的模型和内核，在计时后对各个线程运行带标签的样本，末批补齐部分不计入统计。

- [逐次记录](measurements.csv)的 `in_peak_search=1` 表示参与主表。`timing` 仅计时，`PASS` 通过精度门槛，`ALT` 为备选。`dp` 和 `dv` 分别表示两项增量。`abgo` 或 `ab21` 是交替复测，`repeat` 从 0 开始。
- [逐层对照](precision.csv)依据两版实际采用的计算路径和源码分派规则展开。`row` 是逐行动态缩放，`gN` 是每 N 通道一组，`staticV` 是按 V 通道预平衡。不同批量或调优结果可能改变分组方式。
