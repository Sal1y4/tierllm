# 第 2 块：radix 前缀缓存 + GPU/CPU 分层 KV

## 做了什么

代码在 `tierllm/kv/`：

| 文件 | 内容 |
|---|---|
| `radix.py` | 页粒度的 radix 树。每个节点覆盖整数个页，KV 可以在 GPU（`device` 页号列表）、CPU（`host` 页号列表）或两边都有 |
| `pool.py` | 页分配器（空闲链表）；pinned CPU 池，布局 `[页, K/V, 层, 16*头*维]`，一页的所有层连续 |
| `transfer.py` | 独立 CUDA stream 上的异步搬运；每次搬运是一个 `TransferOp`（一批页、方向、相关节点、完成 event） |
| `kernels/kv_copy.py` | 一个 Triton kernel 搬一批零散的页：GPU 通过统一虚拟地址直接读写 pinned 内存，GPU 端和 CPU 端的页都不需要连续 |

### 树的三条规则

1. 每个节点至少有一份副本（GPU 或 CPU），两份都没有就删掉。
2. 节点在 GPU 上，它的父节点也一定在 GPU 上。所以一次匹配总是“前面一段在 GPU，后面一段在 CPU”，加载回来只需往后接。
3. 正在被请求使用的节点（`lock_ref > 0`，沿路径计数到根）的 GPU 页不会被释放；有搬运在路上的节点（`op` 不为空）两边的页都不释放。

### GPU 淘汰（`evict`）

按 LRU 挑“GPU 叶子”（自己在 GPU、子节点都不在 GPU、没被锁）：

- 已经有 CPU 副本：直接释放 GPU 页。
- write_back 且 CPU 有空间：启动 D2H 拷贝，**拷完才释放** GPU 页。
- CPU 没空间：整棵子树丢掉（下次重算），除非子树里有搬运在路上。

### 加载回来（`match_prefix`）

匹配到 CPU 上的段时，分配 GPU 页、提交 H2D 拷贝，然后立刻返回；请求的第一次前向之前让计算 stream 等这个 event（GPU 端等，CPU 不阻塞）。排在队列前面的请求会被提前匹配（prefetch），让 H2D 和当前批次的计算重叠。

### 两条 stream 的顺序

- 每次提交搬运前，搬运 stream 先等计算 stream：D2H 一定读到写完的 KV；H2D 不会覆盖还有 kernel 在读的页。
- 需要加载结果的前向，计算 stream 等加载的 event。

### write_back 与 write_through

- write_back：只在 GPU 淘汰时才往 CPU 写，写的量少，但淘汰要等拷贝完成才能腾出页。
- write_through：每次新内容进树就立刻在后台拷到 CPU；淘汰时 CPU 副本通常已经在了，直接释放。

## sglang #50790 的教训怎么用上的

#50790 的根因（我在本机复现并定位）：准入预算把“暂时释放不了的 GPU 页”算成可回收，分配时真释放不了就直接报错退出。这里分三层处理：

1. **结构上避免**：节点只有在它的 D2H 拷贝完成后才会失去 GPU 副本，所以只在 CPU 上的节点永远没有搬运在路上，也永远不会被锁。sglang 里挡住丢弃的正是“只在 CPU、但还在往 L3 写”的子节点，这里不存在这种状态（`tests/test_radix_tiers.py::test_host_only_nodes_are_never_pinned` 随机跑 200 步验证）。
2. **准入不多算**：准入用 `reclaimable_pages() = 树里的 GPU 页 − 被锁的页 − 淘汰时发现卡住的页`。
3. **分配不崩**：`alloc_device` 淘汰后还不够、但有搬运在路上时，等最早的那个搬运完成、处理结果、再淘汰重试；真的没有可等的了才返回失败，调度器再退回请求。`test_pending_writeback_alloc_waits_instead_of_failing` 构造了“要用的页正在写回一个满了的 CPU 池”的场景，分配等了一次后成功。

## 写测试时抓到的两个 bug

随机操作测试（插入、匹配、淘汰、加载、分配交错进行，每步检查不变量：页不重复、计数器和实际一致、没有“GPU 空洞”）抓到：

1. **一批写回里互相踢**：给第 2 个节点腾 CPU 空间时，把第 1 个节点刚分到的 CPU 页踢掉了（它的 `op` 还没设上，看起来像空闲的 CPU 叶子）。改成分到 CPU 页的同时就标记为“搬运中”。
2. **拷贝期间长出了子节点**：节点在写回途中，另一个请求在它下面插入了新的 GPU 子节点；拷贝完成时照常释放了它的 GPU 页，造成“子在 GPU、父不在”的空洞。改成拷贝完成时重新检查它是否还是 GPU 叶子、没被锁，不是就取消释放。

## 和 sglang 对比时发现并修掉的两个命中率问题

第一次和 sglang HiCache 跑同一负载，sglang 命中 78.6%，我这里只有 58.5%，差在最后两轮（我 35%，sglang 90%）。按统计量查出两个原因：

1. **放不下就重算**（`scheduler.py` 的 `schedule_prefill`）：请求的历史在 CPU 上，但 GPU 当时腾不出页来加载，原来的逻辑是放弃 CPU 那段、整段重算。可重算需要的 GPU 页一页不少，等于白白浪费了 CPU 上的副本。改成：只要还有运行中的请求或在途搬运（它们会释放页），就让这个请求先等；只有引擎完全空闲时才退回重算（避免死等）。命中 58.5% → 69.0%。
2. **CPU 层先丢错了东西**（`radix.py` 的 `evict_host`）：CPU 满了按 LRU 丢，而最近用过的往往是“已经加载回 GPU、CPU 上还留着副本”的节点，结果丢掉的是只在 CPU 上、别处没有的冷历史。改成 write_back 下先丢“GPU 上也有”的那份 CPU 副本（以后 GPU 淘汰它时会重新写回），CPU 层基本只放 GPU 上没有的东西，相当于 GPU + CPU 两层容量相加。命中 69.0% → 78.6%，因 CPU 满而整段丢弃的页从 1,261 降到 75。

修完后每轮命中率和 sglang 完全一样（0 / 80 / 84 / 87 / 89 / 90%）。

## 数字

### 负载（`scripts/bench_multiturn.py`）

32 个会话 × 6 轮。第 1 轮 1,200 token 上下文，之后每轮带上全部历史 + 300 个新 token，每轮输出 50–100 token（ignore_eos，贪心）；按轮次交错发送（所有会话的第 r 轮发完才发第 r+1 轮），最多 16 个同时在途。GPU KV 池限定 2,048 页（32,768 token），历史总量到最后约 100k token，必然要淘汰。CPU 层 4,500 页（72,000 token，约 8 GB pinned）。所有配置做完全相同的计算量。

### 本引擎消融（`scripts/run_multiturn_ablation.sh`，`results/multiturn/0.6b/`、`1.7b/`）

Qwen3-0.6B：

| 配置 | 总时间 | 平均 TTFT | P90 TTFT | 前缀命中率 | 实际 prefill 的 token |
|---|---|---|---|---|---|
| 不开前缀缓存 | 19.3 s | 338 ms | 880 ms | 0% | 414,772 |
| radix，只用 GPU | 19.3 s | 338 ms | 879 ms | 0.9% | 410,964 |
| radix + CPU，write_back | 14.3 s | 277 ms | 757 ms | 78.6% | 87,552 |
| 同上 + prefetch | 14.3 s | 275 ms | 729 ms | 78.6% | 87,566 |
| radix + CPU，write_through + prefetch | 17.1 s | 320 ms | 919 ms | 44.6% | 226,885 |

Qwen3-1.7B（KV 每 token 大小和 0.6B 一样：都是 28 层、8 个 KV 头、头维 128，所以页数相同，只是每个 token 的计算更贵）：

| 配置 | 总时间 | 平均 TTFT | P90 TTFT | 命中率 |
|---|---|---|---|---|
| 不开前缀缓存 | 36.7 s | 666 ms | 1,707 ms | 0% |
| radix，只用 GPU | 36.6 s | 665 ms | 1,706 ms | 0.9% |
| radix + CPU，write_back | 22.0 s | 423 ms | 1,071 ms | 77.9% |
| 同上 + prefetch | 22.0 s | 422 ms | 1,046 ms | 77.9% |
| radix + CPU，write_through + prefetch | 28.6 s | 571 ms | 1,692 ms | 44.6% |

读法：

- 只用 GPU 时，一个会话的历史等不到下一轮就被别的会话挤掉了，前缀缓存几乎没用。加上 CPU 层后，79% 的 prompt token 不用重算，prefill 计算量少 79%；总时间 0.6B 少 26%、1.7B 少 40%，平均 TTFT 少 19% / 37%。模型越大，省下的 prefill 越值钱。
- write_through 差：每次新内容都立刻拷到 CPU，CPU 层里存的大多是 GPU 上也有的副本，能多存的历史少了。
- prefetch 几乎没作用（见下）。
- 分配器等待搬运完成约 160 次（合计约 0.9 s）。这正是 #50790 那种情况：这些时刻如果不等而是直接报错，引擎就崩了。

TTFT 降幅比计算量降幅小，是因为 0.6B 的 prefill 本身很便宜，TTFT 很大一部分花在排队上。

### 和 sglang 对比：5 次重复测量（`scripts/run_multiturn_repeat.sh`，`results/multiturn/repeat/`）

**条件**：上面的多轮负载（32 会话 × 6 轮，最多 16 个在途，贪心，ignore_eos），两个模型，每组 5 次，三个引擎配置在每一轮重复里交错跑（机器的慢漂移对各组影响相同）。汇总脚本 `scripts/summarize_repeat.py`：每次运行算 192 个请求的 TTFT 均值 / P50 / P99 和 TPOT（首 token 之后每个 token 的平均间隔 =（总延迟 − TTFT）/（输出数 − 1）），再对 5 次取均值 ± 样本标准差。

- **本引擎 + CPU 层**：GPU 池 2,048 页（32,768 token），CPU 层 4,500 页（72,000 token），write_back，prefetch 开。
- **本引擎只用 GPU**：同 GPU 池，没有 CPU 层，被挤掉的历史下次重算。
- **sglang HiCache write_back**：sglang 1.0.0（本机装的版本带一个只改 HiCache write_back 准入计数的本地修复，用于绕开 sglang issue #50790），用 `sglang.Engine`（进程内离线 Engine，不是 HTTP 服务）的异步流式接口跑同一份 token 序列。参数：`max_total_tokens=32768`、`page_size=16`、`max_running_requests=64`、`chunked_prefill_size=2048`、`cuda_graph_max_bs_decode=64`（它在这张卡上默认只到 8，而负载最多 16 个并发），`hicache_size=8`（69,760 token），`hicache_mem_layout=layer_first`。CPU↔GPU 搬运后端 `hicache_io_backend` 两种都测：`direct` 和 `kernel`。

两边的上下文上限不同（本引擎 `max_model_len=4096`，sglang 用模型默认的 40,960），但这个负载最长的 prompt 约 3,200 token，KV 池大小相同，所以不影响结果。显存预算按 KV 池 token 数对齐，不按显存比例。

Qwen3-0.6B：

| 配置 | 次数 | 总时间（s） | 平均 TTFT（ms） | TTFT P50 | TTFT P99 | TPOT（ms） | 命中率 |
|---|---|---|---|---|---|---|---|
| 本引擎只用 GPU | 5 | 19.30 ± 0.02 | 338 ± 0 | 213 | 1,054 | 16.88 ± 0.01 | 0.9% |
| 本引擎 + CPU 层 | 5 | 14.36 ± 0.16 | 277 ± 4 | 165 | 972 | 12.06 ± 0.12 | 78.2% |
| sglang HiCache，`direct` | 5 | 17.88 ± 1.14 | 351 ± 32 | 213 | 1,311 | 15.00 ± 0.81 | 78.6% |
| sglang HiCache，`kernel` | 5 | **13.46 ± 0.16** | **232 ± 3** | 161 | **727** | **11.73 ± 0.15** | 78.6% |

Qwen3-1.7B：

| 配置 | 次数 | 总时间（s） | 平均 TTFT（ms） | TTFT P50 | TTFT P99 | TPOT（ms） | 命中率 |
|---|---|---|---|---|---|---|---|
| 本引擎只用 GPU | 5 | 36.55 ± 0.01 | 665 ± 1 | 443 | 1,942 | 31.69 ± 0.00 | 0.9% |
| 本引擎 + CPU 层 | 5 | 22.03 ± 0.10 | 424 ± 3 | 267 | 1,372 | 18.49 ± 0.07 | 78.2% |
| sglang HiCache，`direct` | 5 | 24.06 ± 0.20 | 450 ± 4 | 313 | 1,437 | 20.48 ± 0.19 | 78.6% |
| sglang HiCache，`kernel` | 5 | **20.15 ± 0.05** | **347 ± 1** | 243 | **1,011** | **17.52 ± 0.04** | 78.6% |

sglang 1.7B `direct` 有 1 次运行 scheduler 报 CUDA illegal memory access 崩溃，补跑了 1 次（`sglang_hicache_6.json`），表里是 5 次成功的。

**读法（更正之前的结论）**：

- 之前单次测量里写的“开 CPU 层后我比 sglang 快 9–19%”**不成立**。那是因为我给 sglang 选了 `direct` 搬运后端（之前 `page_first` 布局配 `kernel` 会崩，我没再试 `layer_first` 配 `kernel`）。换成 `kernel` 后，sglang 比本引擎快 6%（0.6B）/ 9%（1.7B），TTFT P99 也低 25% / 26%。
- 本引擎开 CPU 层后，总时间比只用 GPU 少 26%（0.6B）/ 40%（1.7B），这个结论 5 次测量都成立，标准差很小。

**差距在哪**（哪些有数据、哪些是推断）：

- **不是命中率**（有数据）：两边命中率 78.2% vs 78.6%，而且两边 99% 的命中都来自 CPU 层（sglang 在 `cached_tokens_details` 里报的 device / host：3,952 / 317,648 token；本引擎 3,120 / 315,984 token）。
- **sglang 内部，搬运方式影响很大**（有数据）：`direct` → `kernel`，总时间 17.88 → 13.46 s（0.6B）、24.06 → 20.15 s（1.7B），其他参数都不变。这说明在这个负载里，CPU↔GPU 搬运的实现方式是决定性因素之一。
- **本引擎在分配时阻塞等搬运**（有数据，因果是推断）：本引擎 + CPU 层每次运行里，分配器阻塞等待写回完成平均 167 次、合计 0.93 s（0.6B），162 次、1.03 s（1.7B）。0.6B 和 sglang `kernel` 的差距是 0.90 s，和这个阻塞时间几乎相等；1.7B 差距 1.88 s，阻塞只解释约一半。没有做“去掉阻塞”的对照实验，所以这只是相关，不是证明。
- **单步计算**（推断）：只用 GPU 时，sglang 之前单次测量比本引擎快 4–7%（18.1 vs 19.3 s、35.1 vs 36.6 s；sglang 只用 GPU 这组没有重复 5 次）。它用 FlashInfer 的注意力和采样 kernel，这个负载的 prefill 带长前缀，我自己的 Triton prefill 注意力可能更慢。1.7B 剩下的那一半差距可能来自这里。
- **sglang 多进程和 IPC**：从 `kernel` 后端的结果看，它的多进程结构在这个负载下并没有让它变慢，之前“IPC 拖慢 sglang”的推测也不成立。

### 之前的单次测量（`scripts/run_multiturn_sglang.sh`，`results/multiturn/sglang_0.6b/`、`sglang_1.7b/`）

都是 1 次运行，sglang 用 `direct` 后端，保留作记录：

| 模型 | 配置 | 本引擎 时间 / 平均 TTFT / 命中 | sglang（`direct`）时间 / 平均 TTFT / 命中 |
|---|---|---|---|
| 0.6B | radix 只用 GPU | 19.3 s / 338 ms / 0.9% | 18.1 s / 340 ms / 1.0% |
| 0.6B | + CPU 层 write_back | 14.3 s / 275 ms / 78.6% | 17.6 s / 338 ms / 78.6% |
| 0.6B | + CPU 层 write_through | 17.1 s / 320 ms / 44.6% | 20.5 s / 466 ms / 38.7%（3 次里 2 次崩溃） |
| 1.7B | radix 只用 GPU | 36.6 s / 665 ms / 0.9% | 35.1 s / 681 ms / 1.0% |
| 1.7B | + CPU 层 write_back | 22.0 s / 422 ms / 77.9% | 24.3 s / 450 ms / 78.6% |
| 1.7B | + CPU 层 write_through | 28.6 s / 571 ms / 44.6% | 32.0 s / 749 ms / 40.8% |

nano-vllm（`scripts/run_nanovllm.sh`，`results/multiturn/nanovllm_*`）没有 CPU 层，前缀缓存按 256 token 一块做哈希。同 GPU 池（128 块 = 32,768 token）、`max_num_batched_tokens=2048`：0.6B 20.9 s / 平均 TTFT 386 ms，1.7B 37.6 s / 713 ms，命中率都是 0.8%，和本引擎只用 GPU 时一样（历史等不到下一轮就被挤掉）。它只有同步的离线接口，驱动脚本直接调它的 scheduler 和 model_runner 一步一步跑，TTFT 是“加入请求”到“产出第一个 token 那一步结束”。

这组单次测量里“我比 sglang 快”的结论已被上面 5 次测量推翻（原因是 sglang 用了 `direct` 后端）。

- sglang 0.6B write_through 跑了 3 次，2 次 scheduler 报 CUDA illegal memory access 崩溃（1.7B 同配置跑 1 次正常）。没有深挖，只记录现象；`sglang_hicache_write_through_try2.json` 是跑通的那次。

prefetch 的一次失败尝试：把“提前加载的前提”从“空闲页够”放宽到“空闲 + 可回收页够”，命中率从 55% 掉到 27%。提前给排队请求加载时会淘汰别的会话马上要用的历史，等于拿确定的损失换不确定的重叠。保留了原来的保守条件；现在的 prefetch 在高压力下基本不触发，这是如实的结论。
