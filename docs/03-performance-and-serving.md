# 第 3 块：性能优化（融合 kernel、overlap 调度）和 OpenAI 兼容服务

## 1. 先找瓶颈

第一版离线吞吐 2,845 tok/s，同配置的 sglang 是 3,630。`scripts/profile_step.py` 把一次 decode 拆开（batch 48，上下文 900）：

| 部分 | 耗时 |
|---|---|
| CUDA Graph replay（整个前向） | 13.1 ms |
| 其中注意力（按 580 GB/s 算） | ~8.4 ms |
| 其余（权重 GEMM + 逐元素算子） | ~4.7 ms |
| 采样 + 同步 | ~1 ms |

权重只有 1.5 GB，按显存带宽读一遍约 2.2 ms，“其余”却花了 4.7 ms。原因是一层里有几十个很小的逐元素 kernel（光 RMSNorm 就是 pow、mean、rsqrt、乘、转精度、乘 6 个），28 层下来几百次 launch，每个都要读写一遍激活。

## 2. 融合 kernel（`tierllm/kernels/fused.py`）

三个 Triton kernel，各把一串小算子合成一次 launch：

- **残差加法 + RMSNorm**：一次读 x 和 residual，写出新 residual 和归一化结果。
- **QK-norm + RoPE**：Qwen3 对每个 head 的 q、k 先做 RMSNorm 再旋转，合成一个 kernel，直接从 QKV 合并 GEMM 的输出里读。
- **SiLU(gate) × up**。

难点是数值：为了还能和 HF 逐 token 对齐，kernel 在 PyTorch 原来每一步舍入的位置都做同样的舍入（比如残差加法先舍入成 bf16 再算方差）。fp32 下和 HF 的逐 token 对比仍然 16/16 一致；bf16 下和未融合版本只差 1–2 个最低位（rsqrt、exp 的实现不同），`tests/test_fused_kernels.py` 有界定。

效果：decode 一步 13.1 → 11.4 ms，离线吞吐 3,042 → 3,590（在开着 overlap 的前提下关掉融合对比）。

单算子计时（`scripts/bench_fused_ops.py`，`results/fused_ops.json`）：每个算子在一个 CUDA Graph 里连续捕获 200 次，回放 5 次取最快一次，算每次调用的 GPU 时间，所以不含 Python 和 launch 开销（decode 本来就跑在 CUDA Graph 里）。对照是引擎自己的未融合 PyTorch 路径，bf16，Qwen3-0.6B 的形状（1.7B 类似，见结果文件）：

| token 数 | 残差加 + RMSNorm | QK-norm + RoPE | SiLU×up |
|---|---|---|---|
| 1 | 9.2 → 1.0 µs（8.8×） | 34.5 → 0.9 µs（38×） | 2.0 → 0.8 µs（2.4×） |
| 48（decode 批） | 11.3 → 1.2 µs（9.6×） | 37.0 → 1.3 µs（28×） | 3.4 → 1.0 µs（3.2×） |
| 128 | 12.3 → 1.3 µs（9.5×） | 45.2 → 2.8 µs（16×） | 5.6 → 1.4 µs（4.1×） |
| 2048（prefill 块） | 48.3 → 5.9 µs（8.2×） | 312 → 36 µs（8.7×） | 57.2 → 10.2 µs（5.6×） |

QK-norm + RoPE 提速最大，因为 PyTorch 那边是拆 q/k/v、两次 RMSNorm（每次转 fp32 再转回）、RoPE 的 gather、rotate_half 和乘加，十几个小 kernel。0.6B 一个 decode 步（28 层，每层 2 次残差加 + RMSNorm、1 次 QK-norm + RoPE、1 次 SiLU×up，batch 48）这些算子合计 1.76 → 0.13 ms，省 1.6 ms，和端到端测到的 13.1 → 11.4 ms（省 1.7 ms）吻合。

## 3. overlap 调度（`engine.py` 的 `_decode_overlapped`）

不重叠时，每一步是“GPU 算 → CPU 拿到采样结果 → CPU 记账、判断结束、准备下一步 → GPU 算”，CPU 那段时间 GPU 是空的。

重叠的做法：

1. 第 N+1 步的输入就是第 N 步采样出的 token，直接用 GPU 上那个张量当输入，不用等它回到 CPU；
2. 先把第 N+1 步发射出去，再在 CPU 上处理第 N 步的结果（追加 token、判断结束、释放 KV、准入新请求）；
3. 代价：在第 N 步就结束的请求，已经被放进第 N+1 步了，这一个 token 白算、丢掉。

要注意的坑：

- **隐藏的同步**：`torch.tensor(list, device="cuda")` 和从普通内存往 GPU 拷贝，PyTorch 会等 GPU 队列跑完，overlap 就失效了。所有 CPU→GPU 的小拷贝都改成 pinned 内存 + `non_blocking=True`。
- **退回请求**：如果这一步可能要退回某个请求，而它的 token 还在路上，就先同步处理完上一步，再走普通路径（这种情况很少）。
- **num_computed 先行**：发射时就把每个请求的已算 token 数加 1，这样页分配可以提前算，token 的值晚一步补上。

效果：3,472 → 3,590 tok/s（+3.4%）。0.6B 的 decode 一步 11 ms，CPU 那段约 0.5 ms，收益上限本来就不大；模型越小、batch 越大，CPU 占比越高，收益越明显。

## 4. 离线吞吐：消融和对比（`scripts/run_offline_ablation.sh`、`scripts/run_offline_aligned.sh`）

负载：Qwen3-0.6B，bf16，256 个请求，输入 100–1024 个随机 token，输出 100–1024 token，temperature 0.6，ignore_eos（nano-vllm 的 bench 同款）。两个引擎配置对齐：KV 池都是 59,440 token，最多 256 个请求同时运行，chunked prefill 8192，CUDA Graph 最大 batch 256。每项跑 3 次。

| 配置 | 3 次输出吞吐（tok/s） | 平均 |
|---|---|---|
| tierllm 完整版 | 3,589 / 3,592 / 3,591 | **3,591** |
| 关 overlap 调度 | 3,471 / 3,478 / 3,466 | 3,472（−3.3%） |
| 关融合 kernel | 3,043 / 3,040 / 3,039 | 3,041（−15.3%） |
| 关 CUDA Graph | 3,114 / 3,157 / 3,142 | 3,138（−12.6%） |
| 第一版（无融合、无 overlap） | 2,861 / 2,856 / 2,834 | 2,850 |
| sglang 1.0.0 | 3,632 / 3,629 / 3,628 | **3,630** |
| nano-vllm（bb823b3） | 3,340 / 3,336 / 3,314 | **3,330** |

nano-vllm 的参数：KV 池 232 块 × 256 = 59,392 token（它只按显存比例算池大小，`scripts/bench_nanovllm.py` 打补丁把块数卡住）、`max_num_seqs=256`、`max_num_batched_tokens=8192`，CUDA Graph 默认捕获到 256。注意力用 flash-attn 2.8.3（mjun0812 发布的 cu128 + torch 2.11 预编译包，在单独的 venv 里）。本引擎比它快 7.8%：nano-vllm 没有融合 kernel，也没有 overlap 调度（第一版没有这两项时我是 2,850，比它慢 14%；我推测主要差在注意力 kernel，它用 flash-attn，我用自己写的 Triton，没有单独拆开验证）。

sglang 的参数：`max_total_tokens=59440, max_running_requests=256, chunked_prefill_size=8192, cuda_graph_max_bs_decode=256, mem_fraction_static=0.85`，其余默认。本机 sglang 是 1.0.0 加了我为 #50790 写的本地补丁，补丁只改 HiCache 路径，这个测试没开 HiCache。

结论：同配置下比 sglang 慢约 1%。剩下的差距主要在 decode：sglang 用 FlashInfer 的注意力和采样 kernel。

## 5. OpenAI 兼容服务（`tierllm/server.py`）

- 接口：`/v1/completions`、`/v1/chat/completions`（支持 `stream`、`stream_options.include_usage`）、`/v1/models`、`/health`、`/stats`。
- 结构：引擎独占 GPU，跑在单独线程里循环 `step()`；HTTP 处理（FastAPI + uvicorn，asyncio）通过线程安全队列交请求，引擎线程用 `call_soon_threadsafe` 把新 token 推回各请求的 asyncio 队列。
- 流式输出每次解码整段输出、只发新增后缀，避免把多字节字符切开。
- `usage.prompt_tokens_details.cached_tokens` 报前缀命中数。
- `scripts/check_server.py`：补全、对话、流式第二轮（命中缓存）、32 个并发请求都通过。

一个如实记录的限制：Qwen3 的 chat 模板会改写历史中的 assistant 轮（去掉思考段），所以第二轮 prompt 和第一轮实际生成的 token 序列只在开头一段相同，命中只有 16 token。多轮压测用的是 token 级拼接历史，不受这个影响。
