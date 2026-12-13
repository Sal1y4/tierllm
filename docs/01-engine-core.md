# 第 1 块：引擎核心（分页 KV、注意力 kernel、模型、调度、CUDA Graph）

## 做了什么

一个能独立跑 Qwen3 稠密模型（bf16 / fp32）的小推理引擎，不依赖 HF 的前向，也不依赖 flash-attn、vLLM、sglang 的 kernel。代码在 `tierllm/`：

| 文件 | 内容 | 行数级别 |
|---|---|---|
| `kernels/attention.py` | 两个 Triton kernel：`extend_attention`（任意长度的新 token，用于 prefill、chunked prefill）和 `decode_attention`（每个请求 1 个 token，GQA 分组一起算，split-K） | ~330 |
| `layers/` | RMSNorm、RoPE、合并的 gate/up MLP、分页注意力层（先把本步 K/V 写进页，再通过页表做注意力） | ~150 |
| `models/qwen3.py` | Qwen3 解码器，QKV 合并成一个 GEMM；从 safetensors 直接加载权重；`MODEL_REGISTRY` 按 `architectures[0]` 选模型，换模型只需加一个文件 | ~170 |
| `engine/model_runner.py` | 显存测算（按峰值激活决定 KV 页数）、拼 batch、decode CUDA Graph 捕获和重放 | ~230 |
| `engine/scheduler.py` | 连续批处理、chunked prefill、准入预算、请求退回 | ~260 |
| `engine/engine.py` | `LLMEngine.generate()` / `add_request()` + `step()` | ~150 |

### 分页 KV

GPU 上每层一块大张量 `k[layer, slot, kv_head, head_dim]`，`slot = page * 16 + offset`。每个请求有一个页列表，第 n 个 token 在 `pages[n // 16]` 页的第 `n % 16` 格。页不需要连续，所以：

- 不同请求的 KV 交错放没关系，没有外部碎片；
- 前缀缓存只要把同一组页号放进两个请求的页列表里就共享了，不用拷贝；
- 换出到 CPU 再换回时，回来的页号可以和原来不同。

页 0 留作“垃圾页”：CUDA Graph 补齐用的空行都往这里写。

### 注意力 kernel

- **extend**：FlashAttention 式的分块在线 softmax。每个程序处理一个请求的一段 query（64 行）和一个 head，按 64 个 token 一块沿页表取 K/V，用绝对位置做因果遮罩。同一个 kernel 处理“前缀已缓存、只算后半段”的情况，所以 chunked prefill 和前缀复用都不需要特殊路径。
- **decode**：每个程序负责（请求，KV head），把这个 GQA 组的 2 个 query head 一起算，K/V 从显存读一次用两次。上下文长、batch 小时用 split-K 把一个请求的上下文切成几段并行，最后再合并（log-sum-exp 加权）。launch 形状只取决于 batch 大小，长度从显存读，所以能被 CUDA Graph 捕获。
- 实测 decode 注意力有效带宽 560–590 GB/s（RTX 5070 理论 672 GB/s），见 `scripts/profile_decode.py`。

### 调度

每个 `step()` 跑一次前向：

1. 有 prompt 没算完的请求（上一步切了一半的，或者排队的新请求）就跑 prefill，最多 `chunk_size` 个 token；超长 prompt 切成多段跨步完成（chunked prefill），保证 decode 不会被一个长 prompt 卡太久。
2. 否则所有运行中的请求各 decode 一个 token。

准入：新请求要的页数 + 给 decode 留的余量 ≤ 空闲页 + 缓存里可回收的页 − 运行中请求的 decode 余量。真分配不到时，从最新的请求开始“退回”：它算好的整页 KV 先放进前缀缓存，请求回到队首，下次进来大部分 KV 直接命中。引擎不会因为 KV 不够而崩。

### CUDA Graph

decode 的前向（28 层 + lm_head）对 batch 大小 1、2、4、8、16、32…最大值各捕获一张图，共用一个内存池。每步把 token、位置、写入槽位、页表、长度拷进固定的输入缓冲区，然后 replay。实际 batch 向上取整到最近的图，多出来的行写垃圾页、长度设 1。

## 为什么这样做

- **自己写注意力 kernel**：作业要求把 KV 管理做透，页表格式、split-K、补齐行这些都要能讲清楚；用现成的 flash-attn 也做得到，但页表格式要迁就它。Triton 写完后单测对比 PyTorch 参考实现（`tests/test_attention_kernels.py`，11 个用例，含非连续页、不同前缀长度、混合 prefill/decode）。
- **fp32 模式**：bf16 下不同实现的舍入不同，HF 自己的 eager 和 sdpa 两种注意力在同一个 prompt 上 top-1 就只有 85% 一致（`scripts/hf_noise_floor.py`），没法用 bf16 证明“逐 token 一致”。所以 kernel 支持 fp32（关掉 TF32），用 fp32 和 HF fp32 比，要求逐 token 完全相同。

## 数字

### 正确性（`scripts/check_vs_hf.py`，结果在 `results/correctness/`）

条件：Qwen3-0.6B，贪心解码 64 token，8 个 prompt × 2 轮（第 2 轮 = 第 1 轮 prompt + 输出 + 追问，走前缀缓存），中间插一轮无关请求把第 1 轮的 KV 挤到 CPU。引擎配置故意压到很小：GPU 只给 96 页（1,536 token），chunk 64，开 CUDA Graph，过程中发生了请求退回、写回 CPU、从 CPU 加载回来。

| 精度 | 策略 | 完全一致的请求 | 一致的 token |
|---|---|---|---|
| fp32 | write_back | 16/16 | 1024/1024 |
| fp32 | write_through | 16/16 | 1024/1024 |
| bf16 | write_back | 13/16 | 855/1024 |

bf16 下 3 个请求分叉，分叉位置 HF 自己 top-1 和 top-2 的 logit 只差 0.125–0.25，也就是 bf16 在这个数值范围的 1 个精度单位，属于并列项的舍入差，不是逻辑错误。

### 离线吞吐（nano-vllm 的 bench 同款负载）

256 个请求，prompt 100–1024 token（随机 token），输出 100–1024 token，temperature 0.6，ignore_eos。

第一块做完时是 2,868 tok/s，sglang 默认参数 2,783 tok/s。**这个对比不公平，作废**：两边 KV 池大小不同，sglang 在这张卡上默认 decode CUDA Graph 只到 batch 8。对齐参数后 sglang 是 3,630 tok/s，比当时的我快 27%。

decode 是瓶颈（41 s / 47 s）。当时我以为每步 13.8 ms 已经接近带宽上限，后来 profile 发现“权重 + 逐元素算子”那部分比只读权重慢一倍，是几百个小 kernel 的开销。融合 kernel 和 overlap 调度之后到 3,591 tok/s，和对齐后的 sglang 只差 1%。过程、消融和对齐参数见 `03-performance-and-serving.md`。
