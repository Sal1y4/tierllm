# tierllm：带 GPU/CPU 分层 KV cache 的小型 LLM 推理引擎

单卡（RTX 5070 12 GB，WSL2）上从零写的推理引擎，支持 Qwen3 dense 模型（0.6B、1.7B，bf16）。重点是多轮对话场景下的 KV cache 管理：GPU 放不下的历史异步写回 CPU pinned 内存，下一轮再异步加载回来，不用重算。

引擎本体约 2,700 行 Python + Triton（另有约 1,000 行测试和实验脚本），不依赖 vLLM、sglang、flash-attn 或 FlashInfer。

## 功能

| 模块 | 内容 | 代码 |
|---|---|---|
| 注意力 | Triton 分页注意力：prefill（flash 风格在线 softmax，走页表）、decode（GQA 分组、split-K）；fp32 精确模式 | `tierllm/kernels/attention.py` |
| 融合算子 | 残差加 + RMSNorm、QK-norm + RoPE、SiLU×up | `tierllm/kernels/fused.py` |
| 模型 | Qwen3 dense，直接读 HF safetensors；模型层可替换（注册表） | `tierllm/models/` |
| 调度 | 连续批处理、chunked prefill、准入预算、KV 不够时退回请求（不崩）、自适应 decode 余量 | `tierllm/engine/scheduler.py` |
| 执行 | decode CUDA Graph（按 batch 分档捕获）、overlap 调度（GPU 跑第 N+1 步时 CPU 处理第 N 步） | `tierllm/engine/model_runner.py`、`engine.py` |
| 前缀缓存 | 页粒度 radix 树，节点 KV 可在 GPU、CPU 或两边 | `tierllm/kv/radix.py` |
| 分层 KV | pinned CPU 池；一个 Triton kernel 通过 UVA 搬一批零散页；独立 CUDA stream 异步写回和加载；write_back / write_through；prefetch | `tierllm/kv/` |
| 服务 | OpenAI 兼容 API（completions、chat、流式、cached_tokens） | `tierllm/server.py` |

## 主要数字（详细条件见 docs）

- **正确性**：fp32 下和 HF transformers 逐 token 完全一致，16/16 个请求、1,024/1,024 个 token。测试中途发生了请求退回、写回 CPU、从 CPU 加载。另有 28 个单元测试，包括分层 KV 的随机操作测试。
- **离线吞吐**（Qwen3-0.6B，256 个请求，nano-vllm bench 同款负载，参数和 sglang 对齐，各跑 3 次）：3,591 tok/s，sglang 1.0.0 是 3,630 tok/s（差 1%），nano-vllm 是 3,330 tok/s（我快 8%）。消融：关 overlap −3%，关融合 kernel −15%，关 CUDA Graph −13%。
- **多轮对话**（32 会话 × 6 轮，最多 16 个在途，GPU 池 32,768 token，CPU 层约 70k token；每组 5 次，总时间为均值 ± 标准差，TTFT 为 5 次的平均）：

| 模型 | 配置 | 总时间 | 平均 TTFT | TTFT P99 | TPOT | 命中率 |
|---|---|---|---|---|---|---|
| 0.6B | 本引擎，只用 GPU | 19.30 ± 0.02 s | 338 ms | 1,054 ms | 16.9 ms | 0.9% |
| 0.6B | 本引擎 + CPU 层 | 14.36 ± 0.16 s | 277 ms | 972 ms | 12.1 ms | 78.2% |
| 0.6B | sglang 1.0.0 HiCache（`kernel` 搬运） | 13.46 ± 0.16 s | 232 ms | 727 ms | 11.7 ms | 78.6% |
| 1.7B | 本引擎，只用 GPU | 36.55 ± 0.01 s | 665 ms | 1,942 ms | 31.7 ms | 0.9% |
| 1.7B | 本引擎 + CPU 层 | 22.03 ± 0.10 s | 424 ms | 1,372 ms | 18.5 ms | 78.2% |
| 1.7B | sglang 1.0.0 HiCache（`kernel` 搬运） | 20.15 ± 0.05 s | 347 ms | 1,011 ms | 17.5 ms | 78.6% |

  加 CPU 层后总时间少 26%（0.6B）/ 40%（1.7B）。sglang 在命中率相同的情况下仍快 6% / 9%；差距不来自命中率，部分和本引擎分配时阻塞等写回（每次运行约 1 s）有关，分析和 sglang `direct` 搬运的对照见 `docs/02-tiered-kv.md`。nano-vllm 没有 CPU 层，单次测量 20.9 s（0.6B）/ 37.6 s（1.7B）。
- **融合 kernel 单算子**（CUDA Graph 回放计 GPU 时间，bf16）：decode 形状（48 个 token）下，残差加 + RMSNorm 快 9.6 倍，QK-norm + RoPE 快 28 倍，SiLU×up 快 3.2 倍；0.6B 每个 decode 步这些算子从 1.76 ms 降到 0.13 ms（`scripts/bench_fused_ops.py`，`results/fused_ops.json`）。

## 和 sglang #50790 的关系

做这个项目之前，我复现并定位了 sglang HiCache 的一个崩溃（sglang issue #50790：write_back 下准入把暂时释放不了的页算成可回收，分配失败直接退出）。对比实验里用的 sglang 1.0.0 带一个只改这段准入计数的本地修复，修复本身不在这个仓库里。这里的设计直接用上了这个教训：节点只有在写回完成后才失去 GPU 副本；准入预算不计入无法释放的页；分配时等搬运完成后重试，不会崩。见 `docs/02-tiered-kv.md`。

## 文档

1. `docs/01-engine-core.md`：分页 KV、注意力 kernel、调度、CUDA Graph、和 HF 的正确性对比
2. `docs/02-tiered-kv.md`：radix 树、分层 KV、#50790 的教训、多轮消融和 sglang 对比、修掉的命中率问题
3. `docs/03-performance-and-serving.md`：profile、融合 kernel、overlap 调度、离线吞吐消融、OpenAI 服务

## 运行

```bash
pip install -r requirements.txt   # torch 2.11 + cu128, triton 3.6；模型权重从 HF 下载 Qwen/Qwen3-0.6B、Qwen3-1.7B
PY=python                         # 脚本里用 PY / SGPY（装了 sglang 的环境）/ NANOPY（装了 nano-vllm 的环境）指定解释器，
                                  # 本机专用的设置可以写进 scripts/local_env.sh（不进 git），见 scripts/common_env.sh
$PY -m pytest -q                                              # 单元测试
PYTHONPATH=. $PY scripts/check_vs_hf.py --dtype float32       # 和 HF 逐 token 对比
scripts/run_offline_ablation.sh                               # 离线吞吐消融
scripts/run_multiturn_ablation.sh                             # 多轮消融（MODEL=Qwen/Qwen3-1.7B MODEL_TAG=1.7b 换模型）
scripts/run_multiturn_repeat.sh                               # 多轮 5 次重复：本引擎两组 + sglang
python scripts/summarize_repeat.py                            # 汇总均值 ± 标准差、TTFT 分位数、TPOT
PYTHONPATH=. $PY scripts/bench_fused_ops.py                   # 融合 kernel 单算子计时
PYTHONPATH=. $PY -m tierllm.server --host-pages 4500          # OpenAI 兼容服务，端口 30010
```
