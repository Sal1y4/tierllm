"""Compare prefill logits of the engine's model against HF transformers for
one prompt (teacher forcing over the whole sequence)."""

import argparse

import torch

from tierllm.config import ModelConfig, resolve_model_path
from tierllm.engine.forward_batch import ForwardBatch
from tierllm.kernels.attention import DecodeWorkspace
from tierllm.layers.attention import AttentionBackend, KVCache
from tierllm.models import load_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
args = ap.parse_args()

path = resolve_model_path(args.model)
cfg = ModelConfig.from_pretrained(path)
model = load_model(path, cfg, 4096, torch.bfloat16)
P = 16
kv = KVCache(cfg.num_layers, 256, P, cfg.num_kv_heads, cfg.head_dim, torch.bfloat16, "cuda")
backend = AttentionBackend(kv, DecodeWorkspace(8, cfg.num_heads, cfg.head_dim, 4, "cuda"))
for a in model.attention_layers():
    a.backend = backend

from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(path)
ids = tok("The quick brown fox jumps over the lazy dog. In 1905, Albert Einstein published", return_tensors="pt").input_ids[0].cuda()
T = ids.numel()
pages = torch.arange(1, 1 + (T + P - 1) // P, dtype=torch.int32, device="cuda")
batch = ForwardBatch(
    is_decode=False,
    input_ids=ids,
    positions=torch.arange(T, device="cuda"),
    out_slots=(pages.long()[torch.arange(T, device="cuda") // P] * P + torch.arange(T, device="cuda") % P),
    page_table=pages[None, :],
    cu_q=torch.tensor([0, T], dtype=torch.int32, device="cuda"),
    kv_lens=torch.tensor([T], dtype=torch.int32, device="cuda"),
    max_q_len=T,
)
with torch.no_grad():
    ours = model(batch)
del model
torch.cuda.empty_cache()
hf = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()
with torch.no_grad():
    ref = hf(ids[None]).logits[0].float()
diff = (ours - ref).abs()
print(f"T={T} max_abs_diff={diff.max().item():.4f} mean_abs_diff={diff.mean().item():.5f}")
print("top1 agreement:", (ours.argmax(-1) == ref.argmax(-1)).float().mean().item())
