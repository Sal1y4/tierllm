"""Noise floor: HF eager vs HF sdpa logits on the same prompt (both bf16)."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tierllm.config import resolve_model_path

path = resolve_model_path("Qwen/Qwen3-0.6B")
tok = AutoTokenizer.from_pretrained(path)
ids = tok("The quick brown fox jumps over the lazy dog. In 1905, Albert Einstein published", return_tensors="pt").input_ids.cuda()
out = {}
for impl in ["eager", "sdpa"]:
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation=impl).cuda().eval()
    with torch.no_grad():
        out[impl] = m(ids).logits[0].float()
    del m
d = (out["eager"] - out["sdpa"]).abs()
print(f"eager vs sdpa: max_abs_diff={d.max().item():.4f} mean={d.mean().item():.5f} top1={(out['eager'].argmax(-1)==out['sdpa'].argmax(-1)).float().mean().item()}")
