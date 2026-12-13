"""Batched sampling: greedy rows use argmax; the rest temperature, top-k,
top-p, then multinomial."""

from __future__ import annotations

import torch


def _dev(vals, dtype, dev):
    # pinned + non_blocking: a plain torch.tensor(..., device=cuda) waits for
    # the GPU queue to drain, which would break overlap scheduling.
    return torch.tensor(vals, dtype=dtype).pin_memory().to(dev, non_blocking=True)


class Sampler:
    def __init__(self, seed: int = 0, device="cuda"):
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

    def __call__(self, logits: torch.Tensor, params) -> list[int]:
        return self.sample_gpu(logits, params).tolist()

    def sample_gpu(self, logits: torch.Tensor, params) -> torch.Tensor:
        greedy = [p.temperature <= 0 for p in params]
        if all(greedy):
            return logits.argmax(-1)
        dev = logits.device
        temps = _dev([max(p.temperature, 1e-5) for p in params], torch.float32, dev)
        x = logits / temps[:, None]
        top_k = [p.top_k for p in params]
        top_p = [p.top_p for p in params]
        if any(k > 0 for k in top_k) or any(p < 1.0 for p in top_p):
            sorted_x, idx = x.sort(-1, descending=True)
            V = x.shape[-1]
            ks = _dev([k if k > 0 else V for k in top_k], torch.long, dev)
            ranks = torch.arange(V, device=dev)[None, :]
            sorted_x = sorted_x.masked_fill(ranks >= ks[:, None], float("-inf"))
            probs = sorted_x.softmax(-1)
            ps = _dev(top_p, torch.float32, dev)
            cum = probs.cumsum(-1) - probs  # mass strictly before this token
            sorted_x = sorted_x.masked_fill(cum > ps[:, None], float("-inf"))
            x = torch.full_like(x, float("-inf")).scatter(-1, idx, sorted_x)
        probs = x.softmax(-1)
        sampled = torch.multinomial(probs, 1, generator=self.gen).squeeze(-1)
        if not any(greedy):
            return sampled
        return torch.where(_dev(greedy, torch.bool, dev), logits.argmax(-1), sampled)
