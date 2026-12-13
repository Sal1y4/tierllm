"""Building blocks shared by decoder models. Numerics follow HF transformers
(RMSNorm in fp32 then cast, RoPE cos/sin cast to the activation dtype) so
greedy outputs can be compared token by token."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tierllm.kernels import fused

# Set by ModelRunner from EngineConfig.fused_kernels (ablation switch).
USE_FUSED = True


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if USE_FUSED:
            return fused.rmsnorm(x, self.weight, self.eps)
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dtype)

    def add_forward(self, x: torch.Tensor, residual: torch.Tensor):
        """residual += x; return norm(residual), residual (HF does the add in
        the activation dtype)."""
        if USE_FUSED:
            return fused.rmsnorm(x, self.weight, self.eps, residual)
        residual = residual + x
        return self.forward(residual), residual


class RotaryEmbedding(nn.Module):
    """Neox-style RoPE with a precomputed cos/sin table indexed by position."""

    def __init__(self, head_dim: int, max_pos: int, theta: float, dtype: torch.dtype):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
        t = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin", emb.sin().to(dtype), persistent=False)

    @staticmethod
    def _rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
        cos = self.cos[positions].unsqueeze(1)  # [T, 1, D]
        sin = self.sin[positions].unsqueeze(1)
        q = q * cos + self._rotate_half(q) * sin
        k = k * cos + self._rotate_half(k) * sin
        return q, k


class MergedMLP(nn.Module):
    """SwiGLU with gate and up projections fused into one GEMM."""

    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_up = nn.Linear(hidden, 2 * inter, bias=False)
        self.down = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        if USE_FUSED:
            return self.down(fused.silu_mul(self.gate_up(x)))
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)
