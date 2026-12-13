"""Qwen3 dense decoder (Qwen3-0.6B / 1.7B / 4B / 8B ...), bf16."""

from __future__ import annotations

import torch
import torch.nn as nn

from tierllm.config import ModelConfig
from tierllm.engine.forward_batch import ForwardBatch
from tierllm.kernels import fused
from tierllm.layers import basic
from tierllm.layers.attention import PagedAttention
from tierllm.layers.basic import MergedMLP, RMSNorm, RotaryEmbedding


class Qwen3Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_id: int, rope: RotaryEmbedding):
        super().__init__()
        self.h, self.hkv, self.d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_size = self.h * self.d
        self.kv_size = self.hkv * self.d
        self.qkv = nn.Linear(cfg.hidden_size, self.q_size + 2 * self.kv_size, bias=False)
        self.o_proj = nn.Linear(self.q_size, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.d, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.d, cfg.rms_norm_eps)
        self.rope = rope
        self.attn = PagedAttention(layer_id, self.h, self.hkv, self.d)

    def forward(self, x: torch.Tensor, batch: ForwardBatch) -> torch.Tensor:
        T = x.shape[0]
        if basic.USE_FUSED:
            q, k, v = fused.qk_norm_rope(self.qkv(x), self.q_norm.weight, self.k_norm.weight, self.rope.cos,
                                         self.rope.sin, batch.positions, self.h, self.hkv, self.d,
                                         self.q_norm.eps)
            return self.o_proj(self.attn(q, k, v, batch).reshape(T, self.q_size))
        q, k, v = self.qkv(x).split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = self.q_norm(q.view(T, self.h, self.d))
        k = self.k_norm(k.view(T, self.hkv, self.d))
        v = v.view(T, self.hkv, self.d)
        q, k = self.rope(batch.positions, q, k)
        o = self.attn(q, k, v, batch)
        return self.o_proj(o.reshape(T, self.q_size))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_id: int, rope: RotaryEmbedding):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Qwen3Attention(cfg, layer_id, rope)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MergedMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x, residual, batch):
        if residual is None:
            residual = x
            h = self.input_layernorm(x)
        else:
            h, residual = self.input_layernorm.add_forward(x, residual)
        h = self.self_attn(h, batch)
        h, residual = self.post_attention_layernorm.add_forward(h, residual)
        return self.mlp(h), residual


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig, max_pos: int, dtype: torch.dtype):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        rope = RotaryEmbedding(cfg.head_dim, max_pos, cfg.rope_theta, dtype)
        self.rope = rope
        self.layers = nn.ModuleList(Qwen3DecoderLayer(cfg, i, rope) for i in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if cfg.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def attention_layers(self):
        return [layer.self_attn.attn for layer in self.layers]

    def forward(self, batch: ForwardBatch) -> torch.Tensor:
        """Returns float32 logits for ``batch.logits_idx`` tokens."""
        x = self.embed(batch.input_ids)
        residual = None
        for layer in self.layers:
            x, residual = layer(x, residual, batch)
        x, _ = self.norm.add_forward(x, residual)
        if batch.logits_idx is not None:
            x = x[batch.logits_idx]
        w = self.embed.weight if self.lm_head is None else self.lm_head.weight
        return torch.nn.functional.linear(x, w).float()

    # ---- weights ----
    def load_hf_weights(self, tensors: dict[str, torch.Tensor]):
        cfg = self.cfg
        q, kv = cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim
        inter = cfg.intermediate_size
        loaded = set()

        def put(dst: torch.Tensor, src: torch.Tensor, name: str):
            assert dst.shape == src.shape, (name, dst.shape, src.shape)
            dst.copy_(src)
            loaded.add(name)

        for name, w in tensors.items():
            if name == "model.embed_tokens.weight":
                put(self.embed.weight.data, w, name)
            elif name == "model.norm.weight":
                put(self.norm.weight.data, w, name)
            elif name == "lm_head.weight":
                if self.lm_head is not None:
                    put(self.lm_head.weight.data, w, name)
                else:
                    loaded.add(name)
            elif name.startswith("model.layers."):
                parts = name.split(".")
                i, rest = int(parts[2]), ".".join(parts[3:])
                layer = self.layers[i]
                a = layer.self_attn
                table = {
                    "self_attn.q_proj.weight": lambda: a.qkv.weight.data[:q],
                    "self_attn.k_proj.weight": lambda: a.qkv.weight.data[q : q + kv],
                    "self_attn.v_proj.weight": lambda: a.qkv.weight.data[q + kv :],
                    "self_attn.o_proj.weight": lambda: a.o_proj.weight.data,
                    "self_attn.q_norm.weight": lambda: a.q_norm.weight.data,
                    "self_attn.k_norm.weight": lambda: a.k_norm.weight.data,
                    "input_layernorm.weight": lambda: layer.input_layernorm.weight.data,
                    "post_attention_layernorm.weight": lambda: layer.post_attention_layernorm.weight.data,
                    "mlp.gate_proj.weight": lambda: layer.mlp.gate_up.weight.data[:inter],
                    "mlp.up_proj.weight": lambda: layer.mlp.gate_up.weight.data[inter:],
                    "mlp.down_proj.weight": lambda: layer.mlp.down.weight.data,
                }
                if rest not in table:
                    raise KeyError(f"unexpected weight {name}")
                put(table[rest](), w, name)
            else:
                raise KeyError(f"unexpected weight {name}")
        expected = 2 + cfg.num_layers * 11 + (0 if cfg.tie_word_embeddings else 1)
        assert len(loaded - {"lm_head.weight"} if cfg.tie_word_embeddings else loaded) == expected, (
            f"loaded {len(loaded)} tensors, expected {expected}"
        )
