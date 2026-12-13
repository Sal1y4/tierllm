"""Engine and model configuration."""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field

import torch


def resolve_model_path(model: str) -> str:
    """Accept a local directory or a HF repo id already in the local cache."""
    if os.path.isdir(model):
        return model
    cache = os.path.expanduser(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"))
    snaps = sorted(glob.glob(os.path.join(cache, "models--" + model.replace("/", "--"), "snapshots", "*")))
    if not snaps:
        raise FileNotFoundError(f"model {model} not found locally (looked in {cache})")
    return snaps[-1]


@dataclass
class ModelConfig:
    architecture: str
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    max_position_embeddings: int
    eos_token_ids: list[int]

    @classmethod
    def from_pretrained(cls, path: str) -> "ModelConfig":
        with open(os.path.join(path, "config.json")) as f:
            c = json.load(f)
        eos = c.get("eos_token_id")
        eos_ids = eos if isinstance(eos, list) else [eos]
        gen = os.path.join(path, "generation_config.json")
        if os.path.exists(gen):
            with open(gen) as f:
                g = json.load(f).get("eos_token_id")
            if g is not None:
                eos_ids = sorted(set(eos_ids) | set(g if isinstance(g, list) else [g]))
        return cls(
            architecture=c["architectures"][0],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_layers=c["num_hidden_layers"],
            num_heads=c["num_attention_heads"],
            num_kv_heads=c["num_key_value_heads"],
            head_dim=c.get("head_dim", c["hidden_size"] // c["num_attention_heads"]),
            vocab_size=c["vocab_size"],
            rms_norm_eps=c["rms_norm_eps"],
            rope_theta=c.get("rope_theta", 10000.0),
            tie_word_embeddings=c.get("tie_word_embeddings", False),
            max_position_embeddings=c.get("max_position_embeddings", 32768),
            eos_token_ids=[e for e in eos_ids if e is not None],
        )

    def kv_bytes_per_token(self, dtype=torch.bfloat16) -> int:
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * torch.finfo(dtype).bits // 8


@dataclass
class EngineConfig:
    model: str = "Qwen/Qwen3-0.6B"
    page_size: int = 16
    max_model_len: int = 8192
    max_running: int = 128
    # Prefill tokens per scheduler step (chunked prefill budget).
    chunk_size: int = 2048
    # Fraction of *total* GPU memory the engine may use (weights + KV + graphs).
    gpu_memory_utilization: float = 0.80
    # Override the KV page count (otherwise sized from memory).
    num_gpu_pages: int | None = None
    # ---- tiering ----
    enable_radix_cache: bool = True
    # Host (pinned CPU) KV pages; 0 disables the CPU tier.
    num_host_pages: int = 0
    # "write_back": copy to host when evicted from GPU (async).
    # "write_through": copy every newly cached page to host right away.
    tier_policy: str = "write_back"
    # Start H2D loads for queued requests before they are scheduled.
    enable_prefetch: bool = True
    # ---- decode ----
    enable_cuda_graph: bool = True
    enable_overlap: bool = True  # overlap CPU scheduling with the GPU decode step
    fused_kernels: bool = True  # Triton RMSNorm/QK-norm+RoPE/SiLU*mul
    cuda_graph_max_bs: int = 128
    decode_splits: int = 4
    # Fraction of the remaining max_new_tokens reserved per running request at
    # admission. Adaptive (as in sglang): starts at init, decays each decode
    # step toward min, jumps back to init after a retraction.
    new_token_ratio: float = 0.7
    min_new_token_ratio: float = 0.1
    new_token_ratio_decay_steps: int = 600
    seed: int = 0
    dtype: torch.dtype = torch.bfloat16
    extra: dict = field(default_factory=dict)
