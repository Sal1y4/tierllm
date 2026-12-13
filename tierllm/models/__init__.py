"""Model registry: HF ``architectures[0]`` -> model class. A new dense
decoder only needs a module that builds its layers on the shared building
blocks (``tierllm.layers``) and a ``load_hf_weights``."""

from __future__ import annotations

import glob
import os

import torch
from safetensors import safe_open

from tierllm.config import ModelConfig
from tierllm.models.qwen3 import Qwen3ForCausalLM

MODEL_REGISTRY = {
    "Qwen3ForCausalLM": Qwen3ForCausalLM,
}


def load_model(path: str, cfg: ModelConfig, max_pos: int, dtype: torch.dtype, device="cuda"):
    cls = MODEL_REGISTRY.get(cfg.architecture)
    if cls is None:
        raise NotImplementedError(f"architecture {cfg.architecture} not supported")
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            model = cls(cfg, max_pos, dtype)
    finally:
        torch.set_default_dtype(prev)
    tensors = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(f, framework="pt", device=device) as sf:
            for k in sf.keys():
                tensors[k] = sf.get_tensor(k)
    with torch.no_grad():
        model.load_hf_weights(tensors)
    del tensors
    model.eval().requires_grad_(False)
    return model
