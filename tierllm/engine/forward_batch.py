"""What one forward pass needs to know about the batch.

Tokens of all requests are flattened into one dimension ``T``. ``cu_q``
splits them per request; ``kv_lens`` is each request's context length after
this step (cached prefix + new tokens). ``out_slots`` says where each new
token's K/V goes in the paged cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class ForwardBatch:
    is_decode: bool
    input_ids: torch.Tensor  # [T] int64
    positions: torch.Tensor  # [T] int64
    out_slots: torch.Tensor  # [T] int64
    page_table: torch.Tensor  # [B, max_pages] int32
    cu_q: torch.Tensor  # [B+1] int32
    kv_lens: torch.Tensor  # [B] int32
    max_q_len: int
    # Token indices whose logits are needed (last token of each request that
    # finishes its prompt or decodes this step). None = all tokens.
    logits_idx: Optional[torch.Tensor] = None
