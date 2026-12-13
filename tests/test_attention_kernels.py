import random

import pytest
import torch

from tierllm.kernels.attention import (
    DecodeWorkspace,
    decode_attention,
    extend_attention,
    reference_attention,
)

PAGE = 16
HQ, HKV, D = 16, 8, 128


def _make_batch(q_lens, prefix_lens, num_pages=512, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    k_cache = torch.randn(num_pages * PAGE, HKV, D, device=dev, dtype=torch.bfloat16, generator=g)
    v_cache = torch.randn(num_pages * PAGE, HKV, D, device=dev, dtype=torch.bfloat16, generator=g)
    kv_lens = [p + q for p, q in zip(prefix_lens, q_lens)]
    max_pages = max((L + PAGE - 1) // PAGE for L in kv_lens)
    free = list(range(1, num_pages))
    random.Random(seed).shuffle(free)  # non-contiguous pages
    table = torch.zeros(len(q_lens), max_pages, dtype=torch.int32, device=dev)
    for b, L in enumerate(kv_lens):
        n = (L + PAGE - 1) // PAGE
        table[b, :n] = torch.tensor([free.pop() for _ in range(n)], dtype=torch.int32)
    cu = [0]
    for ql in q_lens:
        cu.append(cu[-1] + ql)
    cu_q = torch.tensor(cu, dtype=torch.int32, device=dev)
    q = torch.randn(cu[-1], HQ, D, device=dev, dtype=torch.bfloat16, generator=g)
    return q, k_cache, v_cache, table, cu_q, torch.tensor(kv_lens, dtype=torch.int32, device=dev)


@pytest.mark.parametrize(
    "q_lens,prefix_lens",
    [
        ([7], [0]),
        ([128], [0]),
        ([300, 1, 33], [0, 77, 500]),
        ([1, 1, 1, 1], [5, 100, 1000, 16]),
        ([64, 200], [64, 1]),
    ],
)
def test_extend_matches_reference(q_lens, prefix_lens):
    q, kc, vc, table, cu_q, kv_lens = _make_batch(q_lens, prefix_lens)
    ref = reference_attention(q, kc, vc, table, cu_q, kv_lens, PAGE)
    out = extend_attention(q, kc, vc, table, cu_q, kv_lens, max(q_lens), PAGE)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("prefix_lens", [[0, 5, 63, 64, 65, 1000], [3000], [1] * 40])
def test_decode_matches_reference(prefix_lens, splits):
    q_lens = [1] * len(prefix_lens)
    q, kc, vc, table, cu_q, kv_lens = _make_batch(q_lens, prefix_lens, num_pages=4096)
    ref = reference_attention(q, kc, vc, table, cu_q, kv_lens, PAGE)
    ws = DecodeWorkspace(64, HQ, D, splits, "cuda")
    out = decode_attention(q, kc, vc, table, kv_lens, PAGE, ws)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
