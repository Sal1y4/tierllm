"""Radix cache + host tier on a tiny real KV pool (no model)."""

import random

import pytest
import torch

from tierllm.kv.pool import HostKVPool, PageAllocator
from tierllm.kv.radix import RadixCache
from tierllm.kv.transfer import TransferEngine

P, L, H, D = 16, 2, 2, 128


def make_cache(gpu_pages=32, host_pages=32, policy="write_back"):
    k = torch.zeros(L, gpu_pages * P, H, D, dtype=torch.bfloat16, device="cuda")
    v = torch.zeros_like(k)
    gpu = PageAllocator(gpu_pages, reserved=1)
    host = HostKVPool(host_pages, L, P, H, D, torch.bfloat16) if host_pages else None
    tr = TransferEngine(k, v, host) if host else None
    return RadixCache(P, gpu, host, tr, policy), k, v


def fill_pages(k, v, pages, tag):
    """Write a recognisable pattern into pages: value = tag + page index."""
    for i, p in enumerate(pages):
        k[:, p * P:(p + 1) * P] = tag + i
        v[:, p * P:(p + 1) * P] = -(tag + i)


def read_tags(k, pages):
    return [int(k[0, p * P, 0, 0].item()) for p in pages]


def insert_seq(cache, k, v, tokens, tag):
    m = cache.match_prefix(tokens)
    n_pages = len(tokens) // P
    have = len(m.device_pages)
    new = cache.alloc_device(n_pages - have)
    assert new is not None
    fill_pages(k, v, new, tag + have)
    pages = m.device_pages + new
    tree = cache.insert(tokens, pages)
    cache.gpu.free([a for a, b in zip(pages, tree) if a != b])
    cache.dec_lock(m.last_node)
    return tree


def test_evict_to_host_and_load_back_exact():
    cache, k, v = make_cache(gpu_pages=9, host_pages=32)
    a = list(range(4 * P))
    insert_seq(cache, k, v, a, tag=100)  # pages tagged 100..103
    b = [t + 10_000 for t in range(8 * P)]
    insert_seq(cache, k, v, b, tag=200)  # needs room: evicts `a` to host
    cache.wait_transfers()
    assert cache.stats.backed_up_pages >= 4
    # GPU is full of `b`: the first lookup finds `a` on the host but has no
    # room to load it; making room starts write-backs of `b`.
    m = cache.match_prefix(a)
    assert m.num_tokens == 0 and m.host_tokens_skipped == len(a)
    cache.dec_lock(m.last_node)
    cache.wait_transfers()
    m = cache.match_prefix(a)
    assert m.num_tokens == len(a) and m.loaded_tokens == len(a)
    torch.cuda.current_stream().wait_event(m.load_op.event)
    assert read_tags(k, m.device_pages) == [100, 101, 102, 103]
    cache.dec_lock(m.last_node)
    cache.check_invariants()


def test_pending_writeback_alloc_waits_instead_of_failing():
    """#50790 shape: the pages admission counts on are still being copied to
    a full host tier, so eviction cannot free them *now*. Allocation must
    wait for the copy and retry, not report out-of-memory."""
    cache, k, v = make_cache(gpu_pages=7, host_pages=2)  # 6 usable GPU pages
    a = list(range(2 * P))
    insert_seq(cache, k, v, a, tag=1)
    ab = a + [t + 500 for t in range(2 * P)]
    insert_seq(cache, k, v, ab, tag=1)  # child node (2 pages) under `a`
    child = cache.root.children[tuple(a[:P])].children[tuple(ab[2 * P:3 * P])]
    # Start writing the child back into the 2-page host tier.
    assert cache.evict(2) == 2
    assert child.op is not None and child.evict_after and cache.host.allocator.num_free == 0
    # Admission view: all 4 cached pages are reclaimable, 2 are free.
    assert cache.reclaimable_pages() == 4 and cache.gpu.num_free == 2
    # Right now nothing more can be freed (child busy, parent not a leaf yet).
    assert cache.evict(2) == 0 and cache.gpu.num_free == 2
    # The allocation admission promised: waits for the copy, then evicts the
    # parent (making host room by dropping the child's host copy), succeeds.
    pages = cache.alloc_device(4)
    assert pages is not None and len(pages) == 4
    assert cache.transfer.stats["blocking_waits"] >= 1
    cache.gpu.free(pages)
    cache.wait_transfers()
    cache.check_invariants()


def test_host_only_nodes_are_never_pinned():
    """Why our tree has no 'stuck' pages in practice: a node loses its GPU
    copy only after its write-back completed, so host-only nodes never have a
    copy in flight and a device leaf can always be dropped if the host is
    full. (sglang #50790 crashed exactly when such a drop was refused.)"""
    rng = random.Random(1)
    cache, k, v = make_cache(gpu_pages=24, host_pages=6)
    seqs = []
    for step in range(200):
        base = rng.choice(seqs) if seqs and rng.random() < 0.6 else []
        tokens = base[: rng.randrange(0, len(base) // P + 1) * P] + \
            [rng.randrange(100_000) for _ in range(rng.randrange(1, 4) * P)]
        insert_seq(cache, k, v, tokens, tag=step)
        seqs.append(tokens)
        for x in cache._all_nodes():
            if x is not cache.root and x.device is None:
                assert x.op is None and x.lock_ref == 0
        assert cache.stuck_pages == 0
    cache.wait_transfers()
    cache.check_invariants()


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("policy", ["write_back", "write_through"])
def test_random_ops_keep_invariants(policy, seed):
    rng = random.Random(seed)
    cache, k, v = make_cache(gpu_pages=40, host_pages=24, policy=policy)
    seqs = []
    for step in range(300):
        if seqs and rng.random() < 0.5:
            base = rng.choice(seqs)
            cut = rng.randrange(1, len(base) // P + 1) * P
            tokens = base[:cut] + [rng.randrange(100_000) for _ in range(rng.randrange(0, 4) * P)]
        else:
            tokens = [rng.randrange(100_000) for _ in range(rng.randrange(1, 6) * P)]
        m = cache.match_prefix(tokens)
        if m.load_op is not None:
            torch.cuda.current_stream().wait_event(m.load_op.event)
        n_pages = len(tokens) // P
        new = cache.alloc_device(n_pages - len(m.device_pages))
        if new is None:
            cache.dec_lock(m.last_node)
            continue
        pages = m.device_pages + new
        tree = cache.insert(tokens, pages)
        cache.gpu.free([a for a, b in zip(pages, tree) if a != b])
        cache.dec_lock(m.last_node)
        seqs.append(tokens)
        if step % 7 == 0:
            cache.poll_transfers()
        used_gpu, used_host = cache.check_invariants()
        assert len(used_gpu) + cache.gpu.num_free == cache.gpu.capacity
        assert len(used_host) + cache.host.allocator.num_free == cache.host.num_pages
    cache.wait_transfers()
    cache.check_invariants()
