"""Continuous batching with chunked prefill, a radix prefix cache and a
tiered (GPU + pinned host) KV store.

One ``step()`` runs one forward pass:
* If any request has prompt tokens left (a chunked request in progress, or
  waiting requests that fit), run a prefill ("extend") batch of up to
  ``chunk_size`` tokens. Prefill goes first because it unblocks new requests
  (lower TTFT); the chunk limit bounds how long decodes stall.
* Otherwise run one decode step for every running request.

Memory admission (the #50790 rule): a request is admitted only if
``free pages + reclaimable cached pages - decode reservation`` covers its new
pages. Reclaimable excludes locked pages *and* pages the cache found stuck
behind in-flight copies. Allocation itself (``cache.alloc_device``) evicts,
and if that is not enough while copies are in flight it waits for them and
retries. If a decode step still cannot get a page, the newest running request
is retracted (its KV goes into the prefix cache, it rejoins the queue), so the
engine never crashes on KV exhaustion.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque

from tierllm.config import EngineConfig
from tierllm.engine.request import Request, State
from tierllm.kv.radix import RadixCache
from tierllm.kv.transfer import TransferEngine

log = logging.getLogger("tierllm")


class Scheduler:
    def __init__(self, cfg: EngineConfig, cache: RadixCache, eos_ids: list[int]):
        self.cfg = cfg
        self.cache = cache
        self.P = cfg.page_size
        self.eos = set(eos_ids)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []  # DECODE
        self.chunked: Request | None = None  # PREFILL, carried over to the next step
        self.new_token_ratio = cfg.new_token_ratio
        self._ratio_decay = (cfg.new_token_ratio - cfg.min_new_token_ratio) / cfg.new_token_ratio_decay_steps
        self.stats = {"prefill_steps": 0, "decode_steps": 0, "retractions": 0, "prefill_tokens": 0,
                      "decode_tokens": 0, "admission_blocked": 0, "host_load_waits": 0,
                      "admitted_tokens": 0, "admitted_cached_tokens": 0,
                      "prefill_time": 0.0, "decode_time": 0.0}

    # ------------------------------------------------------------ helpers
    def _pages_for(self, n_tokens: int) -> int:
        return math.ceil(n_tokens / self.P)

    def _decode_reserve(self, r: Request) -> int:
        left = r.sampling.max_new_tokens - len(r.output_ids)
        left = min(left, self.cfg.max_model_len - len(r.fill_ids))
        return self._pages_for(max(0, left) * self.new_token_ratio)

    def _available_pages(self) -> int:
        return (self.cache.gpu.num_free + self.cache.reclaimable_pages()
                - sum(self._decode_reserve(r) for r in self.running))

    def _match(self, r: Request):
        if r.matched:
            return
        fill = r.fill_ids
        # Keep at least one token to compute so the last position yields logits.
        m = self.cache.match_prefix(fill, max_tokens=len(fill) - 1)
        r.last_node = m.last_node
        r.pages = list(m.device_pages)
        r.num_computed = r.num_cached = m.num_tokens
        r.load_op = m.load_op
        r.host_skipped = m.host_tokens_skipped
        r.matched = True
        r.host_loaded_tokens += m.loaded_tokens
        if r.num_retractions == 0:
            r.cached_tokens_total = m.num_tokens

    def _unmatch(self, r: Request):
        """Undo _match for a request we decided not to admit yet."""
        self.cache.dec_lock(r.last_node)
        r.last_node, r.pages, r.num_computed, r.num_cached, r.load_op = None, [], 0, 0, None
        r.matched = False

    def add(self, r: Request):
        self.waiting.append(r)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running or self.chunked)

    # ------------------------------------------------------------ prefetch
    def prefetch(self, depth: int = 4):
        """Look up (and start host->GPU loads for) the next few waiting
        requests ahead of admission, so the copies overlap current compute."""
        if not self.cfg.enable_prefetch or self.cache.host is None:
            return
        for r in list(self.waiting)[:depth]:
            if not r.matched:
                # Only when the load fits in *free* pages. Letting prefetch evict
                # (tried: free+reclaimable) cut the hit rate from 55% to 27% in the
                # multi-turn bench: loads for queued requests evicted the
                # histories of sessions that were about to return.
                if self.cache.gpu.num_free < 2 * self._pages_for(len(r.fill_ids)):
                    break
                self._match(r)

    # ------------------------------------------------------------ scheduling
    def schedule_prefill(self):
        budget = self.cfg.chunk_size
        batch, chunks = [], []
        avail = self._available_pages()
        reqs = ([self.chunked] if self.chunked else [])
        cand = deque(self.waiting)
        while budget > 0:
            if reqs:
                r = reqs.pop()
                new = False
            elif cand and len(self.running) + len(batch) < self.cfg.max_running and self.chunked is None:
                r = cand[0]
                new = True
            else:
                break
            if new:
                self._match(r)
                if r.host_skipped and (self.cache.transfer.inflight or batch or self.running):
                    # Its prefix is on the host but there was no GPU room to load it.
                    # Recomputing would need the same pages, so wait: copies in flight
                    # or running requests will free them. Only an idle engine (no
                    # other way to get pages) falls back to recomputing.
                    self._unmatch(r)
                    self.stats["admission_blocked"] += 1
                    self.stats["host_load_waits"] += 1
                    break
            remaining = len(r.fill_ids) - r.num_computed
            n = min(remaining, budget)
            need = self._pages_for(r.num_computed + n) - len(r.pages)
            if new:
                total = need + (self._decode_reserve(r) if n == remaining else 0)
                if total > avail and (batch or self.running):
                    self._unmatch(r)
                    self.stats["admission_blocked"] += 1
                    break
            pages = self.cache.alloc_device(need) if need > 0 else []
            if pages is None:
                if new:
                    self._unmatch(r)
                    self.stats["admission_blocked"] += 1
                break
            r.pages += pages
            avail -= need + (self._decode_reserve(r) if new and n == remaining else 0)
            if new:
                cand.popleft()
                self.waiting.popleft()
                r.state = State.PREFILL
                self.stats["admitted_tokens"] += len(r.fill_ids)
                self.stats["admitted_cached_tokens"] += r.num_cached
            batch.append(r)
            chunks.append(n)
            budget -= n
            self.chunked = r if n < remaining else None
            if self.chunked is not None:
                break
        return batch, chunks

    def ensure_decode_pages(self) -> list[Request]:
        """Every running request needs a slot for its next token; get pages,
        retracting the newest requests when the pool is exhausted."""
        self.running.sort(key=lambda r: r.arrival)
        i = 0
        while i < len(self.running):
            r = self.running[i]
            if r.num_computed // self.P >= len(r.pages):
                p = self.cache.alloc_device(1)
                if p is None:
                    victim = self.running.pop()
                    self.retract(victim)
                    continue  # retry the same request (or stop if it was the victim)
                r.pages += p
            i += 1
        return list(self.running)

    def on_decode_step(self):
        self.new_token_ratio = max(self.cfg.min_new_token_ratio, self.new_token_ratio - self._ratio_decay)

    def retract(self, r: Request):
        self.new_token_ratio = self.cfg.new_token_ratio
        log.warning("retracting request %s (KV pool exhausted)", r.rid)
        self.stats["retractions"] += 1
        r.num_retractions += 1
        self._release(r)
        r.state = State.WAITING
        self.waiting.appendleft(r)

    # ------------------------------------------------------------ completion
    def _release(self, r: Request):
        """Put the request's computed full pages into the prefix cache, free
        the rest, unlock its prefix."""
        P = self.P
        n_full = r.num_computed // P
        if self.cache.enabled and n_full > 0:
            tree_pages = self.cache.insert(r.fill_ids[: n_full * P], r.pages[:n_full])
            dup = [a for a, b in zip(r.pages[:n_full], tree_pages) if a != b]
            self.cache.gpu.free(dup)
            self.cache.gpu.free(r.pages[n_full:])
        else:
            self.cache.gpu.free(r.pages[r.num_cached // P:])
        self.cache.dec_lock(r.last_node)
        r.pages, r.num_computed, r.num_cached, r.last_node, r.load_op = [], 0, 0, None, None
        r.matched = False

    def cache_prompt(self, r: Request):
        """After a request's prompt is computed, share its full pages through
        the cache so concurrent requests with the same prefix reuse them."""
        if not self.cache.enabled:
            return
        P = self.P
        n_full = r.num_computed // P
        if n_full * P <= r.num_cached:
            return
        tokens = r.fill_ids[: n_full * P]
        tree_pages = self.cache.insert(tokens, r.pages[:n_full])
        dup = [a for a, b in zip(r.pages[:n_full], tree_pages) if a != b]
        self.cache.gpu.free(dup)
        r.pages[:n_full] = tree_pages
        m = self.cache.match_prefix(tokens)  # locks the new path
        assert m.load_op is None and m.num_tokens == n_full * P
        self.cache.stats.query_tokens -= len(tokens)
        self.cache.stats.device_hit_tokens -= m.num_tokens
        self.cache.dec_lock(r.last_node)
        r.last_node = m.last_node
        r.num_cached = n_full * P

    def check_finish(self, r: Request, tok: int) -> bool:
        s = r.sampling
        if len(r.output_ids) >= s.max_new_tokens:
            r.finish_reason = "length"
        elif not s.ignore_eos and (tok in self.eos or tok in s.stop_token_ids):
            r.finish_reason = "stop"
        elif len(r.fill_ids) >= self.cfg.max_model_len:
            r.finish_reason = "length"
        else:
            return False
        return True

    def finish(self, r: Request):
        r.state = State.FINISHED
        r.finish_time = time.perf_counter()
        self._release(r)
