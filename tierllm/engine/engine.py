"""Offline engine: ``LLMEngine.generate(prompts)`` or ``add_request`` +
``step()`` from a serving loop."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import torch

from tierllm.config import EngineConfig
from tierllm.engine.model_runner import ModelRunner
from tierllm.engine.request import Request, SamplingParams, State
from tierllm.engine.sampler import Sampler
from tierllm.engine.scheduler import Scheduler
from tierllm.kv.pool import HostKVPool, PageAllocator
from tierllm.kv.radix import RadixCache
from tierllm.kv.transfer import TransferEngine

log = logging.getLogger("tierllm")


@dataclass
class _Pending:
    reqs: list  # batch rows, in order
    row: dict  # rid -> row
    sampled: torch.Tensor  # [B] on GPU, feeds the next step
    host: torch.Tensor  # pinned copy, read when resolving
    event: torch.cuda.Event


class LLMEngine:
    def __init__(self, cfg: EngineConfig | None = None, **kw):
        cfg = cfg or EngineConfig(**kw)
        self.cfg = cfg
        self.runner = ModelRunner(cfg)
        m = self.runner.mcfg
        gpu = PageAllocator(self.runner.num_pages, reserved=1)
        host = transfer = None
        if cfg.num_host_pages > 0:
            host = HostKVPool(cfg.num_host_pages, m.num_layers, cfg.page_size, m.num_kv_heads, m.head_dim, cfg.dtype)
            transfer = TransferEngine(self.runner.kv.k, self.runner.kv.v, host)
        self.cache = RadixCache(cfg.page_size, gpu, host, transfer, cfg.tier_policy, enabled=cfg.enable_radix_cache)
        self.scheduler = Scheduler(cfg, self.cache, m.eos_token_ids)
        self.sampler = Sampler(cfg.seed)
        self._tokenizer = None
        self._pending: _Pending | None = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.runner.path)
        return self._tokenizer

    def add_request(self, prompt_ids: list[int], sampling: SamplingParams | None = None, **kw) -> Request:
        r = Request(prompt_ids, sampling or SamplingParams(), **kw)
        if len(r.prompt_ids) + 1 > self.cfg.max_model_len:
            raise ValueError(f"prompt of {len(r.prompt_ids)} tokens exceeds max_model_len")
        self.scheduler.add(r)
        return r

    def step(self) -> list[Request]:
        """One forward pass. Returns requests that finished in this step."""
        sch = self.scheduler
        t0 = time.perf_counter()
        self.cache.poll_transfers()
        finished = []
        batch, chunks = sch.schedule_prefill()
        if batch:
            for r in batch:
                if r.load_op is not None:
                    TransferEngine.make_compute_wait(r.load_op)
                    r.load_op = None
            logits = self.runner.forward_extend(batch, chunks)
            sch.stats["prefill_steps"] += 1
            sch.stats["prefill_tokens"] += sum(chunks)
            done = []
            for i, (r, n) in enumerate(zip(batch, chunks)):
                r.num_computed += n
                if r.num_computed == len(r.fill_ids):
                    done.append((i, r))
            if done:
                idx = torch.tensor([i for i, _ in done], device=logits.device)
                toks = self.sampler(logits[idx], [r.sampling for _, r in done])
                now = time.perf_counter()
                for (_, r), t in zip(done, toks):
                    r.append_token(t)
                    r.token_times.append(now)
                    if r.first_token_time is None:
                        r.first_token_time = now
                    sch.cache_prompt(r)
                    if sch.check_finish(r, t):
                        sch.finish(r)
                        finished.append(r)
                    else:
                        r.state = State.DECODE
                        sch.running.append(r)
            sch.stats["prefill_time"] += time.perf_counter() - t0
            # A decode launched by the previous (overlapped) step is done by now
            # (same stream, before this prefill): apply its tokens.
            finished += self._resolve_pending()
        elif sch.running and self.cfg.enable_overlap:
            finished += self._decode_overlapped()
            sch.stats["decode_time"] += time.perf_counter() - t0
        elif sch.running:
            reqs = sch.ensure_decode_pages()
            if reqs:
                logits = self.runner.forward_decode(reqs)
                toks = self.sampler(logits, [r.sampling for r in reqs])
                now = time.perf_counter()
                sch.stats["decode_steps"] += 1
                sch.on_decode_step()
                sch.stats["decode_tokens"] += len(reqs)
                still = []
                for r, t in zip(reqs, toks):
                    r.num_computed += 1
                    r.append_token(t)
                    r.token_times.append(now)
                    if sch.check_finish(r, t):
                        sch.finish(r)
                        finished.append(r)
                    else:
                        still.append(r)
                sch.running = still
                sch.stats["decode_time"] += time.perf_counter() - t0
        elif self._pending is not None:
            finished += self._resolve_pending()
        elif sch.waiting and not self.cache.transfer:
            raise RuntimeError("request cannot be scheduled: KV pool too small for its prompt")
        elif sch.waiting:
            # Nothing runnable this step: let in-flight copies finish.
            for op in self.cache.transfer.wait_oldest():
                self.cache.on_transfer_done(op)
        sch.prefetch()
        return finished

    # ------------------------------------------------------------ overlap
    # Overlap scheduling: the CPU work of step N (applying its sampled tokens,
    # finish checks, freeing KV, scheduling) runs while the GPU executes step
    # N+1. Step N+1's input tokens are step N's sampled tokens, taken straight
    # from GPU memory, so launching it does not need them on the CPU. Cost: a
    # request that finishes at step N has already been launched in step N+1;
    # that one extra token is computed and thrown away.

    def has_work(self) -> bool:
        return self.scheduler.has_work() or self._pending is not None

    def _decode_overlapped(self) -> list[Request]:
        sch, cache, p = self.scheduler, self.cache, self._pending
        reqs = list(sch.running)
        need = sum(1 for r in reqs if r.num_computed // cache.P >= len(r.pages))
        if p is not None and cache.gpu.num_free + cache.reclaimable_pages() < need:
            # Might have to retract a request whose token is still in flight:
            # settle the pending step first and fall back to the plain path.
            done = self._resolve_pending()
            reqs = list(sch.running)
        else:
            done = []
        reqs = sch.ensure_decode_pages()
        if not reqs:
            return done + self._resolve_pending()
        dev = "cuda"
        # Input tokens: rows that were in the pending step take its sampled
        # token on the GPU; rows that joined since (fresh from prefill) have
        # their token on the CPU.
        cpu_ids = torch.zeros(len(reqs), dtype=torch.long)
        src, dst = [], []
        prow = p.row if p is not None else {}
        for i, r in enumerate(reqs):
            j = prow.get(r.rid)
            if j is None:
                cpu_ids[i] = r.tokens[r.num_computed]
            else:
                src.append(j)
                dst.append(i)
        ids = cpu_ids.pin_memory().to(dev, non_blocking=True)
        if src:
            d = torch.tensor(dst).pin_memory().to(dev, non_blocking=True)
            s = torch.tensor(src).pin_memory().to(dev, non_blocking=True)
            ids[d] = p.sampled[s]
        logits = self.runner.forward_decode(reqs, input_ids=ids)
        sampled = self.sampler.sample_gpu(logits, [r.sampling for r in reqs])
        host = torch.empty(len(reqs), dtype=torch.long, pin_memory=True)
        host.copy_(sampled, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        for r in reqs:
            r.num_computed += 1  # optimistic: this step feeds one token per request
        sch.stats["decode_steps"] += 1
        sch.stats["decode_tokens"] += len(reqs)
        sch.on_decode_step()
        new = _Pending(reqs, {r.rid: i for i, r in enumerate(reqs)}, sampled, host, ev)
        done += self._resolve_pending()  # step N, while step N+1 runs on the GPU
        self._pending = new
        return done

    def _resolve_pending(self) -> list[Request]:
        p, self._pending = self._pending, None
        if p is None:
            return []
        sch = self.scheduler
        p.event.synchronize()
        toks = p.host.tolist()
        now = time.perf_counter()
        finished = []
        for r, t in zip(p.reqs, toks):
            if r.state != State.DECODE:  # finished (or retracted) earlier: wasted slot
                continue
            r.append_token(t)
            r.token_times.append(now)
            if sch.check_finish(r, t):
                sch.finish(r)
                finished.append(r)
        if finished:
            gone = {r.rid for r in finished}
            sch.running = [r for r in sch.running if r.rid not in gone]
        return finished

    def generate(self, prompts, sampling: SamplingParams | list[SamplingParams] | None = None,
                 progress: bool = False):
        """prompts: list of token-id lists or strings. Returns finished
        Requests in input order."""
        if sampling is None or isinstance(sampling, SamplingParams):
            sampling = [sampling or SamplingParams()] * len(prompts)
        reqs = []
        for p, s in zip(prompts, sampling):
            ids = self.tokenizer.encode(p) if isinstance(p, str) else p
            reqs.append(self.add_request(ids, s))
        n_done = 0
        while self.has_work():
            n_done += len(self.step())
            if progress and n_done % 50 == 0:
                pass
        torch.cuda.synchronize()
        return reqs

    def shutdown(self):
        self.cache.wait_transfers()
        if self.cache.host is not None:
            self.cache.host.release()
