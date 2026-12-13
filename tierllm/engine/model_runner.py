"""Owns the model, the GPU KV pool and the decode CUDA graphs; turns a list
of scheduled requests into one forward pass."""

from __future__ import annotations

import logging
import math

import numpy as np
import torch

from tierllm.config import EngineConfig, ModelConfig, resolve_model_path
from tierllm.engine.forward_batch import ForwardBatch
from tierllm.kernels.attention import DecodeWorkspace
from tierllm.layers.attention import AttentionBackend, KVCache
from tierllm.models import load_model

log = logging.getLogger("tierllm")


def _pinned(data, dtype):
    """CPU array -> pinned tensor, so .to(cuda, non_blocking=True) never makes
    the CPU wait for queued GPU work (overlap scheduling depends on it)."""
    return torch.from_numpy(np.ascontiguousarray(data, dtype=dtype)).pin_memory()


class ModelRunner:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        from tierllm.layers import basic
        basic.USE_FUSED = cfg.fused_kernels
        torch.manual_seed(cfg.seed)
        self.path = resolve_model_path(cfg.model)
        self.mcfg = ModelConfig.from_pretrained(self.path)
        self.P = cfg.page_size
        self.max_pages_per_req = math.ceil(cfg.max_model_len / self.P)
        self.model = load_model(self.path, self.mcfg, cfg.max_model_len + 1, cfg.dtype)
        m = self.mcfg
        self.workspace = DecodeWorkspace(max(cfg.cuda_graph_max_bs, cfg.max_running), m.num_heads,
                                         m.head_dim, cfg.decode_splits, "cuda")
        self.num_pages = cfg.num_gpu_pages or self._profile_num_pages()
        self.kv = KVCache(m.num_layers, self.num_pages, self.P, m.num_kv_heads, m.head_dim, cfg.dtype, "cuda")
        self.backend = AttentionBackend(self.kv, self.workspace)
        for a in self.model.attention_layers():
            a.backend = self.backend
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        if cfg.enable_cuda_graph:
            self._capture_graphs()

    # ------------------------------------------------------------ sizing
    def page_bytes(self) -> int:
        return self.mcfg.kv_bytes_per_token(self.cfg.dtype) * self.P

    def _profile_num_pages(self) -> int:
        """Run the biggest prefill chunk once on a throwaway KV pool, then give
        the KV pool whatever is left under ``gpu_memory_utilization``."""
        m, cfg = self.mcfg, self.cfg
        n_tok = cfg.chunk_size
        tmp_pages = math.ceil(n_tok / self.P) + 1
        tmp = KVCache(m.num_layers, tmp_pages, self.P, m.num_kv_heads, m.head_dim, cfg.dtype, "cuda")
        backend = AttentionBackend(tmp, self.workspace)
        for a in self.model.attention_layers():
            a.backend = backend
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        pages = torch.arange(1, tmp_pages, dtype=torch.int32, device="cuda")
        pos = torch.arange(n_tok, device="cuda")
        rope_pos = pos % cfg.max_model_len  # chunk may exceed max_model_len; RoPE table may not
        batch = ForwardBatch(False, torch.zeros(n_tok, dtype=torch.long, device="cuda"), rope_pos,
                             pages.long()[pos // self.P] * self.P + pos % self.P, pages[None],
                             torch.tensor([0, n_tok], dtype=torch.int32, device="cuda"),
                             torch.tensor([n_tok], dtype=torch.int32, device="cuda"), n_tok,
                             torch.tensor([n_tok - 1], device="cuda"))
        with torch.no_grad():
            self.model(batch)
        torch.cuda.synchronize()
        act_peak = torch.cuda.max_memory_allocated() - base
        del tmp, backend, batch
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        # decode logits for a full graph batch + sampling temporaries
        reserve = act_peak + 4 * max(cfg.cuda_graph_max_bs, cfg.max_running) * m.vocab_size * 4 + (256 << 20)
        avail = free - (1 - cfg.gpu_memory_utilization) * total - reserve
        n = int(avail // self.page_bytes())
        log.info("KV pool: %d pages (%.2f GB), activation peak %.0f MB", n, n * self.page_bytes() / 1e9,
                 act_peak / 2**20)
        assert n > 16, f"not enough GPU memory for the KV cache ({avail / 2**20:.0f} MB)"
        return n

    # ------------------------------------------------------------ batches
    def _page_table(self, reqs, width):
        tbl = np.zeros((len(reqs), width), dtype=np.int32)
        for i, r in enumerate(reqs):
            tbl[i, : len(r.pages)] = r.pages
        return tbl

    def build_extend_batch(self, reqs, chunk_lens) -> ForwardBatch:
        """Each request feeds ``fill_ids[num_computed : num_computed+chunk]``;
        its pages must already cover the new positions."""
        P = self.P
        ids, pos, slots, cu, kv_lens, logits_idx = [], [], [], [0], [], []
        for r, n in zip(reqs, chunk_lens):
            s = r.num_computed
            fill = r.fill_ids
            ids.extend(fill[s: s + n])
            p = np.arange(s, s + n)
            pos.append(p)
            pages = np.asarray(r.pages, dtype=np.int64)
            slots.append(pages[p // P] * P + p % P)
            cu.append(cu[-1] + n)
            kv_lens.append(s + n)
            logits_idx.append(cu[-1] - 1)
        width = max(len(r.pages) for r in reqs)
        dev = "cuda"
        return ForwardBatch(
            is_decode=False,
            input_ids=_pinned(ids, np.int64).to(dev, non_blocking=True),
            positions=_pinned(np.concatenate(pos), np.int64).to(dev, non_blocking=True),
            out_slots=_pinned(np.concatenate(slots), np.int64).to(dev, non_blocking=True),
            page_table=torch.from_numpy(self._page_table(reqs, width)).pin_memory().to(dev, non_blocking=True),
            cu_q=_pinned(cu, np.int32).to(dev, non_blocking=True),
            kv_lens=_pinned(kv_lens, np.int32).to(dev, non_blocking=True),
            max_q_len=max(chunk_lens),
            logits_idx=_pinned(logits_idx, np.int64).to(dev, non_blocking=True),
        )

    def _decode_host_arrays(self, reqs, need_ids=True):
        P = self.P
        ids = np.fromiter((r.fill_ids[r.num_computed] for r in reqs), dtype=np.int64, count=len(reqs)) \
            if need_ids else None
        pos = np.fromiter((r.num_computed for r in reqs), dtype=np.int64, count=len(reqs))
        last_page = np.fromiter((r.pages[r.num_computed // P] for r in reqs), dtype=np.int64, count=len(reqs))
        slots = last_page * P + pos % P
        return ids, pos, slots, (pos + 1).astype(np.int32)

    @torch.no_grad()
    def forward_extend(self, reqs, chunk_lens) -> torch.Tensor:
        batch = self.build_extend_batch(reqs, chunk_lens)
        return self.model(batch)

    @torch.no_grad()
    def forward_decode(self, reqs, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        """input_ids: optional [B] GPU tensor (overlap scheduling passes the
        previous step's samples without bringing them to the CPU)."""
        bs = len(reqs)
        ids, pos, slots, kv_lens = self._decode_host_arrays(reqs, need_ids=input_ids is None)
        if input_ids is None:
            input_ids_t = _pinned(ids, None).to("cuda", non_blocking=True)
        else:
            input_ids_t = input_ids
        gbs = self._graph_bs(bs)
        if gbs is None:
            width = max(len(r.pages) for r in reqs)
            batch = ForwardBatch(True, input_ids_t, _pinned(pos, None).to("cuda", non_blocking=True),
                                 _pinned(slots, None).to("cuda", non_blocking=True),
                                 _pinned(self._page_table(reqs, width), None).to("cuda", non_blocking=True),
                                 None, _pinned(kv_lens, None).to("cuda", non_blocking=True), 1)
            return self.model(batch)
        s = self.static
        n = gbs
        h_pos = np.zeros(n, np.int64); h_pos[:bs] = pos
        h_slots = np.zeros(n, np.int64); h_slots[:bs] = slots  # padding rows write scratch page 0
        h_kv = np.ones(n, np.int32); h_kv[:bs] = kv_lens
        width = max(len(r.pages) for r in reqs)
        tbl = np.zeros((n, width), np.int32)
        for i, r in enumerate(reqs):
            tbl[i, : len(r.pages)] = r.pages
        s["input_ids"][:bs].copy_(input_ids_t, non_blocking=True)  # padding rows keep stale ids (harmless)
        s["positions"][:n].copy_(_pinned(h_pos, None), non_blocking=True)
        s["out_slots"][:n].copy_(_pinned(h_slots, None), non_blocking=True)
        s["kv_lens"][:n].copy_(_pinned(h_kv, None), non_blocking=True)
        s["page_table"][:n, :width].copy_(_pinned(tbl, None), non_blocking=True)
        self.graphs[n].replay()
        return self.graph_out[n][:bs]

    # ------------------------------------------------------------ cuda graphs
    def _graph_sizes(self):
        mx = self.cfg.cuda_graph_max_bs
        sizes = [1, 2, 4, 8] + list(range(16, mx + 1, 16))
        return [b for b in sizes if b <= mx]

    def _graph_bs(self, bs):
        if not self.graphs:
            return None
        for b in sorted(self.graphs):
            if b >= bs:
                return b
        return None

    def _capture_graphs(self):
        mx = self.cfg.cuda_graph_max_bs
        dev = "cuda"
        self.static = s = {
            "input_ids": torch.zeros(mx, dtype=torch.long, device=dev),
            "positions": torch.zeros(mx, dtype=torch.long, device=dev),
            "out_slots": torch.zeros(mx, dtype=torch.long, device=dev),
            "kv_lens": torch.ones(mx, dtype=torch.int32, device=dev),
            "page_table": torch.zeros(mx, self.max_pages_per_req, dtype=torch.int32, device=dev),
        }
        self.graph_out = {}
        pool = None
        with torch.no_grad():
            for bs in sorted(self._graph_sizes(), reverse=True):
                batch = ForwardBatch(True, s["input_ids"][:bs], s["positions"][:bs], s["out_slots"][:bs],
                                     s["page_table"][:bs], None, s["kv_lens"][:bs], 1)
                for _ in range(2):  # warm up (Triton autotune/compile) outside capture
                    self.model(batch)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    out = self.model(batch)
                pool = g.pool()
                self.graphs[bs] = g
                self.graph_out[bs] = out
        torch.cuda.synchronize()
        log.info("captured %d decode CUDA graphs (bs up to %d)", len(self.graphs), mx)
