"""Asynchronous KV transfers between GPU and host on a dedicated CUDA stream.

Every transfer is a ``TransferOp``: a batch of (gpu page, host page) pairs,
the direction, the radix nodes it serves, and a CUDA event recorded after
the copy. The CPU never blocks on a copy unless the allocator has nothing
else to free (``wait_oldest``).

Ordering rules:
* Before any copy the transfer stream waits for the compute stream, so a
  D2H reads KV only after the forward pass that wrote it, and an H2D never
  overwrites pages a queued kernel may still read.
* A forward pass that needs loaded pages makes the compute stream wait on the
  load's event (``make_compute_wait``); the CPU does not wait.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import torch

from tierllm.kernels.kv_copy import copy_pages
from tierllm.kv.pool import HostKVPool


@dataclass
class TransferOp:
    kind: str  # "d2h" or "h2d"
    gpu_pages: list[int]
    host_pages: list[int]
    nodes: list = field(default_factory=list)
    event: torch.cuda.Event | None = None
    t_start: float = 0.0
    done: bool = False

    @property
    def num_pages(self):
        return len(self.gpu_pages)


class TransferEngine:
    def __init__(self, k: torch.Tensor, v: torch.Tensor, host: HostKVPool, device="cuda"):
        self.k, self.v, self.host = k, v, host
        self.stream = torch.cuda.Stream(device=device)
        self.inflight: deque[TransferOp] = deque()
        self.stats = {"d2h_pages": 0, "h2d_pages": 0, "d2h_ops": 0, "h2d_ops": 0,
                      "blocking_waits": 0, "blocking_wait_s": 0.0}

    def submit(self, op: TransferOp) -> TransferOp:
        compute = torch.cuda.current_stream()
        g = torch.tensor(op.gpu_pages, dtype=torch.int32, pin_memory=True)
        h = torch.tensor(op.host_pages, dtype=torch.int32, pin_memory=True)
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(compute)
            g = g.to("cuda", non_blocking=True)
            h = h.to("cuda", non_blocking=True)
            copy_pages(self.k, self.v, self.host.data, g, h, to_host=(op.kind == "d2h"))
            op.event = torch.cuda.Event()
            op.event.record(self.stream)
        # Index tensors are used by the copy stream; keep them alive until done.
        op._keep = (g, h)
        op.t_start = time.perf_counter()
        self.inflight.append(op)
        self.stats[f"{op.kind}_pages"] += op.num_pages
        self.stats[f"{op.kind}_ops"] += 1
        return op

    def poll(self) -> list[TransferOp]:
        """Completed ops, in completion order (ops on one stream finish in
        submission order, so we stop at the first unfinished one)."""
        done = []
        while self.inflight and self.inflight[0].event.query():
            op = self.inflight.popleft()
            op.done = True
            op._keep = None
            done.append(op)
        return done

    def wait_oldest(self) -> list[TransferOp]:
        if not self.inflight:
            return []
        t = time.perf_counter()
        self.inflight[0].event.synchronize()
        self.stats["blocking_waits"] += 1
        self.stats["blocking_wait_s"] += time.perf_counter() - t
        return self.poll()

    def wait_all(self) -> list[TransferOp]:
        if self.inflight:
            self.inflight[-1].event.synchronize()
        return self.poll()

    @staticmethod
    def make_compute_wait(op: TransferOp):
        if op is not None and not op.done:
            torch.cuda.current_stream().wait_event(op.event)
