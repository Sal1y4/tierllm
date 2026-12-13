from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum


@dataclass
class SamplingParams:
    max_new_tokens: int = 128
    temperature: float = 0.0  # 0 = greedy
    top_p: float = 1.0
    top_k: int = -1
    ignore_eos: bool = False
    stop_token_ids: list[int] = field(default_factory=list)


class State(Enum):
    WAITING = 0
    PREFILL = 1  # admitted, prompt not fully computed (chunked prefill)
    DECODE = 2
    FINISHED = 3


_rid = itertools.count()


class Request:
    def __init__(self, prompt_ids: list[int], sampling: SamplingParams, rid=None, arrival=None):
        self.rid = next(_rid) if rid is None else rid
        self.prompt_ids = list(prompt_ids)
        self.sampling = sampling
        self.output_ids: list[int] = []
        self.tokens: list[int] = list(prompt_ids)  # prompt + outputs, appended in place
        self.state = State.WAITING
        # KV bookkeeping
        self.pages: list[int] = []  # GPU pages covering token positions [0, num_computed)
        self.num_computed = 0  # tokens whose KV is in ``pages``
        self.num_cached = 0  # leading tokens that came from the prefix cache
        self.last_node = None  # radix node locked on behalf of this request
        self.load_op = None  # host->GPU load the first forward must wait for
        self.matched = False  # prefix already looked up (possibly by prefetch)
        self.host_skipped = 0  # host-tier hit tokens the last lookup could not load
        # metrics
        self.arrival = time.perf_counter() if arrival is None else arrival
        self.first_token_time: float | None = None
        self.finish_time: float | None = None
        self.token_times: list[float] = []
        self.finish_reason: str | None = None
        self.num_retractions = 0
        self.cached_tokens_total = 0  # for stats: prefix hit at first admission
        self.host_loaded_tokens = 0  # prefix tokens loaded back from the host tier

    @property
    def fill_ids(self) -> list[int]:
        """Tokens whose KV must exist before the next sample."""
        return self.tokens

    def append_token(self, t: int):
        self.output_ids.append(t)
        self.tokens.append(t)

    def __repr__(self):
        return f"Req({self.rid}, prompt={len(self.prompt_ids)}, out={len(self.output_ids)}, {self.state.name})"
