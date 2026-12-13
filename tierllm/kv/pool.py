"""Page allocators and the pinned host KV pool."""

from __future__ import annotations

import torch


class PageAllocator:
    """Free list of page ids. ``reserved`` ids at the front are never handed
    out (GPU page 0 is the scratch page CUDA-graph padding writes into)."""

    def __init__(self, num_pages: int, reserved: int = 0):
        self.num_pages = num_pages
        self.reserved = reserved
        self._free = list(range(num_pages - 1, reserved - 1, -1))

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def capacity(self) -> int:
        return self.num_pages - self.reserved

    def alloc(self, n: int) -> list[int] | None:
        if n > len(self._free):
            return None
        if n == 0:
            return []
        out = self._free[-n:]
        del self._free[-n:]
        return out

    def free(self, pages: list[int]):
        self._free.extend(pages)


class HostKVPool:
    """Pinned host memory for KV pages, page-first layout
    ``[pages, 2, layers, page_size*kv_heads*head_dim]`` so one page (all
    layers, K and V) is one contiguous block."""

    def __init__(self, num_pages: int, num_layers: int, page_size: int, num_kv_heads: int,
                 head_dim: int, dtype: torch.dtype):
        self.num_pages = num_pages
        self.row = page_size * num_kv_heads * head_dim
        assert self.row % 4096 == 0, "copy kernel BLOCK must divide a page row"
        self.data = torch.empty(
            (num_pages, 2, num_layers, self.row), dtype=dtype, pin_memory=True
        )
        self.allocator = PageAllocator(num_pages)

    @property
    def nbytes(self) -> int:
        return self.data.numel() * self.data.element_size()

    def release(self):
        """Drop the pinned buffer and return it to the OS (the CUDA caching
        host allocator keeps freed pinned blocks otherwise)."""
        self.data = None
        torch._C._host_emptyCache()
