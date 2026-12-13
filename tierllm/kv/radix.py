"""Radix prefix cache over KV pages, with a GPU tier and an optional pinned
host tier.

Keys are token ids, compared one page (``page_size`` tokens) at a time, so a
node always covers whole pages. A node holds its KV on the GPU (``device``,
a list of GPU page ids), on the host (``host``, host page ids), or both.

Invariants
* Every node has a device copy, a host copy, or both (a node with neither is
  deleted).
* If a node has a device copy, so does its parent: the GPU holds a prefix of
  every cached path, the host can hold the rest. So a match is "device part,
  then host part", and loading back only ever appends.
* ``lock_ref > 0`` (some running request uses the node, counted along the
  path to the root) means its device pages are never freed.
* A node with ``op`` set has a transfer in flight. Its pages on both sides
  stay allocated until the op completes.

GPU eviction (``evict``) frees device pages of least-recently-used "device
leaves" (device copy, no child with a device copy, unlocked):
* host copy already present -> free the device pages now;
* write_back with host space -> start a D2H copy; pages are freed when it
  completes (``pending``);
* no host space -> drop the node, or the whole subtree if it has host-only
  descendants, unless a descendant has a transfer in flight. Then the pages
  are *stuck*: unlocked, but not reclaimable until that transfer finishes.

Stuck pages are what sglang issue #50790 got wrong: it counted them as
evictable when admitting requests, then crashed when allocation could not
actually free them. Here admission uses ``reclaimable_pages()`` (which
subtracts stuck pages), and the allocator waits for in-flight transfers and
retries before reporting failure.
"""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field

from tierllm.kv.pool import HostKVPool, PageAllocator
from tierllm.kv.transfer import TransferEngine, TransferOp

_ids = itertools.count()


class Node:
    __slots__ = ("id", "parent", "children", "key", "device", "host", "lock_ref",
                 "last_access", "op", "evict_after", "__weakref__")

    def __init__(self, parent=None, key=()):
        self.id = next(_ids)
        self.parent: Node | None = parent
        self.children: dict[tuple, Node] = {}
        self.key: tuple = key
        self.device: list[int] | None = None
        self.host: list[int] | None = None
        self.lock_ref = 0
        self.last_access = time.monotonic()
        self.op: TransferOp | None = None
        self.evict_after = False

    @property
    def num_pages(self):
        return len(self.device) if self.device is not None else len(self.host)

    def __lt__(self, other):
        return self.last_access < other.last_access


@dataclass
class MatchResult:
    last_node: Node  # deepest matched node (locked by the caller)
    device_pages: list[int]  # GPU pages of the matched prefix, in order
    num_tokens: int
    loaded_tokens: int = 0  # part of num_tokens that came back from host
    load_op: TransferOp | None = None  # compute must wait on this
    host_tokens_skipped: int = 0  # host hit we could not load (no GPU room)


@dataclass
class CacheStats:
    query_tokens: int = 0
    device_hit_tokens: int = 0
    host_hit_tokens: int = 0
    evicted_pages: int = 0  # device pages freed (with or without backup)
    backed_up_pages: int = 0
    dropped_pages: int = 0  # device pages dropped without a host copy
    host_evicted_pages: int = 0
    stuck_events: int = 0
    write_through_pages: int = 0
    host_skipped_tokens: int = 0  # host hits not loaded (no GPU room)
    extra: dict = field(default_factory=dict)


class RadixCache:
    def __init__(self, page_size: int, gpu: PageAllocator, host: HostKVPool | None = None,
                 transfer: TransferEngine | None = None, policy: str = "write_back",
                 enabled: bool = True):
        assert policy in ("write_back", "write_through")
        self.P = page_size
        self.gpu = gpu
        self.host = host
        self.transfer = transfer
        self.policy = policy
        self.enabled = enabled
        self.root = Node()
        self.root.lock_ref = 1
        self.root.device = []
        self.device_pages = 0  # GPU pages owned by the tree
        self.locked_pages = 0  # ... of which on locked nodes
        self.pending_pages = 0  # ... of which being copied out, freed on completion
        self.stuck_pages = 0  # set by the last evict(): unreclaimable for now
        self.host_tree_pages = 0
        self.stats = CacheStats()

    # ------------------------------------------------------------ accounting
    def reclaimable_pages(self) -> int:
        """GPU pages admission may count on getting back from the cache."""
        return max(0, self.device_pages - self.locked_pages - self.stuck_pages)

    def _set_device(self, node: Node, pages):
        old = len(node.device) if node.device is not None else 0
        new = len(pages) if pages is not None else 0
        node.device = pages
        self.device_pages += new - old
        if node.lock_ref > 0:
            self.locked_pages += new - old

    def _set_host(self, node: Node, pages):
        old = len(node.host) if node.host is not None else 0
        new = len(pages) if pages is not None else 0
        node.host = pages
        self.host_tree_pages += new - old

    def inc_lock(self, node: Node):
        while node is not self.root:
            if node.lock_ref == 0 and node.device is not None:
                self.locked_pages += len(node.device)
            node.lock_ref += 1
            node = node.parent

    def dec_lock(self, node: Node):
        while node is not self.root:
            assert node.lock_ref > 0
            node.lock_ref -= 1
            if node.lock_ref == 0 and node.device is not None:
                self.locked_pages -= len(node.device)
            node = node.parent

    # ------------------------------------------------------------ tree walk
    def _page_key(self, tokens, i):
        return tuple(tokens[i * self.P:(i + 1) * self.P])

    def _split(self, node: Node, k: int) -> Node:
        """Split ``node`` after its first k pages; returns the new upper node."""
        P = self.P
        upper = Node(node.parent, node.key[: k * P])
        upper.lock_ref = node.lock_ref
        upper.last_access = node.last_access
        upper.device = node.device[:k] if node.device is not None else None
        upper.host = node.host[:k] if node.host is not None else None
        node.device = node.device[k:] if node.device is not None else None
        node.host = node.host[k:] if node.host is not None else None
        node.key = node.key[k * P:]
        if node.op is not None:
            upper.op = node.op
            upper.evict_after = node.evict_after
            node.op.nodes.append(upper)
        node.parent.children[self._page_key(upper.key, 0)] = upper
        upper.children[self._page_key(node.key, 0)] = node
        node.parent = upper
        return upper

    def _walk(self, tokens, split: bool):
        """Follow full pages of ``tokens`` down the tree. Returns the path of
        matched nodes (root excluded) and the matched page count."""
        P = self.P
        n_pages = len(tokens) // P
        node, i, path = self.root, 0, []
        now = time.monotonic()
        while i < n_pages:
            child = node.children.get(self._page_key(tokens, i))
            if child is None:
                break
            k = 0
            cp = child.num_pages
            while k < cp and i + k < n_pages and \
                    child.key[k * P:(k + 1) * P] == tuple(tokens[(i + k) * P:(i + k + 1) * P]):
                k += 1
            if k < cp:
                if not split:
                    break
                child = self._split(child, k)
            child.last_access = now
            path.append(child)
            i += k
            node = child
        return path, i

    # ------------------------------------------------------------ lookup
    def match_prefix(self, tokens, max_tokens: int | None = None) -> MatchResult:
        """Longest cached page-aligned prefix of ``tokens[:max_tokens]``. Locks
        the matched path. Host-resident pages are loaded back to the GPU
        asynchronously when there is room; the caller must make the compute
        stream wait on ``load_op`` before reading those pages."""
        if max_tokens is not None:
            tokens = tokens[:max_tokens]
        self.stats.query_tokens += len(tokens)
        if not self.enabled:
            self.inc_lock(self.root)
            return MatchResult(self.root, [], 0)
        path, n = self._walk(tokens, split=True)
        dev_path = [x for x in path if x.device is not None]
        host_path = path[len(dev_path):]
        assert all(x.device is None for x in host_path)
        last = path[-1] if path else self.root
        self.inc_lock(last)  # protects the device part and pins host nodes
        dev_pages = [p for x in dev_path for p in x.device]
        res = MatchResult(last, dev_pages, len(dev_pages) * self.P)
        self.stats.device_hit_tokens += res.num_tokens
        if host_path:
            need = sum(x.num_pages for x in host_path)
            pages = self.alloc_device(need, allow_wait=False)
            if pages is None:
                # No room to load: give up the host part of the match.
                self.dec_lock(last)
                last = dev_path[-1] if dev_path else self.root
                self.inc_lock(last)
                res.last_node = last
                res.host_tokens_skipped = need * self.P
                self.stats.host_skipped_tokens += need * self.P
            else:
                op = TransferOp("h2d", pages, [p for x in host_path for p in x.host], list(host_path))
                off = 0
                for x in host_path:
                    self._set_device(x, pages[off: off + x.num_pages])
                    off += x.num_pages
                    x.op = op
                    x.evict_after = False
                self.transfer.submit(op)
                res.device_pages += pages
                res.loaded_tokens = need * self.P
                res.num_tokens += res.loaded_tokens
                res.load_op = op
                self.stats.host_hit_tokens += res.loaded_tokens
        return res

    # ------------------------------------------------------------ insert
    def insert(self, tokens, pages: list[int]) -> list[int]:
        """Cache KV for ``tokens[:len(pages)*P]`` held in ``pages``. Returns
        the pages the tree now holds for that prefix; any page of ``pages``
        not in the result is a duplicate the caller must free."""
        P = self.P
        n_pages = len(pages)
        tokens = tokens[: n_pages * P]
        if not self.enabled:
            return []
        path, i = self._walk(tokens, split=True)
        out = []
        off = 0
        new_nodes = []
        for x in path:
            if x.device is None:
                # Host-only node: adopt the caller's freshly computed pages.
                self._set_device(x, list(pages[off: off + x.num_pages]))
                new_nodes.append(x)
            out += x.device
            off += x.num_pages
        if i < n_pages:
            parent = path[-1] if path else self.root
            node = Node(parent, tuple(tokens[i * P:]))
            parent.children[self._page_key(node.key, 0)] = node
            self._set_device(node, list(pages[i:]))
            out += node.device
            new_nodes.append(node)
        if self.policy == "write_through" and self.host is not None:
            self._backup(new_nodes, evict_after=False)
        return out

    # ------------------------------------------------------------ allocation
    def alloc_device(self, n: int, allow_wait: bool = True) -> list[int] | None:
        """Allocate n GPU pages, evicting from the cache as needed. If the
        cache can only free pages after in-flight copies finish, wait for
        them and retry instead of failing."""
        while True:
            if self.gpu.num_free < n:
                self.evict(n - self.gpu.num_free)
            if self.gpu.num_free >= n:
                return self.gpu.alloc(n)
            if allow_wait and self.transfer is not None and self.transfer.inflight:
                for op in self.transfer.wait_oldest():
                    self.on_transfer_done(op)
                continue
            return None

    def wait_transfers(self):
        """Block until every in-flight copy is done and apply the results."""
        if self.transfer is not None:
            for op in self.transfer.wait_all():
                self.on_transfer_done(op)

    def poll_transfers(self):
        if self.transfer is None:
            return
        for op in self.transfer.poll():
            self.on_transfer_done(op)

    def on_transfer_done(self, op: TransferOp):
        self.stuck_pages = 0
        for x in op.nodes:
            if x.op is not op:
                continue
            x.op = None
            if op.kind == "d2h":
                self.pending_pages -= len(x.device) if x.evict_after else 0
                # Still unused and still a device leaf? (While the copy ran, a
                # request may have locked it or inserted a child below it.)
                if x.evict_after and self._is_device_leaf(x):
                    self.gpu.free(x.device)
                    self._set_device(x, None)
                    self.stats.evicted_pages += len(x.host)
                x.evict_after = False

    def _host_alloc(self, n: int) -> list[int] | None:
        pages = self.host.allocator.alloc(n)
        if pages is None:
            self.evict_host(n - self.host.allocator.num_free)
            pages = self.host.allocator.alloc(n)
        return pages

    def _backup(self, nodes: list[Node], evict_after: bool) -> list[Node]:
        """Start one D2H op for the nodes that get host space. Returns them."""
        op = TransferOp("d2h", [], [], [])
        started = op.nodes
        for x in nodes:
            if x.host is not None or x.op is not None:
                continue
            hp = self._host_alloc(x.num_pages)
            if hp is None:
                continue
            self._set_host(x, hp)
            # Mark it busy right away: making host room for the next node must
            # not evict this node's freshly assigned host pages.
            x.op = op
            x.evict_after = evict_after
            op.gpu_pages += x.device
            op.host_pages += hp
            started.append(x)
        gpu_pages = op.gpu_pages
        if started:
            self.transfer.submit(op)
            self.stats.backed_up_pages += len(gpu_pages)
            if not evict_after:
                self.stats.write_through_pages += len(gpu_pages)
        return started

    # ------------------------------------------------------------ eviction
    def _is_device_leaf(self, x: Node) -> bool:
        return (x is not self.root and x.device is not None and x.lock_ref == 0
                and not any(c.device is not None for c in x.children.values()))

    def _subtree_busy(self, x: Node) -> bool:
        stack = [x]
        while stack:
            y = stack.pop()
            if y.op is not None or y.lock_ref > 0:
                return True
            stack.extend(y.children.values())
        return False

    def _delete_subtree(self, x: Node):
        stack = [x]
        while stack:
            y = stack.pop()
            stack.extend(y.children.values())
            if y.device is not None:
                self.gpu.free(y.device)
                self.stats.dropped_pages += len(y.device)
                self._set_device(y, None)
            if y.host is not None:
                self.host.allocator.free(y.host)
                self._set_host(y, None)
        del x.parent.children[self._page_key(x.key, 0)]

    def _all_nodes(self):
        stack = [self.root]
        while stack:
            x = stack.pop()
            yield x
            stack.extend(x.children.values())

    def evict(self, n: int) -> int:
        """Try to free n GPU pages. Returns pages freed now + pages that will
        be freed when started copies complete."""
        self.stuck_pages = 0
        heap = [x for x in self._all_nodes() if self._is_device_leaf(x)]
        heapq.heapify(heap)
        got = 0
        to_backup: list[Node] = []
        host_room = None  # host pages we could get (free + evictable), computed lazily
        while heap and got < n:
            x = heapq.heappop(heap)
            if not self._is_device_leaf(x):
                continue
            if x.op is not None:
                if x.op.kind == "d2h" and not x.evict_after:  # write-through copy in flight
                    x.evict_after = True
                    self.pending_pages += x.num_pages
                    got += x.num_pages
                continue  # loads in flight are locked anyway; already-evicting nodes counted
            if x.host is not None:
                self.gpu.free(x.device)
                got += len(x.device)
                self.stats.evicted_pages += len(x.device)
                self._set_device(x, None)
            elif self.host is not None and self.policy == "write_back" and \
                    (host_room := self._host_room() if host_room is None else host_room) >= x.num_pages:
                host_room -= x.num_pages
                to_backup.append(x)
                got += x.num_pages
                continue  # parent cannot become a device leaf yet
            elif not self._subtree_busy(x):
                got += len(x.device)
                parent = x.parent
                self._delete_subtree(x)
                if self._is_device_leaf(parent):
                    heapq.heappush(heap, parent)
                continue
            else:
                self.stuck_pages += x.num_pages
                self.stats.stuck_events += 1
                continue
            p = x.parent
            if self._is_device_leaf(p):
                heapq.heappush(heap, p)
        if to_backup:
            started = self._backup(to_backup, evict_after=True)
            self.pending_pages += sum(x.num_pages for x in started)
            for x in to_backup:
                if x not in started:  # lost a race for host space: count as stuck
                    self.stuck_pages += x.num_pages
        return got

    def _host_room(self) -> int:
        """Host pages obtainable now: free + held by host leaves (evicting a
        leaf can expose its parent as a new leaf, so this is a lower bound)."""
        return self.host.allocator.num_free + sum(
            len(x.host) for x in self._all_nodes() if self._is_host_leaf(x))

    def _is_host_leaf(self, x: Node) -> bool:
        if x is self.root or x.host is None or x.op is not None:
            return False
        if x.device is None and (x.lock_ref > 0 or x.children):
            return False
        return not any(c.host is not None for c in x.children.values())

    def _host_evict_key(self, x: Node):
        # Under write_back a host copy of a node that is also on the GPU is a
        # spare: if the GPU copy is evicted later it is simply backed up again.
        # Dropping those first keeps the host tier (nearly) exclusive of the GPU,
        # so it holds the histories that exist nowhere else. LRU within each group.
        spare = self.policy == "write_back" and x.device is not None
        return (0 if spare else 1, x.last_access, id(x))

    def evict_host(self, n: int) -> int:
        heap = [(self._host_evict_key(x), x) for x in self._all_nodes() if self._is_host_leaf(x)]
        heapq.heapify(heap)
        got = 0
        while heap and got < n:
            _, x = heapq.heappop(heap)
            if not self._is_host_leaf(x):
                continue
            got += len(x.host)
            self.stats.host_evicted_pages += len(x.host)
            self.host.allocator.free(x.host)
            self._set_host(x, None)
            p = x.parent
            if x.device is None:
                del p.children[self._page_key(x.key, 0)]
            if self._is_host_leaf(p):
                heapq.heappush(heap, (self._host_evict_key(p), p))
        return got

    # ------------------------------------------------------------ checks
    def check_invariants(self):
        dev = locked = host = 0
        seen_gpu, seen_host = set(), set()
        for x in self._all_nodes():
            if x is self.root:
                continue
            assert x.device is not None or x.host is not None, "node with no copy"
            if x.device is not None:
                assert x.parent is self.root or x.parent.device is not None, "device hole"
                dev += len(x.device)
                locked += len(x.device) if x.lock_ref > 0 else 0
                assert not (set(x.device) & seen_gpu), "gpu page shared by two nodes"
                seen_gpu |= set(x.device)
            if x.host is not None:
                host += len(x.host)
                assert not (set(x.host) & seen_host)
                seen_host |= set(x.host)
            assert len(x.key) == x.num_pages * self.P
        assert dev == self.device_pages, (dev, self.device_pages)
        assert locked == self.locked_pages, (locked, self.locked_pages)
        assert host == self.host_tree_pages
        return seen_gpu, seen_host
