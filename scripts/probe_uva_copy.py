import time
import torch, triton, triton.language as tl

@triton.jit
def cp(src, dst, idx_src, idx_dst, n, ROW: tl.constexpr):
    i = tl.program_id(0)
    s = tl.load(idx_src + i).to(tl.int64)
    d = tl.load(idx_dst + i).to(tl.int64)
    o = tl.arange(0, ROW)
    tl.store(dst + d * ROW + o, tl.load(src + s * ROW + o))

ROW = 16 * 8 * 128  # one page of one layer, bf16 elements
N = 4096
g = torch.randn(N, ROW, device="cuda").to(torch.bfloat16)
h = torch.empty(N, ROW, dtype=torch.bfloat16, pin_memory=True)
perm = torch.randperm(N, device="cuda").int()
ident = torch.arange(N, device="cuda").int()

class P:
    def __init__(s, t): s.t = t; s.dtype = t.dtype
    def data_ptr(s): return s.t.data_ptr()

try:
    cp[(N,)](g, P(h), perm, ident, N, ROW=ROW); torch.cuda.synchronize()
    ok = torch.equal(h, g[perm.long()].cpu())
    t = time.perf_counter()
    for _ in range(10): cp[(N,)](g, P(h), perm, ident, N, ROW=ROW)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 10
    print("zero-copy D2H ok", ok, f"{N*ROW*2/dt/1e9:.1f} GB/s")
    t = time.perf_counter()
    for _ in range(10): cp[(N,)](P(h), g, ident, perm, N, ROW=ROW)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 10
    print(f"zero-copy H2D {N*ROW*2/dt/1e9:.1f} GB/s")
except Exception as e:
    print("zero-copy failed:", repr(e)[:300])
t = time.perf_counter()
for _ in range(10): h.copy_(g, non_blocking=True)
torch.cuda.synchronize(); print(f"memcpy D2H {N*ROW*2/((time.perf_counter()-t)/10)/1e9:.1f} GB/s")
t = time.perf_counter()
for _ in range(10): g.copy_(h, non_blocking=True)
torch.cuda.synchronize(); print(f"memcpy H2D {N*ROW*2/((time.perf_counter()-t)/10)/1e9:.1f} GB/s")
