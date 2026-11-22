"""The fixed kernel set of the timing study.

Every kernel is Triton or Gluon. Each factory returns (launch, info): ``launch()`` issues one
dispatch on the current stream with preallocated tensors and no host-side work beyond the
Triton launcher, and ``info`` describes the kernel (name as it appears in the kernel trace,
bytes moved, FLOPs).
"""

import importlib.util
import os
import sys
import types

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
A16W16_DIR = os.path.join(REPO, "kernels/gemm/intra_wave/a16w16")
AITER_REPO = os.environ.get("AITER_REPO", os.path.join(os.path.dirname(REPO), "aiter"))
AITER_GEMM = os.path.join(
    AITER_REPO, "aiter/ops/triton/_gluon_kernels/gfx950/gemm/basic/gemm_a16w16.py"
)

NUM_CUS = 256


# ---------------------------------------------------------------------------------------
# read: streaming loads, one partial sum per program (keeps the loads alive)
# ---------------------------------------------------------------------------------------
@triton.jit
def read_kernel(x_ptr, out_ptr, n_elem, BLOCK: tl.constexpr, NPROG: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid * BLOCK, n_elem, NPROG * BLOCK):
        acc += tl.load(x_ptr + start + offs)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def make_read(nbytes, programs_per_cu=4, block=4096, device="cuda"):
    n_elem = nbytes // 4
    n_elem -= n_elem % block
    nprog = NUM_CUS * programs_per_cu
    x = torch.randn(n_elem, device=device, dtype=torch.float32)
    out = torch.empty(nprog, device=device, dtype=torch.float32)

    def launch():
        read_kernel[(nprog,)](x, out, n_elem, BLOCK=block, NPROG=nprog, num_warps=4)

    def check():
        launch()
        torch.cuda.synchronize()
        ref = x.double().sum().item()
        got = out.double().sum().item()
        assert abs(got - ref) <= 1e-3 * max(1.0, abs(ref)) + 1e-2 * (n_elem ** 0.5), (got, ref)

    info = dict(kernel="read", name="read_kernel", bytes=n_elem * 4, flops=0,
                size=f"{nbytes / 2**20:g}MiB", tensors=(x, out))
    return launch, check, info


@triton.jit
def _realtime():
    """s_memrealtime: the GPU's constant 100 MHz clock (10 ns ticks)."""
    return tl.inline_asm_elementwise("s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s", [],
                                     dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def read_stamped_kernel(x_ptr, out_ptr, stamp_ptr, n_elem, BLOCK: tl.constexpr, NPROG: tl.constexpr):
    """read_kernel, plus each program's start and end on the 100 MHz clock."""
    t0 = _realtime()
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid * BLOCK, n_elem, NPROG * BLOCK):
        acc += tl.load(x_ptr + start + offs)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))
    t1 = _realtime()
    tl.store(stamp_ptr + 2 * pid, t0)
    tl.store(stamp_ptr + 2 * pid + 1, t1)


@triton.jit
def _realtime_after_stores():
    """s_memrealtime once every outstanding vector memory operation of the wave (stores
    included, vmcnt on gfx9) has completed."""
    return tl.inline_asm_elementwise("s_waitcnt vmcnt(0)\ns_memrealtime $0\ns_waitcnt lgkmcnt(0)",
                                     "=s", [], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def write_stamped_kernel(y_ptr, stamp_ptr, n_elem, BLOCK: tl.constexpr, NPROG: tl.constexpr,
                         WAIT_STORES: tl.constexpr = True):
    """Fills y with a constant (leaving the written lines dirty in L2), with each program's
    start and end on the 100 MHz clock. With WAIT_STORES the end stamp waits for the stores to
    complete; without it, it is taken as soon as they are issued."""
    t0 = _realtime()
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    v = tl.full([BLOCK], 1.0, tl.float32)
    for start in range(pid * BLOCK, n_elem, NPROG * BLOCK):
        tl.store(y_ptr + start + offs, v)
    if WAIT_STORES:
        t1 = _realtime_after_stores()
    else:
        t1 = _realtime()
    tl.store(stamp_ptr + 2 * pid, t0)
    tl.store(stamp_ptr + 2 * pid + 1, t1)


def make_stamped(kind, nbytes, n_slots, programs_per_cu=4, block=4096, device="cuda", wait_stores=True):
    """read_stamped or write_stamped over nbytes; launch(slot) as in make_read_stamped."""
    if kind == "read":
        return make_read_stamped(nbytes, n_slots, programs_per_cu, block, device)
    n_elem = max(block, nbytes // 4 // block * block)
    nprog = NUM_CUS * programs_per_cu
    y = torch.empty(n_elem, device=device, dtype=torch.float32)
    stamps = torch.zeros((n_slots, nprog, 2), device=device, dtype=torch.int64)

    def launch(slot=0):
        write_stamped_kernel[(nprog,)](y, stamps[slot], n_elem, BLOCK=block, NPROG=nprog,
                                       WAIT_STORES=wait_stores, num_warps=4)

    info = dict(kernel="write_st", name="write_stamped_kernel", bytes=n_elem * 4, flops=0,
                size=f"{nbytes / 2**20:g}MiB", stamps=stamps, tensors=(y, stamps))
    return launch, info


def make_read_stamped(nbytes, n_slots, programs_per_cu=4, block=4096, device="cuda"):
    """read with timestamps; launch(slot) writes its stamps to slot ``slot`` of ``stamps``
    (int64 [n_slots, nprog, 2]); span(slot) = latest end - earliest start, in us."""
    n_elem = nbytes // 4
    n_elem -= n_elem % block
    nprog = NUM_CUS * programs_per_cu
    x = torch.randn(n_elem, device=device, dtype=torch.float32)
    out = torch.empty(nprog, device=device, dtype=torch.float32)
    stamps = torch.zeros((n_slots, nprog, 2), device=device, dtype=torch.int64)

    def launch(slot=0):
        read_stamped_kernel[(nprog,)](x, out, stamps[slot], n_elem, BLOCK=block, NPROG=nprog,
                                      num_warps=4)

    info = dict(kernel="read_st", name="read_stamped_kernel", bytes=n_elem * 4, flops=0,
                size=f"{nbytes / 2**20:g}MiB", stamps=stamps, tensors=(x, out, stamps))
    return launch, info


# ---------------------------------------------------------------------------------------
# empty: exits immediately
# ---------------------------------------------------------------------------------------
@triton.jit
def empty_kernel(x_ptr):
    pass


def make_empty(grid=1, num_warps=4, device="cuda"):
    x = torch.empty(1, device=device)

    def launch():
        empty_kernel[(grid,)](x, num_warps=num_warps)

    info = dict(kernel="empty", name="empty_kernel", bytes=0, flops=0, size=f"grid{grid}",
                tensors=(x,))
    return launch, (lambda: None), info


@gluon.jit
def null_lds_kernel(x_ptr, never, C0: gl.constexpr, C1: gl.constexpr, C2: gl.constexpr,
                    WRITE: gl.constexpr):
    """Allocates C0 + C1 + C2 fp16 of LDS (power-of-2 chunks, all live until one store that
    never runs) and exits. WRITE stores one 128-byte line per workgroup, so it ends with dirty
    data. C0 must be > 0."""
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    s0 = gl.allocate_shared_memory(gl.float16, [C0], sl)
    s1 = gl.allocate_shared_memory(gl.float16, [C1 if C1 > 0 else 256], sl)
    s2 = gl.allocate_shared_memory(gl.float16, [C2 if C2 > 0 else 256], sl)
    if never != 0:
        s0.store(gl.zeros([C0], gl.float16, layout))
        s1.store(gl.zeros([C1 if C1 > 0 else 256], gl.float16, layout))
        s2.store(gl.zeros([C2 if C2 > 0 else 256], gl.float16, layout))
    if WRITE:
        offs = gl.arange(0, 256, layout)
        pid = gl.program_id(0)
        gl.store(x_ptr + pid * 64 + offs, offs.to(gl.float16), mask=offs < 64)


# Launch shapes of the real kernels (grid, LDS bytes from the compiled metadata).
NULL_TWINS = dict(read=(NUM_CUS * 4, 0), skinny=(256, 84352), square=(256, 135040))


def _pow2_chunks(halves, n=3, smallest=256):
    out = []
    for _ in range(n):
        if halves < smallest:
            break
        c = 1 << (halves.bit_length() - 1)
        out.append(c)
        halves -= c
    return out + [0] * (n - len(out))


def make_null(twin, write=False, device="cuda"):
    """A kernel with the real kernel's grid, 4 warps and (within about 1%) LDS allocation that
    does no work. Register allocation is not matched."""
    grid, lds = NULL_TWINS[twin]
    x = torch.zeros(grid * 64, device=device, dtype=torch.float16)
    c0, c1, c2 = _pow2_chunks(lds // 2) if lds else (256, 0, 0)

    def launch():
        null_lds_kernel[(grid,)](x, 0, C0=c0, C1=c1, C2=c2, WRITE=write, num_warps=4)

    info = dict(kernel="null", name="null_lds_kernel", bytes=0, flops=0,
                size=f"{twin}{'_w' if write else ''}", grid=grid, lds=2 * (c0 + c1 + c2),
                tensors=(x,))
    return launch, (lambda: None), info


# ---------------------------------------------------------------------------------------
# skinny GEMM: AITER's gfx950 Gluon compute-bound a16w16 kernel (a port of tutorial v9)
# ---------------------------------------------------------------------------------------
def _load_aiter_gemm(hinted=False):
    """Load the AITER kernel file by path. aiter is not installed as a package here, and the
    only aiter import the file needs (the tile config lookup) is unused when a tile is given.
    hinted: the copy with LOAD_CACHE / STORE_CACHE parameters (timing_common.hinted)."""
    name = "e1_aiter_gemm_a16w16" + ("_hinted" if hinted else "")
    if name in sys.modules:
        return sys.modules[name]
    stub_names = ["aiter", "aiter.ops", "aiter.ops.triton", "aiter.ops.triton.utils",
                  "aiter.ops.triton.utils.gemm_config_utils"]
    for n in stub_names:
        sys.modules.setdefault(n, types.ModuleType(n))
    cfg = sys.modules["aiter.ops.triton.utils.gemm_config_utils"]

    def _unavailable(*a, **k):
        raise RuntimeError("tile config lookup is not available; pass tile=(BM, BN)")

    cfg.get_gemm_config = getattr(cfg, "get_gemm_config", _unavailable)
    cfg.pick_gemm_tile = getattr(cfg, "pick_gemm_tile", _unavailable)
    path = AITER_GEMM
    if hinted:
        from timing_common import hinted as h
        path = h.generate(AITER_GEMM, "_gemm_a16w16_compute_bound_kernel", "gemm_a16w16_hinted.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_skinny(K, M=64, N=65536, tile=(64, 256), device="cuda", dtype=torch.float16, hints=None):
    """hints: (load, store) cache modifiers; None runs the original kernel."""
    g = _load_aiter_gemm(hinted=hints is not None)
    bm, bn = tile
    x = torch.randn((M, K), device=device, dtype=dtype)
    w = torch.randn((N, K), device=device, dtype=dtype)
    y = torch.empty((M, N), device=device, dtype=dtype)
    reason = g.unsupported_reason(M, N, K, x, w, tile=tile)
    assert reason is None, reason
    b = w.T
    grid_mn = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    kern = g._gemm_a16w16_compute_bound_kernel
    hint = g.schedule_hint()
    args = (x, b, y, None, M, N, K, x.stride(0), x.stride(1), b.stride(0), b.stride(1),
            y.stride(0), y.stride(1))
    kw = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=g.BLOCK_K, GRID_MN=grid_mn, NUM_XCDS=g.NUM_XCDS,
              GROUP_SIZE_M=g.GROUP_SIZE_M, ADD_BIAS=False, EVEN_M=M % bm == 0,
              EVEN_N=N % bn == 0, EVEN_K=K % (2 * g.BLOCK_K) == 0, num_warps=g.NUM_WARPS,
              schedule_hint=hint)
    if hints is not None:
        kw.update(LOAD_CACHE=hints[0], STORE_CACHE=hints[1])

    def launch():
        return kern[(grid_mn, 1)](*args, **kw)

    def check():
        launch()
        torch.cuda.synchronize()
        ref = (x.float() @ w.float().T)
        err = (y.float() - ref).abs().max().item()
        assert err <= 0.02 * ref.abs().max().item() + 0.5, err

    info = dict(kernel="skinny", name="_gemm_a16w16_compute_bound_kernel",
                bytes=(M * K + N * K + M * N) * 2, flops=2 * M * N * K, size=f"K{K}",
                grid=grid_mn, tensors=(x, w, y))
    return launch, check, info


# ---------------------------------------------------------------------------------------
# square GEMM: tutorial v9 (256x256x64 tile)
# ---------------------------------------------------------------------------------------
def _load_v9(hinted=False):
    for p in (A16W16_DIR, os.path.join(REPO, "kernels/gemm/utils")):
        if p not in sys.path:
            sys.path.insert(0, p)
    if not hinted:
        return importlib.import_module("v9_beyond_hotloop.matmul_kernel")
    if "v9_hinted" in sys.modules:
        return sys.modules["v9_hinted"]
    from timing_common import hinted as h
    path = h.generate(os.path.join(A16W16_DIR, "v9_beyond_hotloop/matmul_kernel.py"),
                      "v9_beyond_hotloop", "v9_hinted.py")
    spec = importlib.util.spec_from_file_location("v9_hinted", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_square(K, M=4096, N=4096, device="cuda", dtype=torch.float16, hints=None):
    v9 = _load_v9(hinted=hints is not None)
    a = torch.randn((M, K), device=device, dtype=dtype)
    b = torch.randn((N, K), device=device, dtype=dtype).T  # (K, N), K contiguous, as bench.py
    c = torch.empty((M, N), device=device, dtype=dtype)
    BM = BN = 256
    grid_mn = triton.cdiv(M, BM) * triton.cdiv(N, BN)
    kern = v9.v9_beyond_hotloop
    args = (a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            c.stride(0), c.stride(1))
    kw = dict(BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=64, GRID_MN=grid_mn, NUM_XCDS=8,
              GROUP_SIZE_M=4, num_warps=4, schedule_hint="mfma-schedule")
    if hints is not None:
        kw.update(LOAD_CACHE=hints[0], STORE_CACHE=hints[1])

    def launch():
        return kern[(grid_mn, 1)](*args, **kw)

    def check():
        launch()
        torch.cuda.synchronize()
        ref = a.float() @ b.float()
        err = (c.float() - ref).abs().max().item()
        assert err <= 0.02 * ref.abs().max().item() + 0.5, err

    info = dict(kernel="square", name="v9_beyond_hotloop", bytes=(M * K + K * N + M * N) * 2,
                flops=2 * M * N * K, size=f"K{K}", grid=grid_mn, tensors=(a, b, c))
    return launch, check, info


def make_rotating(kernel, size, min_bytes=2**30, device="cuda"):
    """Enough independent input sets of the kernel to cover min_bytes (at least one).
    Returns (launchers, info, n_sets); cycle through launchers to keep the cache cold."""
    launch, check, info = make(kernel, size, device)
    check()
    n = max(1, -(-min_bytes // max(info["bytes"], 1))) if info["bytes"] else 1
    launchers = [launch] + [make(kernel, size, device)[0] for _ in range(n - 1)]
    return launchers, info, n


def make(kernel, size, device="cuda"):
    """size: K for the GEMMs, MiB for read, grid for empty; for null / nullw (dirty line per
    workgroup), the name of the real kernel it twins (read, skinny, square)."""
    if kernel in ("null", "nullw"):
        return make_null(size, write=kernel == "nullw", device=device)
    if kernel == "read":
        return make_read(int(size * 2**20), device=device)
    if kernel == "skinny":
        return make_skinny(int(size), device=device)
    if kernel == "square":
        return make_square(int(size), device=device)
    if kernel == "empty":
        return make_empty(int(size), device=device)
    raise ValueError(kernel)
