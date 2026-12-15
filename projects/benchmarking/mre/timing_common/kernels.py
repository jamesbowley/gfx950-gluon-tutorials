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


def make_read(nbytes, programs_per_cu=4, block=4096, device="cuda", x=None, out=None):
    """x: a float32 tensor of the right size to read instead of a fresh allocation; out: the
    partial sums (NUM_CUS * programs_per_cu float32) to write instead of a fresh allocation."""
    n_elem = nbytes // 4
    n_elem -= n_elem % block
    nprog = NUM_CUS * programs_per_cu
    if x is None:
        x = torch.randn(n_elem, device=device, dtype=torch.float32)
    if out is None:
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
def _load_aiter_gemm(hinted=False, split_b=False, masked=False):
    """Load the AITER kernel file by path. aiter is not installed as a package here, and the
    only aiter import the file needs (the tile config lookup) is unused when a tile is given.
    hinted: the copy with LOAD_CACHE / STORE_CACHE parameters (timing_common.hinted); split_b:
    with LOAD_CACHE_B for the loads of B as well. masked: the copy that zero-fills the rows of a
    ragged M tile instead of clamping them (timing_common.masked)."""
    assert not (masked and hinted), "masked and hinted copies are separate"
    name = ("e1_aiter_gemm_a16w16" + ("_hinted" if hinted else "") + ("_b" if split_b else "")
            + ("_masked" if masked else ""))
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
        path = h.generate(AITER_GEMM, "_gemm_a16w16_compute_bound_kernel",
                          "gemm_a16w16_hinted_b.py" if split_b else "gemm_a16w16_hinted.py", split_b=split_b)
    if masked:
        from timing_common import masked as mk
        path = mk.generate(AITER_GEMM)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_skinny(K, M=64, N=65536, tile=(64, 256), device="cuda", dtype=torch.float16, hints=None, pad=0,
                x=None, w=None, group_size_m=None, schedule=None, y=None, variants=(), masked=False):
    """hints: (load, store) cache modifiers, or (load A, load B, store); None runs the original
    kernel. pad: extra elements per
    row of x and w (leading dimension K + pad), e.g. 128 so the row stride is not a multiple of
    512 bytes (the L2 channel hotspotting of the MI300/MI350 workload optimization guide).
    x, w: (M, K) and (N, K) views to use instead of fresh allocations (pad is then ignored);
    y: an (M, N) output to write instead of a fresh allocation.
    group_size_m, schedule: GROUP_SIZE_M and schedule_hint ("" for none) instead of AITER's.
    variants: AMDGCN ablations of this exact AITER kernel, launched on the same tensors.
    masked: zero-fill the rows of a ragged last M tile instead of clamping them (timing_common.masked)."""
    g = _load_aiter_gemm(hinted=hints is not None, split_b=hints is not None and len(hints) == 3, masked=masked)
    bm, bn = tile
    if x is None:
        x = torch.randn((M, K + pad), device=device, dtype=dtype)[:, :K]
    if w is None:
        w = torch.randn((N, K + pad), device=device, dtype=dtype)[:, :K]
    if y is None:
        y = torch.empty((M, N), device=device, dtype=dtype)
    reason = g.unsupported_reason(M, N, K, x, w, tile=tile)
    assert reason is None, reason
    b = w.T
    grid_mn = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    kern = g._gemm_a16w16_compute_bound_kernel
    hint = g.schedule_hint() if schedule is None else schedule
    gsm = g.GROUP_SIZE_M if group_size_m is None else group_size_m
    args = (x, b, y, None, M, N, K, x.stride(0), x.stride(1), b.stride(0), b.stride(1),
            y.stride(0), y.stride(1))
    kw = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=g.BLOCK_K, GRID_MN=grid_mn, NUM_XCDS=g.NUM_XCDS,
              GROUP_SIZE_M=gsm, ADD_BIAS=False, EVEN_M=M % bm == 0,
              EVEN_N=N % bn == 0, EVEN_K=K % (2 * g.BLOCK_K) == 0, num_warps=g.NUM_WARPS,
              schedule_hint=hint)
    if hints is not None and len(hints) == 3:
        kw.update(LOAD_CACHE=hints[0], LOAD_CACHE_B=hints[1], STORE_CACHE=hints[2])
    elif hints is not None:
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
    if variants:
        from timing_common import ablate
        info["variants"] = {v: ablate.launcher(kern, args, kw, (grid_mn, 1), v) for v in variants}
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


def make_square(K, M=4096, N=4096, device="cuda", dtype=torch.float16, hints=None, a=None, b=None, c=None,
                variants=()):
    """a (M, K), b (K, N) with K contiguous, c (M, N): tensors to use instead of fresh allocations.
    variants: names of timing_common.ablate variants; info["variants"][name] launches that variant
    on the same tensors."""
    v9 = _load_v9(hinted=hints is not None)
    if a is None:
        a = torch.randn((M, K), device=device, dtype=dtype)
    if b is None:
        b = torch.randn((N, K), device=device, dtype=dtype).T  # (K, N), K contiguous, as bench.py
    if c is None:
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
    if variants:
        from timing_common import ablate
        info["variants"] = {v: ablate.launcher(kern, args, kw, (grid_mn, 1), v) for v in variants}
    return launch, check, info


# ---------------------------------------------------------------------------------------
# instruction cache: straight-line code, the s_icache_inv flush, code copies
# ---------------------------------------------------------------------------------------
@triton.jit
def _memtime():
    """s_memtime: the shader-clock cycle counter."""
    return tl.inline_asm_elementwise("s_memtime $0\ns_waitcnt lgkmcnt(0)", "=s", [],
                                     dtype=tl.int64, is_pure=False, pack=1)


def _straight_body(n_inst):
    return "v_mov_b32_e32 $0, $1\n" + "v_add_u32_e32 $0, 1, $0\n" * (n_inst - 1)


@triton.jit
def straight_kernel(out_ptr, stamp_ptr, BODY: tl.constexpr, N: tl.constexpr):
    """BODY: N 4-byte VALU instructions in one dependent chain. Each program stores its start and
    end on the shader clock (s_memtime) and on the 100 MHz clock (s_memrealtime)."""
    c0 = _memtime()
    r0 = _realtime()
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.inline_asm_elementwise(BODY, "=v,v", [offs], dtype=tl.int32, is_pure=False, pack=1)
    tl.store(out_ptr + pid, tl.sum(x, axis=0))
    c1 = _memtime()
    r1 = _realtime()
    tl.store(stamp_ptr + 4 * pid, c0)
    tl.store(stamp_ptr + 4 * pid + 1, c1)
    tl.store(stamp_ptr + 4 * pid + 2, r0)
    tl.store(stamp_ptr + 4 * pid + 3, r1)


def make_straight(code_kb, waves_per_simd=1, device="cuda"):
    """About code_kb KB of straight-line VALU code; NUM_CUS x waves_per_simd workgroups of 4 waves.
    info["stamps"] (int64 [programs, 4]: memtime start, end, realtime start, end) holds the last
    dispatch's stamps; clock_mhz(stamps) gives the shader clock during it."""
    n_inst = code_kb * 1024 // 4
    nprog = NUM_CUS * waves_per_simd
    n = 256
    out = torch.empty(nprog, device=device, dtype=torch.int32)
    stamps = torch.zeros((nprog, 4), device=device, dtype=torch.int64)
    body = _straight_body(n_inst)

    def launch():
        return straight_kernel[(nprog,)](out, stamps, BODY=body, N=n, num_warps=4)

    def check():
        launch()
        torch.cuda.synchronize()
        ref = n * (n - 1) // 2 + n * (n_inst - 1)
        assert bool((out == ref).all()), (out[:4].tolist(), ref)

    info = dict(kernel="straight", name="straight_kernel", bytes=0, flops=0,
                size=f"{code_kb}KB_w{waves_per_simd}", code_kb=code_kb, grid=nprog, stamps=stamps,
                tensors=(out, stamps))
    return launch, check, info


def clock_mhz(stamps):
    """Shader clock over a dispatch from per-program stamps: median of cycles / (10 ns ticks)."""
    s = stamps.double()
    return float(((s[:, 1] - s[:, 0]) / (s[:, 3] - s[:, 2]) * 100.0).median())


@triton.jit
def icache_flush_kernel(x_ptr, never, ASM: tl.constexpr):
    """ASM is s_icache_inv plus 16 s_nop (the flush), or the 16 s_nop alone (its dummy)."""
    v = tl.inline_asm_elementwise(ASM, "=s", [], dtype=tl.int32, is_pure=False, pack=1)
    if never != 0:
        tl.store(x_ptr + tl.program_id(0), v)


ICACHE_FLUSH_WG_PER_CU = 60
_NOPS = "s_nop 0\n" * 16


def make_icache_flush(dummy=False, device="cuda"):
    """ck_tile's flush_icache: 60 one-wave workgroups per CU, each running s_icache_inv and 16
    s_nop, so that every CU pair's instruction cache is invalidated. dummy: the same kernel
    without s_icache_inv."""
    grid = NUM_CUS * ICACHE_FLUSH_WG_PER_CU
    x = torch.zeros(grid, device=device, dtype=torch.int32)
    asm = ("" if dummy else "s_icache_inv\n") + _NOPS + "s_mov_b32 $0, 0"

    def launch():
        return icache_flush_kernel[(grid,)](x, 0, ASM=asm, num_warps=1)

    info = dict(kernel="icache_dummy" if dummy else "icache_flush", name="icache_flush_kernel",
                bytes=0, flops=0, size="", grid=grid, tensors=(x,))
    return launch, (lambda: None), info


def copies(launches, n):
    """n launchers, launcher i running copy i of the same code object on data set i % len(launches)
    (`launches`: launch functions of one kernel, one per data set, each returning the
    CompiledKernel). Copy 0 is the one Triton loaded; the others are further loads of the same
    binary, each in its own 2 MiB code allocation. The copy is chosen by swapping the
    CompiledKernel's function handle before the launch."""
    from triton.runtime import driver
    ck = launches[0]()
    torch.cuda.synchronize()
    dev = driver.active.get_current_device()
    shared = getattr(ck.run, "shared", ck.metadata.shared)
    fns = [ck.function]
    for _ in range(n - 1):
        fns.append(driver.active.utils.load_binary(ck.name, ck.kernel, shared, dev)[1])

    def one(fn, launch):
        def go():
            ck.function = fn
            return launch()
        return go

    return [one(f, launches[i % len(launches)]) for i, f in enumerate(fns)]


def code_bytes(ck):
    """Size of the kernel's machine code (its symbol in the code object)."""
    import io
    from elftools.elf.elffile import ELFFile
    elf = ELFFile(io.BytesIO(ck.kernel))
    for sym in elf.get_section_by_name(".symtab").iter_symbols():
        if sym.name == ck.name and sym["st_info"]["type"] == "STT_FUNC":
            return int(sym["st_size"])
    return int(elf.get_section_by_name(".text").data_size)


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
