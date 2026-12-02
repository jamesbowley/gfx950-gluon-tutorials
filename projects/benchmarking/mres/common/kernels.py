"""The test kernels, with every tensor passed in, so a caller can rotate each one on its own (trimmed
copy of mre/timing_common/kernels.py and hinted.py).

  read      a streaming read of x (fp32), one partial sum per workgroup into out; CACHE is the
            loads' cache modifier ("" default, ".cg" non-temporal)
  gemm      AITER's gfx950 Gluon a16w16 kernel, y = x @ w.T, patched so that the loads of x (A), the
            loads of w (B) and the stores of y (C) each take a cache modifier

AITER is not installed as a package; its kernel file is loaded by path from $AITER_REPO (default:
a checkout next to this repository). The patched copy is written to common/_gen/, because Gluon
reads the kernel source from its file.
"""

import importlib.util
import os
import re
import sys
import types

import torch
import triton
import triton.language as tl

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
AITER_REPO = os.environ.get("AITER_REPO", os.path.join(os.path.dirname(REPO), "aiter"))
AITER_GEMM = os.path.join(AITER_REPO, "aiter/ops/triton/_gluon_kernels/gfx950/gemm/basic/gemm_a16w16.py")
GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_gen")
NUM_CUS = 256


# --- read ---------------------------------------------------------------------------------------

@triton.jit
def read_kernel(x_ptr, out_ptr, n_elem, BLOCK: tl.constexpr, NPROG: tl.constexpr, CACHE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid * BLOCK, n_elem, NPROG * BLOCK):
        acc += tl.load(x_ptr + start + offs, cache_modifier=CACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


READ_BLOCK, READ_NPROG = 4096, NUM_CUS * 4


def read_tensors(nbytes, device="cuda"):
    n = nbytes // 4 // READ_BLOCK * READ_BLOCK
    return dict(x=torch.randn(n, device=device), out=torch.empty(READ_NPROG, device=device))


def read_launch(t, cache):
    x, out = t["x"], t["out"]
    return lambda: read_kernel[(READ_NPROG,)](x, out, x.numel(), BLOCK=READ_BLOCK, NPROG=READ_NPROG, CACHE=cache,
                                              num_warps=4)


def read_check(t, cache):
    read_launch(t, cache)()
    torch.cuda.synchronize()
    ref, got = t["x"].double().sum().item(), t["out"].double().sum().item()
    assert abs(got - ref) <= 1e-3 * max(1.0, abs(ref)) + 1e-2 * t["x"].numel() ** 0.5, (got, ref)


# --- gemm ---------------------------------------------------------------------------------------

def _close_paren(src, i):
    depth = 0
    for j in range(i, len(src)):
        depth += {"(": 1, ")": -1}.get(src[j], 0)
        if depth == 0:
            return j
    raise ValueError("unbalanced")


def _add_kwarg(src, call, kwarg):
    out, pos, n = [], 0, 0
    for m in re.finditer(re.escape(call) + r"\(", src):
        j = _close_paren(src, m.end() - 1)
        body = src[pos:j].rstrip()
        out.append(body + (" " if body.endswith(",") else ", ") + kwarg(src[m.end():j]))
        pos = j
        n += 1
    out.append(src[pos:])
    return "".join(out), n


def _patch(src, kernel_name):
    """Adds LOAD_CACHE (loads of A), LOAD_CACHE_B (loads into the B buffers) and STORE_CACHE after
    GROUP_SIZE_M, and passes them to every buffer_load_to_shared and buffer_store."""
    i = src.index(f"def {kernel_name}(")
    j = src.index("GROUP_SIZE_M: gl.constexpr,", i) + len("GROUP_SIZE_M: gl.constexpr,")
    src = src[:j] + " LOAD_CACHE: gl.constexpr, STORE_CACHE: gl.constexpr, LOAD_CACHE_B: gl.constexpr," + src[j:]
    src, nl = _add_kwarg(src, "buffer_load_to_shared",
                         lambda call: "cache_modifier=LOAD_CACHE_B" if "smemB" in call else "cache_modifier=LOAD_CACHE")
    src, ns = _add_kwarg(src, "buffer_store", lambda call: "cache=STORE_CACHE")
    assert nl > 0 and ns > 0, (nl, ns)
    return src


def _aiter():
    name = "mres_aiter_gemm_a16w16_hinted"
    if name in sys.modules:
        return sys.modules[name]
    for n in ["aiter", "aiter.ops", "aiter.ops.triton", "aiter.ops.triton.utils",
              "aiter.ops.triton.utils.gemm_config_utils"]:
        sys.modules.setdefault(n, types.ModuleType(n))
    cfg = sys.modules["aiter.ops.triton.utils.gemm_config_utils"]

    def _unavailable(*a, **k):
        raise RuntimeError("tile config lookup is not available; pass tile=(BM, BN)")

    cfg.get_gemm_config = getattr(cfg, "get_gemm_config", _unavailable)
    cfg.pick_gemm_tile = getattr(cfg, "pick_gemm_tile", _unavailable)
    os.makedirs(GEN, exist_ok=True)
    src = _patch(open(AITER_GEMM).read(), "_gemm_a16w16_compute_bound_kernel")
    path = os.path.join(GEN, "gemm_a16w16_hinted.py")
    if not os.path.exists(path) or open(path).read() != src:
        with open(path, "w") as f:
            f.write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def gemm_tensors(M, N, K, device="cuda", dtype=torch.float16):
    return dict(A=torch.randn((M, K), device=device, dtype=dtype), B=torch.randn((N, K), device=device, dtype=dtype),
                C=torch.empty((M, N), device=device, dtype=dtype))


def gemm_launch(t, tile, hints):
    """t: dict A (M, K), B (N, K), C (M, N); hints: cache modifiers for (loads of A, loads of B, stores of C)."""
    g = _aiter()
    x, w, y = t["A"], t["B"], t["C"]
    (M, K), N = x.shape, w.shape[0]
    reason = g.unsupported_reason(M, N, K, x, w, tile=tile)
    assert reason is None, reason
    b = w.T
    bm, bn = tile
    grid_mn = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    args = (x, b, y, None, M, N, K, x.stride(0), x.stride(1), b.stride(0), b.stride(1), y.stride(0), y.stride(1))
    kw = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=g.BLOCK_K, GRID_MN=grid_mn, NUM_XCDS=g.NUM_XCDS,
              GROUP_SIZE_M=g.GROUP_SIZE_M, ADD_BIAS=False, EVEN_M=M % bm == 0, EVEN_N=N % bn == 0,
              EVEN_K=K % (2 * g.BLOCK_K) == 0, num_warps=g.NUM_WARPS, schedule_hint=g.schedule_hint(),
              LOAD_CACHE=hints[0], LOAD_CACHE_B=hints[1], STORE_CACHE=hints[2])
    kern = g._gemm_a16w16_compute_bound_kernel
    return lambda: kern[(grid_mn, 1)](*args, **kw)


def gemm_check(t, tile, hints):
    gemm_launch(t, tile, hints)()
    torch.cuda.synchronize()
    ref = t["A"].float() @ t["B"].float().T
    err = (t["C"].float() - ref).abs().max().item()
    assert err <= 0.02 * ref.abs().max().item() + 0.5, err
