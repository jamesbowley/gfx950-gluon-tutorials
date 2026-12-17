"""Per-tensor rotating buffers for the timing scripts (stop_common.build).

Every tensor of at least SMALL bytes has its own separately allocated copies, by the rule that needs
no cache hints (ring_rule.rule_a; "approach 2" of mres/mre_rotation_rule.py): n = the smallest power
of two with (n - 1) x s >= 512 MiB, where s is the tensor's bytes per dispatch, raised to MIN_COPIES
and capped at CAP. Each tensor's own copies make the 512 MiB gap of installing traffic, so it holds
whatever the cache modifiers are: .cg and .cs tensors need no special case.

Dispatch j uses copy j % n of every tensor. All counts are powers of two, so one period is max n
dispatches and is a whole number of periods of every tensor; graph_time.size_graph rounds the graph
to whole periods.

MIN_COPIES averages the speed of the separate allocations (stopping_method.md, stage 3). Tensors
under SMALL (the read's 4 KiB of partial sums) keep one copy: rotating that output over 2048 copies
left more of a .cg read in L2, not less (rotating_buffer_issue_update.md), and would make the period
2048 dispatches long.

Spec keys besides stop_common.KERNELS': kind "square" (the tutorial's v9 kernel, 256x256 tile, with
spec["variants"]: ablated copies of its code, timing_common.ablate), "dtype" ("float16" or
"bfloat16"), "fill", how the inputs are initialised (FILLS; default randn), "rotate_small": rotate
tensors under SMALL as well, and "fixed": names of tensors that keep one copy whatever their size
(blog_warm's per-tensor traffic split).
"""

import math

import torch

from timing_common import kernels, ring_rule

MIB = ring_rule.MIB
SMALL = 1 * MIB
MIN_COPIES = 32
CAP = 2048
RULE = (f"per tensor: n = pow2(ceil(512 MiB / s) + 1), at least {MIN_COPIES}, at most {CAP}; "
        f"one copy under {SMALL // MIB} MiB")


def copies(nbytes, min_copies=MIN_COPIES, cap=CAP, small=SMALL):
    if nbytes < small:
        return 1
    return min(cap, ring_rule._n(nbytes, min_copies))


FILLS = ("randn", "zeros", "ones", "trig", "uniform", "hpl")
EXTRA_FILLS = ("binary", "relu")  # blog_fills_sparse.py; not part of blog_fills.py's sweep
# blog_fills_model.py: activation statistics of real layers, and the padding rows of a ragged (MoE) GEMM
RELU_SHIFT = dict(relu90=1.2815516, relu97=1.8807936)   # the normal quantiles that leave 10% and 3% nonzero
RELU2_SHIFT = dict(relu2_50=0.0, relu2_90=1.2815516)    # squared ReLU (Nemotron-H, Nemotron-4), same zeros
PAD_FRAC = dict(pad25z=0.25, pad50z=0.5, pad25r=0.25, pad50r=0.5)
PAD_ROWS = 256   # gemm_pb's tile height: the padding is the last rows of every tile, as at an expert's end
MODEL_FILLS = tuple(RELU_SHIFT) + tuple(RELU2_SHIFT) + ("swiglu",) + tuple(PAD_FRAC)


def fill(name, shape, dtype, how, device="cuda"):
    """A new tensor initialised as `how`: randn (normal), zeros, ones, trig (hipBLASLt's trig_float:
    sin of the element index for every tensor but B, cos for B), uniform (-1 to 1) or hpl (-0.5 to 0.5,
    hipBLASLt's hpl). Seed it first for the random ones. "a/b" fills A as a and every other tensor as b."""
    if "/" in how:
        how = how.split("/")[0 if name == "A" else 1]
    if how in RELU_SHIFT:   # a ReLU whose pre-activations sit below zero, as in a trained network
        return (torch.randn(shape, device=device, dtype=torch.float32) - RELU_SHIFT[how]).clamp_(min=0).to(dtype)
    if how in RELU2_SHIFT:
        return (torch.randn(shape, device=device, dtype=torch.float32) - RELU2_SHIFT[how]).clamp_(min=0).square_().to(dtype)
    if how == "swiglu":     # silu(gate) * up on normal pre-activations: few exact zeros, many small values
        g, u = torch.randn((2, *shape), device=device, dtype=torch.float32)
        return (torch.nn.functional.silu(g) * u).to(dtype)
    if how in PAD_FRAC:     # z: padding rows read as zeros (masked loads); r: they repeat the tile's first rows
        x = torch.randn(shape, device=device, dtype=dtype)
        t = x.view(-1, PAD_ROWS, shape[-1])
        v = PAD_ROWS - int(PAD_ROWS * PAD_FRAC[how])
        if how.endswith("z"):
            t[:, v:].zero_()
        else:
            t[:, v:].copy_(t[:, :PAD_ROWS - v])
        return x
    if how == "randn":
        return torch.randn(shape, device=device, dtype=dtype)
    if how == "zeros":
        return torch.zeros(shape, device=device, dtype=dtype)
    if how == "ones":
        return torch.ones(shape, device=device, dtype=dtype)
    if how == "trig":
        i = torch.arange(math.prod(shape), device=device, dtype=torch.float32)
        return (torch.cos(i) if name == "B" else torch.sin(i)).reshape(shape).to(dtype)
    if how in ("uniform", "hpl"):
        h = 1.0 if how == "uniform" else 0.5
        return torch.empty(shape, device=device, dtype=dtype).uniform_(-h, h)
    if how == "binary":  # each element 0 or 1 at random
        return torch.randint(0, 2, shape, device=device).to(dtype)
    if how == "relu":    # normal with the negatives set to zero, as after a ReLU (about half zeros)
        return torch.randn(shape, device=device, dtype=dtype).clamp_(min=0)
    raise ValueError(f"fill {how!r}, expected one of {FILLS + EXTRA_FILLS + MODEL_FILLS}")


def tensors_of(spec):
    """{name: (shape, dtype, filled)} of one dispatch of a stop_common.KERNELS entry."""
    if spec["kind"] in ("gemm", "square", "flydsl_gemm"):
        M, N, K = spec["M"], spec["N"], spec["K"]
        dt = getattr(torch, spec.get("dtype", "float16"))
        return dict(A=((M, K), dt, True), B=((N, K), dt, True), C=((M, N), dt, False))
    block, prog = 4096, kernels.NUM_CUS * 4
    n = spec["nbytes"] // 4 // block * block
    return dict(x=((n,), torch.float32, True), out=((prog,), torch.float32, False))


def launch_of(spec, t):
    """(launch, check, info) of one dispatch on the tensors t."""
    if spec["kind"] == "gemm":
        return kernels.make_skinny(spec["K"], M=spec["M"], N=spec["N"], tile=spec["tile"], hints=spec.get("hints"),
                                   x=t["A"], w=t["B"], y=t["C"], variants=spec.get("variants", ()),
                                   masked=spec.get("masked", False))
    if spec["kind"] == "square":
        return kernels.make_square(spec["K"], M=spec["M"], N=spec["N"], a=t["A"], b=t["B"].T, c=t["C"],
                                   variants=spec.get("variants", ()))
    if spec["kind"] == "flydsl_gemm":
        from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm
        from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950 import (
            GEMM_A16W16_DTYPE_BF16,
            make_gemm_a16w16_gfx950_kernel_name,
            make_gemm_a16w16_gfx950_param,
        )

        a, b, y = t["A"], t["B"], t["C"]
        cfg = spec["config"]
        assert a.dtype == b.dtype == y.dtype == torch.bfloat16
        param = make_gemm_a16w16_gfx950_param(
            **cfg, a_is_transposed=False, b_is_transposed=True, has_bias=False,
            in_dtype_id=GEMM_A16W16_DTYPE_BF16, out_dtype_id=GEMM_A16W16_DTYPE_BF16,
            use_half_tile_interleaved=False,
        )
        name = make_gemm_a16w16_gfx950_kernel_name(param)

        def launch():
            return flydsl_hgemm(a, b, out=y, **cfg)

        def check():
            y.fill_(float("nan"))
            launch()
            ref = a.float() @ b.float().T
            torch.testing.assert_close(y.float(), ref, rtol=0.02, atol=0.75)
            relative_l2 = ((y.float() - ref).norm() / ref.norm()).item()
            assert relative_l2 < 0.005, relative_l2

        m, k = a.shape
        n = b.shape[0]
        grid = math.ceil(m / cfg["block_m"]) * math.ceil(n / cfg["block_n"]) * cfg["split_k"]
        return launch, check, dict(kernel="flydsl_gemm", name=name, grid=grid, flops=2 * m * n * k,
                                   bytes=sum(v.numel() * v.element_size() for v in (a, b, y)),
                                   dtype=str(a.dtype), config=cfg, tensors=(a, b, y))
    return kernels.make_read(spec["nbytes"], x=t["x"], out=t["out"])


def build(spec, seed=0, min_copies=MIN_COPIES, cap=CAP, device="cuda"):
    """(launchers for one period, info). The first dispatch's result is checked. When the kernel has
    ablated variants (spec["variants"]), info["variant_launchers"][name] is their launchers on the
    same tensors, in the same order."""
    shapes = tensors_of(spec)
    how = spec.get("fill", "randn")
    nbytes = {k: math.prod(s) * torch.empty((), dtype=d).element_size() for k, (s, d, _) in shapes.items()}
    small = 0 if spec.get("rotate_small") else SMALL
    fixed = set(spec.get("fixed", ()))
    assert fixed <= set(shapes), f"fixed {sorted(fixed)} not all in {list(shapes)}"
    counts = {k: 1 if k in fixed else copies(nbytes[k], min_copies, cap, small) for k in shapes}
    made = {k: 0 for k in shapes}

    def alloc(name):
        shape, dtype, filled = shapes[name]
        torch.manual_seed(1_000_003 * seed + 1009 * list(shapes).index(name) + made[name])
        made[name] += 1
        return fill(name, shape, dtype, how, device) if filled else torch.empty(shape, device=device, dtype=dtype)

    infos, variant_launchers = [], {}

    def make_launch(t):
        launch, check, inf = launch_of(spec, t)
        if not infos:
            check()
            infos.append(inf)
        for name, f in inf.get("variants", {}).items():
            variant_launchers.setdefault(name, []).append(f)
        return launch

    launchers, cp = ring_rule.build(counts, alloc, make_launch)
    torch.cuda.synchronize()
    inf = {k: v for k, v in infos[0].items() if k not in ("tensors", "variants")}
    inf.update(rule="per_tensor", rule_text=RULE, copies=counts, tensor_bytes=nbytes, period=len(launchers),
               ring_bytes=sum(counts[k] * nbytes[k] for k in shapes), fill=how, min_copies=min_copies,
               data_ptrs={k: [int(x.data_ptr()) for x in v] for k, v in cp.items()})
    if variant_launchers:
        inf["variant_launchers"] = variant_launchers
    return launchers, inf
