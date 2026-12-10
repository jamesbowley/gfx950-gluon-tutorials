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
"bfloat16"), and "fill", how the inputs are initialised (FILLS; default randn).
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


def copies(nbytes, min_copies=MIN_COPIES, cap=CAP):
    if nbytes < SMALL:
        return 1
    return min(cap, ring_rule._n(nbytes, min_copies))


FILLS = ("randn", "zeros", "ones", "trig", "uniform", "hpl")
EXTRA_FILLS = ("binary", "relu")  # blog_fills_sparse.py; not part of blog_fills.py's sweep


def fill(name, shape, dtype, how, device="cuda"):
    """A new tensor initialised as `how`: randn (normal), zeros, ones, trig (hipBLASLt's trig_float:
    sin of the element index for every tensor but B, cos for B), uniform (-1 to 1) or hpl (-0.5 to 0.5,
    hipBLASLt's hpl). Seed it first for the random ones."""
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
    raise ValueError(f"fill {how!r}, expected one of {FILLS + EXTRA_FILLS}")


def tensors_of(spec):
    """{name: (shape, dtype, filled)} of one dispatch of a stop_common.KERNELS entry."""
    if spec["kind"] in ("gemm", "square"):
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
                                   x=t["A"], w=t["B"], y=t["C"])
    if spec["kind"] == "square":
        return kernels.make_square(spec["K"], M=spec["M"], N=spec["N"], a=t["A"], b=t["B"].T, c=t["C"],
                                   variants=spec.get("variants", ()))
    return kernels.make_read(spec["nbytes"], x=t["x"], out=t["out"])


def build(spec, seed=0, min_copies=MIN_COPIES, cap=CAP, device="cuda"):
    """(launchers for one period, info). The first dispatch's result is checked. When the kernel has
    ablated variants (spec["variants"]), info["variant_launchers"][name] is their launchers on the
    same tensors, in the same order."""
    shapes = tensors_of(spec)
    how = spec.get("fill", "randn")
    nbytes = {k: math.prod(s) * torch.empty((), dtype=d).element_size() for k, (s, d, _) in shapes.items()}
    counts = {k: copies(nbytes[k], min_copies, cap) for k in shapes}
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
