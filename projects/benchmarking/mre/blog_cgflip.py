"""Blog sweep, follow-up of blog_dobench.py: does do_bench's writing flush make .cg loads look better?

do_bench writes its 256 MB flush before every call. On MI355X a kernel whose loads install lines in the
last-level cache evicts the flush's dirty lines and pays for their write-back; .cg loads install almost
nothing, so they pay less. If .cg also loses reuse that default loads keep (rot_gemm.py's square GEMMs read
2.7 to 3.3 times their data from HBM with .cg), it can be slower in a real run and still win under do_bench.
This looks for GEMM shapes where it does.

Per shape, one process, the paired-block protocol of blog_common, every condition on the same AITER kernel
(the hinted copy, so default and .cg differ only in LOAD_CACHE):
  recipe_def, recipe_cg          the per-tensor rotating ring as a graph of at least 4 ms (baseline: recipe_def)
  dobench_def, dobench_cg        triton.testing.do_bench as shipped (one set of inputs, a 256 MB cache.zero_())
  readflush_def, readflush_cg    the same with the flush replaced by a read (512 MiB by default)
HBM bytes per dispatch (recipe only): the firmware's DRAM rate times the time per dispatch.

    HIP_VISIBLE_DEVICES=0 python3 blog_cgflip.py --groups sq2048     # about 5 min a shape -> results/blog/cgflip/
    python3 blog_cgflip.py --summary
"""

import blog_common as bc
import stop_common as sc
from blog_dobench import add_read_flush_arg, flush_as, read_flush_spec

SHAPES = {
    "pb": (4096, 4096, 8192, (256, 256)),
    "sq6144": (4096, 4096, 6144, (256, 256)),
    "sq2048": (4096, 4096, 2048, (256, 256)),
    "m1024": (1024, 16384, 8192, (256, 256)),
    "m512": (512, 32768, 8192, (256, 256)),
    "m256": (256, 32768, 8192, (128, 256)),
    "m128": (128, 65536, 8192, (64, 256)),
}
HINTS = {"def": ("", ""), "cg": (".cg", "")}
CONDS = [f"{m}_{h}" for m in ("recipe", "dobench", "readflush") for h in HINTS]

BF16_SHAPES = ("m512",)

for _s, (_M, _N, _K, _t) in SHAPES.items():
    sc.KERNELS["cgflip_" + _s] = dict(kind="gemm", M=_M, N=_N, K=_K, tile=_t,
                                      label=f"GEMM {_M}x{_N}x{_K}, {_t[0]}x{_t[1]} tile")
for _s in BF16_SHAPES:
    sc.KERNELS[f"cgflip_{_s}_bf16"] = dict(sc.KERNELS["cgflip_" + _s], dtype="bfloat16",
                                           label=sc.KERNELS["cgflip_" + _s]["label"] + ", BF16")
GROUPS = {s: dict(kernel="cgflip_" + s, conds=CONDS, baseline="recipe_def", label=sc.KERNELS["cgflip_" + s]["label"] + ".")
          for s in [*SHAPES, *(f"{b}_bf16" for b in BF16_SHAPES)]}


def build(spec):
    import triton.testing as tt
    from timing_common import kernels
    g = GROUPS[spec["group"]]
    rings, infos = {}, {}
    for h, hints in HINTS.items():
        rings[h], infos[h] = bc.kernel_cond(f"recipe_{h}", g["kernel"], seed=spec["seed"], hints=hints)
    read_mib = spec.get("read_flush_mib", sc.FLUSH_BYTES // sc.MIB)
    read_launch, _, rinfo = kernels.make_read(read_mib * sc.MIB)
    conds = []
    for c in spec["conds"]:
        method, h = c.split("_")
        if method == "recipe":
            conds.append(rings[h])
            continue
        one = rings[h].keep[0]
        how = dict(dobench="zero", readflush="read")[method]

        def call(how=how, one=one):
            with flush_as(how, read_launch):
                return tt.do_bench(one, return_mode="all")
        conds.append(bc.Cond(c, call=call, n=1, meta=dict(kernel=g["kernel"], method=method, hint=h),
                             keep=(rings[h].keep, rinfo)))
    return conds, dict(kernel=g["kernel"], flops=infos["def"].get("flops", 0), bytes=infos["def"]["bytes"],
                       read_flush_mib=read_mib)


def extra(g, m, res):
    d_bytes = m["bytes"]
    rows = []
    for method in ("recipe", "dobench", "readflush"):
        a, b = res.get(f"{method}_def"), res.get(f"{method}_cg")
        if not a or not b:
            continue
        hbm = lambda d: d.get("dram_gbps", float("nan")) * d["us"] * 1e3 / d_bytes
        rows.append([method, f"{a['us']:.3f}", f"{b['us']:.3f}", f"{100 * (b['us'] / a['us'] - 1):+.2f}",
                     f"{hbm(a):.2f}" if method == "recipe" else "", f"{hbm(b):.2f}" if method == "recipe" else "",
                     f"{a['clk_mhz']:.0f} / {b['clk_mhz']:.0f}"])
    return ([f"Per-call read flush: {m.get('read_flush_mib', sc.FLUSH_BYTES // sc.MIB)} MiB.", "",
             "**.cg against default loads, by method.** HBM/D: HBM bytes per dispatch over the bytes the kernel "
             "touches (recipe only; under do_bench the flush's own traffic is in the counter).", ""]
            + sc.md_table(["method", "default us", ".cg us", ".cg vs default %", "HBM/D default", "HBM/D .cg",
                           "clock MHz default / .cg"], rows) + [""])


if __name__ == "__main__":
    bc.main(__file__, "cgflip", GROUPS, build, "Does do_bench's writing flush favour .cg loads? (MI355X)",
            intro=["do_bench's times are per kernel (one event pair each); the recipe's are the event span of a 4 ms "
                   "graph replay divided by its dispatches. Every condition runs AITER's kernel with LOAD_CACHE set "
                   "('' for default, '.cg')."], label="condition", extra=extra,
            add_args=add_read_flush_arg, spec_hook=read_flush_spec)
