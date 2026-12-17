"""Blog sweep, mistake 8 (and 2): what do_bench and its cache flush report, against the recipe.

Per kernel, in one process with the paired-block protocol of blog_common (each block of a do_bench method
is as many back-to-back calls as fit in it; every per-kernel time they return is kept):
  recipe              the kernel's per-tensor rotating ring as a graph of at least 4 ms, an event after
                      every replay (baseline)
  dobench             triton.testing.do_bench as shipped: one set of inputs, and before every timed launch
                      its flush, a 256 MB cache.zero_() (a write)
  dobench_readflush   the same, with the flush replaced by a read (512 MiB by default)
  dobench_noflush     the same, with no flush (the inputs stay in cache)
  cudagraph           triton.testing.do_bench_cudagraph (no flush; one set of inputs)
Every do_bench method times each kernel with its own event pair, launched from the host one at a time.

    HIP_VISIBLE_DEVICES=6 python3 blog_dobench.py          # ~15 min -> results/blog/dobench/
    python3 blog_dobench.py --summary
"""

import contextlib

import blog_common as bc
import stop_common as sc

METHODS = ["recipe", "dobench", "dobench_readflush", "dobench_noflush", "cudagraph"]
GROUPS = {k: dict(kernel=k, conds=METHODS, baseline="recipe", label=sc.KERNELS[k]["label"] + ".")
          for k in ("gemm_pb", "skinny64", "read64", "gemm_short", "skinny64_bf16", "gemm_pb_bf16")}


def add_read_flush_arg(parser):
    parser.add_argument("--read-flush-mib", type=int, default=sc.FLUSH_BYTES // sc.MIB,
                        help="read size when replacing do_bench's per-call write flush")


def read_flush_spec(spec, args):
    if args.read_flush_mib <= 0:
        raise SystemExit("--read-flush-mib must be positive")
    return dict(spec, read_flush_mib=args.read_flush_mib)


@contextlib.contextmanager
def flush_as(how, read_launch):
    import triton
    d = triton.runtime.driver.active
    had = "clear_cache" in vars(d)
    old = d.clear_cache
    if how == "read":
        d.clear_cache = lambda cache: read_launch()
    elif how == "none":
        d.clear_cache = lambda cache: None
    try:
        yield
    finally:
        if had:
            d.clear_cache = old
        else:
            vars(d).pop("clear_cache", None)


def build(spec):
    import triton.testing as tt
    from timing_common import kernels
    g = GROUPS[spec["group"]]
    recipe, info = bc.kernel_cond("recipe", g["kernel"], seed=spec["seed"])
    one = recipe.keep[0]
    read_mib = spec.get("read_flush_mib", sc.FLUSH_BYTES // sc.MIB)
    read_launch, _, rinfo = kernels.make_read(read_mib * sc.MIB)
    conds = []
    for c in spec["conds"]:
        if c == "recipe":
            conds.append(recipe)
            continue
        if c == "cudagraph":
            call = lambda: tt.do_bench_cudagraph(one, return_mode="all")
        else:
            how = dict(dobench="zero", dobench_readflush="read", dobench_noflush="none")[c]

            def call(how=how):
                with flush_as(how, read_launch):
                    return tt.do_bench(one, return_mode="all")
        conds.append(bc.Cond(c, call=call, n=1, meta=dict(kernel=g["kernel"], method=c), keep=(recipe.keep, rinfo)))
    return conds, dict(kernel=g["kernel"], flops=info.get("flops", 0), bytes=info["bytes"],
                       read_flush_mib=read_mib)


def extra(g, m, res):
    flops, nbytes = m.get("flops", 0), m["bytes"]
    baseline = "recipe" if "recipe" in res else next(iter(res))
    rows = []
    for c, d in res.items():
        rate = f"{flops / d['us'] / 1e6:.0f} TFLOPS" if flops else f"{nbytes / d['us'] / 1e6:.2f} TB/s"
        rows.append([c, f"{d['us']:.3f}", rate, "baseline" if c == baseline else f"{d['us_vs_base_pct']:+.2f}",
                     f"{d['clk_mhz']:.0f}", f"{d['socket_w']:.0f}", f"{d['ppt']:.2f}"])
    return (
        [f"Per-call read flush: {m.get('read_flush_mib', sc.FLUSH_BYTES // sc.MIB)} MiB.", ""]
        + sc.md_table(["method", "us", "rate", f"vs {baseline} %", "clock MHz", "socket W", "PPT"], rows) + [""]
    )


if __name__ == "__main__":
    bc.main(__file__, "dobench", GROUPS, build, "do_bench and its cache flush against the recipe (MI355X)",
            intro=["do_bench's times are per kernel (one event pair each); the recipe's are the event span of a 4 ms "
                   "graph replay divided by its dispatches."], label="method", extra=extra,
            add_args=add_read_flush_arg, spec_hook=read_flush_spec)
