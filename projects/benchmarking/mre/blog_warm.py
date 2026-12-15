"""Blog sweep, mistake 1 (claim R1b): how much a warm cache flatters each kind of kernel.

Per kernel, in one process with the paired-block protocol of blog_common (baseline rotating):
  rotating   the per-tensor rotating ring (512 MiB between two uses of a copy) as a 4 ms graph
  one_set    a separately sized graph on the ring's first set of buffers only
Estimate HBM bytes per dispatch from the firmware's bandwidth and the event time per dispatch.

    HIP_VISIBLE_DEVICES=7 python3 blog_warm.py          # ~6 min -> results/blog/warm/
    python3 blog_warm.py --summary
"""

import blog_common as bc
import stop_common as sc

KERNELS = ["gemm_pb", "gemm_lp", "read64"]
GROUPS = {k: dict(kernel=k, conds=["rotating", "one_set"], baseline="rotating", label=bc.kernel_spec(k)["label"] + ".")
          for k in [*KERNELS, *bc.MODEL_KERNELS]}
GROUPS["read1m"] = dict(GROUPS["read64"], label="1 MiB read.", overrides=dict(nbytes=sc.MIB))


def build(spec):
    k = spec["group"]
    post_init = sc.flush_read if k in bc.MODEL_KERNELS else None
    group = GROUPS[k]
    rot, info = bc.kernel_cond("rotating", group["kernel"], seed=spec["seed"], post_init=post_init,
                               **group.get("overrides", {}))
    rot.meta["kernel"] = k
    conds = []
    for c in spec["conds"]:
        if c == "rotating":
            conds.append(rot)
        else:
            one = bc.graph_cond("one_set", [rot.keep[0]], meta=dict(kernel=k, sets=1))
            one.keep = (one.keep, rot.keep)
            conds.append(one)
    return conds, dict(kernel=k, bytes=info["bytes"])


def extra(g, m, res):
    rows = []
    for c, d in res.items():
        hbm = d["dram_gbps"] * 1e3 * d["us"] / m["bytes"]
        rows.append([c, f"{d['us']:.3f}", "baseline" if c == "rotating" else f"{d['us_vs_base_pct']:+.2f}",
                     f"{hbm:.3f}", f"{d['clk_mhz']:.0f}", f"{d['socket_w']:.0f}", f"{d['ppt']:.2f}"])
    return sc.md_table(["condition", "us", "vs rotating %", "HBM bytes per dispatch / bytes it moves", "clock MHz",
                        "socket W", "PPT"], rows) + [""]


if __name__ == "__main__":
    bc.main(__file__, "warm", GROUPS, build, "A warm cache against a rotating ring (MI355X)",
            intro=["one_set replays on the first set of buffers. Estimated HBM bytes per dispatch are the measured "
                   "GPU-wide HBM bandwidth times the mean time per dispatch, not a per-kernel counter."],
            label="condition", extra=extra, add_args=lambda p: p.set_defaults(groups=",".join(KERNELS)))
