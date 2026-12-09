"""Blog sweep, mistake 1 (claim R1b): how much a warm cache flatters each kind of kernel.

Per kernel, in one process with the paired-block protocol of blog_common (baseline rotating):
  rotating   the per-tensor rotating ring (512 MiB between two uses of a copy) as a 4 ms graph
  one_set    the same graph shape on the ring's first set of buffers only, so from the second dispatch on its
             data can come from the caches
The firmware's HBM traffic per dispatch shows where the data came from.

    HIP_VISIBLE_DEVICES=7 python3 blog_warm.py          # ~6 min -> results/blog/warm/
    python3 blog_warm.py --summary
"""

import blog_common as bc
import stop_common as sc

KERNELS = ["gemm_pb", "gemm_lp", "read64"]
GROUPS = {k: dict(kernel=k, conds=["rotating", "one_set"], baseline="rotating", label=sc.KERNELS[k]["label"] + ".")
          for k in KERNELS}


def build(spec):
    k = spec["group"]
    rot, info = bc.kernel_cond("rotating", k, seed=spec["seed"])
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
            intro=["one_set replays the same graph on one set of buffers. HBM bytes per dispatch over the bytes the "
                   "kernel moves: about 1 when every byte comes from HBM, lower when the caches serve it."],
            label="condition", extra=extra)
