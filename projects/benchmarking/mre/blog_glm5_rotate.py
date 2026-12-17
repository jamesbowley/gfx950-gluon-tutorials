"""Does rotating GLM-5's small tensors change its reference time?

The reference rotates only tensors of 1 MiB or more (timing_common.rotation.SMALL), so for the GLM-5 GEMM
(64x4096x2048, BF16) only the 16 MiB weights rotate and the activations (256 KiB) and output (512 KiB) keep one
copy. Per process, with the paired-block protocol of blog_common (baseline "weights"):
  weights   the reference ring: weights rotate, activations and output one copy each
  all       every tensor rotates by the same rule (rotate_small), 512 MiB between uses of each copy

    ROCR_VISIBLE_DEVICES=7 PYTHONPATH=/home/jbowley/repos/aiter python3 blog_glm5_rotate.py --rounds 4 --block-s 5 \
        --out results/blog/glm5_rotate_dec16
"""

import blog_common as bc
import stop_common as sc

GROUPS = {"glm5_m64": dict(kernel="glm5_m64", conds=["weights", "all"], baseline="weights",
                           label="GLM-5 GEMM 64x4096x2048, BF16, AITER FlyDSL: only the weights rotate (weights) "
                                 "or every tensor rotates (all).")}


def build(spec):
    conds, rings = [], {}
    for c in spec["conds"]:
        cond, info = bc.kernel_cond(c, "glm5_m64", seed=spec["seed"], post_init=sc.flush_read,
                                    **(dict(rotate_small=True) if c == "all" else {}))
        conds.append(cond)
        rings[c] = dict(copies=info["copies"], period=info["period"], ring_bytes=info["ring_bytes"])
    return conds, dict(kernel="glm5_m64", rings=rings)


def extra(g, m, res):
    rows = [[c, f"{d['us']:.3f}", "baseline" if c == "weights" else f"{d['us_vs_base_pct']:+.2f} ({d['us_vs_base_ci']:.2f})",
             f"{d['dram_gbps']:.0f}", f"{d['clk_mhz']:.0f}", f"{d['socket_w']:.0f}", f"{d['ppt']:.2f}"]
            for c, d in res.items()]
    return sc.md_table(["condition", "us", "vs weights % (95%)", "HBM GB/s", "clock MHz", "socket W", "PPT"], rows) + \
        ["", f"Rings: {m.get('rings')}", ""]


if __name__ == "__main__":
    bc.main(__file__, "glm5_rotate", GROUPS, build, "Rotating GLM-5's small tensors (MI355X)",
            intro=["Both rings in one process, interleaved in shuffled rounds of paired blocks after a warm-up."],
            label="condition", extra=extra)
