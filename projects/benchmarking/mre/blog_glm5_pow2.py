"""Is a power-of-two K slow for the GLM-5 GEMM when its inputs stay in cache?

With one set of inputs replayed, K = 2048 ran slower than K = 2112 (blog_glm5_ksweep.py). At a power-of-two K
every row of A [64, K] and B [4096, K] is a power-of-two number of bytes apart, which can map rows onto the same
cache sets or memory channels. Padding the rows instead changes the kernel's load path (a strided view ran 2.4 to
2.9 times slower), so this test keeps contiguous tensors and looks for the same pattern at three powers of two.
One set of inputs per K, replayed, in one process with the paired blocks of blog_common (baseline k2048). Same
kernel, configuration and 256-workgroup grid throughout.

    ROCR_VISIBLE_DEVICES=4 PYTHONPATH=/home/jbowley/repos/aiter python3 blog_glm5_pow2.py --rounds 4 --block-s 4 \
        --out results/blog/glm5_pow2_dec17
"""

import blog_common as bc
import stop_common as sc

KS = (960, 1024, 1088, 1984, 2048, 2112, 4032, 4096, 4160)
CONDS = [f"k{k}" for k in KS]
GROUPS = {"glm5_pow2": dict(kernel="glm5_m64", conds=CONDS, baseline="k2048",
                            label="GLM-5 GEMM 64x4096xK, BF16, AITER FlyDSL, one set of inputs replayed.")}


def build(spec):
    conds = []
    for c in spec["conds"]:
        k = int(c[1:])
        ring, info = bc.kernel_cond(c, "glm5_m64", seed=spec["seed"], post_init=sc.flush_read, K=k)
        cond = bc.graph_cond(c, [ring.keep[0]], meta=dict(K=k, sets=1, kernel=info["name"], grid=info["grid"]))
        cond.keep = (cond.keep, ring.keep)
        conds.append(cond)
    return conds, dict(kernel="glm5_m64")


def extra(g, m, res):
    rows = []
    for lo, p2, hi in zip(KS[::3], KS[1::3], KS[2::3]):
        t = {k: res[f"k{k}"]["us"] for k in (lo, p2, hi)}
        line = t[lo] + (t[hi] - t[lo]) * (p2 - lo) / (hi - lo)
        rows.append([p2, f"{t[lo]:.3f}", f"{t[p2]:.3f}", f"{t[hi]:.3f}", f"{100 * (t[p2] / line - 1):+.2f}",
                     f"{100 * (t[lo] / t[p2] - 1):+.2f}"])
    return sc.md_table(["power-of-two K", "us at K - 64", "us at K", "us at K + 64",
                        "K against the straight line through its neighbours %", "K - 64 against K %"], rows) + [""]


if __name__ == "__main__":
    bc.main(__file__, "glm5_pow2", GROUPS, build, "GLM-5 one-set time at powers of two in K (MI355X)",
            intro=["All conditions in one process, interleaved in shuffled rounds of blocks after a warm-up on the mix."],
            label="condition", extra=extra)
