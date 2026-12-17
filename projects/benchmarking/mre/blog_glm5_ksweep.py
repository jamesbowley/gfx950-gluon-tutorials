"""How does the GLM-5 GEMM's time scale with K, with its weights from HBM and with its data left in cache?

In the known-change test, do_bench_cudagraph (one set of inputs, replayed) reported 7.6% less time for K = 1984
than for K = 2048 (3.1% less work), and the reference (weights rotated) 2.9%. Under time = F + c*K with F >= 0 no
change can exceed 3.125%, so one-set time is not linear in K somewhere between the two. Per K (all multiples of
the 64-wide K tile; the same compiled kernel and 256-workgroup grid), in one process with the paired-block
protocol of blog_common:
  rot_K    the reference ring: weights rotate, so they come from HBM every launch
  one_K    the ring's first set replayed: weights, activations and output can stay in L2 and the MALL
  pair_K   one set, each launch followed by a 64 MiB read (8 MiB per compute die, twice its 4 MB L2) that leaves
           the 256 MiB MALL holding the GEMM's 16 MiB; time per GEMM = pair time - the read's own (read_alone)
If one_K steps between 1984 and 2048 while rot_K and pair_K stay close to linear, the step is in L2.

    ROCR_VISIBLE_DEVICES=4 PYTHONPATH=/home/jbowley/repos/aiter python3 blog_glm5_ksweep.py --rounds 4 --block-s 4 \
        --out results/blog/glm5_ksweep_dec17
"""

import numpy as np

import blog_common as bc
import stop_common as sc

KS = (1856, 1920, 1984, 2048, 2112, 2176, 2240)
CONDS = [f"{kind}_{k}" for k in KS for kind in ("rot", "one", "pair")] + ["read_alone"]
GROUPS = {"glm5_ksweep": dict(kernel="glm5_m64", conds=CONDS, baseline="rot_2048",
                              label="GLM-5 GEMM 64x4096xK, BF16, AITER FlyDSL 32x32x64 tile, 8 stages, 256 workgroups.")}


def build(spec):
    from timing_common import kernels
    read, _, rinfo = kernels.make_read(64 * sc.MIB)
    conds, rings = [], {}
    for k in KS:
        rot, info = bc.kernel_cond(f"rot_{k}", "glm5_m64", seed=spec["seed"], post_init=sc.flush_read, K=k)
        one = rot.keep[0]
        rings[k] = dict(kernel=info["name"], grid=info["grid"], copies=info["copies"])
        for c in spec["conds"]:
            if c == f"rot_{k}":
                conds.append(rot)
            elif c == f"one_{k}":
                cond = bc.graph_cond(c, [one], meta=dict(K=k, sets=1))
                cond.keep = (cond.keep, rot.keep)
                conds.append(cond)
            elif c == f"pair_{k}":
                cond = bc.graph_cond(c, [one, read], n=lambda d: d // 2, meta=dict(K=k, sets=1, evict_mib=64))
                cond.keep = (cond.keep, rot.keep, rinfo)
                conds.append(cond)
    if "read_alone" in spec["conds"]:
        conds.append(bc.graph_cond("read_alone", [read], meta=dict(evict_mib=64)))
    conds.sort(key=lambda c: spec["conds"].index(c.name))
    return conds, dict(kernel="glm5_m64", rings=rings)


def extra(g, m, res):
    read = res["read_alone"]["us"]
    rows, base = [], {kind: None for kind in ("rot", "one", "pair")}
    for k in KS:
        t = dict(rot=res[f"rot_{k}"]["us"], one=res[f"one_{k}"]["us"], pair=res[f"pair_{k}"]["us"] - read)
        if k == 2048:
            base = t
        rows.append((k, t))
    out = []
    for k, t in rows:
        out.append([k, f"{100 * (k / 2048 - 1):+.2f}"] +
                   [f"{t[x]:.3f} ({100 * (t[x] / base[x] - 1):+.2f})" for x in ("rot", "one", "pair")] +
                   [f"{res[f'one_{k}']['clk_mhz']:.0f}"])
    slopes = {x: float(np.polyfit(KS, [t[x] for _, t in rows], 1)[0]) * 64 for x in ("rot", "one", "pair")}
    return sc.md_table(["K", "work vs 2048 %", "rot us (vs 2048 %)", "one us (vs 2048 %)",
                        "pair - read us (vs 2048 %)", "one clock MHz"], out) + [
        "", f"read_alone: {read:.3f} us. Linear fit, us per 64 K: " +
        ", ".join(f"{x} {v:.4f}" for x, v in slopes.items()), ""]


if __name__ == "__main__":
    bc.main(__file__, "glm5_ksweep", GROUPS, build, "GLM-5 time against K: HBM, warm cache, and L2 evicted (MI355X)",
            intro=["All conditions in one process, interleaved in shuffled rounds of blocks after a warm-up on the mix."],
            label="condition", extra=extra)
