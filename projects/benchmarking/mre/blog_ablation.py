"""Blog sweep, mistake 11: finding the bottleneck by deleting instructions.

The tutorial's v9 GEMM (256 x 256 x 64 tile) is compiled once; its variants are the same code object with
instruction lines deleted from the AMDGCN and reassembled (timing_common.ablate): full, reassembled
(nothing deleted, the control for that path), no_global (the async copies from global memory into LDS),
no_lds (the MFMA operand reads from LDS) and mfma_only (both). Every variant runs on the same rotating
ring, all in one process with the paired-block protocol of blog_common (baseline full).

Per variant: time, clock, power, PPT, and cycles per dispatch (time x the mean XCD clock it ran at). Since
time = cycles / clock, the change in time against full splits exactly into the change in cycles (fewer
instructions and stalls) and the change in clock:  t_v / t_f = (c_v / c_f) / (f_v / f_f).

    HIP_VISIBLE_DEVICES=6 python3 blog_ablation.py          # ~8 min -> results/blog/ablation/
    python3 blog_ablation.py --summary
"""

import os

import blog_common as bc
import stop_common as sc

VARIANTS = ["full", "reassembled", "no_global", "no_lds", "mfma_only"]
LOOP_VARIANTS = ["full", "loop_no_global", "loop_mfma_only", "no_global", "mfma_only"]
GROUPS = {
    "square_pb": dict(M=4096, N=4096, K=8192, conds=VARIANTS, baseline="full",
                      label="v9, 4096 x 4096 x 8192 (256 tiles, at the power limit)."),
    "square_lp": dict(M=2048, N=2048, K=8192, conds=VARIANTS, baseline="full",
                      label="v9, 2048 x 2048 x 8192 (64 tiles, below the power limit)."),
    # only the main loop's loads deleted: LDS keeps the prologue's real tiles (realistic operands); the first
    # variants (no_global, mfma_only) are run again next to them to show what stale operands did
    "square_pb_loop": dict(M=4096, N=4096, K=8192, conds=LOOP_VARIANTS, baseline="full",
                           label="v9, 4096 x 4096 x 8192: the main loop's loads deleted, the prologue's kept."),
    "square_lp_loop": dict(M=2048, N=2048, K=8192, conds=LOOP_VARIANTS, baseline="full",
                           label="v9, 2048 x 2048 x 8192: the main loop's loads deleted, the prologue's kept."),
}


def build(spec):
    from timing_common import ablate, rotation
    g = GROUPS[spec["group"]]
    others = [c for c in spec["conds"] if c != "full"]
    kspec = dict(kind="square", M=g["M"], N=g["N"], K=g["K"], variants=others)
    launchers, info = rotation.build(kspec, seed=spec["seed"])
    meta = dict(kernel="v9_beyond_hotloop", M=g["M"], N=g["N"], K=g["K"], ring=bc.ring_info(info))
    conds = []
    for c in spec["conds"]:
        ls = launchers if c == "full" else info["variant_launchers"][c]
        conds.append(bc.graph_cond(c, ls, meta=dict(meta, variant=c)))
    return conds, dict(ablate=ablate.report(), ablate_dir=ablate.GEN)


def extra(g, m, res):
    base = res.get("full")
    if not base:
        return []
    L = ["Time against full, split into cycles (time x mean XCD clock) and clock: t_v / t_f = (c_v / c_f) / (f_v / f_f).", ""]
    rows = []
    for c, d in res.items():
        if c == "full":
            continue
        t = d["us"] / base["us"]
        cyc = d["cycles"] / base["cycles"]
        f = d["clk_mhz"] / base["clk_mhz"]
        rows.append([c, f"{100 * (t - 1):+.2f}", f"{100 * (cyc - 1):+.2f}", f"{100 * (f - 1):+.2f}",
                     f"{100 * (1 / f - 1):+.2f}", f"{d['clk_mhz']:.0f} / {base['clk_mhz']:.0f}",
                     f"{d['socket_w']:.0f} / {base['socket_w']:.0f}", f"{d['ppt']:.2f} / {base['ppt']:.2f}"])
    L += sc.md_table(["variant", "time %", "cycles %", "clock %", "time change from the clock alone %",
                      "clock MHz (variant / full)", "socket W (variant / full)", "PPT (variant / full)"], rows)
    rep = m.get("ablate", {})
    if rep:
        L += ["", "Instructions in each code object (from its disassembly; the ISA check confirms each is the original "
              "minus exactly the deleted lines):", ""]
        keys = ["total", "v_mfma", "buffer_load", "ds_read", "ds_write", "buffer_store", "s_waitcnt", "s_barrier"]
        full_counts = next(iter(rep.values()))["code_object_counts_full"]
        rows = [["full", 0, "yes"] + [full_counts.get(k, 0) for k in keys]]
        rows += [[v, r["deleted_lines"], "yes" if r["isa_check"]["identical_apart_from_deleted"] else "NO"]
                 + [r["code_object_counts"].get(k, 0) for k in keys] for v, r in rep.items()]
        L += sc.md_table(["variant", "lines deleted", "ISA check"] + keys, rows)
        L += ["", f"Edited sources, code objects and the deleted lines: `{os.path.relpath(m.get('ablate_dir', ''), sc.HERE)}`."]
    return L + [""]


if __name__ == "__main__":
    bc.main(__file__, "ablation", GROUPS, build, "Deleting instructions from v9: time, clock and cycles (MI355X)",
            intro=["Variants of one compiled kernel, with instruction lines deleted from its AMDGCN. An MFMA whose "
                   "operand read was deleted reads whatever its registers hold; one whose LDS tile was not refilled reads "
                   "what is left in LDS. Only full produces correct results."], label="variant", extra=extra)
