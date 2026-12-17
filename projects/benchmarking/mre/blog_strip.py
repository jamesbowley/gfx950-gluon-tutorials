"""Blog sweep, mistakes 9 and 11 together: kernels you won't run, brought to the real kernel's clock.

One process per clock mode (set by hand, named with --label; the run records what it finds in sysfs), the
paired-block protocol of blog_common over:
  v9_full              the tutorial's v9 GEMM, 4096 x 4096 x 8192 (the real kernel)
  v9_no_global         every load from global memory deleted; the MFMAs read stale LDS (timing_common.ablate)
  v9_no_global_rand    the same loads deleted, and LDS filled with pseudo-random FP16 values at kernel entry
  v9_full_fill         the real kernel with the same LDS fill added: what the fill costs
  v9_loop_no_global    only the hot-loop global-to-LDS loads deleted; opt in via --conds
  gemm_pb              AITER's GEMM, 4096 x 4096 x 8192, random normal inputs
  gemm_pb_relu         the same on normal data with the negatives set to zero (about half zeros)
  gemm_pb_binary       the same on data that is 0 or 1 at random
  gemm_pb_loop_no_global  AITER's hot-loop global-to-LDS loads deleted; uses gemm_pb's tensors and baseline
  gemm_pb_loop_no_lds     AITER's hot-loop LDS reads deleted (the loads still run); same tensors and baseline
  gemm_pb_no_lds          every LDS read before AITER's epilogue deleted; same tensors and baseline
  gemm_pb_reassembled     AITER's code object disassembled and reassembled with nothing deleted: the control
--dtype bfloat16 runs the AITER conditions in BF16; the v9 conditions stay FP16.

Run `free` first (the default clock). The summary then scales every capped or held run of a variant to the
clock its reference reached in the free run: time x its slowest XCD's clock / the reference's free clock.

    HIP_VISIBLE_DEVICES=2 python3 blog_strip.py --label free       # ~5 min -> results/blog/strip/
    HIP_VISIBLE_DEVICES=2 python3 blog_strip.py --label sclk1600   # after `amd-smi set -g 2 -L sclk max 1600`
    python3 blog_strip.py --summary
"""

import json
import os

import blog_common as bc
import stop_common as sc

VARIANTS = ["no_global", "no_global_rand", "full_fill"]
FILLS = dict(gemm_pb="randn", gemm_pb_relu="relu", gemm_pb_binary="binary")
CONDS = ["v9_full"] + [f"v9_{v}" for v in VARIANTS] + list(FILLS)
AITER_VARIANTS = dict(gemm_pb_loop_no_global="loop_no_global", gemm_pb_loop_no_lds="loop_no_lds",
                      gemm_pb_no_lds="no_lds", gemm_pb_reassembled="reassembled")
EXTRA_CONDS = ["v9_loop_no_global"] + list(AITER_VARIANTS)
# the random-LDS kernel is compared with the real kernel carrying the same fill, so the fill's cost cancels
REFS = dict(gemm_pb_relu="gemm_pb", gemm_pb_binary="gemm_pb", **{c: "gemm_pb" for c in AITER_VARIANTS},
            v9_no_global="v9_full", v9_full_fill="v9_full",
            v9_no_global_rand="v9_full_fill", v9_loop_no_global="v9_full")


def build(spec):
    from timing_common import ablate, rotation
    conds = []
    selected = spec["conds"]
    aiter_variants = [c for c in AITER_VARIANTS if c in selected]
    post_init = None
    if init_read_mib := spec.get("init_read_mib", 0):
        import torch
        from timing_common import kernels

        # Prepare independent scratch before initializing any benchmark tensors.
        read, _, _ = kernels.make_read(init_read_mib * sc.MIB)

        def post_init():
            read()
            torch.cuda.synchronize()

    for i, c in enumerate(selected):
        if c in FILLS:
            # In the shared-baseline run, post-ReLU sees the same draws before clamping to zero.
            seed_offset = selected.index("gemm_pb") if aiter_variants and c == "gemm_pb_relu" else i
            variants = tuple(AITER_VARIANTS[v] for v in aiter_variants) if c == "gemm_pb" else ()
            cond, info = bc.kernel_cond(c, "gemm_pb", seed=spec["seed"] * 100 + seed_offset,
                                        fill=FILLS[c], variants=variants, post_init=post_init,
                                        dtype=spec.get("dtype", "float16"))
            conds.append(cond)
            for v in aiter_variants if variants else ():
                # Every graph uses the same ring and the same AITER code object before ablation.
                conds.append(bc.graph_cond(v, info["variant_launchers"][AITER_VARIANTS[v]],
                                           meta=dict(cond.meta, variant=AITER_VARIANTS[v])))
    v9 = [c for c in spec["conds"] if c.startswith("v9_")]
    if v9:
        variants = [c[3:] for c in v9 if c != "v9_full"]
        launchers, info = rotation.build(dict(kind="square", M=4096, N=4096, K=8192, variants=variants),
                                         seed=spec["seed"] * 100 + 50)
        if post_init is not None:
            post_init()
        for c in v9:
            ls = launchers if c == "v9_full" else info["variant_launchers"][c[3:]]
            conds.append(bc.graph_cond(c, ls, meta=dict(kernel="v9_beyond_hotloop", variant=c[3:], ring=bc.ring_info(info))))
    conds.sort(key=lambda c: spec["conds"].index(c.name))
    return conds, dict(label=spec["label"], ablate=ablate.report())


def summary(out):
    ms = bc.runs(out)
    if not ms:
        return
    per = {}
    for m in ms:
        rows = bc.block_rows(*bc.load(out, m["tag"]))
        res = {}
        for c in m["conds"]:
            ref = REFS.get(c["name"], c["name"])
            r = bc.paired(rows, ref, [ref, c["name"]])
            res[c["name"]] = dict(r[c["name"]], ref=ref)
        per[m["tag"]] = dict(label=m["label"], gpu=m["gpu"]["bdf"], clock_state=m["gpu"]["clock_state"],
                             clock_state_end=m["clock_state_end"], res=res, ablate=m.get("ablate"),
                             init_read_mib=m.get("init_read_mib", 0))
    free = next((v for v in per.values() if v["label"] == "free"), None)
    L = ["# Kernels you won't run, at the real kernel's clock (MI355X)", "",
         "Each clock mode set by hand before its run; the state found in sysfs is listed per run. Conditions "
         "interleaved in shuffled 5 s blocks after a warm-up on the same mix. Clocks are the slowest XCD's. "
         "'vs ref': v9_no_global and v9_full_fill against v9_full, v9_no_global_rand against v9_full_fill (the real "
         "kernel with the same LDS fill, so the fill's cost cancels), each AITER variant against gemm_pb (random normal), "
         "paired within rounds of the same run.", "", bc.CAVEAT, "", "## Runs", ""]
    L += sc.md_table(["run", "label", "GPU", "perf level", "OD_SCLK max MHz (start / end)", "Setup read MiB"],
                     [[t, v["label"], v["gpu"], v["clock_state"]["perf_level"],
                       f"{v['clock_state']['od_sclk_max_mhz']} / {v['clock_state_end']['od_sclk_max_mhz']}",
                       v["init_read_mib"]]
                      for t, v in per.items()])
    for c in CONDS + EXTRA_CONDS:
        rows = []
        for t, v in per.items():
            d = v["res"].get(c)
            if not d:
                continue
            rows.append([v["label"], f"{d['us']:.3f}",
                         f"{d['us_vs_base_pct']:+.2f} ({d['us_vs_base_ci']:.2f})" if d["ref"] != c else "",
                         f"{d['clk_slowest_mhz']:.0f}", f"{d['clk_mhz']:.0f}", f"{d['fclk_mhz']:.0f}",
                         f"{d['socket_w']:.0f}", f"{d['ppt']:.2f}", f"{d['cycles_slowest']:.0f}"])
        if rows:
            ref = REFS.get(c)
            L += ["", f"## {c}" + (f" (ref {ref})" if ref else ""), ""]
            L += sc.md_table(["label", "us", "vs ref % (95%)", "slowest XCD MHz", "mean MHz", "FCLK MHz", "socket W",
                              "PPT", "cycles (slowest XCD)"], rows)
    matched = []
    if free:
        L += ["", "## Each variant at its reference's default clock", "",
              "The reference at the default clock (free run), the variant at its own default clock, and each capped or "
              "held run of the variant scaled to the reference's default clock: time x the variant's clock / the "
              "reference's clock.", ""]
        rows = []
        for c, ref in REFS.items():
            a = free["res"].get(ref)
            b = free["res"].get(c)
            if not a or not b:
                continue
            rows.append([c, "free", f"{b['clk_slowest_mhz']:.0f}", f"{b['us']:.2f}", "", f"{100 * (b['us'] / a['us'] - 1):+.1f}",
                         f"ref {ref}: {a['us']:.2f} us at {a['clk_slowest_mhz']:.0f} MHz"])
            for t, v in per.items():
                d = v["res"].get(c)
                if v["label"] == "free" or not d:
                    continue
                at = d["us"] * d["clk_slowest_mhz"] / a["clk_slowest_mhz"]
                matched.append(dict(cond=c, ref=ref, label=v["label"], us=d["us"], clk=d["clk_slowest_mhz"],
                                    ref_us=a["us"], ref_clk=a["clk_slowest_mhz"], at_ref_clock_us=at,
                                    pct=100 * (at / a["us"] - 1), fclk=d["fclk_mhz"], ref_fclk=a["fclk_mhz"]))
                rows.append([c, v["label"], f"{d['clk_slowest_mhz']:.0f}", f"{d['us']:.2f}", f"{at:.2f}",
                             f"{100 * (at / a['us'] - 1):+.1f}",
                             f"clock {100 * (d['clk_slowest_mhz'] / a['clk_slowest_mhz'] - 1):+.1f}% from the reference's"])
        L += sc.md_table(["variant", "run", "slowest XCD MHz", "us", "us at the reference's default clock",
                          "vs the reference %", "note"], rows)
    rep = next((v["ablate"] for v in per.values() if v.get("ablate")), None)
    if rep:
        L += ["", "## The stripped code objects", ""]
        for name, r in rep.items():
            cc = r["code_object_counts"]
            L.append(f"- {name}: {r['deleted_lines']} lines deleted, {r.get('added_lines', 0)} added; "
                     f"{cc.get('buffer_load', 0)} buffer_load, {cc.get('v_mfma', 0)} v_mfma, {cc.get('ds_read', 0)} ds_read, "
                     f"{cc.get('ds_write', 0)} ds_write; LDS {r.get('lds_bytes')} bytes; ISA check "
                     f"{'passed' if r['isa_check']['identical_apart_from_deleted'] else 'FAILED'}")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(runs=per, matched=matched), open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(L))


def main():
    spec = sc.worker_spec()
    if spec is not None:
        conds, meta = build(spec)
        bc.measure(spec, conds, extra=meta)
        return
    ap = bc.arg_parser("strip")
    ap.add_argument("--label", help="the clock mode set by hand, e.g. free, sclk1600, det1700")
    ap.add_argument("--init-read-mib", type=int, default=0,
                    help="one read of this size after initializing each unique rotating ring (0: no read)")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"], help="AITER GEMM data type")
    a = ap.parse_args()
    if not a.summary:
        assert a.label, "--label names the clock mode you set"
        if a.init_read_mib < 0:
            ap.error("--init-read-mib must be nonnegative")
        bdf = sc.visible_bdf()
        st = bc.clock_state(bdf)
        print(f"{bdf}: perf level {st['perf_level']}, OD_SCLK {st['od_sclk_min_mhz']} to {st['od_sclk_max_mhz']} MHz",
              flush=True)
        conds = CONDS
        if a.conds:
            requested = set(a.conds.split(","))
            available = CONDS + EXTRA_CONDS
            if unknown := requested.difference(available):
                ap.error(f"unknown conditions: {', '.join(sorted(unknown))}")
            conds = [c for c in available if c in requested]
        if any(c in AITER_VARIANTS for c in conds) and ("gemm_pb" not in conds
                                                         or any(c.startswith("v9_") for c in conds)):
            ap.error("the AITER variants require gemm_pb and must run separately from the tutorial v9 ablations")
        bc.run_specs(__file__, [dict(exp="strip", group="strip", label=a.label, tag=f"strip_{a.label}{a.suffix}",
                                     conds=conds, mode="quick", rounds=a.rounds, block_s=a.block_s, scale=a.scale,
                                     seed=a.seed, init_read_mib=a.init_read_mib, dtype=a.dtype)], a.out)
    summary(a.out)


if __name__ == "__main__":
    main()
