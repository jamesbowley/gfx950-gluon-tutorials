"""Blog sweep, mistake 9: timing with the clock capped.

This script never changes a clock. Set the mode by hand (amd-smi, as root) before each run and name it with
--label; the run records the performance level and the OD_SCLK range it finds (sysfs) at its start and end.
One process per mode, the paired-block protocol of blog_common over every condition below (each compared
with its own reference, not one baseline):
  gemm_pb, gemm_lp, read64               the default kernels
  gemm_pb_zeros                          gemm_pb on zero-filled inputs (against gemm_pb: the fill effect)
  v9_full, v9_no_global, v9_no_lds,      the ablation variants of v9 4096 x 4096 x 8192 (timing_common.ablate;
  v9_mfma_only                           against v9_full)

    HIP_VISIBLE_DEVICES=6 python3 blog_lock.py --label free       # ~6 min -> results/blog/lock/
    HIP_VISIBLE_DEVICES=6 python3 blog_lock.py --label sclk1700
    python3 blog_lock.py --summary
"""

import json
import os

import numpy as np

import blog_common as bc
import stop_common as sc

VARIANTS = ["no_global", "no_lds", "mfma_only"]
CONDS = ["gemm_pb", "gemm_lp", "read64", "gemm_pb_zeros", "v9_full"] + [f"v9_{v}" for v in VARIANTS]
REFS = dict(gemm_pb_zeros="gemm_pb", **{f"v9_{v}": "v9_full" for v in VARIANTS})


def build(spec):
    from timing_common import ablate, rotation
    conds = []
    for i, c in enumerate(spec["conds"]):
        if c in ("gemm_pb", "gemm_lp", "read64"):
            conds.append(bc.kernel_cond(c, c, seed=spec["seed"] * 100 + i)[0])
        elif c == "gemm_pb_zeros":
            conds.append(bc.kernel_cond(c, "gemm_pb", seed=spec["seed"] * 100 + i, fill="zeros")[0])
    v9 = [c for c in spec["conds"] if c.startswith("v9_")]
    if v9:
        launchers, info = rotation.build(dict(kind="square", M=4096, N=4096, K=8192, variants=VARIANTS),
                                         seed=spec["seed"] * 100 + 50)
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
                             clock_state_end=m["clock_state_end"], res=res)
    labels = list(dict.fromkeys(v["label"] for v in per.values()))
    free = next((v for v in per.values() if v["label"] == "free"), None)
    L = ["# Timing with the clock capped (MI355X)", "",
         "Each mode set by hand before its run; the state found in sysfs is listed per run. Conditions interleaved in "
         "shuffled 5 s blocks after a warm-up on the same mix. 'vs ref': gemm_pb_zeros against gemm_pb, each ablation "
         "variant against v9_full, paired within rounds of the same run. 'vs free': the same condition in the free run.",
         "", bc.CAVEAT, "", "## Runs", ""]
    L += sc.md_table(["run", "label", "GPU", "perf level", "OD_SCLK max MHz (start / end)"],
                     [[t, v["label"], v["gpu"], v["clock_state"]["perf_level"],
                       f"{v['clock_state']['od_sclk_max_mhz']} / {v['clock_state_end']['od_sclk_max_mhz']}"]
                      for t, v in per.items()])
    for c in CONDS:
        rows = []
        for t, v in per.items():
            d = v["res"].get(c)
            if not d:
                continue
            f = free["res"].get(c) if free else None
            rows.append([v["label"], f"{d['us']:.3f}", sc.fmt(100 * (d["us"] / f["us"] - 1), "+.2f") if f else "",
                         f"{d['us_vs_base_pct']:+.2f} ({d['us_vs_base_ci']:.2f})" if d["ref"] != c else "",
                         f"{d['cycles_vs_base_pct']:+.2f}" if d["ref"] != c else "",
                         f"{d['clk_mhz']:.0f}", f"{d['clk_slowest_mhz']:.0f}", f"{d['fclk_mhz']:.0f}",
                         f"{d['socket_w']:.0f}", f"{d['ppt']:.2f}", f"{d['cycles']:.0f}"])
        if rows:
            ref = REFS.get(c)
            L += ["", f"## {c}" + (f" (ref {ref})" if ref else ""), ""]
            L += sc.md_table(["label", "us", "vs free %", "vs ref % (95%)", "cycles vs ref %", "clock MHz",
                              "slowest XCD MHz", "FCLK MHz", "socket W", "PPT", "cycles"], rows)
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(labels=labels, runs=per), open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(L))


def main():
    spec = sc.worker_spec()
    if spec is not None:
        conds, meta = build(spec)
        bc.measure(spec, conds, extra=meta)
        return
    ap = bc.arg_parser("lock")
    ap.add_argument("--label", help="the clock mode set by hand, e.g. free, sclk1700, det1700")
    a = ap.parse_args()
    if not a.summary:
        assert a.label, "--label names the clock mode you set"
        bdf = sc.visible_bdf()
        st = bc.clock_state(bdf)
        print(f"{bdf}: perf level {st['perf_level']}, OD_SCLK {st['od_sclk_min_mhz']} to {st['od_sclk_max_mhz']} MHz",
              flush=True)
        conds = [c for c in CONDS if not a.conds or c in a.conds.split(",")]
        bc.run_specs(__file__, [dict(exp="lock", group="lock", label=a.label, tag=f"lock_{a.label}{a.suffix}",
                                     conds=conds, mode="quick", rounds=a.rounds, block_s=a.block_s, scale=a.scale,
                                     seed=a.seed)], a.out)
    summary(a.out)


if __name__ == "__main__":
    main()
