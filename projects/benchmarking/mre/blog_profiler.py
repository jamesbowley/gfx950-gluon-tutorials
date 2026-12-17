"""Blog sweep, mistake 3: timing with a profiler attached.

Per kernel, one process per method, each with the kernel's own warm-up to the stopping test (uninstrumented:
rocprofv3 --selected-regions, the region closed), then ROUNDS blocks of 5 s with the tool active over the
part of each block given below. Every block is the kernel's 4 ms graph with an event after every replay, so
the event time under each tool is known as well as what the tool reports.
  recipe   no profiler
  trace    rocprofv3 --kernel-trace, active for TRACE_S of each block
  pmc1     --pmc with one counter (SQ_WAVES) and --kernel-trace, active for the whole block after SKIP_S
  pmc8     --pmc with eight counters in one pass, the same
  att      --att (shader engine 0, CU 1, the defaults) and --kernel-trace on exactly one replay of a graph of
           ATT_N dispatches, once per block, inside the 4 ms graphs

    HIP_VISIBLE_DEVICES=7 python3 blog_profiler.py          # ~30 min -> results/blog/profiler/
    python3 blog_profiler.py --summary
"""

import csv
import glob
import gzip
import json
import os
import random

import numpy as np

import blog_common as bc
import stop_common as sc

KERNELS = ["gemm_pb", "gemm_lp", "read64", "skinny64", "gemm_pb_bf16", "gemm_lp_bf16"]
METHODS = ["recipe", "trace", "pmc1", "pmc8", "att"]
TRACE_S = 2.0
ATT_N = 10
PMC8 = ["SQ_WAVES", "GRBM_COUNT", "GRBM_GUI_ACTIVE", "SQ_BUSY_CYCLES", "SQ_INSTS_VALU", "SQ_INSTS_SALU",
        "TCC_HIT_sum", "TCC_MISS_sum"]
BASE = ["--kernel-trace", "--selected-regions", "--output-format", "csv"]
ROCPROF = dict(recipe=None, trace=BASE, pmc1=["--pmc", "SQ_WAVES"] + BASE, pmc8=["--pmc", *PMC8] + BASE,
               att=["--att"] + BASE)
GROUPS = {k: dict(kernel=k, conds=METHODS, baseline="recipe", label=sc.KERNELS[k]["label"] + ".") for k in KERNELS}


def build(spec):
    from timing_common import graph_time
    c, info = bc.kernel_cond(spec["method"], spec["kernel"], seed=spec["seed"])
    if spec["method"] == "att":
        launchers = c.keep
        c.probe, c.probe_n = graph_time._graph(launchers, ATT_N), ATT_N
    return [c], dict(kernel=spec["kernel"], kernel_name=info["name"])


def trace_s(method, block_s, scale):
    if method in ("trace",):
        return TRACE_S
    if method in ("pmc1", "pmc8", "att"):
        return block_s - bc.SKIP_S
    return None


def specs(a):
    out = []
    for r in range(a.reps):
        block = []
        for k in (a.groups.split(",") if a.groups else KERNELS):
            for meth in (a.conds.split(",") if a.conds else METHODS):
                block.append(dict(exp="profiler", group=k, kernel=k, method=meth, conds=[meth], mode="method",
                                  tag=f"{k}_{meth}_r{r}{a.suffix}", rounds=a.rounds, block_s=a.block_s, scale=a.scale,
                                  seed=a.seed + r, rocprof=ROCPROF[meth], trace_s=trace_s(meth, a.block_s, a.scale)))
        random.Random(a.seed + r).shuffle(block)
        out += block
    return out


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def _csv(out, tag, kind):
    f = glob.glob(os.path.join(out, "traces", tag, "**", f"*{kind}.csv.gz"), recursive=True)
    return list(csv.DictReader(gzip.open(f[0], "rt"))) if f else []


def tool_rows(out, m):
    """The kernel trace's dispatches of the run's kernel: (start ns, end ns) sorted, and the counters."""
    kt = [r for r in _csv(out, m["tag"], "kernel_trace") if r["Kernel_Name"].startswith(m["kernel_name"])]
    ks = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"])) for r in kt)
    cc = _csv(out, m["tag"], "counter_collection")
    return np.array(ks, dtype=np.int64).reshape(-1, 2), cc


def method_row(out, m, recipe_us):
    mm, z, p = bc.load(out, m["tag"])
    rows = bc.block_rows(mm, z, p)
    meas = [r for r in rows if r["round"] >= 0]
    us = float(np.mean([r["us"] for r in meas]))
    d = dict(method=m["method"], tag=m["tag"], event_us=us, vs_recipe=100 * (us / recipe_us - 1) if recipe_us else None,
             clk_block=float(np.mean([r["clk_mhz"] for r in meas])), w_block=float(np.mean([r["socket_w"] for r in meas])),
             ppt_block=float(np.mean([r["ppt"] for r in meas])), warm_s=mm["warm"]["seconds"])
    probe = z["call"] == -2
    if probe.any():
        d["probe_event_us"] = float(z["us"][probe].mean() / ATT_N)
    ks, cc = tool_rows(out, m)
    if len(ks):
        dur = (ks[:, 1] - ks[:, 0]) / 1e3
        gaps = (ks[1:, 0] - ks[:-1, 1]) / 1e3
        t = (ks - mm["t_ref_ns"]) / 1e9
        win = [bc.pm_window(p, a, b) for a, b in _windows(t)]
        d.update(tool_n=int(len(ks)), tool_us_median=float(np.median(dur)), tool_us_mean=float(dur.mean()),
                 tool_vs_recipe=100 * (float(np.mean(dur)) / recipe_us - 1) if recipe_us else None,
                 gap_us_median=float(np.median(gaps)) if len(gaps) else None,
                 clk_traced=_wmean(win, "clk_mhz"), w_traced=_wmean(win, "socket_w"), ppt_traced=_wmean(win, "ppt"),
                 counters=sorted({r["Counter_Name"] for r in cc}) if cc else [])
    return d


def _windows(t, split_s=0.5):
    """Contiguous stretches of traced dispatches (a new one after a pause of more than split_s)."""
    if not len(t):
        return []
    br = np.where(t[1:, 0] - t[:-1, 1] > split_s)[0]
    starts = np.r_[0, br + 1]
    ends = np.r_[br, len(t) - 1]
    return [(t[a, 0], t[b, 1]) for a, b in zip(starts, ends)]


def _wmean(win, k):
    v = [w[k] * w.get("windows", 1) for w in win if k in w]
    n = [w.get("windows", 1) for w in win if k in w]
    return float(sum(v) / sum(n)) if n else None


def summary(out):
    ms = [m for m in bc.runs(out)]
    L = ["# Timing with a profiler attached (MI355X)", "",
         "One process per method, each warmed up uninstrumented (rocprofv3 region closed) to the stopping test, then "
         "4 measured blocks of 5 s of the kernel's 4 ms graph with an event after every replay. 'event us': the "
         "event time per dispatch over the measured blocks (tool active for part of each, see the method). "
         "'tool us': the per-dispatch duration in the kernel trace that came with the tool. 'gap': the trace's median "
         "time from one traced dispatch's end to the next one's start. Clock, power and PPT: over the measured "
         "blocks, and over the stretches the tool was recording.", ""]
    res = {}
    for k in KERNELS:
        mk = [m for m in ms if m["kernel"] == k]
        if not mk:
            continue
        rec = [m for m in mk if m["method"] == "recipe"]
        recipe_us = float(np.mean([m["quick"]["recipe"] for m in rec])) if rec else None
        rows = [method_row(out, m, recipe_us) for m in sorted(mk, key=lambda m: METHODS.index(m["method"]))]
        res[k] = rows
        L += [f"## {k}", "", GROUPS[k]["label"], ""]
        L += sc.md_table(["method", "run", "event us", "vs recipe %", "tool us (median / mean)", "tool vs recipe %",
                          "dispatches traced", "gap us", "clock MHz blocks / traced", "socket W blocks / traced",
                          "PPT blocks / traced", "warm-up s"],
                         [[r["method"], r["tag"], f"{r['event_us']:.3f}", sc.fmt(r["vs_recipe"], "+.2f"),
                           f"{sc.fmt(r.get('tool_us_median'), '.3f')} / {sc.fmt(r.get('tool_us_mean'), '.3f')}",
                           sc.fmt(r.get("tool_vs_recipe"), "+.2f"), r.get("tool_n", 0), sc.fmt(r.get("gap_us_median"), ".1f"),
                           f"{r['clk_block']:.0f} / {sc.fmt(r.get('clk_traced'), '.0f')}",
                           f"{r['w_block']:.0f} / {sc.fmt(r.get('w_traced'), '.0f')}",
                           f"{r['ppt_block']:.2f} / {sc.fmt(r.get('ppt_traced'), '.2f')}", sc.fmt(r["warm_s"], ".0f")]
                          for r in rows])
        probe = [r for r in rows if "probe_event_us" in r]
        if probe:
            L += ["", "ATT: the event time of the one traced replay of " + str(ATT_N) + " dispatches, per dispatch: "
                  + ", ".join(f"{r['tag']} {r['probe_event_us']:.2f} us" for r in probe)]
        L.append("")
    done = {m["tag"] for m in ms}
    unfinished = sorted({os.path.basename(f)[:-4].split("_HUNG")[0] for f in glob.glob(os.path.join(out, "logs", "*.log"))}
                        - done)
    if unfinished:
        L += ["## Runs that did not finish", "",
              "Each has its log in `logs/`. skinny64 (a 1,024-dispatch ring of 34 GiB) under `--pmc`, with 8 counters "
              "and with 1: no progress for 18 and 10 minutes, still before the measurement (no firmware samples yet), "
              "the GPU busy at about idle power; killed. Every other kernel here has a 32-dispatch ring and ran.", ""]
        L += [f"- `{t}`" for t in unfinished]
        L.append("")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(res, unfinished=unfinished), open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(L))


def main():
    spec = sc.worker_spec()
    if spec is not None:
        conds, meta = build(spec)
        tracer = bc.Tracer() if spec.get("rocprof") is not None else None
        bc.measure(spec, conds, extra=meta, tracer=tracer, trace_s=spec.get("trace_s"))
        return
    ap = bc.arg_parser("profiler")
    ap.set_defaults(reps=1)
    a = ap.parse_args()
    if not a.summary:
        bc.run_specs(__file__, specs(a), a.out)
    summary(a.out)


if __name__ == "__main__":
    main()
