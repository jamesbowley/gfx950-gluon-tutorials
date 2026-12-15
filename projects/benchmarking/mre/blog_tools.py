"""Blog sweep, Figure 1: the same kernel timed the ways people do it.

Per kernel, every method the way it ships. Every method but graph times one set of inputs (the ring's
first launcher), as a hand-written benchmark or a Triton helper would:
  graph        the kernel's per-tensor rotating ring as a graph of at least 4 ms, an event after every replay
               (the reference)
  dobench      triton.testing.do_bench as shipped (its 256 MB cache.zero_() flush before every timed call)
  cudagraph    triton.testing.do_bench_cudagraph
  proton       triton.testing.do_bench_proton: do_bench's loop and flush, kernel times from Proton
  events_each  a plain loop of N launches with an event pair around every launch, synchronized at the end
  events_loop  a plain loop of N launches with one event pair around all of them
  trace        a plain loop of N launches inside a rocprofv3 --kernel-trace region; the kernel's time is
               the trace's mean duration
N is sized so that one loop takes about CALL_S of GPU time at the graph's speed. events_each also records
the whole loop's time (one outer pair), so the per-kernel times can be compared with what the run took.

Quick mode: per kernel, three processes, each with graph as its paired baseline: main (graph, dobench,
cudagraph, events_each, events_loop), proton (graph, proton; never under rocprofv3, so the two profilers
do not meet) and trace (graph, trace; under rocprofv3, region open only inside the trace loops).
--full: one process per method and repeat (trace under rocprofv3).

Proton on HIP needs ROCR_VISIBLE_DEVICES, not HIP_VISIBLE_DEVICES (proton_preinit), so this script is
run with ROCR_VISIBLE_DEVICES:

    ROCR_VISIBLE_DEVICES=6 python3 blog_tools.py --smoke     # do_bench_proton on HIP, about 1 min
    ROCR_VISIBLE_DEVICES=6 python3 blog_tools.py             # quick, about 45 min -> results/blog/tools/
    ROCR_VISIBLE_DEVICES=6 python3 blog_tools.py --full      # one process per method, 3 repeats
    python3 blog_tools.py --summary
"""

import collections
import csv
import glob
import gzip
import json
import os
import random

import numpy as np

import blog_common as bc
import stop_common as sc

KERNELS = {
    "read1m": dict(kernel="read64", overrides=dict(nbytes=sc.MIB, label="1 MiB read (launch-bound)")),
    "read64": dict(kernel="read64", overrides={}),
    "skinny64": dict(kernel="skinny64", overrides={}),
    "gemm_pb": dict(kernel="gemm_pb", overrides={}),
    **{k: dict(kernel=k, overrides={}) for k in bc.MODEL_KERNELS},
    "glm5_direct": dict(kernel="glm5_m64", overrides={}),
}
METHODS = ["graph", "dobench", "cudagraph", "proton", "events_each", "events_loop", "trace"]
PROCS = dict(main=["graph", "dobench", "cudagraph", "events_each", "events_loop"], proton=["graph", "proton"],
             trace=["graph", "trace"])
LABELS = dict(graph="graph replay (reference)", dobench="do_bench", cudagraph="do_bench_cudagraph",
              proton="do_bench_proton", events_each="event pair per kernel", events_loop="one event pair, plain loop",
              trace="rocprofv3 kernel trace")
CALL_S = 0.1
ROCPROF = ["--kernel-trace", "--selected-regions", "--output-format", "csv"]
GROUPS = {g: dict(kernel=k["kernel"], conds=METHODS, baseline="graph",
                  label=k["overrides"].get("label", bc.kernel_spec(k["kernel"])["label"]) + ".")
          for g, k in KERNELS.items()}


def proton_preinit():
    """Proton on HIP has two conditions (found by the smoke test, Triton bbe38e5742, ROCm 7.14): it refuses to
    run with HIP_VISIBLE_DEVICES set (use ROCR_VISIBLE_DEVICES), and its rocprofiler configuration fails
    (rocprofiler_force_configure, error 16) once the HIP runtime is initialised. A session started and
    finalised before the first GPU call configures it."""
    import tempfile
    import triton.profiler as proton
    if os.environ.get("HIP_VISIBLE_DEVICES"):
        raise SystemExit("do_bench_proton needs ROCR_VISIBLE_DEVICES instead of HIP_VISIBLE_DEVICES")
    d = tempfile.mkdtemp(prefix="proton-preinit-")
    proton.finalize(proton.start(os.path.join(d, "p"), context="shadow", data="tree"))


def direct_glm5_launch(wrapper):
    """Bind the compiled split-K=1 kernel once, outside all timers."""
    from functools import partial
    import importlib
    from unittest.mock import patch
    import torch

    gfx = importlib.import_module("aiter.ops.flydsl.kernels.gemm_a16w16_gfx950")
    original = gfx.run_cached
    captured = []

    def bind(*args, **kw):
        compiled = original(*args, **kw)
        captured.append((compiled, kw["dispatch_args"]))
        return compiled

    with patch.object(gfx, "run_cached", bind):
        wrapper()
    (compiled, args), = captured
    assert args[-3] == 1 and args[-1] == torch.cuda.current_stream()
    fixed = partial(compiled, *args)
    # do_bench_cudagraph creates its own warmup and capture streams. Preserve
    # its actual stream; split-K=1 does not use the two scratch buffers.
    prefix = partial(compiled, *args[:-1])
    return fixed, lambda: prefix(torch.cuda.current_stream())


def build(spec):
    if "proton" in spec["conds"]:
        proton_preinit()
    import torch
    import triton.testing as tt
    k = KERNELS[spec["group"]]
    post_init = sc.flush_read if k["kernel"] in bc.MODEL_KERNELS else None
    graph, info = bc.kernel_cond("graph", k["kernel"], seed=spec["seed"], post_init=post_init, **k["overrides"])
    one = graph.keep[0]
    graph_one = one
    if spec["group"] == "glm5_direct":
        one, graph_one = direct_glm5_launch(one)
    est_us = float(graph.meta["us_estimate"])
    n = max(1, int(round(CALL_S * 1e6 / est_us)))
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    whole = collections.defaultdict(list)
    a, z = Ev(), Ev()
    pairs = None
    tracer = bc.Tracer()

    def loop():
        for _ in range(n):
            one()

    def events_each():
        nonlocal pairs
        if pairs is None:
            pairs = [(Ev(), Ev()) for _ in range(n)]
        a.record()
        for e0, e1 in pairs:
            e0.record()
            one()
            e1.record()
        z.record()
        z.synchronize()
        per = [e0.elapsed_time(e1) for e0, e1 in pairs]
        whole["events_each"].append([float(np.mean(per)) * 1e3, a.elapsed_time(z) / n * 1e3])
        return per

    def events_loop():
        a.record()
        loop()
        z.record()
        z.synchronize()
        w = a.elapsed_time(z) / n
        whole["events_loop"].append([w * 1e3, w * 1e3])
        return [w]

    def trace():
        tracer.resume()
        a.record()
        loop()
        z.record()
        z.synchronize()
        tracer.pause()
        w = a.elapsed_time(z) / n
        whole["trace"].append([w * 1e3, w * 1e3])
        return [w]

    calls = dict(dobench=lambda: tt.do_bench(one, return_mode="all"),
                 cudagraph=lambda: tt.do_bench_cudagraph(graph_one, return_mode="all"),
                 proton=lambda: tt.do_bench_proton(one, return_mode="all"),
                 events_each=events_each, events_loop=events_loop, trace=trace)
    conds = []
    for c in spec["conds"]:
        if c == "graph":
            conds.append(graph)
        else:
            conds.append(bc.Cond(c, call=calls[c], n=1, meta=dict(kernel=k["kernel"], method=c, n_per_call=n),
                                 keep=(graph.keep,)))
    return conds, dict(kernel=k["kernel"], kernel_name=info["name"], bytes=info["bytes"], flops=info.get("flops", 0),
                       n_per_call=n, us_estimate=est_us, whole_run=whole)


# ---------------------------------------------------------------------------------------
# the specs
# ---------------------------------------------------------------------------------------
def specs(a):
    groups = a.groups.split(",") if a.groups else [g for g, k in KERNELS.items() if k["kernel"] not in bc.MODEL_KERNELS]
    base = dict(exp="tools", block_s=a.block_s, scale=a.scale)
    out = []
    if not a.full:
        procs = a.conds.split(",") if a.conds else list(PROCS)
        for g in groups:
            for p in procs:
                out.append(dict(base, group=g, proc=p, conds=PROCS[p], mode="quick", tag=f"{g}_{p}{a.suffix}",
                                rounds=a.rounds, seed=a.seed, rocprof=ROCPROF if p == "trace" else None))
        return out
    meths = a.conds.split(",") if a.conds else METHODS
    for r in range(a.rep_start, a.rep_start + a.reps):
        block = [dict(base, group=g, proc=c, conds=[c], mode="full", tag=f"{g}_{c}_r{r}{a.suffix}", rounds=a.rounds_full,
                      rep=r, seed=a.seed + r, rocprof=ROCPROF if c == "trace" else None)
                 for g in groups for c in meths]
        random.Random(a.seed + r).shuffle(block)
        out += block
    return out


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def trace_rows(out, m):
    """The kernel trace's dispatches of the run's kernel: durations and gaps in us."""
    f = glob.glob(os.path.join(out, "traces", m["tag"], "**", "*kernel_trace.csv.gz"), recursive=True)
    if not f:
        return None
    ks = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"])) for r in csv.DictReader(gzip.open(f[0], "rt"))
                if r["Kernel_Name"].startswith(m["kernel_name"]))
    if not ks:
        return None
    ks = np.array(ks, dtype=np.int64)
    dur = (ks[:, 1] - ks[:, 0]) / 1e3
    gaps = (ks[1:, 0] - ks[:-1, 1]) / 1e3
    gaps = gaps[gaps < 1e4]   # within one loop, not between loops
    return dict(n=int(len(dur)), mean=float(dur.mean()), median=float(np.median(dur)),
                gap_median=float(np.median(gaps)) if len(gaps) else None)


def whole_stats(m, c):
    w = np.array(m.get("whole_run", {}).get(c, []), dtype=np.float64).reshape(-1, 2)
    if not len(w):
        return None
    per, run = float(w[:, 0].mean()), float(w[:, 1].mean())
    return dict(per_kernel=per, whole=run, whole_vs_per_pct=100 * (run / per - 1))


def cond_names(m):
    return [c["name"] if isinstance(c, dict) else c for c in m["conds"]]


def quick_group(out, g, ms):
    """Per method: its own time, its process's paired result against that process's graph (the graph time of
    each process is kept: a configured Proton slows every dispatch of its process), and the trace's own
    numbers. The figure uses each method's own time."""
    rows = {}
    for m in ms:
        res = bc.paired(bc.block_rows(*bc.load(out, m["tag"])), "graph", cond_names(m))
        for c, d in res.items():
            if c == "graph" and m["proc"] != "main":
                continue
            rows[c] = dict(d, proc=m["proc"], tag=m["tag"], graph_us=res["graph"]["us"], n_per_call=m["n_per_call"],
                           whole=whole_stats(m, c))
        if m["proc"] == "trace":
            t = trace_rows(out, m)
            if t and "trace" in rows:
                r = rows["trace"]
                r["trace"] = t
                r["event_us"] = r["us"]
                r["us"] = t["mean"]
                r["us_vs_base_pct"] = 100 * (t["mean"] / r["graph_us"] - 1)
                r["us_vs_base_ci"] = float("nan")
    graph_main = rows["graph"]["us"] if "graph" in rows else None
    for c, r in rows.items():
        # every method on the main process's scale through its paired ratio in its own process, which removes
        # differences between processes (quick mode: each process's mix sets its state); except Proton, whose
        # configured profiler slows the graph of its own process too, so its own time is used
        if c == "graph" or graph_main is None:
            r["us_common"], r["scale"] = r["us"], "own"
        elif c == "proton":
            r["us_common"], r["scale"] = r["us"], "own (Proton slows its process's graph)"
        else:
            r["us_common"], r["scale"] = graph_main * (1 + r["us_vs_base_pct"] / 100), "paired ratio x main graph"
    if rows:
        med = float(np.median([r["us_common"] for r in rows.values()]))
        for r in rows.values():
            r["pct_of_median"] = 100 * r["us_common"] / med
        lo, hi = min(r["us_common"] for r in rows.values()), max(r["us_common"] for r in rows.values())
        rows["_spread_pct"] = 100 * (hi / lo - 1)
        rows["_median_us"] = med
    return rows


def plot_tools(groups, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gs = [g for g in KERNELS if g in groups]
    fig, axs = plt.subplots(1, len(gs), figsize=(4.2 * len(gs), 3.8), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, g in zip(axs, gs):
        rows = groups[g]
        ms = [c for c in METHODS if c in rows]
        y = np.arange(len(ms))
        x = [rows[c]["pct_of_median"] - 100 for c in ms]
        ax.axvline(0, color="0.6", lw=0.8)
        ax.scatter(x, y, color=["k" if c == "graph" else "C0" for c in ms], zorder=3)
        for xi, yi in zip(x, y):
            ax.annotate(f"{xi:+.1f}%", (xi, yi), textcoords="offset points", xytext=(6, -3), fontsize=7)
        ax.set_yticks(y, [LABELS[c] for c in ms])
        ax.set_title(f"{GROUPS[g]['label'].rstrip('.')}\n{rows['_spread_pct']:.0f}% between methods", fontsize=9)
        ax.set_xlabel("time vs the median of the methods (%)")
        ax.grid(alpha=0.3)
    axs[0].invert_yaxis()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def summary(out):
    ms_all = bc.runs(out)
    L = ["# The same kernel, timed the ways people do it (MI355X)", "",
         "Every method but graph times one set of inputs, the way it ships. Quick mode: three processes per kernel "
         "(main, proton, trace), each with graph replay as a paired baseline. 'us' is each method's own time; 'graph "
         "in its process' is that process's graph time. 'common us', which the quick figure uses, is the main "
         "process's graph time times the method's paired ratio in its own process, because each quick process's mix "
         "sets its own state (the skinny GEMM's graph reads 7% slower in its two-condition processes). The exception "
         "is do_bench_proton, shown at its own time ('own'): a configured Proton slows every dispatch of its process, "
         "the graph's included, so its ratio is not usable. The --full runs, one process per method, are the clean "
         "comparison. trace: the kernel trace's mean duration of the "
         "traced dispatches; its event time (the loop's events) is listed too. 'whole run': for events_each, the "
         "loop's outer event pair divided by its launches, against the mean of the per-kernel pairs.", "",
         "Proton on HIP (Triton bbe38e5742, ROCm 7.14) needs ROCR_VISIBLE_DEVICES instead of HIP_VISIBLE_DEVICES, and a "
         "Proton session started before the first GPU call; otherwise rocprofiler_force_configure fails (error 16).",
         "", bc.CAVEAT, ""]
    quick, full, full_rows = {}, collections.defaultdict(list), {}
    for g in KERNELS:
        ms = [m for m in ms_all if m.get("group") == g]
        q = [m for m in ms if m.get("mode") == "quick"]
        if q:
            quick[g] = quick_group(out, g, q)
        for m in ms:
            if m.get("mode") == "full":
                full[g].append(m)
    for g, rows in quick.items():
        L += [f"## {g}", "", GROUPS[g]["label"], "",
              f"Spread between methods: {rows['_spread_pct']:.1f}% (median {rows['_median_us']:.3f} us).", ""]
        hdr = ["method", "process", "loop launches", "us", "graph in its process us", "vs that graph % (95%)",
               "common us", "vs median %", "clock MHz", "socket W", "PPT", "whole run vs per kernel %", "trace gap us"]
        tab = []
        for c in METHODS:
            if c not in rows:
                continue
            r = rows[c]
            w = r.get("whole")
            t = r.get("trace")
            tab.append([LABELS[c], r["proc"], r["n_per_call"] if c not in ("graph", "dobench", "cudagraph", "proton") else "",
                        f"{r['us']:.3f}" + (f" (events {r['event_us']:.3f})" if "event_us" in r else ""),
                        f"{r['graph_us']:.3f}",
                        "baseline" if c == "graph" else f"{r['us_vs_base_pct']:+.2f} ({sc.fmt(r['us_vs_base_ci'], '.2f')})",
                        f"{r['us_common']:.3f}" + ("" if r["scale"].startswith("paired") or c == "graph" else " (own)"),
                        f"{r['pct_of_median'] - 100:+.1f}", sc.fmt(r.get("clk_mhz"), ".0f"),
                        sc.fmt(r.get("socket_w"), ".0f"), sc.fmt(r.get("ppt"), ".2f"),
                        f"{w['whole_vs_per_pct']:+.1f}" if w and c == "events_each" else "",
                        sc.fmt(t.get("gap_median"), ".1f") if t else ""])
        L += sc.md_table(hdr, tab) + [""]
    if quick:
        fig = os.path.join(out, "fig_tools.png")
        plot_tools(quick, fig, "The same kernel, timed the ways people do it (MI355X, quick mode)")
        L += ["![tools](fig_tools.png)", ""]
    for g, ms in full.items():
        vals = collections.defaultdict(list)
        for m in ms:
            c = cond_names(m)[0]
            u = m["quick"][c]
            if c == "trace":
                t = trace_rows(out, m)
                u = t["mean"] if t else float("nan")
            vals[c].append(u)
        L += [f"## {g}, --full (one process per method and repeat)", ""]
        base = vals.get("graph")
        tab = []
        import stop_recipe as sr
        for c in METHODS:
            v = vals.get(c)
            if not v:
                continue
            row = [LABELS[c], len(v), f"{np.mean(v):.3f}", sc.fmt(100 * np.std(v, ddof=1) / np.mean(v) if len(v) > 1 else None, ".3f")]
            if c != "graph" and base and len(v) >= 3 and len(base) >= 3:
                d = sr.compare(base, v)
                row += [f"{d['diff_pct']:+.2f} ({d['ci95'][0]:+.2f} to {d['ci95'][1]:+.2f})", d.get("verdict", "")]
            else:
                row += ["baseline" if c == "graph" else "", ""]
            tab.append(row)
        L += sc.md_table(["method", "runs", "us", "SD between runs %", "vs graph % (95%)", "verdict"], tab) + [""]
        means = {c: float(np.mean(v)) for c, v in vals.items() if v and np.isfinite(np.mean(v))}
        med = float(np.median(list(means.values())))
        full_rows[g] = {c: dict(us=u, pct_of_median=100 * u / med, runs=len(vals[c]))
                        for c, u in means.items()}
        full_rows[g]["_spread_pct"] = 100 * (max(means.values()) / min(means.values()) - 1)
        full_rows[g]["_median_us"] = med
        whole = [whole_stats(m, "events_each") for m in ms if cond_names(m)[0] == "events_each"]
        whole = [w for w in whole if w]
        if whole:
            L += [f"Event pair per kernel, whole loop against the per-kernel times: "
                  f"{np.mean([w['whole_vs_per_pct'] for w in whole]):+.1f}% (mean of {len(whole)} runs).", ""]
    if full_rows:
        plot_tools(full_rows, os.path.join(out, "fig_tools_full.png"),
                   "The same kernel, timed the ways people do it (MI355X, one process per method, 3 repeats)")
        L += ["![tools, full mode](fig_tools_full.png)", ""]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(quick=quick, full=full_rows), open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(L))


# ---------------------------------------------------------------------------------------
# the smoke test: does do_bench_proton work on HIP?
# ---------------------------------------------------------------------------------------
def smoke():
    proton_preinit()
    import torch
    import triton.testing as tt
    for g in ("gemm_pb", "read64"):
        k = KERNELS[g]
        graph, info = bc.kernel_cond("graph", k["kernel"], seed=0, **k["overrides"])
        one = graph.keep[0]
        for _ in range(3):
            a = tt.do_bench(one)
            try:
                p = tt.do_bench_proton(one)
            except Exception as e:  # noqa: BLE001
                p = f"FAILED: {type(e).__name__}: {e}"
            print(f"{g}: do_bench {a * 1e3:.3f} us, do_bench_proton "
                  f"{p * 1e3:.3f} us" if not isinstance(p, str) else f"{g}: do_bench {a * 1e3:.3f} us, proton {p}",
                  flush=True)
        del graph
        torch.cuda.empty_cache()


def compare(old, new, path, labels=("8-9 Dec, PMFW 04.86.11.02", "11 Dec, PMFW 04.86.18.00, changed settings")):
    """Per kernel and method, each method's own time (quick mode, summary.json) of two runs side by side
    (figure) and a table (path with .md)."""
    import matplotlib.pyplot as plt
    a = json.load(open(os.path.join(old, "summary.json")))["quick"]
    b = json.load(open(os.path.join(new, "summary.json")))["quick"]
    ks = [k for k in KERNELS if k in a and k in b]
    fig, axs = plt.subplots(1, len(ks), figsize=(4.6 * len(ks), 4.8), squeeze=False)
    L = [f"# The timing methods: {labels[0]} against {labels[1]}", "",
         f"`{old}` against `{new}`. Quick mode, each method's own time; change: + is slower.", ""]
    for ax, k in zip(axs[0], ks):
        ms = [m for m in METHODS if m in a[k] and m in b[k]]
        x = np.arange(len(ms))
        ua, ub = np.array([a[k][m]["us"] for m in ms]), np.array([b[k][m]["us"] for m in ms])
        ax.bar(x - 0.2, ua, 0.4, color="tab:blue", label=labels[0])
        ax.bar(x + 0.2, ub, 0.4, color="tab:green", label=labels[1])
        d = 100 * (ub / ua - 1)
        for xi, u, di in zip(x, np.maximum(ua, ub), d):
            ax.text(xi, u, f"{di:+.1f}", ha="center", va="bottom", fontsize=7)
        ax.set(xticks=x, ylabel="us per kernel (each method's own)", ylim=(0, 1.12 * max(ua.max(), ub.max())),
               title=f"{GROUPS[k]['label'].rstrip('.')}\ngraph replay {d[0]:+.2f}% (labels: % per method)")
        ax.set_xticklabels([LABELS[m].replace(" (reference)", "") for m in ms], rotation=40, ha="right", fontsize=7.5)
        ax.grid(axis="y", alpha=0.3)
        L += [f"## {k}: graph replay {d[0]:+.2f}%", ""]
        L += sc.md_table(["method", "us before", "us now", "change %", "clock MHz before / now",
                          "socket W before / now", "PPT before / now"],
                         [[LABELS[m], f"{a[k][m]['us']:.3f}", f"{b[k][m]['us']:.3f}", f"{di:+.2f}",
                           f"{a[k][m]['clk_mhz']:.0f} / {b[k][m]['clk_mhz']:.0f}",
                           f"{a[k][m]['socket_w']:.0f} / {b[k][m]['socket_w']:.0f}",
                           f"{a[k][m]['ppt']:.2f} / {b[k][m]['ppt']:.2f}"] for m, di in zip(ms, d)]) + [""]
    axs[0, 0].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    open(os.path.splitext(path)[0] + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    spec = sc.worker_spec()
    if spec is not None:
        conds, meta = build(spec)
        bc.measure(spec, conds, extra=meta)
        return
    ap = bc.arg_parser("tools")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rep-start", type=int, default=0, help="first repeat index (for sharding full runs)")
    ap.add_argument("--run-only", action="store_true", help="leave aggregation for a later --summary run")
    ap.add_argument("--compare", metavar="OLD", help="plot OLD's quick-mode times against --out's (compare_<OLD>.png)")
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare, a.out, os.path.join(a.out, f"compare_{os.path.basename(a.compare.rstrip('/'))}.png"))
    if a.smoke:
        smoke()
        return
    if not a.summary:
        bc.run_specs(__file__, specs(a), a.out)
    if not a.run_only:
        summary(a.out)


if __name__ == "__main__":
    main()
