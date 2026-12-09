"""Reader-facing figures for the kernel-timing blog drafts (A, B and C share them).

Every figure is drawn from the experiment results in projects/benchmarking/mre and mres (internal; the
figures are published as images only). Labels use reader names: no code names, no hardware units.

    python3 docs/blog/drafts/kernel-timing/make_figures.py        # -> docs/blog/drafts/kernel-timing/images/
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
MRE = os.path.join(REPO, "projects/benchmarking/mre")
BLOG = os.path.join(MRE, "results/blog")
OUT = os.path.join(HERE, "images")
sys.path.insert(0, MRE)

MI355X, MI450, GREY, RED, GREEN = "#1f5fa8", "#e07b00", "#8a8a8a", "#c0392b", "#2e8b57"
KERNEL_COLORS = {"read1m": "#7b4ea3", "read64": "#2e8b57", "skinny64": "#e07b00", "gemm_pb": MI355X}
KERNEL_NAMES = {
    "read1m": "1 MiB read\n(launch-bound)",
    "read64": "64 MiB read\n(memory-bound)",
    "skinny64": "Skinny GEMM 64×65536×8192\n(memory-bound)",
    "gemm_pb": "GEMM 4096×4096×8192\n(power-bound)",
    "gemm_lp": "GEMM 2048×2048×8192\n(below the power limit)",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(path):
    return json.load(open(os.path.join(BLOG, path)))


# The warm-up, boost and trace figures read raw data that git does not track (.npz, trace CSVs). Each one
# stores the numbers it plots in figure_data.json, which is tracked, and falls back to it when the raw data is
# missing, so every figure can be redrawn on a machine without the raw results.
CACHE_PATH = os.path.join(HERE, "figure_data.json")
_cache = json.load(open(CACHE_PATH)) if os.path.exists(CACHE_PATH) else {}


def cached(key, compute):
    try:
        _cache[key] = compute()
    except (OSError, KeyError, StopIteration, ImportError):
        if key not in _cache:
            raise
        print(f"{key}: raw data missing, using figure_data.json")
    return _cache[key]


def _nan_to_none(xs):
    return [None if x is None or not np.isfinite(x) else float(x) for x in xs]


def title(fig, main, sub):
    """A bold title and a one-line subtitle above the axes, in a band of fixed height."""
    h = fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / h))
    fig.text(0.01, 1 - 0.06 / h, main, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.01, 1 - 0.36 / h, sub, ha="left", va="top", fontsize=9.5, color="#444444")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------------------------------
# Figure: the same kernel, timed the ways people do it
# ---------------------------------------------------------------------------------------
METHODS = [
    ("graph", "Graph replay, rotating copies\n(our reference)"),
    ("cudagraph", "do_bench_cudagraph"),
    ("dobench", "do_bench"),
    ("proton", "do_bench_proton"),
    ("events_each", "Event pair around every kernel"),
    ("events_loop", "One event pair around a plain loop"),
    ("trace", "rocprofv3 kernel trace"),
]


def fig_tools():
    full = load("tools/summary.json")["full"]
    kernels = ["read1m", "read64", "skinny64", "gemm_pb"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    ys = np.arange(len(METHODS))[::-1]
    for ax, k in zip(axes, kernels):
        d = full[k]
        vals = np.array([d[m]["pct_of_median"] - 100 for m, _ in METHODS])
        ax.axvline(0, color=GREY, lw=1, ls="--")
        ax.hlines(ys, 0, vals, color=KERNEL_COLORS[k], alpha=0.35, lw=2)
        ax.scatter(vals, ys, color=KERNEL_COLORS[k], s=45, zorder=3)
        for x, y in zip(vals, ys):
            ax.annotate(f"{x:+.0f}%", (x, y), textcoords="offset points", xytext=(6 if x >= 0 else -6, 0),
                        ha="left" if x >= 0 else "right", va="center", fontsize=8)
        lo, hi = vals.min(), vals.max()
        pad = 0.28 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(f"{KERNEL_NAMES[k]}\n{d['_spread_pct']:.0f}% between methods", fontsize=10)
        ax.set_xlabel("against the median of the methods (%)")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([n for _, n in METHODS])
    title(fig, "The same kernel, timed the ways people do it",
          "MI355X, each method alone in its own process, mean of 3 processes. Longer time is to the right.")
    save(fig, "figure-tools-methods.png")


# ---------------------------------------------------------------------------------------
# Figure: the ladder (waterfall)
# ---------------------------------------------------------------------------------------
STEPS = [("naive", "0 Naive loop"), ("graph", "1 Graph\nreplay"), ("cold", "2 Rotating\ncopies"),
         ("data", "3 Random\ninput data"), ("settled", "4 Long\nwarm-up")]


def fig_ladder():
    lad = load("ladder/summary.json")
    kernels = ["gemm_pb", "read64", "read1m"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, k in zip(axes, kernels):
        vals = [lad[k][s]["vs_settled_pct"] for s, _ in STEPS]
        rng = [lad[k][s]["range_pct"] for s, _ in STEPS]
        x = np.arange(len(STEPS))
        cols = [RED if v > 0.5 else (GREEN if v < -0.5 else GREY) for v in vals]
        ax.bar(x, vals, color=cols, alpha=0.85)
        ax.axhline(0, color="black", lw=1)
        for xi, v, r in zip(x, vals, rng):
            ax.annotate(f"{v:+.1f}%\n±{r / 2:.1f}", (xi, v), textcoords="offset points",
                        xytext=(0, 4 if v >= 0 else -4), ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in STEPS], fontsize=8)
        ax.set_title(KERNEL_NAMES[k].replace("\n", " "), fontsize=10)
        ax.set_ylabel("time against the last step (%)")
        lo, hi = min(vals + [0]), max(vals + [0])
        ax.set_ylim(lo - 0.25 * (hi - lo) - 1, hi + 0.3 * (hi - lo) + 1)
    title(fig, "Fixing a naive benchmark one step at a time",
          "MI355X, each step added on top of the previous ones. Bars: mean of 3 fresh processes; ± half the range between them.")
    save(fig, "figure-ladder-waterfall.png")


# ---------------------------------------------------------------------------------------
# Figure: a plain loop against a graph (to scale)
# ---------------------------------------------------------------------------------------
TRACES = os.path.join(MRE, "results/e1/pftrace")    # rocprofv3 --sys-trace CSVs (HIP API and kernel traces)
HOST_C, KERN_C = "#4fa3d9", "#1f4e79"
GRAPH_KERNELS = 16    # the graph-replay panel: two consecutive launches of graphs of this many kernels


def _csv(name):
    import csv
    return list(csv.DictReader(open(os.path.join(TRACES, name))))


def _lanes(ax, title_text, xmax):
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["Host thread", "GPU"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0, xmax)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title_text, fontsize=10, loc="left")


def _arrow(ax, x0, x1):
    ax.annotate("", xy=(x1, 0.32), xytext=(x0, 0.68),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.1, shrinkA=0, shrinkB=0))


def fig_timeline_schematic():
    """A plain loop and graph replay of the 1 MiB read, as a schematic drawn to scale from untraced measurements
    (tracing lengthens the host calls and floors back-to-back kernels, so the system traces are not to scale):
      loop   a kernel every 9.4 us (one event pair around the loop); the kernel runs for 2.95 us; the host's launch
             call lasts 7.2 us (the Triton launch cost) and the kernel starts as it returns
      graph  two graphs of GRAPH_N kernels of 2.72 us each (graph replay), 2.85 us between graphs (each replay costs
             2.4 to 3.3 us of GPU time); short launch calls, the second issued while the first graph runs, then a wait
    """
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    period, k_loop, launch = 9.4, 2.95, 7.2
    k_graph, replay_gap, graph_n, g_call = 2.72, 2.85, 12, 4.0
    xmax = 80
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 4.8))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.78, bottom=0.11, hspace=0.9)

    t = 0.0
    while t + launch + k_loop <= xmax:
        a1.broken_barh([(t, launch)], (0.7, 0.6), color=HOST_C)
        a1.broken_barh([(t + launch, k_loop)], (-0.3, 0.6), color=KERN_C)
        _arrow(a1, t + launch, t + launch + 0.15)
        t += period
    _lanes(a1, f"Plain loop: each kernel waits for its own launch call; the GPU is idle {period - k_loop:.2f} of every {period} µs", xmax)

    g0 = 2.0
    starts = [g0 + g_call]
    starts.append(starts[0] + graph_n * k_graph + replay_gap)
    calls = [(g0, g_call), (g0 + g_call + 6.0, g_call)]
    for i, ((cs, cd), gs) in enumerate(zip(calls, starts)):
        a2.broken_barh([(cs, cd)], (0.7, 0.6), color=HOST_C)
        for j in range(graph_n):
            a2.broken_barh([(gs + j * k_graph, k_graph)], (-0.3, 0.6), color=KERN_C if i == 0 else "#3b78b0",
                           edgecolor="white", linewidth=0.5)
        _arrow(a2, cs + cd, gs)
        a2.text(gs + graph_n * k_graph / 2, -0.48, f"graph {i + 1}: {graph_n} kernels", ha="center", va="top",
                fontsize=8, color="#444444")
    wait_s = calls[1][0] + calls[1][1]
    wait_e = starts[1] + graph_n * k_graph
    a2.broken_barh([(wait_s, wait_e - wait_s)], (0.85, 0.3), color="#c9c9c9")
    a2.text((wait_s + wait_e) / 2, 1.0, "host waits for the GPU", ha="center", va="center", fontsize=8, color="#444444")
    _lanes(a2, "Graph replay: one short launch call per graph; the host queues the next graph while the GPU runs", xmax)
    a2.set_ylim(-1.0, 1.6)
    for a in (a1, a2):
        a.set_xlabel("time (µs)")
    a1.legend(handles=[Patch(color=HOST_C, label="launch call on the host"), Patch(color=KERN_C, label="kernel on the GPU"),
                       Line2D([], [], color=RED, label="launch call → its first kernel")],
              loc="lower left", bbox_to_anchor=(0, 1.2), ncol=3, fontsize=8, frameon=False)
    fig.text(0.01, 0.985, "In a plain loop, a short kernel waits for the host", ha="left", va="top", fontsize=13,
             fontweight="bold")
    fig.text(0.01, 0.925, "MI355X, 1 MiB read. Schematic drawn to scale from untraced measurements; the host calls' "
             "durations in the graph panel are illustrative.", ha="left", va="top", fontsize=9.5, color="#444444")
    save(fig, "figure-loop-vs-graph-schematic.png")


def fig_timeline():
    """A plain loop and graph replay of the 1 MiB read, from rocprofv3 system traces: host calls on top,
    kernels below, an arrow from each launch call to the first kernel it issued (same correlation ID). Tracing
    lengthens the host calls (a kernel every 14.3 us in the loop, against 9.4 untraced). The graph panel shows
    two consecutive launches of 16-kernel graphs from the same run."""
    xmax = 180
    d = cached("timeline", lambda: _timeline_data(xmax))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 5.0))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.80, bottom=0.11, hspace=0.85)
    for s, e, ks, ke in d["loop"]:
        a1.broken_barh([(s, e - s)], (0.7, 0.6), color=HOST_C)
        a1.broken_barh([(ks, ke - ks)], (-0.3, 0.6), color=KERN_C)
        _arrow(a1, e, ks)
    _lanes(a1, "Plain loop: the host launches one kernel at a time, and the GPU is idle between kernels", xmax)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    a1.legend(handles=[Patch(color=HOST_C, label="launch call on the host"), Patch(color=KERN_C, label="kernel on the GPU"),
                       Line2D([], [], color=RED, label="launch call → its kernel")],
              loc="lower left", bbox_to_anchor=(0, 1.18), ncol=3, fontsize=8, frameon=False)
    for i, ((s, e, kk), col) in enumerate(zip(d["graphs"], (KERN_C, "#3b78b0"))):
        a2.broken_barh([(s, e - s)], (0.7, 0.6), color=HOST_C)
        a2.text(s, 1.42, f"launch {i + 1}", ha="left", va="bottom", fontsize=8, color="#444444")
        for ks_, ke_ in kk:
            a2.broken_barh([(ks_, ke_ - ks_)], (-0.3, 0.6), color=col, edgecolor="white", linewidth=0.4)
        _arrow(a2, e, kk[0][0])
        a2.text((kk[0][0] + kk[-1][1]) / 2, -0.48, f"graph {i + 1}: {len(kk)} kernels", ha="center", va="top",
                fontsize=8, color="#444444")
    _lanes(a2, "Graph replay: one launch call per graph; the host issues the next launch while the previous graph runs", xmax)
    a2.set_ylim(-1.0, 1.75)
    for a in (a1, a2):
        a.set_xlabel("time (µs)")
    fig.text(0.01, 0.985, "In a plain loop, a short kernel waits for the host", ha="left", va="top", fontsize=13,
             fontweight="bold")
    fig.text(0.01, 0.925, "MI355X, 1 MiB read, rocprofv3 system traces. Tracing lengthens the host calls, so read the "
             "figure for the pattern, not the durations.", ha="left", va="top", fontsize=9.5, color="#444444")
    save(fig, "figure-loop-vs-graph.png")


def _timeline_data(xmax):
    """Launch calls and kernels (us from the first launch drawn) from the two system traces."""
    hip = sorted((r for r in _csv("read1_noevents_unblocked_hip_api_trace.csv")
                  if r["Function"] == "hipModuleLaunchKernel"), key=lambda r: int(r["Start_Timestamp"]))
    kern = {r["Correlation_Id"]: r for r in _csv("read1_noevents_unblocked_kernel_trace.csv")
            if r["Kernel_Name"] == "read_kernel"}
    t0 = int(hip[100]["Start_Timestamp"])
    us = lambda r, f: (int(r[f]) - t0) / 1e3
    loop = []
    for r in hip[100:130]:
        k = kern[r["Correlation_Id"]]
        if us(k, "End_Timestamp") > xmax:
            break
        loop.append([us(r, "Start_Timestamp"), us(r, "End_Timestamp"), us(k, "Start_Timestamp"), us(k, "End_Timestamp")])
    allg = sorted((r for r in _csv("graph_read1_hip_api_trace.csv") if r["Function"] == "hipGraphLaunch"),
                  key=lambda r: int(r["Start_Timestamp"]))
    by = {}
    for k in sorted((r for r in _csv("graph_read1_kernel_trace.csv") if r["Kernel_Name"] == "read_stamped_kernel"),
                    key=lambda r: int(r["Start_Timestamp"])):
        by.setdefault(k["Correlation_Id"], []).append(k)
    n = lambda r: len(by.get(r["Correlation_Id"], []))
    i0 = next(i for i in range(len(allg) - 1) if n(allg[i]) == GRAPH_KERNELS and n(allg[i + 1]) == GRAPH_KERNELS)
    t0 = int(allg[i0]["Start_Timestamp"])
    graphs = [[us(r, "Start_Timestamp"), us(r, "End_Timestamp"),
               [[us(k, "Start_Timestamp"), us(k, "End_Timestamp")] for k in by[r["Correlation_Id"]]]]
              for r in allg[i0:i0 + 2]]
    return dict(loop=loop, graphs=graphs)


# ---------------------------------------------------------------------------------------
# Figure: a warm cache flatters every kind of kernel
# ---------------------------------------------------------------------------------------
def fig_warm():
    w = load("warm/summary.json")
    ks = ["read64", "gemm_lp", "gemm_pb"]
    vals = [w[k][k]["one_set"]["us_vs_base_pct"] for k in ks]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    y = np.arange(len(ks))[::-1]
    ax.barh(y, vals, color=[KERNEL_COLORS.get(k, MI355X) if k != "gemm_lp" else "#5b8fd1" for k in ks])
    for yi, v in zip(y, vals):
        ax.text(v - 0.2, yi, f"{v:.1f}%", ha="right", va="center", fontsize=9)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([KERNEL_NAMES[k].replace("\n", " ") for k in ks])
    ax.set_xlim(min(vals) * 1.35, 1)
    ax.set_xlabel("time with one set of buffers, against rotating copies (%)")
    title(fig, "A warm cache flatters every kind of kernel",
          "MI355X, the same kernels replaying one set of buffers instead of rotating through copies.")
    save(fig, "figure-warm-cache.png")


# ---------------------------------------------------------------------------------------
# Figure: time against clock (input data and clock caps)
# ---------------------------------------------------------------------------------------
def fig_clock():
    fills = load("fills/summary.json")["gemm_pb"]["gemm_pb"]
    runs = load("lock/summary.json")["runs"]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    cyc_r = fills["randn"]["cycles"]
    cyc_z = fills["zeros"]["cycles"]
    clk = np.linspace(1050, 2350, 100)
    ax.plot(clk, cyc_r / clk, color=MI355X, lw=1, alpha=0.6, label="constant cycles (random data)")
    ax.plot(clk, cyc_z / clk, color=RED, lw=1, ls="--", alpha=0.6, label="constant cycles (zeros)")
    names = dict(randn="random normal", zeros="zeros", ones="ones", trig="trig pattern", uniform="uniform",
                 hpl="HPL-style", randn_bf16="random normal, bf16")
    offsets = dict(randn=(12, 14), zeros=(8, -12), ones=(-8, 10), randn_bf16=(8, 6))
    for c, d in fills.items():
        col = RED if c in ("zeros", "ones") else MI355X
        ax.scatter(d["clk_mhz"], d["us"], color=col, s=55, zorder=3, edgecolor="white")
        if c in offsets:
            ax.annotate(names[c], (d["clk_mhz"], d["us"]), textcoords="offset points", xytext=offsets[c],
                        ha="right" if offsets[c][0] < 0 else "left", fontsize=8)
    cap_offsets = {"1400": (8, -12), "1670": (-10, -14), "1700": (-10, -16)}
    for lab, r in runs.items():
        cap = lab.replace("lock_", "")
        if not cap.startswith("sclk"):
            continue
        mhz = cap[4:].split("_")[0]
        for cond, col in (("gemm_pb", MI355X), ("gemm_pb_zeros", RED)):
            d = r["res"].get(cond)
            if d:
                ax.scatter(d["clk_mhz"], d["us"], marker="s", facecolor="none", edgecolor=col, s=50, zorder=3)
        d = r["res"]["gemm_pb"]
        if mhz in cap_offsets and not cap.endswith(("_r1", "_r2")):
            off = cap_offsets[mhz]
            ax.annotate(f"cap {mhz} MHz", (d["clk_mhz"], d["us"]), textcoords="offset points", xytext=off,
                        ha="right" if off[0] < 0 else "left", fontsize=8, color="#444444")
    ax.scatter([], [], color=GREY, s=55, label="uncapped, by input data")
    ax.scatter([], [], marker="s", facecolor="none", edgecolor=GREY, s=50, label="under a clock cap (3 runs at 1670 and 1700 MHz)")
    ax.scatter([], [], color=MI355X, s=20, label="random-like data")
    ax.scatter([], [], color=RED, s=20, label="zeros or ones")
    ax.set_xlabel("measured clock (MHz, mean over the run)")
    ax.set_ylabel("time per dispatch (µs)")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    title(fig, "The input data and the clock cap move the time through the clock",
          "MI355X, GEMM 4096×4096×8192 (power-bound). Every point sits near a curve of constant cycles.")
    save(fig, "figure-time-vs-clock.png")


# ---------------------------------------------------------------------------------------
# Figure: warm-up from cold
# ---------------------------------------------------------------------------------------
def _bins(t, y, w, edges):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (t >= a) & (t < b) & np.isfinite(y)
        out.append(np.average(y[s], weights=w[s]) if s.any() else np.nan)
    return np.array(out)


def _warmup_data():
    import power_limit as pl
    out = os.path.join(MRE, "results/stop/power_limit")
    edges = np.logspace(-3, np.log10(290), 70)
    mid = np.sqrt(edges[:-1] * edges[1:])
    curves = []
    for r in range(3):
        v = pl.view_own(out, f"cold_deep_r{r}")
        t = (v["start"] + v["end"]) / 2 - v["t_zero"]
        pct = 100 * (v["us"] / v["ref_span"] - 1)
        curves.append(_bins(t, pct, v["n"], edges))
    c = np.array(curves)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        lo, hi, mean = np.nanmin(c, 0), np.nanmax(c, 0), np.nanmean(c, 0)
    return dict(mid=_nan_to_none(mid), lo=_nan_to_none(lo), hi=_nan_to_none(hi), mean=_nan_to_none(mean))


def fig_warmup():
    d = cached("warmup", _warmup_data)
    arr = lambda k: np.array([np.nan if x is None else x for x in d[k]])
    mid, lo, hi, mean = arr("mid"), arr("lo"), arr("hi"), arr("mean")
    fig, (ax, az) = plt.subplots(1, 2, figsize=(14, 4.6))
    for a in (ax, az):
        a.fill_between(mid, lo, hi, color=MI355X, alpha=0.25, lw=0)
        a.plot(mid, mean, color=MI355X, lw=1.8, label="MI355X, 3 runs from a cooled GPU (band: min to max)")
        a.axhline(0, color="black", lw=1)
        a.set_xscale("log")
        a.set_xlabel("time since the first dispatch (s, log scale)")
    ax.plot([0.001, 0.02], [-20.2, -20.2], color=MI450, lw=3, solid_capstyle="butt",
            label="MI450, mean over the first 20 ms (summary value)")
    ax.annotate("MI450 curve to come", (0.02, -20.2), textcoords="offset points", xytext=(6, -3), fontsize=8,
                color=MI450)
    ax.set_xlim(0.001, 290)
    ax.set_ylabel("time per dispatch against\nthe run's own late level (%)")
    ax.set_title("The whole run: slow for the first 30 ms", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    az.set_xlim(0.1, 290)
    az.set_ylim(-1.6, 0.6)
    az.set_title("Zoomed: about 1% fast, drifting slower for a minute as the GPU heats", fontsize=10)
    title(fig, "From cold, the power-bound GEMM takes minutes to settle",
          "GEMM 4096×4096×8192 (power-bound). MI450 starts fast instead; its curve will be drawn on the same axes.")
    save(fig, "figure-warmup-from-cold.png")


# ---------------------------------------------------------------------------------------
# Figure: the boost after a pause
# ---------------------------------------------------------------------------------------
MI450_BOOST_20MS = {5: (6.1, 6.6), 10: (12.7, 14.3), 20: (18.1, 19.2)}   # throughput over the first 20 ms, %


def _boost_data():
    import power_limit as pl
    out = os.path.join(MRE, "results/stop/power_limit")
    runs = []
    for r in range(3):
        v = pl.view_own(out, f"gap0.005_r{r}")
        t = ((v["start"] + v["end"]) / 2 - v["t_zero"]) * 1e3
        pct = 100 * (v["us"] / v["ref_span"] - 1)
        s = (t >= 0) & (t <= 100) & np.isfinite(pct)
        runs.append(dict(t=_nan_to_none(t[s]), pct=_nan_to_none(pct[s])))
    gaps, vals = _boost_first20(json.load(open(os.path.join(out, "summary.json"))))
    return dict(runs=runs, gaps_ms=[float(g) for g in gaps], first20=[float(v) for v in vals])


def fig_boost():
    d = cached("boost", _boost_data)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for r, run in enumerate(d["runs"]):
        a1.plot(run["t"], run["pct"], color=MI355X, lw=1, alpha=0.75, label="MI355X, 3 runs" if r == 0 else None)
    a1.axhline(0, color="black", lw=1)
    a1.axvspan(0, 20, color=MI450, alpha=0.08, lw=0)
    a1.annotate("MI450 runs about 6% faster\nover these 20 ms (curve to come)", (20, 15), xytext=(45, 20),
                fontsize=8, color=MI450, arrowprops=dict(arrowstyle="->", color=MI450))
    a1.set_xlabel("time since the end of a 5 ms pause (ms)")
    a1.set_ylabel("time per dispatch against\nthe run before the pause (%)")
    a1.set_title("After a 5 ms pause: one fast replay, then about 20 ms slow", fontsize=10)
    a1.legend(loc="lower right", fontsize=8, frameon=False)

    gaps_ms, vals = d["gaps_ms"], d["first20"]
    a2.plot(gaps_ms, vals, "o-", color=MI355X, label="MI355X (3 runs per pause)")
    g = sorted(MI450_BOOST_20MS)
    m = [np.mean(MI450_BOOST_20MS[x]) for x in g]
    e = [(MI450_BOOST_20MS[x][1] - MI450_BOOST_20MS[x][0]) / 2 for x in g]
    a2.errorbar(g, m, yerr=e, fmt="s-", color=MI450, capsize=3, label="MI450 (range of runs)")
    a2.axhline(0, color="black", lw=1)
    a2.set_xscale("log")
    a2.set_xlabel("length of the pause (ms, log scale)")
    a2.set_ylabel("throughput over the next 20 ms,\nagainst before the pause (%)")
    a2.set_title("The next 20 ms, by pause length", fontsize=10)
    a2.legend(fontsize=8, frameon=False)
    title(fig, "Idle time changes the next kernel's speed, in opposite directions on the two GPUs",
          "GEMM 4096×4096×8192 (power-bound), in a sustained run interrupted by a pause.")
    save(fig, "figure-boost-after-pause.png")


def _boost_first20(summ):
    """MI355X throughput over the first 20 ms after each pause (bins: % faster over 0-5 and 5-20 ms), weighted
    5 and 15 ms, mean over the runs of each pause."""
    by = {}
    for d in summ:
        if d.get("kind") != "gap" or not d.get("gap") or d["gap"] > 1.0:
            continue
        a, b = d["bins"][0], d["bins"][1]
        by.setdefault(d["gap"] * 1e3, []).append((5 * a + 15 * b) / 20)
    g = sorted(by)
    return g, [float(np.mean(by[x])) for x in g]


# ---------------------------------------------------------------------------------------
# Figure: repeatable is not the same as realistic
# ---------------------------------------------------------------------------------------
def fig_one_axis():
    parts = load("parts/summary.json")["gemm_pb (recipe, one process)"]["per_gpu"]
    nb = load("neighbours/summary.json")["gemm_pb"]
    gpus = np.array(list(parts.values()))
    gpu_pct = 100 * (gpus / gpus.mean() - 1)
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.axvspan(-0.095, 0.095, color=MI355X, alpha=0.25, lw=0)
    ax.text(0, 2.35, "our method,\nrepeated in new processes\n(range 0.19%)", ha="center", fontsize=8, color=MI355X)
    ax.scatter(gpu_pct, np.full(len(gpu_pct), 1), color=GREY, s=45, zorder=3)
    ax.text(gpu_pct.max() + 0.3, 1, "the 8 GPUs of one node\n(2.2% apart)", va="center", fontsize=8)
    lab = {"spin50": "next to a light kernel", "read50": "next to a 64 MiB read", "spin90": "light kernel, 10% of the time",
           "v9_50": "next to another\npower-bound GEMM"}
    below = {"spin50": True, "read50": False, "spin90": True, "v9_50": True}
    for c, text in lab.items():
        v = nb[c]["us_vs_base_pct"]
        ax.scatter(v, 0, color=RED, s=55, zorder=3)
        ax.annotate(f"{text} ({v:+.1f}%)", (v, 0), textcoords="offset points", xytext=(0, -12 if below[c] else 12),
                    ha="center", va="top" if below[c] else "bottom", fontsize=8)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["among neighbours", "on another GPU"])
    ax.set_ylim(-1.1, 3.1)
    ax.set_xlim(-10.5, 3)
    ax.set_xlabel("time against our method's result (%)")
    ax.grid(axis="y", visible=False)
    title(fig, "Repeatable is not the same as realistic",
          "MI355X, GEMM 4096×4096×8192 (power-bound). Our method repeats; the same kernel among other kernels does not run at that speed.")
    save(fig, "figure-repeatable-vs-realistic.png")


if __name__ == "__main__":
    for f in (fig_tools, fig_ladder, fig_timeline, fig_warm, fig_clock, fig_warmup, fig_boost, fig_one_axis):
        f()
    with open(CACHE_PATH, "w") as fh:
        json.dump(_cache, fh, indent=0)
    print("wrote", os.path.basename(CACHE_PATH))
