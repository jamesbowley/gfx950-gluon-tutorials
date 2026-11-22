"""Stage 1 analysis: each method's number and overhead, without a ground truth.

    python s1_analyze.py results/s1/run1

Per point (kernel, size), medians over repeats (spread = max - min over repeats, % of median):
  events_eager      median per-iteration event time, eager loop                      (method 1)
  events_graph      graph replay time / N                                            (method 2)
  events_blocked    median per-iteration event time, blocking kernel                 (method 3)
  trace_eager       median trace duration, plain eager launches (eager_bulk block)    (method 4)
  trace_graph       median trace duration inside a graph                             (method 5)
  wall_single       host clock around launch + synchronize                           (cross-check A)
  stamp_span_graph  last wave end - first wave start, inside a graph (read_st only)   (cross-check B)
Overheads:
  slope_a, slope_b  fit T(n) = a + b n over graphs of n dispatches (events per replay)
  trace_perturb     graph replay / N under the trace minus without it (per dispatch)
  gaps              trace gap, stamp gap, and throughput gap (graph / N - stamp span)
Size fits: per method, t = c + bytes / BW on the two largest sizes of read and skinny; c is
the method's fixed cost.

Writes overhead.csv, size_fit.csv and figures (methods.png, slope.png, size_fit.png).
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

med = lambda v: float(np.nanmedian(v)) if v is not None and len(v) else np.nan


def block(r, name):
    for b in r["blocks"]:
        if b["name"] == name:
            return b
    return {}


def fit_line(x, y):
    A = np.vstack([np.ones_like(x), x]).T
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    return a, b


def metrics(plain, traced):
    m = {}
    N = plain["n"]
    m["events_eager"] = med(block(plain, "eager_events").get("event_us"))
    m["events_blocked"] = med(block(plain, "blocked_events").get("event_us"))
    m["events_graph"] = med(block(plain, "graph").get("replay_us")) / N
    m["bulk_event_per_dispatch"] = block(plain, "eager_bulk").get("event_total_us", np.nan) / N
    m["bulk_host_per_dispatch"] = block(plain, "eager_bulk").get("host_total_us", np.nan) / N
    m["eager_events_host_per_iter"] = block(plain, "eager_events").get("host_total_us", np.nan) / N
    m["wall_single"] = med(block(plain, "wall_single").get("wall_us"))
    for name in ("eager_events", "blocked_events", "eager_bulk", "graph"):
        b = block(plain, name)
        if "stamp_span_us" in b:
            m[f"stamp_span_{name}"] = med(b["stamp_span_us"])
            m[f"stamp_gap_{name}"] = med(b["stamp_gap_us"])
    if traced:
        m["trace_eager"] = med(block(traced, "eager_bulk").get("trace_us"))
        m["trace_eager_with_events"] = med(block(traced, "eager_events").get("trace_us"))
        m["trace_blocked_with_events"] = med(block(traced, "blocked_events").get("trace_us"))
        m["trace_graph"] = med(block(traced, "graph").get("trace_us"))
        for name in ("eager_events", "blocked_events", "eager_bulk", "graph"):
            m[f"trace_gap_{name}"] = med(block(traced, name).get("trace_gap_us"))
        tg = block(traced, "graph")
        if tg.get("trace_start_ns"):
            st = np.array(tg["trace_start_ns"][:N])
            m["trace_graph_period"] = float(np.median(np.diff(st))) / 1e3
        m["events_graph_traced"] = med(tg.get("replay_us")) / N
        m["trace_perturb_graph"] = m["events_graph_traced"] - m["events_graph"]
        m["events_eager_traced"] = med(block(traced, "eager_events").get("event_us"))
        m["bulk_event_per_dispatch_traced"] = block(traced, "eager_bulk").get("event_total_us", np.nan) / N
        m["trace_perturb_eager_bulk"] = m["bulk_event_per_dispatch_traced"] - m["bulk_event_per_dispatch"]
    if "stamp_span_graph" in m:
        m["throughput_gap_graph"] = m["events_graph"] - m["stamp_span_graph"]
    sl = block(plain, "slope")
    if sl:
        ns = np.array(sl["ns"], float)
        T = np.array([med(sl["replay_us"][str(int(n))]) for n in ns])
        keep = ns >= 4
        a, b = fit_line(ns[keep], T[keep])
        m["slope_a"], m["slope_b"] = a, b
        m["slope_T1"] = T[0]
        m["_slope_curve"] = (ns, T)
    return m


def load(run):
    rows, curves = [], {}
    for p in sorted(glob.glob(os.path.join(run, "*_plain_r*.json"))):
        plain = json.load(open(p))
        tp = p.replace("_plain_", "_trace_")
        traced = json.load(open(tp)) if os.path.exists(tp) else None
        m = metrics(plain, traced)
        tag = os.path.basename(p)[:-5]
        prefix, _, rep = tag.rsplit("_", 2)
        kernel = max((k for k in ORDER if prefix.startswith(k + "_")), key=len)
        size = prefix[len(kernel) + 1:]
        rep = int(rep[1:])
        curves[(kernel, str(size), rep)] = m.pop("_slope_curve", None)
        rows.append(dict(kernel=kernel, size=str(size), rep=rep, bytes=plain.get("bytes", 0), **m))
    return pd.DataFrame(rows), curves


def aggregate(df):
    keys = ["kernel", "size"]
    num = [c for c in df.columns if c not in keys + ["rep"]]
    agg = df.groupby(keys)[num].median()
    spread = df.groupby(keys)[num].agg(lambda s: (s.max() - s.min()) / abs(s.median()) * 100
                                       if s.median() else np.nan)
    for c in ("events_eager", "events_graph", "events_blocked", "trace_eager", "trace_graph", "wall_single"):
        if c in spread:
            agg[c + "_spread_pct"] = spread[c]
    return agg.reset_index()


ORDER = ["empty", "null", "nullw", "read_st", "read", "skinny", "square"]
METHODS = [("events_eager", "1 events, eager", "tab:blue"),
           ("events_graph", "2 events, graph / N", "tab:green"),
           ("events_blocked", "3 events, blocked", "tab:purple"),
           ("trace_eager", "4 trace, eager", "tab:orange"),
           ("trace_graph", "5 trace, graph", "tab:red"),
           ("wall_single", "wall clock", "tab:gray"),
           ("stamp_span_graph", "in-kernel span, graph", "k")]


def sort_key(df):
    def size_num(s):
        try:
            return float(s)
        except ValueError:
            return 0.0
    return df.assign(_k=df.kernel.map(ORDER.index), _s=df["size"].map(size_num)).sort_values(["_k", "_s"]).drop(columns=["_k", "_s"])


def plot_methods(agg, run):
    agg = sort_key(agg)
    labels = [f"{k}\n{s}" for k, s in zip(agg.kernel, agg["size"])]
    x = np.arange(len(agg))
    w = 0.12
    fig, ax = plt.subplots(figsize=(max(12, len(agg) * 1.1), 5.5))
    for i, (col, lab, colr) in enumerate(METHODS):
        if col in agg:
            ax.bar(x + (i - 3) * w, agg[col], w, label=lab, color=colr)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("us per dispatch (median over 3 processes)")
    ax.grid(alpha=0.3, which="both", axis="y")
    ax.legend(fontsize=8, ncol=4)
    ax.set_title("Stage 1: the same dispatches timed by each method (inputs rotated over >= 1 GiB)")
    fig.tight_layout()
    fig.savefig(os.path.join(run, "methods.png"), dpi=110)
    plt.close(fig)


def plot_slope(curves, run):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    by = {}
    for (k, s, rep), c in curves.items():
        if c is not None:
            by.setdefault((k, s), []).append(c[1])
            ns = c[0]
    items = sorted(by.items(), key=lambda kv: (ORDER.index(kv[0][0]), kv[0][1]))
    colours = plt.cm.tab20(np.linspace(0, 1, max(len(items), 2)))
    for i, ((k, s), Ts) in enumerate(items):
        T = np.median(np.array(Ts), axis=0)
        ax.plot(ns, T / ns, "os^vD"[i % 5] + "-", ms=4, color=colours[i], label=f"{k} {s}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("dispatches per graph, n")
    ax.set_ylabel("replay time / n (us)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Graph replay time per dispatch vs graph size (events around each replay)")
    fig.tight_layout()
    fig.savefig(os.path.join(run, "slope.png"), dpi=110)
    plt.close(fig)


def size_fit(agg, run):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, kernel in zip(axes, ("read", "skinny")):
        d = agg[agg.kernel == kernel].copy()
        if d.empty:
            continue
        d["sz"] = d["size"].astype(float)
        d = d.sort_values("sz")
        for col, lab, colr in METHODS[:6]:
            if col not in d:
                continue
            x, y = d["bytes"].values.astype(float), d[col].values
            ok = ~np.isnan(y)
            if ok.sum() < 3:
                continue
            c, inv_bw = fit_line(x[ok][-2:], y[ok][-2:])
            rows.append(dict(kernel=kernel, method=col, fixed_cost_us=c,
                             fit_gbps=1e-3 / inv_bw if inv_bw > 0 else np.nan,
                             **{f"excess_at_{s}": yy - (c + xx * inv_bw) for s, xx, yy in zip(d["size"], x, y)}))
            ax.plot(x / 2**20, y, "o", color=colr, label=lab)
            xs = np.geomspace(x.min(), x.max(), 50)
            ax.plot(xs / 2**20, c + xs * inv_bw, "-", color=colr, lw=0.8, alpha=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("bytes per dispatch (MiB)")
        ax.set_ylabel("us per dispatch")
        ax.set_title(f"{kernel}: methods vs size; lines fit the two largest sizes")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(run, "size_fit.png"), dpi=110)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(run, "size_fit.csv"), index=False, float_format="%.3f")
    return pd.DataFrame(rows)


def main():
    run = sys.argv[1]
    df, curves = load(run)
    agg = sort_key(aggregate(df))
    agg.to_csv(os.path.join(run, "overhead.csv"), index=False, float_format="%.3f")
    df.to_csv(os.path.join(run, "overhead_per_rep.csv"), index=False, float_format="%.3f")
    plot_methods(agg, run)
    plot_slope(curves, run)
    sf = size_fit(agg, run)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = ["kernel", "size", "events_eager", "events_blocked", "events_graph", "trace_eager",
            "trace_graph", "wall_single", "stamp_span_graph", "slope_a", "slope_b", "slope_T1"]
    print(agg[[c for c in show if c in agg]].round(2).to_string(index=False))
    show2 = ["kernel", "size", "trace_gap_eager_events", "trace_gap_blocked_events", "trace_gap_eager_bulk",
             "trace_gap_graph", "stamp_gap_eager_bulk", "stamp_gap_graph", "throughput_gap_graph",
             "trace_graph_period", "events_graph_traced", "trace_perturb_graph", "trace_perturb_eager_bulk",
             "bulk_host_per_dispatch", "eager_events_host_per_iter"]
    print()
    print(agg[[c for c in show2 if c in agg]].round(2).to_string(index=False))
    if not sf.empty:
        print()
        print(sf[["kernel", "method", "fixed_cost_us", "fit_gbps"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
