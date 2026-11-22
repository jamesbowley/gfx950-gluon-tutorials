"""Plots and summary table for Experiment 1 (output of e1_run.py).

    python e1_plot.py results/e1/run1

Writes into the run directory:
  summary.csv                    one row per (kernel, size, config, block): medians over repeats
  timeline_<kernel>.png          time per iteration against time since the first dispatch
  methods_vs_duration.png        each method's median against the kernel's trace duration
  gaps.png                       distribution of trace gaps between dispatches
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

SERIES = [  # (config, column, label, colour)
    ("A", "event_us", "events (A)", "tab:blue"),
    ("B", "event_us", "events under trace (B)", "tab:cyan"),
    ("B", "trace_us", "trace with events (B)", "tab:orange"),
    ("C", "trace_us", "trace only (C)", "tab:red"),
]
SIZE_UNIT = dict(read="MiB", skinny="K=", square="K=", empty="grid")


def size_label(kernel, size):
    u = SIZE_UNIT[kernel]
    return f"{u}{size:g}" if u.endswith("=") else f"{size:g} {u}"


def load(run):
    recs = []
    for meta_path in sorted(glob.glob(os.path.join(run, "*.json"))):
        if meta_path.endswith("run_args.json"):
            continue
        meta = json.load(open(meta_path))
        tag = meta["tag"]
        df = pd.read_csv(os.path.join(run, tag + ".csv"))
        tpath = os.path.join(run, tag + "_trace.csv")
        if os.path.exists(tpath):
            t = pd.read_csv(tpath)
            df["trace_us"] = t["trace_us"].values
            df["gap_us"] = t["gap_us"].values
            df["trace_start_us"] = (t["start_ns"] - t["start_ns"].iloc[0]).values / 1e3
        kernel, size, cfg = tag.split("_")[:3]
        recs.append(dict(tag=tag, kernel=kernel, size=float(size), config=cfg,
                         block=meta["block"], rep=int(tag.split("_r")[-1]), df=df, meta=meta))
    return recs


def summarize(recs):
    rows = []
    for r in recs:
        df = r["df"]
        host_step = np.diff(df["host_enqueue_us"].values)
        row = dict(kernel=r["kernel"], size=r["size"], config=r["config"], block=r["block"],
                   rep=r["rep"], host_us_per_iter=np.median(host_step),
                   host_total_ms=r["meta"]["host_total_ms"])
        tot = r["meta"].get("event_total_us")
        if tot:
            row["event_total_us"] = tot
            row["d_per_iter_us" if r["config"] == "D" else "event_total_per_iter_us"] = tot / len(df)
        if "event_start_us" in df and df["event_start_us"].notna().any():
            row["event_period_us_median"] = np.median(np.diff(df["event_start_us"].values))
        if "trace_start_us" in df:
            row["trace_period_us_median"] = np.median(np.diff(df["trace_start_us"].values))
        for col in ("event_us", "trace_us", "gap_us"):
            if col in df and df[col].notna().any():
                v = df[col].dropna().values
                row[f"{col}_median"] = np.median(v)
                row[f"{col}_p10"] = np.percentile(v, 10)
                row[f"{col}_p90"] = np.percentile(v, 90)
                row[f"{col}_first10_mean"] = v[:10].mean()
        rows.append(row)
    per_rep = pd.DataFrame(rows)
    keys = ["kernel", "size", "config", "block"]
    num = [c for c in per_rep.columns if c not in keys + ["rep"]]
    agg = per_rep.groupby(keys)[num].median().reset_index()
    spread = per_rep.groupby(keys)[[c for c in num if c.endswith("_median")]].agg(
        lambda s: (s.max() - s.min()) / s.median() * 100 if s.median() else np.nan)
    spread.columns = [c.replace("_median", "_rep_spread_pct") for c in spread.columns]
    return agg.merge(spread.reset_index(), on=keys), per_rep


def d_total_ms(recs, kernel, size, block):
    """Median over repeats of configuration D's whole-loop event time (ms), or None."""
    v = [r["meta"].get("event_total_us") for r in recs if r["kernel"] == kernel and r["size"] == size
         and r["config"] == "D" and r["block"] == block]
    v = [x for x in v if x]
    return float(np.median(v)) / 1e3 if v else None


def timeline(recs, run, kernel, rep=0, skip_frac=0.1):
    """Per-iteration time against time, blocked and unblocked side by side on shared axes.
    The y range comes from the points after the first ``skip_frac`` of the run, so the start-up
    does not squash the rest; points outside it are drawn as hollow triangles on the edge."""
    sizes = sorted({r["size"] for r in recs if r["kernel"] == kernel})
    if not sizes:
        return
    fig, axes = plt.subplots(len(sizes), 2, figsize=(14, 3.1 * len(sizes)), squeeze=False)
    for i, size in enumerate(sizes):
        series = {}
        for block in ("off", "on"):
            for cfg, col, label, colour in SERIES:
                m = [r for r in recs if r["kernel"] == kernel and r["size"] == size
                     and r["config"] == cfg and r["block"] == block and r["rep"] == rep]
                if m and col in m[0]["df"] and m[0]["df"][col].notna().any():
                    df = m[0]["df"]
                    x = (df["event_start_us"] if col == "event_us" else df["trace_start_us"]).values / 1e3
                    series[(block, cfg, col)] = (x, df[col].values, label, colour)
        body = np.concatenate([y[x >= skip_frac * x.max()] for x, y, _, _ in series.values()])
        lo, hi = np.percentile(body, 0.5), np.percentile(body, 99.5)
        pad = 0.08 * (hi - lo) + 0.02 * hi
        ylo, yhi = max(0.0, lo - pad), hi + pad
        xmax = max([x.max() for x, _, _, _ in series.values()] +
                   [d or 0 for d in (d_total_ms(recs, kernel, size, b) for b in ("off", "on"))]) * 1.03
        n = recs[0]["meta"]["n"]
        win = max(5, n // 40)
        for j, block in enumerate(("off", "on")):
            ax = axes[i][j]
            for (b, cfg, col), (x, y, label, colour) in series.items():
                if b != block:
                    continue
                inside = (y >= ylo) & (y <= yhi)
                ax.plot(x[inside], y[inside], ".", ms=2, color=colour, alpha=0.25)
                for sel, mk, edge in ((y > yhi, "^", yhi), (y < ylo, "v", ylo)):
                    if sel.any():
                        ax.plot(x[sel], np.full(sel.sum(), edge), mk, ms=4, mfc="none",
                                color=colour, alpha=0.6)
                roll = pd.Series(y).rolling(win, center=True, min_periods=1).median().values
                ax.plot(x, roll, "-", lw=1.6, color=colour, label=label)
            for b, ls, colr, lab in ((block, "-", "k", "this blocking setting"),
                                     ("on" if block == "off" else "off", "--", "0.55", "the other setting")):
                d = d_total_ms(recs, kernel, size, b)
                if d:
                    ax.axvline(d, ls=ls, color=colr, lw=1.2,
                               label=f"D: end of run with one event pair, {lab}")
                    if b == block:
                        ax.axhline(d * 1e3 / n, ls=":", color="k", lw=1.2, label="D: total time / N")
                        ax.annotate(f"D total / N = {d * 1e3 / n:.2f} us", (0.01, d * 1e3 / n),
                                    xycoords=("axes fraction", "data"), fontsize=7,
                                    xytext=(0, 2), textcoords="offset points")
            ax.set_xlim(0, xmax)
            ax.set_ylim(ylo, yhi)
            ax.set_title(f"{kernel} {size_label(kernel, size)}, blocking {block}", fontsize=10)
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel("us per iteration")
            if i == len(sizes) - 1:
                ax.set_xlabel("time since the loop started (ms)")
    handles, labels = {}, []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(list(handles.values()), list(handles.keys()), loc="upper center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, 0.985))
    fig.suptitle(f"Experiment 1, {kernel}: N dispatches in a plain loop, inputs reused (repeat {rep}). Dots = iterations, "
                 f"lines = rolling median of {win}; y range from the last {100 * (1 - skip_frac):.0f}% of each run, "
                 f"triangles = off-scale points", fontsize=9, y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(os.path.join(run, f"timeline_{kernel}.png"), dpi=110)
    plt.close(fig)


def blocking_compare(summary, run):
    """Median per-iteration time of each method, blocked vs unblocked, relative to D total / N."""
    cols = [("A", "event_us_median", "events (A)"), ("B", "event_us_median", "events under trace (B)"),
            ("B", "trace_us_median", "trace with events (B)"), ("C", "trace_us_median", "trace only (C)"),
            ("D", "d_per_iter_us", "D total / N")]
    pts = summary[["kernel", "size"]].drop_duplicates()
    pts = pts.assign(_k=pts.kernel.map(["read", "skinny", "square", "empty"].index)).sort_values(["_k", "size"])
    fig, ax = plt.subplots(figsize=(15, 6))
    w = 0.08
    xt = []
    for xi, (_, p) in enumerate(pts.iterrows()):
        xt.append(f"{p.kernel}\n{size_label(p.kernel, p['size'])}")
        here = summary[(summary.kernel == p.kernel) & (summary["size"] == p["size"])]
        ref = here[(here.config == "D") & (here.block == "on")]
        if ref.empty or "d_per_iter_us" not in ref:
            continue
        ref = float(ref["d_per_iter_us"].iloc[0])
        for ci, (cfg, col, lab) in enumerate(cols):
            for bi, block in enumerate(("off", "on")):
                s = here[(here.config == cfg) & (here.block == block)]
                if s.empty or col not in s or s[col].isna().all():
                    continue
                v = float(s[col].iloc[0]) / ref
                pos = xi + (ci * 2 + bi - 4.5) * w
                ax.bar(pos, v, w, color=f"C{ci}", alpha=0.45 if block == "off" else 1.0,
                       hatch="//" if block == "off" else None, edgecolor="k", lw=0.3,
                       label=f"{lab}, blocking {block}" if xi == 0 else None)
    ax.set_yscale("log")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xticks(range(len(pts)))
    ax.set_xticklabels(xt, fontsize=8)
    ax.set_ylabel("median per iteration / (D blocked: total / N)")
    ax.grid(alpha=0.3, which="both", axis="y")
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Each method relative to the GPU's back-to-back time per dispatch (one event pair around "
                 "a blocked loop); blocking off hatched/light, on solid; median of 3 processes")
    fig.tight_layout()
    fig.savefig(os.path.join(run, "blocking_compare.png"), dpi=110)
    plt.close(fig)


def methods_vs_duration(summary, run):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    markers = dict(read="o", skinny="s", square="^", empty="x")
    for j, block in enumerate(("off", "on")):
        ax = axes[j]
        ref = summary[(summary.config == "C") & (summary.block == "off")].set_index(["kernel", "size"])["trace_us_median"]
        for cfg, col, label, colour in SERIES:
            s = summary[(summary.config == cfg) & (summary.block == block)]
            for kernel, g in s.groupby("kernel"):
                x = [ref.get((kernel, sz), np.nan) for sz in g["size"]]
                ax.plot(x, g[f"{col}_median"] / np.array(x), markers[kernel], color=colour,
                        label=f"{label}" if kernel == "read" else None, ms=7, alpha=0.8)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("kernel duration: median trace time, C, unblocked (us)")
        ax.set_title(f"blocking {block}")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("method median / trace-only median")
    axes[0].legend(fontsize=8, title="o read, s skinny, ^ square", title_fontsize=8)
    fig.suptitle("Each method's median per-iteration time, relative to the trace-only duration")
    fig.tight_layout()
    fig.savefig(os.path.join(run, "methods_vs_duration.png"), dpi=110)
    plt.close(fig)


def gaps(recs, run):
    kernels = [k for k in ("read", "skinny", "square", "empty") if any(r["kernel"] == k for r in recs)]
    fig, axes = plt.subplots(1, len(kernels), figsize=(5 * len(kernels), 4.2), squeeze=False)
    for ax, kernel in zip(axes[0], kernels):
        sizes = sorted({r["size"] for r in recs if r["kernel"] == kernel})
        for size, ls in ((sizes[0], "-"), (sizes[-1], "--")):
            for cfg, block, colour in (("C", "off", "tab:red"), ("B", "off", "tab:orange"),
                                       ("C", "on", "tab:green"), ("B", "on", "tab:olive")):
                m = [r for r in recs if r["kernel"] == kernel and r["size"] == size
                     and r["config"] == cfg and r["block"] == block]
                if not m:
                    continue
                v = np.sort(np.concatenate([r["df"]["gap_us"].dropna().values for r in m]))
                ax.plot(v, np.linspace(0, 1, len(v)), ls, color=colour,
                        label=f"{size_label(kernel, size)} {cfg} block {block}")
        ax.set_xscale("symlog", linthresh=1.0)
        ax.set_xlim(left=-0.1)
        ax.set_xlabel("gap before dispatch, trace (us); 0 = back to back")
        ax.set_title(kernel)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("cumulative fraction")
    fig.suptitle("Idle gap between consecutive dispatches (start(i) - end(i-1)), all repeats")
    fig.tight_layout()
    fig.savefig(os.path.join(run, "gaps.png"), dpi=110)
    plt.close(fig)


def main():
    run = sys.argv[1]
    recs = load(run)
    summary, per_rep = summarize(recs)
    summary.sort_values(["kernel", "size", "block", "config"]).to_csv(
        os.path.join(run, "summary.csv"), index=False, float_format="%.3f")
    per_rep.to_csv(os.path.join(run, "summary_per_rep.csv"), index=False, float_format="%.3f")
    for kernel in ("read", "skinny", "square", "empty"):
        timeline(recs, run, kernel)
    methods_vs_duration(summary, run)
    gaps(recs, run)
    blocking_compare(summary, run)
    cols = ["kernel", "size", "config", "block", "host_us_per_iter", "event_us_median",
            "event_period_us_median", "trace_us_median", "gap_us_median", "trace_period_us_median",
            "event_total_per_iter_us", "d_per_iter_us", "event_us_rep_spread_pct", "trace_us_rep_spread_pct"]
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(summary.sort_values(["kernel", "size", "block", "config"])[
            [c for c in cols if c in summary]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
