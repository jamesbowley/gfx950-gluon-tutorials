"""The opening experiment over read sizes around 1 MiB: what each method reports as the kernel gets
shorter and longer, in each launch mode.

Every point is an ``opening.py --grid-fit`` run (grid sized to the data, so a smaller read is a
shorter kernel), which writes its own figures and traces to results/opening/<size>mib_n<N>_<mode>_gridfit/.
This script runs them and draws results/opening/sweep_n<N>/sweep.png from their opening.csv files.

    python size_sweep.py --n 1000              # ~25 min on one GPU
    python size_sweep.py --n 1000 --replot
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES_MIB = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8, 16, 32, 64]
EXTRA_GRAPH_MIB = [36, 40, 44, 48, 52, 56, 60]  # graph mode only (where the trace meets the real time)
MODES = ["eager", "blocked", "graph"]
TITLES = dict(eager="plain loop", blocked="queued behind a blocking kernel", graph="replayed as one graph")
STYLE = {  # method label in opening.csv -> (legend label, colour, line style)
    "events around each kernel": ("events around each kernel", "tab:blue", "-"),
    "events around each kernel, under rocprofv3": ("events around each kernel, under rocprofv3", "tab:cyan", "-"),
    "rocprofv3 kernel trace, with events": ("rocprofv3 kernel trace, with events", "tab:orange", "-"),
    "rocprofv3 kernel trace, no events": ("rocprofv3 kernel trace, no events", "tab:red", "-"),
    "one event pair around the whole loop": ("one event pair around the whole run / N", "k", "-"),
    "one event pair around the graph replay": ("one event pair around the whole run / N", "k", "-"),
}


def point_dir(n, mib, mode):
    return os.path.join(HERE, "results", "opening",
                        f"{mib:g}mib_n{n}" + ("" if mode == "eager" else f"_{mode}") + "_gridfit")


def run(n, force=False):
    for mode in MODES:
        for mib in SIZES_MIB:
            if not force and os.path.exists(os.path.join(point_dir(n, mib, mode), "opening.csv")):
                continue
            subprocess.run([sys.executable, os.path.join(HERE, "opening.py"), "--n", str(n), "--mib", f"{mib:g}",
                            "--launch", mode, "--grid-fit"], check=True, capture_output=True)
            print(f"{mode} {mib:g} MiB done", flush=True)


def collect(n):
    rows = []
    for mode in MODES:
        for mib in SIZES_MIB + (EXTRA_GRAPH_MIB if mode == "graph" else []):
            path = os.path.join(point_dir(n, mib, mode), "opening.csv")
            if mib in EXTRA_GRAPH_MIB and not os.path.exists(path):
                continue
            df = pd.read_csv(path)
            df["mode"], df["mib"] = mode, mib
            rows.append(df)
    return pd.concat(rows, ignore_index=True)


def plot_graph(df, n, out):
    """sweep_graph.png: graph mode only, real time (one pair / N) against the trace, plus the
    plain-loop trace; linear size axis around the point where the trace meets the real time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = df[df["mode"] == "graph"]
    real = g[g["method"].str.startswith("one event pair")].sort_values("mib")
    trace = g[g["method"] == "rocprofv3 kernel trace, no events"].sort_values("mib")
    eager = df[(df["mode"] == "eager") & (df["method"] == "rocprofv3 kernel trace, no events")].sort_values("mib")
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, logx in zip(axs, (True, False)):
        for d, lab, c, ls in ((real, "graph: one event pair around the replay / N (real time)", "k", "-"),
                              (trace, "graph: rocprofv3 trace, mean duration", "tab:red", "-"),
                              (eager, "plain loop: rocprofv3 trace, mean duration", "tab:red", ":")):
            sel = d if logx else d[d["mib"] >= 16]
            ax.errorbar(sel["mib"], sel["mean_us"], yerr=[sel["mean_us"] - sel["min_us"], sel["max_us"] - sel["mean_us"]]
                        if "min_us" in sel else None, fmt=ls, marker="o", ms=4, color=c, lw=1.5, capsize=2, label=lab)
        ax.grid(alpha=0.3)
        ax.set_ylabel("time per kernel (us)")
        if logx:
            ax.set_xscale("log", base=2)
            ax.set_xticks(SIZES_MIB)
            ax.set_xticklabels([f"{m * 1024:g}K" if m < 1 else f"{m:g}M" for m in SIZES_MIB], fontsize=8)
            ax.set_title("all sizes", fontsize=10)
        else:
            ax.set_title("16 to 64 MiB, where the trace meets the real time", fontsize=10)
        ax.set_xlabel("bytes read per kernel" + ("" if logx else " (MiB)"))
        ax.set_ylim(0, None)
    axs[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Read kernel replayed as a graph: real time against the rocprofv3 trace "
                 f"({n} kernels per run, mean of 3 processes, bars: range)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sweep_graph.png"), dpi=130)
    plt.close(fig)


def plot(df, n, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = df[(df["mode"] == "blocked") & df["method"].str.startswith("one event pair")].set_index("mib")["mean_us"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True)
    for ax, mode in zip(axes, MODES):
        d = df[df["mode"] == mode]
        for method, g in d.groupby("method", sort=False):
            label, colour, ls = STYLE[method]
            g = g.sort_values("mib")
            ax.plot(g["mib"], g["mean_us"], ls, marker="o", ms=4, color=colour, lw=1.8 if colour == "k" else 1.4,
                    label=label)
        ax.plot(ref.index, ref.values, ":", color="0.4", lw=1.2,
                label="back-to-back time per kernel (one pair around a blocked loop)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(SIZES_MIB)
        ax.set_xticklabels([f"{m * 1024:g}K" if m < 1 else f"{m:g}M" for m in SIZES_MIB], fontsize=8)
        ax.set_xlabel("bytes read per kernel")
        ax.set_title(TITLES[mode], fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("reported time per kernel (us)")
    axes[0].set_ylim(0, None)
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle(f"What each method reports as the read grows ({n} kernels per run, mean of 3 processes)",
                 fontsize=12)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.25, wspace=0.06)
    fig.savefig(os.path.join(out, "sweep.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--force", action="store_true", help="rerun points that already have results")
    a = ap.parse_args()
    if not a.replot:
        run(a.n, a.force)
    out = os.path.join(HERE, "results", "opening", f"sweep_n{a.n}")
    os.makedirs(out, exist_ok=True)
    df = collect(a.n)
    df.to_csv(os.path.join(out, "sweep.csv"), index=False, float_format="%.4f")
    plot(df[df["mib"].isin(SIZES_MIB)], a.n, out)
    plot_graph(df, a.n, out)
    print(df.pivot_table(index="mib", columns=["mode", "method"], values="mean_us").round(2).T.to_string())


if __name__ == "__main__":
    main()
