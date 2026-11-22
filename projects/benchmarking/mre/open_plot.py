"""Opening figure: the same 1 GiB read timed four ways, as bandwidth per iteration.

Input: an e1_run.py directory with configurations A (event pair per iteration), B (event pair
per iteration under rocprofv3 --kernel-trace), C (kernel trace only) and D (one event pair around
the whole loop), unblocked. For one repeat the figure shows bandwidth = bytes / time for every
iteration (dots, rolling median line) and, per method, the bandwidth of its mean time
(horizontal line). D has no per-iteration value, only its average. The legend gives each
run's GPU time for the N iterations (first start to last end of the loop on the GPU) and the
host time of the loop.

    python open_plot.py results/opening/run1 [--rep 0] [--peak-tbs 8.0]
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e1_plot import load  # noqa: E402

SERIES = [  # config, column, label, colour
    ("A", "event_us", "events around each kernel", "tab:blue"),
    ("B", "event_us", "events around each kernel, under rocprofv3", "tab:cyan"),
    ("B", "trace_us", "rocprofv3 kernel trace, with events", "tab:orange"),
    ("C", "trace_us", "rocprofv3 kernel trace, no events", "tab:red"),
]


def gpu_span_ms(r):
    """GPU time of the loop: events from the reference to the last stop, or the trace from the
    first start to the last end."""
    df = r["df"]
    if r["meta"].get("event_total_us"):
        return r["meta"]["event_total_us"] / 1e3
    if "trace_start_us" in df:
        return (df["trace_start_us"].iloc[-1] + df["trace_us"].iloc[-1]) / 1e3
    return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--kernel", default="read")
    ap.add_argument("--size", type=float, default=1024)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--peak-tbs", type=float, default=8.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    recs = [r for r in load(a.run) if r["kernel"] == a.kernel and r["size"] == a.size and r["block"] == "off"]
    nbytes = recs[0]["meta"]["bytes"]
    n = recs[0]["meta"]["n"]
    tbs = lambda us: nbytes / (us * 1e-6) / 1e12

    fig, ax = plt.subplots(figsize=(13, 7.2))
    rows, all_y = [], []
    for cfg, col, label, colour in SERIES:
        reps = [r for r in recs if r["config"] == cfg and col in r["df"] and r["df"][col].notna().any()]
        if not reps:
            continue
        mean_us = [r["df"][col].mean() for r in reps]
        spans = [gpu_span_ms(r) for r in reps]
        hosts = [r["meta"]["host_total_ms"] for r in reps]
        one = [r for r in reps if r["rep"] == a.rep] or reps[:1]
        y = tbs(one[0]["df"][col].values)
        all_y.append(y)
        x = np.arange(len(y))
        ax.plot(x, y, ".", ms=2.5, color=colour, alpha=0.3)
        ax.plot(x, pd.Series(y).rolling(25, center=True, min_periods=1).median(), "-", lw=1.4,
                color=colour)
        avg = tbs(np.median(mean_us))
        ax.axhline(avg, color=colour, ls="--", lw=1.2,
                   label=f"{label}: mean {avg:.3f} TB/s ({np.median(mean_us):.1f} us); "
                         f"loop {np.median(spans):.1f} ms on GPU, {np.median(hosts):.1f} ms host")
        rows.append(dict(method=label, mean_us=float(np.median(mean_us)), mean_tbs=float(avg),
                         median_tbs=float(tbs(np.median([r["df"][col].median() for r in reps]))),
                         gpu_loop_ms=float(np.median(spans)), host_loop_ms=float(np.median(hosts)),
                         rep_spread_pct=float((max(mean_us) - min(mean_us)) / np.median(mean_us) * 100)))
    d = [r for r in recs if r["config"] == "D" and r["meta"].get("event_total_us")]
    if d:
        tot = np.median([r["meta"]["event_total_us"] for r in d])
        hosts = [r["meta"]["host_total_ms"] for r in d]
        avg = tbs(tot / n)
        ax.axhline(avg, color="k", ls="-", lw=1.6,
                   label=f"one event pair around all {n} kernels: {avg:.3f} TB/s ({tot / n:.1f} us); "
                         f"loop {tot / 1e3:.1f} ms on GPU, {np.median(hosts):.1f} ms host")
        rows.append(dict(method="one event pair around the loop", mean_us=float(tot / n),
                         mean_tbs=float(avg), gpu_loop_ms=float(tot / 1e3), host_loop_ms=float(np.median(hosts)),
                         rep_spread_pct=float((max(r["meta"]["event_total_us"] for r in d)
                                               - min(r["meta"]["event_total_us"] for r in d)) / tot * 100)))
    body = np.concatenate(all_y)
    lo, hi = np.percentile(body, 0.5), np.percentile(body, 99.5)
    pad = 0.1 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(0, n)
    ax.set_xlabel("iteration")
    ax.set_ylabel("bandwidth = bytes read / measured time (TB/s)")
    right = ax.secondary_yaxis("right", functions=(lambda v: v / a.peak_tbs * 100,
                                                   lambda p: p * a.peak_tbs / 100))
    right.set_ylabel(f"% of HBM peak ({a.peak_tbs:g} TB/s)")
    ax.set_title(f"The same {nbytes / 2**30:g} GiB read, {n} iterations in a plain loop, timed four ways. "
                 f"Dots: iterations of repeat {a.rep}; solid: rolling median of 25; dashed: mean "
                 f"(median of 3 processes)", fontsize=9.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    fig.tight_layout()
    out = a.out or os.path.join(a.run, f"opening_{a.kernel}_{a.size:g}.png")
    fig.savefig(out, dpi=120)
    pd.DataFrame(rows).to_csv(out.replace(".png", ".csv"), index=False, float_format="%.4f")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(out)


if __name__ == "__main__":
    main()
