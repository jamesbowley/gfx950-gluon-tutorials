"""Per-phase power, clock, power-limiter and busy summary from phases.json + pm_metrics files.

    python analyze_phases.py results/qwen3_aiter [--trim-s 0.5] [--no-plot]

Writes <dir>/summary.json, <dir>/summary.md and <dir>/timeline.png. Unlike
pm_sampler.summarize() nothing is filtered on busy %: inference is not saturated, so every
window inside a phase counts. "clk busy-wtd" weights each window's per-XCD clock by that
XCD's busy %, i.e. the clock while the XCD was doing work.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "mre"))
from timing_common import pm_sampler as pm  # noqa: E402

COLS = [("socket_w", "socket W", "{:.0f}"), ("xcd_w", "XCD W", "{:.0f}"), ("hbm_w", "HBM W", "{:.0f}"),
        ("clk_mean_mhz", "clk MHz", "{:.0f}"), ("clk_busy_mhz", "clk busy-wtd", "{:.0f}"),
        ("clk_slowest_xcd_mhz", "slowest XCD", "{:.0f}"), ("ppt_pct", "PPT %", "{:.1f}"),
        ("busy_pct", "busy %", "{:.1f}"), ("dram_gbps", "DRAM GB/s", "{:.0f}"),
        ("temp_c", "temp C", "{:.0f}")]


def phase_stats(w, t0, t1, trim_ns):
    m = (w["host_ns"] >= t0 + trim_ns) & (w["host_ns"] <= t1)
    n = int(m.sum())
    if n == 0:
        return dict(windows=0)
    clk, busy = w["clk_mhz"][m], w["busy_pct"][m]
    wsum = busy.sum()
    return dict(
        windows=n,
        socket_w=float(w["socket_w"][m].mean()),
        socket_w_p99=float(np.percentile(w["socket_w"][m], 99)),
        xcd_w=float(w["xcd_w"][m].mean()),
        hbm_w=float(w["hbm_w"][m].mean()),
        clk_mean_mhz=float(clk.mean()),
        clk_busy_mhz=float((clk * busy).sum() / wsum) if wsum > 0 else float("nan"),
        clk_slowest_xcd_mhz=float(clk.mean(axis=0).min()),
        ppt_pct=float(100 * w["ppt_frac"][m].mean()),
        busy_pct=float(busy.mean()),
        dram_gbps=float(w["dram_gbps"][m].mean()),
        temp_c=float(w["max_socket_temp_c"][m].mean()),
        power_limit_w=float(w["power_limit_w"][m].mean()),
    )


def busy_span(w, t0, t1, thresh=50.0, k=500):
    """Narrow [t0, t1] to the first..last window where mean XCD busy, averaged over k windows
    (~k ms), is above thresh. The averaging ignores the bench client's startup blips."""
    m = (w["host_ns"] >= t0) & (w["host_ns"] <= t1)
    sel = np.flatnonzero(m)
    if len(sel) < k:
        return t0, t1
    b = smooth(w["busy_pct"].mean(axis=1)[sel], k)
    idx = np.flatnonzero(b > thresh)
    if len(idx) == 0:
        return t0, t1
    return int(w["host_ns"][sel[idx[0]]]), int(w["host_ns"][sel[idx[-1] + k - 1]])


def md_table(rows):
    hdr = "| phase | " + " | ".join(c[1] for c in COLS) + " |"
    sep = "|---|" + "---:|" * len(COLS)
    lines = [hdr, sep]
    for name, s in rows:
        if not s.get("windows"):
            lines.append(f"| {name} | " + " | ".join("-" for _ in COLS) + " |")
            continue
        lines.append(f"| {name} | " + " | ".join(f.format(s[k]) for k, _, f in COLS) + " |")
    return "\n".join(lines)


def smooth(x, k):
    if k <= 1 or len(x) < k:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[k:] - c[:-k]) / k


def plot(path, w, phases, title, k=20):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_ref = phases[0]["t_start_ns"]
    t = (w["host_ns"] - t_ref) * 1e-9
    ts = smooth(t, k)
    series = [("socket W", w["socket_w"]), ("XCD W", w["xcd_w"]), ("HBM W", w["hbm_w"]),
              ("clk MHz (mean XCD)", w["clk_mhz"].mean(axis=1)),
              ("busy % (mean XCD)", w["busy_pct"].mean(axis=1)),
              ("DRAM GB/s", w["dram_gbps"])]
    fig, axs = plt.subplots(5, 1, figsize=(16, 13), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.4, 1, 0.6, 0.6, 1]))
    axs[0].plot(t, series[0][1], lw=0.3, color="tab:blue", alpha=0.25, label="socket, 1 ms")
    axs[0].axhline(np.median(w["power_limit_w"]), color="k", ls="--", lw=0.8,
                   label=f"power limit {np.median(w['power_limit_w']):.0f} W")
    axs[0].plot(ts, smooth(series[0][1], k), lw=0.7, label="socket")
    axs[0].plot(ts, smooth(series[1][1], k), lw=0.7, label="XCD")
    axs[0].plot(ts, smooth(series[2][1], k), lw=0.7, label="HBM")
    axs[0].set_ylabel("W")
    axs[0].legend(loc="upper left", fontsize=8)
    axs[1].plot(ts, smooth(series[3][1], k), lw=0.7, label="mean XCD clock")
    lim = w["ppt0_limit_tick_mhz"]
    ok = np.isfinite(lim)
    axs[1].plot(t[ok], lim[ok], ".", ms=0.5, color="tab:red", alpha=0.3,
                label="PPT clock limit, per tick")
    axs[1].set_ylim(1400, 2500)
    axs[1].set_ylabel("clock MHz")
    axs[1].legend(loc="lower left", fontsize=8)
    axs[2].plot(ts, 100 * smooth(w["ppt_frac"], k), lw=0.7, color="tab:red")
    axs[2].set_ylabel("at power\nlimit %")
    axs[2].set_ylim(0, 100)
    axs[3].plot(ts, smooth(series[4][1], k), lw=0.7)
    axs[3].set_ylabel("busy %")
    axs[4].plot(ts, smooth(series[5][1], k), lw=0.7)
    axs[4].set_ylabel("DRAM GB/s")
    axs[4].set_xlabel(f"s (lines: {k} ms moving average)")
    colors = plt.get_cmap("tab20").colors
    work = [p for p in phases if p.get("kind") != "idle"]
    for i, p in enumerate(work):
        a, b = (p["t_start_ns"] - t_ref) * 1e-9, (p["t_end_ns"] - t_ref) * 1e-9
        for ax in axs:
            ax.axvspan(a, b, color=colors[i % len(colors)], alpha=0.25, lw=0)
        axs[0].text((a + b) / 2, 1.0, p["name"], transform=axs[0].get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7, rotation=30)
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--trim-s", type=float, default=0.5, help="drop the first part of each phase")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    with open(os.path.join(a.dir, "phases.json")) as f:
        meta = json.load(f)
    phases = meta["phases"]
    files = meta.get("pm_files") or {meta["bdfs"][0]: "pm.npz"}
    trim_ns = int(a.trim_s * 1e9)

    out, md = {}, []
    title = f"{meta.get('model', '')}  {os.path.basename(os.path.normpath(a.dir))}"
    for bdf, fn in files.items():
        w = pm.windows(pm.load(os.path.join(a.dir, fn)))
        for p in phases:
            if p.get("refine") == "busy":
                p["t_start_ns"], p["t_end_ns"] = busy_span(w, p["t_start_ns"], p["t_end_ns"])
        rows = [(p["name"], phase_stats(w, p["t_start_ns"], p["t_end_ns"], trim_ns)) for p in phases]
        for (name, s), p in zip(rows, phases):
            for k in ("out_tok_per_s", "in_tok_per_s", "duration_s"):
                if k in p:
                    s[k] = p[k]
        out[bdf] = dict(rows)
        md.append(f"### {bdf}\n\n{md_table(rows)}\n")
        if not a.no_plot:
            png = "timeline.png" if len(files) == 1 else f"timeline_{bdf.replace(':', '_')}.png"
            plot(os.path.join(a.dir, png), w, phases, f"{title}  {bdf}")
    if len(out) > 1:
        agg = []
        for p in phases:
            ss = [g[p["name"]] for g in out.values() if g[p["name"]].get("windows")]
            if not ss:
                continue
            r = {k: float(np.mean([s[k] for s in ss])) for k, _, _ in COLS}
            r["clk_slowest_xcd_mhz"] = min(s["clk_slowest_xcd_mhz"] for s in ss)
            r["ppt_pct"] = max(s["ppt_pct"] for s in ss)
            r["windows"] = sum(s["windows"] for s in ss)
            agg.append((p["name"], r))
        md.insert(0, f"### all {len(out)} GPUs (mean per GPU; slowest XCD is the minimum and PPT % "
                     f"the maximum over GPUs)\n\n{md_table(agg)}\n")
    with open(os.path.join(a.dir, "summary.json"), "w") as f:
        json.dump(dict(settings=meta.get("settings"), env=meta.get("env"), gpus=out), f, indent=1)
    text = "\n".join(md)
    with open(os.path.join(a.dir, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
