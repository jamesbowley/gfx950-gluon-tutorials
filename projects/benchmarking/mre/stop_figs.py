"""Figures for the stopping-time report (CPU only, from the recorded runs) -> results/stop/figs/.

    python3 stop_figs.py

  long_timeseries.png   a cold 300 s run of a power-bound, a mixed and a memory-bound kernel: time
                        per dispatch, socket power, clocks, temperatures, PPT residency over time
  long_vs_temp.png      the same runs: time per dispatch against socket temperature and against the
                        slowest XCD's clock (1 s means)
  gpus.png              the consistency run: each process's steady time against its slowest-XCD
                        clock and socket temperature, coloured by GPU
  gemm_short.png        gemm_short with 18 sets (superseded, warm) and 33 sets (cold): time series,
                        HBM bytes per dispatch / D, and the consistency run's processes per GPU
"""

import glob
import json
import os

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "figs")
LONG = os.path.join(sc.RESULTS, "long")
OLD = os.path.join(sc.RESULTS, "superseded_sets_rule_256", "long")
CONS = os.path.join(sc.RESULTS, "consistency")
KINDS = [("gemm_pb", "power-bound (PPT 1.0)"), ("skinny64_nt", "mixed (PPT 0.6)"), ("read1g", "memory-bound (PPT 0)")]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def series(out, tag, bin_s=1.0):
    """1 s means of time per dispatch (% against steady) and of the sampler fields, against time
    since the start of timing."""
    m, r = sc.load_replays(out, tag)
    pm = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    t0 = r["start_s"][0]
    steady = sc.steady(r)
    x, y = sc.binned(r["end_s"] - t0, r["us"], bin_s)
    tp = pm["t_s"] - t0
    s = tp >= 0
    b = lambda v: sc.binned(tp[s], v[s], bin_s)
    with np.errstate(all="ignore"):
        d = dict(t=x, pct=100 * (y / steady - 1), us=y, steady=steady, meta=m,
                 power=b(pm["socket_w"]), clk_mean=b(pm["clk_mhz"].mean(axis=1)),
                 clk_slow=b(pm["clk_mhz"].min(axis=1)), socket_c=b(pm["socket_c"]),
                 hbm_c=b(np.nanmax(pm["hbm_c"], axis=1)), ppt=b(pm["ppt_frac"]),
                 xcd_c=b(np.nanmax(pm["xcd_c"], axis=1)))
    return d


def fig_timeseries(plt):
    runs = [series(LONG, f"{k}_r0") for k, _ in KINDS]
    fig, axs = plt.subplots(5, 3, figsize=(17, 15), sharex=True)
    for j, ((k, label), d) in enumerate(zip(KINDS, runs)):
        axs[0, j].plot(d["t"], d["pct"], lw=0.8)
        axs[0, j].axhline(0, color="k", lw=0.5)
        axs[0, j].set(title=f"{k}: {label}, steady {d['steady']:.2f} us", ylabel="time per dispatch vs steady (%)")
        axs[1, j].plot(*d["power"], lw=0.8, color="C1")
        axs[1, j].axhline(1400, color="k", lw=0.5, ls=":")
        axs[1, j].set(ylabel="socket power (W)")
        axs[2, j].plot(*d["clk_mean"], lw=0.8, color="C2", label="mean over XCDs")
        axs[2, j].plot(*d["clk_slow"], lw=0.8, color="C3", label="slowest XCD")
        axs[2, j].set(ylabel="GFX clock (MHz)")
        axs[2, j].legend(fontsize=7)
        axs[3, j].plot(*d["socket_c"], lw=0.8, color="C4", label="socket hotspot")
        axs[3, j].plot(*d["xcd_c"], lw=0.8, color="C5", label="hottest XCD")
        axs[3, j].plot(*d["hbm_c"], lw=0.8, color="C6", label="hottest HBM")
        axs[3, j].set(ylabel="temperature (C)")
        axs[3, j].legend(fontsize=7)
        axs[4, j].plot(*d["ppt"], lw=0.8, color="C7")
        axs[4, j].set(ylabel="fraction of ticks at the power limit", xlabel="time since start of timing (s)", ylim=(-0.05, 1.05))
    for ax in axs.flat:
        ax.grid(alpha=0.3)
    fig.suptitle("Cold 300 s runs on GPU A (1 s means)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "long_timeseries.png"), dpi=100)


def fig_vs_temp(plt):
    fig, axs = plt.subplots(2, 3, figsize=(17, 9))
    for j, (k, label) in enumerate(KINDS):
        d = series(LONG, f"{k}_r0")
        n = min(len(d["t"]), len(d["socket_c"][1]), len(d["clk_slow"][1]))
        sc_ = axs[0, j].scatter(d["socket_c"][1][:n], d["pct"][:n], c=d["t"][:n], s=6, cmap="viridis")
        axs[0, j].set(title=f"{k}: {label}", xlabel="socket temperature (C)", ylabel="time per dispatch vs steady (%)")
        axs[1, j].scatter(d["clk_slow"][1][:n], d["pct"][:n], c=d["t"][:n], s=6, cmap="viridis")
        axs[1, j].set(xlabel="slowest XCD clock (MHz)", ylabel="time per dispatch vs steady (%)")
        fig.colorbar(sc_, ax=axs[:, j], label="time since start (s)", shrink=0.6)
    for ax in axs.flat:
        ax.grid(alpha=0.3)
    fig.suptitle("Cold 300 s runs on GPU A: 1 s means, coloured by time")
    fig.savefig(os.path.join(OUT, "long_vs_temp.png"), dpi=100, bbox_inches="tight")


def _cons_rows():
    import stop_consistency as c
    rows = []
    for p in sorted(glob.glob(os.path.join(CONS, "*_p*.json"))):
        tag = os.path.basename(p)[:-5]
        m, r = c.kernel_segment(CONS, tag)
        pm = sc.load_pm(os.path.join(CONS, tag + "_pm.npz"))
        T = sc.duration(r)
        t0 = r["start_s"][0]
        st = sc.pm_between(pm, t0 + T - 60, t0 + T)
        rows.append(dict(kernel=m["kernel"], gpu=m["bdf"], proc=m["proc"], us=sc.mean_between(r, T - 60, T), **st))
    return rows


def fig_gpus(plt, rows):
    ks = ["gemm_pb", "gemm_short_pb", "skinny64_nt", "read1g"]
    gpus = sorted({x["gpu"] for x in rows})
    fig, axs = plt.subplots(2, len(ks), figsize=(20, 9))
    for j, k in enumerate(ks):
        xs = [x for x in rows if x["kernel"] == k]
        mean = np.mean([x["us"] for x in xs])
        for i, g in enumerate(gpus):
            ys = [x for x in xs if x["gpu"] == g]
            pct = [100 * (y["us"] / mean - 1) for y in ys]
            axs[0, j].plot([y["clk_slowest_mhz"] for y in ys], pct, "o", color=f"C{i}", label=g)
            axs[1, j].plot([y["socket_c"] for y in ys], pct, "o", color=f"C{i}", label=g)
        ppt = np.mean([x["ppt"] for x in xs])
        axs[0, j].set(title=f"{k} (PPT {ppt:.2f})", xlabel="slowest XCD clock, steady window (MHz)",
                      ylabel="steady time vs mean of all (%)")
        axs[1, j].set(xlabel="socket temperature, steady window (C)", ylabel="steady time vs mean of all (%)")
        axs[0, j].legend(fontsize=7)
    for ax in axs.flat:
        ax.grid(alpha=0.3)
    fig.suptitle("Consistency run: 4 GPUs at once, 4 processes each (one point per process)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gpus.png"), dpi=100)


def fig_gemm_short(plt, rows):
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.2))
    for out, name, ls in ((OLD, "18 sets (warm, superseded)", "--"), (LONG, "33 sets (cold)", "-")):
        for p in sorted(glob.glob(os.path.join(out, "gemm_short_r*.json"))):
            tag = os.path.basename(p)[:-5]
            m, r = sc.load_replays(out, tag)
            pm = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
            t0 = r["start_s"][0]
            x, y = sc.binned(r["end_s"] - t0, r["us"], 2.0)
            lab = f"{tag} {m['bdf'][5:7]}, {name}"
            axs[0].plot(x, y, ls, lw=0.9, label=lab)
            tp = pm["t_s"] - t0
            s = tp >= 0
            xb, gb = sc.binned(tp[s], pm["dram_gbps"][s], 2.0)
            yi = np.interp(xb, x, y)
            axs[1].plot(xb, gb * 1e3 * yi / m["info"]["set_bytes"], ls, lw=0.9, label=lab)
    axs[0].set(title="gemm_short (2048 x 2048 x 1024, 128 x 128 tile), cold 300 s runs",
               xlabel="time since start (s)", ylabel="time per dispatch (us, 2 s means)")
    axs[1].set(title="HBM bytes per dispatch / D (1.0: every byte from HBM)", xlabel="time since start (s)",
               ylabel="HBM/D", ylim=(0.5, 1.05))
    axs[0].legend(fontsize=6)
    xs = [x for x in rows if x["kernel"] == "gemm_short"]
    gpus = sorted({x["gpu"] for x in xs})
    for i, g in enumerate(gpus):
        ys = sorted([x for x in xs if x["gpu"] == g], key=lambda x: x["proc"])
        axs[2].plot([i] * len(ys), [y["us"] for y in ys], "o", color=f"C{i}")
        for y in ys:
            axs[2].annotate(f"p{y['proc']}", (i + 0.05, y["us"]), fontsize=7)
    axs[2].set(xticks=range(len(gpus)), xticklabels=gpus, ylabel="steady time per dispatch (us)",
               title="consistency run (33 sets): each process, per GPU")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gemm_short.png"), dpi=100)


def main():
    os.makedirs(OUT, exist_ok=True)
    plt = _plt()
    fig_timeseries(plt)
    fig_vs_temp(plt)
    rows = _cons_rows()
    fig_gpus(plt, rows)
    fig_gemm_short(plt, rows)
    print("figures in", OUT)


if __name__ == "__main__":
    main()
