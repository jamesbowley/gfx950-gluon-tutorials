"""Is there a real plateau? Analysis of the 900 s cold-start runs (stop_long --seconds 900).

    python3 stop_plateau.py      # -> results/stop/long900/plateau.md, plateau.png

Per run, from 30 s block means (time per dispatch):
  level at 240-300 s (what the 300 s runs called steady), 540-600 s and 840-900 s, against the
  final level (the last 60 s), with the 95% interval from the block-to-block noise;
  the trend from 300 s to the end: slope of a line through the 30 s block means, % per 100 s,
  with its 95% interval (batch means as the units);
  socket temperature and slowest-XCD clock at the same windows.
A plateau: no trend after 300 s within the interval, and the 240-300 s level equal to the final one.
"""

import glob
import os

import numpy as np
from scipy import stats

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "long900")
BLOCK_S = 30.0
WINDOWS = [(60, 120), (240, 300), (540, 600)]


def blocks(r, b):
    t0 = r["start_s"][0]
    te = r["end_s"] - t0
    k = np.floor(te / b).astype(int)
    n = np.bincount(k)
    m = np.bincount(k, weights=r["us"]) / np.maximum(n, 1)
    full = n > 0.9 * np.median(n)
    x = (np.arange(len(n)) + 0.5) * b
    return x[full], m[full]


def analyse(tag):
    m, r = sc.load_replays(OUT, tag)
    pm = sc.load_pm(os.path.join(OUT, tag + "_pm.npz"))
    T = sc.duration(r)
    t0 = r["start_s"][0]
    final = sc.mean_between(r, T - 60, T)
    x, y = blocks(r, BLOCK_S)
    yr = 100 * (y / final - 1)
    late = x > 300
    noise = np.std(np.diff(yr[late]), ddof=1) / np.sqrt(2)  # SD of one 30 s block mean
    lev = {}
    for a, b in WINDOWS + [(T - 60, T)]:
        s = (x > a) & (x < b)
        lev[(a, b)] = (float(yr[s].mean()), float(1.96 * noise / np.sqrt(max(s.sum(), 1))))
    fit = stats.linregress(x[late], yr[late])
    tq = stats.t.ppf(0.975, late.sum() - 2)
    pmw = {(a, b): sc.pm_between(pm, t0 + a, t0 + b) for a, b in WINDOWS + [(T - 60, T)]}
    return dict(tag=tag, kernel=m["kernel"], rep=m["rep"], T=T, final=final, x=x, yr=yr, noise=noise, lev=lev,
                slope=100 * fit.slope, slope_ci=100 * tq * fit.stderr, pm=pmw)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tags = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(OUT, "*_r*.json")))
    rows = [analyse(t) for t in tags]
    L = ["# Is there a plateau? 900 s runs from a cool GPU", "",
         "30 s block means against each run's final level (the last 60 s). Interval: 95%, from the "
         "block-to-block noise after 300 s. Trend: a line through the 30 s blocks from 300 s to the end, "
         "% per 100 s, with its 95% interval.", ""]
    hdr = ["run", "final us", "60-120 s %", "240-300 s %", "540-600 s %", "trend after 300 s, % per 100 s",
           "30 s block noise %", "socket C (240-300 / end)", "slowest XCD MHz (240-300 / end)"]
    tab = []
    for x in rows:
        T = x["T"]
        f = lambda w: f"{x['lev'][w][0]:+.3f} +- {x['lev'][w][1]:.3f}"
        p1, p2 = x["pm"][(240, 300)], x["pm"][(T - 60, T)]
        tab.append([x["tag"], f"{x['final']:.3f}", f((60, 120)), f((240, 300)), f((540, 600)),
                    f"{x['slope']:+.3f} +- {x['slope_ci']:.3f}", f"{x['noise']:.3f}",
                    f"{p1.get('socket_c', np.nan):.1f} / {p2.get('socket_c', np.nan):.1f}",
                    f"{p1.get('clk_slowest_mhz', np.nan):.0f} / {p2.get('clk_slowest_mhz', np.nan):.0f}"])
    L += sc.md_table(hdr, tab)
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "plateau.md"), "w").write(txt)
    print(txt)
    ks = list(dict.fromkeys(x["kernel"] for x in rows))
    fig, axs = plt.subplots(3, len(ks), figsize=(5 * len(ks), 11), squeeze=False, sharex=True)
    for j, k in enumerate(ks):
        for i, x in enumerate([x for x in rows if x["kernel"] == k]):
            axs[0, j].plot(x["x"], x["yr"], "o-", ms=3, lw=0.8, color=f"C{i}", label=x["tag"])
            pm = sc.load_pm(os.path.join(OUT, x["tag"] + "_pm.npz"))
            m, r = sc.load_replays(OUT, x["tag"])
            tp = pm["t_s"] - r["start_s"][0]
            s = tp >= 0
            xb, c = sc.binned(tp[s], pm["socket_c"][s], 10.0)
            axs[1, j].plot(xb, c, lw=0.8, color=f"C{i}")
            xb, clk = sc.binned(tp[s], pm["clk_mhz"][s].min(axis=1), 10.0)
            axs[2, j].plot(xb, clk, lw=0.8, color=f"C{i}")
        axs[0, j].axhline(0, color="k", lw=0.5)
        axs[0, j].axvline(300, color="k", lw=0.5, ls=":")
        axs[0, j].set(title=k, ylabel="30 s mean vs the last 60 s (%)")
        axs[0, j].legend(fontsize=7)
        axs[1, j].set(ylabel="socket temperature (C), 10 s means")
        axs[2, j].set(ylabel="slowest XCD clock (MHz), 10 s means", xlabel="time since start (s)")
    for ax in axs.flat:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "plateau.png"), dpi=100)


if __name__ == "__main__":
    main()
