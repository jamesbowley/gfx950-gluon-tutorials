"""Figures and numbers for ../stopping_method.md, the staged justification of the benchmarking method.

CPU only, from recorded runs. Every source is optional; each figure uses what exists:

    python3 stop_story.py          # -> ../stopping_method_figures/*.png, results/stop/story/summary.md, params.json

Sources (under results/stop/):
- repeat/                 stop_repeat.py: one allocation per kernel, 5 cold 900 s repeats (stage 1)
- long900/, long/         stop_long.py: cold runs, one allocation each (stage 1 until repeat/ exists; stage 2)
- long1800/, long900x8/   chain 9: long cold runs of read64, skinny64_nt and read1g (stage 2, level shifts)
- start/alone, start/busy stop_start.py: cold and back-to-back starts (stage 2, drift; the wobble on 8 kernels)
- nested/                 stop_nested.py: processes x rings x blocks (stage 3)

Conventions:
- time: s since the run's first replay started; a replay belongs to the block its end falls in;
- block statistics use whole blocks only (a partial last block has a different noise);
- late level: the mean over the run's last 60 s; % values are against it unless stated;
- steady part: from 300 s on for runs of 600 s or more, from 120 s on for shorter ones.

Stage 1 and 2 numbers go to summary.md; params.json holds what stop_procedure.py uses: each kernel's
block length (one wobble cycle where the cycle explains at least CYCLE_SHARE of the 1 s means'
variance, else 10 s), the discard needed for a bias below each tolerance, and the stage 3
variance components and unit.
"""

import glob
import json
import os

import numpy as np

import stop_bounds as sb
import stop_common as sc

FIGS = os.path.join(os.path.dirname(sc.HERE), "stopping_method_figures")
OUT = os.path.join(sc.RESULTS, "story")
S1_KERNELS = ["gemm_pb", "gemm_short_pb", "skinny64_nt", "read64", "read1g", "gemm_short"]
ALL_KERNELS = list(sc.KERNELS)
LATE_S = 60.0
CYCLE_SHARE = 0.2
DEFAULT_BLOCK_S = 10.0
DRIFT_WIN_S = 33.0
TOLS = [1.0, 0.5, 0.25, 0.1]
COLD_DIRS = ["repeat", "long900", "long", "long1800", "long900x8", "start/alone", "start/busy"]
SHIFT_DIRS = ["long1800", "long900x8", "long900"]
rng = np.random.default_rng(12345)


# ---------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------
def rdir(d):
    return os.path.join(sc.RESULTS, d)


def tags_of(d, pattern="*"):
    out = rdir(d)
    return [os.path.basename(p)[:-5] for p in sorted(glob.glob(os.path.join(out, pattern + ".json")))
            if os.path.exists(p[:-5] + "_replays.npz")]


def steady_from(T):
    return 300.0 if T >= 600 else (120.0 if T >= 240 else T / 2)


_cache = {}


def load(d, tag):
    """One run: replay ends t (s), us per dispatch y, % against the late level, 1 s slowest-XCD clock
    and socket temperature, start class."""
    key = (d, tag)
    if key in _cache:
        return _cache[key]
    m, r = sc.load_replays(rdir(d), tag)
    if np.ndim(m["n"]) > 0:  # stop_consistency: segment 0 is the preheat
        s = r["seg"] == 1
        r = {k: v[s] for k, v in r.items()}
    t0 = float(r["start_s"][0])
    t = r["end_s"] - t0
    y = r["us"]
    T = float(t[-1])
    late = float(y[t > T - LATE_S].mean())
    x = dict(dir=d, tag=tag, kernel=m["kernel"], meta=m, t=t, y=y, T=T, late=late, pct=100 * (y / late - 1),
             a=steady_from(T))
    pm_path = os.path.join(rdir(d), tag + "_pm.npz")
    if os.path.exists(pm_path):
        p = sc.load_pm(pm_path)
        tp = p["t_s"] - t0
        with np.errstate(all="ignore"):
            x["clk1"] = sb.bins(tp, np.nanmin(p["clk_mhz"], axis=1), 0, T)
            x["sock1"] = sb.bins(tp, p["socket_c"], 0, T)
    if m.get("mode") == "b2b":
        x["cls"] = "b2b"
    elif np.ndim(m["n"]) > 0:
        x["cls"] = "preheat"
    else:
        x["cls"] = "cold"
    _cache[key] = x
    return x


def stage1_runs(k):
    """(source label, runs): the repeats of one allocation if recorded, else the cold long runs
    (one allocation each)."""
    rep = tags_of("repeat", f"{k}_p0_r*")
    if rep:
        return "repeat", [load("repeat", t) for t in rep]
    runs = [load("long900", t) for t in tags_of("long900", f"{k}_r*")]
    runs += [load("long", t) for t in tags_of("long", f"{k}_r*")]
    return "long", runs


def primary(k):
    src, runs = stage1_runs(k)
    if not runs:
        return src, None, []
    runs.sort(key=lambda x: -x["T"])
    return src, runs[0], runs


def cold_runs(k):
    runs = []
    for d in COLD_DIRS:
        for tag in tags_of(d, f"{k}_*"):
            x = load(d, tag)
            if x["kernel"] == k:
                runs.append(x)
    return runs


# ---------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------
def block_means(t, y, w, a, b):
    """Means of y over whole blocks [a + i w, a + (i + 1) w) inside [a, b); (means, replays per block)."""
    n = int(np.floor((b - a) / w + 1e-9))
    if n < 1:
        return np.array([]), 0.0
    k = np.floor((t - a) / w).astype(np.int64)
    s = (t >= a) & (k < n)
    cnt = np.bincount(k[s], minlength=n)[:n]
    sm = np.bincount(k[s], weights=y[s], minlength=n)[:n]
    ok = cnt > 0
    return sm[ok] / cnt[ok], float(cnt[ok].mean()) if ok.any() else 0.0


def sd_ci(sd, m):
    """95% interval of an SD estimated from m values (chi-square)."""
    from scipy import stats
    df = m - 1
    return sd * np.sqrt(df / stats.chi2.ppf(0.975, df)), sd * np.sqrt(df / stats.chi2.ppf(0.025, df))


def acf(z, maxlag):
    z = np.asarray(z, float) - np.mean(z)
    n = len(z)
    f = np.fft.rfft(z, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[:maxlag + 1]
    return a / a[0]


def mavg(v, w):
    """Centred moving average over w samples (NaN-aware, shorter at the ends)."""
    w = max(1, int(w))
    ok = np.isfinite(v)
    k = np.ones(w)
    num = np.convolve(np.where(ok, v, 0.0), k, "same")
    den = np.convolve(ok.astype(float), k, "same")
    with np.errstate(all="ignore"):
        return num / den


def oadev(x, m):
    """Overlapping Allan deviation of base averages x at m times the base length (NIST SP 1065, eq. 11)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    avg = (c[m:] - c[:-m]) / m
    d = avg[m:] - avg[:-m]
    return float(np.sqrt(0.5 * np.mean(d * d))) if len(d) else float("nan")


def blocking(x, widths=None):
    """SD of block means against block length over the steady part: list of dict(w, m, sd, iid, lo, hi), %."""
    a, T = x["a"], x["T"]
    s = x["t"] >= a
    y = x["pct"]
    sig = float(y[s].std(ddof=1))
    rate = s.sum() / (T - a)
    if widths is None:
        widths = np.unique(np.concatenate([np.geomspace(1.0 / rate, (T - a) / 4, 28), [1, 10, 33]]))
    res = []
    for w in widths:
        v, n = block_means(x["t"], y, w, a, T)
        if len(v) < 4 or n < 1:
            continue
        sd = float(v.std(ddof=1))
        lo, hi = sd_ci(sd, len(v))
        res.append(dict(w=float(w), m=len(v), n=n, sd=sd, iid=sig / np.sqrt(n), lo=lo, hi=hi))
    return sig, res


def cycle(x):
    """Strongest cycle in the detrended 1 s means of the steady part: (period s, share of variance)."""
    v, _ = block_means(x["t"], x["pct"], 1.0, x["a"], x["T"])
    if len(v) < 40:
        return float("nan"), 0.0
    return sb.top_cycle(v)


def block_len(k):
    """The kernel's block length: one wobble cycle where the cycle is strong, else DEFAULT_BLOCK_S."""
    _, x, _ = primary(k)
    if x is None:
        return DEFAULT_BLOCK_S, float("nan"), 0.0
    p, share = cycle(x)
    if share >= CYCLE_SHARE and 15 <= p <= 60:
        return float(round(p)), p, share
    return DEFAULT_BLOCK_S, p, share


# ---------------------------------------------------------------------------------------
# figures, stage 1
# ---------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, name):
    fig.savefig(os.path.join(FIGS, name), dpi=95, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def fig_s1_trace(plt, k, summ):
    src, x, runs = primary(k)
    if x is None:
        return
    bl, per, share = block_len(k)
    fig = plt.figure(figsize=(17, 12))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    t, y = x["t"], x["pct"]
    step = max(1, len(t) // 60000)
    ax.plot(t[::step], y[::step], ".", ms=0.6, color="0.6", alpha=0.35, rasterized=True,
            label=f"single replays (every {step}th)" if step > 1 else "single replays")
    for w, c in ((1.0, "C0"), (10.0, "C1"), (bl if bl != 10 else 33.0, "C3")):
        v, _ = block_means(t, y, w, 0, x["T"])
        ax.step(np.arange(len(v)) * w, v, where="post", color=c, lw=1.0 if w < 5 else 1.6, label=f"{w:g} s block means")
    sig = float(y[t >= x["a"]].std(ddof=1))
    ax.set(ylim=(-4 * sig, 4 * sig), xlabel="time since start (s)", ylabel="time per dispatch vs late level (%)",
           title=f"{k}: one cold {x['T']:.0f} s run ({x['dir']}/{x['tag']}), late level {x['late']:.3f} us")
    ax.axvspan(x["a"], x["T"], color="C2", alpha=0.05, label="steady part used for the statistics")
    ax.axhline(0, color="k", lw=0.5)
    ax.legend(fontsize=8, ncol=5, loc="lower right")
    # zoom: 2 s of single replays
    z0 = x["a"] + 60
    ax2 = fig.add_subplot(gs[1, 0])
    s = (t >= z0) & (t < z0 + 2)
    ax2.plot(t[s], y[s], ".-", ms=3, lw=0.4)
    ax2.axhline(float(y[s].mean()), color="C3", lw=1, label=f"mean of these {s.sum()} replays")
    ax2.set(xlabel="time (s)", ylabel="% vs late level", title="zoom: 2 s of single 4 ms replays")
    ax2.legend(fontsize=8)
    # zoom: 120 s of 1 s means with the clock
    ax3 = fig.add_subplot(gs[1, 1:])
    v1, _ = block_means(t, y, 1.0, 0, x["T"])
    tt = np.arange(len(v1)) + 0.5
    s1 = (tt >= z0) & (tt < z0 + 120)
    ax3.plot(tt[s1], v1[s1], "o-", ms=3, lw=0.8, label="1 s means")
    ax3.set(xlabel="time (s)", ylabel="% vs late level", title="zoom: 120 s of 1 s means; slowest XCD clock on the right (inverted)")
    if "clk1" in x:
        a3 = ax3.twinx()
        c = x["clk1"][:len(tt)]
        a3.plot(tt[s1], c[s1[:len(c)]] if len(c) == len(tt) else c[s1[:len(c)]], color="C3", lw=0.9, alpha=0.8)
        a3.invert_yaxis()
        a3.set_ylabel("slowest XCD clock (MHz)", color="C3")
        n = min(len(v1), len(x["clk1"]))
        ss = (np.arange(n) >= x["a"]) & np.isfinite(x["clk1"][:n])
        if ss.sum() > 10 and np.std(x["clk1"][:n][ss]) > 0:
            r = float(np.corrcoef(v1[:n][ss], x["clk1"][:n][ss])[0, 1])
            ax3.set_title(ax3.get_title() + f"; r = {r:+.2f} over the steady part")
            summ["clock_r"] = r
    ax3.legend(fontsize=8, loc="upper left")
    # 1b: repeats overlaid
    ax4 = fig.add_subplot(gs[2, 0])
    ref = float(np.mean([r_["late"] for r_ in runs])) if src == "repeat" else None
    for i, r_ in enumerate(sorted(runs, key=lambda r_: r_["tag"])):
        v, _ = block_means(r_["t"], r_["y"], 10.0, 0, r_["T"])
        base = ref if ref else r_["late"]
        ax4.plot(np.arange(len(v)) * 10 + 5, 100 * (v / base - 1), lw=0.9, label=f"{r_['dir']}/{r_['tag']}")
    ax4.axhline(0, color="k", lw=0.5)
    ax4.set(xlabel="time since start (s)", ylabel="10 s means, %",
            title=("5 cold repeats, one allocation (vs their common late level)" if src == "repeat"
                   else "every cold run, each its own allocation (vs its own late level)"))
    ax4.legend(fontsize=6)
    # 1g: the wobble folded at its period and the spectrum
    ax5 = fig.add_subplot(gs[2, 1])
    vs, _ = block_means(t, y, 1.0, x["a"], x["T"])
    if len(vs) > 60 and np.isfinite(per):
        d = sb.detrend(vs)
        P = int(round(per))
        nc = len(d) // P
        folded = d[:nc * P].reshape(nc, P)
        for row in folded:
            ax5.plot(np.arange(P), row, color="0.6", lw=0.6, alpha=0.6)
        ax5.plot(np.arange(P), folded.mean(axis=0), color="C3", lw=2, label=f"mean of {nc} cycles")
        ax5.set(xlabel=f"second within a {P} s cycle", ylabel="detrended 1 s means, %",
                title=f"the wobble: steady part folded at {per:.1f} s ({100 * share:.0f}% of the variance)")
        ax5.legend(fontsize=8)
    ax6 = fig.add_subplot(gs[2, 2])
    if len(vs) > 60:
        from scipy import signal
        d = sb.detrend(vs)
        f, Pw = signal.welch(d, fs=1.0, nperseg=min(256, len(d) // 2), detrend="linear")
        ok = f > 0
        ax6.semilogx(1 / f[ok], Pw[ok] * (f[1] - f[0]) / d.var(), "o-", ms=3)
        ax6.set(xlabel="period (s)", ylabel="share of the variance of the 1 s means",
                title="spectrum of the steady 1 s means (Welch 1967)")
        if np.isfinite(per):
            ax6.axvline(per, color="C3", lw=0.8, ls="--")
    for a_ in fig.axes:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, f"s1_trace_{k}.png")


def fig_s1_stats(plt, k, summ):
    src, x, runs = primary(k)
    if x is None:
        return
    bl, per, share = block_len(k)
    t, y, a, T = x["t"], x["pct"], x["a"], x["T"]
    s = t >= a
    sig, blk = blocking(x)
    rate = s.sum() / (T - a)
    fig, axs = plt.subplots(2, 4, figsize=(23, 10.5))
    # 1c: distributions of replays and block means (each scaled to peak 1)
    v1s, _ = block_means(t, y, 1.0, a, T)
    for ax, series in ((axs[0, 0], (0.0,)), (axs[0, 1], (1.0, 10.0, bl if bl != 10 else 33.0))):
        for w in series:
            c = {0.0: "0.4", 1.0: "C0", 10.0: "C1"}.get(w, "C3")
            if w == 0:
                v, n = y[s], 1.0
                lab = "single replays"
            else:
                v, n = block_means(t, y, w, a, T)
                lab = f"{w:g} s means ({len(v)})"
            v = v - v.mean()
            sd = float(v.std(ddof=1))
            h, e = np.histogram(v, bins=max(6, min(80, len(v) // 6)))
            ax.step((e[:-1] + e[1:]) / 2, h / h.max(), where="mid", color=c, lw=1.4,
                    label=f"{lab}: SD {sd:.3f}%\n   independent replays would give {sig / np.sqrt(n):.3f}%")
            iid = sig / np.sqrt(n)
            xs = np.linspace(-4 * max(sd, iid), 4 * max(sd, iid), 300)
            ax.plot(xs, np.exp(-0.5 * (xs / iid) ** 2), color=c, ls="--", lw=0.9)
        lim = 3.5 * (sig if series == (0.0,) else float(v1s.std()))
        ax.set(xlim=(-lim, lim), xlabel="deviation from the steady mean (%)", ylabel="count, scaled to peak 1")
        ax.legend(fontsize=7, loc="upper left")
    axs[0, 0].set_title("spread of single replays (dashed: normal curve, same SD)")
    axs[0, 1].set_title(f"spread of block means, x-axis {sig / v1s.std():.0f}x narrower\n"
                        "(dashed: what independent replays would give)")
    # 1d: the blocking curve
    ax = axs[0, 2]
    w = np.array([b["w"] for b in blk])
    ax.loglog(w, [b["sd"] for b in blk], "o-", color="C0", label="measured SD of block means")
    ax.fill_between(w, [b["lo"] for b in blk], [b["hi"] for b in blk], color="C0", alpha=0.15, label="95% interval (few blocks: wide)")
    ax.loglog(w, [b["iid"] for b in blk], "k--", label="sigma / sqrt(n): independent replays")
    for wq in (1.0, 10.0):
        b = min(blk, key=lambda b: abs(b["w"] - wq))
        neff = (sig / b["sd"]) ** 2
        ax.annotate(f"{b['w']:.0f} s: {b['n']:.0f} replays\nworth {neff:.0f} independent", (b["w"], b["sd"]),
                    textcoords="offset points", xytext=(-90, -38), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.set(xlabel="block length (s)", ylabel="SD of block means (%)",
           title="how precise is a mean of a given length? (blocking curve)")
    ax.legend(fontsize=7)
    # 1e: correlation
    ax = axs[0, 3]
    ys = y[s]
    lag = int(round(rate))
    ac = acf(ys, lag)
    v1, _ = block_means(t, y, 1.0, a, T)
    ac1 = acf(v1, min(120, len(v1) // 2))
    ax.plot(np.arange(1, lag + 1) / rate, ac[1:], color="0.4", lw=0.8, label=f"single replays (lag 1: {ac[1]:+.2f})")
    ax.plot(np.arange(1, len(ac1)), ac1[1:], "o-", ms=2.5, color="C0", lw=0.8, label=f"1 s means (lag 1 s: {ac1[1]:+.2f})")
    ax.axhline(0, color="k", lw=0.5)
    n_ = len(v1)
    ax.axhspan(-2 / np.sqrt(n_), 2 / np.sqrt(n_), color="C0", alpha=0.08, label="noise band of the 1 s curve")
    ax.set_xscale("log")
    ax.set(xlabel="lag (s)", ylabel="correlation", title="how alike are measurements a given time apart?")
    ax.legend(fontsize=7)
    # how many independent replays a block is worth
    ax = axs[1, 3]
    ax.loglog(w, [b["n"] for b in blk], "k--", label="replays per block")
    ax.loglog(w, [(sig / b["sd"]) ** 2 for b in blk], "o-", color="C0", label="independent replays they are worth: (sigma / SD)^2")
    ax.set(xlabel="block length (s)", ylabel="count", title="effective sample count\n(it stops growing where averaging stops helping)")
    ax.legend(fontsize=7)
    # scatter: neighbours
    ax = axs[1, 0]
    i = rng.choice(len(ys) - 1, size=min(4000, len(ys) - 1), replace=False)
    r0 = float(np.corrcoef(ys[:-1], ys[1:])[0, 1])
    ax.plot(ys[i], ys[i + 1], ".", ms=2, alpha=0.4, color="0.4", label=f"replay i vs i + 1: r = {r0:+.2f}")
    sc_ = sig / max(np.std(v1), 1e-9)
    r1 = float(np.corrcoef(v1[:-1], v1[1:])[0, 1])
    ax.plot(v1[:-1] * sc_, v1[1:] * sc_, "o", ms=3, color="C0", alpha=0.6,
            label=f"1 s mean k vs k + 1 (x {sc_:.0f}): r = {r1:+.2f}")
    vb, _ = block_means(t, y, bl if bl != 10 else 33.0, a, T)
    if len(vb) > 3:
        sb_ = sig / max(np.std(vb), 1e-9)
        rb = float(np.corrcoef(vb[:-1], vb[1:])[0, 1])
        ax.plot(vb[:-1] * sb_, vb[1:] * sb_, "s", ms=5, color="C3",
                label=f"{bl if bl != 10 else 33:g} s mean k vs k + 1 (x {sb_:.0f}): r = {rb:+.2f}")
        summ["r_block_next"] = rb
    ax.set(xlabel="measurement k (%, scaled)", ylabel="measurement k + 1 (%, scaled)", xlim=(-5 * sig, 5 * sig),
           ylim=(-5 * sig, 5 * sig), title="neighbours: each scaled to the replays' spread")
    ax.legend(fontsize=7)
    # 1f: thinning
    ax = axs[1, 1]
    W = 10.0
    full, n10 = block_means(t, y, W, a, T)
    sd_full = float(full.std(ddof=1))
    fr = np.array([1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005])
    sd_r, sd_k, mean_r = [], [], []
    for p in fr:
        reps = 1 if p == 1 else 20
        sds, means = [], []
        for _ in range(reps):
            keep = rng.random(len(t)) < p if p < 1 else np.ones(len(t), bool)
            v, _ = block_means(t[keep], y[keep], W, a, T)
            sds.append(v.std(ddof=1))
            means.append(y[keep & s].mean())
        sd_r.append(np.mean(sds))
        mean_r.append((np.mean(means), np.std(means)))
        kk = max(1, int(round(1 / p)))
        v, _ = block_means(t[::kk], y[::kk], W, a, T)
        sd_k.append(v.std(ddof=1))
    pred = np.sqrt(sd_full ** 2 + sig ** 2 * (1 / (fr * n10) - 1 / n10))
    ax.loglog(fr, sd_r, "o-", label="random fraction kept")
    ax.loglog(fr, sd_k, "s--", label="every k-th replay kept")
    ax.loglog(fr, pred, "k:", label="prediction: only the independent part grows")
    neff = (sig / sd_full) ** 2
    ax.axvline(neff / n10, color="C3", lw=0.8, ls="--", label=f"fraction = effective count ({neff:.0f} of {n10:.0f})")
    ax.invert_xaxis()
    ax.set(xlabel="fraction of replays kept", ylabel=f"SD of {W:g} s block means (%)",
           title=f"do we need every replay? ({W:g} s blocks)")
    ax.legend(fontsize=7)
    summ["thin"] = dict(fractions=fr.tolist(), sd_random=[float(v) for v in sd_r], sd_every=[float(v) for v in sd_k],
                        n10=n10, neff10=neff, sd10=sd_full)
    ax = axs[1, 2]
    mm = np.array(mean_r)
    w = np.array([b["w"] for b in blk])
    ax.errorbar(fr[1:], mm[1:, 0], yerr=2 * mm[1:, 1], fmt="o-", capsize=3, label="mean of the kept replays, +- 2 SD over draws")
    ax.axhline(mm[0, 0], color="k", lw=0.6, label="mean of every replay")
    ax.axhspan(mm[0, 0] - 2 * blk_sd(blk, T - a), mm[0, 0] + 2 * blk_sd(blk, T - a), color="C3", alpha=0.1,
               label="+- 2 SD of the whole steady mean itself (block noise)")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set(xlabel="fraction of replays kept", ylabel="steady mean (% vs late level)",
           title="the answer does not change when replays are dropped")
    ax.legend(fontsize=7)
    for a_ in axs.flat:
        a_.grid(alpha=0.3, which="both")
    fig.suptitle(f"{k}: statistics of the steady part ({a:.0f} to {T:.0f} s) of {x['dir']}/{x['tag']}", y=1.0)
    fig.tight_layout()
    _save(fig, f"s1_stats_{k}.png")
    summ.update(source=src, run=f"{x['dir']}/{x['tag']}", replay_sd=sig, lag1=float(ac[1]), lag1_1s=float(ac1[1]),
                rate=float(rate), block_s=bl, cycle_s=per, cycle_share=share,
                blocking={f"{b['w']:.4g}": dict(sd=b["sd"], iid=b["iid"], m=b["m"], n=b["n"]) for b in blk})


def blk_sd(blk, length):
    """SD of a mean over `length` s, from the longest block with at least 4 blocks, scaled by sqrt."""
    b = blk[-1]
    return b["sd"] * np.sqrt(b["w"] / length)


def fig_s1_wobble_all(plt, table):
    """Strongest cycle of every kernel's steady 1 s means, over every run long enough."""
    fig, axs = plt.subplots(2, 4, figsize=(19, 8))
    for ax, k in zip(axs.flat, ALL_KERNELS):
        runs = [x for x in cold_runs(k) if x["T"] - x["a"] >= 150]
        from scipy import signal
        for x in runs:
            v, _ = block_means(x["t"], x["pct"], 1.0, x["a"], x["T"])
            d = sb.detrend(v)
            f, Pw = signal.welch(d, fs=1.0, nperseg=min(128, len(d) // 2), detrend="linear")
            ok = f > 0
            ax.semilogx(1 / f[ok], Pw[ok] * (f[1] - f[0]) / d.var(), lw=0.7, alpha=0.7)
            p, share = cycle(x)
            table.append([k, f"{x['dir']}/{x['tag']}", f"{x['T'] - x['a']:.0f}", f"{p:.1f}", f"{100 * share:.0f}"])
        ax.axvline(33, color="k", ls=":", lw=0.8)
        ax.set(title=f"{k} ({len(runs)} runs)", xlabel="period (s)", ylabel="share of variance")
        ax.grid(alpha=0.3, which="both")
    fig.suptitle("Spectra of the steady 1 s means, every cold run (dotted: 33 s)")
    fig.tight_layout()
    _save(fig, "s1_wobble_all.png")


# ---------------------------------------------------------------------------------------
# figures, stage 2
# ---------------------------------------------------------------------------------------
def warmup_curve(k, T):
    """The part of the trace that repeats from run to run: A exp(-t / tau) fitted to the mean over
    cold runs of their 1 s % against their own late level (Welch's procedure, Law ch. 9, with a
    smooth curve in place of a moving average so that one run's level shifts don't enter it)."""
    from scipy.optimize import curve_fit
    src, _, runs = primary(k)
    rows = [block_means(x["t"], x["pct"], 1.0, 0, x["T"])[0] for x in runs]
    n = int(max(len(v) for v in rows))
    M = np.full((len(rows), n), np.nan)
    for i, v in enumerate(rows):
        M[i, :len(v)] = v
    with np.errstate(all="ignore"):
        mean = np.nanmean(M, axis=0)
    tt = np.arange(n) + 0.5
    f = lambda t, A, tau: A * np.exp(-t / tau)
    try:
        (A, tau), _ = curve_fit(f, tt, mean, p0=(mean[:10].mean(), 60.0), bounds=([-5, 1], [5, 300]))
    except RuntimeError:
        A, tau = 0.0, 60.0
    return f(np.arange(int(T)) + 0.5, A, tau), len(rows), float(A), float(tau)


def fig_s2_decompose(plt, summ):
    ks = [k for k in ("gemm_pb", "read64", "skinny64_nt") if primary(k)[1] is not None]
    fig, axs = plt.subplots(5, len(ks), figsize=(6.2 * len(ks), 14), sharex="col", squeeze=False)
    for j, k in enumerate(ks):
        _, x, runs = primary(k)
        v, _ = block_means(x["t"], x["pct"], 1.0, 0, x["T"])
        tt = np.arange(len(v)) + 0.5
        warm, nruns, A, tau = warmup_curve(k, len(v))
        r = v - warm
        slow = mavg(r, 99)
        mid = mavg(r, 5)
        wob = mid - slow
        fast = r - mid
        parts = [("1 s means (%)", v, "C0"),
                 (f"warm-up {A:+.2f}% exp(-t/{tau:.0f} s), {nruns} runs", warm, "C1"),
                 ("wobble, 5 to 99 s", wob, "C3"), ("wander and shifts, over 99 s", slow, "C4"),
                 ("fast noise, under 5 s", fast, "0.4")]
        st = tt >= x["a"]
        summ[k] = {}
        for i, (lab, q, c) in enumerate(parts):
            sd = float(np.nanstd(q[st]))
            axs[i, j].plot(tt, q, color=c, lw=0.7)
            axs[i, j].axhline(0, color="k", lw=0.4)
            axs[i, j].set_title(f"{k}: {lab}; steady SD {sd:.3f}%" if i else
                                f"{k} ({x['dir']}/{x['tag']}): {lab}", fontsize=9)
            summ[k][["trace", "warmup", "wobble", "slow", "fast"][i]] = sd
            axs[i, j].grid(alpha=0.3)
        summ[k].update(warm_A=A, warm_tau=tau)
        axs[-1, j].set_xlabel("time since start (s)")
    fig.suptitle("One cold run split into parts that add up to it (1 s means, % vs late level)", y=1.0)
    fig.tight_layout()
    _save(fig, "s2_decompose.png")


def fig_s2_allan(plt, summ):
    fig, axs = plt.subplots(1, 2, figsize=(17, 6.5))
    for ax, which in zip(axs, ("stage1", "long")):
        for i, k in enumerate(ALL_KERNELS):
            if which == "stage1":
                x = primary(k)[1]
            else:
                c = [x for d in SHIFT_DIRS for x in [load(d, t) for t in tags_of(d, f"{k}_*")] if x["kernel"] == k]
                x = max(c, key=lambda x: x["T"]) if c else None
            if x is None:
                continue
            tau0 = 0.05
            v, _ = block_means(x["t"], x["pct"], tau0, x["a"], x["T"])
            N = len(v)
            ms = np.unique(np.geomspace(1, N // 4, 40).astype(int))
            ad = np.array([oadev(v, m) for m in ms])
            ax.loglog(ms * tau0, ad, "-", color=f"C{i}", lw=1.3, label=f"{k} ({x['dir']}, {x['T'] - x['a']:.0f} s)")
            j = int(np.nanargmin(ad))
            ax.plot(ms[j] * tau0, ad[j], "o", color=f"C{i}")
            if which == "stage1":
                summ[k] = dict(run=f"{x['dir']}/{x['tag']}", floor=float(ad[j]), floor_tau=float(ms[j] * tau0),
                               adev={f"{m * tau0:.4g}": float(a) for m, a in zip(ms, ad)})
        for slope, lab, ls in ((-0.5, "slope -1/2: averaging helps (independent noise)", "--"),
                               (0.0, "flat: averaging no longer helps", ":"),
                               (0.5, "slope +1/2: averaging hurts (drift, wander)", "-.")):
            xs = np.array([0.05, 300])
            ax.loglog(xs, 0.1 * (xs / 3) ** slope, color="k", ls=ls, lw=0.8, label=lab)
        ax.set(xlabel="averaging time tau (s)", ylabel="Allan deviation (%)", ylim=(3e-3, 2),
               title=("steady part of each kernel's stage 1 run" if which == "stage1"
                      else "the longest run of each kernel (chain 9 where recorded)"))
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Allan deviation: how much two consecutive tau-second means differ (/ sqrt 2); dots: each curve's floor")
    fig.tight_layout()
    _save(fig, "s2_allan.png")


def discard_table(runs, tol, win=DRIFT_WIN_S, grid=10.0):
    """Smallest discard x (multiple of grid) such that every win-second window starting at or after x,
    and ending before the late window, is within tol % of its run's late level, in every run."""
    worst = {}
    for x in runs:
        end = x["T"] - LATE_S
        for st in np.arange(0, end - win + 1e-9, grid):
            v, _ = block_means(x["t"], x["pct"], win, st, st + win)
            if len(v):
                worst.setdefault(st, []).append(abs(float(v[0])))
    starts = sorted(worst)
    for i, st in enumerate(starts):
        if all(max(worst[s]) <= tol for s in starts[i:]):
            return float(st), len(runs)
    return float("nan"), len(runs)


def fig_s2_drift(plt, summ):
    ks = [k for k in ALL_KERNELS if cold_runs(k)]
    cols = 4
    rows = -(-len(ks) // cols)
    fig, axs = plt.subplots(2 * rows, cols, figsize=(20, 7.5 * rows), squeeze=False)
    for i, k in enumerate(ks):
        ax = axs[2 * (i // cols), i % cols]
        ax2 = axs[2 * (i // cols) + 1, i % cols]
        runs = cold_runs(k)
        env = {}
        for x in runs:
            v, _ = block_means(x["t"], x["pct"], DRIFT_WIN_S, 0, x["T"] - LATE_S)
            tt = np.arange(len(v)) * DRIFT_WIN_S + DRIFT_WIN_S / 2
            c = dict(cold="C0", b2b="C1", preheat="C2")[x["cls"]]
            ax.plot(tt, v, color=c, lw=0.6, alpha=0.6)
            for a_, b_ in zip(tt, v):
                env.setdefault(a_, []).append(b_)
            # trend in sliding 200 s windows of 10 s means
            v10, _ = block_means(x["t"], x["pct"], 10.0, 0, x["T"])
            tc, sl = [], []
            for st in range(0, len(v10) - 20 + 1, 5):
                seg = v10[st:st + 20]
                sl.append(np.polyfit(np.arange(20) * 10.0, seg, 1)[0] * 100)
                tc.append(st * 10 + 100)
            ax2.plot(tc, sl, color=c, lw=0.6, alpha=0.6)
        ks_ = sorted(env)
        ax.fill_between(ks_, [min(env[s]) for s in ks_], [max(env[s]) for s in ks_], color="0.5", alpha=0.15)
        ax.axhline(0, color="k", lw=0.5)
        res = {}
        cold = [x for x in runs if x["cls"] == "cold"]
        for tol in TOLS:
            res[tol] = discard_table(cold, tol)
        summ[k] = {str(t_): dict(discard=v[0], runs=v[1]) for t_, v in res.items()}
        txt = "; ".join(f"{t_:g}%: {'>' + str(int(max(x['T'] for x in cold) - LATE_S)) if not np.isfinite(v[0]) else int(v[0])} s"
                        for t_, v in res.items())
        ax.set(title=f"{k}: {len(cold)} cold runs (blue), b2b (orange)\ndiscard for a bias below {txt}", xlabel="time since start (s)",
               ylabel=f"{DRIFT_WIN_S:g} s window vs late level (%)")
        ax.title.set_fontsize(8)
        ax2.axhline(0, color="k", lw=0.5)
        ax2.set(xlabel="centre of a 200 s window (s)", ylabel="trend (% per 100 s)", title=f"{k}: trend of 10 s means in sliding 200 s windows")
        ax2.title.set_fontsize(8)
        for a_ in (ax, ax2):
            a_.grid(alpha=0.3, which="both")
            a_.set_xscale("log")
    for j in range(len(ks), rows * cols):
        axs[2 * (j // cols), j % cols].axis("off")
        axs[2 * (j // cols) + 1, j % cols].axis("off")
    fig.suptitle("The drift falls: 33 s windows against each run's late level (grey: envelope), and the local trend")
    fig.tight_layout()
    _save(fig, "s2_drift.png")


def fig_s2_shifts(plt, summ):
    runs = []
    for d in SHIFT_DIRS:
        for tag in tags_of(d):
            x = load(d, tag)
            if x["kernel"] in ("read64", "skinny64_nt", "read1g"):
                runs.append(x)
        if runs:
            break
    rep = {k: stage1_runs(k) for k in ("read64", "skinny64_nt")}
    has_rep = any(src == "repeat" for src, _ in rep.values())
    fig, axs = plt.subplots(3 if has_rep else 2, 1, figsize=(16, 13 if has_rep else 9), squeeze=False)
    axs = axs[:, 0]
    for i, x in enumerate(sorted(runs, key=lambda x: x["tag"])):
        v, _ = block_means(x["t"], x["pct"], 1.0, 60.0, x["T"])
        tt = 60 + np.arange(len(v)) + 0.5
        c = f"C{i % 10}"
        v10, _ = block_means(x["t"], x["pct"], 10.0, 60.0, x["T"])
        axs[0].plot(60 + np.arange(len(v10)) * 10 + 5, v10, color=c, lw=0.9, label=f"{x['dir']}/{x['tag']}")
        axs[1].plot(tt, np.cumsum(v - v.mean()), color=c, lw=1.0, label=f"{x['dir']}/{x['tag']}")
    axs[0].set(ylabel="10 s means vs late level (%)", title="long cold runs: kernels with level shifts, and read1g as the quiet control")
    axs[1].set(xlabel="time since start (s)", ylabel="cumulative sum of (1 s mean - run mean), % s",
               title="cumulative sum (Page 1954): a straight stretch is a stable level, a kink is a shift")
    axs[0].legend(fontsize=7, ncol=3)
    if has_rep:
        for k, (src, rr) in rep.items():
            if src != "repeat":
                continue
            ref = float(np.mean([r_["late"] for r_ in rr]))
            for r_ in rr:
                v, _ = block_means(r_["t"], r_["y"], 30.0, 60.0, r_["T"])
                axs[2].plot(60 + np.arange(len(v)) * 30 + 15, 100 * (v / ref - 1), lw=0.9,
                            ls="-" if k == "read64" else "--", label=f"{k} {r_['tag']}")
        axs[2].set(xlabel="time since start (s)", ylabel="30 s means vs the repeats' common late level (%)",
                   title="the same allocation, 5 cold repeats: do the levels recur?")
        axs[2].legend(fontsize=7, ncol=5)
    for a_ in axs:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, "s2_shifts.png")
    summ["runs"] = [f"{x['dir']}/{x['tag']}" for x in runs]


# ---------------------------------------------------------------------------------------
# figures, stage 3
# ---------------------------------------------------------------------------------------
def fig_s3(plt, summ, s1, adev):
    try:
        import stop_nested as sn
    except ImportError:
        return
    data = sn.load_all()
    if not data:
        return
    ks = list(data)
    # 3a: rings grouped by process
    fig, axs = plt.subplots(1, len(ks), figsize=(5.2 * len(ks), 5.5), squeeze=False)
    for ax, k in zip(axs[0], ks):
        d = data[k]
        Y = d["y"]  # [P, R, B] % vs grand mean
        P, R, B = Y.shape
        for p in range(P):
            for r in range(R):
                xpos = p * (R + 2) + r
                ax.plot([xpos] * B, Y[p, r], ".", color="0.6", ms=3)
                m = Y[p, r].mean()
                half = d["within_half"][p, r]
                ax.errorbar(xpos, m, yerr=half, fmt="o", ms=4, color=f"C{p}", capsize=2)
            ax.hlines(Y[p].mean(), p * (R + 2) - 0.5, p * (R + 2) + R - 0.5, color=f"C{p}", lw=1.5)
        ax.axhline(0, color="k", lw=0.5)
        ax.set(xticks=[p * (R + 2) + R / 2 - 0.5 for p in range(P)], xticklabels=[f"process {p}" for p in range(P)],
               ylabel="ring mean vs grand mean (%)",
               title=f"{k}: {P} processes x {R} rings x {B} blocks of {d['block_s']:g} s\n"
                     "bars: each ring's own 95% interval from its replays; grey: its blocks")
        ax.tick_params(axis="x", labelsize=7, rotation=30)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, "s3_rings.png")
    # 3b: the variance components
    fig, ax = plt.subplots(figsize=(10, 5.5))
    wdt = 0.25
    for j, k in enumerate(ks):
        c = data[k]["components"]
        for i, (name, col) in enumerate((("block", "C0"), ("allocation", "C1"), ("process", "C2"))):
            v = c[name]
            ax.bar(j + (i - 1) * wdt, v["sd"], wdt, color=col, label=name if j == 0 else None)
            ax.errorbar(j + (i - 1) * wdt, v["sd"], yerr=[[v["sd"] - v["lo"]], [v["hi"] - v["sd"]]], color="k", capsize=3)
    ax.set(xticks=range(len(ks)), xticklabels=ks, ylabel="SD (%)",
           title="Three levels of variation, each with its 95% interval\n(block: one block length; allocation: a new ring; process: a new process)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    _save(fig, "s3_components.png")
    # 3c: error budget
    fig, axs = plt.subplots(2, len(ks), figsize=(5.2 * len(ks), 10), squeeze=False)
    for j, k in enumerate(ks):
        c = data[k]["components"]
        unit_extra = c["process"]["sd"] ** 2 if data[k]["unit"] == "process" else 0.0
        sa = np.sqrt(c["allocation"]["sd"] ** 2 + unit_extra)
        Tw, Bw = within_curve(k, s1, adev)
        if Tw is None:
            continue
        T = np.geomspace(1, 600, 200)
        BT = np.exp(np.interp(np.log(T), np.log(Tw), np.log(Bw)))
        ax = axs[0, j]
        for kk in (1, 2, 4, 8):
            ax.loglog(T, np.sqrt((BT ** 2 + sa ** 2) / kk), label=f"{kk} allocation{'s' if kk > 1 else ''}")
            ax.axhline(sa / np.sqrt(kk), color="k", lw=0.4, ls=":")
        ax.loglog(T, BT, "k--", lw=0.8, label="within-run part alone")
        cross = T[np.argmax(BT < sa)] if (BT < sa).any() else float("nan")
        ax.axvline(cross, color="C3", lw=0.8, label=f"crossover {cross:.0f} s: within-run = allocation")
        ax.set(xlabel="seconds measured per allocation", ylabel="SD of the result (%)",
               title=f"{k}: allocation SD {sa:.3f}% ({data[k]['unit']} as unit)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, which="both")
        ax = axs[1, j]
        over = data[k]["overhead_s"]
        for budget in (60, 120, 300, 600):
            kk = np.arange(1, 41)
            per = budget / kk - over
            ok = per > 1
            if not ok.any():
                continue
            tot = np.sqrt((np.exp(np.interp(np.log(per[ok]), np.log(Tw), np.log(Bw))) ** 2 + sa ** 2) / kk[ok])
            ax.plot(kk[ok], tot, "o-", ms=3, label=f"{budget} s budget (best: {kk[ok][np.argmin(tot)]} units)")
        ax.set(xlabel="number of allocations the budget is split over", ylabel="SD of the result (%)", yscale="log",
               title=f"fixed budget, {over:g} s overhead per unit")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, which="both")
        summ.setdefault(k, {})["crossover_s"] = float(cross)
    fig.tight_layout()
    _save(fig, "s3_budget.png")
    # 3d: same kernel measured twice
    fig, axs = plt.subplots(1, len(ks), figsize=(5.2 * len(ks), 5.5), squeeze=False)
    for ax, k in zip(axs[0], ks):
        res = sn.same_twice(data[k], rng)
        for i, (lo, hi) in enumerate(res["naive"][:30]):
            ax.plot([i, i], [lo, hi], color="C3" if lo > 0 or hi < 0 else "0.5", lw=2)
        for i, (lo, hi) in enumerate(res["unit"][:30]):
            ax.plot([i + 32, i + 32], [lo, hi], color="C3" if lo > 0 or hi < 0 else "C0", lw=2)
        ax.axhline(0, color="k", lw=0.6)
        ax.set(xticks=[15, 47], xticklabels=[f"one ring each,\nreplay intervals\n{100 * res['naive_rate']:.0f}% 'differ'",
                                             f"{res['k']} {res['unit_name']}s each,\nWelch t on unit means\n{100 * res['unit_rate']:.0f}% 'differ'"],
               ylabel="B - A, 95% interval (%)", title=f"{k}: the same kernel measured twice (red: 'changed')")
        ax.grid(alpha=0.3, axis="y")
        summ.setdefault(k, {}).update(naive_rate=res["naive_rate"], unit_rate=res["unit_rate"])
    fig.tight_layout()
    _save(fig, "s3_same_twice.png")
    for k in ks:
        summ.setdefault(k, {}).update(components=data[k]["components"], unit=data[k]["unit"], block_s=data[k]["block_s"],
                                      decision=data[k]["decision"])


def within_curve(k, s1, adev):
    """(block lengths, SD of a mean of that length, %) within one run: the blocking curve, extended
    flat beyond its last point (the Allan floor does not fall further)."""
    b = s1.get(k, {}).get("blocking")
    if not b:
        return None, None
    w = np.array([float(x) for x in b])
    sd = np.array([b[x]["sd"] for x in b])
    o = np.argsort(w)
    w, sd = w[o], sd[o]
    w = np.concatenate([w, [1e5]])
    sd = np.concatenate([sd, [sd[-1]]])
    return w, sd


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------
def main():
    os.makedirs(FIGS, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    plt = _plt()
    S = dict(stage1={}, wobble=[], decompose={}, allan={}, drift={}, shifts={}, stage3={})
    for k in S1_KERNELS:
        S["stage1"][k] = {}
        fig_s1_trace(plt, k, S["stage1"][k])
        fig_s1_stats(plt, k, S["stage1"][k])
        print("stage 1:", k, flush=True)
    fig_s1_wobble_all(plt, S["wobble"])
    fig_s2_decompose(plt, S["decompose"])
    fig_s2_allan(plt, S["allan"])
    fig_s2_drift(plt, S["drift"])
    fig_s2_shifts(plt, S["shifts"])
    print("stage 2 done", flush=True)
    fig_s3(plt, S["stage3"], S["stage1"], S["allan"])
    params = {}
    for k in ALL_KERNELS:
        bl, per, share = block_len(k) if k in S1_KERNELS else (DEFAULT_BLOCK_S, float("nan"), 0.0)
        s3 = S["stage3"].get(k, {})
        b = s3.get("block_s", bl)
        w, sd = within_curve(k, S["stage1"], None)
        block_sd = float(np.exp(np.interp(np.log(b), np.log(w), np.log(sd)))) if w is not None else None
        if s3.get("components"):
            block_sd = s3["components"]["block"]["sd"]
        params[k] = dict(block_s=b, block_sd=block_sd, cycle_s=per, cycle_share=share,
                         discard=S["drift"].get(k, {}), unit=s3.get("unit"), components=s3.get("components"))
    json.dump(params, open(os.path.join(OUT, "params.json"), "w"), indent=1, default=float)
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    write_summary(S)
    print("figures in", FIGS)


def write_summary(S):
    f = sc.fmt
    L = ["# Numbers behind stopping_method.md", "", "Written by `mre/stop_story.py`; figures in `stopping_method_figures/`.", "",
         "## Stage 1: one run, steady part", ""]
    rows = []
    for k, s in S["stage1"].items():
        if not s.get("blocking"):
            continue
        b = s["blocking"]
        get = lambda w: min(b.items(), key=lambda kv: abs(float(kv[0]) - w))[1]
        rows.append([k, s["run"], f(s["replay_sd"], ".3f"), f(s["lag1"], "+.2f"), f(s["lag1_1s"], "+.2f"),
                     f(get(1)["sd"], ".3f"), f(get(1)["iid"], ".3f"), f(get(10)["sd"], ".3f"), f(get(10)["iid"], ".4f"),
                     f(get(33)["sd"], ".3f"), f"{s['thin']['neff10']:.0f} / {s['thin']['n10']:.0f}",
                     f(s["cycle_s"], ".1f"), f(100 * s["cycle_share"], ".0f"), f(s.get("clock_r"), "+.2f"), f(s["block_s"], ".0f")])
    L += sc.md_table(["kernel", "run", "replay SD %", "lag 1", "lag 1 s (1 s means)", "SD 1 s %", "indep. 1 s %",
                      "SD 10 s %", "indep. 10 s %", "SD 33 s %", "10 s: effective / replays", "cycle s", "cycle share %",
                      "r with clock", "block s"], rows)
    L += ["", "Thinning (SD of 10 s means, %, random fraction kept):", ""]
    rows = []
    for k, s in S["stage1"].items():
        if "thin" in s:
            rows.append([k] + [f(v, ".4f") for v in s["thin"]["sd_random"]])
    fr = next((s["thin"]["fractions"] for s in S["stage1"].values() if "thin" in s), [])
    L += sc.md_table(["kernel"] + [f"{v:g}" for v in fr], rows)
    L += ["", "## Stage 1: the strongest cycle in every cold run", ""]
    L += sc.md_table(["kernel", "run", "steady s", "period s", "share %"], S["wobble"])
    L += ["", "## Stage 2: the parts of one cold run (SD over the steady part, %)", ""]
    L += sc.md_table(["kernel", "1 s means", "warm-up", "wobble", "slow", "fast"],
                     [[k] + [f(v.get(n), ".3f") for n in ("trace", "warmup", "wobble", "slow", "fast")] for k, v in S["decompose"].items()])
    L += ["", "## Stage 2: Allan deviation floor", ""]
    L += sc.md_table(["kernel", "run", "floor %", "at tau s"],
                     [[k, v["run"], f(v["floor"], ".3f"), f(v["floor_tau"], ".1f")] for k, v in S["allan"].items()])
    L += ["", f"## Stage 2: discard for a bias below a tolerance ({DRIFT_WIN_S:g} s windows, all cold runs)", ""]
    L += sc.md_table(["kernel", "cold runs"] + [f"{t:g}%" for t in TOLS],
                     [[k, next(iter(v.values()))["runs"]] + [("never" if not np.isfinite(v[str(t)]["discard"]) else f"{v[str(t)]['discard']:.0f} s")
                                                             for t in TOLS] for k, v in S["drift"].items()])
    if S["stage3"]:
        L += ["", "## Stage 3: variance components (SD %, 95% interval)", ""]
        rows = []
        for k, v in S["stage3"].items():
            if "components" not in v:
                continue
            c = v["components"]
            rows.append([k, f(v["block_s"], ".0f")] + [f"{c[n]['sd']:.3f} ({c[n]['lo']:.3f} to {c[n]['hi']:.3f})" for n in ("block", "allocation", "process")]
                        + [v["unit"], f(v.get("crossover_s"), ".0f"), f(100 * v.get("naive_rate", np.nan), ".0f"), f(100 * v.get("unit_rate", np.nan), ".0f")])
        L += sc.md_table(["kernel", "block s", "block", "allocation", "process", "unit", "crossover s", "naive 'differ' %", "unit 'differ' %"], rows)
        L += [""] + [f"- {k}: {v['decision']}" for k, v in S["stage3"].items() if "decision" in v]
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
