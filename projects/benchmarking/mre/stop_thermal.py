"""What the 33 s wobble and the slow drift are (MI355X).

Two analyses, CPU only:

    python3 stop_thermal.py --existing        # recorded runs -> results/stop/thermal/existing.md, existing.png
    python3 stop_thermal.py --analyse         # the chain_thermal.sh run -> results/stop/thermal/summary.md, *.png

--existing uses
- results/stop/longsets5: read64 on six GPUs at once for 1800 s, a firmware sampler on each, starts within 0.5 s
  (wall-clock): is the temperature, clock or time of one GPU in step with the others? Null: the same pairs taken
  from two sessions (longsets5 against longsets6's sampled GPUs, aligned by time since the start);
- the stage 1 runs of gemm_pb (repeat/, 5 x 900 s) and gemm_lp (long/, 4 x 300 s): at the wobble period, the
  amplitude and phase against the kernel's time of the socket, XCD, AID and HBM power, the PPT clock limit, the
  clocks of XCDs 0-3 and 4-7, and the socket temperature;
- the same gemm_pb runs at periods over 100 s: the time against the socket temperature (the slow wander).

--analyse uses what chain_thermal.sh writes to --out: phases.txt (phase name, wall-clock start and end), gpus.npz
(gpu_thermal_log.py: every GPU's metrics at 10 Hz), the stop_longsets runs (JSON with wall_start, replays, 1 ms
sampler) and, if the host logger ran, ipmi.csv (ipmi_log.sh). The GPUs never under test are the coolant
thermometers: each one's socket temperature, corrected for its own power with a slope fitted over the idle
phases, averaged over them ("coolant proxy").

Conventions: 1 s means on a wall-clock grid; spectra by Welch's method (Hann, 50% overlap) of linearly detrended
series; "phase" of a signal is against the kernel's time per dispatch at the wobble period (0: in step, +-180:
opposite); coherence 1 means one signal is a fixed linear filter of the other at that period.
"""

import argparse
import csv
import glob
import itertools
import json
import os

import numpy as np
from scipy import signal

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "thermal")
WOBBLE_BAND = (25.0, 45.0)
SLOW_BAND = (80.0, 200.0)
IDLE_PHASES = ("idle_base", "idle_mid", "idle_tail")


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def binmean(t, y, edges):
    """Mean of y over [edges[i], edges[i + 1]); NaN where empty."""
    n = len(edges) - 1
    i = np.searchsorted(edges, t, side="right") - 1
    ok = (i >= 0) & (i < n) & np.isfinite(y)
    c = np.bincount(i[ok], minlength=n)
    s = np.bincount(i[ok], weights=y[ok], minlength=n)
    with np.errstate(all="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def fill(x):
    x = np.asarray(x, float).copy()
    ok = np.isfinite(x)
    if ok.sum() >= 2 and not ok.all():
        x[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), x[ok])
    return x


def prep(x):
    return signal.detrend(fill(x))


def nper_for(n, longest=360):
    return int(min(longest, n // 2))


def band_share(x, band, nper=None):
    d = prep(x)
    f, P = signal.welch(d, fs=1.0, nperseg=nper or nper_for(len(d)))
    per = 1 / np.maximum(f, 1e-12)
    s = (per > band[0]) & (per < band[1])
    return float(P[s].sum() / P[1:].sum()), float(per[s][np.argmax(P[s])]) if s.any() else float("nan")


def coherence_band(x, y, band, nper=None):
    nper = nper or nper_for(len(x))
    f, C = signal.coherence(prep(x), prep(y), fs=1.0, nperseg=nper)
    _, P = signal.csd(prep(x), prep(y), fs=1.0, nperseg=nper)
    per = 1 / np.maximum(f, 1e-12)
    s = (per > band[0]) & (per < band[1])
    j = np.flatnonzero(s)[np.argmax(np.abs(P[s]))]
    return float(C[s].mean()), float(np.degrees(np.angle(P[j])))


def at_period(ref, y, period, nper):
    """(amplitude of y at period, phase of y against ref in degrees, coherence)."""
    r, d = prep(ref), prep(y)
    f, P = signal.csd(r, d, fs=1.0, nperseg=nper)
    _, C = signal.coherence(r, d, fs=1.0, nperseg=nper)
    _, Pyy = signal.welch(d, fs=1.0, nperseg=nper)
    j = int(np.argmin(np.abs(f - 1 / period)))
    amp = np.sqrt(2 * Pyy[max(1, j - 1):j + 2].sum() * (f[1] - f[0]))
    return float(amp), float(np.degrees(np.angle(P[j]))), float(C[j])


def coh_threshold(n, nper):
    """95% level of the coherence at one frequency of two unrelated series, Welch with Hann windows overlapping by
    half (nearly independent segments, so k of them count as k)."""
    k = max(2, 2 * n // nper - 1)
    return 1 - 0.05 ** (1 / (k - 1))


def cycle_fit(out, tag, a=40.0, b=400.0):
    """The wobble of one run as a sinusoid: (period s, amplitude %, time of its first peak in s after the start of timing),
    fitted to the 1 s means from a to b s, detrended and band-passed to 20-50 s."""
    from scipy.optimize import curve_fit
    edges = np.arange(0.0, b + 1.0, 1.0)
    y = pct(run_series(out, tag, edges)["us"])
    t = edges[:-1] + 0.5
    s = t >= a
    bb, ba = signal.butter(2, [1 / 50, 1 / 20], btype="band", fs=1.0)
    yy, ts = signal.filtfilt(bb, ba, prep(y[s])), t[s]
    best = None
    for p0 in np.arange(30.0, 37.0, 0.5):
        try:
            p, _ = curve_fit(lambda u, A, P, ph: A * np.cos(2 * np.pi * u / P + ph), ts, yy, p0=(0.1, p0, 0.0), maxfev=5000)
        except RuntimeError:
            continue
        res = np.sum((yy - p[0] * np.cos(2 * np.pi * ts / p[1] + p[2])) ** 2)
        if best is None or res < best[0]:
            best = (res, p)
    A, P, ph = best[1]
    if A < 0:
        A, ph = -A, ph + np.pi
    return float(P), float(A), float(((-ph) % (2 * np.pi)) / (2 * np.pi) * P)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def run_series(out, tag, edges, wall=False):
    """1 s means of one recorded run on `edges` (s since the first replay, or wall-clock if wall): the time per
    dispatch (us), and from the sampler the socket, XCD, AID, HBM power, the PPT clock limit, the clock of each XCD,
    the socket temperature and the two valid XCD temperatures."""
    m, r = sc.load_replays(out, tag)
    if np.ndim(m["n"]) > 0:
        s = r["seg"] == 1
        r = {k: v[s] for k, v in r.items()}
    t0 = float(r["start_s"][0])
    shift = (m["wall_start"] - t0) if wall else -t0
    x = dict(meta=m, us=binmean(r["end_s"] + shift, r["us"], edges))
    pmf = os.path.join(out, tag + "_pm.npz")
    if os.path.exists(pmf):
        p = sc.load_pm(pmf)
        tp = p["t_s"] + shift
        for k in ("socket_w", "xcd_w", "aid_w", "hbm_w", "ppt0_limit_mhz", "socket_c", "hbm_max_c", "ppt_frac"):
            x[k] = binmean(tp, p[k].astype(np.float64), edges)
        x["clk"] = np.stack([binmean(tp, p["clk_mhz"][:, j].astype(np.float64), edges) for j in range(8)], 1)
        xc = p["xcd_c"].astype(np.float64)
        x["xcd_c"] = [binmean(tp, xc[:, j], edges) for j in range(8) if np.isfinite(xc[:, j]).mean() > 0.5]
    return x


def pct(v, ref=None):
    ref = np.nanmean(v) if ref is None else ref
    return 100 * (v / ref - 1)


# ---------------------------------------------------------------------------------------
# --existing
# ---------------------------------------------------------------------------------------
def six_gpus(L, figs):
    a_dir, b_dir = os.path.join(sc.RESULTS, "longsets5"), os.path.join(sc.RESULTS, "longsets6")
    edges = np.arange(100.0, 1701.0, 1.0)
    load = lambda d: {sc.load_replays(d, os.path.basename(p)[:-7])[0]["bdf"][5:7]: run_series(d, os.path.basename(p)[:-7], edges)
                      for p in sorted(glob.glob(os.path.join(d, "*_pm.npz")))}
    A, B = load(a_dir), load(b_dir)
    starts = [x["meta"]["wall_start"] for x in A.values()]
    series = dict(socket_c=lambda x: x["socket_c"], clk=lambda x: np.nanmin(x["clk"], 1), socket_w=lambda x: x["socket_w"],
                  time=lambda x: pct(x["us"]))
    n, nper = len(edges) - 1, 360
    thr = coh_threshold(n, nper)
    rows = []
    for name, get in series.items():
        same = [(coherence_band(get(A[a]), get(A[b]), SLOW_BAND, nper), coherence_band(get(A[a]), get(A[b]), WOBBLE_BAND, nper))
                for a, b in itertools.combinations(A, 2)]
        other = [(coherence_band(get(A[a]), get(B[b]), SLOW_BAND, nper)[0], coherence_band(get(A[a]), get(B[b]), WOBBLE_BAND, nper)[0])
                 for a in A for b in B]
        ph = [s[0][1] for s in same]
        rows.append([name, f"{np.mean([s[0][0] for s in same]):.2f}", f"{np.mean([o[0] for o in other]):.2f}",
                     f"{min(ph):+.0f} to {max(ph):+.0f}", f"{np.mean([s[1][0] for s in same]):.2f}",
                     f"{np.mean([o[1] for o in other]):.2f}"])
    D = np.array([prep(A[k]["socket_c"]) for k in A])
    common = D.mean(0)
    corr = [float(np.corrcoef(d, common)[0, 1]) for d in D]
    f, P = signal.welch(common, fs=1.0, nperseg=800)
    top = np.argsort(P[1:])[::-1][:3] + 1
    raw_mean = np.nanmean([A[k]["socket_c"] for k in A], axis=0)
    trend = np.polyfit(np.arange(n), fill(raw_mean), 1)[0] * 1000
    L += ["## 1. Six GPUs at once: is anything in step across GPUs?", "",
          f"`longsets5`: `read64` on GPUs {', '.join(A)} at once for 1800 s (starts within {max(starts) - min(starts):.1f} s), "
          f"1 s means from 100 to 1700 s. Coherence averaged over the band, mean over the {len(list(itertools.combinations(A, 2)))} "
          f"pairs; null: the same GPUs paired with {len(B)} sampled GPUs of `longsets6` (another session), aligned by time since the "
          f"start. The band means of unrelated series sit near the null column; at a single period the 95% level is about "
          f"{thr:.2f}. Phase: at the strongest cross-spectral line in the band.", ""]
    L += sc.md_table(["signal", f"coherence {SLOW_BAND[0]:.0f}-{SLOW_BAND[1]:.0f} s, same session", "other session",
                      "phase between GPUs (deg)", f"coherence {WOBBLE_BAND[0]:.0f}-{WOBBLE_BAND[1]:.0f} s, same session", "other session"], rows)
    L += ["", f"The common part of the six socket temperatures (mean of the detrended series): SD {common.std():.3f} C; each GPU's "
          f"correlation with it {min(corr):.2f} to {max(corr):.2f} at zero lag; strongest periods "
          f"{', '.join(f'{1 / f[j]:.0f} s ({100 * P[j] / P[1:].sum():.0f}%)' for j in top)}. Mean socket temperature trend over "
          f"the run: {trend:+.2f} C per 1000 s.", ""]
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.2))
    t = edges[:-1] + 0.5
    for k, d in zip(A, D):
        axs[0].plot(t, d, lw=0.6, label=f"GPU {k}")
    axs[0].plot(t, common, "k", lw=1.2, label="mean")
    axs[0].set(title="six GPUs running read64 at once: detrended socket temperature", xlabel="s since start", ylabel="C")
    axs[0].legend(fontsize=7, ncol=4)
    for name, c in (("socket_c", "C3"), ("clk", "C0")):
        get = series[name]
        cs = []
        for a_, b_ in itertools.combinations(A, 2):
            f, C = signal.coherence(prep(get(A[a_])), prep(get(A[b_])), fs=1.0, nperseg=nper)
            cs.append(C)
        cn = []
        for a_ in A:
            for b_ in B:
                f, C = signal.coherence(prep(get(A[a_])), prep(get(B[b_])), fs=1.0, nperseg=nper)
                cn.append(C)
        ok = f > 0
        axs[1].semilogx(1 / f[ok], np.mean(cs, 0)[ok], c, label=f"{name}, same session")
        axs[1].semilogx(1 / f[ok], np.mean(cn, 0)[ok], c, ls=":", label=f"{name}, other session (null)")
    axs[1].axvline(33, color="k", ls=":", lw=0.8)
    axs[1].set(title="coherence between GPUs (mean over pairs)", xlabel="period (s)", ylabel="coherence", ylim=(0, 1))
    axs[1].legend(fontsize=7)
    axs[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    figs.append(fig)


WOB_SIGNALS = [("socket_w", "socket power (W)"), ("xcd_w", "XCD power (W)"), ("aid_w", "AID power (W)"), ("hbm_w", "HBM power (W)"),
               ("ppt0_limit_mhz", "PPT clock limit (MHz)"), ("clk_lo", "clock, XCDs 0-3 (MHz)"), ("clk_hi", "clock, XCDs 4-7 (MHz)"),
               ("socket_c", "socket temperature (C)")]


def wobble_signals(x):
    y = {k: x[k] for k, _ in WOB_SIGNALS if k in x}
    y["clk_lo"] = np.nanmean(x["clk"][:, :4], 1)
    y["clk_hi"] = np.nanmean(x["clk"][:, 4:], 1)
    y["time"] = pct(x["us"])
    return y


def wobble_anatomy(L, figs):
    groups = [("gemm_pb", "repeat", [f"gemm_pb_p0_r{i}" for i in range(5)], 300.0, 900.0),
              ("gemm_lp", "long", [f"gemm_lp_r{i}" for i in range(4)], 120.0, 300.0)]
    L += ["## 2. The wobble, signal by signal", "",
          "Steady part of each stage 1 run (`gemm_pb`: `repeat/`, from 300 s; `gemm_lp`: `long/`, from 120 s), 1 s means. At "
          "the period of the strongest line of the kernel's time in 25-45 s: each signal's amplitude, its phase against the "
          "time (0: in step, +-180: opposite) and coherence with it. Median over the runs (phase: circular mean).", ""]
    keep = {}
    for k, d, tags, a, T in groups:
        out = os.path.join(sc.RESULTS, d)
        edges = np.arange(a, T + 1e-9, 1.0)
        res, per, tamp, means = {}, [], [], []
        for tag in tags:
            if not os.path.exists(os.path.join(out, tag + "_pm.npz")):
                continue
            x = run_series(out, tag, edges)
            y = wobble_signals(x)
            nper = nper_for(len(edges) - 1, 330)
            sh, p = band_share(y["time"], WOBBLE_BAND, nper)
            per.append(p)
            tamp.append(at_period(y["time"], y["time"], p, nper)[0])
            means.append([np.nanmean(x["socket_w"]), np.nanmean(x["ppt_frac"]), np.nanmean(x["clk"][:, :4]), np.nanmean(x["clk"][:, 4:])])
            for s, _ in WOB_SIGNALS:
                res.setdefault(s, []).append(at_period(y["time"], y[s], p, nper))
            keep.setdefault(k, (tag, edges, y))
        if not per:
            continue
        mw, mp, ml, mh = np.mean(means, 0)
        L += [f"**{k}** ({len(per)} runs; mean {mw:.0f} W, at the power limit {100 * mp:.0f}% of the time; clocks {ml:.0f} MHz on "
              f"XCDs 0-3, {mh:.0f} MHz on XCDs 4-7): the time's line at {np.median(per):.0f} s, amplitude {np.median(tamp):.3f}%.", ""]
        rows = []
        for s, label in WOB_SIGNALS:
            v = np.array(res[s])
            ph = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(v[:, 1])))))
            rows.append([label, f"{np.median(v[:, 0]):.3f}", f"{ph:+.0f}", f"{np.median(v[:, 2]):.2f}"])
        L += sc.md_table(["signal", "amplitude", "phase against the time (deg)", "coherence"], rows) + [""]
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.6))
    bb, ba = signal.butter(2, [1 / 50, 1 / 20], btype="band", fs=1.0)
    for ax, (k, (tag, edges, y)) in zip(axs, keep.items()):
        t = edges[:-1] + 0.5
        s = t < t[0] + 180
        for name, lab, c in (("time", "time per dispatch", "k"), ("ppt0_limit_mhz", "PPT clock limit", "C1"), ("clk_lo", "clock XCDs 0-3", "C0"),
                             ("clk_hi", "clock XCDs 4-7", "C2"), ("socket_c", "socket temperature", "C3"), ("socket_w", "socket power", "C4")):
            if np.nanstd(y[name]) > 0:
                v = signal.filtfilt(bb, ba, prep(y[name]))
                ax.plot(t[s], (v / v.std())[s], c, lw=1.6 if name == "time" else 0.9, label=lab)
        ax.set(title=f"{k} ({tag}): 1 s means band-passed to 20-50 s, each scaled to unit SD", xlabel="s since the start", ylabel="SD units")
        ax.legend(fontsize=7, ncol=3)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    figs.append(fig)


def slow_wander(L):
    out = os.path.join(sc.RESULTS, "repeat")
    rows = []
    for i in range(5):
        tag = f"gemm_pb_p0_r{i}"
        if not os.path.exists(os.path.join(out, tag + "_pm.npz")):
            continue
        edges = np.arange(300.0, 901.0, 30.0)
        x = run_series(out, tag, edges)
        y, c = pct(x["us"]), x["socket_c"]
        ok = np.isfinite(y) & np.isfinite(c)
        b = np.polyfit(c[ok], y[ok], 1)[0]
        rows.append([tag, f"{np.ptp(c[ok]):.2f}", f"{np.ptp(y[ok]):.3f}", f"{b:+.3f}", f"{np.corrcoef(c[ok], y[ok])[0, 1]:+.2f}"])
    L += ["## 3. The slow wander of `gemm_pb`: time against socket temperature", "",
          "30 s means of each `gemm_pb` repeat from 300 to 900 s: the range of the socket temperature and of the time, the "
          "slope of time on temperature and their correlation.", ""]
    L += sc.md_table(["run", "socket C range", "time range %", "slope %/C", "correlation"], rows) + [""]


def existing(out):
    os.makedirs(out, exist_ok=True)
    L = ["# The wobble and the drift in the recorded runs", "", "`stop_thermal.py --existing` (CPU only, recorded runs).", ""]
    figs = []
    six_gpus(L, figs)
    wobble_anatomy(L, figs)
    slow_wander(L)
    plt = _plt()
    for i, fig in enumerate(figs):
        fig.savefig(os.path.join(out, f"existing_{i + 1}.png"), dpi=95, bbox_inches="tight")
        plt.close(fig)
    L += ["Figures: `existing_1.png` (six GPUs), `existing_2.png` (the wobble's signals).", ""]
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "existing.md"), "w").write(txt)
    print(txt)


# ---------------------------------------------------------------------------------------
# --analyse
# ---------------------------------------------------------------------------------------
def load_phases(out):
    ph = {}
    for ln in open(os.path.join(out, "phases.txt")):
        if ln.startswith("#") or not ln.strip():
            continue
        name, a, b = ln.split()
        ph[name] = (float(a), float(b))
    return ph


def load_gpus(out, edges):
    """{bus: dict(sock, hbm, vr, w, clk [n, 8], ppt)} as 1 s means on the wall-clock edges."""
    z = np.load(os.path.join(out, "gpus.npz"))
    t = z["wall_s"]
    tm = 0.5 * (t[1:] + t[:-1])
    fix = float(z["fix"])
    res = {}
    for g, bdf in enumerate(z["bdfs"]):
        cnt = np.diff(z["AccumulationCounter"][:, g].astype(np.float64))
        dts = np.diff(z["Timestamp"][:, g].astype(np.float64)) * float(z["ts_s"])
        ok = (cnt > 0) & (dts > 0)
        with np.errstate(all="ignore"):
            w = np.where(ok, np.diff(z["SocketEnergyAcc"][:, g].astype(np.float64)) * float(z["energy_j"]) / dts, np.nan)
            clk = np.where(ok[:, None], np.diff(z["GfxclkFrequencyAcc"][:, g, :].astype(np.float64), axis=0) / fix / cnt[:, None], np.nan)
            ppt = np.where(ok, np.diff(z["PptResidencyAcc"][:, g].astype(np.float64)) / cnt, np.nan)
        cur = lambda k: z[k][:, g].astype(np.float64) / fix
        res[str(bdf)[5:7]] = dict(sock=binmean(t, cur("MaxSocketTemperature"), edges), hbm=binmean(t, cur("MaxHbmTemperature"), edges),
                                  vr=binmean(t, cur("MaxVrTemperature"), edges), w=binmean(tm, w, edges), ppt=binmean(tm, ppt, edges),
                                  clk=np.stack([binmean(tm, clk[:, j], edges) for j in range(8)], 1))
    return res


def load_ipmi(out, edges):
    p = os.path.join(out, "ipmi.csv")
    if not os.path.exists(p):
        return {}, {}
    data, units = {}, {}
    with open(p) as f:
        for row in csv.DictReader(f):
            try:
                data.setdefault(row["sensor"], []).append((float(row["wall_s"]), float(row["value"])))
                units[row["sensor"]] = row["unit"]
            except (ValueError, KeyError, TypeError):
                continue
    res = {}
    for k, v in data.items():
        a = np.array(v)
        b = binmean(a[:, 0], a[:, 1], edges)
        if np.isfinite(b).sum() > 10:
            res[k] = b
    return res, units


def load_runs(out, edges):
    runs = []
    for p in sorted(glob.glob(os.path.join(out, "*.json"))):
        tag = os.path.basename(p)[:-5]
        if not os.path.exists(os.path.join(out, tag + "_replays.npz")):
            continue
        x = run_series(out, tag, edges, wall=True)
        runs.append((tag, x))
    return runs


def phase_mask(ph, name, t, skip=0.0):
    a, b = ph[name]
    return (t >= a + skip) & (t < b)


def analyse(out):
    ph = load_phases(out)
    w0 = min(a for a, _ in ph.values())
    w1 = max(b for _, b in ph.values())
    edges = np.arange(np.floor(w0), np.ceil(w1) + 1.0, 1.0)
    t = edges[:-1] + 0.5
    G = load_gpus(out, edges)
    I, units = load_ipmi(out, edges)
    runs = load_runs(out, edges)
    tested = {x["meta"]["bdf"][5:7] for _, x in runs}
    idle = [g for g in G if g not in tested]
    idle_mask = np.zeros(len(t), bool)
    for name in IDLE_PHASES:
        if name in ph:
            idle_mask |= phase_mask(ph, name, t, skip=120.0)
    # coolant proxy: each never-tested GPU's socket temperature with its own power's effect removed (slope over idle)
    corr, slopes = [], {}
    for g in idle:
        s, w = G[g]["sock"], G[g]["w"]
        ok = idle_mask & np.isfinite(s) & np.isfinite(w)
        r = np.polyfit(w[ok], s[ok], 1)[0] if ok.sum() > 100 and np.nanstd(w[ok]) > 0.5 else 0.0
        slopes[g] = r
        corr.append(s - r * (w - np.nanmean(w[ok])))
    proxy = np.nanmean(corr, 0)
    L = ["# The wobble and the drift, measured with the coolant proxy", "",
         f"`stop_thermal.py --analyse`, run of {_utc(w0)} to {_utc(w1)} (`chain_thermal.sh`). GPUs under test: "
         f"{', '.join(sorted(tested))}. Coolant proxy: the mean socket temperature of GPUs {', '.join(idle)} (never under test), "
         f"each corrected for its own power (slopes {', '.join(f'{slopes[g]:.3f}' for g in idle)} C/W, fitted over the idle phases "
         f"from 120 s in). Host sensors: {'ipmi.csv, ' + str(len(I)) + ' sensors' if I else 'none (ipmi_log.sh did not run)'}.", "",
         "## Phases", ""]
    L += sc.md_table(["phase", "start (UTC)", "s", "coolant proxy at start / end (C)"],
                     [[k, _utc(a), f"{b - a:.0f}", f"{_at(proxy, t, a):.2f} / {_at(proxy, t, b):.2f}"] for k, (a, b) in ph.items()])
    # 1. idle baseline: does anything oscillate with no load?
    L += ["", "## 1. Idle: does anything cycle with no load?", "",
          "Over the idle baseline from 120 s in: each signal's share of variance in the wobble band and the slow band, and its "
          "strongest period. Idle GPUs' common part: correlation of each idle GPU's corrected temperature with the mean of the "
          "others.", ""]
    m = phase_mask(ph, "idle_base", t, skip=120.0) if "idle_base" in ph else idle_mask
    rows = []
    cand = [("coolant proxy", proxy)] + [(f"GPU {g} socket C", G[g]["sock"]) for g in sorted(G)] + [(f"GPU {g} W", G[g]["w"]) for g in sorted(G)]
    cand += [(f"{k} ({units.get(k, '')})", v) for k, v in sorted(I.items())]
    for name, v in cand:
        x = v[m]
        if np.isfinite(x).sum() < 200 or np.nanstd(x) == 0:
            continue
        s1, p1 = band_share(x, WOBBLE_BAND)
        s2, p2 = band_share(x, SLOW_BAND)
        rows.append([name, f"{np.nanmean(x):.2f}", f"{np.nanstd(prep(x)):.3f}", f"{100 * s1:.0f}% ({p1:.0f} s)", f"{100 * s2:.0f}% ({p2:.0f} s)"])
    L += sc.md_table(["signal", "mean", "SD (detrended)", f"share {WOBBLE_BAND[0]:.0f}-{WOBBLE_BAND[1]:.0f} s", f"share {SLOW_BAND[0]:.0f}-{SLOW_BAND[1]:.0f} s"], rows)
    cc = []
    for i, g in enumerate(idle):
        others = np.nanmean([c for j, c in enumerate(corr) if j != i], 0)
        a, b = prep(corr[i][m]), prep(others[m])
        cc.append(f"{g}: {np.corrcoef(a, b)[0, 1]:+.2f}")
    L += ["", "Idle GPUs against the mean of the other idle GPUs (detrended, idle baseline): " + ", ".join(cc) + ".", ""]
    # 2. runs: drift decomposition and wobble
    L += ["## 2. Each run: the drift, split into the coolant and the GPU's own heating", "",
          "Levels are means over windows of the run (s since its first replay): 0-10 s, 60-120 s, and the last 60 s (late). "
          "Time in % against the late level. Slope: 10 s means of the time against the GPU's own socket temperature from 10 s "
          "on (the warm-up gives the temperature range; after 60 s alone it moves too little against the wobble). Predicted: "
          "slope x the socket temperature's rise, from 0-10 s to 60-120 s and from 60-120 s to late; the later part split into "
          "the coolant (slope x the proxy's rise) and the GPU's own heating (the rest).", ""]
    rows, wob, pair = [], [], {}
    for tag, x in runs:
        mt = x["meta"]
        a = mt["wall_start"]
        T = mt["wall_end"] - a
        tt = t - a
        win = lambda lo, hi: (tt >= lo) & (tt < hi)
        late = win(T - 60, T)
        y = pct(x["us"], np.nanmean(x["us"][late]))
        sock = x.get("socket_c", G[mt["bdf"][5:7]]["sock"])
        lv = lambda v, lo, hi: float(np.nanmean(v[win(lo, hi)]))
        d0, d60 = lv(y, 0, 10), lv(y, 60, 120)
        s0, s60, sL = lv(sock, 0, 10), lv(sock, 60, 120), lv(sock, T - 60, T)
        p0, p60, pL = lv(proxy, 0, 10), lv(proxy, 60, 120), lv(proxy, T - 60, T)
        k10 = np.arange(10, T - 10, 10)
        y10 = np.array([lv(y, u, u + 10) for u in k10])
        c10 = np.array([lv(sock, u, u + 10) for u in k10])
        ok = np.isfinite(y10) & np.isfinite(c10)
        slope = np.polyfit(c10[ok], y10[ok], 1)[0] if ok.sum() > 5 and np.ptp(c10[ok]) > 2.0 else float("nan")
        cool, own = slope * (pL - p60), slope * ((sL - s60) - (pL - p60))
        rows.append([tag, mt["kernel"], f"{T:.0f}", f"{s0:.1f} / {s60:.1f} / {sL:.1f}", f"{p0:.2f} / {p60:.2f} / {pL:.2f}",
                     sc.fmt(slope, "+.3f"), f"{d60 - d0:+.2f} / {sc.fmt(slope * (s60 - s0), '+.2f')}",
                     f"{-d60:+.3f} / {sc.fmt(slope * (sL - s60), '+.3f')}", sc.fmt(cool, "+.3f"), sc.fmt(own, "+.3f")])
        # wobble: the time's line in the band, steady part from 120 s
        st = win(120, T)
        if st.sum() > 200:
            yy = y[st]
            nper = nper_for(st.sum(), 330)
            share, per = band_share(yy, WOBBLE_BAND, nper)
            amp = at_period(yy, yy, per, nper)[0]
            ent = [tag, f"{per:.0f}", f"{amp:.3f}", f"{100 * share:.0f}%"]
            for name, v in (("proxy", proxy), ("PPT limit", x.get("ppt0_limit_mhz")), ("clock XCDs 4-7", np.nanmean(x["clk"][:, 4:], 1) if "clk" in x else None)):
                if v is None or np.isfinite(v[st]).sum() < 200 or np.nanstd(v[st]) == 0:
                    ent.append("-")
                    continue
                _, phs, co = at_period(yy, v[st], per, nper)
                ent.append(f"{co:.2f} ({phs:+.0f})")
            fans = [k for k in I if units.get(k, "").upper().startswith("RPM")]
            best = max(((at_period(yy, I[k][st], per, nper)[2], k) for k in fans if np.nanstd(I[k][st]) > 0), default=None)
            ent.append(f"{best[0]:.2f} ({best[1]})" if best else "-")
            ent.append(f"{coh_threshold(st.sum(), nper):.2f}")
            wob.append(ent)
        if mt.get("round", 0) == 1 or mt.get("rep", 0) == 1:
            pair[mt["bdf"][5:7]] = (st, y, x)
    L += sc.md_table(["run", "kernel", "s", "socket C 0-10 / 60-120 / late", "proxy C 0-10 / 60-120 / late", "slope %/C",
                      "time change 0-10 s to 60-120 s, observed / predicted %", "60-120 s to late, observed / predicted %",
                      "of which coolant %", "of which own heating %"], rows)
    L += ["", "## 3. Each run: the wobble against the coolant, the firmware and the fans", "",
          "Steady part (from 120 s): the time's strongest line in 25-45 s, its amplitude and share of variance; coherence with "
          "the time at that period (phase in degrees) of the coolant proxy, the GPU's PPT clock limit, the clock of XCDs 4-7, "
          "and the most coherent fan. Coherence below the last column is indistinguishable from none.", ""]
    L += sc.md_table(["run", "period s", "amplitude %", "share", "coolant proxy", "PPT limit", "clock XCDs 4-7", "best fan", "95% level"], wob)
    # 4. the pair: is the wobble in step on two GPUs?
    if len(pair) == 2:
        (ga, (sa, ya, xa)), (gb, (sb, yb, xb)) = sorted(pair.items())
        st = sa & sb
        nper = nper_for(st.sum(), 330)
        rows = []
        for name, va, vb in (("time", ya, yb), ("PPT limit", xa.get("ppt0_limit_mhz"), xb.get("ppt0_limit_mhz")),
                             ("clock XCDs 4-7", np.nanmean(xa["clk"][:, 4:], 1), np.nanmean(xb["clk"][:, 4:], 1)),
                             ("socket C", xa.get("socket_c"), xb.get("socket_c"))):
            if va is None or vb is None:
                continue
            c1, p1 = coherence_band(va[st], vb[st], WOBBLE_BAND, nper)
            c2, p2 = coherence_band(va[st], vb[st], SLOW_BAND, nper)
            rows.append([name, f"{c1:.2f} ({p1:+.0f})", f"{c2:.2f} ({p2:+.0f})"])
        L += ["", f"## 4. `gemm_pb` on GPUs {ga} and {gb} at once: in step?", "",
              f"From 120 s in, {st.sum()} s. Coherence between the two GPUs, band mean (phase at the strongest line). 95% level "
              f"for unrelated series: about {coh_threshold(st.sum(), nper):.2f}.", ""]
        L += sc.md_table(["signal", f"{WOBBLE_BAND[0]:.0f}-{WOBBLE_BAND[1]:.0f} s", f"{SLOW_BAND[0]:.0f}-{SLOW_BAND[1]:.0f} s"], rows)
    # 5. the idle tail: how fast does the coolant settle?
    if "idle_tail" in ph:
        a, b = ph["idle_tail"]
        s = (t >= a) & (t < b) & np.isfinite(proxy)
        base = np.nanmean(proxy[phase_mask(ph, "idle_base", t, skip=600.0)]) if "idle_base" in ph else float("nan")
        tau, amp0, inf = _fit_exp(t[s] - a, proxy[s])
        L += ["", "## 5. After the last load: the coolant proxy settling", "",
              f"Proxy at the start of the idle tail {proxy[s][:30].mean():.2f} C, at its end {proxy[s][-60:].mean():.2f} C, idle "
              f"baseline (its last part) {base:.2f} C. Exponential fit: time constant {tau:.0f} s, step {amp0:+.2f} C, level "
              f"{inf:.2f} C.", ""]
    # 6. is the cycle restarted by the load? its phase against the start of timing, over every run with a wobble
    L += ["", "## 6. Is the cycle restarted when the load starts?", "",
          "Each run's wobble fitted as a sinusoid (1 s means from 40 s to 400 s, or to 290 s for 300 s runs, band-passed to "
          "20-50 s): its period, amplitude, and the time of its first peak after the start of timing. If the load started the "
          "cycle, that time would be the same in every run. Rayleigh test of the phases (p small: they cluster).", ""]
    srcs = [(out, os.path.basename(p)[:-5]) for p in sorted(glob.glob(os.path.join(out, "gemm_*.json")))]
    for d, pat in (("repeat", "gemm_pb_p0_r*"), ("long900", "gemm_pb_r*"), ("long", "gemm_pb_r*"), ("long", "gemm_lp_r*")):
        srcs += [(os.path.join(sc.RESULTS, d), os.path.basename(p)[:-5]) for p in sorted(glob.glob(os.path.join(sc.RESULTS, d, pat + ".json")))]
    rows, phs = [], []
    for d, tag in srcs:
        if not os.path.exists(os.path.join(d, tag + "_replays.npz")):
            continue
        T = sc.duration(sc.load_replays(d, tag)[1])
        P, A, fp = cycle_fit(d, tag, b=min(400.0, T - 10))
        phs.append(2 * np.pi * fp / P)
        rows.append([f"{os.path.relpath(d, sc.RESULTS)}/{tag}", f"{P:.2f}", f"{A:.3f}", f"{fp:.1f}", f"{360 * fp / P:.0f}"])
    L += sc.md_table(["run", "period s", "amplitude %", "first peak, s after the start", "phase (deg)"], rows)
    if phs:
        R = abs(np.mean(np.exp(1j * np.array(phs))))
        n = len(phs)
        p_ray = float(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * R) ** 2)) - (1 + 2 * n)))
        per = [float(r[1]) for r in rows]
        L += ["", f"{n} runs: periods {min(per):.2f} to {max(per):.2f} s (median {np.median(per):.2f}); phases' mean resultant "
              f"length {R:.2f}, Rayleigh p = {p_ray:.2f}.", ""]
    # host sensors: change with load
    if I:
        L += ["## 6. Host sensors: idle against loaded", "", "Mean over the idle baseline (from 120 s in) and over each loaded phase.", ""]
        loaded = [k for k in ph if k not in IDLE_PHASES]
        rows = []
        for k, v in sorted(I.items()):
            r = [f"{k} ({units.get(k, '')})", f"{np.nanmean(v[m]):.1f}"]
            r += [f"{np.nanmean(v[phase_mask(ph, n, t)]):.1f}" for n in loaded]
            rows.append(r)
        L += sc.md_table(["sensor", "idle"] + loaded, rows)
    _figures(out, t, ph, G, I, units, runs, proxy, idle)
    L += ["", "Figures: `timeline.png` (the whole run), `spectra.png` (idle and loaded spectra), `pair.png` (the two GPUs' "
          "wobble).", ""]
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    print(txt)


def _utc(w):
    import datetime
    return datetime.datetime.fromtimestamp(w, datetime.timezone.utc).strftime("%H:%M:%S")


def _at(v, t, w, half=15):
    s = np.abs(t - w) <= half
    return float(np.nanmean(v[s])) if s.any() else float("nan")


def _fit_exp(x, y):
    from scipy.optimize import curve_fit
    try:
        p, _ = curve_fit(lambda u, A, tau, c: A * np.exp(-u / tau) + c, x, y, p0=(y[0] - y[-1], 300.0, y[-1]), maxfev=20000)
        return float(p[1]), float(p[0]), float(p[2])
    except Exception:
        return float("nan"), float("nan"), float("nan")


def _figures(out, t, ph, G, I, units, runs, proxy, idle):
    plt = _plt()
    tm = (t - t[0]) / 60
    fig, axs = plt.subplots(4, 1, figsize=(16, 13), sharex=True)
    for tag, x in runs:
        a = x["meta"]["wall_start"]
        T = x["meta"]["wall_end"] - a
        late = (t >= a + T - 60) & (t < a + T)
        y = pct(x["us"], np.nanmean(x["us"][late]))
        k10 = np.convolve(fill(y), np.ones(10) / 10, "same")
        k10[~np.isfinite(y)] = np.nan
        axs[0].plot(tm, k10, lw=0.8, label=f"{tag} (10 s)")
    axs[0].set(ylabel="time, % of late level", title="kernel time per dispatch")
    axs[0].legend(fontsize=7, ncol=3)
    for g in sorted(G):
        axs[1].plot(tm, G[g]["sock"], lw=0.7, label=f"GPU {g}" + ("" if g in idle else " (under test)"))
    axs[1].set(ylabel="socket C", title="every GPU's socket temperature")
    axs[1].legend(fontsize=7, ncol=4)
    axs[2].plot(tm, proxy, "k", lw=1.0, label="coolant proxy")
    for k in ("UBB Inlet Temp", "Inlet Temp", "UBB HBM Temp", "UBB GPU Temp"):
        if k in I:
            ax2 = axs[2]
            ax2.plot(tm, I[k], lw=0.7, label=k)
    axs[2].set(ylabel="C", title="coolant proxy and host temperatures")
    axs[2].legend(fontsize=7, ncol=3)
    fans = [k for k in I if units.get(k, "").upper().startswith("RPM")]
    for k in fans:
        axs[3].plot(tm, I[k], lw=0.7, label=k)
    if not fans:
        for g in sorted(G):
            axs[3].plot(tm, G[g]["w"], lw=0.6, label=f"GPU {g} W")
        axs[3].set(title="socket power (no fan data)", ylabel="W")
    else:
        axs[3].set(title="fans", ylabel="RPM")
    axs[3].legend(fontsize=7, ncol=4)
    axs[3].set_xlabel("minutes since the start of the chain")
    for ax in axs:
        for k, (a, b) in ph.items():
            ax.axvspan((a - t[0]) / 60, (b - t[0]) / 60, color="0.92" if k in IDLE_PHASES else "#fff3e0", zorder=0)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "timeline.png"), dpi=90, bbox_inches="tight")
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.5))
    m = (t >= ph["idle_base"][0] + 120) & (t < ph["idle_base"][1]) if "idle_base" in ph else np.isfinite(proxy)
    for name, v in [("coolant proxy", proxy)] + [(k, I[k]) for k in fans] + [(k, I[k]) for k in ("UBB Inlet Temp",) if k in I]:
        x = v[m]
        if np.isfinite(x).sum() < 200 or np.nanstd(x) == 0:
            continue
        f, P = signal.welch(prep(x), fs=1.0, nperseg=nper_for(len(x)))
        axs[0].loglog(1 / f[1:], P[1:] / P[1:].sum(), lw=0.8, label=name)
    axs[0].set(title="idle baseline: spectra (share of variance per bin)", xlabel="period (s)")
    for tag, x in runs:
        a = x["meta"]["wall_start"]
        T = x["meta"]["wall_end"] - a
        s = (t >= a + 120) & (t < a + T)
        if s.sum() < 200:
            continue
        f, P = signal.welch(prep(pct(x["us"][s])), fs=1.0, nperseg=nper_for(s.sum()))
        axs[1].loglog(1 / f[1:], P[1:] / P[1:].sum(), lw=0.8, label=tag)
    axs[1].set(title="loaded runs from 120 s: spectra of the time", xlabel="period (s)")
    for ax in axs:
        ax.axvline(33, color="k", ls=":", lw=0.8)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "spectra.png"), dpi=90, bbox_inches="tight")
    plt.close(fig)
    pr = [(tag, x) for tag, x in runs if x["meta"].get("round", 0) == 1]
    if len(pr) == 2:
        fig, ax = plt.subplots(figsize=(15, 4))
        b, a_ = signal.butter(2, [1 / 45, 1 / 25], btype="band", fs=1.0)
        for tag, x in pr:
            a = x["meta"]["wall_start"]
            s = (t >= a + 300) & (t < a + 600)
            ax.plot(t[s] - a, signal.filtfilt(b, a_, prep(pct(x["us"][s]))), lw=1.0, label=f"{tag} ({x['meta']['bdf'][5:7]})")
        ax.set(title="gemm_pb on two GPUs at once: time per dispatch band-passed to 25-45 s", xlabel="s since the start", ylabel="%")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "pair.png"), dpi=90, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--existing", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.existing:
        existing(a.out)
    if a.analyse:
        analyse(a.out)


if __name__ == "__main__":
    main()
