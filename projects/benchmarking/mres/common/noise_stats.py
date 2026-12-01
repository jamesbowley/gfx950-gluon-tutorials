"""The statistics of the measurement-noise study, shared by existing_results.py and the quick scripts.

Series conventions: t is each replay's end time (s since the first replay's start), y its time per dispatch
(us or %); a replay belongs to the block its end falls in. A "W s mean" is the mean of the replays ending
in a W s window.

Methods and sources:
- block means, the blocking curve: Flyvbjerg and Petersen 1989; Law, Simulation Modeling and Analysis, ch. 9;
- overlapping Allan deviation: NIST SP 1065 (Riley 2008), eq. 11;
- separation SD (the structure function of W s means): the Allan deviation's two-sample variance with the
  two windows a lag L apart instead of adjacent; at L = W it is the Allan deviation at tau = W;
- level shifts: two adjacent 60 s means compared every second (as mre/stop_shifts.py);
- the nested analysis of variance: Searle, Casella and McCulloch 1992, ch. 3; Montgomery, ch. 14;
- Welch's (1947) interval for a difference of means.
"""

import numpy as np


# ---------------------------------------------------------------------------------------
# block means and correlation
# ---------------------------------------------------------------------------------------
def block_means(t, y, w, a, b):
    """Means of y over whole blocks [a + i w, a + (i + 1) w) inside [a, b); (means, mean replays per block)."""
    n = int(np.floor((b - a) / w + 1e-9))
    if n < 1:
        return np.array([]), 0.0
    k = np.floor((t - a) / w).astype(np.int64)
    s = (t >= a) & (k < n)
    cnt = np.bincount(k[s], minlength=n)[:n]
    sm = np.bincount(k[s], weights=y[s], minlength=n)[:n]
    ok = cnt > 0
    return sm[ok] / cnt[ok], float(cnt[ok].mean()) if ok.any() else 0.0


def bins_on(t, y, edges):
    """Means of y over [edges[i], edges[i + 1]); NaN where empty."""
    n = len(edges) - 1
    i = np.searchsorted(edges, t, side="right") - 1
    ok = (i >= 0) & (i < n) & np.isfinite(y)
    c = np.bincount(i[ok], minlength=n)
    s = np.bincount(i[ok], weights=y[ok], minlength=n)
    with np.errstate(all="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def sd_ci(sd, m):
    """95% interval of an SD estimated with m - 1 degrees of freedom (chi-square)."""
    from scipy import stats
    df = max(1, m - 1)
    return sd * np.sqrt(df / stats.chi2.ppf(0.975, df)), sd * np.sqrt(df / stats.chi2.ppf(0.025, df))


def sd_ci_df(sd, df):
    from scipy import stats
    df = max(1, df)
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


def detrend(v):
    x = np.arange(len(v))
    return v - np.polyval(np.polyfit(x, v, 1), x)


def top_cycle(v, min_period=4.0):
    """Strongest sinusoid in a detrended series of 1 s means, periods min_period to half the length:
    (period s, share of the variance it explains)."""
    d = detrend(v)
    n = len(d)
    t = np.arange(n)
    best = (float("nan"), 0.0)
    var = float((d * d).sum())
    if var == 0 or n < 2 * min_period:
        return best
    for p in np.geomspace(min_period, n / 2, 400):
        X = np.column_stack([np.cos(2 * np.pi * t / p), np.sin(2 * np.pi * t / p)])
        c, *_ = np.linalg.lstsq(X, d, rcond=None)
        share = float(((X @ c) ** 2).sum() / var)
        if share > best[1]:
            best = (float(p), share)
    return best


def blocking(t, y, a, b, widths):
    """SD of block means against block length over [a, b): list of dict(w, m, n, sd, iid, lo, hi)."""
    s = (t >= a) & (t < b)
    sig = float(y[s].std(ddof=1))
    res = []
    for w in widths:
        v, n = block_means(t, y, w, a, b)
        if len(v) < 4 or n < 1:
            continue
        sd = float(v.std(ddof=1))
        lo, hi = sd_ci(sd, len(v))
        res.append(dict(w=float(w), m=len(v), n=n, sd=sd, iid=sig / np.sqrt(n), lo=lo, hi=hi))
    return sig, res


# ---------------------------------------------------------------------------------------
# Allan deviation and the separation SD
# ---------------------------------------------------------------------------------------
def oadev(x, m):
    """Overlapping Allan deviation of base averages x at m times the base length."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    avg = (c[m:] - c[:-m]) / m
    d = avg[m:] - avg[:-m]
    return float(np.sqrt(0.5 * np.mean(d * d))) if len(d) else float("nan")


def adev_curve(t, y, a, b, tau0=0.05, points=40):
    """(tau s, Allan deviation) of y over [a, b) from base blocks of tau0 s, tau up to a quarter of the span."""
    v, _ = block_means(t, y, tau0, a, b)
    N = len(v)
    if N < 16:
        return np.array([]), np.array([])
    ms = np.unique(np.geomspace(1, N // 4, points).astype(int))
    return ms * tau0, np.array([oadev(v, m) for m in ms])


def moving_means(v1, W):
    """Means of W consecutive 1 s means, starting at every second: length len(v1) - W + 1."""
    c = np.concatenate([[0.0], np.cumsum(v1)])
    return (c[W:] - c[:-W]) / W


def separation_sd(v1, W, lags):
    """sqrt(0.5 mean((m(t + L) - m(t))^2)) of the W s means m of a NaN-free series of 1 s means, for each lag
    L >= W (s): how far apart two W s measurements of the same thing are, L s apart. At L = W it is the Allan
    deviation at tau = W; flat in L without drift; rising where something drifts. Returns (lags, sd, pairs)."""
    m = moving_means(np.asarray(v1, float), int(W))
    out_l, out_s, out_n = [], [], []
    for L in lags:
        L = int(L)
        if L < W or L >= len(m):
            continue
        d = m[L:] - m[:-L]
        out_l.append(L)
        out_s.append(float(np.sqrt(0.5 * np.mean(d * d))))
        out_n.append(len(d))
    return np.array(out_l), np.array(out_s), np.array(out_n)


def cross_separation_sd(v1a, v1b, W):
    """The same statistic between two series (two runs): every W s mean of one against every one of the other."""
    ma = moving_means(np.asarray(v1a, float), int(W))[::max(1, int(W) // 3)]
    mb = moving_means(np.asarray(v1b, float), int(W))[::max(1, int(W) // 3)]
    d = ma[:, None] - mb[None, :]
    return float(np.sqrt(0.5 * np.mean(d * d)))


# ---------------------------------------------------------------------------------------
# what a run reports if it stops at t
# ---------------------------------------------------------------------------------------
def stop_at_t(t, y, grid, rule, W=None, d=None):
    """The value a run would report if it stopped at each time in grid (s):
    rule "cumulative": the mean of every replay so far; "last": the mean of the last W s;
    "discard": the mean from d s to the stop. NaN where the window holds no replay."""
    c = np.concatenate([[0.0], np.cumsum(y)])
    hi = np.searchsorted(t, grid, side="right")
    if rule == "cumulative":
        lo = np.zeros_like(hi)
    elif rule == "last":
        lo = np.searchsorted(t, np.asarray(grid) - W, side="right")
    elif rule == "discard":
        lo = np.full_like(hi, np.searchsorted(t, d, side="right"))
    else:
        raise ValueError(rule)
    n = hi - lo
    with np.errstate(all="ignore"):
        return np.where(n > 0, (c[hi] - c[lo]) / np.maximum(n, 1), np.nan)


def window_mean(t, y, a, b):
    s = (t > a) & (t <= b)
    return float(y[s].mean()) if s.any() else float("nan")


# ---------------------------------------------------------------------------------------
# when is the warm-up over? (each detector run on a series as if it were the measurement:
# y in us, never against a level the measurement couldn't know)
# ---------------------------------------------------------------------------------------
PPT_BOUND = 0.5   # power-bound when at the power limit at least this fraction of ticks over [2, 10] s
PPT_FROM, PPT_TO = 2.0, 10.0


def detect_fixed(t, y, limit, d, T):
    """Discard d s, then the mean over the next T s."""
    if d + T > limit:
        return None
    return window_mean(t, y, d, d + T), d + T


def detect_window(t, y, limit, W, x=0.25):
    """Every second from 2 W on: stop when the mean of the last W s is within x% of the W s before; report it."""
    g = np.arange(2 * W, limit + 1e-9, 1.0)
    if not len(g):
        return None
    m1 = stop_at_t(t, y, g, "last", W=W)
    m0 = stop_at_t(t, y, g - W, "last", W=W)
    ok = np.abs(m1 / m0 - 1) * 100 < x
    i = int(np.argmax(ok)) if ok.any() else len(g) - 1
    return float(m1[i]), float(g[i])


def detect_window_ppt(t, y, limit, ppt1, x=0.25, W_short=10.0, W_long=33.0):
    """detect_window with W = W_long if the firmware shows the kernel at the power limit, else W_short."""
    W = W_long if is_power_bound(ppt1) else W_short
    return detect_window(t, y, limit, W, x)


def is_power_bound(ppt1):
    if ppt1 is None:
        return False
    v = ppt1[int(PPT_FROM):int(PPT_TO)]
    return bool(np.nanmean(v) >= PPT_BOUND) if np.isfinite(v).any() else False


def detect_slope(t, y, limit, x, W):
    """Every second from W s on, a line through the last W s of replays; stop when its rise over W s is
    under x% of their mean; report that mean."""
    D = min(t[-1], limit)
    if D < W:
        return None
    z = lambda v: np.concatenate([[0.0], np.cumsum(v)])
    c1, ct, ctt, cty = z(y), z(t), z(t * t), z(t * y)
    Ts = np.arange(W, D + 1e-9, 1.0)
    a = np.searchsorted(t, Ts - W)
    b = np.searchsorted(t, Ts, side="right")
    n = (b - a).astype(np.float64)
    st, sy = ct[b] - ct[a], c1[b] - c1[a]
    with np.errstate(all="ignore"):
        sl = (n * (cty[b] - cty[a]) - st * sy) / (n * (ctt[b] - ctt[a]) - st * st)
        m = sy / n
        ok = (n >= 10) & (np.abs(sl * W) / np.abs(m) * 100 < x)
    i = int(np.argmax(ok)) if ok.any() else len(Ts) - 1
    return float(m[i]), float(Ts[i])


DETECTORS = [
    ("fixed 0.5 s + 2 s", dict(kind="fixed", d=0.5, T=2.0)),
    ("fixed 10 s + 30 s", dict(kind="fixed", d=10.0, T=30.0)),
    ("fixed 60 s + 33 s", dict(kind="fixed", d=60.0, T=33.0)),
    ("windows of 10 s agree within 0.25%", dict(kind="window", W=10.0)),
    ("windows of 33 s agree within 0.25%", dict(kind="window", W=33.0)),
    ("windows of 10 s, or 33 s at the power limit", dict(kind="window_ppt")),
    ("slope under 0.25% over 30 s", dict(kind="slope", x=0.25, W=30.0)),
    ("slope under 0.25% over 60 s", dict(kind="slope", x=0.25, W=60.0)),
]


def run_detector(spec, t, y, limit, ppt1=None):
    """(estimate, stop s) or None if the series is too short."""
    k = spec["kind"]
    if k == "fixed":
        return detect_fixed(t, y, limit, spec["d"], spec["T"])
    if k == "window":
        return detect_window(t, y, limit, spec["W"])
    if k == "window_ppt":
        return detect_window_ppt(t, y, limit, ppt1)
    if k == "slope":
        return detect_slope(t, y, limit, spec["x"], spec["W"])
    raise ValueError(k)


def discard_needed(runs, tol, win=33.0, grid=10.0, late_s=60.0):
    """Smallest discard (a multiple of grid) after which every win s window, up to the late window, is within
    tol % of its run's late level in every run (Welch's warm-up procedure with an envelope); NaN if none."""
    worst = {}
    for x in runs:
        end = x["T"] - late_s
        for st in np.arange(0, end - win + 1e-9, grid):
            v = window_mean(x["t"], x["pct"], st, st + win)
            if np.isfinite(v):
                worst.setdefault(round(st, 6), []).append(abs(v))
    starts = sorted(worst)
    for i, st in enumerate(starts):
        if all(max(worst[s]) <= tol for s in starts[i:]):
            return float(st)
    return float("nan")


# ---------------------------------------------------------------------------------------
# decomposition of a run's 1 s means
# ---------------------------------------------------------------------------------------
def warmup_fit(rows):
    """A exp(-t / tau) fitted to the mean of several runs' 1 s series (% vs their own late level)."""
    from scipy.optimize import curve_fit
    n = int(max(len(v) for v in rows))
    M = np.full((len(rows), n), np.nan)
    for i, v in enumerate(rows):
        M[i, :len(v)] = v
    with np.errstate(all="ignore"):
        mean = np.nanmean(M, axis=0)
    tt = np.arange(n) + 0.5
    ok = np.isfinite(mean)
    f = lambda t, A, tau: A * np.exp(-t / tau)
    try:
        (A, tau), _ = curve_fit(f, tt[ok], mean[ok], p0=(np.nanmean(mean[:10]), 60.0), bounds=([-5, 1], [5, 300]))
    except (RuntimeError, ValueError):
        A, tau = 0.0, 60.0
    return float(A), float(tau)


def decompose(v1, warm):
    """Split 1 s means (minus the fitted warm-up) into fast (< 5 s), wobble (5 to 99 s) and slow (> 99 s)."""
    r = v1 - warm
    slow = mavg(r, 99)
    mid = mavg(r, 5)
    return dict(fast=r - mid, wobble=mid - slow, slow=slow)


# ---------------------------------------------------------------------------------------
# level shifts (as mre/stop_shifts.detect)
# ---------------------------------------------------------------------------------------
SHIFT_HALF_S = 60
SHIFT_MIN_PCT = 0.2
SHIFT_MIN_Z = 4.0


def robust_sd(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) > 2 else float("nan")


def detect_shifts(q):
    """Steps in a NaN-free series of 1 s means (q[i]: second i): local peaks of the difference of the next and
    previous 60 s means, at least 0.2% and 4 SE. Returns (list of dict(t, size %), SE %)."""
    h = SHIFT_HALF_S
    n = len(q)
    if n < 3 * h:
        return [], float("nan")
    q10 = np.nanmean(q[:n // 10 * 10].reshape(-1, 10), axis=1)
    sd10 = robust_sd(np.diff(q10)) / np.sqrt(2)
    c = np.concatenate([[0.0], np.cumsum(q)])
    t = np.arange(h, n - h + 1)
    after, before = (c[t + h] - c[t]) / h, (c[t] - c[t - h]) / h
    D = 100 * (after / before - 1)
    se = 100 * sd10 / np.sqrt(3) / np.nanmean(q)
    ok = (np.abs(D) >= SHIFT_MIN_PCT) & (np.abs(D) >= SHIFT_MIN_Z * se)
    shifts, cand = [], np.where(ok)[0]
    taken = np.zeros(len(D), bool)
    for i in cand[np.argsort(-np.abs(D[cand]))]:
        if taken[max(0, i - h):i + h + 1].any():
            continue
        taken[i] = True
        shifts.append(dict(t=int(t[i]), size=float(D[i])))
    shifts.sort(key=lambda s: s["t"])
    return shifts, float(se)


# ---------------------------------------------------------------------------------------
# nested analysis of variance (as mre/stop_nested.components)
# ---------------------------------------------------------------------------------------
def nested_anova(Y):
    """Y[P, R, B] (%): dict(block, allocation, process) of dict(sd, lo, hi, p) with exact 95% intervals."""
    from scipy import stats
    P, R, B = Y.shape
    ring = Y.mean(axis=2)
    proc = ring.mean(axis=1)
    grand = proc.mean()
    dfE, dfR, dfP = P * R * (B - 1), P * (R - 1), P - 1
    MSE = float(((Y - ring[:, :, None]) ** 2).sum() / dfE)
    MSR = float(B * ((ring - proc[:, None]) ** 2).sum() / dfR)
    MSP = float(R * B * ((proc - grand) ** 2).sum() / dfP)
    sE = np.sqrt(MSE)
    lo, hi = sd_ci_df(sE, dfE)
    out = dict(block=dict(sd=float(sE), lo=float(lo), hi=float(hi), p=float("nan")))

    def level(MS_hi, MS_lo, d1, d2, c):
        F = MS_hi / MS_lo
        lo_, hi_ = F / stats.f.ppf(0.975, d1, d2) - 1, F / stats.f.ppf(0.025, d1, d2) - 1
        sd = lambda ph: float(np.sqrt(max(0.0, ph) * MS_lo / c))
        return dict(sd=sd(F - 1), lo=sd(lo_), hi=sd(hi_), p=float(stats.f.sf(F, d1, d2)))

    out["allocation"] = level(MSR, MSE, dfR, dfE, B)
    out["process"] = level(MSP, MSR, dfP, dfR, R * B)
    return out


def welch(xb, xa, conf=0.95):
    """Welch's interval for mean(xb) - mean(xa)."""
    from scipy import stats
    na, nb = len(xa), len(xb)
    va, vb = np.var(xa, ddof=1) / na, np.var(xb, ddof=1) / nb
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1)) if se > 0 else na + nb - 2
    h = stats.t.ppf(0.5 + conf / 2, df) * se
    d = float(np.mean(xb) - np.mean(xa))
    return d - h, d + h


def pooled_sd(groups):
    """SD about each group's own mean, pooled: (sd, degrees of freedom)."""
    ss, df = 0.0, 0
    for g in groups:
        g = np.asarray(g, float)
        if len(g) > 1:
            ss += ((g - g.mean()) ** 2).sum()
            df += len(g) - 1
    return (float(np.sqrt(ss / df)), df) if df else (float("nan"), 0)
