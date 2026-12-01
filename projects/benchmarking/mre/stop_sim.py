"""Phase 3 of the stopping-time study (CPU only): the recorded replays of phases 1 and 2 through
stopping rules, as if each rule had been the measurement.

Starts (each a series of per-replay times and the value a measurement should have found):
  cold     every long run (stop_long) from its start; truth: its steady state (last 60 s)
  hot      long runs from HOT_STARTS s into the run (GPU at its long-run state), and the gap-0
           re-entries of stop_cooldown (queued straight behind the heating); truth: the long run's
           steady state, or the second half of the re-entry
  reentry  stop_cooldown re-entries after a gap > 0; truth: the second half of the re-entry
A long run's last 60 s are its truth, so no rule may use them (the start's limit).
Rules:
  fixed T, warm W   discard the first W s, then the mean over the next T s; cost W + T
  drift x% / b s    blocks of b s; stop at the first block whose mean is within x% of the previous
                    one (at most MAX_S); the estimate is that block's mean; cost: its end
  nvbench stdrel    NVBench's default criterion (nvbench/detail/stdrel_criterion.cxx), one sample per
                    4 ms replay, the first replay a warm-up: at least 10 samples and 0.5 s, then stop
                    when the samples' relative SD < 0.5%, or when the last 512 noise estimates vary by
                    < 5% (checked every 16 samples once there are more than 64); 15 s timeout, or none
                    (up to the start's limit). Estimate: the mean of the samples
  nvbench entropy   NVBench's entropy criterion (entropy_criterion.cxx): entropy of the sample values
                    (not binned), a line through its last 299 values; stop when the line's angle is
                    <= 0.048 degrees and r2 >= 0.36 (checked every 2 samples); 15 s timeout
  slope x% / W s    a steady-state detector: every second from W s on, the line through the last W s
                    of replays; steady when its rise over W s is under x% of the mean; the estimate
                    is the mean over those W s (not declared: the limit)
  temp plateau      a steady-state detector: steady when the socket temperature rose by less than
                    0.3 C over the last 30 s (from 30 s on); the estimate is the mean over those 30 s
No throttle guard and no cold mode (flush and idle before every sample): see the report.
A rule that needs more than a series holds is not applied to it.
Two-stage rules rank configs, so they are only in stop_tune.

    python3 stop_sim.py      # -> results/stop/sim/summary.md, rules.png, choices.json
"""

import argparse
import glob
import json
import math
import os
from collections import Counter

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "sim")
LONG = os.path.join(sc.RESULTS, "long")
COOL = os.path.join(sc.RESULTS, "cooldown")
HOT_STARTS = [120.0, 180.0]
FIXED_T = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0]
WARM = [0.0, 0.1, 1.0, 10.0]
DRIFT_X = [0.1, 0.25, 0.5, 1.0]
DRIFT_B = [0.1, 0.25, 1.0]
SLOPE_X = [0.1, 0.25, 0.5]
SLOPE_W = [10.0, 30.0, 60.0]
TEMP_RISE_C = 0.3
TEMP_W = 30.0
MAX_S = 60.0
NV_TIMEOUT_S = 15.0
TOLS = [0.1, 0.25, 0.5, 1.0, 2.0]
DATASETS = ["cold", "hot", "reentry"]


def rules():
    out = []
    for W in WARM:
        for T in FIXED_T:
            name = f"fixed {T:g} s" if W == 0 else f"warm {W:g} s + {T:g} s"
            out.append(dict(name=name, kind="fixed", W=W, T=T, family="fixed" if W == 0 else f"warm {W:g} s"))
    for x in DRIFT_X:
        for b in DRIFT_B:
            out.append(dict(name=f"drift {x:g}% / {b:g} s" if b != 0.25 else f"drift {x:g}%", kind="drift", x=x, b=b,
                            family="drift"))
    out += [dict(name="nvbench stdrel", kind="stdrel", timeout=NV_TIMEOUT_S, family="nvbench"),
            dict(name="nvbench stdrel, no timeout", kind="stdrel", timeout=None, family="nvbench"),
            dict(name="nvbench entropy", kind="entropy", timeout=NV_TIMEOUT_S, family="nvbench")]
    for x in SLOPE_X:
        for W in SLOPE_W:
            out.append(dict(name=f"slope {x:g}% / {W:g} s", kind="slope", x=x, W=W, family="detector"))
    out.append(dict(name="temp plateau", kind="temp", family="detector"))
    return out


def sub_series(r, t_from):
    t0 = r["start_s"][0]
    s = r["start_s"] - t0 >= t_from
    return {k: v[s] for k, v in r.items()}


def _stdrel(r, timeout, limit):
    span = r["span_us"][1:] * 1e-6  # the first replay is nvbench's warm-up run
    us = r["us"][1:]
    t = np.cumsum(span) + r["span_us"][0] * 1e-6
    cap = len(span) if timeout is None else int(np.searchsorted(t, timeout)) + 1
    if limit is not None:
        cap = min(cap, int(np.searchsorted(t, limit)) + 1)
    cap = min(cap, len(span))
    n = np.arange(1, cap + 1, dtype=np.float64)
    s1 = np.cumsum(span[:cap])
    s2 = np.cumsum(span[:cap] ** 2)
    with np.errstate(all="ignore"):
        var = (s2 - s1 * s1 / n) / (n - 1)
        noise = np.sqrt(np.maximum(var, 0)) / (s1 / n)
    noise[n < 5] = np.nan  # nvbench: no noise estimate before 5 samples
    ok = (n >= 10) & (s1 > 0.5)
    hit = np.nonzero(ok & (noise < 0.005))[0]
    first = hit[0] if len(hit) else cap
    # noise stabilised above the target: the last <= 512 estimates vary by < 5%, every 16 samples
    est_idx = np.nonzero(np.isfinite(noise))[0]
    for i in range(15, min(first, cap), 16):
        if not ok[i]:
            continue
        k = np.searchsorted(est_idx, i, side="right")
        if k <= 64:
            continue
        w = noise[est_idx[max(0, k - 512):k]]
        if w.var(ddof=1) < (w.mean() * 0.05) ** 2:
            first = i
            break
    i = min(first, cap - 1)
    return float(us[:i + 1].mean()), float(t[i])


def _entropy(r, timeout, limit):
    span = r["span_us"][1:]
    us = r["us"][1:]
    t = np.cumsum(span) * 1e-6 + r["span_us"][0] * 1e-6
    cnt, slog, ent = Counter(), 0.0, []
    tan_max = math.tan(math.radians(0.048))
    xs = None
    for i, v in enumerate(span):
        old = cnt[v]
        cnt[v] = old + 1
        slog += (old + 1) * math.log2(1 + 1 / old) + math.log2(old) if old else 0.0
        nn = i + 1
        ent.append(max(0.0, math.log2(nn) - slog / nn))
        if nn >= 10 and nn % 2 == 0:
            w = np.asarray(ent[-299:])
            if xs is None or len(xs) != len(w):
                xs = np.arange(len(w), dtype=np.float64)
            xm, wm = xs.mean(), w.mean()
            sxx = ((xs - xm) ** 2).sum()
            sl = ((xs - xm) * (w - wm)).sum() / sxx
            ssr = ((w - wm) ** 2).sum()
            r2 = 1 - ((w - (wm + sl * (xs - xm))) ** 2).sum() / ssr if ssr > 0 else float("nan")
            if sl <= tan_max and np.isfinite(r2) and r2 >= 0.36:
                return float(us[:nn].mean()), float(t[i])
        if (timeout is not None and t[i] >= timeout) or (limit is not None and t[i] >= limit):
            return float(us[:nn].mean()), float(t[i])
    return float(us.mean()), float(t[-1])


def _slope(r, x, W, limit):
    t0 = r["start_s"][0]
    te = r["end_s"] - t0
    D = min(te[-1], limit) if limit is not None else te[-1]
    if D < W:
        return None
    y = r["us"]
    z = lambda v: np.concatenate([[0.0], np.cumsum(v)])
    c1, ct, ctt, cty = z(y), z(te), z(te * te), z(te * y)
    Ts = np.arange(W, D + 1e-9, 1.0)
    a = np.searchsorted(te, Ts - W)
    b = np.searchsorted(te, Ts, side="right")
    n = (b - a).astype(np.float64)
    st, sy = ct[b] - ct[a], c1[b] - c1[a]
    with np.errstate(all="ignore"):
        sl = (n * (cty[b] - cty[a]) - st * sy) / (n * (ctt[b] - ctt[a]) - st * st)
        m = sy / n
        ok = (n >= 10) & (np.abs(sl * W) / m * 100 < x)
    if ok.any():
        i = int(np.argmax(ok))
        return float(m[i]), float(Ts[i])
    i = len(Ts) - 1
    return float(m[i]), float(Ts[i])


def _temp(r, pm, limit):
    if pm is None:
        return None
    t0 = r["start_s"][0]
    te = r["end_s"] - t0
    D = min(te[-1], limit) if limit is not None else te[-1]
    if D < TEMP_W:
        return None
    tp = pm["t_s"] - t0
    s = (tp >= 0) & (tp <= D)
    xc, c = sc.binned(tp[s], pm["socket_c"][s], 1.0)
    for T in np.arange(TEMP_W, D + 1e-9, 1.0):
        now = np.interp(T, xc, c)
        then = np.interp(T - TEMP_W, xc, c)
        if now - then < TEMP_RISE_C:
            return sc.mean_between(r, T - TEMP_W, T), float(T)
    return sc.mean_between(r, D - TEMP_W, D), float(D)


def apply(rule, r, pm=None, limit=None):
    """(estimate, cost s) of a rule on a series, or None if the series is too short.
    pm: the run's sampler arrays (temperature rule); limit: s of the series a rule may use."""
    t0 = r["start_s"][0]
    ts, te = r["start_s"] - t0, r["end_s"] - t0
    D = te[-1]
    kind = rule["kind"]
    if kind == "fixed":
        W, T = rule["W"], rule["T"]
        if W + T > D:
            return None
        s = (ts >= W) & (te <= W + T)
        if not s.any():  # the window is shorter than a replay: the first replay after W
            s = np.zeros(len(ts), bool)
            s[np.argmax(ts >= W)] = True
        return float(r["us"][s].mean()), max(W + T, float(te[s][-1]))
    if kind == "stdrel":
        return _stdrel(r, rule["timeout"], limit)
    if kind == "entropy":
        return _entropy(r, rule["timeout"], limit)
    if kind == "slope":
        return _slope(r, rule["x"], rule["W"], limit)
    if kind == "temp":
        return _temp(r, pm, limit)
    b = rule["b"]
    blk = np.floor(te / b).astype(int)
    nb = min(int(MAX_S / b), int(D / b))
    if nb < 2:
        return None
    cnt = np.bincount(blk, minlength=nb + 1)[:nb]
    sm = np.bincount(blk, weights=r["us"], minlength=nb + 1)[:nb]
    m = sm / np.maximum(cnt, 1)
    for j in range(1, nb):
        if cnt[j] and cnt[j - 1] and abs(m[j] / m[j - 1] - 1) * 100 < rule["x"]:
            return float(m[j]), (j + 1) * b
    return float(m[nb - 1]), nb * b


def starts():
    """[dict(ds, kernel, label, r, truth, pm, limit, settle_05, settle_025)]"""
    out = []
    for p in sorted(glob.glob(os.path.join(LONG, "*_r*.json"))):
        tag = os.path.basename(p)[:-5]
        m, r = sc.load_replays(LONG, tag)
        truth = sc.steady(r)
        if not np.isfinite(truth):
            continue
        pm = sc.load_pm(os.path.join(LONG, tag + "_pm.npz"))
        T = sc.duration(r)
        out.append(dict(ds="cold", kernel=m["kernel"], label=tag, r=r, truth=truth, pm=pm, limit=T - sc.STEADY_S,
                        settle_05=sc.settling_time(r, truth, 0.5), settle_025=sc.settling_time(r, truth, 0.25)))
        for h in HOT_STARTS:
            if h + MAX_S <= T - sc.STEADY_S + 1e-9:
                out.append(dict(ds="hot", kernel=m["kernel"], label=f"{tag}@{h:g}s", r=sub_series(r, h), truth=truth,
                                pm=pm, limit=T - sc.STEADY_S - h))
    for p in sorted(glob.glob(os.path.join(COOL, "gap*_r*.json"))):
        tag = os.path.basename(p)[:-5]
        m, r = sc.load_replays(COOL, tag, "reentry")
        D = sc.duration(r)
        truth = sc.mean_between(r, D / 2, D)
        pm = sc.load_pm(os.path.join(COOL, tag + "_pm.npz"))
        out.append(dict(ds="hot" if m["gap"] == 0 else "reentry", kernel="gemm_pb", label=tag, r=r, truth=truth,
                        pm=pm, limit=D))
    return out


def summary(out):
    os.makedirs(out, exist_ok=True)
    f = sc.fmt
    S = starts()
    R = rules()
    res = {}  # (dataset, rule) -> list of (kernel, err %, cost, label)
    for st in S:
        for rule in R:
            v = apply(rule, st["r"], st["pm"], st["limit"])
            if v is None:
                continue
            res.setdefault((st["ds"], rule["name"]), []).append(
                (st["kernel"], 100 * (v[0] / st["truth"] - 1), v[1], st["label"]))
    L = ["# Stopping rules on the recorded runs", "",
         "Each start is a recorded series of per-replay times; each rule is applied to it as if it were the "
         "measurement. Error: estimate against the truth (cold and long-run hot starts: the run's last 60 s; "
         "re-entries: the second half of the re-entry). Cost: s of timed replays. The rules are listed in the "
         "docstring of stop_sim.py.", "",
         "Starts: " + ", ".join(f"{ds} {sum(1 for s in S if s['ds'] == ds)}" for ds in DATASETS), ""]
    choices = {}
    order = [r["name"] for r in R]
    for ds in DATASETS:
        rows = [(name, res[(ds, name)]) for name in order if (ds, name) in res]
        if not rows:
            continue
        L += [f"## {ds}", "", "### All rules", ""]
        tab = []
        for name, xs in rows:
            e = np.array([x[1] for x in xs])
            c = np.array([x[2] for x in xs])
            tab.append([name, len(xs), f(c.mean(), ".2f"), f(c.max(), ".1f"), f(e.mean(), "+.3f"),
                        f(np.median(np.abs(e)), ".3f"), f(np.percentile(np.abs(e), 95), ".3f"), f(np.abs(e).max(), ".3f")])
        L += sc.md_table(["rule", "starts", "cost s", "max cost s", "mean error %", "median abs %", "p95 abs %",
                          "max abs %"], tab)
        L += ["", "### Cheapest rule within the tolerance", "",
              "Over every start of the dataset (all kernels): the rule of least mean cost whose largest |error| is "
              "within the tolerance; then per kernel.", ""]
        kernels = sorted({x[0] for _, xs in rows for x in xs}, key=lambda k: list(sc.KERNELS).index(k))
        hdr = ["tolerance", "all kernels"] + kernels
        tab = []
        ch = {}
        for tol in TOLS:
            line = [f"{tol:g}%"]
            for kk in [None] + kernels:
                best = None
                for name, xs in rows:
                    sel = [x for x in xs if kk is None or x[0] == kk]
                    full = [s for s in S if s["ds"] == ds and (kk is None or s["kernel"] == kk)]
                    if not sel or len(sel) < len(full):  # the rule must apply to every start
                        continue
                    if max(abs(x[1]) for x in sel) <= tol:
                        cost = float(np.mean([x[2] for x in sel]))
                        if best is None or cost < best[1]:
                            best = (name, cost)
                line.append(f"{best[0]} ({best[1]:.2f} s)" if best else "none")
                ch.setdefault(kk or "all", {})[f"{tol:g}"] = best[0] if best else None
            tab.append(line)
        L += sc.md_table(hdr, tab)
        L.append("")
        choices[ds] = ch
    L += detector_section(S, res)
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump(choices, open(os.path.join(out, "choices.json"), "w"), indent=1)
    print(txt)
    plot(out, R, res)


def detector_section(S, res):
    """Cold starts: when each detector (and the nvbench rules) stopped, against when the run
    actually settled, per kernel."""
    f = sc.fmt
    cold = [s for s in S if s["ds"] == "cold"]
    if not cold:
        return []
    names = ["nvbench stdrel", "nvbench stdrel, no timeout", "nvbench entropy", "temp plateau"] + \
            [f"slope {x:g}% / {W:g} s" for x in SLOPE_X for W in SLOPE_W]
    kernels = sorted({s["kernel"] for s in cold}, key=lambda k: list(sc.KERNELS).index(k))
    L = ["## Steady-state detection (cold starts)", "",
         "When each rule stopped (mean over the starts, min to max) and its error, against when the run settled: "
         "the end of the last 1 s bin more than 0.5% (0.25%) from the run's steady state.", ""]
    hdr = ["rule"] + [f"{k}: stop s / error %" for k in kernels]
    tab = [["settled 0.5% / 0.25% s"] + [
        f"{f(np.mean([s['settle_05'] for s in cold if s['kernel'] == k]), '.0f')} / "
        f"{f(np.mean([s['settle_025'] for s in cold if s['kernel'] == k]), '.0f')}" for k in kernels]]
    for name in names:
        xs = res.get(("cold", name), [])
        line = [name]
        for k in kernels:
            v = [x for x in xs if x[0] == k]
            if not v:
                line.append("n/a")
                continue
            c = [x[2] for x in v]
            e = [x[1] for x in v]
            line.append(f"{np.mean(c):.0f} ({min(c):.0f}-{max(c):.0f}) / {min(e):+.2f} to {max(e):+.2f}")
        tab.append(line)
    return L + sc.md_table(hdr, tab) + [""]


def plot(out, R, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = list(dict.fromkeys(r["family"] for r in R))
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2))
    marks = {"drift": "s", "nvbench": "^", "detector": "D"}
    for ax, ds in zip(axs, DATASETS):
        for i, fam in enumerate(fams):
            xs, ys = [], []
            for r in R:
                if r["family"] != fam or (ds, r["name"]) not in res:
                    continue
                v = res[(ds, r["name"])]
                xs.append(np.mean([x[2] for x in v]))
                ys.append(max(abs(x[1]) for x in v))
            if xs:
                o = np.argsort(xs)
                ax.loglog(np.array(xs)[o], np.maximum(np.array(ys)[o], 1e-3), marks.get(fam, "o-"),
                          color=f"C{i}", ms=4, lw=0.8, label=fam)
        for tol in TOLS:
            ax.axhline(tol, color="k", lw=0.3, ls=":")
        ax.set(title=f"{ds} starts", xlabel="mean cost (s)", ylabel="largest |error| over starts (%)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rules.png"), dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    summary(a.out)


if __name__ == "__main__":
    main()
