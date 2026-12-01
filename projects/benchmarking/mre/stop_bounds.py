"""Bounds of the form "discard x s, then the mean is within y% of steady state", checked on recorded runs.

CPU only. Reads any mix of result directories written by stop_long, stop_consistency and stop_start:

    python3 stop_bounds.py long long900 consistency start/alone start/busy   # -> bounds/summary.md, .json
    python3 stop_bounds.py /tmp/stop_start_dry --out /tmp/stop_start_dry/bounds

Definitions (fixed on 2026-11-28 with the rules below):
- time: s since the start of the run's first replay (for stop_consistency runs: of the kernel's
  segment, after the 30 s gemm_pb preheat);
- a window [a, b) holds the replays that end inside it;
- own steady: the mean over the run's last 60 s (last T/2 for runs shorter than 80 s);
- error: window mean / own steady - 1, in %. Windows that overlap the steady window are not used
  for the envelope or the rules.

Start class, from the data rather than the mode label:
- preheat: a stop_consistency run (gemm_pb straight before the kernel, no gap);
- cold: idle for at least COLD_GAP_S since the previous run on that GPU ended (wall-clock stamps of
  stop_start runs), or a run cooled by stop_long / stop_start --mode cold with no earlier run on
  that GPU in the data;
- b2b: less than COLD_GAP_S since the previous run on that GPU.
Each run also records the preceding kernel, the gap and the socket temperature in its first second.

Rules under test:
- R1: any kernel, any start: discard 10 s, average 10 s or more: within 1% of own steady.
- R2a/b/c: power-bound kernels: discard 20 s: within 0.5%; 60 s: 0.25%; 120 s: 0.1%.
  "Discard x" is checked on every listed window of 10 s or more that starts at or after x.
- R3: every b2b start's error lies inside the cold envelope (min to max over cold starts) for the
  same kernel and window.
A rule with no violations in n runs has an exceedance probability of at most 1/(n+1) for the next.

Also: SD between processes (pooled within GPU) of steady values, window values and window errors,
and the crossover (the first window whose error SD is below the steady SD); block noise over the
steady part; the strongest cycle in the detrended 1 s means and their correlation with the slowest
XCD clock.
"""

import argparse
import glob
import json
import os

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "bounds")
WINDOWS = [(0, 1), (0, 4), (0, 10), (10, 20), (10, 40), (20, 40), (30, 60), (40, 60), (60, 90), (60, 120),
           (120, 180)]
POWER_BOUND = ("gemm_pb", "gemm_short_pb")
RULES = [dict(name="R1", kernels=None, discard=10, tol=1.0),
         dict(name="R2a", kernels=POWER_BOUND, discard=20, tol=0.5),
         dict(name="R2b", kernels=POWER_BOUND, discard=60, tol=0.25),
         dict(name="R2c", kernels=POWER_BOUND, discard=120, tol=0.1)]
MIN_RULE_WINDOW_S = 10
COLD_GAP_S = 30.0
CLASSES = ["cold", "b2b", "preheat", "unknown"]
BLOCKS_S = [1, 2, 5, 10, 20, 30, 60]


def wname(w):
    return f"{w[0]:g}-{w[1]:g}"


def bins(t, v, a, b, w=1.0):
    """Means of v over [a + i w, a + (i + 1) w), i < (b - a) / w; NaN for empty bins."""
    s = (t >= a) & (t < b) & np.isfinite(v)
    n = int((b - a) // w)
    k = np.floor((t[s] - a) / w).astype(int)
    k, vs = k[k < n], v[s][k < n]
    cnt = np.bincount(k, minlength=n)[:n]
    with np.errstate(all="ignore"):
        return np.bincount(k, weights=vs, minlength=n)[:n] / cnt


def detrend(v):
    x = np.arange(len(v))
    return v - np.polyval(np.polyfit(x, v, 1), x)


def top_cycle(v, min_period=4.0):
    """Strongest sinusoid in a detrended series of 1 s means, on a fine period grid from
    min_period to half the length: (period s, share of the variance it explains)."""
    d = detrend(v)
    n = len(d)
    t = np.arange(n)
    periods = np.geomspace(min_period, n / 2, 400)
    best = (float("nan"), 0.0)
    var = float((d * d).sum())
    if var == 0:
        return best
    for p in periods:
        X = np.column_stack([np.cos(2 * np.pi * t / p), np.sin(2 * np.pi * t / p)])
        c, *_ = np.linalg.lstsq(X, d, rcond=None)
        share = float(((X @ c) ** 2).sum() / var)
        if share > best[1]:
            best = (float(p), share)
    return best


def pooled_sd(groups):
    """SD pooled within groups (dict -> list of values): sqrt(sum of squares about each group's
    mean / sum of (n - 1)). NaN without a group of 2."""
    ss, df = 0.0, 0
    for v in groups.values():
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        if len(v) > 1:
            ss += float(((v - v.mean()) ** 2).sum())
            df += len(v) - 1
    return float(np.sqrt(ss / df)) if df else float("nan")


# ---------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------
def resolve(d):
    return d if os.path.isabs(d) or not os.path.isdir(os.path.join(sc.RESULTS, d)) else os.path.join(sc.RESULTS, d)


def label(d):
    d = os.path.abspath(resolve(d))
    return os.path.relpath(d, sc.RESULTS) if d.startswith(sc.RESULTS + os.sep) else d


def run_tags(out):
    tags = []
    for p in sorted(glob.glob(os.path.join(out, "*.json"))):
        tag = os.path.basename(p)[:-5]
        if os.path.exists(os.path.join(out, tag + "_replays.npz")):
            tags.append(tag)
    return tags


def load_run(d, tag):
    m, r = sc.load_replays(d, tag)
    two = np.ndim(m["n"]) > 0
    if two:  # stop_consistency: segment 0 is the preheat
        s = r["seg"] == 1
        r = {k: v[s] for k, v in r.items()}
    t0 = float(r["start_s"][0])
    te = r["end_s"] - t0
    us = r["us"]
    T = float(te[-1])
    steady_s = sc.STEADY_S if T >= 80 else T / 2
    steady = float(us[te > T - steady_s].mean())
    z = np.load(os.path.join(d, tag + "_pm.npz"))
    tp = z["t_s"] - t0
    sock = z["socket_c"].astype(np.float64)
    first = (tp >= 0) & (tp < 1)
    clk_min = np.nanmin(z["clk_mhz"].astype(np.float64), axis=1)
    win = {}
    for w in WINDOWS:
        if w[1] <= T:
            s = (te >= w[0]) & (te < w[1])
            win[wname(w)] = float(us[s].mean()) if s.any() else float("nan")
    return dict(dir=label(d), tag=tag,
                kernel=m["kernel"], bdf=m["bdf"], seconds=T, steady=steady, steady_s=steady_s,
                preheat=two, cooling=m.get("cooling"), mode=m.get("mode"),
                wall_start=m.get("wall_start"), wall_end=m.get("wall_end"),
                c_first=float(np.nanmean(sock[first])) if first.any() else float("nan"),
                win=win, err={k: 100 * (v / steady - 1) for k, v in win.items()},
                _te=te, _us=us, _tp=tp, _clk=clk_min)


def classify(runs):
    """Start class, preceding kernel and idle gap of every run (see the module docstring)."""
    by_gpu = {}
    for x in runs:
        if x["wall_start"] is not None:
            by_gpu.setdefault(x["bdf"], []).append(x)
    for xs in by_gpu.values():
        xs.sort(key=lambda x: x["wall_start"])
        for prev, x in zip([None] + xs[:-1], xs):
            if prev is not None:
                x["gap_s"] = x["wall_start"] - prev["wall_end"]
                x["prev_kernel"] = prev["kernel"]
    for x in runs:
        x.setdefault("gap_s", None)
        x.setdefault("prev_kernel", None)
        if x["preheat"]:
            x["cls"], x["prev_kernel"], x["gap_s"] = "preheat", "gemm_pb", 0.0
        elif x["gap_s"] is not None:
            x["cls"] = "cold" if x["gap_s"] >= COLD_GAP_S else "b2b"
        elif x["cooling"]:
            x["cls"] = "cold"
        else:
            x["cls"] = "unknown"


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def rule_windows(x, rule):
    out = []
    for w in WINDOWS:
        k = wname(w)
        if (w[0] >= rule["discard"] and w[1] - w[0] >= MIN_RULE_WINDOW_S and k in x["err"]
                and w[1] <= x["seconds"] - x["steady_s"] and np.isfinite(x["err"][k])):
            out.append(k)
    return out


def check_rule(runs, rule):
    xs = [x for x in runs if rule["kernels"] is None or x["kernel"] in rule["kernels"]]
    tested, bad, worst = 0, [], (0.0, None, None)
    for x in xs:
        ws = rule_windows(x, rule)
        if not ws:
            continue
        tested += 1
        e = {k: x["err"][k] for k in ws}
        k = max(e, key=lambda k: abs(e[k]))
        if abs(e[k]) > abs(worst[0]):
            worst = (e[k], f"{x['dir']}/{x['tag']}", k)
        if abs(e[k]) > rule["tol"]:
            bad.append(dict(run=f"{x['dir']}/{x['tag']}", window=k, err=e[k]))
    return dict(rule=rule["name"], tol=rule["tol"], discard=rule["discard"], n=tested, violations=bad,
                worst=worst[0], worst_run=worst[1], worst_window=worst[2],
                p_exceed=1 / (tested + 1) if tested else float("nan"))


def wname_ok(x, w):
    """Window w (a name) ends before x's steady window starts."""
    return float(w.split("-")[1]) <= x["seconds"] - x["steady_s"]


def envelope(runs, k, cls, w):
    e = [x["err"][w] for x in runs if x["kernel"] == k and x["cls"] == cls and w in x["err"]
         and wname_ok(x, w)]
    e = [v for v in e if np.isfinite(v)]
    return (min(e), max(e), len(e)) if e else None


def check_r3(runs):
    """b2b (and preheat, for information) starts against the cold envelope."""
    res = {}
    for cls in ("b2b", "preheat"):
        tested, bad, worst = 0, [], 0.0
        for x in runs:
            if x["cls"] != cls:
                continue
            outside = []
            for w in x["err"]:
                env = envelope(runs, x["kernel"], "cold", w)
                if env is None or env[2] < 2 or not wname_ok(x, w) or not np.isfinite(x["err"][w]):
                    continue
                e = x["err"][w]
                ex = max(env[0] - e, e - env[1], 0.0)
                if ex > 0:
                    outside.append((w, e, ex))
            tested += 1
            if outside:
                w, e, ex = max(outside, key=lambda o: o[2])
                bad.append(dict(run=f"{x['dir']}/{x['tag']}", window=w, err=e, outside_by=ex,
                                windows_outside=len(outside)))
                worst = max(worst, ex)
        res[cls] = dict(n=tested, violations=bad, worst_outside_by=worst)
    return res


def spread_table(runs, k, cls):
    """SDs between processes, pooled within GPU (% of the GPU's mean steady value)."""
    xs = [x for x in runs if x["kernel"] == k and x["cls"] == cls]
    gm = {}
    for x in xs:
        gm.setdefault(x["bdf"], []).append(x["steady"])
    gm = {g: float(np.mean(v)) for g, v in gm.items()}
    sd_steady = pooled_sd({g: [100 * (x["steady"] / gm[g] - 1) for x in xs if x["bdf"] == g] for g in gm})
    per_w = {}
    for w in WINDOWS:
        key = wname(w)
        val = {g: [100 * (x["win"][key] / gm[g] - 1) for x in xs if x["bdf"] == g and key in x["win"]] for g in gm}
        err = {g: [x["err"][key] for x in xs if x["bdf"] == g and key in x["err"]] for g in gm}
        allerr = [x["err"][key] for x in xs if key in x["err"]]
        per_w[key] = dict(sd_value=pooled_sd(val), sd_err=pooled_sd(err),
                          mean_err=float(np.mean(allerr)) if allerr else float("nan"),
                          overlaps_steady=any(not wname_ok(x, key) for x in xs if key in x["err"]))
    cross = next((key for key, v in per_w.items() if np.isfinite(v["sd_err"]) and v["sd_err"] < sd_steady), None)
    return dict(n=len(xs), gpus=len(gm), sd_steady=sd_steady, windows=per_w, crossover=cross)


def steady_part(T, kind):
    """(a, b) of the stretch used for block noise ("block") or the cycle check ("cycle")."""
    if T >= 600:
        return 300.0, T
    return (T - min(120.0, T / 2), T) if kind == "block" else (min(120.0, T / 2), T)


def noise(x):
    T = x["seconds"]
    a, b = steady_part(T, "block")
    blocks = {}
    for w in BLOCKS_S:
        q = bins(x["_te"], x["_us"], a, b, w)
        q = q[np.isfinite(q)]
        if len(q) < 3:
            continue
        d = q - q.mean()
        blocks[w] = dict(n=len(q), sd=float(100 * q.std(ddof=1) / q.mean()),
                         r1=float((d[:-1] * d[1:]).sum() / (d * d).sum()))
    a, b = steady_part(T, "cycle")
    q = bins(x["_te"], x["_us"], a, b)
    c = bins(x["_tp"], x["_clk"], a, b)
    cyc = dict(period=float("nan"), share=float("nan"), clk_corr=float("nan"), span=(a, b))
    if len(q) >= 30 and np.isfinite(q).all():
        cyc["period"], cyc["share"] = top_cycle(q)
        if np.isfinite(c).all() and np.std(c) > 0:
            cyc["clk_corr"] = float(np.corrcoef(detrend(q), detrend(c))[0, 1])
    x["blocks"], x["cycle"] = blocks, cyc


# ---------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------
def summary(dirs, out):
    f = sc.fmt
    runs = []
    for d in dirs:
        d = resolve(d)
        for tag in run_tags(d):
            runs.append(load_run(d, tag))
    if not runs:
        raise SystemExit("no runs")
    classify(runs)
    for x in runs:
        noise(x)
    kernels = [k for k in sc.KERNELS if any(x["kernel"] == k for x in runs)]
    classes = [c for c in CLASSES if any(x["cls"] == c for x in runs)]
    wkeys = [wname(w) for w in WINDOWS]
    L = ["# Stop-rule bounds", "",
         f"Directories: {', '.join(label(d) for d in dirs)}. "
         f"{len(runs)} runs. Error: window mean / own steady (last 60 s) - 1, %. Windows overlapping the steady "
         f"window are left out. Start class from the data: cold = idle at least {COLD_GAP_S:g} s (or cooled, first on "
         "its GPU), b2b = less, preheat = 30 s gemm_pb straight before.", ""]

    L += ["## Runs per start class", ""]
    tab = []
    for k in kernels:
        row = [k]
        for c in classes:
            xs = [x for x in runs if x["kernel"] == k and x["cls"] == c]
            gaps = [x["gap_s"] for x in xs if x["gap_s"] is not None]
            cf = [x["c_first"] for x in xs if np.isfinite(x["c_first"])]
            row.append(f"{len(xs)}" + (f" (gap {min(gaps):.0f}-{max(gaps):.0f} s" if gaps else " (")
                       + (f", {min(cf):.0f}-{max(cf):.0f} C)" if cf else ")") if xs else "0")
        tab.append(row)
    L += sc.md_table(["kernel"] + [f"{c}: runs (gap, socket C in 1st s)" for c in classes], tab)

    L += ["", "## Error envelope (min to max, %)", ""]
    tab = []
    for c in classes:
        for k in kernels:
            n = sum(1 for x in runs if x["kernel"] == k and x["cls"] == c)
            if not n:
                continue
            row = [k, c, n]
            for w in wkeys:
                env = envelope(runs, k, c, w)
                row.append(f"{env[0]:+.2f} to {env[1]:+.2f}" if env else "")
            tab.append(row)
        worst = []
        for w in wkeys:
            e = sorted(abs(x["err"][w]) for x in runs if x["cls"] == c and w in x["err"] and wname_ok(x, w)
                       and np.isfinite(x["err"][w]))
            worst.append(f"{e[-1]:.2f} ({len(e)})" if e else "")
        tab.append(["**worst abs, all kernels (n)**", c, ""] + worst)
    L += sc.md_table(["kernel", "class", "runs"] + [f"{w} s" for w in wkeys], tab)

    rules = [check_rule(runs, r) for r in RULES]
    r3 = check_r3(runs)
    L += ["", "## Rules", "",
          "Each run is tested on every listed window of 10 s or more starting at or after the discard. "
          "p: 1/(n+1), the exceedance probability for the next run if none of n failed.", ""]
    tab = []
    for rr in rules:
        tab.append([rr["rule"], f"discard {rr['discard']} s, within {rr['tol']}%", rr["n"], len(rr["violations"]),
                    f"{f(rr['worst'], '+.2f')} ({rr['worst_run']}, {rr['worst_window']} s)", f(rr["p_exceed"], ".3f")])
    for c in ("b2b", "preheat"):
        rr = r3[c]
        if rr["n"]:
            tab.append([f"R3 ({c})", "inside the cold envelope", rr["n"], len(rr["violations"]),
                        f"outside by {rr['worst_outside_by']:.2f}", f(1 / (rr["n"] + 1), ".3f")])
    L += sc.md_table(["rule", "claim", "n", "violations", "worst", "p"], tab)
    for rr in rules:
        for v in rr["violations"]:
            L.append(f"- {rr['rule']} violation: {v['run']}, {v['window']} s, {v['err']:+.2f}%")
    for c in ("b2b", "preheat"):
        for v in r3[c]["violations"]:
            L.append(f"- R3 ({c}): {v['run']}, {v['window']} s at {v['err']:+.2f}%, outside by {v['outside_by']:.2f} "
                     f"({v['windows_outside']} windows outside)")
    for rr in rules:
        for c in classes:
            sub = check_rule([x for x in runs if x["cls"] == c], next(r for r in RULES if r["name"] == rr["rule"]))
            if sub["n"]:
                L.append(f"- {rr['rule']} on {c} starts only: {len(sub['violations'])} of {sub['n']}, worst "
                         f"{f(sub['worst'], '+.2f')} ({sub['worst_run']}, {sub['worst_window']} s)")

    L += ["", "## Mean error by start class, and the cold minus b2b gap (%)", ""]
    tab = []
    for k in kernels:
        for w in wkeys:
            m = {}
            for c in classes:
                e = [x["err"][w] for x in runs if x["kernel"] == k and x["cls"] == c and w in x["err"] and wname_ok(x, w)]
                m[c] = float(np.mean(e)) if e else float("nan")
            if all(not np.isfinite(v) for v in m.values()):
                continue
            gap = m.get("cold", np.nan) - m.get("b2b", np.nan)
            tab.append([k, w] + [f(m[c], "+.2f") for c in classes] + [f(gap, "+.2f")])
    L += sc.md_table(["kernel", "window s"] + classes + ["cold - b2b"], tab)

    L += ["", "## Spread between processes (pooled within GPU)", "",
          "SD of steady values, and per window: SD of the window value / SD of the window error / mean error "
          "(all %). Crossover: the first window whose error SD is below the steady SD. * window overlaps the "
          "steady window of some runs.", ""]
    tab = []
    spreads = {}
    for c in classes:
        for k in kernels:
            sp = spread_table(runs, k, c)
            if sp["n"] < 2 or not np.isfinite(sp["sd_steady"]):
                continue
            spreads[f"{k} | {c}"] = sp
            row = [k, c, f"{sp['n']} / {sp['gpus']}", f(sp["sd_steady"], ".2f")]
            for w in wkeys:
                v = sp["windows"][w]
                row.append("" if not np.isfinite(v["sd_value"]) else
                           f"{v['sd_value']:.2f} / {v['sd_err']:.2f} / {v['mean_err']:+.2f}" + ("*" if v["overlaps_steady"] else ""))
            row.append(sp["crossover"] or "none")
            tab.append(row)
    L += sc.md_table(["kernel", "class", "runs / GPUs", "SD steady"] + [f"{w} s" for w in wkeys] + ["crossover"], tab)

    L += ["", "## Block noise over the steady part", "",
          "Steady part: the last 120 s (runs under 600 s) or from 300 s on. SD of b-second block means (% of their "
          "mean), mean over runs (min to max); r: neighbour correlation of the block means, mean over runs.", ""]
    tab = []
    for k in kernels:
        xs = [x for x in runs if x["kernel"] == k]
        row = [k, len(xs)]
        for w in BLOCKS_S:
            v = [x["blocks"][w] for x in xs if w in x["blocks"]]
            if not v:
                row.append("")
                continue
            sd = [b["sd"] for b in v]
            row.append(f"{np.mean(sd):.3f} ({min(sd):.3f}-{max(sd):.3f}), r {np.mean([b['r1'] for b in v]):+.2f}")
        tab.append(row)
    L += sc.md_table(["kernel", "runs"] + [f"{w} s" for w in BLOCKS_S], tab)

    L += ["", "## Cycle check", "",
          "Strongest sinusoid (4 s to half the stretch) in the detrended 1 s means, from 120 s on (runs under 600 s) "
          "or from 300 s on, and the correlation of the detrended 1 s means with the slowest XCD clock. Per kernel "
          "and GPU: median period (min to max), share of the variance (min to max), clock correlation (min to max).", ""]
    tab = []
    for k in kernels:
        for g in sorted({x["bdf"] for x in runs if x["kernel"] == k}):
            xs = [x for x in runs if x["kernel"] == k and x["bdf"] == g and np.isfinite(x["cycle"]["period"])]
            if not xs:
                continue
            p = [x["cycle"]["period"] for x in xs]
            s = [100 * x["cycle"]["share"] for x in xs]
            cc = [x["cycle"]["clk_corr"] for x in xs if np.isfinite(x["cycle"]["clk_corr"])]
            tab.append([k, g, len(xs), f"{np.median(p):.1f} ({min(p):.1f}-{max(p):.1f})",
                        f"{min(s):.0f}-{max(s):.0f}%", f"{min(cc):+.2f} to {max(cc):+.2f}" if cc else "NaN"])
    L += sc.md_table(["kernel", "GPU", "runs", "period s", "share", "corr with slowest clock"], tab)

    os.makedirs(out, exist_ok=True)
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    rows = [{k: v for k, v in x.items() if not k.startswith("_")} for x in runs]
    json.dump(dict(dirs=dirs, windows=wkeys, runs=rows, rules=rules, r3=r3, spreads=spreads),
              open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="result directories (relative to results/stop, or absolute)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    summary(a.dirs, a.out)


if __name__ == "__main__":
    main()
