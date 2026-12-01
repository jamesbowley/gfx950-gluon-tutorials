"""Figures and numbers from the recorded runs (CPU only): warm-up, kinds of noise, regions and stopping points.

    python3 existing_results.py              # every figure -> results/existing/*.png, numbers.md, numbers.json
    python3 existing_results.py --parts 1,3  # some parts only

Reads mre/results/stop (common/data.py) and never writes there. Default kernels: gemm_pb (power-bound),
gemm_lp (compute-bound below the power limit), read64 (memory-bound, level shifts), skinny64_nt (memory-bound,
near the power limit, level shifts); the others appear where they add something.

Conventions:
- time: s since the run's first replay started; % values are against the run's late level (its last 60 s)
  unless stated;
- steady part: from 300 s for runs of 600 s or more, from 120 s for runs of 240 s or more;
- "cold": a run started after the GPU cooled down; "hot": a run queued straight behind other heating
  (start/alone b2b), or a cold run of 600 s or more entered 300 s in.
"""

import argparse
import json
import os

import numpy as np

from common import data
from common import noise_stats as ns

OUT = os.path.join(data.MRES, "results", "existing")
DEFAULT = ["gemm_pb", "gemm_lp", "read64", "skinny64_nt"]
EXTRA = ["gemm_short_pb", "gemm_short", "skinny64", "read1g"]
LABEL = dict(gemm_pb="gemm_pb: 4096x4096x8192, power-bound",
             gemm_lp="gemm_lp: 2048x2048x8192, below the power limit",
             read64="read64: 64 MiB read, memory-bound",
             skinny64_nt="skinny64_nt: M=64 GEMM, .cg loads of B",
             gemm_short_pb="gemm_short_pb: gemm_pb at K/8",
             gemm_short="gemm_short: 2048x2048x1024, 12.9 us",
             skinny64="skinny64: M=64 GEMM, memory-bound",
             read1g="read1g: 1 GiB read, memory-bound")
KCOL = {k: f"C{i}" for i, k in enumerate(DEFAULT + EXTRA)}
DIRCOL = {"repeat": "C0", "long": "C1", "long900": "C2", "long1800": "C3", "start/alone": "C4", "thermal": "C5"}
TOL = 0.25
WOBBLE_S = 33.4


def steady_from(T):
    return 300.0 if T >= 600 else (120.0 if T >= 240 else T / 2)


def v1_of(x, a=0.0, b=None):
    """1 s means of % over whole seconds in [a, b) (NaN where empty)."""
    b = x["T"] if b is None else b
    return ns.bins_on(x["t"], x["pct"], np.arange(a, np.floor(b) + 1e-9, 1.0))


def pm_series(x, f):
    """(bin centres, values) of a 1 s sampler channel, only the whole seconds inside the run."""
    v = np.array(x["pm"][f], float)
    v[int(np.floor(x["T"])):] = np.nan
    return np.arange(len(v)) + 0.5, v


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})
    return plt


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=95, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def fmt(v, spec=".3f"):
    return "n/a" if v is None or not np.isfinite(v) else format(v, spec)


def md_table(header, rows):
    L = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return L + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


# =======================================================================================
# part 1: warm-up
# =======================================================================================
LOG_EDGES = np.unique(np.concatenate([np.arange(0, 20, 1.0), np.arange(20, 100, 5.0), np.arange(100, 1801, 15.0)]))


def fig_p1_long_runs(plt, kernels, name, S):
    rows = [("time per dispatch vs own late level (%)", None), ("slowest XCD clock (MHz)", "clk_min"),
            ("socket temperature (C)", "socket_c"), ("time at the power limit (PPT fraction)", "ppt"),
            ("socket power (W)", "socket_w"), ("HBM power (W)", "hbm_w")]
    fig, axs = plt.subplots(len(rows), len(kernels), figsize=(5.0 * len(kernels), 15), sharex=True, squeeze=False)
    xc = 0.5 * (LOG_EDGES[1:] + LOG_EDGES[:-1])
    for j, k in enumerate(kernels):
        runs = [x for x in data.long_runs(k, modes=("cold",))]
        M = []
        for x in runs:
            c = DIRCOL[x["dir"]]
            v = ns.bins_on(x["t"], x["pct"], LOG_EDGES)
            M.append(np.where(xc < x["T"], v, np.nan))
            axs[0, j].plot(xc, M[-1], color=c, lw=0.6, alpha=0.6)
            if x["pm"] is None:
                continue
            for i, (_, f) in enumerate(rows[1:], start=1):
                tt, v = pm_series(x, f)
                axs[i, j].plot(xc, ns.bins_on(tt, v, LOG_EDGES), color=c, lw=0.6, alpha=0.6)
        with np.errstate(all="ignore"):
            M = np.array(M)
            cnt = np.isfinite(M).sum(axis=0)
            ens = np.where(cnt >= 3, np.nanmean(M, axis=0), np.nan)
        axs[0, j].plot(xc, ens, color="k", lw=2, label=f"mean of {len(runs)} cold runs")
        axs[0, j].axhspan(-TOL, TOL, color="0.5", alpha=0.12, label=f"+-{TOL}%")
        axs[0, j].axhline(0, color="k", lw=0.5)
        rows1 = [v1_of(x, 0, x["T"]) for x in runs]
        A, tau = ns.warmup_fit(rows1)
        early = np.array([ns.window_mean(x["t"], x["pct"], 1, 10) for x in runs])
        ppt = [np.nanmean(x["pm"]["ppt"][int(steady_from(x["T"])):]) for x in runs if x["pm"] is not None]
        S.setdefault("p1_runs", {})[k] = dict(runs=len(runs), early_1_10=float(np.mean(early)), early_min=float(early.min()),
                                             early_max=float(early.max()), A=A, tau=tau, ppt=float(np.mean(ppt)),
                                             dirs=sorted({x["dir"] for x in runs}))
        axs[0, j].set_title(f"{LABEL[k]}\n{len(runs)} cold runs; 1-10 s: {np.mean(early):+.2f}% "
                            f"({early.min():+.2f} to {early.max():+.2f}); PPT steady {np.mean(ppt):.2f}\n"
                            f"fit to the mean: {A:+.2f}% exp(-t / {tau:.0f} s)")
        lim = max(1.0, 1.2 * np.nanmax(np.abs(ens[np.isfinite(ens)]))) if np.isfinite(ens).any() else 1.5
        axs[0, j].set_ylim(-lim, lim)
        axs[0, j].legend(fontsize=7, loc="lower right")
        for i, (lab, _) in enumerate(rows):
            axs[i, j].set_ylabel(lab)
            axs[i, j].grid(alpha=0.3, which="both")
            axs[i, j].set_xscale("log")
        axs[3, j].set_ylim(-0.05, 1.05)
        axs[-1, j].set_xlabel("time since start (s, log)")
        axs[-1, j].set_xlim(0.5, 1900)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=c) for c in DIRCOL.values()], [f"{d}/" for d in DIRCOL], loc="upper center",
               ncol=len(DIRCOL), bbox_to_anchor=(0.5, 1.01), fontsize=8, title="source (cold runs; colour)")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    save(fig, name)


def starts(kernels):
    """Every start the detectors are scored on: dict(kernel, cls, label, t, y, late, limit, ppt1)."""
    out = []
    for k in kernels:
        for x in data.long_runs(k, modes=("cold", "hot")):
            ppt1 = x["pm"]["ppt"] if x["pm"] is not None else None
            lim = x["T"] - data.LATE_S
            out.append(dict(kernel=k, cls=x["mode"], label=f"{x['dir']}/{x['tag']}", t=x["t"], y=x["y"], late=x["late"],
                            limit=lim, ppt1=ppt1, T=x["T"]))
            if x["mode"] == "cold" and x["T"] >= 600:
                h = 300.0
                s = x["t"] > h
                out.append(dict(kernel=k, cls="hot", label=f"{x['dir']}/{x['tag']}@300s", t=x["t"][s] - h, y=x["y"][s],
                                late=x["late"], limit=lim - h, ppt1=ppt1[int(h):] if ppt1 is not None else None,
                                T=x["T"] - h))
    return out


def fig_p1_warmup_detect(plt, kernels, S):
    st = starts(kernels)
    res = {}
    for name, spec in ns.DETECTORS:
        for s in st:
            r = ns.run_detector(spec, s["t"], s["y"], s["limit"], s["ppt1"])
            if r is not None:
                res.setdefault(name, []).append(dict(kernel=s["kernel"], cls=s["cls"], label=s["label"],
                                                     err=100 * (r[0] / s["late"] - 1), stop=r[1]))
    n = len(ns.DETECTORS)
    cols = 4
    fig, axs = plt.subplots(-(-n // cols), cols, figsize=(20, 4.6 * -(-n // cols)), sharey=True, squeeze=False)
    table = []
    for ax, (name, _) in zip(axs.flat, ns.DETECTORS):
        R = res.get(name, [])
        for k in kernels:
            for cls, mk in (("cold", "o"), ("hot", "^")):
                q = [r for r in R if r["kernel"] == k and r["cls"] == cls]
                if q:
                    ax.plot([r["stop"] for r in q], [r["err"] for r in q], mk, color=KCOL[k], ms=4, alpha=0.75,
                            mfc="none" if cls == "hot" else KCOL[k], label=k if cls == "cold" else None)
            for cls in ("cold", "hot"):
                q = [r for r in R if r["kernel"] == k and r["cls"] == cls]
                if q:
                    e = np.array([r["err"] for r in q])
                    table.append([name, k, cls, len(q), f"{np.median([r['stop'] for r in q]):.0f}",
                                  f"{max([r['stop'] for r in q]):.0f}", f"{e.mean():+.3f}", f"{np.abs(e).max():.3f}"])
        ax.axhspan(-TOL, TOL, color="0.5", alpha=0.15)
        ax.axhline(0, color="k", lw=0.5)
        cold = [r for r in R if r["cls"] == "cold"]
        worst = max(abs(r["err"]) for r in cold) if cold else float("nan")
        ax.set(xscale="log", title=f"{name}\nworst cold error {worst:.2f}%", xlabel="stops after (s)",
               ylabel="result vs the run's late level (%)", ylim=(-1.6, 1.0))
        ax.grid(alpha=0.3, which="both")
    for ax in axs.flat[n:]:
        ax.axis("off")
    axs.flat[0].legend(fontsize=7, loc="lower right", title="filled: cold start; open: hot start")
    fig.suptitle("When is the warm-up over? Each detector run on every recorded start, as if it were the measurement "
                 f"(grey: +-{TOL}%)", y=1.0)
    fig.tight_layout()
    save(fig, "p1_warmup_detect.png")
    S["p1_detect"] = table
    # the same as three tables: worst error from a cold and a hot start, and when it stops
    names = [n for n, _ in ns.DETECTORS]
    mats = []
    for cls, what in (("cold", "err"), ("hot", "err"), ("cold", "stop")):
        M = np.full((len(names), len(kernels)), np.nan)
        for i, n in enumerate(names):
            for j, k in enumerate(kernels):
                q = [r[what] for r in res.get(n, []) if r["kernel"] == k and r["cls"] == cls]
                if q:
                    M[i, j] = np.max(np.abs(q)) if what == "err" else np.median(q)
        mats.append((cls, what, M))
    fig, axs = plt.subplots(1, 3, figsize=(21, 5.5))
    for ax, (cls, what, M) in zip(axs, mats):
        if what == "err":
            im = ax.imshow(M, cmap="RdYlGn_r", vmin=0, vmax=1.0, aspect="auto")
            ttl = f"worst |result - late level| from a {cls} start (%)"
        else:
            im = ax.imshow(np.log10(M), cmap="viridis", aspect="auto")
            ttl = "median time to stop from a cold start (s)"
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}" if what == "err" else f"{M[i, j]:.0f}", ha="center", va="center",
                            fontsize=7, color="k" if what == "err" else "w")
        ax.set(xticks=range(len(kernels)), yticks=range(len(names)), title=ttl)
        ax.set_xticklabels(kernels, rotation=35, ha="right")
        ax.set_yticklabels(names if ax is axs[0] else [])
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Warm-up detectors on every recorded start: worst error and cost", y=1.02)
    fig.tight_layout()
    save(fig, "p1_warmup_detect_summary.png")


# =======================================================================================
# main
# =======================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="1,2,3")
    a = ap.parse_args()
    parts = {int(p) for p in a.parts.split(",")}
    os.makedirs(OUT, exist_ok=True)
    data.build_cache()
    plt = plt_()
    S_path = os.path.join(OUT, "numbers.json")
    S = json.load(open(S_path)) if os.path.exists(S_path) else {}
    if 1 in parts:
        fig_p1_long_runs(plt, DEFAULT, "p1_long_runs.png", S)
        fig_p1_long_runs(plt, EXTRA, "p1_long_runs_more.png", S)
        fig_p1_warmup_detect(plt, DEFAULT + EXTRA, S)
        print("part 1 done", flush=True)
    if 2 in parts:
        part2(plt, S)
        print("part 2 done", flush=True)
    if 3 in parts:
        part3(plt, S)
        print("part 3 done", flush=True)
    json.dump(S, open(S_path, "w"), indent=1, default=float)
    write_numbers(S)


# =======================================================================================
# part 2: kinds of noise
# =======================================================================================
def steady_runs(k, min_T=600):
    """Cold runs long enough for the slow statistics: 600 s or more, else 240 s or more."""
    runs = [x for x in data.long_runs(k, modes=("cold",)) if x["T"] >= min_T]
    return runs if len(runs) >= 3 else [x for x in data.long_runs(k, modes=("cold",)) if x["T"] >= 240]


def steady_v1(x):
    a = steady_from(x["T"])
    v = v1_of(x, a, x["T"])
    return v[np.isfinite(v)]


def steady_mean_us(x):
    s = x["t"] > steady_from(x["T"])
    return float(x["y"][s].mean())


def nested_components():
    out = {}
    for k, d in data.nested().items():
        Y = d["Y"]
        Yp = 100 * (Y / Y.mean() - 1)
        c = ns.nested_anova(Yp)
        w = np.sort(d["wall"])
        out[k] = dict(c=c, P=Y.shape[0], R=Y.shape[1], B=Y.shape[2], sets=d["sets"], block_s=d["block_s"],
                      spacing_s=float(np.median(np.diff(w))) if len(w) > 1 else float("nan"), gpu=d["gpu"],
                      proc_means=list(100 * (Y.mean(axis=(1, 2)) / Y.mean() - 1)),
                      ring_means=(100 * (Y.mean(axis=2) / Y.mean() - 1)).tolist())
    return out


def recipe_sigma():
    """Per kernel: the SD of one result between runs (a new process each), pooled over groups of the same
    kernel, timing and change."""
    groups = {}
    for r in data.recipe():
        if r["mode"] == "fixed" and r["name"] != "warmup":
            groups.setdefault(r["kernel"], {}).setdefault(r["name"], []).append(r)
    out = {}
    for k, g in groups.items():
        pct = [100 * (np.array([r["us"] for r in v]) / np.mean([r["us"] for r in v]) - 1) for v in g.values()]
        sd, df = ns.pooled_sd(pct)
        lo, hi = ns.sd_ci_df(sd, df)
        walls = sorted(r["wall_start"] for v in g.values() for r in v if r["wall_start"])
        out[k] = dict(sd=sd, lo=lo, hi=hi, df=df, runs=sum(len(v) for v in g.values()), groups=sorted(g),
                      spacing_s=float(np.median(np.diff(walls))) if len(walls) > 1 else float("nan"),
                      sets=sorted({r["sets"] for v in g.values() for r in v}))
    return out


def repeat_spread():
    """Per kernel: the SD of the steady means of the same-allocation repeats (repeat/), and their spacing."""
    out = {}
    for k in DEFAULT + EXTRA:
        runs = [x for x in data.long_runs(k, modes=("cold",)) if x["dir"] == "repeat"]
        if len(runs) < 2:
            continue
        m = np.array([steady_mean_us(x) for x in runs])
        pct = 100 * (m / m.mean() - 1)
        sd = float(pct.std(ddof=1))
        lo, hi = ns.sd_ci(sd, len(pct))
        w = np.sort([x["wall_start"] for x in runs])
        out[k] = dict(sd=sd, lo=lo, hi=hi, n=len(pct), pct=pct.tolist(), spacing_s=float(np.median(np.diff(w))),
                      span_s=float(w[-1] - w[0]))
    return out


def separate_spread():
    """Per kernel: steady means of cold runs, each a new process and allocation, on GPU f5 (runs of 240 s or more)."""
    out = {}
    for k in DEFAULT + EXTRA:
        runs = [x for x in data.long_runs(k, modes=("cold",)) if x["dir"] != "repeat" and x["gpu"] == "f5" and x["T"] >= 240]
        if len(runs) < 2:
            continue
        m = np.array([steady_mean_us(x) for x in runs])
        pct = 100 * (m / m.mean() - 1)
        sd = float(pct.std(ddof=1))
        lo, hi = ns.sd_ci(sd, len(pct))
        out[k] = dict(sd=sd, lo=lo, hi=hi, n=len(pct), pct=pct.tolist(), dirs=[x["dir"] for x in runs])
    return out


def part2(plt, S):
    S["p2"] = {}
    nest = nested_components()
    rec = recipe_sigma()
    rep = repeat_spread()
    sep = separate_spread()
    S["p2_nested"] = {k: dict(v, c=v["c"]) for k, v in nest.items()}
    S["p2_recipe"] = rec
    S["p2_repeat"] = rep
    S["p2_separate"] = sep
    fig_p2_allan(plt, S, nest)
    fig_p2_drift(plt, S, nest, rec)
    fig_p2_allocation(plt, S, nest)
    fig_p2_process(plt, S, nest, rec, rep, sep)
    fig_p2_budget(plt, S, nest, rec, rep)


def fig_p2_allan(plt, S, nest):
    kernels = DEFAULT
    fig, axs = plt.subplots(1, len(kernels), figsize=(5.4 * len(kernels), 5.6), sharey=True)
    rows = []
    for ax, k in zip(axs, kernels):
        runs = steady_runs(k)
        floors = []
        for x in runs:
            a = steady_from(x["T"])
            tau, ad = ns.adev_curve(x["t"], x["pct"], a, x["T"])
            if not len(tau):
                continue
            ax.loglog(tau, ad, color=DIRCOL[x["dir"]], lw=0.9, alpha=0.75)
            j = int(np.nanargmin(ad))
            floors.append((ad[j], tau[j]))
            i33 = int(np.argmin(np.abs(tau - 33)))
            i300 = int(np.argmin(np.abs(tau - 150)))
            rows.append([k, f"{x['dir']}/{x['tag']}", f"{x['T'] - a:.0f}", f"{np.interp(1, tau, ad):.3f}",
                         f"{np.interp(10, tau, ad):.3f}", f"{ad[i33]:.3f}", f"{ad[i300]:.3f} (at {tau[i300]:.0f} s)",
                         f"{ad[j]:.3f} at {tau[j]:.1f} s"])
        xs = np.array([0.05, 400])
        ref = np.median([f[0] for f in floors]) if floors else 0.05
        ax.loglog(xs, 3 * ref * (xs / 1.0) ** -0.5, "k--", lw=0.8, label="slope -1/2: independent noise, averaging helps")
        ax.loglog(xs, 0.4 * ref * (xs / 1.0) ** 0.5, "k-.", lw=0.8, label="slope +1/2: random-walk drift, averaging hurts")
        ax.axvline(WOBBLE_S, color="C3", ls=":", lw=1, label=f"{WOBBLE_S:g} s: one wobble cycle")
        if k in nest:
            c = nest[k]["c"]
            ax.axhline(c["allocation"]["sd"], color="C1", lw=1.2, ls="--", label=f"allocation SD (nested) {c['allocation']['sd']:.3f}%")
            ax.axhline(c["process"]["sd"], color="C2", lw=1.2, ls="--", label=f"process SD (nested) {c['process']['sd']:.3f}%")
        note = dict(gemm_pb="flat 1-15 s (the wobble), then falls past one cycle",
                    gemm_lp="a bump at the wobble, then falls",
                    read64="falls slowly: level shifts every few minutes",
                    skinny64_nt="turns up after about 10 s: level shifts").get(k, "")
        ax.set(xlabel="averaging time tau (s)", title=f"{LABEL[k]}\n{len(runs)} runs, steady part; {note}", ylim=(2e-3, 1.5))
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6.5, loc="lower left")
    axs[0].set_ylabel("Allan deviation (%): difference of two adjacent tau-second means / sqrt 2")
    fig.suptitle("Allan deviation of the steady part of every long cold run (colour: source, as in p1_long_runs)", y=1.02)
    fig.tight_layout()
    save(fig, "p2_allan.png")
    S["p2"]["Allan deviation of the steady part"] = md_table(
        ["kernel", "run", "steady s", "tau 1 s", "tau 10 s", "tau 33 s", "tau about 150 s", "floor"], rows)


def fig_p2_drift(plt, S, nest, rec):
    kernels = DEFAULT
    W = 33
    lags = np.unique(np.geomspace(W, 1700, 40).astype(int))
    fig, axs = plt.subplots(2, len(kernels), figsize=(5.4 * len(kernels), 10.5), squeeze=False)
    rows = []
    for j, k in enumerate(kernels):
        ax = axs[0, j]
        runs = steady_runs(k)
        at = {}
        for x in runs:
            v = steady_v1(x)
            L, sd, _ = ns.separation_sd(v, W, lags[lags <= len(v) / 2])
            if not len(L):
                continue
            ax.plot(L, sd, "-", color=DIRCOL[x["dir"]], lw=0.9, alpha=0.75)
            for lag in (W, 100, 300, 600, 1200):
                if lag in set(L.tolist()) or (L.min() <= lag <= L.max()):
                    at.setdefault(lag, []).append(float(np.interp(lag, L, sd)))
        # across repeats on the same allocation: every 33 s mean of one against every one of the other
        rr = [x for x in runs if x["dir"] == "repeat"]
        cross = []
        if len(rr) > 1:
            ref = np.mean([steady_mean_us(x) for x in rr])
            vs = []
            for x in rr:
                a = steady_from(x["T"])
                v = ns.bins_on(x["t"], 100 * (x["y"] / ref - 1), np.arange(a, np.floor(x["T"]) + 1e-9, 1.0))
                vs.append((x["wall_start"] + 0.5 * (a + x["T"]), v[np.isfinite(v)]))
            for p in range(len(vs)):
                for q in range(p + 1, len(vs)):
                    cross.append((abs(vs[q][0] - vs[p][0]), ns.cross_separation_sd(vs[p][1], vs[q][1], W)))
            ax.plot([c[0] for c in cross], [c[1] for c in cross], "s", color="C0", ms=5, mfc="none",
                    label=f"between repeats on one allocation ({len(rr)} runs)")
        ax.axhline(np.median(at.get(W, [np.nan])), color="k", lw=0.8, ls=":",
                   label=f"adjacent windows: {np.median(at.get(W, [np.nan])):.3f}%")
        if k in nest:
            c = nest[k]["c"]
            ax.axhline(c["allocation"]["sd"], color="C1", lw=1.2, ls="--", label=f"allocation SD (nested) {c['allocation']['sd']:.3f}%")
            ax.axhline(c["process"]["sd"], color="C2", lw=1.2, ls="--", label=f"process SD (nested) {c['process']['sd']:.3f}%")
        if k in rec:
            ax.axhspan(0, rec[k]["sd"], color="0.5", alpha=0.12, label=f"run-to-run SD, recipe: {rec[k]['sd']:.3f}%")
        ax.set(xscale="log", xlabel="time between the two windows (s)",
               ylabel=f"SD of the difference of two {W} s means / sqrt 2 (%)",
               title=f"{LABEL[k]}\nflat: no drift; rising: drift")
        ax.set_ylim(0, max(0.45, 1.15 * max([c[1] for c in cross] + [max(v) for v in at.values()] + [0.1])))
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6.5, loc="upper left")
        rows.append([k, len(runs)] + [fmt(np.median(at[l])) if l in at else "n/a" for l in (W, 100, 300, 600, 1200)]
                    + [f"{np.median([c[1] for c in cross]):.3f} ({len(cross)} pairs, {np.median([c[0] for c in cross]) / 60:.0f} min)"
                       if cross else "n/a"])
        mech_panel(axs[1, j], k, S)
    fig.suptitle("Drift: how far apart are two 33 s measurements of the same allocation, as the time between them grows? "
                 "(lines: within one run; squares: between repeats)", y=1.0)
    fig.tight_layout()
    save(fig, "p2_drift.png")
    S["p2"]["Separation SD of 33 s means (%)"] = md_table(
        ["kernel", "runs", "33 s apart", "100 s", "300 s", "600 s", "1200 s", "between repeats, one allocation"], rows)


def mech_panel(ax, k, S):
    """What the drift is: level shifts (memory-bound kernels) or the socket temperature (GEMMs)."""
    if k in ("read64", "skinny64_nt"):
        runs = sorted(steady_runs(k), key=lambda x: -x["T"])
        x = runs[0]
        v1 = v1_of(x, 0, x["T"])
        q = np.where(np.isfinite(v1), v1, np.nanmean(v1)) + 100.0
        shifts, se = ns.detect_shifts(q[60:])
        v10 = ns.bins_on(x["t"], x["pct"], np.arange(0, x["T"] + 1e-9, 10.0))
        ax.plot(np.arange(len(v10)) * 10 + 5, v10, color="0.4", lw=0.8, label="10 s means")
        edges = [60] + [60 + s["t"] for s in shifts] + [int(x["T"])]
        for a_, b_ in zip(edges[:-1], edges[1:]):
            ax.hlines(np.nanmean(v1[a_:b_]), a_, b_, color="C3", lw=2)
        for s in shifts:
            ax.axvline(60 + s["t"], color="C3", lw=0.6, ls=":")
        per_h = len(shifts) / ((x["T"] - 60) / 3600)
        sizes = [abs(s["size"]) for s in shifts]
        ax.set(xlabel="time since start (s)", ylabel="% vs late level",
               title=f"{x['dir']}/{x['tag']}: {len(shifts)} level shifts ({per_h:.0f} per hour), "
                     f"{min(sizes) if sizes else 0:.2f} to {max(sizes) if sizes else 0:.2f}%\n(red: levels between detected shifts)")
        S.setdefault("p2_shifts", {})[k] = dict(run=f"{x['dir']}/{x['tag']}", n=len(shifts), per_hour=per_h, sizes=sizes)
    else:
        runs = steady_runs(k)
        xs, ys = [], []
        for x in runs:
            if x["pm"] is None:
                continue
            a = steady_from(x["T"])
            e = np.arange(a, np.floor(x["T"]) + 1e-9, 30.0)
            tt, temp = pm_series(x, "socket_c")
            v = ns.bins_on(x["t"], x["pct"], e)
            c = ns.bins_on(tt, temp, e)
            ok = np.isfinite(v) & np.isfinite(c)
            if ok.sum() < 4:
                continue
            ax.plot(c[ok], v[ok], "o-", ms=3, lw=0.5, color=DIRCOL[x["dir"]], alpha=0.7)
            xs.append(c[ok] - c[ok].mean())
            ys.append(v[ok] - v[ok].mean())
        if xs:
            X, Y = np.concatenate(xs), np.concatenate(ys)
            sl = float(np.polyfit(X, Y, 1)[0])
            r = float(np.corrcoef(X, Y)[0, 1])
            rng_c = float(np.median([np.ptp(v) for v in xs]))
            S.setdefault("p2_temp", {})[k] = dict(slope=sl, r=r, runs=len(xs), range_c=rng_c)
            ax.set_title(f"30 s means of the steady part against socket temperature, {len(xs)} runs\n"
                         f"within-run slope {sl:+.3f}% per C (r = {r:+.2f}); median range {rng_c:.2f} C per run")
        ax.set(xlabel="socket temperature (C)", ylabel="% vs late level")
    ax.grid(alpha=0.3)


def fig_p2_allocation(plt, S, nest):
    fig, axs = plt.subplots(1, 3, figsize=(21, 6))
    # (a) time per set
    ax = axs[0]
    ps = data.per_set()
    rows = []
    real = {}
    for i, (k, a) in enumerate(ps.items()):
        med = np.median(a, axis=0)
        ci = 1.2533 * a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])
        dev = 100 * (med / med.mean() - 1)
        o = np.argsort(dev)
        sd = float(dev.std(ddof=1))
        noise = float(100 * np.sqrt(np.mean(ci ** 2)) / med.mean())
        true = float(np.sqrt(max(0.0, sd ** 2 - noise ** 2)))
        real[k] = (true, a.shape[1])
        xs = np.linspace(0, 1, len(dev))
        ax.errorbar(xs, dev[o], yerr=1.96 * 100 * ci[o] / med.mean(), fmt="o", ms=2.5, lw=0.6, color=f"C{i}",
                    label=f"{k}: {a.shape[1]} sets; SD {sd:.2f}%, measurement {noise:.2f}%, so {true:.2f}% real")
        rows.append([k, a.shape[1], a.shape[0], f"{sd:.3f}", f"{noise:.3f}", f"{true:.3f}", f"{dev.min():+.2f} to {dev.max():+.2f}",
                     f"{true / np.sqrt(8):.3f}", f"{true / np.sqrt(32):.3f}", f"{true / np.sqrt(100):.3f}"])
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="sets, slowest last (fraction of the ring)", ylabel="set's median time vs the ring's mean (%)",
           title="(a) every separately allocated set has its own speed\n(one process each, GPU 05; bars: 95% interval of each median)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    S["p2"]["Time per set (sets/)"] = md_table(
        ["kernel", "sets", "laps", "SD between sets %", "measurement part %", "real %", "range %",
         "if independent: 8-set ring %", "32 sets %", "100 sets %"], rows)
    # (b) ring SD against the number of sets
    ax = axs[1]
    rs = data.ringsize()
    rows = []
    for i, (k, sizes) in enumerate(rs.items()):
        N, sds, los, his = [], [], [], []
        for size in sorted(sizes):
            xs_ = sizes[size]
            ss, df = 0.0, 0
            for proc in sorted({x[0] for x in xs_}):
                v = np.array([x[1] for x in xs_ if x[0] == proc])
                ss += ((100 * (v / v.mean() - 1)) ** 2).sum()
                df += len(v) - 1
            sd = float(np.sqrt(ss / df))
            lo, hi = ns.sd_ci_df(sd, df)
            N.append(size)
            sds.append(sd)
            los.append(lo)
            his.append(hi)
            win = [100 * (x[2][1] / x[2][0] - 1) / 2 for x in xs_ if len(x[2]) > 1]
            rows.append([k, size, len(xs_), f"{sd:.3f} ({lo:.3f} to {hi:.3f})",
                         f"{np.sqrt(np.mean(np.square(win))):.3f}", f"{sds[0] * np.sqrt(N[0] / size):.3f}"])
        N = np.array(N)
        ax.errorbar(N, sds, yerr=[np.array(sds) - los, np.array(his) - sds], fmt="o-", color=f"C{i}", capsize=3,
                    label=f"{k}: rings interleaved in one process (ringsize/, GPU f5)")
        ax.plot(N, sds[0] * np.sqrt(N[0] / N), ":", color=f"C{i}", label=f"{k}: 1 / sqrt(N) from {N[0]} sets")
        if k in real:
            ax.plot(N, real[k][0] / np.sqrt(N), "--", color=f"C{i}", alpha=0.6,
                    label=f"{k}: per-set SD / sqrt(N) (sets/, GPU 05)")
        if k in nest:
            c = nest[k]["c"]["allocation"]
            ax.errorbar([nest[k]["sets"]], [c["sd"]], yerr=[[c["sd"] - c["lo"]], [c["hi"] - c["sd"]]], fmt="D",
                        color=f"C{i}", mfc="none", ms=7, capsize=3, label=f"{k}: allocation SD, nested (GPU {nest[k]['gpu']})")
    for k in ("read64", "skinny64_nt"):
        if k in nest:
            c = nest[k]["c"]["allocation"]
            ax.errorbar([nest[k]["sets"]], [c["sd"]], yerr=[[c["sd"] - c["lo"]], [c["hi"] - c["sd"]]], fmt="D",
                        color=KCOL[k], mfc="none", ms=7, capsize=3, label=f"{k}: allocation SD, nested")
    ax.set(xscale="log", yscale="log", xlabel="separately allocated sets per ring", ylabel="SD between rings (%)",
           title="(b) more sets per ring average the allocation out, more slowly than 1 / sqrt(N)")
    ax.legend(fontsize=6.3)
    ax.grid(alpha=0.3, which="both")
    S["p2"]["Ring SD against sets per ring (ringsize/)"] = md_table(
        ["kernel", "sets", "rings", "ring SD % (95%)", "block noise part %", "1 / sqrt(N) from the smallest %"], rows)
    # (c) cold runs: repeats on one allocation against new allocations
    ax = axs[2]
    rep, sep = S["p2_repeat"], S["p2_separate"]
    ks = [k for k in DEFAULT + EXTRA if k in rep or k in sep]
    for j, k in enumerate(ks):
        for dx, src, c, lab in ((-0.15, rep, "C0", "repeats, one allocation (GPU 05)"),
                                (0.15, sep, "C1", "new process and allocation each (GPU f5)")):
            if k in src:
                v = src[k]["pct"]
                ax.plot(np.full(len(v), j + dx), v, "o", color=c, ms=4, alpha=0.8, label=lab if j == 0 else None)
                ax.text(j + dx, max(v) + 0.05, f"{src[k]['sd']:.2f}", ha="center", fontsize=7, color=c)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xticks=range(len(ks)), ylabel="steady mean vs its group's mean (%)",
           title="(c) cold runs from the start: one allocation vs new ones\n(number: SD of the group, %)")
    ax.set_xticklabels(ks, rotation=30, ha="right")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.3)
    fig.suptitle("Allocation: where the buffers land changes the time", y=1.02)
    fig.tight_layout()
    save(fig, "p2_allocation.png")


def fig_p2_process(plt, S, nest, rec, rep, sep):
    ks = [k for k in DEFAULT + EXTRA if k in nest or k in rec or k in rep]
    items = [("allocation: a new ring in the same process (nested)", "C1", lambda k: nest.get(k, {}).get("c", {}).get("allocation")),
             ("process: a new process, beyond its rings (nested)", "C2", lambda k: nest.get(k, {}).get("c", {}).get("process")),
             ("drift: the same allocation, repeats 20 to 30 min apart (repeat/)", "C0", lambda k: rep.get(k)),
             ("one result between runs: new process, 100 sets, 0.5 s + 2 s (recipe/)", "0.4", lambda k: rec.get(k))]
    fig, ax = plt.subplots(figsize=(14, 6))
    wdt = 0.8 / len(items)
    rows = []
    for j, k in enumerate(ks):
        row = [k]
        for i, (lab, col, get) in enumerate(items):
            v = get(k)
            if not v:
                row.append("n/a")
                continue
            xpos = j + (i - (len(items) - 1) / 2) * wdt
            ax.bar(xpos, v["sd"], wdt, color=col, label=lab if j == 0 or k == ks[0] else None)
            ax.errorbar(xpos, v["sd"], yerr=[[v["sd"] - v["lo"]], [v["hi"] - v["sd"]]], color="k", capsize=3, lw=0.8)
            row.append(f"{v['sd']:.3f} ({v['lo']:.3f} to {v['hi']:.3f})")
        sp = [f"nested {nest[k]['spacing_s'] / 60:.0f} min" if k in nest else None,
              f"repeats {rep[k]['spacing_s'] / 60:.0f} min" if k in rep else None]
        row.append(", ".join(s for s in sp if s))
        rows.append(row)
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    ax.legend(seen.values(), seen.keys(), fontsize=8, loc="upper left")
    ax.set(xticks=range(len(ks)), ylabel="SD (%), with 95% interval",
           title="Process against drift: the 'process' part is no larger than what the same allocation does over the same time")
    ax.set_xticklabels(ks)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    save(fig, "p2_process.png")
    S["p2"]["Process, allocation and drift between runs (SD %, 95% interval)"] = md_table(
        ["kernel"] + [i[0] for i in items] + ["time between units"], rows)


def fig_p2_budget(plt, S, nest, rec, rep):
    kernels = DEFAULT + ["gemm_short"]
    fits = S.get("p1_runs", {})
    fig, axs = plt.subplots(1, 2, figsize=(20, 6.2))
    rowsA, rowsB = [], []
    parts = (("fast", "fast noise, under 5 s", "0.6"), ("wobble", "wobble, 5 to 99 s", "C3"), ("slow", "wander and level shifts, over 99 s", "C4"))
    srcB = [("within one run: one 2 s mean", "C9"), ("within one run: one 33 s mean", "C0"),
            ("drift: two 33 s means 300 s apart", "C4"), ("allocation (nested)", "C1"), ("process (nested)", "C2"),
            ("run to run (recipe)", "0.3")]
    for j, k in enumerate(kernels):
        runs = steady_runs(k)
        A, tau = fits.get(k, {}).get("A", 0.0), fits.get(k, {}).get("tau", 60.0)
        acc = {p[0]: [] for p in parts}
        b2, b33, d300 = [], [], []
        for x in runs:
            v = v1_of(x, 0, x["T"])
            tt = np.arange(len(v)) + 0.5
            dec = ns.decompose(np.where(np.isfinite(v), v, np.nanmean(v)), A * np.exp(-tt / tau))
            st = tt >= steady_from(x["T"])
            for p in acc:
                acc[p].append(float(np.nanstd(dec[p][st])))
            a = steady_from(x["T"])
            _, blk = ns.blocking(x["t"], x["pct"], a, x["T"], [2.0, 33.0])
            for b in blk:
                (b2 if b["w"] == 2.0 else b33).append(b["sd"])
            L, sd, _ = ns.separation_sd(steady_v1(x), 33, [300])
            if len(L):
                d300.append(float(sd[0]))
        for i, (p, lab, col) in enumerate(parts):
            v = np.array(acc[p])
            xpos = j + (i - 1) * 0.27
            axs[0].bar(xpos, np.sqrt(np.mean(v ** 2)), 0.27, color=col, label=lab if j == 0 else None)
            axs[0].errorbar(xpos, np.sqrt(np.mean(v ** 2)), yerr=[[np.sqrt(np.mean(v ** 2)) - v.min()], [v.max() - np.sqrt(np.mean(v ** 2))]],
                            color="k", capsize=3, lw=0.8)
        rowsA.append([k, len(runs)] + [f"{np.sqrt(np.mean(np.square(acc[p[0]]))):.3f}" for p in parts])
        rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if v else float("nan")
        c = nest.get(k, {}).get("c")
        valsB = [(rms(b2), None), (rms(b33), None), (rms(d300), None),
                 ((c["allocation"]["sd"], c["allocation"]) if c else (np.nan, None)),
                 ((c["process"]["sd"], c["process"]) if c else (np.nan, None)),
                 ((rec[k]["sd"], rec[k]) if k in rec else (np.nan, None))]
        rowB = [k]
        for i, ((lab, col), (v, ci)) in enumerate(zip(srcB, valsB)):
            xpos = j + (i - (len(srcB) - 1) / 2) * 0.13
            if np.isfinite(v):
                axs[1].bar(xpos, v, 0.13, color=col, label=lab if lab not in [t.get_label() for t in axs[1].patches] and j == 0 else None)
                if ci:
                    axs[1].errorbar(xpos, v, yerr=[[v - ci["lo"]], [ci["hi"] - v]], color="k", capsize=2, lw=0.7)
            else:
                axs[1].text(xpos, 0.005, "n/a", rotation=90, ha="center", va="bottom", fontsize=6)
            rowB.append(fmt(v))
        rowsB.append(rowB)
    handles, labels = axs[1].get_legend_handles_labels()
    if not labels:
        pass
    for ax, ttl in ((axs[0], "Within one run: the SD of its 1 s means, split by time scale (steady part; bars: RMS over runs, "
                              "whiskers: min to max)"),
                    (axs[1], "What moves one result: the SD of a result from each source (%)")):
        ax.set(xticks=range(len(kernels)), title=ttl, ylabel="SD (%)")
        ax.set_xticklabels(kernels)
        ax.grid(alpha=0.3, axis="y")
    axs[0].legend(fontsize=8)
    from matplotlib.patches import Patch
    axs[1].legend([Patch(color=c) for _, c in srcB], [l for l, _ in srcB], fontsize=7.5)
    fig.tight_layout()
    save(fig, "p2_budget.png")
    S["p2"]["Within one run: SD of the 1 s means by time scale (%)"] = md_table(
        ["kernel", "runs"] + [p[1] for p in parts], rowsA)
    S["p2"]["What moves one result (SD %)"] = md_table(["kernel"] + [s[0] for s in srcB], rowsB)


# =======================================================================================
# part 3: regions and stopping points
# =======================================================================================
def run_sigma(k, S):
    """The SD of one result between runs: the recipe's (new process, 100 sets), else the spread of cold runs."""
    rec = S.get("p2_recipe", {})
    if k in rec:
        return rec[k]["sd"], "run-to-run SD (recipe, new process, 100 sets)"
    sep = S.get("p2_separate", {})
    if k in sep:
        return sep[k]["sd"], "run-to-run SD (cold runs, new process each)"
    return float("nan"), ""


def fig_p3_regions(plt, S):
    rows_md = []
    for k in DEFAULT:
        runs = [x for x in data.long_runs(k, modes=("cold",))]
        x = max(runs, key=lambda r: (r["T"], r["dir"] == "repeat"))
        fit = S.get("p1_runs", {}).get(k, {})
        A, tau = fit.get("A", 0.0), fit.get("tau", 30.0)
        warm_end = min(3 * tau, 300.0)
        d25 = ns.discard_needed([r for r in runs if r["T"] >= 240], TOL)
        v1 = v1_of(x, 0, x["T"])
        q = np.where(np.isfinite(v1), v1, np.nanmean(v1)) + 100.0
        a0 = int(np.ceil(warm_end))
        shifts, se = ns.detect_shifts(q[a0:])
        cuts = [a0] + [a0 + s["t"] for s in shifts] + [int(x["T"])]
        ppt1 = x["pm"]["ppt"] if x["pm"] is not None else None
        det = ns.detect_window_ppt(x["t"], x["y"], x["T"] - data.LATE_S, ppt1)
        det = (100 * (det[0] / x["late"] - 1), det[1]) if det else None
        fig, axs = plt.subplots(4, 1, figsize=(17, 13), sharex=True)
        for ax, w in zip(axs[:3], (1.0, 10.0, 33.0)):
            v = ns.bins_on(x["t"], x["pct"], np.arange(0, x["T"] + 1e-9, w))
            ax.step(np.arange(len(v)) * w, v, where="post", color={1.0: "C0", 10.0: "C1", 33.0: "C3"}[w], lw=0.8 if w == 1 else 1.4,
                    label=f"{w:g} s means: SD over the steady part {np.nanstd(v[int(warm_end // w) + 1:]):.3f}%")
            ax.axhspan(-TOL, TOL, color="0.5", alpha=0.12)
            ax.axhline(0, color="k", lw=0.5)
            ax.axvspan(0, warm_end, color="C1", alpha=0.10, label=f"warm-up: 3 time constants of the cold-run mean ({warm_end:.0f} s)")
            for i, (a_, b_) in enumerate(zip(cuts[:-1], cuts[1:])):
                lvl = np.nanmean(v1[a_:b_])
                ax.hlines(lvl, a_, b_, color="k", lw=1.6, ls="--", label="levels between detected shifts" if i == 0 else None)
                if i % 2:
                    ax.axvspan(a_, b_, color="C4", alpha=0.06)
            if det:
                ax.axvline(det[1], color="C2", lw=1.2, label=f"window test stops at {det[1]:.0f} s ({det[0]:+.2f}%)")
            if np.isfinite(d25):
                ax.axvline(d25, color="C3", lw=1, ls=":", label=f"every 33 s window of every cold run within {TOL}% after {d25:.0f} s")
            lim = max(4 * np.nanstd(v1[int(warm_end):]), 1.2 * abs(A), 0.4) if w == 1 else max(1.5 * np.nanmax(np.abs(v)), 0.35)
            ax.set(ylim=(-lim, lim), ylabel=f"{w:g} s means, % vs late level")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="lower right", ncol=2)
        ax = axs[3]
        if x["pm"] is not None:
            tt, c = pm_series(x, "socket_c")
            ax.plot(tt, c, color="C3", lw=0.9, label="socket temperature (C)")
            ax.set_ylabel("socket temperature (C)", color="C3")
            a2 = ax.twinx()
            tt, clk = pm_series(x, "clk_min")
            a2.plot(tt, clk, color="C0", lw=0.6, alpha=0.7)
            a2.set_ylabel("slowest XCD clock (MHz)", color="C0")
            _, p = pm_series(x, "ppt")
            ax.set_title(f"sampler: time at the power limit {np.nanmean(p):.2f} of the run")
        ax.axvspan(0, warm_end, color="C1", alpha=0.10)
        ax.set_xlabel("time since start (s)")
        ax.grid(alpha=0.3)
        sz = [f"{s['size']:+.2f}" for s in shifts]
        axs[0].set_title(f"{LABEL[k]}: {x['dir']}/{x['tag']}, {x['T']:.0f} s from cold, late level {x['late']:.3f} us; "
                         f"{len(shifts)} level shifts after the warm-up ({', '.join(sz) if sz else 'none'} %)")
        fig.tight_layout()
        save(fig, f"p3_regions_{k}.png")
        rows_md.append([k, f"{x['dir']}/{x['tag']}", f"{x['T']:.0f}", f"{warm_end:.0f}", fmt(d25, ".0f"),
                        f"{det[1]:.0f} ({det[0]:+.2f}%)" if det else "n/a", len(shifts), ", ".join(sz) or "none"])
    S["p3"]["Regions of one long run"] = md_table(
        ["kernel", "run", "s", "warm-up (3 tau) s", "discard for 0.25% (all cold runs) s", "window test stops at",
         "level shifts", "sizes %"], rows_md)


STOP_RULES = [("cumulative mean from the start", dict(rule="cumulative")),
              ("mean of the last 1 s", dict(rule="last", W=1.0)),
              ("mean of the last 10 s", dict(rule="last", W=10.0)),
              ("mean of the last 33 s", dict(rule="last", W=33.0)),
              ("discard 60 s, then the mean to the stop", dict(rule="discard", d=60.0))]
STOP_TIMES = [2.5, 10, 40, 100, 180, 300, 600]


def fig_p3_stop_at_t(plt, S):
    grid = np.geomspace(1.0, 1800.0, 220)
    fig, axs = plt.subplots(len(DEFAULT), len(STOP_RULES), figsize=(4.3 * len(STOP_RULES), 3.6 * len(DEFAULT)),
                            sharex=True, squeeze=False)
    rows = []
    for i, k in enumerate(DEFAULT):
        runs = [x for x in data.long_runs(k, modes=("cold",)) if x["T"] >= 240]
        sig, sig_lab = run_sigma(k, S)
        for j, (name, spec) in enumerate(STOP_RULES):
            ax = axs[i, j]
            M = []
            for x in runs:
                v = ns.stop_at_t(x["t"], x["pct"], grid, spec["rule"], W=spec.get("W"), d=spec.get("d"))
                v = np.where(grid <= x["T"] - data.LATE_S, v, np.nan)
                if spec["rule"] == "discard":
                    v = np.where(grid > spec["d"] + 1, v, np.nan)
                M.append(v)
                ax.plot(grid, v, color=DIRCOL[x["dir"]], lw=0.5, alpha=0.5)
            M = np.array(M)
            with np.errstate(all="ignore"):
                cnt = np.isfinite(M).sum(axis=0)
                lo = np.where(cnt >= 3, np.nanmin(M, axis=0), np.nan)
                hi = np.where(cnt >= 3, np.nanmax(M, axis=0), np.nan)
                worst = np.where(cnt >= 3, np.nanmax(np.abs(M), axis=0), np.nan)
            ax.fill_between(grid, lo, hi, color="k", alpha=0.12, label="envelope over the runs")
            ax.axhspan(-TOL, TOL, color="C2", alpha=0.10, label=f"+-{TOL}%")
            if np.isfinite(sig):
                ax.axhline(sig, color="k", ls="--", lw=0.8, label=f"+- {sig_lab}: {sig:.2f}%")
                ax.axhline(-sig, color="k", ls="--", lw=0.8)
            ax.axhline(0, color="k", lw=0.5)
            ax.set(xscale="log", ylim=(-1.4, 1.0))
            ax.grid(alpha=0.3, which="both")
            if i == 0:
                ax.set_title(name)
            if j == 0:
                ax.set_ylabel(f"{k}\nreported - late level (%)")
            if i == len(DEFAULT) - 1:
                ax.set_xlabel("stop after (s)")
            at = []
            for ts in STOP_TIMES:
                g = int(np.argmin(np.abs(grid - ts)))
                at.append(f"{worst[g]:.2f} ({cnt[g]})" if np.isfinite(worst[g]) else "n/a")
            rows.append([k, name] + at + [fmt(sig, ".3f")])
            if i == 0 and j == 0:
                ax.legend(fontsize=6.5, loc="lower right")
    fig.suptitle("What a run reports if it stops at t, against the run's late level (every cold run of 240 s or more; "
                 "colour: source, as in p1_long_runs)", y=1.0)
    fig.tight_layout()
    save(fig, "p3_stop_at_t.png")
    S["p3"]["Stop at t: worst |reported - late level| over cold runs (%), (runs long enough)"] = md_table(
        ["kernel", "rule"] + [f"stop at {t:g} s" for t in STOP_TIMES] + ["run-to-run SD %"], rows)


def fig_p3_discard_measure(plt, S):
    D = [0, 0.5, 1, 2, 5, 10, 20, 30, 60, 90, 120, 180, 240, 300]
    Mlen = [0.5, 1, 2, 5, 10, 20, 33, 66, 100, 200, 300]
    fig, axs = plt.subplots(1, len(DEFAULT), figsize=(5.6 * len(DEFAULT), 5.2), squeeze=False)
    rows = []
    for ax, k in zip(axs[0], DEFAULT):
        runs = [x for x in data.long_runs(k, modes=("cold",)) if x["T"] >= 240]
        sig, _ = run_sigma(k, S)
        W = np.full((len(D), len(Mlen)), np.nan)
        N = np.zeros_like(W, dtype=int)
        for a_, d in enumerate(D):
            for b_, m in enumerate(Mlen):
                e = [ns.window_mean(x["t"], x["pct"], d, d + m) for x in runs if d + m <= x["T"] - data.LATE_S]
                e = [v for v in e if np.isfinite(v)]
                if len(e) >= 3:
                    W[a_, b_] = np.max(np.abs(e))
                    N[a_, b_] = len(e)
        im = ax.imshow(W, cmap="RdYlGn_r", vmin=0, vmax=1.0, origin="lower", aspect="auto")
        for a_ in range(len(D)):
            for b_ in range(len(Mlen)):
                if np.isfinite(W[a_, b_]):
                    ax.text(b_, a_, f"{W[a_, b_]:.2f}", ha="center", va="center", fontsize=6,
                            fontweight="bold" if W[a_, b_] <= TOL else "normal")
        ax.set(xticks=range(len(Mlen)), yticks=range(len(D)), xlabel="measured for (s)", ylabel="discarded first (s)",
               title=f"{k}: worst |result - late level| over {len(runs)} cold runs (%)\nbold: within {TOL}%; "
                     f"run-to-run SD {fmt(sig, '.2f')}%")
        ax.set_xticklabels([f"{m:g}" for m in Mlen])
        ax.set_yticklabels([f"{d:g}" for d in D])
        fig.colorbar(im, ax=ax, shrink=0.8)
        best = [(D[a_] + Mlen[b_], D[a_], Mlen[b_], W[a_, b_]) for a_ in range(len(D)) for b_ in range(len(Mlen))
                if np.isfinite(W[a_, b_]) and W[a_, b_] <= TOL]
        b = min(best) if best else None
        rows.append([k, len(runs), f"{b[1]:g} s + {b[2]:g} s = {b[0]:g} s ({b[3]:.2f}%)" if b else "none within 0.25%",
                     fmt(W[D.index(0.5), Mlen.index(2)], ".2f"), fmt(W[D.index(10), Mlen.index(33)], ".2f"),
                     fmt(W[D.index(60), Mlen.index(33)], ".2f"), fmt(W[D.index(120), Mlen.index(100)], ".2f")])
    fig.suptitle("How long to discard and how long to measure: the worst error over every cold run", y=1.03)
    fig.tight_layout()
    save(fig, "p3_discard_measure.png")
    S["p3"]["Discard and measure: worst error over cold runs (%)"] = md_table(
        ["kernel", "runs", "cheapest within 0.25%", "0.5 s + 2 s", "10 s + 33 s", "60 s + 33 s", "120 s + 100 s"], rows)


def part3(plt, S):
    S["p3"] = {}
    fig_p3_regions(plt, S)
    fig_p3_stop_at_t(plt, S)
    fig_p3_discard_measure(plt, S)


def write_numbers(S):
    L = ["# Numbers behind the figures in results/existing", "",
         "Written by `mres/existing_results.py` from `mre/results/stop` (MI355X). % against each run's late level "
         "(its last 60 s) unless stated.", ""]
    if "p1_runs" in S:
        L += ["## Part 1: cold long runs", ""]
        L += md_table(["kernel", "cold runs", "1-10 s mean %", "1-10 s range %", "fit A %", "fit tau s", "PPT steady",
                       "sources"],
                      [[k, v["runs"], f"{v['early_1_10']:+.2f}", f"{v['early_min']:+.2f} to {v['early_max']:+.2f}",
                        f"{v['A']:+.2f}", f"{v['tau']:.0f}", f"{v['ppt']:.2f}", ", ".join(v["dirs"])]
                       for k, v in S["p1_runs"].items()])
    if "p1_detect" in S:
        L += ["", "## Part 1: warm-up detectors on every start", "",
              "err: result against the run's late level; hot: start/alone b2b, and cold runs of 600 s or more entered "
              "300 s in.", ""]
        L += md_table(["detector", "kernel", "start", "starts", "median stop s", "max stop s", "mean err %",
                       "worst abs err %"], S["p1_detect"])
    for key, title in (("p2", "Part 2"), ("p3", "Part 3")):
        for name, block in S.get(key, {}).items():
            L += ["", f"## {title}: {name}", ""] + block
    open(os.path.join(OUT, "numbers.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
