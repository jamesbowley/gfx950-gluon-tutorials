"""How long to discard and how long to measure when the starting state is not known (CPU only).

Reads the start-state runs (mre/stop_startstate.py: each kernel from cold, hot0 and hot60, long
enough to know its own late level) and scores every setting "discard D s, then average T s" against
each run's own late level (the mean over its last LATE_S s):

  e_r(D, T)   the window mean of run r over (D, D + T], in % against its late level
  bias_c      the mean of e over the runs of starting state c: the part that repeats
  shift_c     the mean late level of starting state c against hot0's (the most loaded), added to bias_c
              where a t test finds it: a run's own late level is not the same steady state for every start
  noise var   the spread of e around bias_c, pooled over the starting states
  Phi         the variance of one result between runs (new process, new allocation), which no run can
              see against its own late level: the spread of these runs' late levels within each
              starting state, pooled (the earlier, whole-set recipe value is reported next to it)
  worst case  W = max_c |bias_c + shift_c| + Z sqrt(noise var + Phi)

For each tolerance, the cheapest setting (least D + T, at most CAP_S) with W within it; the split
"bias at most tol / 3" for comparison; and, for when one run is not enough, the T that minimises
(noise var + Phi) x (D + T) per repeat, next to the original rule (least MSE x T).

    python3 start_state.py                       # -> results/start_state/
    python3 start_state.py --src /tmp/startstate_test --late 2 --out /tmp/start_state_test   # dry run
"""

import argparse
import glob
import json
import os
import warnings

import numpy as np

from common import data, noise_stats as ns

OUT = os.path.join(data.MRES, "results", "start_state")
SRC = "startstate"
KERNELS = ["gemm_pb", "gemm_short", "gemm_lp", "read1g", "read64", "gemm_pb_bf16"]
PB = ["gemm_pb", "gemm_pb_bf16"]
NOT_PB = ["gemm_short", "gemm_lp", "read1g", "read64"]
CONDS = ["cold", "hot0", "hot60"]
CCOL = dict(cold="C0", hot0="C3", hot60="C1")
D_GRID = [0, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 25, 30, 40, 60, 90, 120]
T_GRID = [0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 33, 66]
TOLS = [0.25, 0.5, 1.0, 2.0]
TOLS_CURVE = [0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0]
TOL_MAIN = 1.0
CAP_S = 30.0
MIN_D = 0.5      # discards below this are scored but never chosen: after idle the first ~50 ms run 5-25% slow,
                 # which can cancel a cold start's fast phase in a window from 0 s by chance
Z = 2.0
BOOT = 400
GATE_D, GATE_T = 2.0, 10.0
PPT_FROM, PPT_TO = 2, 10
DD, TT = np.meshgrid(D_GRID, T_GRID, indexing="ij")
COST = DD + TT

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------
def load_runs(src):
    d = data.rdir(src)
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        tag = os.path.basename(f)[:-5]
        if not os.path.exists(os.path.join(d, tag + "_replays.npz")):
            continue
        m = json.load(open(f))
        if "condition" not in m:
            continue
        x = data.load_run(src, tag, m["condition"])
        x.update(condition=m["condition"], rep=m["rep"], E=err_grid(x))
        out.append(x)
    return out


def err_grid(x):
    E = np.full(COST.shape, np.nan)
    for i, d in enumerate(D_GRID):
        for j, T in enumerate(T_GRID):
            if d + T <= x["T"] - data.LATE_S:
                E[i, j] = ns.window_mean(x["t"], x["pct"], d, d + T)
    return E


def earlier_phi(k):
    """(SD of one result between runs %, source) from the earlier runs with whole-set rings (mres/results/existing)."""
    path = os.path.join(data.MRES, "results", "existing", "numbers.json")
    S = json.load(open(path)) if os.path.exists(path) else {}
    for key, label in (("p2_recipe", "recipe, 100 whole sets"), ("p2_separate", "separate cold runs")):
        if k in S.get(key, {}):
            return float(S[key][k]["sd"]), label
    return float("nan"), "none"


def late_levels(runs):
    """Phi: the SD of the late level between runs (each a new process and allocation, the per-tensor ring), pooled
    within the starting states, % (with its degrees of freedom); and per starting state, the shift of its mean late
    level against hot0's (the most loaded), its standard error, and whether it passes a two-sided t test at 5%."""
    from scipy import stats as sps
    lv = {c: np.array([x["late"] for x in runs if x["condition"] == c]) for c in CONDS}
    lv = {c: v for c, v in lv.items() if len(v)}
    ref = float(np.mean([x["late"] for x in runs]))
    ss = sum(float(((v - v.mean()) ** 2).sum()) for v in lv.values())
    df = sum(len(v) - 1 for v in lv.values())
    phi = 100 * np.sqrt(ss / df) / ref if df > 0 else float("nan")
    shift = {}
    for c, v in lv.items():
        if c == "hot0" or "hot0" not in lv:
            shift[c] = dict(shift=0.0, se=0.0, t=0.0, significant=False)
            continue
        h = lv["hot0"]
        d = 100 * (v.mean() / h.mean() - 1)
        se = phi * np.sqrt(1 / len(v) + 1 / len(h)) if np.isfinite(phi) else float("nan")
        t = d / se if se > 0 else 0.0
        shift[c] = dict(shift=float(d), se=float(se), t=float(t),
                        significant=bool(df > 0 and abs(t) > sps.t.ppf(0.975, df)))
    return float(phi), int(df), shift


# ---------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------
def stats(Es, conds, phi, shift=None):
    """shift: {condition: % added to its bias} (the reference shift where it is significant)."""
    by = {c: np.array([E for E, cc in zip(Es, conds) if cc == c]) for c in CONDS if c in conds}
    bias = {c: np.nanmean(v, axis=0) for c, v in by.items()}
    ss = sum(np.nansum((v - bias[c]) ** 2, axis=0) for c, v in by.items())
    df = sum(np.sum(np.isfinite(v), axis=0) - 1 for v in by.values())
    var = np.where(df > 0, ss / np.maximum(df, 1), np.nan)
    shift = shift or {}
    B = np.nanmax(np.abs(np.array([b + shift.get(c, 0.0) for c, b in bias.items()])), axis=0)
    sd = np.sqrt(var + phi ** 2)
    mse = np.nanmean(np.array([np.nanmean(v ** 2, axis=0) for v in by.values()]), axis=0)
    return dict(bias=bias, B=B, var=var, sd=sd, W=B + Z * sd, emax=np.nanmax(np.abs(np.array(Es)), axis=0),
                rms=np.sqrt(mse), mse=mse, mseT=mse * TT, mseDT=mse * COST, effDT=(var + phi ** 2) * COST)


def cheapest(W, tol, cap=CAP_S, extra=None):
    ok = np.isfinite(W) & (W <= tol) & (COST <= cap + 1e-9) & (DD >= MIN_D)
    if extra is not None:
        ok &= extra
    if not ok.any():
        return None
    return min((tuple(ij) for ij in np.argwhere(ok)), key=lambda ij: (COST[ij], W[ij]))


def best_within(W, cap=CAP_S):
    ok = np.isfinite(W) & (COST <= cap + 1e-9) & (DD >= MIN_D)
    if not ok.any():
        return None
    return min((tuple(ij) for ij in np.argwhere(ok)), key=lambda ij: (W[ij], COST[ij]))


def fixed_split(st, tol):
    return cheapest(st["W"], tol, cap=np.inf, extra=(st["B"] <= tol / 3) & (Z * st["sd"] <= 2 * tol / 3))


def boot(Es, conds, phi, shift, tol, rng, n=BOOT):
    """Per cell, the fraction of resamples (runs drawn with replacement within each starting state) with W <= tol,
    and the cheapest D + T of each resample."""
    idx = {c: [i for i, cc in enumerate(conds) if cc == c] for c in sorted(set(conds))}
    passed, costs = np.zeros(COST.shape), []
    for _ in range(n):
        sel = [i for v in idx.values() for i in rng.choice(v, len(v))]
        st = stats([Es[i] for i in sel], [conds[i] for i in sel], phi, shift)
        passed += np.nan_to_num(st["W"] <= tol)
        c = cheapest(st["W"], tol)
        costs.append(COST[c] if c else np.nan)
    return passed / n, np.array(costs)


def argmin_cell(G, cap=None):
    ok = np.isfinite(G) & (True if cap is None else COST <= cap + 1e-9)
    if not np.any(ok):
        return None
    return tuple(np.argwhere(ok)[np.argmin(G[ok])])


def repeats(st, cell, phi):
    """At the chosen D: T per repeat that minimises (noise var + Phi) x (D + T), and s sqrt(D / Phi)."""
    i = cell[0]
    eff = st["effDT"][i]
    j = int(np.nanargmin(eff)) if np.isfinite(eff).any() else None
    s2 = st["var"][i, T_GRID.index(1)]
    t_formula = float(np.sqrt(s2 * D_GRID[i]) / phi) if phi > 0 and np.isfinite(s2) else float("nan")
    return dict(D=D_GRID[i], T=T_GRID[j] if j is not None else float("nan"), s=float(np.sqrt(s2)),
                T_formula=t_formula)


def runs_needed(st, cell, tol, phi):
    """Repeats of the setting needed so that B + Z sqrt((noise var + Phi) / k) <= tol (None if the bias alone is over)."""
    B, v = st["B"][cell], st["var"][cell] + phi ** 2
    if not np.isfinite(B) or B >= tol:
        return None
    return int(np.ceil(v * Z ** 2 / (tol - B) ** 2))


# ---------------------------------------------------------------------------------------
# gate and temperature checks
# ---------------------------------------------------------------------------------------
def pm_mean(x, f, a, b):
    if not x.get("pm") or f not in x["pm"]:
        return float("nan")
    v = np.array(x["pm"][f], float)[int(a):int(b)]
    return float(np.nanmean(v)) if v.size else float("nan")


def gate_rows(runs):
    rows = []
    for x in runs:
        late_a = max(0, int(np.floor(x["T"] - data.LATE_S)))
        ppt = pm_mean(x, "ppt", PPT_FROM, PPT_TO)
        rows.append(dict(tag=x["tag"], kernel=x["kernel"], condition=x["condition"],
                         err=ns.window_mean(x["t"], x["pct"], GATE_D, GATE_D + GATE_T), ppt=ppt,
                         ppt_late=pm_mean(x, "ppt", late_a, x["T"]), power_bound=bool(ppt > ns.PPT_BOUND),
                         socket0=pm_mean(x, "socket_c", 0, 1), socket_late=pm_mean(x, "socket_c", late_a, x["T"]),
                         hbm0=pm_mean(x, "hbm_c", 0, 1), hbm_late=pm_mean(x, "hbm_c", late_a, x["T"])))
    return rows


def temp_slope(runs, f):
    """%/C: slope of the 1 s means (% against each run's late level) against a sampler temperature, from 2 s on,
    every run of the kernel together."""
    xs, ys = [], []
    for x in runs:
        if not x.get("pm") or f not in x["pm"]:
            continue
        n = int(np.floor(x["T"]))
        v1 = ns.bins_on(x["t"], x["pct"], np.arange(0, n + 1e-9, 1.0))
        c = np.array(x["pm"][f], float)[:len(v1)]
        s = np.isfinite(v1) & np.isfinite(c) & (np.arange(len(v1)) >= 2)
        xs.append(c[s])
        ys.append(v1[s])
    if not xs:
        return float("nan"), float("nan")
    xc, yc = np.concatenate(xs), np.concatenate(ys)
    if len(xc) < 10 or np.ptp(xc) < 1.0:
        return float("nan"), float(np.ptp(xc)) if len(xc) else float("nan")
    return float(np.polyfit(xc, yc, 1)[0]), float(np.ptp(xc))


# ---------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------
def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})
    return plt


def save(fig, out, name):
    import matplotlib.pyplot as plt
    fig.savefig(os.path.join(out, name), dpi=95, bbox_inches="tight")
    plt.close(fig)


def grid_axes(ax, title):
    ax.set(xticks=range(len(T_GRID)), yticks=range(len(D_GRID)), xlabel="measure T (s)", ylabel="discard D (s)",
           title=title)
    ax.set_xticklabels([f"{t:g}" for t in T_GRID], fontsize=6)
    ax.set_yticklabels([f"{d:g}" for d in D_GRID], fontsize=6)


def show_grid(ax, G, title, vmax, cmap="RdYlGn_r", log=False, annot=True, vmin=0.0, fmtspec=".2f"):
    from matplotlib.colors import LogNorm
    pos = G[np.isfinite(G) & (G > 0)]
    log = log and pos.size > 1 and pos.max() > pos.min()
    norm = LogNorm(vmin=pos.min(), vmax=pos.max()) if log else None
    if vmax is None:
        vmax = float(pos.max()) if pos.size else 1.0
    im = ax.imshow(G, cmap=cmap, origin="lower", aspect="auto", norm=norm,
                   **({} if log else dict(vmin=vmin, vmax=vmax)))
    if annot:
        for i in range(G.shape[0]):
            for j in range(G.shape[1]):
                if np.isfinite(G[i, j]):
                    ax.text(j, i, format(G[i, j], fmtspec), ha="center", va="center", fontsize=4.5)
    grid_axes(ax, title)
    return im


def fig_traces(plt, R, out):
    fig, axs = plt.subplots(len(R), 2, figsize=(13, 2.4 * len(R)), squeeze=False,
                            gridspec_kw=dict(width_ratios=[2, 1]))
    for (ax, az), (k, runs) in zip(axs, R.items()):
        for x in runs:
            n = int(np.floor(x["T"]))
            v1 = ns.bins_on(x["t"], x["pct"], np.arange(0, n + 1e-9, 1.0))
            tc = np.arange(len(v1)) + 0.5
            for a in (ax, az):
                a.plot(tc, v1, color=CCOL[x["condition"]], lw=0.7, alpha=0.8)
            q = ns.bins_on(x["t"], x["pct"], np.arange(0, min(40.0, np.floor(x["T"])) + 1e-9, 0.25))
            az.plot(np.arange(len(q)) * 0.25 + 0.125, q, color=CCOL[x["condition"]], lw=0.4, alpha=0.5)
        for a in (ax, az):
            a.axhline(0, color="k", lw=0.5)
            for v in (-1, 1):
                a.axhline(v, color="g", lw=0.5, ls=":")
            a.set(ylim=(-2.5, 2.5), ylabel="% against own late level")
        ax.set(title=f"{k}: 1 s means of every run", xlabel="s since the first replay")
        az.set(title=f"{k}: first 40 s (thin: 0.25 s means)", xlabel="s", xlim=(0, 40))
        ax.legend(handles=[plt.Line2D([], [], color=CCOL[c], lw=1.5, label=c) for c in CONDS], fontsize=7,
                  loc="lower right")
    fig.tight_layout()
    save(fig, out, "ss_traces.png")


def fig_conditions(plt, K, out):
    fig, axs = plt.subplots(len(K), len(CONDS), figsize=(4.6 * len(CONDS), 3.6 * len(K)), squeeze=False)
    for row, (k, r) in zip(axs, K.items()):
        for ax, c in zip(row, CONDS):
            b = r["st"]["bias"].get(c)
            if b is None:
                ax.axis("off")
                continue
            n = sum(1 for cc in r["conds"] if cc == c)
            im = show_grid(ax, b, f"{k}, {c}: mean error over {n} runs (%)", 1.5, cmap="RdBu_r", vmin=-1.5)
        fig.colorbar(im, ax=row.tolist(), shrink=0.8)
    save(fig, out, "ss_conditions.png")


def fig_grids_main(plt, K, out):
    cols = 4
    fig, axs = plt.subplots(len(K), cols, figsize=(4.7 * cols, 3.8 * len(K)), squeeze=False)
    for row, (k, r) in zip(axs, K.items()):
        st = r["st"]
        show_grid(row[0], st["B"], f"{k}: bias, max over starts |mean error + shift| (%)", 1.5)
        show_grid(row[1], Z * st["sd"], f"{k}: {Z:g} SD, noise and Phi = {r['phi']:.2f}% (%)", 1.5)
        ax = row[2]
        show_grid(ax, st["W"], f"{k}: worst case, bias + {Z:g} SD (%)", 2.0)
        if np.isfinite(st["W"]).sum() > 3:
            cs = ax.contour(np.ma.masked_invalid(st["W"]), levels=TOLS, colors="k", linewidths=0.6)
            ax.clabel(cs, fmt=lambda v: f"{v:g}%", fontsize=6)
        unc = (r["frac"] > 0.05) & (r["frac"] < 0.95)
        ii, jj = np.nonzero(unc)
        ax.plot(jj, ii, "x", color="0.3", ms=3, mew=0.6, label=f"uncertain at {TOL_MAIN:g}% (bootstrap)")
        for tol, mk in zip(TOLS, "v^so"):
            c = r["cheap"][tol]
            if c:
                ax.plot(c[1], c[0], mk, mfc="none", mec="b", ms=7, mew=1.2, label=f"cheapest within {tol:g}%")
        ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
        show_grid(row[3], st["emax"], f"{k}: largest |error| seen, own late level (%)", 2.0)
    fig.subplots_adjust(hspace=0.45)
    save(fig, out, "ss_grids.png")


def fig_grids_eff(plt, K, out):
    cols = 4
    fig, axs = plt.subplots(len(K), cols, figsize=(4.7 * cols, 3.8 * len(K)), squeeze=False)
    for row, (k, r) in zip(axs, K.items()):
        st = r["st"]
        show_grid(row[0], st["rms"], f"{k}: RMS error over starts (%)", 1.5)
        for ax, key, title in ((row[1], "mseT", "MSE x T"), (row[2], "mseDT", "MSE x (D + T)"),
                               (row[3], "effDT", "(noise var + Phi) x (D + T)")):
            show_grid(ax, st[key], f"{k}: {title} (%^2 s, log colour)", None, log=True, fmtspec=".2g")
            c = argmin_cell(st[key])
            if c:
                ax.plot(c[1], c[0], "o", mfc="none", mec="b", ms=8, mew=1.2)
    save(fig, out, "ss_efficiency.png")


def fig_focus(plt, K, out, k="gemm_pb"):
    """One kernel's bias, 2 SD, worst case and MSE x T side by side, with each row's least MSE x T."""
    if k not in K:
        return
    r, st = K[k], K[k]["st"]
    fig, axs = plt.subplots(1, 4, figsize=(22, 5.6))
    show_grid(axs[0], st["B"], "1. Bias: worst start |mean error + shift| (%)", 1.5)
    show_grid(axs[1], Z * st["sd"], f"2. {Z:g} SD: noise and Phi (%)", 1.5)
    show_grid(axs[2], st["W"], f"3. Worst case = bias + {Z:g} SD (%)", 2.0)
    if np.isfinite(st["W"]).sum() > 3:
        cs = axs[2].contour(np.ma.masked_invalid(st["W"]), levels=TOLS, colors="k", linewidths=0.8)
        axs[2].clabel(cs, fmt=lambda v: f"{v:g}%", fontsize=7)
    c = r["cheap"][TOL_MAIN]
    if c:
        axs[2].plot(c[1], c[0], "s", mfc="none", mec="b", ms=11, mew=1.6, label=f"cheapest within {TOL_MAIN:g}%")
        axs[2].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    show_grid(axs[3], st["mseT"], "4. MSE x T (%^2 s, log colour); o: each row's least", None, log=True, fmtspec=".2g")
    for i in range(len(D_GRID)):
        if np.isfinite(st["mseT"][i]).any():
            axs[3].plot(int(np.nanargmin(st["mseT"][i])), i, "o", mfc="none", mec="b", ms=9, mew=1.4)
    n = {c: sum(1 for cc in r["conds"] if cc == c) for c in CONDS}
    fig.suptitle(f"{k}: every setting 'discard D, then measure T', runs: "
                 + ", ".join(f"{v} {c}" for c, v in n.items()), y=1.02)
    save(fig, out, f"ss_focus_{k}.png")


def fig_cost(plt, K, out):
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.8 / max(1, len(K))
    top = 2 * CAP_S
    for n, (k, r) in enumerate(K.items()):
        for i, tol in enumerate(TOLS_CURVE):
            c = cheapest(r["st"]["W"], tol, cap=np.inf)
            x = i + (n - (len(K) - 1) / 2) * w
            if c is None:
                ax.text(x, 0.5, "none", rotation=90, ha="center", va="bottom", fontsize=6, color=f"C{n}")
                continue
            d, t = D_GRID[c[0]], T_GRID[c[1]]
            ax.bar(x, min(d, top), w, color=f"C{n}", alpha=0.4, edgecolor=f"C{n}")
            ax.bar(x, min(t, top - min(d, top)), w, bottom=min(d, top), color=f"C{n}", edgecolor=f"C{n}")
            ax.text(x, min(d + t, top) + 0.5, f"{d:g}+{t:g}", rotation=90, ha="center", va="bottom", fontsize=5.5)
    ax.axhline(CAP_S, color="r", ls="--", lw=0.8)
    handles = [Patch(color=f"C{n}", label=k) for n, k in enumerate(K)] + \
              [Patch(facecolor="0.6", alpha=0.4, label="discard D"), Patch(facecolor="0.3", label="measure T"),
               plt.Line2D([], [], color="r", ls="--", lw=0.8, label=f"cap {CAP_S:g} s")]
    ax.set(xticks=range(len(TOLS_CURVE)), xticklabels=[f"{t:g}%" for t in TOLS_CURVE], xlabel="tolerance",
           ylabel="cheapest D + T (s)", ylim=(0, top + 12),
           title="What each tolerance costs: the cheapest setting with bias + 2 SD within it, every starting state "
                 f"(bars cut at {top:g} s; labels: D + T)")
    ax.legend(handles=handles, fontsize=7, ncol=4, loc="upper right")
    save(fig, out, "ss_cost.png")


def fig_rms_T(plt, K, out):
    fig, axs = plt.subplots(1, len(K), figsize=(3.6 * len(K), 3.2), squeeze=False)
    for ax, (k, r) in zip(axs[0], K.items()):
        c = r["cheap"][TOL_MAIN] or best_within(r["st"]["W"])
        if c is None:
            ax.axis("off")
            continue
        i = c[0]
        st = r["st"]
        T = np.array(T_GRID)
        ax.loglog(T, st["rms"][i], "o-", ms=3, label="RMS error")
        ax.loglog(T, np.sqrt(st["var"][i]), "s-", ms=3, label="noise SD")
        ax.loglog(T, st["sd"][i], "^-", ms=3, label="noise and Phi")
        j0 = np.nanargmax(np.isfinite(st["var"][i]))
        ref = np.sqrt(st["var"][i, j0]) * np.sqrt(T[j0] / T)
        ax.loglog(T, ref, "k--", lw=0.7, label="slope -1/2")
        ax.axvline(33.4, color="0.6", ls=":", lw=0.7)
        ax.set(title=f"{k}, discard {D_GRID[i]:g} s", xlabel="measure T (s)", ylabel="%")
        ax.legend(fontsize=6)
    fig.tight_layout()
    save(fig, out, "ss_rms_T.png")


# ---------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------
def fmt(v, spec=".2f"):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, spec)


def md_table(header, rows):
    L = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return L + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def cell_txt(st, c):
    if c is None:
        return ["none"] + ["-"] * 5
    return [f"{D_GRID[c[0]]:g} s + {T_GRID[c[1]]:g} s = {COST[c]:g} s", fmt(st["B"][c]), fmt(Z * st["sd"][c]),
            fmt(st["W"][c]), fmt(st["emax"][c]), fmt(st["rms"][c])]


def group_W(K, ks):
    Ws = [K[k]["st"]["W"] for k in ks if k in K]
    return np.nanmax(np.array(Ws), axis=0) if Ws else None


def report(R, K, gates, slopes, out, src):
    L = ["# How long to discard and measure when the starting state is not known", "",
         f"Runs: `{src}` (mre/stop_startstate.py). Each kernel from three starting states: **cold** (idle until the "
         "socket stops cooling), **hot0** (180 s of gemm_pb, the kernel queued straight behind it) and **hot60** "
         "(the same, then 60 s idle). Every setting \"discard D s, then average T s\" is scored against each run's "
         f"own late level (the mean of its last {data.LATE_S:g} s).", "",
         "- **Bias**: the largest |mean error| over the starting states (the part that repeats; only a longer discard "
         "reduces it), plus the starting state's reference shift where it is significant (below).",
         "- **Noise**: the spread of the errors around each starting state's mean, pooled over the starting states, plus "
         "Phi, the SD of one result between runs (allocation, process), which no run can see against its own level. "
         "Phi is the spread of these runs' late levels within each starting state, pooled: each run is a new process "
         "with the per-tensor ring that the procedure uses.",
         f"- **Worst case**: bias + {Z:g} SD. The cheapest setting is the least D + T with the worst case within the "
         f"tolerance, at most {CAP_S:g} s, with a discard of at least {MIN_D:g} s: after idle the first ~50 ms run "
         "5 to 25% slow, which in a window from 0 s can cancel a cold start's fast phase by chance.", ""]
    L += ["## Runs", ""]
    L += md_table(["kernel"] + CONDS + ["late level us", "Phi % (df)", "earlier Phi % (source)"],
                  [[k] + [str(sum(1 for x in runs if x["condition"] == c)) for c in CONDS]
                   + [f"{np.mean([x['late'] for x in runs]):.3f}", f"{K[k]['phi']:.3f} ({K[k]['phi_df']})",
                      f"{fmt(K[k]['phi_earlier'][0], '.3f')} ({K[k]['phi_earlier'][1]})"] for k, runs in R.items()])
    L += ["", "**The reference shift.** A run's own late level is the mean of its last minute, after 300 s (gemm_pb, "
          "read64) or 180 s of the kernel; a hot0 run had 180 s of gemm_pb before that. The mean late level of each "
          "starting state against hot0's, with its standard error from Phi; shifts that pass a two-sided t test at 5% "
          "are added to that state's bias.", ""]
    L += md_table(["kernel"] + [f"{c} against hot0 %" for c in CONDS if c != "hot0"],
                  [[k] + [f"{v['shift']:+.3f} ± {v['se']:.3f}{' (added)' if v['significant'] else ''}"
                          for c, v in K[k]["lshift"].items() if c != "hot0"] for k in K])
    L += ["", "![Every run](ss_traces.png)", "",
          "*Each run's 1 s means against its own late level (left) and its first 40 s with 0.25 s means (right). "
          "Blue: cold, red: hot0, orange: hot60. Dotted: ±1%.*", ""]

    L += ["## The cheapest setting per tolerance", ""]
    for k, r in K.items():
        st = r["st"]
        L += [f"**{k}**", ""]
        rows = []
        for tol in TOLS:
            c = r["cheap"][tol]
            fx = r["fixed"][tol]
            rows.append([f"{tol:g}%"] + cell_txt(st, c)
                        + [f"{D_GRID[fx[0]]:g} s + {T_GRID[fx[1]]:g} s = {COST[fx]:g} s" if fx else "none"])
        L += md_table(["tolerance", "cheapest within the cap", "bias %", f"{Z:g} SD %", "worst case %",
                       "largest seen %", "RMS %", "with bias <= tol / 3"], rows)
        lo, hi = np.nanpercentile(r["boot_costs"], [5, 95]) if np.isfinite(r["boot_costs"]).any() else (np.nan, np.nan)
        miss = np.mean(~np.isfinite(r["boot_costs"]))
        L += ["", f"Bootstrap over runs at {TOL_MAIN:g}%: the cheapest D + T is {fmt(lo, 'g')} to {fmt(hi, 'g')} s "
              f"(5 to 95%); {100 * miss:.0f}% of resamples find nothing within the cap.", ""]

    L += ["## One setting for each kind of kernel", "",
          "The firmware check decides the kind: power-bound when the kernel is at the power limit for more than half "
          f"the firmware ticks over {PPT_FROM} to {PPT_TO} s. A setting for a group must hold for every kernel in it "
          "(the worst case is the largest over the kernels).", ""]
    rows = []
    for name, ks in (("power-bound", [k for k in PB if k in K]), ("not power-bound", NOT_PB),
                     ("not power-bound, without read64", [k for k in NOT_PB if k != "read64"])):
        G = group_W(K, ks)
        if G is None:
            continue
        for tol in TOLS:
            c = cheapest(G, tol)
            rows.append([name, f"{tol:g}%", f"{D_GRID[c[0]]:g} s + {T_GRID[c[1]]:g} s = {COST[c]:g} s" if c else
                         "none within the cap", fmt(G[c]) if c else fmt(G[best_within(G)]) if best_within(G) else "-"])
    L += md_table(["kind", "tolerance", "cheapest setting", "worst case % (or the best within the cap)"], rows)

    L += ["", "![Grids](ss_grids.png)", "",
          "*Per kernel: the bias, the noise (2 SD, with Phi), the worst case with contours at each tolerance and the "
          f"cheapest setting on each (x: cells whose bootstrap interval crosses {TOL_MAIN:g}%), and the largest error "
          "seen against each run's own late level.*", "",
          "![Each starting state](ss_conditions.png)", "",
          "*The mean error of each starting state (signed: negative is faster than the late level).*", "",
          "![Cost](ss_cost.png)", ""]

    L += ["## When one run is not enough: repeats", "",
          "k runs of the same setting (each a new process) divide the noise variance, Phi included, by k, but not the "
          "bias. The variance x cost of one run is the same for any k, so the best run to repeat minimises "
          "(noise var + Phi) x (D + T); with independent noise of SD s per 1 s and floor Phi, T = s sqrt(D / Phi). "
          "The original rule, least MSE x T, is shown next to it.", ""]
    rows = []
    for k, r in K.items():
        st = r["st"]
        c = r["cheap"][TOL_MAIN] or best_within(st["W"])
        rp = repeats(st, c, r["phi"]) if c else None
        mt, mdt = argmin_cell(st["mseT"]), argmin_cell(st["mseDT"])
        need = {tol: runs_needed(st, c, tol, r["phi"]) if c else None for tol in (0.25, 0.5)}
        rows.append([k, f"{rp['D']:g} s" if rp else "-", f"{fmt(rp['T'], 'g')} s" if rp else "-",
                     f"{fmt(rp['T_formula'], '.1f')} s (s = {fmt(rp['s'])}%)" if rp else "-",
                     f"{D_GRID[mt[0]]:g} + {T_GRID[mt[1]]:g} s, worst {fmt(st['W'][mt])}%" if mt else "-",
                     f"{D_GRID[mdt[0]]:g} + {T_GRID[mdt[1]]:g} s, worst {fmt(st['W'][mdt])}%" if mdt else "-",
                     " / ".join(str(need[t]) if need[t] else "bias over" for t in (0.25, 0.5))])
    L += md_table(["kernel", f"D (cheapest at {TOL_MAIN:g}%)", "T per repeat, measured", "T = s sqrt(D / Phi)",
                   "least MSE x T", "least MSE x (D + T)", "runs of that setting for 0.25 / 0.5%"], rows)
    L += ["", "![Efficiency](ss_efficiency.png)", "", "![RMS against T](ss_rms_T.png)", ""]

    L += ["## Does the firmware check pick the right kernels?", "",
          f"Per run: the error of the short setting ({GATE_D:g} s + {GATE_T:g} s), the share of firmware ticks at the "
          f"power limit over {PPT_FROM} to {PPT_TO} s and in the late window, and the socket and hottest HBM stack "
          "temperatures over the first second and the late window.", ""]
    L += md_table(["run", "error %", f"PPT {PPT_FROM}-{PPT_TO} s", "PPT late", "check says", "socket C start / late",
                   "HBM C start / late"],
                  [[g["tag"], fmt(g["err"], "+.2f"), fmt(g["ppt"]), fmt(g["ppt_late"]),
                    "power-bound" if g["power_bound"] else "not", f"{fmt(g['socket0'], '.1f')} / {fmt(g['socket_late'], '.1f')}",
                    f"{fmt(g['hbm0'], '.1f')} / {fmt(g['hbm_late'], '.1f')}"] for g in gates])
    L += ["", "Slope of the 1 s means against temperature, every run of a kernel together from 2 s on:", ""]
    L += md_table(["kernel", "%/C against socket (range C)", "%/C against hottest HBM (range C)"],
                  [[k, f"{fmt(s['socket'][0], '+.3f')} ({fmt(s['socket'][1], '.1f')})",
                    f"{fmt(s['hbm'][0], '+.3f')} ({fmt(s['hbm'][1], '.1f')})"] for k, s in slopes.items()])
    L += ["", "## Reproducing", "", "From `projects/benchmarking/mres/`: `python3 start_state.py` (CPU only)."]
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    return txt


def to_json(K, gates, slopes):
    out = dict(D=D_GRID, T=T_GRID, Z=Z, cap_s=CAP_S, kernels={}, gates=gates, slopes=slopes)
    nan = lambda a: np.where(np.isfinite(a), np.round(a, 4), None).tolist()
    for k, r in K.items():
        st = r["st"]
        out["kernels"][k] = dict(phi=r["phi"], phi_df=r["phi_df"], phi_earlier=r["phi_earlier"], late_shift=r["lshift"],
                                 cheapest={str(t): ([D_GRID[c[0]], T_GRID[c[1]]] if c else None)
                                           for t, c in r["cheap"].items()},
                                 fixed={str(t): ([D_GRID[c[0]], T_GRID[c[1]]] if c else None)
                                        for t, c in r["fixed"].items()},
                                 B=nan(st["B"]), sd=nan(st["sd"]), W=nan(st["W"]), emax=nan(st["emax"]),
                                 rms=nan(st["rms"]), bias={c: nan(v) for c, v in st["bias"].items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC, help="run directory, under mre/results/stop or absolute")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--late", type=float, default=data.LATE_S, help="late window (s): the reference level")
    a = ap.parse_args()
    data.LATE_S = a.late
    os.makedirs(a.out, exist_ok=True)
    runs = load_runs(a.src)
    R = {k: [x for x in runs if x["kernel"] == k] for k in KERNELS if any(x["kernel"] == k for x in runs)}
    rng = np.random.default_rng(1)
    K = {}
    for k, rs in R.items():
        phi, phi_df, lshift = late_levels(rs)
        phi = phi if np.isfinite(phi) else 0.0
        shift = {c: v["shift"] for c, v in lshift.items() if v["significant"]}
        Es, conds = [x["E"] for x in rs], [x["condition"] for x in rs]
        st = stats(Es, conds, phi, shift)
        frac, costs = boot(Es, conds, phi, shift, TOL_MAIN, rng)
        K[k] = dict(st=st, phi=phi, phi_df=phi_df, phi_earlier=earlier_phi(k), lshift=lshift, shift=shift,
                    conds=conds, frac=frac, boot_costs=costs,
                    cheap={t: cheapest(st["W"], t) for t in TOLS}, fixed={t: fixed_split(st, t) for t in TOLS})
    gates = gate_rows(runs)
    slopes = {k: dict(socket=temp_slope(rs, "socket_c"), hbm=temp_slope(rs, "hbm_c")) for k, rs in R.items()}
    plt = plt_()
    fig_traces(plt, R, a.out)
    fig_conditions(plt, K, a.out)
    fig_grids_main(plt, K, a.out)
    fig_grids_eff(plt, K, a.out)
    fig_focus(plt, K, a.out, next((k for k in PB if k in K), "gemm_pb"))
    fig_cost(plt, K, a.out)
    fig_rms_T(plt, K, a.out)
    print(report(R, K, gates, slopes, a.out, a.src))
    with open(os.path.join(a.out, "numbers.json"), "w") as f:
        json.dump(to_json(K, gates, slopes), f, indent=1)


if __name__ == "__main__":
    main()
