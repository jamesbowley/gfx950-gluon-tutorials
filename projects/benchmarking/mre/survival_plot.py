"""Figures and tables of the survival study (results/mi355x/survival/):

  fig1_method.png      the dispatch sequence and the gap
  fig2_survival.png    miss fraction against gap: read once, twice, three times; write and .cs filler;
                       LRU and random replacement; the best-fitting policy
  fig3_collapse.png    R = 16 to 128 MiB and N = 2 to 4 on one gap axis; the one-kernel design
  fig4_kernels.png     the GEMM and ring cases at their shortest gap (N - 1) D
  fig5_rings.png       read-ring HBM/D, measured against predicted from the survival curve
  fig6_probe_time.png  probe kernel time against gap
  summary.md           the numbers behind them, the L2 check, the policy fit and the sets rule

    python survival_plot.py --dir results/mi355x/survival
"""

import argparse
import collections
import glob
import json
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import survival_data

L = 256
ZONE = dict(color="0.93", zorder=0)
COL = {1: "C0", 2: "C3", 3: "C2"}


def interp(curve, g):
    xs, ys = zip(*[(c[0], c[1]) for c in curve])
    return float(np.interp(g, xs, ys, left=ys[0], right=ys[-1]))


def cold_gap(curve, tol=0.01):
    """Smallest measured gap from which every point is within tol of fully cold."""
    g_cold = None
    for g, m, *_ in reversed(curve):
        if m < 1 - tol:
            break
        g_cold = g
    return g_cold


def last_hot(curve, tol=0.01):
    g_hot = None
    for g, m, *_ in curve:
        if m > tol:
            break
        g_hot = g
    return g_hot


def lru_line(ax, lo=100, hi=660):
    ax.plot([lo, L, L, hi], [0, 0, 1, 1], color="0.3", ls="--", lw=1.2, label="LRU, 256 MiB (the sizing rule's model)")


ZONE_HI = 384  # once-read probe fully cold from here, whatever the history


def deco(ax, title=None):
    ax.axvspan(L, ZONE_HI, **ZONE)
    ax.axvline(L, color="0.5", lw=0.8)
    ax.text(L + 3, 0.5, "Infinity Cache\n256 MiB", fontsize=8, color="0.35", va="center")
    ax.set_xlabel("gap: distinct data through the cache between two uses (MiB)")
    ax.set_ylabel("fraction of the probe read from HBM")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.3)
    if title:
        ax.set_title(title, fontsize=10)


def errbar(ax, curve, **kw):
    g = [c[0] for c in curve]
    m = [c[1] for c in curve]
    lo = [c[1] - c[2] for c in curve]
    hi = [c[3] - c[1] for c in curve]
    ax.errorbar(g, m, yerr=[lo, hi], capsize=2, ms=4, lw=1.2, **kw)


def fig_method(d):
    fig, ax = plt.subplots(figsize=(11, 2.8))
    seq = [("probe\nset A", "C0"), ("filler\nW MiB", "0.75"), ("probe\nset B", "C1"), ("filler\nW MiB", "0.75"),
           ("probe\nset A", "C0"), ("filler\nW MiB", "0.75"), ("probe\nset B", "C1")]
    x = 0
    pos = []
    for lab, c in seq:
        w = 1.0 if "probe" in lab else 1.4
        ax.add_patch(plt.Rectangle((x, 0), w, 1, color=c, alpha=0.8 if c != "0.75" else 0.6))
        ax.text(x + w / 2, 0.5, lab, ha="center", va="center", fontsize=9, color="white" if c != "0.75" else "black")
        pos.append((x, w))
        x += w + 0.08
    x0 = pos[0][0] + 0.6 * pos[0][1]
    x1 = pos[4][0] + 0.6 * pos[4][1]
    ax.annotate("", xy=(x1, 1.25), xytext=(x0, 1.25), arrowprops=dict(arrowstyle="<->", lw=1.3))
    ax.text((x0 + x1) / 2, 1.38, "gap = N x (R + W) for every line of set A (here N = 2)", ha="center", fontsize=10)
    ax.plot([x0, x0], [0.6, 1.25], color="k", lw=0.8, ls=":")
    ax.plot([x1, x1], [0.6, 1.25], color="k", lw=0.8, ls=":")
    ax.text(x + 0.1, 0.5, "...", fontsize=14, va="center")
    ax.set_xlim(-0.2, x + 0.6)
    ax.set_ylim(-0.25, 1.6)
    ax.axis("off")
    ax.set_title("Probe kernels read N sets of R MiB in turn; a filler kernel after each streams W MiB that is never "
                 "reused. W sets the gap.", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig1_method.png"), dpi=130)
    plt.close(fig)


def fig_survival(d, cur, fit):
    fig, ax = plt.subplots(figsize=(10, 6))
    lru_line(ax)
    if fit and "random" in fit["curves"]:
        c = fit["curves"]["random"].get("64,2,1")
        if c:
            ax.plot([x[0] for x in c], [x[1] for x in c], color="0.5", ls=":", lw=1.2,
                    label="random replacement (simulated)")
    for reuse, lab in ((1, "probe read once per visit"), (2, "read twice (re-read from another XCD)"),
                       (3, "read three times")):
        c = cur.get(("read", 64.0, 2, reuse))
        if c:
            errbar(ax, c, fmt="o-", color=COL[reuse], label=lab)
    for kind, fmt, lab in (("write", "s", "filler written (default stores)"), ("write_cs", "D", "filler written with .cs stores")):
        c = cur.get((kind, 64.0, 2, 1))
        if c:
            ax.plot([x[0] for x in c], [x[1] for x in c], fmt, mfc="none", color="k", ms=7, label=lab)
    deco(ax, "The Infinity Cache is not a 256 MiB LRU: R = 64 MiB, N = 2 (bars: range over 7 processes)")
    ax.legend(fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.38), framealpha=0.95)
    ax.set_xlim(110, 660)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig2_survival.png"), dpi=130)
    plt.close(fig)


def fig_model(d, cur, hy, fit):
    """Measured (with the hysteresis pair) against the two best SRRIP variants: hashed and linear set index."""
    if not fit:
        return []
    import policy_sim
    picks = []
    for index in ("hash", "linear"):
        r = next((r for r in fit["ranking"] if r["cfg"]["index"] == index), None)
        if r:
            picks.append(r)
    grid = sorted(set(list(range(240, 401, 4)) + [416, 448, 480, 512, 576, 640]))
    fig, axs = plt.subplots(1, len(picks), figsize=(7.5 * len(picks), 5.5), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, r in zip(axs, picks):
        lru_line(ax, lo=240)
        for reuse in (1, 2, 3):
            c = cur.get(("read", 64.0, 2, reuse))
            if c:
                ax.plot([x[0] for x in c], [x[1] for x in c], "o", color=COL[reuse], ms=4,
                        label=f"measured, read {reuse}x")
            band = [(g, *policy_sim.predict_band(r["cfg"], 64, 2, reuse, g)) for g in grid]
            g = [b[0] for b in band]
            ax.fill_between(g, [min(b[1], b[2]) for b in band], [max(b[1], b[2]) for b in band], color=COL[reuse],
                            alpha=0.25, lw=0)
            ax.plot(g, [b[1] for b in band], "-", color=COL[reuse], lw=1.4 if reuse == 2 else 1,
                    label=f"simulated, read {reuse}x (cold start)" + (" (2x and 3x coincide)" if reuse == 3 else ""))
            if reuse == 1:
                ax.plot(g, [b[2] for b in band], "--", color=COL[reuse], lw=1, label="simulated, read 1x (hot start)")
        for ((kind, prime), rr, n, reuse), c in (hy or {}).items():
            if reuse == 1:
                ax.plot([x[0] for x in c], [x[1] for x in c], "s" if prime > 200 else "^", mfc="none", color="k",
                        ms=6, label=f"measured, read 1x, after a {'cold' if prime > 200 else 'hot'} state")
        deco(ax, f"{r['name']}: RMS error {r['rmse']:.3f} over all {len(fit['targets'])} measured points")
        ax.set_xlim(240, 660)
    axs[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("The best-fitting policy, with a hashed (left) and a linear (right) set index: static RRIP, 2-bit, "
                 "new lines inserted at RRPV 1, hits promoted to 0 (R = 64 MiB, N = 2)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig2c_model.png"), dpi=120)
    plt.close(fig)
    return picks


def fig_hysteresis(d, pts):
    hy = survival_data.curves([p for p in pts if p["kind"] == "read"], primed=True)
    if not hy:
        return None
    fig, ax = plt.subplots(figsize=(10, 5.5))
    lru_line(ax)
    for ((kind, prime), r, n, reuse), c in sorted(hy.items()):
        hot = prime < 200
        extra = " (identical after either)" if reuse == 2 else ""
        errbar(ax, c, fmt=("o-" if hot else "s--"), color=COL[reuse], mfc=None if hot else "none",
               label=f"read {'once' if reuse == 1 else 'twice'}, right after {'a hot' if hot else 'a cold'} "
                     f"state (gap {prime:g} MiB){extra}")
    deco(ax, "Hysteresis: the same gap, measured after 0.5 s at a gap that fits (128 MiB) or one that "
             "does not (640 MiB)")
    ax.set_xlim(240, 420)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig2b_hysteresis.png"), dpi=130)
    plt.close(fig)
    return hy


def xcheck_curve(d):
    acc = collections.defaultdict(list)
    for f in glob.glob(os.path.join(d, "xcheck", "p*", "rows.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r.get("probe_miss") is not None:
                acc[r["sets"] * (r["r_mib"] + r["w_mib"])].append(r["probe_miss"])
    return [(g, float(np.mean(v)), float(np.min(v)), float(np.max(v)), len(v)) for g, v in sorted(acc.items())]


def fig_collapse(d, cur):
    fig, ax = plt.subplots(figsize=(10, 6))
    lru_line(ax)
    styles = {(16.0, 2): ("C4", "v"), (32.0, 2): ("C1", "s"), (64.0, 2): ("C0", "o"), (128.0, 2): ("C5", "^"),
              (64.0, 3): ("C2", "P"), (64.0, 4): ("C6", "X")}
    for (r, n), (c, m) in styles.items():
        cv = cur.get(("read", r, n, 1))
        if cv:
            errbar(ax, cv, fmt=m + "-", color=c, label=f"R = {r:g} MiB, N = {n}")
    xc = xcheck_curve(d)
    if xc:
        errbar(ax, xc, fmt="x--", color="0.4", label="R = 64, N = 2, probe and filler in one kernel (pilot design)")
    deco(ax, "Probe read once: different probe sizes and set counts against the same gap axis")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(110, 660)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig3_collapse.png"), dpi=130)
    plt.close(fig)
    return xc


def gemm_points(d):
    """Bridge reruns: per case, per sets: HBM/D per process, relative to the case's cold level."""
    out = {}
    for f in glob.glob(os.path.join(d, "bridge", "rows_*.jsonl")):
        case = re.match(r"rows_.*?_n\d+_(.*)_p\d+\.jsonl", os.path.basename(f)).group(1)
        for l in open(f):
            r = json.loads(l)
            out.setdefault(case, {}).setdefault(r["sets"], []).append((r["hbm_over_d"], r["d_mib"]))
    res = {}
    for case, bys in out.items():
        cold = np.mean([h for h, _ in bys[max(bys)]])
        res[case] = dict(d_mib=bys[max(bys)][0][1], cold=float(cold),
                         sets={n: [h / cold for h, _ in v] for n, v in sorted(bys.items())})
    return res


GEMM_LABEL = {"skinny_k256": "skinny K = 256 (B read once)", "skinny_k512": "skinny K = 512 (B read once)",
              "square_k1024": "square 4096, K = 1024 (re-read)", "square2048_k15360": "square 2048, K = 15360 (re-read)",
              "aiter256x128_k8192": "AITER 256x128, 4096x4096x8192 (re-read)"}


def ring_rows():
    """Mean HBM/D per (D, order, r): the original sweep and the survival study's boundary checks."""
    rows = []
    for f in glob.glob("results/rotating/read/rows_read_d*.jsonl") + glob.glob(
            "results/mi355x/survival/ring_check/rows_read_d*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r.get("lhint") == "default" and r.get("hbm_over_d") is not None:
                rows.append(r)
    agg = collections.defaultdict(list)
    for r in rows:
        agg[(round(r["d_mib"]), r["order"], r["r"])].append(r["hbm_over_d"])
    return {k: float(np.mean(v)) for k, v in agg.items()}


def ring_predict(curve, d, r, order):
    """Mean miss over the ring's gaps: forward = footprint; alternating = uniform over [(r-1) D, r D]."""
    if order == "fwd":
        return interp(curve, r * d)
    gs = np.linspace((r - 1) * d, r * d, 64)
    return float(np.mean([interp(curve, g) for g in gs]))


FLOOR = 1e-3  # plotted floor of the still-cached fraction (the HBM counter resolves about 0.1%)


def fig_kernels(d, cur, gem, rings):
    """Still-cached fraction = 1 - (HBM/D) / (cold level), on a log axis, at the rotation's shortest gap."""
    fig, ax = plt.subplots(figsize=(10, 6))
    cached = lambda h: max(FLOOR, 1 - h)
    mk = dict(zip(sorted(GEMM_LABEL), ("D", "v", "s", "^", "o")))
    for i, (case, g) in enumerate(sorted(gem.items())):
        xs, ys, lo, hi = [], [], [], []
        for n, v in g["sets"].items():
            gap = (n - 1) * g["d_mib"]
            if gap < 200:
                continue
            c = [cached(x) for x in v]
            xs.append(gap)
            ys.append(np.mean(c))
            lo.append(np.mean(c) - min(c))
            hi.append(max(c) - np.mean(c))
        rule = math.ceil(L / g["d_mib"]) + 1
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=mk.get(case, "o") + "-", color=f"C{i}", ms=6, capsize=3,
                    label=f"{GEMM_LABEL.get(case, case)}, D = {g['d_mib']:.0f} MiB (old rule: {rule} sets, "
                          f"512 MiB rule: {gap_rule(g['d_mib'])})")
        if rule in g["sets"]:
            ax.plot([(rule - 1) * g["d_mib"]], [np.mean([cached(x) for x in g["sets"][rule]])], "o", ms=14,
                    mfc="none", color=f"C{i}")
    xs = [((r - 1) * dd, cached(h)) for (dd, o, r), h in rings.items()
          if o == "alt" and r == int(r) and 200 < (r - 1) * dd < 700]
    if xs:
        ax.plot(*zip(*xs), "k+", ms=8, label="read rings, alternating order, whole sets")
    ax.axvspan(L, ZONE_HI, **ZONE)
    ax.axvline(L, color="0.5", lw=0.8)
    ax.axvline(GAP_RULE, color="k", lw=1.2, ls="--")
    ax.text(GAP_RULE + 4, 0.0022, "512 MiB rule", fontsize=8)
    ax.axhline(0.005, color="0.5", lw=0.8, ls=":")
    ax.text(652, 0.0057, "0.5%", fontsize=8, color="0.4")
    ax.set_yscale("log")
    ax.set_xlabel("shortest gap of the rotation, (N - 1) x D (MiB)")
    ax.set_ylabel("fraction still served from cache, 1 - (HBM/D) / cold level")
    ax.set_title("Real kernels at their shortest gap: the old rule's set count, ceil(L/D) + 1 (circled), lands in "
                 "the zone, where 1-4% stays cached\n(bars: range over 5 processes; points at 0.1% are at or below "
                 "what the HBM counter resolves)", fontsize=9)
    ax.set_xlim(200, 680)
    ax.set_ylim(FLOOR * 0.8, 0.5)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig4_kernels.png"), dpi=130)
    plt.close(fig)


def fig_rings(d, cur, rings, sim_rings):
    c1 = cur.get(("read", 64.0, 2, 1))
    ds = [64, 100, 128, 256]
    fig, axs = plt.subplots(2, len(ds), figsize=(15, 6.5), sharey=True)
    out = []
    for row, order in enumerate(("fwd", "alt")):
        for k, dd in enumerate(ds):
            ax = axs[row][k]
            pts = sorted((r, h) for (d_, o, r), h in rings.items() if d_ == dd and o == order)
            if not pts:
                continue
            rs = [p[0] for p in pts]
            ax.plot(rs, [p[1] for p in pts], "ko", ms=4, label="measured")
            pred = [ring_predict(c1, dd, r, order) for r in rs]
            ax.plot(rs, pred, "-", color="C0", label="predicted from the survival curve")
            out += [dict(d_mib=dd, order=order, r=r, measured=h, predicted=p) for (r, h), p in zip(pts, pred)]
            if sim_rings:
                sp = sorted((x["r"], x["miss"]) for x in sim_rings if x["d_mib"] == dd and x["order"] == order)
                if sp:
                    ax.plot(*zip(*sp), "--", color="C3", lw=1, label="best-fitting policy, simulated")
            ax.axvline(L / dd, color="0.5", lw=0.8)
            if order == "alt":
                ax.axvline(L / dd + 1, color="0.5", lw=0.8, ls=":")
            ax.set_title(f"D = {dd} MiB, {'forward' if order == 'fwd' else 'alternating'}", fontsize=9)
            ax.set_xlim(0.9, min(8.2, 3 * L / dd + 1))
            ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel("sets r (ring footprint / D)")
            if k == 0:
                ax.set_ylabel("HBM / D")
    axs[0][0].legend(fontsize=7)
    fig.suptitle("Read rings (rot_read.py): measured against predicted from the probe's survival curve "
                 "(solid line: footprint = 256 MiB; dotted: (r - 1) D = 256 MiB)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig5_rings.png"), dpi=120)
    plt.close(fig)
    return out


def fig_probe_time(d, pts):
    acc = collections.defaultdict(list)
    for p in pts:
        if p["kind"] != "read" or p["r_mib"] != 64 or p["sets"] != 2 or not p.get("trace_pos_us"):
            continue
        pos = p["trace_pos_us"]
        probe = pos[0::2] if p["w_mib"] else pos
        acc[(p["reuse"], p["gap_mib"])].append(float(np.median(probe)))
    if not acc:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for reuse in (1, 2, 3):
        g = sorted((k[1], np.mean(v)) for k, v in acc.items() if k[0] == reuse)
        if g:
            ax.plot(*zip(*g), "o-", color=COL[reuse], ms=3, label=f"probe read {reuse}x per dispatch")
    ax.axvspan(L, ZONE_HI, **ZONE)
    ax.axvline(L, color="0.5", lw=0.8)
    ax.set_xlabel("gap (MiB)")
    ax.set_ylabel("probe kernel time (us, median)")
    ax.set_title("What it costs: time of the 64 MiB probe kernel against gap", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig6_probe_time.png"), dpi=130)
    plt.close(fig)


MIX_LABEL = {"32,16,16": "A 32 (read 3x), B 16 (read once), C 16 (written)",
             "16,0,48": "A 16 (read 3x), C 48 (written)",
             "48,16,0": "A 48 (read 3x), B 16 (read once)",
             "0,64,0": "B 64 only (read once)",
             "64,0,0": "A 64 only (read 3x)",
             "4,30,30": "A 4 (read 3x), B 30 (read once), C 30 (written)",
             "4,60,0": "A 4 (read 3x), B 60 (read once)"}


def mixed(d):
    """mixed_rotation.py: per (mix, order, sets, gap): fraction still cached and A's miss fraction."""
    rows = []
    for f in glob.glob(os.path.join(d, "mixed", "rows_*.jsonl")) + glob.glob(os.path.join(d, "mixed_small_a", "rows_*.jsonl")):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    if not rows:
        return {}
    floor = {t: np.mean([r["hbm_visit"] for r in rows if r["tag"] == t and r["order"] == "floor"])
             for t in {r["tag"] for r in rows}}
    acc = collections.defaultdict(list)
    for r in rows:
        if r["order"] == "floor":
            continue
        hb = r["hbm_visit"] - floor[r["tag"]] * r["kernels_per_visit"]
        cached = 1 - hb / (r["d_mib"] * 2**20)
        a_miss = ((hb - (r["b_mib"] + r["c_mib"]) * 2**20) / (r["a_mib"] * 2**20)
                  if r["a_mib"] and r["gap_mib"] >= ZONE_HI else None)
        acc[(r["mix"], r["order"], r["sets"], r["gap_mib"])].append((cached, a_miss))
    return {k: dict(cached=[v[0] for v in vs], a_miss=[v[1] for v in vs if v[1] is not None]) for k, vs in acc.items()}


def fig_mixed(d, mx):
    if not mx:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, mix in enumerate(MIX_LABEL):
        for order, ls in (("a_first", "-"), ("a_last", "--")):
            pts = sorted((k[3], v["cached"]) for k, v in mx.items() if k[0] == mix and k[1] == order)
            if not pts:
                continue
            g = [p[0] for p in pts]
            m = [max(FLOOR, float(np.mean(p[1]))) for p in pts]
            lo = [m_ - max(FLOOR, min(p[1])) for m_, p in zip(m, pts)]
            hi = [max(FLOOR, max(p[1])) - m_ for m_, p in zip(m, pts)]
            ax.errorbar(g, m, yerr=[lo, hi], fmt="o" + ls, color=f"C{i}", ms=4, capsize=2,
                        label=f"{MIX_LABEL[mix]}, {'A first' if order == 'a_first' else 'A last'}")
    ax.axvspan(L, ZONE_HI, **ZONE)
    for x in (L, ZONE_HI, 512):
        ax.axvline(x, color="0.5", lw=0.8)
    ax.axhline(0.005, color="0.5", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_ylim(FLOOR * 0.8, 1.2)
    ax.set_xlabel("gap of every line = footprint N x D (MiB), D = 64 MiB per set")
    ax.set_ylabel("fraction still served from cache, 1 - HBM per visit / D")
    ax.set_title("Rotating sets whose parts are used differently (bars: range over 3 processes)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig7_mixed.png"), dpi=130)
    plt.close(fig)


GAP_RULE = 512  # MiB: a small re-read part of a set can stay cached until the gap reaches 2 L


def gap_rule(dd):
    return max(2, math.ceil(GAP_RULE / dd) + 1)


def measured_cold(gem, rings, tol=0.005):
    """Smallest whole set count from which every process is within tol of cold: GEMM reruns and
    alternating-order rings."""
    out = []
    for case, g in sorted(gem.items()):
        ns = sorted(g["sets"])
        cold = [n for n in ns if all(min(g["sets"][m]) >= 1 - tol for m in ns if m >= n)]
        out.append(dict(case=GEMM_LABEL.get(case, case), d_mib=g["d_mib"], tested=f"{ns[0]}-{ns[-1]}",
                        cold_from=cold[0] if cold else None))
    for dd in sorted({k[0] for k in rings}):
        rs = sorted(r for (d_, o, r) in rings if d_ == dd and o == "alt" and r == int(r))
        cold = [r for r in rs if all(rings[(dd, "alt", m)] >= 1 - tol for m in rs if m >= r)]
        if rs:
            out.append(dict(case="read ring, alternating order", d_mib=dd, tested=f"{rs[0]:g}-{rs[-1]:g}",
                            cold_from=int(cold[0]) if cold else None))
    for r in out:
        dd = r["d_mib"]
        r.update(any_order=math.ceil(L / dd) + 1, safety=math.ceil(L / dd) + 2 if dd < L else 2, gap_rule=gap_rule(dd))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/mi355x/survival")
    a = ap.parse_args()
    d = a.dir
    pts, cal = survival_data.points(os.path.join(d, "runs"))
    cur = survival_data.curves(pts)
    cur_gpu = survival_data.curves(pts, gpu_split=True)
    fitp = os.path.join(d, "sim", "fit.json")
    fit = json.load(open(fitp)) if os.path.exists(fitp) else None
    simr = os.path.join(d, "sim", "rings.json")
    sim_rings = None
    if fit and os.path.exists(simr):
        sim_rings = json.load(open(simr)).get(fit["ranking"][0]["cfg"]["policy"])
    fig_method(d)
    fig_survival(d, cur, fit)
    hy = fig_hysteresis(d, pts)
    fig_model(d, cur, hy, fit)
    xc = fig_collapse(d, cur)
    gem = gemm_points(d)
    rings = ring_rows()
    fig_kernels(d, cur, gem, rings)
    ring_cmp = fig_rings(d, cur, rings, sim_rings)
    fig_probe_time(d, pts)
    mx = mixed(d)
    fig_mixed(d, mx)

    L_ = ["# Survival study: numbers", ""]
    L_ += ["## Miss fraction of the probe against gap (mean over processes, min to max)", ""]
    keys = sorted(cur)
    gaps = sorted({c[0] for k in keys for c in cur[k]})
    L_.append("| gap (MiB) | " + " | ".join(f"{k[0]} R={k[1]:g} N={k[2]} x{k[3]}" for k in keys) + " |")
    L_.append("|---|" + "---|" * len(keys))
    for g in gaps:
        cells = []
        for k in keys:
            c = [x for x in cur[k] if x[0] == g]
            cells.append(f"{c[0][1]:.3f} ({c[0][2]:.3f}-{c[0][3]:.3f})" if c else "")
        L_.append(f"| {g:g} | " + " | ".join(cells) + " |")
    L_ += ["", "Processes per configuration: " + ", ".join(
        f"{k[0]} R={k[1]:g} N={k[2]} x{k[3]}: {max(c[4] for c in cur[k])}" for k in keys), ""]
    L_ += ["## Hot until / cold from (gap, MiB; within 1%)", "", "| configuration | hot until | cold from |", "|---|---|---|"]
    g_cold = {}
    for k in keys:
        L_.append(f"| {k[0]} R={k[1]:g} N={k[2]} x{k[3]} | {last_hot(cur[k])} | {cold_gap(cur[k])} |")
    for reuse in (1, 2, 3):
        c = cur.get(("read", 64.0, 2, reuse))
        if c:
            g_cold[f"gap_rule_x{reuse}"] = cold_gap(c)
    L_ += ["", "## Same configuration on two GPUs (R = 64, N = 2, read filler)", "",
           "| GPU | read | " + " | ".join(f"gap {g}" for g in (256, 272, 288, 320, 352)) + " |", "|---|---|" + "---|" * 5]
    for k, c in sorted(cur_gpu.items()):
        if k[0] == "read" and k[1] == 64 and k[2] == 2:
            cells = [next((f"{x[1]:.3f}" for x in c if x[0] == g), "") for g in (256, 272, 288, 320, 352)]
            L_.append(f"| {k[4]} | x{k[3]} | " + " | ".join(cells) + " |")
    if hy:
        L_ += ["", "## Hysteresis: miss fraction right after 0.5 s at a priming gap (mean, min to max over processes)", "",
               "| read count | priming gap | " + " | ".join(f"gap {g:g}" for g in sorted({c[0] for v in hy.values() for c in v}))
               + " |", "|---|---|" + "---|" * len({c[0] for v in hy.values() for c in v})]
        allg = sorted({c[0] for v in hy.values() for c in v})
        for ((kind, prime), r, n, reuse), c in sorted(hy.items(), key=lambda kv: (kv[0][3], kv[0][0][1])):
            cells = [next((f"{x[1]:.2f} ({x[2]:.2f}-{x[3]:.2f})" for x in c if x[0] == g), "") for g in allg]
            L_.append(f"| x{reuse} | {prime:g} | " + " | ".join(cells) + " |")
    L_ += ["", "## Calibration per process (filler cost a W + b, floor)", "",
           "| process | a | b (MiB) | floor (MiB per dispatch) |", "|---|---|---|---|"]
    for tag, (aa, bb, fl) in sorted(cal.items()):
        L_.append(f"| {tag} | {aa:.4f} | {bb / 2**20:.3f} | {fl / 2**20:.3f} |")
    if xc:
        L_ += ["", "## One-kernel design (rot_wpressure.py, probe and filler in the same kernel), R = 64, N = 2", "",
               "| gap | one kernel | two kernels |", "|---|---|---|"]
        c1 = cur.get(("read", 64.0, 2, 1), [])
        for g, m, lo, hi, n in xc:
            two = next((f"{x[1]:.3f}" for x in c1 if abs(x[0] - g) < 1e-6), "")
            L_.append(f"| {g:g} | {m:.3f} ({lo:.3f}-{hi:.3f}) | {two} |")
    pmcp = os.path.join(d, "pmc", "summary.md")
    if os.path.exists(pmcp):
        L_ += ["", "## L2 check of the re-read", ""] + open(pmcp).read().splitlines()
    if fit:
        L_ += ["", "## Policy fit", ""] + open(os.path.join(d, "sim", "fit.md")).read().splitlines()
    if gem:
        L_ += ["", "## GEMM cases rerun in 5 processes: HBM/D per process (relative to the largest set count)", "",
               "| case | D (MiB) | sets | (N-1) D | HBM/D (min to max) |", "|---|---|---|---|---|"]
        for case, g in sorted(gem.items()):
            for n, v in g["sets"].items():
                L_.append(f"| {case} | {g['d_mib']:.0f} | {n} | {(n - 1) * g['d_mib']:.0f} | "
                          f"{np.mean(v):.3f} ({min(v):.3f}-{max(v):.3f}) |")
    if ring_cmp:
        err = [abs(x["measured"] - x["predicted"]) for x in ring_cmp]
        L_ += ["", f"## Rings: predicted from the curve against measured: mean abs error {np.mean(err):.3f}, worst "
                   f"{max(err):.3f}", "", "| D | order | r | measured | predicted |", "|---|---|---|---|---|"]
        for x in ring_cmp:
            if 0.02 < x["measured"] < 0.98 or 0.02 < x["predicted"] < 0.98:
                L_.append(f"| {x['d_mib']} | {x['order']} | {x['r']:g} | {x['measured']:.2f} | {x['predicted']:.2f} |")
    sp, _ = survival_data.points(os.path.join(d, "runs_small_a"))
    if sp:
        cs_ = survival_data.curves(sp)
        L_ += ["", "## Small re-read probe against filler (runs_small_a): miss fraction (mean, min to max)", ""]
        for k, c in sorted(cs_.items()):
            L_.append(f"- R = {k[1]:g} MiB, N = {k[2]}, read {k[3]}x: " +
                      ", ".join(f"{g:g}: {m:.2f} ({lo:.2f}-{hi:.2f})" for g, m, lo, hi, n in c))
    if mx:
        gaps_m = sorted({k[3] for k in mx})
        L_ += ["", "## Mixed sets (mixed_rotation.py, D = 64 MiB): fraction still cached (mean, min to max over 3 "
                   "processes); in brackets A's own miss fraction where B and C are certainly cold", "",
               "| mix | order | " + " | ".join(f"gap {g:g}" for g in gaps_m) + " |", "|---|---|" + "---|" * len(gaps_m)]
        for mix in MIX_LABEL:
            for order in ("a_first", "a_last"):
                cells = []
                for g in gaps_m:
                    v = next((v for k, v in mx.items() if k[0] == mix and k[1] == order and k[3] == g), None)
                    if not v:
                        cells.append("")
                        continue
                    s = f"{np.mean(v['cached']):.3f} ({min(v['cached']):.3f}-{max(v['cached']):.3f})"
                    if v["a_miss"]:
                        s += f" [A {np.mean(v['a_miss']):.2f}]"
                    cells.append(s)
                if any(cells):
                    L_.append(f"| {MIX_LABEL[mix]} | {order} | " + " | ".join(cells) + " |")
    rule = measured_cold(gem, rings)
    L_ += ["", f"## Sets needed: measured against the rules (gap rule: smallest N >= 2 with (N - 1) D >= {GAP_RULE} MiB)", "",
           "| case | D (MiB) | sets tested | cold from (every process within 0.5%) | any-order rule | "
           "with safety set | gap rule |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rule, key=lambda r: (r["case"].startswith("read"), r["d_mib"])):
        mark = lambda v: f"**{v}**" if r["cold_from"] and v < r["cold_from"] else str(v)
        L_.append(f"| {r['case']} | {r['d_mib']:.0f} | {r['tested']} | {r['cold_from']} | {mark(r['any_order'])} | "
                  f"{mark(r['safety'])} | {mark(r['gap_rule'])} |")
    L_.append("")
    L_.append("Bold: the rule asks for fewer sets than were needed.")
    json.dump(dict(curves={str(k): v for k, v in cur.items()}, cold_gaps=g_cold, rule=rule, gemm=gem,
                   rings=ring_cmp), open(os.path.join(d, "summary.json"), "w"), indent=1)
    open(os.path.join(d, "summary.md"), "w").write("\n".join(L_) + "\n")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
