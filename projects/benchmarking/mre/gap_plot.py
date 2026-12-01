"""Table and figure of gap_survival.py (results/mi355x/gap/):

  summary.md         miss fraction against gap per variant (median and range over processes), the
                     edges of each curve, the per-process calibration and the stall count
  fig1_survival.png  miss fraction against gap, one line per variant, with the LRU 256 MiB step

Per process: filler(W) = a W + b is the line through its filler-only points, and each variant's floor
is its own point at W = 0. For a probe point,
  miss = (HBM per visit - filler(W) - floor) / R

    python gap_plot.py --dir results/mi355x/gap
"""

import argparse
import collections
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MIB = 2**20
L = 256
TOL = 0.01
LABEL = {"reads1": "read once", "reads2": "read twice in one launch", "reads3": "read three times in one launch",
         "reread_now": "read twice in one launch, re-read at once", "launch2": "read by two launches",
         "launch2_same": "read by two launches, second not shifted",
         "ring1": "uniform ring, read once", "ring2": "uniform ring, read twice"}
STYLE = {"reads1": dict(color="C0", marker="o"), "reads2": dict(color="C3", marker="s"),
         "reads3": dict(color="C2", marker="^"), "reread_now": dict(color="C4", marker="v"),
         "launch2": dict(color="C1", marker="D", ls="--", mfc="none"),
         "launch2_same": dict(color="C5", marker="P", ls="--", mfc="none"),
         "ring1": dict(color="C0", marker="o", ls="-."), "ring2": dict(color="C3", marker="s", ls="-.")}
RANDOM = "@random"


def key(r):
    return r["what"] + (RANDOM if r.get("layout", "aligned") == "random" else "")


def label(k):
    base = k.split("@")[0]
    return LABEL[base] + (", filler at random offsets" if k.endswith(RANDOM) else "")


def style(k, fade):
    """fade: draw the aligned-filler curves pale, as the reference for the random-offset ones."""
    s = dict(STYLE[k.split("@")[0]])
    if k.endswith(RANDOM):
        s.update(ls="-", mfc=s["color"])
    elif fade:
        s.update(alpha=0.35)
    return s


def order(keys):
    base = list(LABEL)
    return sorted(keys, key=lambda k: (base.index(k.split("@")[0]), k.endswith(RANDOM)))


def rows(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "rows_*.jsonl"))):
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out


def calibrate(rs):
    """{tag: dict(a, b, floor={variant key: bytes})}; the floor is the point where A fits (gap = R)."""
    cal = {}
    for tag in sorted({r["tag"] for r in rs}):
        mine = [r for r in rs if r["tag"] == tag]
        fill = sorted((r["w_mib"] * MIB, r["hbm_visit"]) for r in mine if r["what"] == "fill")
        a, b = np.polyfit([w for w, _ in fill], [h for _, h in fill], 1) if len(fill) >= 2 else (1.0, 0.0)
        floor = {key(r): r["hbm_visit"] for r in mine if r["what"] != "fill" and r["gap_mib"] == r["r_mib"]}
        cal[tag] = dict(a=float(a), b=float(b), floor=floor, fill_points=len(fill))
    return cal


def misses(rs, cal):
    """{variant key: {gap: [miss per process]}}"""
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rs:
        if r["what"] == "fill" or r["gap_mib"] == r["r_mib"]:
            continue
        c = cal[r["tag"]]
        w = r["w_mib"] * MIB
        filler = c["a"] * w + c["b"] if w else 0.0
        miss = (r["hbm_visit"] - filler - c["floor"][key(r)]) / (r["r_mib"] * MIB)
        out[key(r)][r["gap_mib"]].append(miss)
    return out


def curve(by_gap):
    return [(g, float(np.median(v)), float(np.min(v)), float(np.max(v)), len(v)) for g, v in sorted(by_gap.items())]


def edges(c):
    """(largest gap up to which every point is fully cached, smallest gap from which every point is
    fully cold, largest gap at which anything was cached)"""
    hot = None
    for g, _, _, hi, _ in c:
        if hi > TOL:
            break
        hot = g
    cold = None
    for g, _, lo, _, _ in reversed(c):
        if lo < 1 - TOL:
            break
        cold = g
    survived = max((g for g, _, lo, _, _ in c if lo < 1 - TOL), default=None)
    return hot, cold, survived


def fig(curves, path, title, xlim):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot([xlim[0], L, L, xlim[1]], [0, 0, 1, 1], color="0.3", ls=":", lw=1.2, label="LRU cache of 256 MiB")
    fade = any(k.endswith(RANDOM) for k in curves)
    for k in order(curves):
        c = curves[k]
        g = [x[0] for x in c]
        m = [x[1] for x in c]
        err = [[x[1] - x[2] for x in c], [x[3] - x[1] for x in c]]
        ax.errorbar(g, m, yerr=err, capsize=2, ms=4, lw=1.2, label=label(k), **style(k, fade))
    ax.axvline(L, color="0.6", lw=0.8)
    ax.text(L + 4, 0.5, "Infinity Cache\n256 MiB", fontsize=8, color="0.35", va="center")
    if xlim[1] > 512:
        ax.axvline(512, color="0.6", lw=0.8)
        ax.text(516, 0.5, "512 MiB", fontsize=8, color="0.35", va="center")
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("gap: other data through the cache between two visits to a line (MiB)")
    ax.set_ylabel("fraction of the data read from HBM")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fmt(m, lo, hi):
    m = round(m, 3) + 0.0  # no "-0.000"
    return f"{m:.3f}" if hi - lo <= TOL else f"{m:.3f} ({lo:.2f}-{hi:.2f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/mi355x/gap")
    ap.add_argument("--title", default="64 MiB probe after a flush: how much of it is gone, against the gap")
    ap.add_argument("--xlim", default="110,660")
    a = ap.parse_args()
    rs = rows(a.dir)
    cal = calibrate(rs)
    curves = {v: curve(d) for v, d in misses(rs, cal).items()}
    fig(curves, os.path.join(a.dir, "fig1_survival.png"), a.title, [float(x) for x in a.xlim.split(",")])

    tags = sorted(cal)
    gaps = sorted({g for c in curves.values() for g, *_ in c})
    vs = order(curves)
    ns = sorted({n for c in curves.values() for *_, n in c})
    n_txt = f"{ns[0]}" if len(ns) == 1 else f"{ns[0]} to {ns[-1]}"
    num = lambda g: "none" if g is None else f"{g:.0f}"
    out = [f"Miss fraction after a flush: median over the {n_txt} processes that measured "
           f"each gap (of {', '.join(tags)}), range in brackets when it is wider than {TOL}.", "",
           "| gap (MiB) | " + " | ".join(label(v) for v in vs) + " |", "|---" * (len(vs) + 1) + "|"]
    look = {v: {g: (m, lo, hi) for g, m, lo, hi, _ in curves[v]} for v in vs}
    for g in gaps:
        out.append(f"| {g:.0f} | " + " | ".join(fmt(*look[v][g]) if g in look[v] else "-" for v in vs) + " |")
    out += ["", "Edges (every process): fully cached up to, fully gone from, and the largest gap at which "
            "anything was still cached.", "", "| variant | fully cached up to | fully gone from | "
            "longest gap with data cached |", "|---|---|---|---|"]
    for v in vs:
        out.append(f"| {label(v)} | " + " | ".join(num(g) for g in edges(curves[v])) + " |")
    out += ["", "Calibration per process: filler HBM = a W + b, and each variant's floor (HBM per visit where "
            "the data fits).", "", "| process | GPU | a | b (MiB) | " + " | ".join(f"floor {label(v)} (MiB)" for v in vs)
            + " |", "|---" * (4 + len(vs)) + "|"]
    for t in tags:
        c = cal[t]
        bdf = next(r["bdf"] for r in rs if r["tag"] == t)
        out.append(f"| {t} | {bdf} | {c['a']:.4f} | {c['b'] / MIB:.3f} | "
                   + " | ".join(f"{c['floor'].get(v, float('nan')) / MIB:.3f}" for v in vs) + " |")
    stalls = sum(r.get("stalls", 0) for r in rs)
    out += ["", f"Points: {len(rs)}. Replays flagged as stalls: {stalls}."]
    open(os.path.join(a.dir, "summary.md"), "w").write("\n".join(out) + "\n")
    json.dump({v: curves[v] for v in vs}, open(os.path.join(a.dir, "summary.json"), "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
