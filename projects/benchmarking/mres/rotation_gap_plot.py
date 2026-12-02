"""Table and figure of rotation_gap.py.

Per process: the filler's HBM cost per launch is a W + b for each kind (the line through its
filler-only points), and each case's floor is its own point at W = 0 (A alone, which fits).
  streaming filler:  probe miss fraction = (HBM per visit - (a W + b) - floor) / R
  reused filler:     fraction of all reused data from HBM = (HBM per visit - floor - n b) / (R + W)
                     (n filler launches per visit; probe and filler can't be told apart)

    python rotation_gap_plot.py                   # results/mi355x/rotation_gap: fig1_rotation_gap.png, summary.md
    python rotation_gap_plot.py --warmup          # results/mi355x/rotation_gap/warmup: warmup.md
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

from rotation_gap import CASES, OUT, R_MIB

MIB = 2**20
L = 256
TOL = 0.01
LABEL = {
    "p1fs": "probe read once", "p2fs": "probe read twice",
    "p1f1": "probe 1, filler 1 (equal use)", "p2f2": "probe 2, filler 2 (equal use)",
    "p2f1": "probe 2, filler 1", "p3f2": "probe 3, filler 2", "p3f1": "probe 3, filler 1",
    "p1f2": "probe 1, filler 2",
    "p1fs-load": "default loads", "p1fs-cg": ".cg loads", "p1fs-store": "default stores", "p1fs-cs": ".cs stores",
}
PANELS = [
    ("A. Probe against streaming filler (read once per visit, never reused)", ["p1fs", "p2fs"],
     "fraction of the probe read from HBM", (110, 660)),
    ("B. Probe against reused filler: reads per visit of each", ["p1f1", "p2f2", "p3f2", "p2f1", "p3f1", "p1f2"],
     "fraction of probe + filler read from HBM", (110, 660)),
    ("C. Probe read once against streaming filler of each access kind", ["p1fs-load", "p1fs-cg", "p1fs-store", "p1fs-cs"],
     "fraction of the probe read from HBM", (110, 1060)),
]
STYLE = {"p1fs": ("C0", "o", "-"), "p2fs": ("C3", "s", "-"), "p1f1": ("C0", "o", "--"), "p2f2": ("C3", "s", "--"),
         "p2f1": ("C1", "D", "-"), "p3f2": ("C2", "^", "-"), "p3f1": ("C5", "P", "-."),
         "p1f2": ("C4", "v", "-"), "p1fs-load": ("C0", "o", "-"),
         "p1fs-cg": ("C4", "v", "--"), "p1fs-store": ("C1", "D", "-"), "p1fs-cs": ("C2", "^", "--")}


def rows(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "rows_*.jsonl"))):
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out


def calibrate(rs):
    """{tag: dict(fill={kind: (a, b)}, floor={(case, warmup): bytes})}"""
    cal = {}
    for tag in sorted({r["tag"] for r in rs}):
        mine = [r for r in rs if r["tag"] == tag]
        fill = {}
        for kind in {r["case"][5:] for r in mine if r["case"].startswith("fill-")}:
            pts = [(r["w_mib"] * MIB, r["hbm_visit"]) for r in mine if r["case"] == f"fill-{kind}"]
            a, b = np.polyfit([w for w, _ in pts], [h for _, h in pts], 1)
            fill[kind] = (float(a), float(b))
        floor = {(r["case"], r["warmup"]): r for r in mine if not r["case"].startswith("fill-") and r["w_mib"] == 0}
        cal[tag] = dict(fill=fill, floor=floor)
    return cal


def metric(r, cal, key="hbm_visit"):
    c = cal[r["tag"]]
    p, f, kind = CASES[r["case"]]
    w = r["w_mib"] * MIB
    floor = c["floor"][(r["case"], r["warmup"])][key]
    if f == "s":
        a, b = c["fill"][kind]
        return (r[key] - (a * w + b) - floor) / (r["r_mib"] * MIB)
    return (r[key] - floor - r["filler_launches"] * c["fill"]["load"][1]) / ((r["r_mib"] + r["w_mib"]) * MIB)


def curves(rs, cal, warmup=0.5):
    """{case: [(gap, median, min, max, n)]}; p1fs is also shown as p1fs-load in panel C."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rs:
        if r["case"].startswith("fill-") or r["w_mib"] == 0 or r["warmup"] != warmup:
            continue
        m = metric(r, cal)
        acc[r["case"]][r["gap_mib"]].append(m)
        if r["case"] == "p1fs":
            acc["p1fs-load"][r["gap_mib"]].append(m)
    return {k: [(g, float(np.median(v)), float(np.min(v)), float(np.max(v)), len(v)) for g, v in sorted(d.items())]
            for k, d in acc.items()}


def edges(c):
    """(largest gap up to which every process is fully cached, smallest gap from which every
    process is fully gone, largest gap at which anything was cached)"""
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
    surv = max((g for g, _, lo, _, _ in c if lo < 1 - TOL), default=None)
    return hot, cold, surv


def fig(cs, path):
    fig, axes = plt.subplots(3, 1, figsize=(10, 13))
    for ax, (title, keys, ylabel, xlim) in zip(axes, PANELS):
        ax.plot([xlim[0], L, L, xlim[1]], [0, 0, 1, 1], color="0.3", ls=":", lw=1.2, label="LRU cache of 256 MiB")
        if "p2f1" in keys:
            g = np.linspace(L, xlim[1], 200)
            ax.plot(g, (g - R_MIB) / g, color="C1", ls=":", lw=1, label="W / (64 + W): probe cached, filler from HBM")
            ax.plot(g, R_MIB / g, color="C4", ls=":", lw=1, label="64 / (64 + W): filler cached, probe from HBM")
        for k in keys:
            if k not in cs:
                continue
            c = cs[k]
            color, marker, ls = STYLE[k]
            ax.errorbar([x[0] for x in c], [x[1] for x in c], yerr=[[x[1] - x[2] for x in c], [x[3] - x[1] for x in c]],
                        color=color, marker=marker, ls=ls, capsize=2, ms=4, lw=1.2, label=LABEL[k])
        for x, txt in ((L, "Infinity Cache\n256 MiB"), (512, "512 MiB")):
            ax.axvline(x, color="0.6", lw=0.8)
            ax.text(x + 4, 0.5, txt, fontsize=8, color="0.35", va="center")
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.03, 1.05)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    axes[-1].set_xlabel("gap: other data through the cache between two visits to the probe (MiB)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fmt(m, lo, hi):
    m = round(m, 3) + 0.0
    return f"{m:.3f}" if hi - lo <= TOL else f"{m:.3f} ({lo:.2f}-{hi:.2f})"


def halves(rs, cal):
    """{case: largest |first half - second half| of the metric over its points}"""
    out = collections.defaultdict(float)
    for r in rs:
        if r["case"].startswith("fill-") or r["w_mib"] == 0:
            continue
        d = abs(metric(r, cal, "hbm_visit_h1") - metric(r, cal, "hbm_visit_h2"))
        out[r["case"]] = max(out[r["case"]], d)
    return out


def summary(d):
    rs = rows(d)
    cal = calibrate(rs)
    cs = curves(rs, cal)
    fig(cs, os.path.join(d, "fig1_rotation_gap.png"))
    tags = sorted(cal)
    out = [f"Median over processes ({', '.join(tags)}) after a flush; range in brackets when wider than {TOL}.", ""]
    for title, keys, ylabel, _ in PANELS:
        keys = [k for k in keys if k in cs]
        gaps = sorted({g for k in keys for g, *_ in cs[k]})
        look = {k: {g: (m, lo, hi) for g, m, lo, hi, _ in cs[k]} for k in keys}
        out += [f"### {title}", "", f"({ylabel})", "", "| gap (MiB) | " + " | ".join(LABEL[k] for k in keys) + " |",
                "|---" * (len(keys) + 1) + "|"]
        out += [f"| {g:.0f} | " + " | ".join(fmt(*look[k][g]) if g in look[k] else "-" for k in keys) + " |"
                for g in gaps]
        out.append("")
    num = lambda g: "none" if g is None else f"{g:.0f}"
    out += ["### Edges (every process)", "", "| case | fully cached up to | fully gone from | "
            "longest gap with data cached |", "|---|---|---|---|"]
    out += [f"| {k} ({LABEL[k]}) | " + " | ".join(num(g) for g in edges(cs[k])) + " |" for k in LABEL if k in cs]
    hv = halves(rs, cal)
    kinds = sorted({k for t in tags for k in cal[t]["fill"]})
    out += ["", "### Checks", "", "| process | GPU | " + " | ".join(f"fill {k}: a, b (MiB)" for k in kinds)
            + " |", "|---" * (2 + len(kinds)) + "|"]
    for t in tags:
        bdf = next(r["bdf"] for r in rs if r["tag"] == t)
        fit = cal[t]["fill"]
        out.append(f"| {t} | {bdf} | " + " | ".join(f"{fit[k][0]:.4f}, {fit[k][1] / MIB:.3f}" if k in fit else "-"
                                                     for k in kinds) + " |")
    out += ["", "Largest difference between the two halves of the measured second, per case: "
            + ", ".join(f"{k} {v:.4f}" for k, v in sorted(hv.items())) + ".",
            f"Points: {len(rs)}. Replays flagged as stalls: {sum(r.get('stalls', 0) for r in rs)}."]
    open(os.path.join(d, "summary.md"), "w").write("\n".join(out) + "\n")
    json.dump(cs, open(os.path.join(d, "summary.json"), "w"), indent=1)
    print("\n".join(out))


def warmup_table(d):
    rs = rows(d)
    cal = calibrate(rs)
    acc = collections.defaultdict(dict)
    for r in rs:
        if r["case"].startswith("fill-") or r["w_mib"] == 0:
            continue
        acc[(r["case"], r["gap_mib"])][r["warmup"]] = metric(r, cal)
    wus = sorted({r["warmup"] for r in rs})
    out = ["Warm-up test: the same points with each warm-up, one process, after a flush.", "",
           "| case | gap (MiB) | " + " | ".join(f"warm-up {w:g} s" for w in wus) + " | difference |",
           "|---" * (3 + len(wus)) + "|"]
    worst = 0.0
    for (case, gap), v in sorted(acc.items()):
        vals = [v.get(w, float("nan")) for w in wus]
        diff = max(vals) - min(vals)
        worst = max(worst, diff)
        out.append(f"| {case} ({LABEL[case]}) | {gap:.0f} | " + " | ".join(f"{x:.3f}" for x in vals) + f" | {diff:.3f} |")
    out += ["", f"Largest difference: {worst:.3f}. Halves: largest difference "
            f"{max(halves(rs, cal).values()):.4f}."]
    open(os.path.join(os.path.dirname(d), "warmup.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=OUT)
    ap.add_argument("--warmup", action="store_true", help="the warm-up test in <dir>/warmup")
    a = ap.parse_args()
    if a.warmup:
        warmup_table(os.path.join(a.dir, "warmup"))
    else:
        summary(a.dir)


if __name__ == "__main__":
    main()
