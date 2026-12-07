"""Blog sweep, framing point 2: what a quick, a medium and a repeatable recipe buy (CPU only).

From numbers already recorded on MI355X (mres/results/existing/numbers.json, written by existing_results.py from
mre/results/stop, and the runs of stop_span.py and stop_recipe.py):
  offset      each recipe's result against the run's own late level (its last 60 s), over every recorded start
              from cold (after a cool-down) and from hot (queued behind other heating): mean and worst
  SD          one result's SD between runs. Quick: measured, 12 fresh processes over 30 min (span/, 1 Dec,
              100 sets each). Medium and repeatable: estimated from it by swapping the 2 s window's own noise
              for that of a 33 s window, SD_T^2 = SD_span^2 - w_2s^2 + w_33s^2 (stopping_method.md, stage 3).
  change      the smallest change one comparison finds at 95% (2.77 SD / sqrt(k), k runs of each version),
              and the smallest it can trust: that, or the worst offset, whichever is larger, since a start
              state that differs between the two versions moves the result by up to the worst offset
  A/A         the share of pairs of quick results of one kernel that a sigma calibrated within one minute
              (chain 12, recipe/calibration.json) calls "changed": the false alarm rate when sigma is measured
              over too short a time (5% is what it should be)

    python3 quick_vs_repeatable.py       # seconds -> results/quick_vs_repeatable/summary.md, budget.png
"""

import glob
import itertools
import json
import math
import os

import numpy as np

from common import data

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "quick_vs_repeatable")
NUMBERS = os.path.join(HERE, "results", "existing", "numbers.json")
SPAN = os.path.join(data.RESULTS, "span")
CAL = os.path.join(data.RESULTS, "recipe", "calibration.json")
KERNELS = ["gemm_pb", "gemm_lp", "read64", "skinny64_nt"]
RECIPES = [("quick", "fixed 0.5 s + 2 s", 2.5), ("medium", "fixed 10 s + 30 s", 40.0),
           ("repeatable", "windows of 10 s, or 33 s at the power limit", None)]
BUILD_S = 2.0
KS = (1, 3, 8)


def span_values(k):
    vals = []
    for f in sorted(glob.glob(os.path.join(SPAN, f"{k}_b*_new_r*.json"))):
        vals.append(json.load(open(f))["us"])
    return np.array(vals)


def within(num, k, label):
    for row in num["p2"].get("What moves one result (SD %)", []):
        cells = [c.strip() for c in row.strip("|").split("|")]
        if cells and cells[0] == k:
            hdr = [c.strip() for c in num["p2"]["What moves one result (SD %)"][0].strip("|").split("|")]
            v = cells[hdr.index(label)]
            return float(v) if v not in ("n/a", "") else None
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    num = json.load(open(NUMBERS))
    cal = json.load(open(CAL))
    det = {(r[0], r[1], r[2]): dict(n=r[3], stop_med=float(r[4]), stop_max=float(r[5]), mean=float(r[6]), worst=float(r[7]))
           for r in num["p1_detect"]}
    res = {}
    L = ["# Quick, medium and repeatable: what each recipe buys (MI355X)", "",
         "Offsets: each recipe's result against the run's own late level, over every recorded cold and hot start "
         "(mean / worst). SD: one result between runs (quick: measured over 30 min of fresh processes; medium and "
         "repeatable: estimated, SD_T^2 = SD_span^2 - w_2s^2 + w_33s^2). 'finds': the smallest change one comparison "
         "detects at 95%, 2.77 SD / sqrt(k) with k runs of each version. 'trusts': that or the worst offset from cold, "
         "whichever is larger (two versions that start in different states can differ by that much). GPU s: per "
         "comparison of two versions, k runs each, with about 2 s of build per run. For read64 and skinny64_nt the "
         "33 s window's noise is mostly their level shifts, which also make up much of the quick SD, so the estimated "
         "SD of the longer recipes is an upper bound there; it needs measuring (several runs of each recipe).", ""]
    for k in KERNELS:
        sv = span_values(k)
        sd_span = float(100 * sv.std(ddof=1) / sv.mean()) if len(sv) > 2 else None
        w2, w33 = within(num, k, "within one run: one 2 s mean"), within(num, k, "within one run: one 33 s mean")
        sig_cal = cal.get(f"{k}|fixed")
        rows = []
        res[k] = dict(sd_span=sd_span, sigma_chain12=sig_cal, w2=w2, w33=w33, recipes={})
        for name, dname, run_s in RECIPES:
            cold, hot = det.get((dname, k, "cold")), det.get((dname, k, "hot"))
            if run_s is None and cold:
                run_s = cold["stop_med"]
            if name == "quick" or sd_span is None or w2 is None or w33 is None:
                sd = sd_span
            else:
                sd = math.sqrt(max(0.0, sd_span ** 2 - w2 ** 2) + w33 ** 2)
            r = dict(run_s=run_s, sd=sd, cold=cold, hot=hot)
            for kk in KS:
                f = 2.77 * sd / math.sqrt(kk) if sd is not None else None
                r[f"finds_{kk}"] = f
                r[f"trusts_{kk}"] = max(f, abs(cold["worst"])) if (f is not None and cold) else f
                r[f"gpu_s_{kk}"] = 2 * kk * (run_s + BUILD_S) if run_s else None
            res[k]["recipes"][name] = r
            fmt = lambda x, s=".2f": "n/a" if x is None else format(x, s)
            rows.append([name, dname, fmt(run_s, ".0f"),
                         f"{fmt(cold and cold['mean'], '+.2f')} / {fmt(cold and cold['worst'])}",
                         f"{fmt(hot and hot['mean'], '+.2f')} / {fmt(hot and hot['worst'])}", fmt(sd, ".3f")]
                        + [f"{fmt(r[f'finds_{kk}'])} / {fmt(r[f'trusts_{kk}'])} ({fmt(r[f'gpu_s_{kk}'], '.0f')} s)" for kk in KS])
        aa = None
        if len(sv) > 2 and sig_cal:
            pairs = list(itertools.combinations(sv, 2))
            thr = 1.96 * math.sqrt(2) * sig_cal / 100
            aa = dict(pairs=len(pairs), false_pct=100 * float(np.mean([abs(a / b - 1) > thr for a, b in pairs])),
                      false_pct_span_sigma=100 * float(np.mean([abs(a / b - 1) > 1.96 * math.sqrt(2) * sd_span / 100 for a, b in pairs])))
        res[k]["aa"] = aa
        L += [f"## {k}", "", f"Quick result's SD over 30 min: {sd_span:.3f}%; sigma calibrated within a minute (chain 12): "
              f"{sig_cal if sig_cal is None else format(sig_cal, '.3f')}%. Within-run noise of a 2 s / 33 s mean: {w2} / {w33}%.", ""]
        L += data_table(["recipe", "rule", "s per run", "offset from cold, mean / worst %", "offset from hot, mean / worst %",
                         "SD between runs %"] + [f"k = {kk}: finds / trusts % (GPU s)" for kk in KS], rows)
        if aa:
            L += ["", f"A/A: of {aa['pairs']} pairs of quick results of the same kernel over 30 min, {aa['false_pct']:.0f}% are "
                  f"called 'changed' with chain 12's sigma, and {aa['false_pct_span_sigma']:.0f}% with the 30 min sigma."]
        L.append("")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    plot(res)
    print("\n".join(L))


def data_table(h, rows):
    return ["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(res), figsize=(5 * len(res), 4.2), sharey=True)
    mk = dict(quick="o", medium="s", repeatable="^")
    for ax, (k, d) in zip(axs, res.items()):
        for name, r in d["recipes"].items():
            xs = [r[f"gpu_s_{kk}"] for kk in KS]
            if None in xs:
                continue
            ax.plot(xs, [r[f"finds_{kk}"] for kk in KS], mk[name] + "-", color="C0", label=f"{name}: finds")
            ax.plot(xs, [r[f"trusts_{kk}"] for kk in KS], mk[name] + "--", color="C3", label=f"{name}: trusts (from cold)")
            for x, kk in zip(xs, KS):
                ax.annotate(f"k={kk}", (x, r[f"finds_{kk}"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set(xscale="log", xlabel="GPU seconds per comparison of two versions", title=k)
        ax.grid(alpha=0.3, which="both")
    axs[0].set_ylabel("smallest change (%)")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "budget.png"), dpi=95)


if __name__ == "__main__":
    main()
