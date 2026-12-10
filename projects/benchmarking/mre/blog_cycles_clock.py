"""Blog analysis (no GPU): cycles against clock, from the runs already recorded.

A kernel's time is its cycles divided by its clock. The runs measure time and the 1 ms firmware clock;
cycles here are time x clock, for two clocks: the mean over the eight XCDs, and the slowest XCD (a
dispatch of these GEMMs ends when its slowest XCD finishes). Sources:
  lock/summary.json      clock caps (blog_lock.py): gemm_pb, gemm_pb_zeros, gemm_lp, read64, v9_full and its
                         ablated variants, each run at one cap
  fills/summary.json     input fills uncapped (blog_fills.py)
  ablation/summary.json  the ablated v9 variants uncapped (blog_ablation.py)

Written: results/blog/cycles_clock/summary.md and summary.json (read by the post's figure script).

    python3 blog_cycles_clock.py
"""

import json
import os

import numpy as np

import blog_common as bc

OUT = os.path.join(bc.ROOT, "cycles_clock")
GEMMS = ["gemm_pb", "gemm_pb_zeros", "gemm_lp", "read64", "v9_full", "v9_no_global"]
PAIRS = [("gemm_pb_zeros", "gemm_pb", "zeros against random normal, power-bound GEMM"),
         ("v9_no_global", "v9_full", "all global loads deleted against full v9, 4096 x 4096 x 8192")]
CAP_LABELS = {"lock_free": "uncapped", "lock_det1700": "determinism 1,700", "lock_sclk1400": "cap 1,400",
              "lock_sclk1670": "cap 1,670", "lock_sclk1670_r1": "cap 1,670 (r1)",
              "lock_sclk1670_r2": "cap 1,670 (r2)", "lock_sclk1700": "cap 1,700",
              "lock_sclk1700_r1": "cap 1,700 (r1)", "lock_sclk1700_r2": "cap 1,700 (r2)",
              "lock_sclk2000": "cap 2,000"}


def load(name):
    return json.load(open(os.path.join(bc.ROOT, name, "summary.json")))


def point(d, run=None, label=None):
    return dict(run=run, label=label, us=d["us"], clk_mhz=d["clk_mhz"], clk_slowest_mhz=d["clk_slowest_mhz"],
                cycles=d["us"] * d["clk_mhz"], cycles_slowest=d["us"] * d["clk_slowest_mhz"],
                socket_w=d.get("socket_w"), ppt=d.get("ppt"))


def analyse():
    lock = load("lock")["runs"]
    fills = load("fills")
    abl = load("ablation")
    res = dict(points={}, pairs=[], fills={}, ablation={}, predictions={})
    for cond in GEMMS:
        pts = [point(r["res"][cond], run, CAP_LABELS.get(run, run)) for run, r in lock.items() if cond in r["res"]]
        res["points"][cond] = sorted(pts, key=lambda p: p["clk_mhz"])
    for name in ("gemm_pb", "gemm_lp"):
        res["fills"][name] = {f: point(d, label=f) for f, d in fills[name][name].items()}
    for run in ("square_pb", "square_pb_loop"):
        res["ablation"][run] = {v: point(d, label=v) for v, d in abl[run][run].items()}

    # matched clocks: both conditions under the same cap, cycles compared at each run's own clocks
    for var, ref, what in PAIRS:
        rows = []
        for run, r in lock.items():
            if var not in r["res"] or ref not in r["res"]:
                continue
            a, b = point(r["res"][var]), point(r["res"][ref])
            rows.append(dict(run=run, label=CAP_LABELS.get(run, run), capped=run != "lock_free",
                             clk_var=a["clk_mhz"], clk_ref=b["clk_mhz"],
                             clk_slow_var=a["clk_slowest_mhz"], clk_slow_ref=b["clk_slowest_mhz"],
                             us_pct=100 * (a["us"] / b["us"] - 1),
                             cycles_pct=100 * (a["cycles"] / b["cycles"] - 1),
                             cycles_slowest_pct=100 * (a["cycles_slowest"] / b["cycles_slowest"] - 1)))
        rows.sort(key=lambda x: x["clk_ref"])
        capped = [x for x in rows if x["capped"]]
        close = [x for x in capped if abs(x["clk_var"] - x["clk_ref"]) <= 30]
        rng = lambda k, xs: [min(x[k] for x in xs), max(x[k] for x in xs)] if xs else None
        res["pairs"].append(dict(var=var, ref=ref, what=what, rows=rows,
                                 capped_cycles_pct=rng("cycles_pct", capped),
                                 capped_cycles_slowest_pct=rng("cycles_slowest_pct", capped),
                                 close_clock_runs=[x["run"] for x in close],
                                 close_cycles_pct=rng("cycles_pct", close),
                                 close_cycles_slowest_pct=rng("cycles_slowest_pct", close)))

    # predicting random-data time from zeros: the clock from a random-data run, the cycles from zeros
    rn = res["fills"]["gemm_pb"]["randn"]
    zf = res["fills"]["gemm_pb"]["zeros"]
    zc = [p for p in res["points"]["gemm_pb_zeros"] if p["run"] in ("lock_sclk1700", "lock_det1700")]
    pred = {}
    for key, clk_key in (("cycles", "clk_mhz"), ("cycles_slowest", "clk_slowest_mhz")):
        f = rn[clk_key]
        pred[key] = dict(
            measured_randn_us=rn["us"], randn_clock_mhz=f,
            zeros_uncapped_us=zf["us"],
            zeros_own_cycles_at_randn_clock_us=zf[key] / f,
            zeros_capped_cycles_at_randn_clock_us=[dict(run=p["run"], clk=p[clk_key], cycles=p[key], us=p[key] / f)
                                                   for p in zc])
    res["predictions"]["zeros_to_randn"] = pred

    # stripped kernel: cycle saving at matched clocks, applied at the real kernel's own time
    full_free = [p for p in res["points"]["v9_full"] if p["run"] == "lock_free"][0]
    strip = res["pairs"][1]
    res["predictions"]["no_global"] = dict(
        full_uncapped_us=full_free["us"],
        uncapped_us_pct=[x for x in strip["rows"] if x["run"] == "lock_free"][0]["us_pct"],
        capped_cycles_pct=strip["capped_cycles_pct"], capped_cycles_slowest_pct=strip["capped_cycles_slowest_pct"],
        predicted_us_range=[full_free["us"] * (1 + c / 100) for c in strip["capped_cycles_slowest_pct"]])

    # cycles against clock: below 1.9 GHz and above
    trend = {}
    for cond in ("gemm_pb", "gemm_pb_zeros", "gemm_lp", "read64"):
        pts = res["points"][cond]
        lo = [p for p in pts if p["clk_slowest_mhz"] < 1900]
        hi = max(pts, key=lambda p: p["clk_slowest_mhz"])
        trend[cond] = dict(
            below_1900_clk_slowest=[min(p["clk_slowest_mhz"] for p in lo), max(p["clk_slowest_mhz"] for p in lo)],
            below_1900_cycles_slowest=[min(p["cycles_slowest"] for p in lo), max(p["cycles_slowest"] for p in lo)],
            below_1900_cycles_mean=[min(p["cycles"] for p in lo), max(p["cycles"] for p in lo)],
            top_clk_slowest=hi["clk_slowest_mhz"], top_cycles_slowest=hi["cycles_slowest"], top_cycles=hi["cycles"],
            top_vs_below_median_slowest_pct=100 * (hi["cycles_slowest"] / np.median([p["cycles_slowest"] for p in lo]) - 1),
            xcd_spread_mhz=[p["clk_mhz"] - p["clk_slowest_mhz"] for p in pts])
    res["trend"] = trend
    return res


def summary(res):
    L = ["# Cycles against clock (MI355X, from recorded runs)", "",
         "Time = cycles / clock. Cycles here are time x the 1 ms firmware clock, for two clocks: the mean of the "
         "eight XCDs and the slowest XCD (these GEMMs' dispatches end when their slowest XCD finishes). Sources: "
         "`lock/summary.json` (clock caps), `fills/summary.json`, `ablation/summary.json`.", ""]
    L += ["## Cycles against clock, per kernel", "",
          "| kernel | run | clock MHz (mean / slowest XCD) | us | cycles, mean clock | cycles, slowest XCD |",
          "|---|---|---|---|---|---|"]
    for cond, pts in res["points"].items():
        for p in pts:
            L.append(f"| {cond} | {p['label']} | {p['clk_mhz']:.0f} / {p['clk_slowest_mhz']:.0f} | {p['us']:.3f} | "
                     f"{p['cycles']:,.0f} | {p['cycles_slowest']:,.0f} |")
    L += ["", "## Below and above 1.9 GHz", "",
          "| kernel | slowest-XCD clock below 1.9 GHz | cycles there (slowest XCD) | cycles there (mean XCD) | "
          "top clock | cycles at the top (slowest XCD) | top vs below, slowest XCD |", "|---|---|---|---|---|---|---|"]
    for cond, t in res["trend"].items():
        a, b = t["below_1900_clk_slowest"]
        c, d = t["below_1900_cycles_slowest"]
        e, f = t["below_1900_cycles_mean"]
        L.append(f"| {cond} | {a:.0f} to {b:.0f} | {c:,.0f} to {d:,.0f} | {e:,.0f} to {f:,.0f} | "
                 f"{t['top_clk_slowest']:.0f} | {t['top_cycles_slowest']:,.0f} | {t['top_vs_below_median_slowest_pct']:+.1f}% |")
    for p in res["pairs"]:
        L += ["", f"## Matched clocks: {p['what']}", "",
              f"`{p['var']}` against `{p['ref']}` in the same run (same cap). Cycles change at the two runs' own "
              "clocks, which under a cap can still differ.", "",
              "| run | clock MHz var / ref (mean) | slowest XCD var / ref | time % | cycles % (mean) | cycles % (slowest) |",
              "|---|---|---|---|---|---|"]
        for x in p["rows"]:
            L.append(f"| {x['label']} | {x['clk_var']:.0f} / {x['clk_ref']:.0f} | {x['clk_slow_var']:.0f} / "
                     f"{x['clk_slow_ref']:.0f} | {x['us_pct']:+.2f} | {x['cycles_pct']:+.2f} | {x['cycles_slowest_pct']:+.2f} |")
        a, b = p["capped_cycles_pct"]
        c, d = p["capped_cycles_slowest_pct"]
        L += ["", f"Under every cap: cycles {a:+.2f} to {b:+.2f}% (mean XCD clock), {c:+.2f} to {d:+.2f}% (slowest XCD)."]
        if p["close_cycles_pct"]:
            a, b = p["close_cycles_pct"]
            c, d = p["close_cycles_slowest_pct"]
            L.append(f"Runs whose two clocks are within 30 MHz ({', '.join(p['close_clock_runs'])}): "
                     f"{a:+.2f} to {b:+.2f}% (mean), {c:+.2f} to {d:+.2f}% (slowest).")
    z = res["predictions"]["zeros_to_randn"]
    L += ["", "## Predicting the random-data time from a zeros run", "",
          "The clock comes from a random-data run; the cycles from zeros, either its own uncapped cycles or its "
          "cycles under a cap near the random-data clock.", "",
          "| clock used | random normal, measured us | zeros uncapped us | zeros' own cycles at the random-data clock | "
          "zeros' capped cycles at the random-data clock |", "|---|---|---|---|---|"]
    for key, name in (("cycles", "mean XCD"), ("cycles_slowest", "slowest XCD")):
        q = z[key]
        caps = ", ".join(f"{c['us']:.1f} ({c['run'].removeprefix('lock_')})" for c in q["zeros_capped_cycles_at_randn_clock_us"])
        L.append(f"| {name} ({q['randn_clock_mhz']:.0f} MHz) | {q['measured_randn_us']:.2f} | {q['zeros_uncapped_us']:.2f} | "
                 f"{q['zeros_own_cycles_at_randn_clock_us']:.1f} | {caps} |")
    s = res["predictions"]["no_global"]
    L += ["", "## A stripped kernel at the real kernel's clock", "",
          f"Full v9 uncapped: {s['full_uncapped_us']:.2f} us. Deleting every global load: {s['uncapped_us_pct']:+.1f}% "
          f"time uncapped. Under the caps: cycles {s['capped_cycles_pct'][0]:+.2f} to {s['capped_cycles_pct'][1]:+.2f}% "
          f"(mean XCD), {s['capped_cycles_slowest_pct'][0]:+.2f} to {s['capped_cycles_slowest_pct'][1]:+.2f}% (slowest XCD). "
          f"Applied to the full kernel's own time: {s['predicted_us_range'][0]:.1f} to {s['predicted_us_range'][1]:.1f} us."]
    L += ["", "## Uncapped fills and ablation (for reference)", "",
          "| run | condition | clock MHz (mean / slowest) | us | cycles (mean) | cycles (slowest) |", "|---|---|---|---|---|---|"]
    for grp in ("fills", "ablation"):
        for run, d in res[grp].items():
            for name, p in d.items():
                L.append(f"| {run} | {name} | {p['clk_mhz']:.0f} / {p['clk_slowest_mhz']:.0f} | {p['us']:.3f} | "
                         f"{p['cycles']:,.0f} | {p['cycles_slowest']:,.0f} |")
    return "\n".join(L) + "\n"


def main():
    os.makedirs(OUT, exist_ok=True)
    res = analyse()
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    text = summary(res)
    open(os.path.join(OUT, "summary.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
