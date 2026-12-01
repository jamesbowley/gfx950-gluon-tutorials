"""Phase 1 of the stopping-time study: each kernel run back to back for 300 s from a cool GPU.

Per run (one process): the GPU first idles until its socket temperature stops falling (up to 5 min,
stop_common.cool_down); then the kernel's rotating sets are built, a graph of at least 4 ms is
captured, and the graph is replayed back to back for --seconds with an event after every replay,
the 1 ms firmware sampler running throughout (1 s idle before and after).

    HIP_VISIBLE_DEVICES=4 python3 stop_long.py --reps 3                 # 6 kernels x 3 runs
    HIP_VISIBLE_DEVICES=6 python3 stop_long.py --reps 1 --rep0 3        # one run each on GPU B
    python3 stop_long.py --summary                                      # -> long/summary.md, long.png

Steady state: the mean over the last 60 s (NaN for runs shorter than 120 s). Offsets: the mean over
50 ms-1 s, 1-10 s and 10-60 s against it. Settling time: the end of the last 1 s bin before the
steady window that is more than 0.5% (0.25%) away from it. %/C: slope of the 1 s means against the
socket temperature from 10 s on.
"""

import argparse
import os
import random
import time

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "long")
SECONDS = 300.0
IDLE_S = 1.0
COOL_MAX_S = 300.0


def worker(spec):
    import torch
    from timing_common import boundary
    launchers, info = sc.build(spec["kernel"], seed=spec.get("seed", spec["rep"]))
    g, n, t = sc.graph(launchers)
    torch.cuda.synchronize()
    out, tag = spec["out"], spec["tag"]
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(IDLE_S)
        r = boundary.run(g, spec["seconds"])
        time.sleep(IDLE_S)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, info=info, n=n, replays=r["replays"], us_estimate=t,
                      us=float(r["us"].mean() / n), env=sc.environment()))


def describe(m):
    return f"{m['kernel']} rep {m['rep']}: {m['replays']} replays of {m['n']} dispatches, {m['us']:.3f} us per dispatch"


def analyse(out, tag):
    m, r = sc.load_replays(out, tag)
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    ref = sc.steady(r)
    t0 = r["start_s"][0]
    T = sc.duration(r)
    st = sc.pm_between(p, t0 + max(0.0, T - sc.STEADY_S), t0 + T)
    first = sc.pm_between(p, t0, t0 + 1.0)
    return dict(tag=tag, kernel=m["kernel"], rep=m["rep"], bdf=m["bdf"], us=ref, us_all=float(r["us"].mean()),
                seconds=T, offsets=sc.offsets(r, ref), settle_05=sc.settling_time(r, ref, 0.5),
                settle_025=sc.settling_time(r, ref, 0.25), pm=st, pm_first=first,
                pct_per_c=sc.pct_per_c(r, p, ref), cooling=m.get("cooling", {}))


def summary(out):
    import glob
    import json
    tags = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(out, "*.json")) if not f.endswith("summary.json"))
    rows = [analyse(out, t) for t in tags]
    order = list(sc.KERNELS)
    rows.sort(key=lambda x: (x["bdf"], order.index(x["kernel"]), x["rep"]))
    f = sc.fmt
    L = ["# Long runs from a cool GPU", "",
         "Time per dispatch over back-to-back replays (graphs of at least 4 ms, an event after every replay). "
         "Steady: mean over the last 60 s. Offsets: mean over the window against steady. Settling: end of the last 1 s "
         "bin more than 0.5% (0.25%) from steady. W, PPT (fraction of ticks at the power limit), clocks and "
         "temperatures: means over the steady window (start: first second). %/C: slope against socket temperature.", "",
         "## Per run", ""]
    hdr = ["run", "GPU", "s", "steady us", "50ms-1s %", "1-10s %", "10-60s %", "settle 0.5% s", "settle 0.25% s",
           "W", "limit W", "PPT", "MHz", "slowest XCD MHz", "socket C start-end", "XCD C", "HBM C", "%/C", "cooled s"]
    tab = []
    for x in rows:
        p, q = x["pm"], x["pm_first"]
        tab.append([x["tag"], x["bdf"], f(x["seconds"], ".0f"), f(x["us"], ".3f")] + [f(o, "+.2f") for o in x["offsets"]]
                   + [f(x["settle_05"], ".0f"), f(x["settle_025"], ".0f"), f(p.get("socket_w"), ".0f"),
                      f(p.get("limit_w"), ".0f"), f(p.get("ppt"), ".2f"), f(p.get("clk_mhz"), ".0f"),
                      f(p.get("clk_slowest_mhz"), ".0f"), f"{f(q.get('socket_c'), '.0f')}-{f(p.get('socket_c'), '.0f')}",
                      f(p.get("xcd_c"), ".0f"), f(p.get("hbm_c"), ".0f"), f(x["pct_per_c"], "+.3f"),
                      f(x["cooling"].get("cool_s"), ".0f")])
    L += sc.md_table(hdr, tab)
    L += ["", "## Per kernel and GPU (mean over runs; spread: min to max)", ""]
    hdr = ["kernel", "GPU", "runs", "steady us", "spread %", "50ms-1s %", "1-10s %", "10-60s %",
           "settle 0.5% s", "settle 0.25% s", "W", "PPT", "%/C"]
    tab = []
    with np.errstate(all="ignore"):
        for bdf in sorted({x["bdf"] for x in rows}):
            for k in order:
                xs = [x for x in rows if x["kernel"] == k and x["bdf"] == bdf]
                if not xs:
                    continue
                us = np.array([x["us"] for x in xs])
                mn = lambda key: float(np.nanmean([x[key] for x in xs]))
                off = np.nanmean([x["offsets"] for x in xs], axis=0)
                pmm = lambda key: float(np.nanmean([x["pm"].get(key, np.nan) for x in xs]))
                tab.append([k, bdf, len(xs), f(float(np.nanmean(us)), ".3f"),
                            f(float(100 * (np.nanmax(us) - np.nanmin(us)) / np.nanmean(us)), ".2f")]
                           + [f(float(o), "+.2f") for o in off]
                           + [f(mn("settle_05"), ".0f"), f(mn("settle_025"), ".0f"), f(pmm("socket_w"), ".0f"),
                              f(pmm("ppt"), ".2f"), f(mn("pct_per_c"), "+.3f")])
    L += sc.md_table(hdr, tab)
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(txt)
    plot(out, rows)


def plot(out, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = [k for k in sc.KERNELS if any(x["kernel"] == k for x in rows)]
    if not ks:
        return
    cols = -(-len(ks) // 2)
    fig, axs = plt.subplots(2, cols, figsize=(5.4 * cols, 8.5), squeeze=False)
    bdfs = sorted({x["bdf"] for x in rows})
    for ax, k in zip(axs.flat, ks):
        for x in [x for x in rows if x["kernel"] == k]:
            _, r = sc.load_replays(out, x["tag"])
            ref = x["us"] if np.isfinite(x["us"]) else float(r["us"][-max(1, len(r["us"]) // 5):].mean())
            t = r["end_s"] - r["start_s"][0]
            edges = np.geomspace(max(t[0], 1e-3), t[-1], 120)
            idx = np.digitize(t, edges)
            cnt = np.bincount(idx, minlength=len(edges) + 1)
            sm = np.bincount(idx, weights=r["us"], minlength=len(edges) + 1)
            ok = cnt > 0
            xs = np.concatenate([[0], edges])[ok]
            c = f"C{bdfs.index(x['bdf'])}"
            ax.semilogx(np.maximum(xs, t[0]), 100 * (sm[ok] / cnt[ok] / ref - 1), "-", color=c, lw=0.9,
                        alpha=0.85, label=f"{x['tag']} ({x['bdf']})")
        ax.axhline(0, color="k", lw=0.5)
        ax.set(title=sc.KERNELS[k]["label"], xlabel="time since start (s)", ylabel="time per dispatch vs steady (%)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6)
    for ax in list(axs.flat)[len(ks):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "long.png"), dpi=110)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--rep0", type=int, default=0)
    ap.add_argument("--kernels", default=",".join(sc.KERNELS))
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--seed", type=int, default=None, help="input data seed for every run (default: the rep)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    kernels = a.kernels.split(",")
    for k in kernels:
        assert k in sc.KERNELS, k
    specs = []
    for rep in range(a.rep0, a.rep0 + a.reps):
        block = [dict(tag=f"{k}_r{rep}", kernel=k, rep=rep, seconds=a.seconds, cool=True,
                      **({} if a.seed is None else dict(seed=a.seed))) for k in kernels]
        random.Random(1234 + rep).shuffle(block)
        specs += block
    sc.run_specs(__file__, specs, a.out, cool_max_s=COOL_MAX_S, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
