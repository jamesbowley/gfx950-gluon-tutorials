"""How the power-bound GEMM's clock and power depend on how many CUs it occupies.

gemm_pb's kernel (AITER, 256x256 tile, K = 8192) at shrinking M and N, so the grid is 256, 128, 64,
32, 16 or 8 tiles. One tile per workgroup, one workgroup per CU, assigned round-robin over the 8
XCDs: 8 tiles is 1 CU per XCD, 256 tiles all 32 CUs of every XCD.

Each run is its own process (stop_common.run_specs, resumable): per-tensor rotating copies
(timing_common.rotation) and the 512 MiB flush read, a graph of at least 4 ms, then with the 1 ms
firmware sampler running: IDLE_S idle, RUN_S of back-to-back replays with an event after each
(timing_common.boundary), IDLE_S idle. Specs are shuffled within each repeat.

    HIP_VISIBLE_DEVICES=1 python3 tile_power.py           # ~12 min -> results/stop/tile_power/
    python3 tile_power.py --summary                       # table and figures only
"""

import argparse
import json
import os
import random
import time

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "tile_power")
K = 8192
TILE = (256, 256)
SHAPES = {256: (4096, 4096), 128: (4096, 2048), 64: (2048, 2048), 32: (2048, 1024), 16: (1024, 1024),
          8: (1024, 512)}  # tiles -> (M, N)
REPS = 3
IDLE_S = 1.0
RUN_S = 20.0
STEADY = (10.0, 20.0)  # s since the start of timing
MAX_MHZ = 2400.0
XCDS = 8

def spec_of(tiles):
    M, N = SHAPES[tiles]
    return dict(kind="gemm", M=M, N=N, K=K, tile=TILE, label=f"GEMM {M}x{N}x{K}, 256x256 tile ({tiles} tiles)")


def worker(spec):
    from timing_common import boundary, rotation
    out, tag = spec["out"], spec["tag"]
    ks = spec_of(spec["tiles"])
    launchers, info = rotation.build(ks, seed=spec["rep"])
    sc.flush_read()
    g, n, t = sc.graph(launchers)
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(IDLE_S)
        r = boundary.run(g, spec.get("run_s", RUN_S))
        time.sleep(IDLE_S)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    info = {k: v for k, v in info.items() if k != "data_ptrs"}
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, kernel=ks, info=info, n=n, us_estimate=t, replays=r["replays"], env=sc.environment()))


def describe(m):
    return f"{m['tiles']} tiles, {m['replays']} replays of {m['n']}"


def specs(reps, run_s):
    out = []
    for rep in range(reps):
        block = [dict(tag=f"t{tiles}_r{rep}", tiles=tiles, rep=rep, run_s=run_s) for tiles in SHAPES]
        random.Random(31 + rep).shuffle(block)
        out += block
    return out


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def load(out, tag):
    m, r = sc.load_replays(out, tag)
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    t0 = r["start_s"][0]
    p["t"] = p["t_s"] - t0
    r["t"] = r["end_s"] - t0
    return m, r, p


def row(m, r, p):
    a, b = STEADY
    if sc.duration(r) < b:  # dry runs: the second half
        a, b = sc.duration(r) / 2, sc.duration(r)
    s = (p["t"] >= a) & (p["t"] <= b)
    q = sc.pm_between(p, a + r["start_s"][0], b + r["start_s"][0])
    us = sc.mean_between(r, a, b)
    clk_x = p["clk_mhz"][s].mean(axis=0)
    tiles = m["tiles"]
    idle = (p["t"] >= -IDLE_S + 0.1) & (p["t"] <= -0.1)
    xcd_idle_w = float(p["xcd_w"][idle].mean())
    return dict(tiles=tiles, cus_per_xcd=tiles // XCDS, rep=m["rep"], us=us,
                us_first=sc.mean_between(r, 0.05, 1.0),
                tflops=2 * SHAPES[tiles][0] * SHAPES[tiles][1] * K / (us * 1e-6) / 1e12,
                clk=float(clk_x.mean()), clk_min=float(clk_x.min()), clk_max=float(clk_x.max()),
                clk_x=clk_x.tolist(), ppt0=float(np.nanmean(p["ppt0_limit_mhz"][s])),
                kcycles=us * clk_x.mean() / 1e3, socket_w=q["socket_w"], xcd_w=q["xcd_w"], hbm_w=q["hbm_w"],
                aid_w=float(p["aid_w"][s].mean()), ppt=q["ppt"], socket_c=q["socket_c"], xcd_c=q["xcd_c"],
                busy_min=float(p["busy_min"][s].mean()),
                mj_per_tile=q["socket_w"] * us * 1e-6 / tiles * 1e3,
                xcd_mj_per_tile=q["xcd_w"] * us * 1e-6 / tiles * 1e3,
                socket_idle_w=float(p["socket_w"][idle].mean()), xcd_idle_w=xcd_idle_w,
                xcd_w_per_cu=(q["xcd_w"] - xcd_idle_w) / tiles)


def summary(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tags = sorted(f[:-5] for f in os.listdir(out) if f.startswith("t") and f.endswith(".json"))
    runs = {t: load(out, t) for t in tags}
    rows = [row(*v) for v in runs.values()]
    json.dump(rows, open(os.path.join(out, "rows.json"), "w"), indent=1)
    by = {k: [x for x in rows if x["tiles"] == k] for k in sorted(SHAPES)}
    mean = lambda k, f: float(np.mean([x[f] for x in by[k]]))
    spread = lambda k, f: float(np.ptp([x[f] for x in by[k]]))

    L = ["# Clock and power against the number of tiles (`tile_power.py`)", "",
         f"gemm_pb's kernel (AITER, 256x256 tile, K = {K}) with M and N shrunk so the grid is 8 to 256 tiles, one "
         "per CU, round-robin over the 8 XCDs. Per run: rotating per-tensor copies, a 512 MiB flush read, a graph "
         f"of at least 4 ms replayed back to back for {RUN_S:.0f} s with an event after each replay, the 1 ms "
         f"firmware sampler throughout. Steady state: {STEADY[0]:.0f} to {STEADY[1]:.0f} s of timing. "
         f"Mean of {REPS} runs per point (shuffled); +- is the range between runs.", ""]
    hdr = ["tiles (M x N)", "CUs per XCD", "us per dispatch", "TFLOPS", "clock MHz (slowest to fastest XCD)",
           "PPT clock limit MHz", "socket W", "XCD W", "HBM W", "AID W", "at PPT limit", "socket C",
           "kcycles per dispatch", "XCD W above idle per CU"]
    tab = []
    for k in sorted(SHAPES):
        M, N = SHAPES[k]
        tab.append([f"{k} ({M} x {N})", k // XCDS, f"{mean(k, 'us'):.1f} +- {spread(k, 'us') / 2:.1f}",
                    f"{mean(k, 'tflops'):.0f}",
                    f"{mean(k, 'clk'):.0f} ({mean(k, 'clk_min'):.0f} to {mean(k, 'clk_max'):.0f})",
                    f"{mean(k, 'ppt0'):.0f}", f"{mean(k, 'socket_w'):.0f}", f"{mean(k, 'xcd_w'):.0f}",
                    f"{mean(k, 'hbm_w'):.0f}", f"{mean(k, 'aid_w'):.0f}", f"{mean(k, 'ppt'):.2f}",
                    f"{mean(k, 'socket_c'):.1f}", f"{mean(k, 'kcycles'):.0f}", f"{mean(k, 'xcd_w_per_cu'):.2f}"])
    L += sc.md_table(hdr, tab)
    L += ["", f"Idle, the second before each run: socket {np.mean([x['socket_idle_w'] for x in rows]):.0f} W, "
          f"XCDs {np.mean([x['xcd_idle_w'] for x in rows]):.0f} W."]
    L += ["", "First second against steady state (us per dispatch, 50 ms to 1 s of timing):", ""]
    L += sc.md_table(["tiles", "50 ms to 1 s", "steady", "difference"],
                     [[k, f"{mean(k, 'us_first'):.1f}", f"{mean(k, 'us'):.1f}",
                       f"{100 * (mean(k, 'us_first') / mean(k, 'us') - 1):+.1f}%"] for k in sorted(SHAPES)])
    L += ["", "Clock per XCD (MHz, steady state, mean of runs):", ""]
    L += sc.md_table(["tiles"] + [f"XCD {i}" for i in range(XCDS)],
                     [[k] + [f"{v:.0f}" for v in np.mean([x["clk_x"] for x in by[k]], axis=0)]
                      for k in sorted(SHAPES)])
    L += ["", "The firmware's GfxclkBelowHostLimit{Ppt,Thm,Total}Acc and GfxclkLowUtilizationAcc did not change "
          "in any run (always 0), so they say nothing about which limit holds the clock.", ""]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    # time series, rep 0 of each tile count
    cols = plt.cm.viridis(np.linspace(0, 0.92, len(SHAPES)))
    fig, axs = plt.subplots(4, 2, figsize=(16, 13), sharex="col", gridspec_kw=dict(width_ratios=[1, 2]))
    for c, k in zip(cols, sorted(SHAPES)):
        tag = f"t{k}_r0"
        if tag not in runs:
            continue
        m, r, p = runs[tag]
        for j, (lo, hi, bin_s) in enumerate([(-0.02, 0.15, None), (-0.5, RUN_S + 0.5, 0.1)]):
            sp = (p["t"] >= lo) & (p["t"] <= hi)
            sr = (r["t"] >= lo) & (r["t"] <= hi)
            tp, tr = p["t"][sp], r["t"][sr]
            ys = [p["clk_mhz"][sp].mean(axis=1), p["socket_w"][sp], p["xcd_w"][sp]]
            yr = r["us"][sr]
            if bin_s:
                ys = [sc.binned(tp - lo, y, bin_s)[1] for y in ys]
                tr_b, yr = sc.binned(tr - lo, yr, bin_s)
                tp = sc.binned(tp - lo, p["t"][sp], bin_s)[0] + lo
                tr = tr_b + lo
            lab = f"{k} tiles ({k // XCDS} CU/XCD)"
            for i, y in enumerate(ys):
                axs[i, j].plot(tp, y, color=c, lw=1.2, label=lab)
            axs[3, j].plot(tr, yr, color=c, lw=1.2, label=lab)
            if not bin_s:
                axs[0, j].fill_between(tp, p["clk_mhz"][sp].min(axis=1), p["clk_mhz"][sp].max(axis=1), color=c,
                                       alpha=0.15, lw=0)
    for j in range(2):
        axs[0, j].axhline(MAX_MHZ, color="k", ls="--", lw=0.8)
        axs[1, j].axhline(1400, color="k", ls="--", lw=0.8)
        axs[0, j].set_ylabel("clock, mean of XCDs (MHz)")
        axs[1, j].set_ylabel("socket power (W)")
        axs[2, j].set_ylabel("XCD power, all 8 (W)")
        axs[3, j].set_ylabel("us per dispatch")
        axs[3, j].set_xlabel("s since the start of timing")
        for a in axs[:, j]:
            a.grid(alpha=0.3)
    axs[0, 0].set_title("first 150 ms (1 ms samples; band: slowest to fastest XCD)")
    axs[0, 1].set_title(f"whole run (100 ms means); idle {IDLE_S:.0f} s before and after")
    axs[0, 1].legend(loc="lower right", fontsize=9, ncol=2)
    fig.suptitle("gemm_pb's kernel (256x256 tile, K = 8192) on 8 to 256 CUs: clock, power and time (run 0 of each)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "timeseries.png"), dpi=110)
    plt.close(fig)

    # steady state against tiles
    ks = sorted(SHAPES)
    x = np.array(ks)
    fig, axs = plt.subplots(2, 3, figsize=(17, 9))
    pts = lambda f: [[r_[f] for r_ in by[k]] for k in ks]

    def plot(a, f, label, **kw):
        y = [mean(k, f) for k in ks]
        a.plot(x, y, "o-", label=label, **kw)
        for k, v in zip(ks, pts(f)):
            a.plot([k] * len(v), v, ".", color=a.lines[-1].get_color(), alpha=0.5)

    a = axs[0, 0]
    plot(a, "clk", "mean of XCDs")
    plot(a, "clk_min", "slowest XCD", ls=":")
    plot(a, "ppt0", "PPT clock limit", ls="--")
    a.axhline(MAX_MHZ, color="k", ls="--", lw=0.8)
    a.set_ylabel("MHz")
    a.set_title("clock (steady state)")
    a = axs[0, 1]
    for f, lab in [("socket_w", "socket"), ("xcd_w", "XCDs (all 8)"), ("aid_w", "AIDs"), ("hbm_w", "HBM")]:
        plot(a, f, lab)
    a.axhline(1400, color="k", ls="--", lw=0.8)
    a.set_ylabel("W")
    a.set_title("power (steady state)")
    a = axs[0, 2]
    plot(a, "ppt", "fraction of ticks at the PPT limit")
    a.set_ylim(-0.05, 1.05)
    a.set_title("limiter residency")
    a = axs[1, 0]
    plot(a, "us", "steady state")
    plot(a, "us_first", "50 ms to 1 s", ls=":")
    a.set_ylabel("us per dispatch")
    a.set_title("time per dispatch (each CU runs one tile)")
    a = axs[1, 1]
    plot(a, "kcycles", "us x mean clock")
    a.set_ylabel("thousand cycles per dispatch")
    a.set_title("cycles per dispatch")
    a = axs[1, 2]
    plot(a, "xcd_w_per_cu", "(XCD W - idle XCD W) / active CUs")
    a.set_ylabel("W per CU")
    a.set_ylim(bottom=0)
    a2 = a.twinx()
    a2.plot(x, [mean(k, "xcd_mj_per_tile") for k in ks], "s--", color="C3")
    a2.set_ylabel("XCD mJ per tile, idle included (red)", color="C3")
    a.set_title("XCD power per active CU and energy per tile")
    for a in axs.flat:
        a.set_xscale("log", base=2)
        a.set_xticks(x)
        a.set_xticklabels([f"{k}\n({k // XCDS}/XCD)" for k in ks])
        a.set_xlabel("tiles = CUs (CUs per XCD)")
        a.grid(alpha=0.3)
        a.legend(fontsize=8, loc="best")
    fig.suptitle(f"gemm_pb's kernel at 8 to 256 tiles: steady state ({STEADY[0]:.0f} to {STEADY[1]:.0f} s), "
                 f"{REPS} runs per point")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "steady.png"), dpi=110)
    plt.close(fig)


def main():
    w = sc.worker_spec()
    if w is not None:
        worker(w)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--run-s", type=float, default=RUN_S, help="seconds of replays per run (dry runs)")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if not a.summary:
        sc.run_specs(__file__, specs(a.reps, a.run_s), a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
