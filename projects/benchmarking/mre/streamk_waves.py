"""Wave quantization of a data-parallel GEMM, at and below the power limit (the stream-K argument).

The stream-K argument: a data-parallel GEMM with T tiles on P = 256 CUs runs ceil(T / P) waves, so
its time is a staircase in T and the last, partial wave wastes the idle CUs. That assumes each wave
takes the same time whatever the number of busy CUs. tile_power.py showed the clock depends on how
many CUs are busy, so here the same kernel runs T = 16 to 768 tiles (M = 4096, N = 16 T, K = 8192,
256x256 tile) with two input fills:
  randn  power-bound: at the 1,400 W limit from 256 tiles on
  zeros  the same code and memory traffic, but the multipliers barely toggle: 970 W at 256 tiles,
         limiter off (blog/fills)

Each run as in tile_power.py (per-tensor rotating copies in the fill, flush read, graph of at least
4 ms, sampler, IDLE_S idle, RUN_S of back-to-back replays with an event after each, IDLE_S idle),
specs shuffled within each repeat.

    HIP_VISIBLE_DEVICES=1 python3 streamk_waves.py        # ~16 min -> results/stop/streamk_waves/
    python3 streamk_waves.py --summary
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np

import stop_common as sc
import tile_power as tp

OUT = os.path.join(sc.RESULTS, "streamk_waves")
K = 8192
M = 4096
CUS = 256
TILES = (16, 32, 64, 128, 192, 240, 256, 272, 320, 384, 448, 512, 528, 640, 768)
FILLS = ("randn", "zeros")
REPS = 2
IDLE_S = 1.0
RUN_S = 10.0
STEADY = (5.0, 10.0)


def spec_of(tiles, fill):
    N = 16 * tiles
    return dict(kind="gemm", M=M, N=N, K=K, tile=(256, 256), fill=fill,
                label=f"GEMM {M}x{N}x{K}, 256x256 tile ({tiles} tiles), {fill}")


def worker(spec):
    from timing_common import boundary, rotation
    out, tag = spec["out"], spec["tag"]
    ks = spec_of(spec["tiles"], spec["fill"])
    if "M" in spec:  # --shapes: the same tile count as another M x N
        ks.update(M=spec["M"], N=spec["N"], label=f"GEMM {spec['M']}x{spec['N']}x{K}, 256x256 tile, {spec['fill']}")
        assert spec["M"] // 256 * (spec["N"] // 256) == spec["tiles"], spec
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
    return f"{m['tiles']} tiles, {m['fill']}, {m['replays']} replays of {m['n']}"


def specs(reps, run_s):
    out = []
    for rep in range(reps):
        block = [dict(tag=f"{f}_t{T}_r{rep}", tiles=T, fill=f, rep=rep, run_s=run_s) for f in FILLS for T in TILES]
        random.Random(271 + rep).shuffle(block)
        out += block
    return out


SHAPES = [(4096, 4096), (2048, 8192), (8192, 2048), (1024, 16384), (4096, 3840), (3840, 4096), (4096, 12288),
          (12288, 4096)]  # --shapes: zeros only


def shape_specs(reps, run_s):
    out = []
    for rep in range(reps):
        block = [dict(tag=f"zeros_{Mi}x{Ni}_r{rep}", tiles=Mi // 256 * (Ni // 256), fill="zeros", M=Mi, N=Ni, rep=rep,
                      run_s=run_s) for Mi, Ni in SHAPES]
        random.Random(577 + rep).shuffle(block)
        out += block
    return out


def shape_summary(out):
    rows = {}
    for f in sorted(os.listdir(out)):
        if not (f.endswith(".json") and f.startswith("zeros_")):
            continue
        m, r, p = tp.load(out, f[:-5])
        a, b = STEADY
        s = (p["t"] >= a) & (p["t"] <= b)
        q = sc.pm_between(p, a + r["start_s"][0], b + r["start_s"][0])
        us = sc.mean_between(r, a, b)
        clk = float(p["clk_mhz"][s].mean())
        rows.setdefault((m["tiles"], m["M"], m["N"]), []).append((us, clk, us * clk / 1e3, q["socket_w"], q["ppt"]))
    L = ["# Zeros: the same tile count as different shapes (`streamk_waves.py --shapes`)", "",
         "Does the clock dip below the power limit follow the tile count or the shape? Mean of the runs.", ""]
    L += sc.md_table(["tiles", "M x N", "runs", "us per dispatch", "clock MHz", "kcycles", "socket W", "at PPT limit"],
                     [[T, f"{Mi} x {Ni}", len(v)] + [f"{np.mean([x[i] for x in v]):{fm}}" for i, fm in
                      enumerate([".1f", ".0f", ".0f", ".0f", ".2f"])] for (T, Mi, Ni), v in sorted(rows.items())])
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def row(m, r, p):
    a, b = STEADY
    if sc.duration(r) < b:
        a, b = sc.duration(r) / 2, sc.duration(r)
    s = (p["t"] >= a) & (p["t"] <= b)
    q = sc.pm_between(p, a + r["start_s"][0], b + r["start_s"][0])
    us = sc.mean_between(r, a, b)
    T = m["tiles"]
    clk = p["clk_mhz"][s].mean(axis=0)
    return dict(fill=m["fill"], tiles=T, rep=m["rep"], us=us, tflops=2 * M * 16 * T * K / (us * 1e-6) / 1e12,
                clk=float(clk.mean()), clk_min=float(clk.min()), socket_w=q["socket_w"], xcd_w=q["xcd_w"],
                hbm_w=q["hbm_w"], aid_w=float(p["aid_w"][s].mean()), ppt=q["ppt"], socket_c=q["socket_c"],
                dram_gbps=q["dram_gbps"])


def power_model(fills, tiles, mean):
    """Multi-wave times predicted from the single-wave runs: the clock of the single-wave run with the
    same average fraction of CUs busy, u = T / (CUS x waves), and cycles per wave as a straight line in
    the clock (memory latency costs more cycles at a higher clock)."""
    L = ["## A power term: multi-wave times from the single-wave runs", "",
         f"Model: waves x cycles(f) / f, with f the clock of the single-wave run at {CUS} u tiles, "
         f"u = T / ({CUS} x waves) (the average fraction of CUs busy over the dispatch), and cycles(f) a straight "
         "line fitted to the single-wave runs. Classic: waves x the time of 256 tiles.", ""]
    for f in fills:
        one = [T for T in tiles if T <= CUS]
        clk1 = np.array([mean(f, T, "clk") for T in one])
        kc1 = np.array([mean(f, T, "us") for T in one]) * clk1
        a, b = np.polyfit(clk1, kc1, 1)
        full = mean(f, CUS, "us")
        rows = []
        for T in tiles:
            if T <= CUS:
                continue
            W = math.ceil(T / CUS)
            fp = float(np.interp(CUS * T / (CUS * W), one, clk1))
            pred = W * (a * fp + b) / fp
            us = mean(f, T, "us")
            rows.append([T, W, f"{T / (CUS * W):.2f}", f"{us:.1f}", f"{us / (W * full):.3f}", f"{us / pred:.3f}",
                         f"{fp:.0f} / {mean(f, T, 'clk'):.0f}"])
        L += [f"{f}:", ""]
        L += sc.md_table(["tiles", "waves", "u", "measured us", "measured / classic", "measured / power model",
                          "model / measured clock MHz"], rows)
        L += [""]
    return L


def summary(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tags = sorted(f[:-5] for f in os.listdir(out) if f.endswith(".json") and f != "rows.json")
    rows = [row(*tp.load(out, t)) for t in tags]
    json.dump(rows, open(os.path.join(out, "rows.json"), "w"), indent=1)
    agg = {}
    for x in rows:
        agg.setdefault((x["fill"], x["tiles"]), []).append(x)
    mean = lambda f, T, k: float(np.mean([x[k] for x in agg[(f, T)]])) if (f, T) in agg else float("nan")
    fills = [f for f in FILLS if any(k[0] == f for k in agg)]
    tiles = sorted({k[1] for k in agg})

    L = ["# Wave quantization at and below the power limit (`streamk_waves.py`)", "",
         f"AITER's gemm_pb kernel (256x256 tile, K = {K}) at M = {M}, N = 16 T, so T tiles on {CUS} CUs run "
         f"ceil(T / {CUS}) waves. Inputs randn (power-bound) or zeros (same code, 970 W at 256 tiles, limiter off). "
         f"Per run: rotating per-tensor copies, a 512 MiB flush read, a graph of at least 4 ms replayed back to back "
         f"for {RUN_S:.0f} s with an event after each, the 1 ms firmware sampler. Steady state: {STEADY[0]:.0f} to "
         f"{STEADY[1]:.0f} s. Mean of {REPS} runs (shuffled).", "",
         f"Classic model: ceil(T / {CUS}) x the time of {CUS} tiles (each wave as long as a full one). Ideal (what "
         f"stream-K aims at): T / {CUS} x the time of {CUS} tiles.", ""]
    for f in fills:
        full = mean(f, CUS, "us")
        L += [f"## {f}", ""]
        L += sc.md_table(["tiles", "waves", "us per dispatch", "TFLOPS", "clock MHz (slowest XCD)", "socket W",
                          "XCD W", "at PPT limit", "measured / classic model", "measured / ideal"],
                         [[T, math.ceil(T / CUS), f"{mean(f, T, 'us'):.1f}", f"{mean(f, T, 'tflops'):.0f}",
                           f"{mean(f, T, 'clk'):.0f} ({mean(f, T, 'clk_min'):.0f})", f"{mean(f, T, 'socket_w'):.0f}",
                           f"{mean(f, T, 'xcd_w'):.0f}", f"{mean(f, T, 'ppt'):.2f}",
                           f"{mean(f, T, 'us') / (math.ceil(T / CUS) * full):.3f}",
                           f"{mean(f, T, 'us') / (T / CUS * full):.3f}"] for T in tiles if (f, T) in agg])
        L += [""]
    L += power_model(fills, tiles, mean)
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    cols = dict(randn="C3", zeros="C0")
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.8))
    tt = np.arange(1, max(tiles) + 1)
    for f in fills:
        full = mean(f, CUS, "us")
        T = np.array([t for t in tiles if (f, t) in agg])
        us = np.array([mean(f, t, "us") for t in T])
        fl = 2 * M * 16 * T * K
        axs[0].plot(T, fl / (us * 1e-6) / 1e12, "o-", color=cols[f], label=f"{f}: measured")
        axs[0].plot(tt, 2 * M * 16 * tt * K / (np.ceil(tt / CUS) * full * 1e-6) / 1e12, "--", color=cols[f], lw=1,
                    label=f"{f}: classic model (every wave as long as a full one)")
        axs[1].plot(T, [mean(f, t, "clk") for t in T], "o-", color=cols[f], label=f"{f}")
        axs[2].plot(T, us / (np.ceil(T / CUS) * full), "o-", color=cols[f], label=f"{f}")
    for v in (256, 512):
        for a in axs:
            a.axvline(v, color="0.7", lw=0.8, ls=":")
    axs[0].set_ylabel("TFLOPS")
    axs[0].set_title("throughput against tiles (the stream-K picture)")
    axs[1].axhline(2400, color="k", ls="--", lw=0.8)
    axs[1].set_ylabel("clock, mean of XCDs (MHz)")
    axs[1].set_title("clock")
    axs[2].axhline(1, color="k", ls="--", lw=0.8)
    axs[2].set_ylabel("measured time / classic model")
    axs[2].set_title("how far below the staircase (1 = classic model holds)")
    for a in axs:
        a.set_xlabel(f"tiles (one per CU per wave; {CUS} CUs)")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle("gemm_pb's kernel, 16 to 768 tiles: randn (power-bound) against zeros (970 W at 256 tiles)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "waves.png"), dpi=110)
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
    ap.add_argument("--shapes", action="store_true", help="zeros at fixed tile counts as different shapes")
    a = ap.parse_args()
    if a.shapes:
        out = a.out if a.out != OUT else OUT + "_shapes"
        if not a.summary:
            sc.run_specs(__file__, shape_specs(a.reps, a.run_s), out, describe=describe)
        shape_summary(out)
        return
    if not a.summary:
        sc.run_specs(__file__, specs(a.reps, a.run_s), a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
