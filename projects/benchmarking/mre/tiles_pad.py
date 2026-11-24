"""The 4096x4096x8192 fp16 GEMM (AITER gfx950 a16w16) with four tiles: how many rotating sets each
needs, and what padding the row stride does.

K = 8192 makes the row stride of A and B 16 KiB, a multiple of 512 bytes, which the MI300/MI350
workload optimization guide says hotspots L2 channels. Padded runs use a leading dimension of
K + 128 (stride 16,640 bytes).

One process per (tile, sets, pad, repeat), in shuffled order, under rocprofv3 --kernel-trace:
  idle   2 s idle, then one traced graph of 1000 dispatches (the run starts from idle)
  warm   then about 1 s of untraced replays, then one more traced graph of 1000 dispatches
Each with an event pair and the PM sampler (HBM/D, clock, power over that replay).
A second pass runs each (tile, pad) at 3 sets under rocprofv3 --pmc for L2 latencies.

    HIP_VISIBLE_DEVICES=4 python tiles_pad.py --out results/tiles_pad
    python tiles_pad.py --out results/tiles_pad --plot
"""

import argparse
import csv
import ctypes
import glob
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = N = 4096
K = 8192
TILES = [(256, 256), (128, 256), (256, 128), (128, 128)]
SETS = [1, 3, 4, 5, 6]
PADS = [0, 128]
ITERS = 1000
PMC = "TCC_EA0_RDREQ_sum TCC_EA0_RDREQ_LEVEL_sum TCP_TCC_READ_REQ_sum TCP_TCC_READ_REQ_LATENCY_sum"


def worker(spec, path):
    import torch
    from timing_common import kernels, pm_sampler as pm, rotating
    p = json.loads(spec)
    tile = tuple(p["tile"])
    fs = []
    for s in range(p["sets"]):
        torch.manual_seed(1234 + s)
        launch, check, info = kernels.make_skinny(K, M=M, N=N, tile=tile, pad=p["pad"])
        if s == 0:
            check()
        fs.append(launch)
    g, d = rotating.capture([fs[i % len(fs)] for i in range(ITERS)], min_d=ITERS)
    tr = ctypes.CDLL(rotating.roctx_path())
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    a, b, c, e = Ev(), Ev(), Ev(), Ev()
    npz = path.replace(".json", "_pm.npz")
    with pm.PmSampler(pm.bdf_of_current_device(), npz):
        time.sleep(2.0)
        tr.roctxProfilerResume(0)
        a.record()
        g.replay()
        b.record()
        tr.roctxProfilerPause(0)
        a.synchronize()
        t_a = time.monotonic_ns()
        b.synchronize()
        t_b = time.monotonic_ns()
        n_warm = max(1, round(1.0 / (a.elapsed_time(b) * 1e-3)))
        for _ in range(n_warm):
            g.replay()
        tr.roctxProfilerResume(0)
        c.record()
        g.replay()
        e.record()
        tr.roctxProfilerPause(0)
        c.synchronize()
        t_c = time.monotonic_ns()
        e.synchronize()
        t_e = time.monotonic_ns()
        time.sleep(0.1)
    w = pm.windows(pm.load(npz))
    os.remove(npz)

    def pmw(t0, t1):
        s = (w["host_ns"] > t0) & (w["host_ns"] <= t1)
        return dict(dram_gbps=float(w["dram_gbps"][s].mean()), socket_w=float(w["socket_w"][s].mean()),
                    clk_mhz=float(w["clk_mhz"][s].mean()), slowest_xcd_mhz=float(w["clk_mhz"][s].mean(axis=0).min()),
                    windows=int(s.sum()))
    json.dump(dict(tile=list(tile), sets=p["sets"], pad=p["pad"], rep=p["rep"], d=d, flops=info["flops"],
                   bytes=info["bytes"], idle_event_us=a.elapsed_time(b) * 1e3 / d,
                   warm_event_us=c.elapsed_time(e) * 1e3 / d, warm_replays=n_warm,
                   idle_pm=pmw(t_a, t_b), warm_pm=pmw(t_c, t_e)), open(path, "w"))


def run(p, out, tag, mode="trace"):
    meta = os.path.join(out, tag + ".json")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    prof = ["--kernel-trace"] if mode == "trace" else ["--pmc", *PMC.split()]
    cmd = ["rocprofv3", *prof, "--selected-regions", "--output-format", "csv", "-d", out, "-o", tag, "--",
           sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p), meta]
    pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(tag + " failed")
    m = json.load(open(meta))
    os.remove(meta)
    if mode == "trace":
        path = glob.glob(os.path.join(out, "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
        recs = sorted((int(r["Dispatch_Id"]), int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
                      for r in csv.DictReader(open(path)) if "gemm" in r["Kernel_Name"])
        dur = [(e_ - s_) / 1e3 for _, s_, e_ in recs]
        assert len(dur) == 2 * ITERS, len(dur)
        m["idle_dur_us"], m["warm_dur_us"] = dur[:ITERS], dur[ITERS:]
    else:
        path = glob.glob(os.path.join(out, "**", f"{tag}_counter_collection.csv"), recursive=True)[0]
        per = {}
        for r in csv.DictReader(open(path)):
            if "gemm" in r["Kernel_Name"]:
                per.setdefault(int(r["Dispatch_Id"]), {})[r["Counter_Name"]] = float(r["Counter_Value"])
        ids = sorted(per)[-ITERS:]
        c = {k: float(np.median([per[i][k] for i in ids])) for k in per[ids[0]]}
        m.update(counters=c, ea_read_latency_cyc=c["TCC_EA0_RDREQ_LEVEL_sum"] / c["TCC_EA0_RDREQ_sum"],
                 tcp_l2_latency_cyc=c["TCP_TCC_READ_REQ_LATENCY_sum"] / c["TCP_TCC_READ_REQ_sum"])
    for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
        os.remove(f)
    return m


def summarize(out):
    runs = [json.loads(l) for l in open(os.path.join(out, "runs.jsonl")) if l.strip()]
    rows = []
    for tile in TILES:
        for pad in PADS:
            for sets in SETS:
                rs = [r for r in runs if tuple(r["tile"]) == tile and r["pad"] == pad and r["sets"] == sets
                      and "idle_dur_us" in r]
                if not rs:
                    continue
                row = dict(tile=f"{tile[0]}x{tile[1]}", pad=pad, sets=sets, n=len(rs))
                for win in ("idle", "warm"):
                    us = [float(np.mean(r[f"{win}_dur_us"][100 if win == "idle" else 0:])) for r in rs]
                    hbm = [r[f"{win}_pm"]["dram_gbps"] * 1e3 * np.mean(r[f"{win}_dur_us"]) / r["bytes"] for r in rs]
                    row.update({f"{win}_us": float(np.mean(us)), f"{win}_us_min": float(np.min(us)),
                                f"{win}_us_max": float(np.max(us)), f"{win}_hbm_over_d": float(np.mean(hbm)),
                                f"{win}_clk": float(np.mean([r[f"{win}_pm"]["clk_mhz"] for r in rs])),
                                f"{win}_slowest_xcd": float(np.mean([r[f"{win}_pm"]["slowest_xcd_mhz"] for r in rs])),
                                f"{win}_tflops": float(rs[0]["flops"] / np.mean(us) / 1e6)})
                pm_ = [r for r in runs if tuple(r["tile"]) == tile and r["pad"] == pad and "ea_read_latency_cyc" in r]
                if pm_ and sets == 3:
                    row.update(ea_read_latency_cyc=pm_[0]["ea_read_latency_cyc"],
                               tcp_l2_latency_cyc=pm_[0]["tcp_l2_latency_cyc"])
                rows.append(row)
    return rows


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = summarize(out)
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
    f = lambda v, n=1: "-" if v is None else f"{v:.{n}f}"
    L = ["Mean time per dispatch (us) over the repeats: idle = the 1000 dispatches after 2 s idle, without the first "
         "100; warm = 1000 dispatches after about 1 s of replays. HBM/D over the same replay.", "",
         "| tile | pad | sets | idle us | warm us (min to max) | warm TFLOPS | idle HBM/D | warm HBM/D | warm clock | "
         "warm slowest XCD | L2 EA read latency | L1 to L2 latency |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['tile']} | {r['pad']} | {r['sets']} | {f(r['idle_us'], 2)} | {f(r['warm_us'], 2)} "
                 f"({f(r['warm_us_min'], 2)} to {f(r['warm_us_max'], 2)}) | {f(r['warm_tflops'], 0)} | "
                 f"{f(r['idle_hbm_over_d'], 3)} | {f(r['warm_hbm_over_d'], 3)} | {f(r['warm_clk'], 0)} | "
                 f"{f(r['warm_slowest_xcd'], 0)} | {f(r.get('ea_read_latency_cyc'), 0)} | {f(r.get('tcp_l2_latency_cyc'), 0)} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    cols = dict(zip([f"{t[0]}x{t[1]}" for t in TILES], ("C0", "C1", "C2", "C3")))
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    for ri, win in enumerate(("idle", "warm")):
        for tile in cols:
            for pad, ls in ((0, "-"), (128, "--")):
                rs = sorted([r for r in rows if r["tile"] == tile and r["pad"] == pad], key=lambda r: r["sets"])
                if not rs:
                    continue
                x = [r["sets"] for r in rs]
                lab = f"{tile}, {'padded' if pad else 'unpadded'}"
                axs[ri][0].errorbar(x, [r[f"{win}_us"] for r in rs],
                                    yerr=[[r[f"{win}_us"] - r[f"{win}_us_min"] for r in rs],
                                          [r[f"{win}_us_max"] - r[f"{win}_us"] for r in rs]],
                                    fmt="o" + ls, color=cols[tile], ms=4, capsize=2, lw=1.2, label=lab)
                axs[ri][1].plot(x, [r[f"{win}_hbm_over_d"] for r in rs], "o" + ls, color=cols[tile], ms=4, lw=1.2,
                                label=lab)
        axs[ri][0].set(xlabel="rotating sets", ylabel="time per dispatch (us)",
                       title=f"{win}: time (bars: range over repeats)")
        axs[ri][1].set(xlabel="rotating sets", ylabel="HBM bytes per dispatch / D", title=f"{win}: HBM traffic")
        axs[ri][1].axhline(1, color="0.6", lw=0.8)
        for ax in axs[ri]:
            ax.grid(alpha=0.3)
    axs[0][0].legend(fontsize=7, ncol=2)
    fig.suptitle("4096x4096x8192 fp16, AITER, four tiles: rotating sets and row-stride padding (lda = ldb = K or K + 128)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "tiles_pad.png"), dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tiles_pad")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--worker", nargs=2)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.worker:
        return worker(*a.worker)
    out = os.path.abspath(a.out)
    if a.plot:
        return plot(out)
    os.makedirs(out, exist_ok=True)
    runs = [dict(tile=list(t), sets=s, pad=pd, rep=r) for r in range(a.repeats) for t in TILES for s in SETS
            for pd in PADS]
    random.Random(0).shuffle(runs)
    runs += [dict(tile=list(t), sets=3, pad=pd, rep=0, mode="pmc") for t in TILES for pd in PADS]
    with open(os.path.join(out, "runs.jsonl"), "a") as f:
        for i, p in enumerate(runs):
            mode = p.pop("mode", "trace")
            m = run(p, out, f"t{i}", mode)
            f.write(json.dumps(m) + "\n")
            f.flush()
            if mode == "trace":
                print(f"{i}/{len(runs)} tile {p['tile']} sets {p['sets']} pad {p['pad']}: idle "
                      f"{np.mean(m['idle_dur_us'][100:]):.1f} warm {np.mean(m['warm_dur_us']):.1f} us", flush=True)
            else:
                print(f"pmc tile {p['tile']} pad {p['pad']}: EA latency {m['ea_read_latency_cyc']:.0f}, "
                      f"L1-L2 {m['tcp_l2_latency_cyc']:.0f}", flush=True)
    plot(out)


if __name__ == "__main__":
    main()
