"""The 4096x4096x8192 fp16 GEMM (AITER gfx950 a16w16 kernel) with four tiles, 1000 back-to-back
dispatches each, timed per dispatch with rocprofv3 --kernel-trace.

Every tile reads the same inputs (seeded), either rotated over 3 sets (D = 160 MiB per set, the
ceil(L/D) + 1 rule for L = 256 MiB) or 4 sets (one more, to check the rule), or one set reused
every dispatch. One process per run,
in shuffled order: check the result, 2 s idle, then one graph of 1000 dispatches under the
trace (roctx region) with an event pair around it and the 1 ms firmware sampler running.

    HIP_VISIBLE_DEVICES=5 python tiles_1000.py --out results/tiles_1000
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
ROTATIONS = {"rotating (4 sets)": 4, "rotating (3 sets)": 3, "same inputs (1 set)": 1}
ITERS = 1000

def make_sets(tile, n_sets):
    import torch
    from timing_common import kernels
    fs = []
    for s in range(n_sets):
        torch.manual_seed(1234 + s)
        launch, check, info = kernels.make_skinny(K, M=M, N=N, tile=tile)
        if s == 0:
            check()
        fs.append(launch)
    return fs, info


def worker(spec, path):
    import torch
    from timing_common import pm_sampler as pm, rotating
    p = json.loads(spec)
    tile = tuple(p["tile"])
    fs, info = make_sets(tile, p["sets"])
    seq = [fs[i % len(fs)] for i in range(ITERS)]
    g, d = rotating.capture(seq, min_d=ITERS)
    tr = ctypes.CDLL(rotating.roctx_path())
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    npz = path.replace(".json", "_pm.npz")
    with pm.PmSampler(pm.bdf_of_current_device(), npz):
        time.sleep(2.0)
        tr.roctxProfilerResume(0)
        a.record()
        g.replay()
        b.record()
        tr.roctxProfilerPause(0)
        b.synchronize()
        time.sleep(0.2)
    json.dump(dict(tile=list(tile), sets=p["sets"], d=d, event_us=a.elapsed_time(b) * 1e3 / d,
                   flops=info["flops"], bytes=info["bytes"], npz=npz), open(path, "w"))


def run(p, out, tag):
    meta = os.path.join(out, tag + ".json")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    cmd = ["rocprofv3", "--kernel-trace", "--selected-regions", "--output-format", "csv", "-d", out,
           "-o", tag, "--", sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p), meta]
    pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(tag + " failed")
    m = json.load(open(meta))
    path = glob.glob(os.path.join(out, "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
    recs = sorted((int(r["Dispatch_Id"]), int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
                  for r in csv.DictReader(open(path)) if "gemm" in r["Kernel_Name"])
    m["start_ns"] = [s for _, s, _ in recs]
    m["dur_us"] = [(e - s) / 1e3 for _, s, e in recs]
    return m


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from timing_common import pm_sampler as pm
    runs = [json.loads(l) for l in open(os.path.join(out, "runs.jsonl"))]
    rots = [(k, v) for k, v in ROTATIONS.items() if any(r["sets"] == v for r in runs)]
    fig, axs = plt.subplots(3, len(rots), figsize=(7 * len(rots), 10), sharex="col", squeeze=False)
    cols = {tuple(t): c for t, c in zip(TILES, ("C0", "C1", "C2", "C3"))}
    rows = []
    for ci, (rname, n_sets) in enumerate(rots):
        for r in sorted([r for r in runs if r["sets"] == n_sets], key=lambda r: TILES.index(tuple(r["tile"]))):
            t = tuple(r["tile"])
            dur = np.array(r["dur_us"])
            tf = r["flops"] / dur / 1e6
            lab = f"{t[0]}x{t[1]}: median {np.median(dur[100:]):.1f} us, {np.median(tf[100:]):.0f} TFLOPS"
            t0 = r["start_ns"][0]
            tms = (np.array(r["start_ns"]) - t0) / 1e6
            axs[0][ci].plot(tms, dur, ".", ms=1.5, color=cols[t], alpha=0.35)
            k = 25
            axs[0][ci].plot(tms[k // 2:len(dur) - k // 2], np.convolve(dur, np.ones(k) / k, mode="valid"),
                            color=cols[t], lw=1.2, label=lab)
            w = pm.windows(pm.load(r["npz"]))
            tt = (w["host_ns"] - t0) / 1e6
            sel = (tt > -20) & (tt < (r["start_ns"][-1] - t0) / 1e6 + 20)
            axs[1][ci].plot(tt[sel], w["socket_w"][sel], color=cols[t], lw=1, label=f"{t[0]}x{t[1]}")
            axs[2][ci].plot(tt[sel], w["clk_mhz"][sel].mean(axis=1), color=cols[t], lw=1, label=f"{t[0]}x{t[1]}")
            busy = (tt > 0) & (tt < (r["start_ns"][-1] - t0) / 1e6)
            rows.append(dict(rotation=rname, tile=f"{t[0]}x{t[1]}", event_us=round(r["event_us"], 2),
                             trace_median_us=round(float(np.median(dur)), 2),
                             trace_median_after_100_us=round(float(np.median(dur[100:])), 2),
                             trace_first_10_us=round(float(np.mean(dur[:10])), 1),
                             tflops_after_100=round(float(np.median(tf[100:])), 0),
                             power_w=round(float(w["socket_w"][busy].mean()), 0),
                             clock_mhz=round(float(w["clk_mhz"][busy].mean()), 0),
                             hbm_over_d=round(float(w["dram_gbps"][busy].mean()) * 1e3 * float(np.median(dur)) / r["bytes"], 2)))
        axs[0][ci].set(title=f"4096x4096x8192, {rname}: 1000 dispatches after 2 s idle",
                       ylabel="kernel time (us), rocprofv3; line: 25-dispatch mean")
        axs[0][ci].legend(fontsize=8)
        axs[1][ci].set(ylabel="socket power (W), 1 ms", xlabel="ms since first dispatch")
        axs[2][ci].set(ylabel="GFX clock (MHz), mean of XCDs", xlabel="ms since first dispatch")
        axs[1][ci].axhline(1400, color="0.6", ls="--", lw=0.8)
        axs[1][ci].legend(fontsize=8)
    lo = min(np.percentile(r["dur_us"], 1) for r in runs) * 0.97
    hi = max(np.percentile(r["dur_us"], 99) for r in runs) * 1.03
    for ci in range(len(rots)):
        axs[0][ci].set_ylim(lo, hi)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "tiles_1000.png"), dpi=110)
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
    keys = list(rows[0])
    print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in keys) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tiles_1000")
    ap.add_argument("--worker", nargs=2)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.worker:
        return worker(*a.worker)
    out = os.path.abspath(a.out)
    if a.plot:
        return plot(out)
    os.makedirs(out, exist_ok=True)
    runs = [dict(tile=list(t), sets=n) for t in TILES for n in ROTATIONS.values()]
    random.Random(0).shuffle(runs)
    with open(os.path.join(out, "runs.jsonl"), "w") as f:
        for i, p in enumerate(runs):
            m = run(p, out, f"r{i}_{p['tile'][0]}x{p['tile'][1]}_s{p['sets']}")
            f.write(json.dumps(m) + "\n")
            f.flush()
            print(f"tile {p['tile']} sets {p['sets']}: event {m['event_us']:.1f} us, trace median "
                  f"{np.median(m['dur_us']):.1f} us", flush=True)
    plot(out)


if __name__ == "__main__":
    main()
