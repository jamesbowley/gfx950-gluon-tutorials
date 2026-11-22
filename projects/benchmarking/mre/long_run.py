"""The 4096x4096x8192 fp16 GEMM (AITER gfx950 a16w16, 256x256 tile) run back to back for 5 minutes,
timed three ways, with the 1 ms firmware sampler (power, clock) throughout. Inputs rotate over
3 sets (D = 160 MiB, the ceil(L/D) + 1 rule).

  graph_events    a graph of 999 dispatches (~0.19 s) replayed back to back, an event pair around
                  every replay (no synchronize between replays; at most 4 replays in flight)
  blocked_events  blocks of 4000 eager launches queued behind the blocking kernel, an event pair
                  around each block; the GPU spins while the host queues the next block
  graph_trace     the same graph replays with no events, every dispatch recorded by
                  rocprofv3 --kernel-trace

One process per method, run in sequence on one GPU, each after 30 s of idle.

    HIP_VISIBLE_DEVICES=4 python long_run.py --out results/long_run
    python long_run.py --out results/long_run --plot
"""

import argparse
import collections
import csv
import ctypes
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = N = 4096
K = 8192
TILE = (256, 256)
SETS = 3
GRAPH_D = 999
BLOCK = 4000
METHODS = ["graph_events", "blocked_events", "graph_trace"]


def worker(method, seconds, path):
    import torch
    from timing_common import blocker as blk, kernels, pm_sampler as pm, rotating
    fs = []
    for s in range(SETS):
        torch.manual_seed(1234 + s)
        launch, check, info = kernels.make_skinny(K, M=M, N=N, tile=TILE)
        if s == 0:
            check()
        fs.append(launch)
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    g = None
    if method != "blocked_events":
        g, d = rotating.capture([fs[i % SETS] for i in range(GRAPH_D)], min_d=GRAPH_D)
    b = blk.Blocker()
    b.block()
    b.release()
    torch.cuda.synchronize()
    npz = path.replace(".json", "_pm.npz")
    out = dict(method=method, flops=info["flops"], npz=npz)
    with pm.PmSampler(pm.bdf_of_current_device(), npz):
        time.sleep(2.0)
        ref = Ev()
        ref.record()
        ref.synchronize()
        t_ref = time.monotonic_ns()
        out["t_ref_ns"] = t_ref
        t_stop = t_ref + int(seconds * 1e9)
        if method == "graph_events":
            pend, ends, per = collections.deque(), [], []
            while time.monotonic_ns() < t_stop or pend:
                if time.monotonic_ns() < t_stop:
                    a, z = Ev(), Ev()
                    a.record()
                    g.replay()
                    z.record()
                    pend.append((a, z))
                if len(pend) > 4 or (time.monotonic_ns() >= t_stop and pend):
                    a, z = pend.popleft()
                    z.synchronize()
                    ends.append(ref.elapsed_time(z) * 1e6)
                    per.append(a.elapsed_time(z) * 1e3 / GRAPH_D)
            out.update(end_ns=ends, us=per, dispatches_per_point=GRAPH_D)
        elif method == "blocked_events":
            ends, per, i = [], [], 0
            while time.monotonic_ns() < t_stop:
                b.block()
                a, z = Ev(), Ev()
                a.record()
                for _ in range(BLOCK):
                    fs[i % SETS]()
                    i += 1
                z.record()
                b.release()
                z.synchronize()
                ends.append(ref.elapsed_time(z) * 1e6)
                per.append(a.elapsed_time(z) * 1e3 / BLOCK)
            out.update(end_ns=ends, us=per, dispatches_per_point=BLOCK, timed_out=b.timed_out())
        else:
            tr = ctypes.CDLL(rotating.roctx_path())
            tr.roctxProfilerResume(0)
            n = 0
            while time.monotonic_ns() < t_stop:
                g.replay()
                n += 1
            tr.roctxProfilerPause(0)
            torch.cuda.synchronize()
            out.update(replays=n)
        out["t_end_ns"] = time.monotonic_ns()
        time.sleep(1.0)
    json.dump(out, open(path, "w"))


def run(method, seconds, out):
    meta = os.path.join(out, method + ".json")
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", method, str(seconds), meta]
    env = dict(os.environ)
    if method == "graph_trace":
        env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
        cmd = ["rocprofv3", "--kernel-trace", "--selected-regions", "--output-format", "csv", "-d", out,
               "-o", method, "--"] + cmd
    p = subprocess.run(cmd, cwd=HERE, env=env)
    if p.returncode:
        raise SystemExit(method + " failed")
    m = json.load(open(meta))
    if method == "graph_trace":
        path = glob.glob(os.path.join(out, "**", "graph_trace_kernel_trace.csv"), recursive=True)[0]
        st, en = [], []
        with open(path) as f:
            for r in csv.DictReader(f):
                if "gemm" in r["Kernel_Name"]:
                    st.append(int(r["Start_Timestamp"]))
                    en.append(int(r["End_Timestamp"]))
        o = np.argsort(st)
        np.savez_compressed(os.path.join(out, "graph_trace_dispatches.npz"), start_ns=np.array(st)[o],
                            end_ns=np.array(en)[o])
        os.remove(path)
    return m


def series(out, method):
    """(time since start of timing in s, time per dispatch in us) per point, and the meta."""
    m = json.load(open(os.path.join(out, method + ".json")))
    if method == "graph_trace":
        z = np.load(os.path.join(out, "graph_trace_dispatches.npz"))
        t = (z["end_ns"] - m["t_ref_ns"]) / 1e9
        us = (z["end_ns"] - z["start_ns"]) / 1e3
        return t, us, m
    t = np.array(m["end_ns"]) / 1e9
    return t, np.array(m["us"]), m


def binned(t, y, width):
    edges = np.arange(0, t.max() + width, width)
    idx = np.digitize(t, edges) - 1
    xs, ys = [], []
    for i in range(len(edges) - 1):
        s = idx == i
        if s.any():
            xs.append(edges[i] + width / 2)
            ys.append(np.median(y[s]))
    return np.array(xs), np.array(ys)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from timing_common import pm_sampler as pm
    colors = dict(graph_events="C0", blocked_events="C1", graph_trace="C2")
    labels = dict(graph_events="graph, event pair per replay of 999",
                  blocked_events="blocked, event pair per block of 4000",
                  graph_trace="graph, rocprofv3 per dispatch (1 s medians)")
    rows = []
    figs = {}
    for name, xmax, pw in (("long_run", None, 1000), ("long_run_first10s", 10, 20)):
        fig, axs = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
        figs[name] = (fig, axs, xmax, pw)
    for method in METHODS:
        if not os.path.exists(os.path.join(out, method + ".json")):
            continue
        t, us, m = series(out, method)
        w = pm.windows(pm.load(m["npz"]))
        tw = (w["host_ns"] - m["t_ref_ns"]) / 1e9
        busy = (tw > 0) & (tw < (m["t_end_ns"] - m["t_ref_ns"]) / 1e9)
        for name, (fig, axs, xmax, pw) in figs.items():
            if method == "graph_trace":
                width = 1.0 if xmax is None else 0.02
                bx, by = binned(t, us, width)
                axs[0].plot(bx, by, "-", color=colors[method], lw=1, label=labels[method].replace(
                    "1 s", "1 s" if xmax is None else "20 ms"))
            else:
                axs[0].plot(t, us, ".-" if xmax else "-", ms=2, color=colors[method], lw=0.8, label=labels[method])
            k = pw
            sw = np.convolve(w["socket_w"], np.ones(k) / k, mode="same")
            ck = np.convolve(w["clk_mhz"].mean(axis=1), np.ones(k) / k, mode="same")
            sel = (tw > -1) & (tw < (m["t_end_ns"] - m["t_ref_ns"]) / 1e9 + 0.5)
            axs[1].plot(tw[sel], sw[sel], color=colors[method], lw=0.8, label=method)
            axs[2].plot(tw[sel], ck[sel], color=colors[method], lw=0.8, label=method)
        t_late = min(60.0, 0.5 * float(t.max()))
        late = t > t_late
        early = (t > min(1.0, 0.1 * float(t.max()))) & (t < 10)
        tf = m["flops"] / us / 1e6
        rows.append(dict(method=method, points=len(us), median_us_60_300s=round(float(np.median(us[late])), 2),
                         median_us_1_10s=round(float(np.median(us[early])), 2),
                         first_point_us=round(float(us[0]), 1),
                         tflops_60_300s=round(float(np.median(tf[late])), 0),
                         power_w_60_300s=round(float(w["socket_w"][busy & (tw > t_late)].mean()), 0),
                         clock_mhz_60_300s=round(float(w["clk_mhz"][busy & (tw > t_late)].mean()), 0),
                         ppt_frac_60_300s=round(float(w["ppt_frac"][busy & (tw > t_late)].mean()), 3),
                         hbm_temp_c_end=round(float(w["max_socket_temp_c"][busy][-200:].mean()), 1)))
    for name, (fig, axs, xmax, pw) in figs.items():
        axs[0].set(ylabel="time per dispatch (us)", title="4096x4096x8192 fp16, AITER 256x256 tile, 3 rotating sets")
        lo = min(r["median_us_60_300s"] for r in rows) * 0.97
        hi = max(r["median_us_60_300s"] for r in rows) * 1.04
        axs[0].set_ylim(lo, hi)
        axs[1].set(ylabel=f"socket power (W), {pw} ms mean")
        axs[1].axhline(1400, color="0.6", ls="--", lw=0.8)
        axs[2].set(ylabel=f"GFX clock (MHz), {pw} ms mean", xlabel="s since timing started")
        if xmax:
            axs[2].set_xlim(-0.5, xmax)
        for ax in axs:
            ax.legend(fontsize=8, loc="lower right")
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out, name + ".png"), dpi=110)
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
    keys = list(rows[0])
    print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in keys) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/long_run")
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--idle", type=float, default=30)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--worker", nargs=3)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker[0], float(a.worker[1]), a.worker[2])
    out = os.path.abspath(a.out)
    if a.plot:
        return plot(out)
    os.makedirs(out, exist_ok=True)
    for method in a.methods.split(","):
        time.sleep(a.idle)
        run(method, a.seconds, out)
        print(f"{time.strftime('%H:%M:%S')} {method} done", flush=True)
    plot(out)


if __name__ == "__main__":
    main()
