"""The 4096x4096x8192 fp16 GEMM (AITER gfx950 a16w16, 256x256 tile) run back to back for 5 minutes,
timed several ways, with the 1 ms firmware sampler (power, clock) throughout. Inputs rotate over
3 sets (D = 160 MiB, the ceil(L/D) + 1 rule) unless the method says otherwise.

  graph_events        a graph of 999 dispatches (~0.19 s) replayed back to back, an event pair
                      around every replay (no synchronize between replays; at most 4 replays in
                      flight), and one outer event pair from before the first replay to after
                      the last
  graph_events_4sets  graph_events over 4 rotating sets (graph of 1000 dispatches)
  graph_trace         the same graph replays with no events, every dispatch recorded by
                      rocprofv3 --kernel-trace
  eager_single        a plain loop of launches cycling the sets; after the first 500 launches
                      (while the host gets ahead of the GPU) one event pair to the last launch
  eager_sparse        the same loop with an event every 1000 launches as well
  blocked_events      blocks of 4000 eager launches queued behind the blocking kernel, an event pair
                      around each block; the GPU spins while the host queues the next block

One process per run, in sequence on one GPU, each after 30 s of idle. With --repeats R the
methods run R rounds, in a seeded shuffled order each round.

    HIP_VISIBLE_DEVICES=4 python long_run.py --out results/long_run --methods graph_events,blocked_events,graph_trace
    HIP_VISIBLE_DEVICES=4 python long_run.py --out results/long_run_repeats --repeats 5
    python long_run.py --out results/long_run --plot              # the single-run figures
    python long_run.py --out results/long_run_repeats --plot      # with --repeats: statistics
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
BLOCK = 4000
EAGER_SKIP = 500
SPARSE_EVERY = 1000
METHOD_SETS = dict(graph_events=3, graph_events_4sets=4, graph_trace=3, eager_single=3, eager_sparse=3,
                   blocked_events=3, rot_ab=4, v9_1set=1, v9_3sets=3)
# v9_*: the tutorial's v9 square GEMM (4096 x 4096 x 8192, 256 x 256 tile) timed like graph_events, with
# 1 set (hot) or 3 sets (cold)
AB_WARMUP_S = float(os.environ.get("ROT_AB_WARMUP", 30.0))
AB_WINDOWS = [3, 4, 3, 4, 3, 4, 3, 4]  # sets per window; each window --seconds long


def worker_ab(seconds, path):
    """rot_ab: 4 sets allocated once; graphs over sets 0-2 (999 dispatches) and 0-3 (1000) on that same
    memory; after a warm-up, windows alternate between them with no gap. One outer event pair per window;
    an event pair per replay bounds the queue."""
    import torch
    from timing_common import kernels, pm_sampler as pm, rotating
    fs, tens = [], []
    for s in range(4):
        torch.manual_seed(1234 + s)
        launch, check, info = kernels.make_skinny(K, M=M, N=N, tile=TILE)
        if s == 0:
            check()
        fs.append(launch)
        tens.append([int(t.data_ptr()) for t in info["tensors"]])
    graphs = {3: rotating.capture([fs[i % 3] for i in range(999)], min_d=999),
              4: rotating.capture([fs[i % 4] for i in range(1000)], min_d=1000)}
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    npz = path.replace(".json", "_pm.npz")
    out = dict(method="rot_ab", flops=info["flops"], bytes=info["bytes"], npz=npz, data_ptrs=tens, windows=[])
    with pm.PmSampler(pm.bdf_of_current_device(), npz):
        time.sleep(2.0)
        ref = Ev()
        ref.record()
        ref.synchronize()
        out["t_ref_ns"] = t_ref = time.monotonic_ns()
        pend = collections.deque()
        plan = [(3, AB_WARMUP_S, True)] + [(s, seconds, False) for s in AB_WINDOWS]
        t_next = t_ref
        marks = []
        for n_sets, dur, warm in plan:
            g, d = graphs[n_sets]
            t_next += int(dur * 1e9)
            a = Ev()
            a.record()
            n = 0
            while time.monotonic_ns() < t_next:
                g.replay()
                z = Ev()
                z.record()
                pend.append(z)
                n += 1
                if len(pend) > 4:
                    pend.popleft().synchronize()
            z = Ev()
            z.record()
            marks.append((n_sets, warm, a, z, n * d))
        torch.cuda.synchronize()
        for n_sets, warm, a, z, nd in marks:
            if not warm:
                out["windows"].append(dict(sets=n_sets, start_ns=ref.elapsed_time(a) * 1e6,
                                           end_ns=ref.elapsed_time(z) * 1e6, dispatches=nd,
                                           us=a.elapsed_time(z) * 1e3 / nd))
        out["t_end_ns"] = time.monotonic_ns()
        time.sleep(1.0)
    json.dump(out, open(path, "w"))


def plot_ab(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from timing_common import pm_sampler as pm
    rows = []
    procs = sorted(glob.glob(os.path.join(out, "rot_ab_r*.json")))
    for p in procs:
        m = json.load(open(p))
        w = pm.windows(pm.load(m["npz"]))
        tw = (w["host_ns"] - m["t_ref_ns"]) / 1e9
        for i, win in enumerate(m["windows"]):
            s = (tw > win["start_ns"] / 1e9 + 5) & (tw < win["end_ns"] / 1e9) & (w["busy_pct"].min(axis=1) >= 95)
            xc = w["clk_mhz"][s].mean(axis=0)
            rows.append(dict(proc=os.path.basename(p)[:-5], window=i, sets=win["sets"], us=win["us"],
                             slowest_xcd_mhz=float(xc.min()), slowest_xcd=int(xc.argmin()), clock_mhz=float(xc.mean()),
                             xcd_w=float(w["xcd_w"][s].mean()), aid_w=float(w["aid_w"][s].mean()),
                             hbm_w=float(w["hbm_w"][s].mean()), socket_w=float(w["socket_w"][s].mean()),
                             hbm_over_d=float(w["dram_gbps"][s].mean()) * 1e3 * win["us"] / m["bytes"]))
    names = sorted({r["proc"] for r in rows})
    per = []
    for nm in names:
        rs = [r for r in rows if r["proc"] == nm]
        m3 = [r for r in rs if r["sets"] == 3]
        m4 = [r for r in rs if r["sets"] == 4]
        f = lambda xs, k: float(np.mean([x[k] for x in xs]))
        per.append(dict(proc=nm, us3=f(m3, "us"), us4=f(m4, "us"), diff_pct=100 * (f(m4, "us") / f(m3, "us") - 1),
                        xcd3=f(m3, "slowest_xcd_mhz"), xcd4=f(m4, "slowest_xcd_mhz"),
                        hbm3=f(m3, "hbm_over_d"), hbm4=f(m4, "hbm_over_d"),
                        hbmw3=f(m3, "hbm_w"), hbmw4=f(m4, "hbm_w"), aidw3=f(m3, "aid_w"), aidw4=f(m4, "aid_w"),
                        xcdw3=f(m3, "xcd_w"), xcdw4=f(m4, "xcd_w")))
    us3 = [p["us3"] for p in per]
    us4 = [p["us4"] for p in per]
    d = [p["diff_pct"] for p in per]
    stats = dict(n=len(per), us3_mean=float(np.mean(us3)), us3_std=float(np.std(us3, ddof=1)) if len(per) > 1 else 0,
                 us4_mean=float(np.mean(us4)), us4_std=float(np.std(us4, ddof=1)) if len(per) > 1 else 0,
                 within_diff_pct_mean=float(np.mean(d)),
                 within_diff_pct_se=float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0,
                 within_window_sd_pct=float(np.mean([np.std([r["us"] for r in rows if r["proc"] == nm and r["sets"] == s], ddof=1)
                                                     / np.mean([r["us"] for r in rows if r["proc"] == nm]) * 100
                                                     for nm in names for s in (3, 4)])))
    json.dump(dict(windows=rows, processes=per, stats=stats), open(os.path.join(out, "summary_ab.json"), "w"), indent=1)
    L = ["# Same memory, 3 against 4 sets (4096x4096x8192 fp16, AITER 256x256)", "",
         "Each process allocates 4 sets once and alternates 60 s windows over sets 0-2 and 0-3 after a 30 s warm-up. "
         "Per window: mean time per dispatch (outer event pair); PM values from 5 s into the window to its end.", "",
         f"- 3 sets: {stats['us3_mean']:.2f} +- {stats['us3_std']:.2f} us over processes",
         f"- 4 sets: {stats['us4_mean']:.2f} +- {stats['us4_std']:.2f} us over processes",
         f"- 4 sets minus 3 sets within a process: {stats['within_diff_pct_mean']:+.3f}% +- {stats['within_diff_pct_se']:.3f}% (se)",
         f"- window-to-window SD within a process and rotation: {stats['within_window_sd_pct']:.3f}%", "",
         "| process | 3 sets us | 4 sets us | 4 vs 3 | slowest XCD MHz (3 / 4) | HBM/D (3 / 4) | HBM W (3 / 4) | AID W (3 / 4) | XCD W (3 / 4) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for p in per:
        L.append(f"| {p['proc']} | {p['us3']:.2f} | {p['us4']:.2f} | {p['diff_pct']:+.2f}% | {p['xcd3']:.0f} / {p['xcd4']:.0f} | "
                 f"{p['hbm3']:.3f} / {p['hbm4']:.3f} | {p['hbmw3']:.1f} / {p['hbmw4']:.1f} | {p['aidw3']:.1f} / {p['aidw4']:.1f} | "
                 f"{p['xcdw3']:.0f} / {p['xcdw4']:.0f} |")
    open(os.path.join(out, "summary_ab.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    for i, nm in enumerate(names):
        rs = [r for r in rows if r["proc"] == nm]
        axs[0].plot([r["window"] for r in rs], [r["us"] for r in rs], "-", color=f"C{i}", lw=0.8)
        axs[1].plot([r["window"] for r in rs], [r["slowest_xcd_mhz"] for r in rs], "-", color=f"C{i}", lw=0.8)
        for r in rs:
            mk = "o" if r["sets"] == 3 else "s"
            axs[0].plot(r["window"], r["us"], mk, color=f"C{i}", ms=6, mfc="white" if r["sets"] == 4 else f"C{i}")
            axs[1].plot(r["window"], r["slowest_xcd_mhz"], mk, color=f"C{i}", ms=6, mfc="white" if r["sets"] == 4 else f"C{i}")
    axs[0].set(xlabel="window (60 s each; filled circle: 3 sets, open square: 4 sets)", ylabel="time per dispatch (us)",
               title="each line is one process (fresh allocation)")
    axs[1].set(xlabel="window", ylabel="slowest XCD clock (MHz)", title="slowest compute die's clock")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rot_ab.png"), dpi=110)
GRAPH_DS = {1: 999, 3: 999, 4: 1000}
METHODS = ["graph_events", "blocked_events", "graph_trace"]
REPEAT_METHODS = ["graph_events", "graph_trace", "eager_single", "eager_sparse", "graph_events_4sets"]


def worker(method, seconds, path):
    if method == "rot_ab":
        return worker_ab(seconds, path)
    import torch
    from timing_common import blocker as blk, kernels, pm_sampler as pm, rotating
    n_sets = METHOD_SETS[method]
    fs = []
    for s in range(n_sets):
        torch.manual_seed(1234 + s)
        if method.startswith("v9"):
            launch, check, info = kernels.make_square(K, M=M, N=N)
        else:
            launch, check, info = kernels.make_skinny(K, M=M, N=N, tile=TILE)
        if s == 0:
            check()
        fs.append(launch)
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    g, graph_d = None, GRAPH_DS[n_sets]
    if method.startswith(("graph", "v9")):
        g, graph_d = rotating.capture([fs[i % n_sets] for i in range(graph_d)], min_d=graph_d)
    b = blk.Blocker()
    b.block()
    b.release()
    torch.cuda.synchronize()
    npz = path.replace(".json", "_pm.npz")
    out = dict(method=method, sets=n_sets, flops=info["flops"], bytes=info["bytes"], npz=npz)
    with pm.PmSampler(pm.bdf_of_current_device(), npz):
        time.sleep(2.0)
        ref = Ev()
        ref.record()
        ref.synchronize()
        t_ref = time.monotonic_ns()
        out["t_ref_ns"] = t_ref
        t_stop = t_ref + int(seconds * 1e9)
        if method.startswith(("graph_events", "v9")):
            pend, ends, per, n = collections.deque(), [], [], 0
            o_a, o_z = Ev(), Ev()
            o_a.record()
            enqueuing = True
            while enqueuing or pend:
                if enqueuing and time.monotonic_ns() < t_stop:
                    a, z = Ev(), Ev()
                    a.record()
                    g.replay()
                    z.record()
                    pend.append((a, z))
                    n += 1
                elif enqueuing:
                    o_z.record()
                    enqueuing = False
                if len(pend) > 4 or (not enqueuing and pend):
                    a, z = pend.popleft()
                    z.synchronize()
                    ends.append(ref.elapsed_time(z) * 1e6)
                    per.append(a.elapsed_time(z) * 1e3 / graph_d)
            o_z.synchronize()
            out.update(end_ns=ends, us=per, dispatches_per_point=graph_d,
                       whole_us=o_a.elapsed_time(o_z) * 1e3 / (n * graph_d), dispatches=n * graph_d)
        elif method.startswith("eager"):
            sparse = method == "eager_sparse"
            i = 0
            while i < EAGER_SKIP:
                fs[i % n_sets]()
                i += 1
            a, z = Ev(), Ev()
            a.record()
            marks = [(0, a)]
            n = 0
            while time.monotonic_ns() < t_stop:
                fs[i % n_sets]()
                i += 1
                n += 1
                if sparse and n % SPARSE_EVERY == 0:
                    e = Ev()
                    e.record()
                    marks.append((n, e))
            z.record()
            z.synchronize()
            out.update(whole_us=a.elapsed_time(z) * 1e3 / n, dispatches=n, skipped=EAGER_SKIP,
                       start_ns=ref.elapsed_time(a) * 1e6)
            if sparse:
                if marks[-1][0] < n:
                    marks.append((n, z))
                ends, per = [], []
                for (n0, e0), (n1, e1) in zip(marks, marks[1:]):
                    ends.append(ref.elapsed_time(e1) * 1e6)
                    per.append(e0.elapsed_time(e1) * 1e3 / (n1 - n0))
                out.update(end_ns=ends, us=per, dispatches_per_point=SPARSE_EVERY)
        elif method == "blocked_events":
            ends, per, i = [], [], 0
            while time.monotonic_ns() < t_stop:
                b.block()
                a, z = Ev(), Ev()
                a.record()
                for _ in range(BLOCK):
                    fs[i % n_sets]()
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


def run(method, seconds, out, tag=None):
    tag = tag or method
    meta = os.path.join(out, tag + ".json")
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", method, str(seconds), meta]
    env = dict(os.environ)
    if method == "graph_trace":
        env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
        cmd = ["rocprofv3", "--kernel-trace", "--selected-regions", "--output-format", "csv", "-d", out,
               "-o", tag, "--"] + cmd
    p = subprocess.run(cmd, cwd=HERE, env=env)
    if p.returncode:
        raise SystemExit(tag + " failed")
    m = json.load(open(meta))
    if method == "graph_trace":
        path = glob.glob(os.path.join(out, "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
        st, en = [], []
        with open(path) as f:
            for r in csv.DictReader(f):
                if "gemm" in r["Kernel_Name"]:
                    st.append(int(r["Start_Timestamp"]))
                    en.append(int(r["End_Timestamp"]))
        o = np.argsort(st)
        np.savez_compressed(os.path.join(out, f"{tag}_dispatches.npz"), start_ns=np.array(st)[o],
                            end_ns=np.array(en)[o])
        os.remove(path)
        for f in glob.glob(os.path.join(out, "**", f"{tag}_agent_info.csv"), recursive=True):
            os.remove(f)
    return m


def series(out, tag):
    """(time since start of timing in s, time per dispatch in us) per point, and the meta. For the
    trace, every dispatch (its duration includes the gap since the previous one ended)."""
    m = json.load(open(os.path.join(out, tag + ".json")))
    if m["method"] == "graph_trace":
        z = np.load(os.path.join(out, f"{tag}_dispatches.npz"))
        t = (z["end_ns"] - m["t_ref_ns"]) / 1e9
        us = (z["end_ns"] - z["start_ns"]) / 1e3
        return t, us, m
    if "end_ns" not in m:
        return None, None, m
    t = np.array(m["end_ns"]) / 1e9
    return t, np.array(m["us"]), m


def binned(t, y, width, stat=np.median):
    edges = np.arange(0, t.max() + width, width)
    idx = np.digitize(t, edges) - 1
    xs, ys = [], []
    for i in range(len(edges) - 1):
        s = idx == i
        if s.any():
            xs.append(edges[i] + width / 2)
            ys.append(stat(y[s]))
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


SERIES_LABEL = dict(graph_events="graph, event pair per replay of 999",
                    graph_events_4sets="graph (4 sets), event pair per replay of 1000",
                    graph_trace="graph, rocprofv3 trace (bin means)",
                    eager_sparse="eager, event every 1000 launches",
                    eager_single="eager, one event pair",
                    v9_1set="v9 square, 1 set (hot)", v9_3sets="v9 square, 3 sets (cold)")


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    diff, se = a.mean() - b.mean(), np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if va + vb > 0 else np.nan
    try:
        from scipy import stats
        p = float(2 * stats.t.sf(abs(diff / se), df))
    except Exception:  # noqa: BLE001
        p = None
    return dict(diff_us=diff, diff_pct=100 * diff / b.mean(), se_us=se, t=diff / se if se else np.nan, df=df, p=p)


def run_stats(out, tag):
    from timing_common import pm_sampler as pm
    t, us, m = series(out, tag)
    w = pm.windows(pm.load(m["npz"]))
    tw = (w["host_ns"] - m["t_ref_ns"]) / 1e9
    t_end = (m["t_end_ns"] - m["t_ref_ns"]) / 1e9
    t_late = min(60.0, 0.5 * t_end)
    r = dict(tag=tag, method=m["method"], sets=m.get("sets", 3))
    if m["method"] == "graph_trace":
        r["whole_us"] = float(us.mean())
        z = np.load(os.path.join(out, f"{tag}_dispatches.npz"))
        r["trace_span_us"] = float((z["end_ns"][-1] - z["start_ns"][0]) / 1e3 / len(us))
        r["dispatches"] = int(len(us))
    else:
        r["whole_us"] = float(m["whole_us"])
        r["dispatches"] = int(m["dispatches"])
    if t is not None:
        r["steady_us"] = float(us[t > t_late].mean())
        r["early_us"] = float(us[(t > 1) & (t < 10)].mean())
        if m["method"].startswith(("graph_events", "v9")):
            r["mean_of_replays_us"] = float(us.mean())
    win = (tw > t_late) & (tw < t_end) & (w["busy_pct"].min(axis=1) >= 95)
    xcd_clk = w["clk_mhz"][win].mean(axis=0)
    r.update(slowest_xcd_mhz=float(xcd_clk.min()), slowest_xcd=int(xcd_clk.argmin()),
             xcd_clk_mhz=[round(float(c), 1) for c in xcd_clk])
    r.update(power_w=float(w["socket_w"][win].mean()), clock_mhz=float(w["clk_mhz"][win].mean()),
             xcd_w=float(w["xcd_w"][win].mean()), aid_w=float(w["aid_w"][win].mean()),
             hbm_w=float(w["hbm_w"][win].mean()),
             ppt_frac=float(w["ppt_frac"][win].mean()),
             hbm_over_d=float(w["dram_gbps"][win].mean()) * 1e3 * r.get("steady_us", r["whole_us"]) / m["bytes"])
    pre = (tw > -1.5) & (tw < -0.1)
    r.update(start_socket_temp_c=float(w["max_socket_temp_c"][pre].mean()),
             start_hbm_temp_c=float(w["max_hbm_temp_c"][pre].mean()),
             end_hbm_temp_c=float(w["max_hbm_temp_c"][win][-500:].mean()))
    return r, t, us, m, w, tw


def plot_repeats(out):
    import re
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sched = {}
    if os.path.exists(os.path.join(out, "schedule.json")):
        sched = {s["tag"]: s for s in json.load(open(os.path.join(out, "schedule.json")))}
    tags = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(out, "*_r*.json"))
                  if re.match(r".*_r\d+\.json$", p))
    runs, data = [], {}
    for tag in tags:
        r, t, us, m, w, tw = run_stats(out, tag)
        r["round"] = int(tag.rsplit("_r", 1)[1])
        r["position"] = sched.get(tag, {}).get("position")
        runs.append(r)
        data[tag] = (t, us, m, w, tw)
    methods = [mm for mm in REPEAT_METHODS + ["blocked_events", "v9_1set", "v9_3sets"]
               if any(r["method"] == mm for r in runs)]
    stats = []
    for mm in methods:
        rs = [r for r in runs if r["method"] == mm]
        s = dict(method=mm, n=len(rs))
        for f in ("whole_us", "steady_us", "early_us", "power_w", "clock_mhz", "hbm_over_d", "slowest_xcd_mhz",
                  "xcd_w", "aid_w", "hbm_w"):
            v = [r[f] for r in rs if f in r]
            if v:
                s.update({f"{f}_mean": float(np.mean(v)), f"{f}_std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                          f"{f}_min": float(np.min(v)), f"{f}_max": float(np.max(v))})
        stats.append(s)
    comps = []
    pairs = [("graph_trace", "graph_events"), ("eager_single", "graph_events"), ("eager_sparse", "eager_single"),
             ("graph_events_4sets", "graph_events"), ("graph_trace", "eager_single"), ("v9_1set", "v9_3sets")]
    for a_, b_ in pairs:
        for f in ("whole_us", "steady_us"):
            va = [r[f] for r in runs if r["method"] == a_ and f in r]
            vb = [r[f] for r in runs if r["method"] == b_ and f in r]
            if len(va) > 1 and len(vb) > 1:
                comps.append(dict(a=a_, b=b_, metric=f, **welch(va, vb)))
    ge = [r for r in runs if r["method"].startswith("graph_events")]
    if ge:
        comps.append(dict(a="graph_events: mean of per-replay pairs", b="outer pair", metric="whole_us",
                          diff_us=float(np.mean([r["mean_of_replays_us"] - r["whole_us"] for r in ge])),
                          diff_pct=float(np.mean([100 * (r["mean_of_replays_us"] / r["whole_us"] - 1) for r in ge]))))
    tr = [r for r in runs if r["method"] == "graph_trace"]
    if tr:
        comps.append(dict(a="graph_trace: mean duration", b="first start to last end / n", metric="whole_us",
                          diff_us=float(np.mean([r["whole_us"] - r["trace_span_us"] for r in tr])),
                          diff_pct=float(np.mean([100 * (r["whole_us"] / r["trace_span_us"] - 1) for r in tr]))))
    json.dump(dict(runs=runs, stats=stats, comparisons=comps), open(os.path.join(out, "summary.json"), "w"), indent=1)

    fmt = lambda v, n=2: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{n}f}" if isinstance(v, float) else str(v))
    L = ["# Repeated 5-minute runs: 4096x4096x8192 fp16, AITER 256x256", "",
         "Means per dispatch (us). whole: the full timed window; steady: 60 s to the end; early: 1 to 10 s.", "",
         "## Per method (mean, std, min to max over runs)", "",
         "| method | n | whole | steady | early | power (W) | clock (MHz) | slowest XCD (MHz) | XCD / AID / HBM (W) | HBM/D |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s in stats:
        cell = lambda f, n=2: (f"{s[f + '_mean']:.{n}f} +- {s[f + '_std']:.{n}f} ({s[f + '_min']:.{n}f} to {s[f + '_max']:.{n}f})"
                               if f + "_mean" in s else "-")
        mean = lambda f, n=0: f"{s[f + '_mean']:.{n}f}" if f + "_mean" in s else "-"
        L.append(f"| {s['method']} | {s['n']} | {cell('whole_us')} | {cell('steady_us')} | {cell('early_us')} | "
                 f"{cell('power_w', 0)} | {cell('clock_mhz', 0)} | {cell('slowest_xcd_mhz', 0)} | "
                 f"{mean('xcd_w')} / {mean('aid_w')} / {mean('hbm_w', 1)} | {cell('hbm_over_d', 3)} |")
    L += ["", "## Comparisons (a - b; Welch's t over runs)", "",
          "| a | b | metric | a - b (us) | % of b | se (us) | t | p |", "|---|---|---|---|---|---|---|---|"]
    for c in comps:
        L.append(f"| {c['a']} | {c['b']} | {c['metric']} | {fmt(c['diff_us'], 3)} | {fmt(c['diff_pct'], 3)} | "
                 f"{fmt(c.get('se_us'), 3)} | {fmt(c.get('t'), 2)} | {fmt(c.get('p'), 3)} |")
    L += ["", "## Runs", "", "| run | round | position | whole | steady | early | power | clock | HBM/D | start socket / HBM temp (C) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: (r["round"], r["position"] if r["position"] is not None else 0)):
        L.append(f"| {r['tag']} | {r['round']} | {fmt(r['position'])} | {fmt(r['whole_us'])} | {fmt(r.get('steady_us'))} | "
                 f"{fmt(r.get('early_us'))} | {fmt(r['power_w'], 0)} | {fmt(r['clock_mhz'], 0)} | {fmt(r['hbm_over_d'], 3)} | "
                 f"{fmt(r['start_socket_temp_c'], 1)} / {fmt(r['start_hbm_temp_c'], 1)} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    smethods = [mm for mm in methods if mm in SERIES_LABEL and mm != "eager_single"]
    rounds = sorted({r["round"] for r in runs})
    col = {rd: f"C{i}" for i, rd in enumerate(rounds)}
    ref_lo = min(r.get("steady_us", r["whole_us"]) for r in runs) * 0.985
    ref_hi = max(r.get("steady_us", r["whole_us"]) for r in runs) * 1.02
    for name, xmax, width, pw in (("timeseries", None, 1.0, 1000), ("timeseries_first10s", 10, 0.2, 20)):
        fig, axs = plt.subplots(3, len(smethods), figsize=(4.6 * len(smethods), 9.5), squeeze=False, sharey="row")
        for ci, mm in enumerate(smethods):
            for r in [r for r in runs if r["method"] == mm]:
                t, us, m, w, tw = data[r["tag"]]
                bx, by = binned(t, us, width, stat=np.mean)
                axs[0][ci].plot(bx, by, "-", lw=0.8, color=col[r["round"]], label=f"round {r['round']}")
                k = pw
                sel = (tw > -1) & (tw < (m["t_end_ns"] - m["t_ref_ns"]) / 1e9 + 0.5)
                sw = np.convolve(w["socket_w"], np.ones(k) / k, mode="same")
                ck = np.convolve(w["clk_mhz"].mean(axis=1), np.ones(k) / k, mode="same")
                axs[1][ci].plot(tw[sel], sw[sel], lw=0.7, color=col[r["round"]])
                axs[2][ci].plot(tw[sel], ck[sel], lw=0.7, color=col[r["round"]])
            axs[0][ci].set_title(SERIES_LABEL[mm], fontsize=9)
            axs[0][ci].set_ylim(ref_lo, ref_hi if xmax is None else ref_hi * 1.03)
            axs[2][ci].set_xlabel("s since timing started")
            for ax in axs[:, ci]:
                ax.grid(alpha=0.3)
                if xmax:
                    ax.set_xlim(-0.5, xmax)
            axs[1][ci].axhline(1400, color="0.6", ls="--", lw=0.8)
        axs[0][0].set_ylabel(f"time per dispatch (us), {width:g} s bin means")
        axs[1][0].set_ylabel(f"socket power (W), {pw} ms mean")
        axs[2][0].set_ylabel(f"GFX clock (MHz), {pw} ms mean")
        axs[0][-1].legend(fontsize=7)
        fig.suptitle("4096x4096x8192 fp16, AITER 256x256: 5 rounds per method", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, name + ".png"), dpi=100)
        plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    rng = np.random.default_rng(0)
    for ai, f in enumerate(("whole_us", "steady_us")):
        ax = axs[ai]
        for xi, mm in enumerate(methods):
            rs = [r for r in runs if r["method"] == mm and f in r]
            if not rs:
                continue
            for r in rs:
                ax.plot(xi + rng.uniform(-0.15, 0.15), r[f], "o", ms=6, color=col[r["round"]])
            v = [r[f] for r in rs]
            ax.plot([xi - 0.3, xi + 0.3], [np.mean(v)] * 2, "k-", lw=1.5)
            ax.plot([xi, xi], [min(v), max(v)], "k-", lw=0.6)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([mm.replace("_", "\n", 1) for mm in methods], fontsize=8)
        ax.set_ylabel("time per dispatch (us)")
        ax.set_title("whole timed window" if f == "whole_us" else "steady (60 s to end)", fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    handles = [plt.Line2D([], [], marker="o", ls="", color=col[rd], label=f"round {rd}") for rd in rounds]
    axs[1].legend(handles=handles, fontsize=7)
    fig.suptitle("Per run (dots, colored by round), method mean (bar) and range", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "per_run.png"), dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/long_run")
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--idle", type=float, default=30)
    ap.add_argument("--methods", default=None, help=f"default {','.join(METHODS)}, with --repeats "
                                                    f"{','.join(REPEAT_METHODS)}")
    ap.add_argument("--repeats", type=int, default=None, help="rounds of all methods, shuffled each round")
    ap.add_argument("--worker", nargs=3)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker[0], float(a.worker[1]), a.worker[2])
    out = os.path.abspath(a.out)
    if a.plot:
        if glob.glob(os.path.join(out, "rot_ab_r*.json")):
            return plot_ab(out)
        return plot_repeats(out) if glob.glob(os.path.join(out, "*_r[0-9]*.json")) else plot(out)
    os.makedirs(out, exist_ok=True)
    if a.repeats is None:
        for method in (a.methods or ",".join(METHODS)).split(","):
            time.sleep(a.idle)
            run(method, a.seconds, out)
            print(f"{time.strftime('%H:%M:%S')} {method} done", flush=True)
        return plot(out)
    import random
    methods = (a.methods or ",".join(REPEAT_METHODS)).split(",")
    sched_path = os.path.join(out, "schedule.json")
    sched = json.load(open(sched_path)) if os.path.exists(sched_path) else []
    done = {s["tag"] for s in sched}
    for rd in range(a.repeats):
        order = list(methods)
        random.Random(rd).shuffle(order)
        for pos, method in enumerate(order):
            tag = f"{method}_r{rd}"
            if tag in done:
                continue
            time.sleep(a.idle)
            t0 = time.time()
            run(method, a.seconds, out, tag)
            sched.append(dict(tag=tag, method=method, round=rd, position=pos, start=t0, end=time.time()))
            json.dump(sched, open(sched_path, "w"), indent=1)
            print(f"{time.strftime('%H:%M:%S')} round {rd} position {pos}: {method} done", flush=True)
    plot_ab(out) if methods == ["rot_ab"] else plot_repeats(out)


if __name__ == "__main__":
    main()
