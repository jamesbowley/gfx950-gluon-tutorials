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
                   blocked_events=3)
GRAPH_DS = {3: 999, 4: 1000}
METHODS = ["graph_events", "blocked_events", "graph_trace"]
REPEAT_METHODS = ["graph_events", "graph_trace", "eager_single", "eager_sparse", "graph_events_4sets"]


def worker(method, seconds, path):
    import torch
    from timing_common import blocker as blk, kernels, pm_sampler as pm, rotating
    n_sets = METHOD_SETS[method]
    fs = []
    for s in range(n_sets):
        torch.manual_seed(1234 + s)
        launch, check, info = kernels.make_skinny(K, M=M, N=N, tile=TILE)
        if s == 0:
            check()
        fs.append(launch)
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    g, graph_d = None, GRAPH_DS[n_sets]
    if method.startswith("graph"):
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
        if method.startswith("graph_events"):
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
                    eager_single="eager, one event pair")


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
        if m["method"].startswith("graph_events"):
            r["mean_of_replays_us"] = float(us.mean())
    win = (tw > t_late) & (tw < t_end) & (w["busy_pct"].min(axis=1) >= 95)
    r.update(power_w=float(w["socket_w"][win].mean()), clock_mhz=float(w["clk_mhz"][win].mean()),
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
    methods = [mm for mm in REPEAT_METHODS + ["blocked_events"] if any(r["method"] == mm for r in runs)]
    stats = []
    for mm in methods:
        rs = [r for r in runs if r["method"] == mm]
        s = dict(method=mm, n=len(rs))
        for f in ("whole_us", "steady_us", "early_us", "power_w", "clock_mhz", "hbm_over_d"):
            v = [r[f] for r in rs if f in r]
            if v:
                s.update({f"{f}_mean": float(np.mean(v)), f"{f}_std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                          f"{f}_min": float(np.min(v)), f"{f}_max": float(np.max(v))})
        stats.append(s)
    comps = []
    pairs = [("graph_trace", "graph_events"), ("eager_single", "graph_events"), ("eager_sparse", "eager_single"),
             ("graph_events_4sets", "graph_events"), ("graph_trace", "eager_single")]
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
         "| method | n | whole | steady | early | power (W) | clock (MHz) | HBM/D |", "|---|---|---|---|---|---|---|---|"]
    for s in stats:
        cell = lambda f, n=2: (f"{s[f + '_mean']:.{n}f} +- {s[f + '_std']:.{n}f} ({s[f + '_min']:.{n}f} to {s[f + '_max']:.{n}f})"
                               if f + "_mean" in s else "-")
        L.append(f"| {s['method']} | {s['n']} | {cell('whole_us')} | {cell('steady_us')} | {cell('early_us')} | "
                 f"{cell('power_w', 0)} | {cell('clock_mhz', 0)} | {cell('hbm_over_d', 3)} |")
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
    plot_repeats(out)


if __name__ == "__main__":
    main()
