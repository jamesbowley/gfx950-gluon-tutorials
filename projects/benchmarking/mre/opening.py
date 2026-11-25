"""Opening figure: one 1 GiB streaming read, timed four ways, as bandwidth per iteration.

    python opening.py --n 1000          # writes results/opening/n1000/{opening.png,opening.csv}
    python opening.py --n 1000 --mib 1  # the same read of 1 MiB, plotted as time per iteration
                                        # -> results/opening/1mib_n1000/
    python opening.py --n 1000 --mib 1 --launch blocked   # -> results/opening/1mib_n1000_blocked/
    python opening.py --n 1000 --mib 1 --launch graph     # -> results/opening/1mib_n1000_graph/
    python opening.py --n 1000 --kernel empty             # -> results/opening/empty_n1000/
    python opening.py --n 1000 --kernel gemm64 --k 1024   # -> results/opening/gemm64_k1024_n1000/ (also gemm256)

Launch modes:
  eager    a plain Python loop of launches (the host enqueues while the GPU runs)
  blocked  the whole loop queued behind a spinning kernel, then released (the host is out of the way)
  graph    the N launches captured once as a graph and replayed with one call. Events recorded
           inside a captured graph cannot be timed on HIP (hipErrorInvalidHandle), so the two
           per-kernel-event methods are left out.

Methods (each a separate process, 3 repeats, order shuffled):
  events per kernel          start/stop event around every launch
  events per kernel + trace  the same under rocprofv3 --kernel-trace
  trace only                 rocprofv3 --kernel-trace, no events
  one event pair             one start/stop pair around the whole loop (average only)
The 1 GiB buffer is reused every iteration; at 4x the 256 MB Infinity Cache it streams from HBM
anyway (checked in open_checks.py). The kernel uses non-temporal loads (.cg), which reach ~90%
of the 8 TB/s HBM peak.
"""

import argparse
import csv
import glob
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch
import triton
import triton.language as tl

NBYTES = 2**30  # set from --mib in main()
PEAK_TBS = 8.0
RESULTS = os.environ.get("MRE_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
TIME_AXIS_BELOW = 64 * 2**20  # smaller reads are plotted as time: bytes / time is not a bandwidth there
PROGRAMS, BLOCK, UNROLL, WARPS = 256 * 16, 2048, 2, 4
METHODS = [  # name, label, events, traced
    ("events", "events around each kernel", "per_kernel", False),
    ("events_trace", "events around each kernel, under rocprofv3", "per_kernel", True),
    ("trace", "rocprofv3 kernel trace, no events", "none", True),
    ("loop", "one event pair around the whole loop", "loop", False),
]
LAUNCH = "eager"  # set from --launch in main()
GRID_FIT = False  # --grid-fit: one program per BLOCK * UNROLL elements (up to PROGRAMS), so small reads are short kernels
REPLAYS = 1  # set from --replays in main()
HOW = dict(eager="in a plain loop", blocked="queued behind a blocking kernel", graph="replayed as one graph")
KERNEL = "read"  # set from --kernel in main()
GEMM_N, GEMM_K = 65536, 1024  # GEMM_K set from --k
GEMMS = dict(gemm64=(64, (64, 256)), gemm256=(256, (256, 256)))  # M, tile: N / 256 = 256 workgroups, one per CU
RUN_LABEL = dict(eager="loop time (host)", blocked="host time from release to synchronize",
                 graph="host time from replay to synchronize")
WHOLE_RUN = dict(eager="one event pair around the whole loop", blocked="one event pair around the whole loop",
                 graph="one event pair around the replays")


def methods():
    return [m for m in METHODS if not (LAUNCH == "graph" and m[2] == "per_kernel")]


SHOW = None  # --show: the runs drawn in the figures (all are still run and in opening.csv)
REF_EMPTY = False  # --ref-empty: the empty kernel's one event pair and trace, launched the same way


def shown(key):
    return SHOW is None or key in SHOW


def empty_ref(n):
    """The empty kernel launched the same way (results/opening/empty_n1000[_graph]): its one event
    pair per kernel (mean of 3 processes), and per process the trace's last n durations and the
    trace run's whole-run event pair."""
    run = "empty_n1000" + ("" if LAUNCH == "eager" else f"_{LAUNCH}")
    d = os.path.join(RESULTS, "opening", run)
    with open(os.path.join(d, "opening.csv")) as f:
        pair = [float(r["mean_us"]) for r in csv.DictReader(f) if r["method"].startswith("one event pair")][0]
    reps = {}
    for rep in range(3):
        path = glob.glob(os.path.join(d, "traces", "**", f"trace_r{rep}_kernel_trace.csv"), recursive=True)[0]
        tr = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
                    for r in csv.DictReader(open(path)) if r["Kernel_Name"] == "empty_kernel")[-n:]
        js = json.load(open(os.path.join(d, f"trace_r{rep}.json")))
        reps[rep] = dict(trace_us=[(e - s) / 1e3 for s, e in tr],
                         gpu_loop_ms=js.get("gpu_loop_ms", (tr[-1][1] - tr[0][0]) / 1e6))
    return pair, reps


@triton.jit
def read_nt_kernel(x_ptr, out_ptr, n_elem, BLOCK: tl.constexpr, UNROLL: tl.constexpr, NPROG: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid * UNROLL * BLOCK, n_elem, NPROG * UNROLL * BLOCK):
        for u in tl.static_range(UNROLL):
            acc += tl.load(x_ptr + start + u * BLOCK + offs, cache_modifier=".cg")
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def kernel_name():
    """The kernel's name in the kernel trace."""
    return dict(read="read_nt_kernel", empty="empty_kernel").get(KERNEL, "_gemm_a16w16_compute_bound_kernel")


def describe():
    if KERNEL == "empty":
        return "empty kernel (1 workgroup)"
    if KERNEL in GEMMS:
        m, tile = GEMMS[KERNEL]
        return f"GEMM M={m} N={GEMM_N} K={GEMM_K} ({m}x{tile[1]} tiles, {GEMM_N // tile[1]} workgroups)"
    return f"{NBYTES / 2**30:g} GiB read" if NBYTES >= 2**30 else f"{NBYTES / 2**20:g} MiB read"


def make_launch():
    if KERNEL != "read":
        from timing_common import kernels
        if KERNEL == "empty":
            launch, check, _ = kernels.make_empty(1)
        else:
            m, tile = GEMMS[KERNEL]
            launch, check, _ = kernels.make_skinny(GEMM_K, M=m, N=GEMM_N, tile=tile)
        check()
        launch()  # make_empty's check is a no-op: compile before the timed loop
        torch.cuda.synchronize()
        return launch
    x = torch.randn(NBYTES // 4, device="cuda")
    nprog = PROGRAMS if not GRID_FIT else max(1, min(PROGRAMS, -(-x.numel() // (BLOCK * UNROLL))))
    out = torch.empty(nprog, device="cuda")
    launch = lambda: read_nt_kernel[(nprog,)](x, out, x.numel(), BLOCK=BLOCK, UNROLL=UNROLL,
                                              NPROG=nprog, num_warps=WARPS)
    launch()
    torch.cuda.synchronize()
    assert abs(out.double().sum().item() - x.double().sum().item()) < 1e-3 * x.numel() ** 0.5
    return launch


def worker(n, events, path):
    """Every method runs n + 1 kernels and drops the first: event pair 0, the trace's dispatch 0,
    and the one pair starts after launch 0. In graph mode the graph holds n kernels and one
    untimed replay runs before the timed ones."""
    launch = make_launch()
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    ev = [Ev() for _ in range(2 * (n + 1))] if events == "per_kernel" else []
    ref, end = Ev(), Ev()

    def loop(count, ref=None):
        for i in range(count):
            if ev:
                ev[2 * i].record()
            launch()
            if ev:
                ev[2 * i + 1].record()
            if i == 0 and ref is not None:
                ref.record()

    res = {}
    if LAUNCH == "graph":
        assert not ev, "events inside a captured graph cannot be timed on HIP"
        s = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s), torch.cuda.graph(g):
            loop(n)
        torch.cuda.synchronize()
        time.sleep(2.0)  # start every run from the same idle state
        warm = Ev()
        t0 = time.perf_counter()  # host time: from the replay call to the end of the synchronize,
        warm.record()             # less the untimed replay's GPU time
        g.replay()  # untimed: the first replay after idle carries the start-up
        ref.record()
        for _ in range(REPLAYS):
            g.replay()
        end.record()
    elif LAUNCH == "blocked":
        from timing_common.blocker import Blocker
        blk = Blocker()
        blk.block()
        blk.release()
        torch.cuda.synchronize()
        time.sleep(2.0)
        t_enq = time.perf_counter()
        blk.block()
        loop(n + 1, ref)
        end.record()
        t0 = time.perf_counter()  # host time: from the release to the end of the synchronize
        res["enqueue_ms"] = (t0 - t_enq) * 1e3
        blk.release()
    else:
        time.sleep(2.0)
        t0 = time.perf_counter()
        loop(n + 1, ref)
        end.record()
    torch.cuda.synchronize()
    res.update(host_ms=(time.perf_counter() - t0) * 1e3, gpu_loop_ms=ref.elapsed_time(end))
    if LAUNCH == "graph":
        res["warmup_replay_ms"] = warm.elapsed_time(ref)
        res["host_ms"] -= res["warmup_replay_ms"]
    if LAUNCH == "blocked" and blk.timed_out():
        raise RuntimeError("the blocking kernel timed out before the loop was enqueued")
    if ev:
        res["event_us"] = [ev[2 * i].elapsed_time(ev[2 * i + 1]) * 1e3 for i in range(n + 1)]
    json.dump(res, open(path, "w"))


SERIES = [  # results key, per-iteration column (None: loop total only), label, short label, colour
    ("events", "event_us", "events around each kernel", "events", "tab:blue"),
    ("events_trace", "event_us", "events around each kernel, under rocprofv3", "events\nunder trace", "tab:cyan"),
    ("events_trace", "trace_us", "rocprofv3 kernel trace, with events", "trace,\nwith events", "tab:orange"),
    ("trace", "trace_us", "rocprofv3 kernel trace, no events", "trace,\nno events", "tab:red"),
    ("loop", None, "one event pair around the whole loop", "one pair\naround loop", "k"),
]


def load(n, out, traced_tags):
    """Read each run's JSON and, for traced runs, the loop's dispatches from the trace."""
    results = {}
    for (name, _, events, traced), rep in ((m, r) for r in range(3) for m in methods()):
        tag = f"{name}_r{rep}"
        res = json.load(open(os.path.join(out, tag + ".json")))
        if traced:
            path = glob.glob(os.path.join(out, "traces", "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
            d_all = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
                           for r in csv.DictReader(open(path)) if r["Kernel_Name"] == kernel_name())
            d = d_all[-n:]
            res["trace_us"] = [(e - s) / 1e3 for s, e in d]
            res["trace_start_ns"] = [s for s, _ in d]
            res["trace_end_ns"] = [e for _, e in d]
            res["trace_loop_ms"] = (d[-1][1] - d[0][0]) / 1e6
            if len(d_all) > n:  # the dispatch before the timed ones: launch 0 in a plain loop
                res["trace_first_us"] = (d_all[-n - 1][1] - d_all[-n - 1][0]) / 1e3
            res.setdefault("gpu_loop_ms", res["trace_loop_ms"])  # runs from before the trace-only pair was kept
        if "event_us" in res:  # pair 0 (launch 0, not timed) reads 186 to 400 us: not the kernel
            res["event_first_us"] = res["event_us"][0]
            res["event_us"] = res["event_us"][1:]
        results[(name, rep)] = res
    return results


def median_rep(results, key, col):
    """The repeat whose mean of ``col`` is the median of the three: the one drawn as a timeline."""
    means = [np.mean(results[(key, r)][col]) for r in range(3)]
    return int(np.argsort(means)[1])


def plot_gaps(results, n, out, first=500, count=4):
    """opening_gaps.png: consecutive kernels on the GPU with and without events (from the trace),
    and each iteration's time split into kernel and gap, checked against the loop times."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    have = {m[0] for m in methods()}
    med = lambda key, f: float(np.median([f(results[(key, r)]) for r in range(3)])) if key in have else float("nan")
    gaps = lambda r: (np.array(r["trace_start_ns"][1:]) - np.array(r["trace_end_ns"][:-1])) / 1e3
    k_no, k_ev = med("trace", lambda r: np.mean(r["trace_us"])), med("events_trace", lambda r: np.mean(r["trace_us"]))
    g_no, g_ev = med("trace", lambda r: np.median(gaps(r))), med("events_trace", lambda r: np.median(gaps(r)))
    loop = {k: med(k, lambda r: r["gpu_loop_ms"] * 1e3 / n) for k in ("trace", "events_trace", "events", "loop")}
    with_events = "events_trace" in have and shown("events_trace")

    # top to bottom: trace without events, then with events
    lanes = [("trace", "rocprofv3 trace,\nno events", k_no, max(g_no, 0), "tab:red"),
             ("events_trace", "rocprofv3 trace,\nwith events", k_ev, g_ev, "tab:orange")][:2 if with_events else 1]
    ys = {key: len(lanes) - 1 - i for i, (key, *_) in enumerate(lanes)}
    fig, ax = plt.subplots(figsize=(15, 1.6 + 1.0 * len(lanes)))
    window = count * np.nanmax([k_ev + g_ev, k_no + max(g_no, 0)])
    for key, label, k, g, colour in lanes:
        r = results[(key, median_rep(results, key, "trace_us"))]
        s = np.array(r["trace_start_ns"][first:first + count])
        e = np.array(r["trace_end_ns"][first:first + count])
        t0, y = s[0], ys[key]
        for i in range(count):
            d = (e[i] - s[i]) / 1e3
            ax.add_patch(Rectangle(((s[i] - t0) / 1e3, y + 0.25), d, 0.5, color=colour, alpha=0.85, lw=0))
            if d > 0.1 * window:
                ax.text((s[i] + e[i] - 2 * t0) / 2e3, y + 0.5, f"kernel {d:.1f} us", ha="center", va="center",
                        fontsize=9, color="white")
            if i:
                g_i = (s[i] - e[i - 1]) / 1e3
                if g_i > 0.05:
                    gx = (e[i - 1] - t0) / 1e3
                    ax.add_patch(Rectangle((gx, y + 0.25), g_i, 0.5, color="0.85", lw=0))
                    ax.annotate(f"idle {g_i:.1f} us", (gx + g_i / 2, y + 0.75), xytext=(0, 3),
                                textcoords="offset points", ha="center", va="bottom", fontsize=9, color="0.25")
                else:
                    ax.plot([(s[i] - t0) / 1e3] * 2, [y + 0.25, y + 0.75], color="white", lw=1.5)
        ax.text(window * 1.03, y + 0.5,
                f"per iteration: {k:.1f} kernel + {g:.1f} idle\nwhole run / N: {loop[key]:.1f} us",
                va="center", fontsize=9, color="0.2")
    ax.set_yticks([ys[l[0]] + 0.5 for l in lanes])
    ax.set_yticklabels([l[1] for l in lanes], fontsize=9.5)
    ax.set_ylim(0, len(lanes))
    ax.set_xlim(0, window * 1.25)
    ax.set_xticks([t for t in ax.get_xticks() if t <= window])
    ax.set_xlabel(f"us since the start of iteration {first}, from the kernel trace (median process)")
    ax.grid(alpha=0.3, axis="x")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if not with_events:
        title = "Back to back: no idle time between kernels" if g_no < 0.05 else "The GPU is idle between kernels"
    else:
        title = ("Events insert a gap between kernels" if g_no < 0.05 else
                 "The GPU is idle between kernels, and events make the gap longer")
    fig.suptitle(f"{title} ({HOW[LAUNCH]})" if LAUNCH != "eager" else title, fontsize=12)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.82 if with_events else 0.74,
                        bottom=0.26 if with_events else 0.34)
    fig.savefig(os.path.join(out, "opening_gaps.png"), dpi=130)
    plt.close(fig)
    return dict(kernel_no_events=k_no, kernel_with_events=k_ev, gap_no_events=g_no, gap_with_events=g_ev,
                **{f"loop_per_iter_{k}": v for k, v in loop.items()})


def run(n, out):
    os.makedirs(out, exist_ok=True)
    runs = [(m, r) for r in range(3) for m in methods()]
    random.Random(0).shuffle(runs)
    for (name, _, events, traced), rep in runs:
        tag = f"{name}_r{rep}"
        js = os.path.join(out, tag + ".json")
        cmd = worker_cmd(n, events, js)
        tdir = os.path.join(out, "traces")
        if traced:  # the CSV (for the numbers) and the .pftrace (to look at) come from the same run
            cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "pftrace", "-d", tdir,
                   "-o", tag, "--"] + cmd
        subprocess.run(cmd, check=True, capture_output=True)
        if traced:
            import pftrace_gaps
            prefix = os.path.join(tdir, tag)
            gaps = pftrace_gaps.gaps_from_csv(prefix + "_kernel_trace.csv", kernel_name(), n * REPLAYS)
            pftrace_gaps.add_gap_track(prefix + "_results.pftrace", gaps, prefix + "_results_gaps.pftrace")
        print(f"{tag} done", flush=True)


def worker_cmd(n, events, js):
    return [sys.executable, os.path.abspath(__file__), "--n", str(n), "--mib", f"{NBYTES / 2**20:g}",
            "--kernel", KERNEL, "--k", str(GEMM_K), "--launch", LAUNCH, "--replays", str(REPLAYS),
            "--worker", events, js] + (["--grid-fit"] if GRID_FIT else [])


def systrace(out, n_sys):
    """rocprofv3 --sys-trace (HIP and HSA API on the host, kernels on the GPU) of a short loop, with
    and without events; for looking at in Perfetto, not for the numbers (host tracing slows the
    host). Adds the gap and launch-latency tracks to each .pftrace."""
    import pftrace_gaps
    d = os.path.join(out, "systrace")
    os.makedirs(d, exist_ok=True)
    size = "1g" if NBYTES == 2**30 else f"{NBYTES / 2**20:g}m"
    prefix = f"read{size}" if KERNEL == "read" else KERNEL + (f"_k{GEMM_K}" if KERNEL in GEMMS else "")
    for events in ("none",) if LAUNCH == "graph" else ("none", "per_kernel"):
        tag = f"{prefix}_{events}" + ("" if LAUNCH == "eager" else f"_{LAUNCH}")
        cmd = ["rocprofv3", "--sys-trace", "--output-format", "csv", "pftrace", "-d", d, "-o", tag, "--"] + \
            worker_cmd(n_sys, events, os.path.join(d, tag + ".json"))
        with open(os.path.join(d, tag + ".log"), "w") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        path, gaps, lat = pftrace_gaps.annotate(os.path.join(d, tag), kernel=kernel_name(), last=n_sys)
        med = lambda x: float(np.median([(e - s) / 1e3 for s, e in x])) if x else 0.0
        print(f"{path}: gap {med(gaps):.1f} us, launch -> start {med(lat):.1f} us (medians)", flush=True)


def summarize(results, n):
    rows = []
    have = {m[0] for m in methods()}
    for key, col, label, short, colour in SERIES:
        if key not in have:
            continue
        if key == "loop" and LAUNCH == "graph":
            label, short = "one event pair around the graph replay", "one pair\naround replay"
        reps = [results[(key, r)] for r in range(3)]
        # Every method gets the same statistics: per process, the mean time per kernel (for the one
        # pair, the loop / n); over the 3 processes, mean, median, min, max and std.
        if col:
            means = [np.mean(r[col]) for r in reps]
            iter_std = float(np.mean([np.std(r[col]) for r in reps]))
        else:
            means = [r["gpu_loop_ms"] * 1e3 / n for r in reps]
            iter_std = float("nan")
        rows.append(dict(method=label, short=short, colour=colour, key=key, col=col,
                         mean_us=float(np.mean(means)), median_us=float(np.median(means)),
                         min_us=float(np.min(means)), max_us=float(np.max(means)),
                         proc_std_us=float(np.std(means)), iter_std_us=iter_std,
                         tbs=NBYTES / (np.mean(means) * 1e-6) / 1e12,
                         gpu_loop_ms=float(np.mean([r["gpu_loop_ms"] for r in reps])),
                         host_ms=float(np.mean([r["host_ms"] for r in reps]))))
    return rows


def plot(results, n, out):
    """opening.png: bandwidth per iteration and its distribution per method;
    opening_summary.png: the time of the whole loop, GPU and host."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from scipy.stats import gaussian_kde
    as_time = KERNEL != "read" or NBYTES < TIME_AXIS_BELOW
    if as_time:
        val = lambda us: np.asarray(us, dtype=float)
        unit, ylabel, fmt = "us", "measured time per iteration (us)", "{:.2f}"
    else:
        val = lambda us: NBYTES / (np.asarray(us) * 1e-6) / 1e12
        unit, ylabel, fmt = "TB/s", "bandwidth = bytes read / measured time (TB/s)", "{:.3f}"
    rows_all = summarize(results, n)
    for r in rows_all:
        r["v"] = float(val(r["mean_us"]))
    rows = [r for r in rows_all if shown(r["key"])]
    per_iter = [r for r in rows if r["col"]]
    loop_row = [r for r in rows if not r["col"]][0]
    empty_pair = None
    if REF_EMPTY:  # the empty kernel's trace as one more series, in grey
        empty_pair, reps = empty_ref(n)
        results = {**results, **{("empty_trace", k): v for k, v in reps.items()}}
        mean = float(np.mean([np.mean(v["trace_us"]) for v in reps.values()]))
        per_iter.append(dict(method="empty kernel: rocprofv3 kernel trace, no events", short="empty kernel:\ntrace",
                             colour="0.5", key="empty_trace", col="trace_us", v=float(val(mean)), mean_us=mean,
                             gpu_loop_ms=float(np.mean([v["gpu_loop_ms"] for v in reps.values()]))))
    # ---- opening.png ---------------------------------------------------------------------------
    fig = plt.figure(figsize=(15, 7))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.2, 1], wspace=0.03)
    ax, ax_d = fig.add_subplot(gs[0]), None
    ax_d = fig.add_subplot(gs[1], sharey=ax)
    roll = lambda y, q: pd.Series(y).rolling(25, center=True, min_periods=1).quantile(q).values
    allv = {}
    for r in per_iter:
        allv[r["method"]] = np.concatenate([val(results[(r["key"], k)][r["col"]]) for k in range(3)])
        y = val(results[(r["key"], median_rep(results, r["key"], r["col"]))][r["col"]])
        xi = np.arange(len(y))
        ax.fill_between(xi, roll(y, 0.25), roll(y, 0.75), color=r["colour"], alpha=0.15, lw=0)
        ax.plot(xi, roll(y, 0.5), "-", lw=1.6, color=r["colour"],
                label=f"{r['method']}: mean {fmt.format(r['v'])} {unit}")
        ax.axhline(r["v"], color=r["colour"], ls="--", lw=1.0)
    ax.axhline(loop_row["v"], color="k", lw=1.8, label=f"{loop_row['method']}: {fmt.format(loop_row['v'])} {unit}")
    if empty_pair is not None:
        for a in (ax, ax_d):
            a.axhline(empty_pair, color="0.5", ls=(0, (4, 3)), lw=1.5,
                      label=f"empty kernel: {loop_row['method']}: {fmt.format(empty_pair)} {unit}" if a is ax else None)
    # legend: the read's series, then the empty kernel's; each trace above its event pair
    h, l = ax.get_legend_handles_labels()
    order = sorted(range(len(l)), key=lambda i: (l[i].startswith("empty kernel"), "event pair" in l[i]))
    ax.legend([h[i] for i in order], [l[i] for i in order], fontsize=8.5, loc="upper center",
              bbox_to_anchor=(0.6, -0.1), ncol=2, frameon=False)
    run_v = {r["method"]: float(val(r["gpu_loop_ms"] * 1e3 / n)) for r in rows + per_iter}  # whole run: one event pair
    body = np.concatenate(list(allv.values()))
    lo, hi = np.percentile(body, 1.5), np.percentile(body, 98.5)
    pad = 0.04 * (hi - lo)
    if as_time:
        lo, hi = 0.0, max(hi, max(run_v.values()) + pad) * 1.05
    else:
        lo = min(lo, min(run_v.values()) - pad)
    ax.set_ylim(lo - (0 if as_time else pad), hi + pad)
    ax.set_xlim(0, n)
    ax.set_xlabel("iteration")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Each iteration's {'time' if as_time else 'bandwidth'} (median process): "
                 "rolling median of 25 (line) and its middle 50% (band); "
                 "dashed: mean of 3 processes", fontsize=9.5)
    ax.grid(alpha=0.3)

    grid = np.linspace(*ax.get_ylim(), 400)
    kdes = {r["method"]: gaussian_kde(allv[r["method"]])(grid) for r in per_iter}
    scale = 0.85 / max(d.max() for d in kdes.values())  # one scale: sharper distributions are taller
    for i, r in enumerate(per_iter):
        v = allv[r["method"]]
        # widths differ ~50x between methods on short kernels: each drawn to its own height there
        dens = kdes[r["method"]] * (0.85 / kdes[r["method"]].max() if as_time else scale)
        ax_d.fill_betweenx(grid, i, i + dens, color=r["colour"], alpha=0.35, lw=0)
        ax_d.plot(i + dens, grid, color=r["colour"], lw=1.2)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax_d.plot([i, i], [q1, q3], color=r["colour"], lw=5, solid_capstyle="butt")
        ax_d.plot(i, q2, "o", ms=5, mfc="white", mec=r["colour"], mew=1.5)
        ax_d.plot([i - 0.12, i + 0.12], [r["v"], r["v"]], color=r["colour"], lw=1.2, ls="--")
        rb = run_v[r["method"]]
        if abs(r["v"] - rb) > 0.002 * abs(r["v"]):
            ax_d.annotate("", xy=(i - 0.2, rb), xytext=(i - 0.2, r["v"]),
                          arrowprops=dict(arrowstyle="-|>", color="0.25", lw=1.0, shrinkA=0, shrinkB=4))
        ax_d.plot(i - 0.2, rb, "D", ms=6, mfc=r["colour"], mec="k", mew=0.8,
                  label=(f"whole run: {WHOLE_RUN[LAUNCH]} / N" if as_time else
                         f"whole run: all kernels' bytes / {WHOLE_RUN[LAUNCH]}") if i == 0 else None)
        ax_d.text(i - 0.08, rb, f"{rb:.2f}" if not as_time else f"{rb:.1f}", fontsize=7, va="center")
    ax_d.axhline(loop_row["v"], color="k", lw=1.8)
    ax_d.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.09), frameon=False)
    ax_d.set_xlim(-0.45, len(per_iter) - 0.1)
    ax_d.set_xticks(np.arange(len(per_iter)) + 0.3)
    ax_d.set_xticklabels([r["short"] for r in per_iter], fontsize=8)
    ax_d.tick_params(labelleft=False, length=0, axis="x")
    for side in ("top", "right", "left"):
        ax_d.spines[side].set_visible(False)
    if not as_time:
        ax_d.secondary_yaxis("right", functions=(lambda v: v / PEAK_TBS * 100, lambda p: p * PEAK_TBS / 100)) \
            .set_ylabel(f"% of HBM peak ({PEAK_TBS:g} TB/s)")
    ax_d.grid(alpha=0.3, axis="y")
    ax_d.set_title(f"Distribution of all {3 * n:,} iterations (bar: middle 50%,\ndot: median, tick: mean) "
                   "and what the whole run delivered (diamond)", fontsize=9)
    fig.suptitle(f"The same {describe()}, {n} iterations {HOW[LAUNCH]}, timed {len(rows)} ways"
                 + ("\n(grey: an empty kernel, launched the same way)" if empty_pair is not None else "")
                 + ("\n(events inside a captured graph cannot be timed on HIP)" if LAUNCH == "graph" else ""),
                 fontsize=12)
    extra = (empty_pair is not None) + (LAUNCH == "graph")
    fig.subplots_adjust(left=0.06, right=0.94, top=0.88 - 0.035 * extra, bottom=0.2)
    fig.savefig(os.path.join(out, "opening.png"), dpi=130)
    plt.close(fig)

    # ---- opening_summary.png -------------------------------------------------------------------
    fig, ax_l = plt.subplots(figsize=(7.5, 4.8))
    x = np.arange(len(rows))
    gpu = np.array([r["gpu_loop_ms"] for r in rows])
    host = np.array([r["host_ms"] for r in rows])
    ax_l.bar(x - 0.18, gpu, 0.36, color=[r["colour"] for r in rows], alpha=0.85, label="GPU (first start to last end)")
    ax_l.bar(x + 0.18, host, 0.36, color=[r["colour"] for r in rows], alpha=0.35, hatch="//", edgecolor="k",
             lw=0.3, label="host (loop and final synchronize)")
    for i in range(len(rows)):
        ax_l.text(x[i] - 0.18, gpu[i] + 0.3, f"{gpu[i]:.1f}", ha="center", fontsize=7)
        ax_l.text(x[i] + 0.18, host[i] + 0.3, f"{host[i]:.1f}", ha="center", fontsize=7)
    both = np.concatenate([gpu, host])
    ax_l.set_ylim(both.min() - 0.3 * (both.max() - both.min()), both.max() + 0.35 * (both.max() - both.min()))
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([r["short"] for r in rows], fontsize=8)
    ax_l.set_ylabel(f"time for {n} kernels (ms)\n(axis does not start at 0)")
    ax_l.set_title(f"Time for the whole loop of {n} kernels (mean of 3 processes)", fontsize=9.5)
    ax_l.legend(fontsize=7.5, loc="upper right")
    ax_l.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "opening_summary.png"), dpi=130)
    plt.close(fig)

    df = pd.DataFrame(rows_all).drop(columns=["short", "colour", "key", "col", "v"])
    df.to_csv(os.path.join(out, "opening.csv"), index=False, float_format="%.4f")
    print(df.round(3).to_string(index=False))


def plot_first(results, out, last=10):
    """opening_first10.png: iterations 0 to ``last`` of each per-iteration method, every process.
    Iteration 0 is launched but not timed (left out of every other number)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    have = {m[0] for m in methods()}
    series = [s for s in SERIES if s[1] and s[0] in have and shown(s[0])]
    first_key = dict(event_us="event_first_us", trace_us="trace_first_us")
    fig, ax = plt.subplots(figsize=(15, 5.6))
    x = np.arange(last + 1)
    ax.axvspan(-0.5, 0.5, color="0.9", lw=0, zorder=0)
    for key, col, label, _, colour in series:
        ys = np.array([[results[(key, k)][first_key[col]]] + list(results[(key, k)][col][:last]) for k in range(3)])
        ax.fill_between(x, ys.min(axis=0), ys.max(axis=0), color=colour, alpha=0.15, lw=0)
        ax.plot(x, np.median(ys, axis=0), "-o", ms=4, lw=1.6, color=colour, label=label)
    loop = np.mean([results[("loop", k)]["gpu_loop_ms"] * 1e3 / len(results[("trace", k)]["trace_us"])
                    for k in range(3)]) if "loop" in have and "trace" in have else None
    if loop:
        ax.axhline(loop, color="k", lw=1.8, label=f"one event pair around the whole loop / N: {loop:.1f} us")
    ax.text(0, ax.get_ylim()[1], "iteration 0:\nlaunched,\nnot timed", ha="center", va="top", fontsize=9, color="0.3")
    ax.set_xlim(-0.5, last + 0.5)
    ax.set_xticks(x)
    ax.set_xlabel("iteration")
    ax.set_ylabel("measured time per iteration (us)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    ax.set_title("Median process (line) and the range of the 3 processes (band)", fontsize=9.5)
    fig.suptitle(f"The first {last} iterations of the {describe()}, {HOW[LAUNCH]}", fontsize=12)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.88, bottom=0.24)
    fig.savefig(os.path.join(out, "opening_first10.png"), dpi=130)
    plt.close(fig)


def main():
    global NBYTES, LAUNCH, GRID_FIT, KERNEL, GEMM_K, REPLAYS, SHOW, REF_EMPTY
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="iterations per run")
    ap.add_argument("--mib", type=float, default=1024, help="buffer size read by every iteration")
    ap.add_argument("--worker", nargs=2, metavar=("EVENTS", "JSON"), help=argparse.SUPPRESS)
    ap.add_argument("--replot", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--launch", choices=["eager", "blocked", "graph"], default="eager")
    ap.add_argument("--grid-fit", action="store_true", help="size the grid to the data (for the size sweep)")
    ap.add_argument("--systrace", type=int, metavar="N", default=0,
                    help="only capture --sys-trace runs of N iterations (with and without events) for Perfetto")
    ap.add_argument("--kernel", choices=["read", "empty", *GEMMS], default="read")
    ap.add_argument("--k", type=int, default=GEMM_K, help="K of the GEMMs")
    ap.add_argument("--replays", type=int, default=1,
                    help="graph mode: replay the graph of --n kernels this many times inside the one event pair "
                         "and the trace (per-kernel numbers use n x replays)")
    ap.add_argument("--show", help="comma-separated runs to draw (events, events_trace, trace, loop); "
                                   "all are still run and written to opening.csv")
    ap.add_argument("--ref-empty", action="store_true",
                    help="draw the empty kernel's back-to-back time (results/opening/empty_n1000_graph)")
    a = ap.parse_args()
    SHOW = set(a.show.split(",")) if a.show else None
    REF_EMPTY = a.ref_empty
    NBYTES = int(a.mib * 2**20)
    LAUNCH = a.launch
    GRID_FIT = a.grid_fit
    KERNEL, GEMM_K = a.kernel, a.k
    REPLAYS = a.replays
    assert REPLAYS == 1 or LAUNCH == "graph", "--replays is for --launch graph"
    if a.worker:
        return worker(a.n, *a.worker)
    if KERNEL == "read":
        name = f"n{a.n}" if NBYTES == 2**30 else f"{a.mib:g}mib_n{a.n}"
    else:
        name = KERNEL + (f"_k{GEMM_K}" if KERNEL in GEMMS else "") + f"_n{a.n}"
    name += ("" if LAUNCH == "eager" else f"_{LAUNCH}") + ("_gridfit" if GRID_FIT else "")
    name += f"_x{REPLAYS}" if REPLAYS > 1 else ""
    out = os.path.join(RESULTS, "opening", name)
    if a.systrace:
        return systrace(out, a.systrace)
    if not a.replot:
        run(a.n, out)
    total = a.n * REPLAYS
    results = load(total, out, None)
    plot(results, total, out)
    if LAUNCH == "eager":
        plot_first(results, out)
    print(json.dumps({k: round(v, 2) for k, v in plot_gaps(results, total, out).items()}))


if __name__ == "__main__":
    main()
