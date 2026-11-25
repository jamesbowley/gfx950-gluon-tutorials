"""What each graph replay costs: the same total number of kernels, captured as graphs of n kernels
and replayed R = total / n times inside one event pair.

    HIP_VISIBLE_DEVICES=4 python graph_size.py          # ~20 min -> results/graph_size/
    python graph_size.py --replot

Kernels: empty (1 workgroup), 1 MiB read (full grid, ~2.7 us), 32 MiB read (grid fitted to the
data, ~3.3 us), all with 10,000 kernels in total and n in {1, 10, 100, 1000, 10000}; the 1 GiB
read (~150 us) with 1000 in total and n in {1, 10, 100, 1000}.

Each process: capture, 2 s idle, ~0.5 s of untimed replays of the same graph, then one event pair
around the R replays, queued without a synchronize. Three variants, 3 processes per point, all in
shuffled order:
  plain    the replays enqueued by the host as the GPU runs them
  blocked  the replays queued behind the blocking kernel, then released (the host is out of the way;
           an overhead that stays is on the GPU). At most 12,000 / (n + 1) replays fit (n = 1: 6000)
  traced   plain under rocprofv3 --kernel-trace --selected-regions (1 GiB read only: below ~4.3 us
           the trace reports its own floor, and it adds work per dispatch)

Per point: time per kernel = event pair / total. Fit per kernel and variant:
  time per kernel = t + c / n     (c: cost per replay, us)
For the traced 1 GiB read: each replay's first kernel against the others, and the gap before it.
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
RESULTS = os.environ.get("MRE_RESULTS", os.path.join(HERE, "results"))
OUT = os.path.join(RESULTS, "graph_size")
KERNELS = {  # name -> (opening.py kernel, MiB, grid-fit, total kernels, graph sizes)
    "empty": ("empty", 1, False, 10000, [1, 10, 100, 1000, 10000]),
    "1 MiB read": ("read", 1, False, 10000, [1, 10, 100, 1000, 10000]),
    "32 MiB read": ("read", 32, True, 10000, [1, 10, 100, 1000, 10000]),
    "1 GiB read": ("read", 1024, False, 1000, [1, 10, 100, 1000]),
}
VARIANTS = ["plain", "blocked", "traced"]
REPS = 3
WARMUP_S = 0.5
# The queue holds ~16K packets and a replay of n kernels takes n + 1; a full queue blocks the host
# before it releases the blocker.
BLOCKED_PACKETS = 12000


def make_launch(kernel):
    import opening
    kind, mib, fit, _, _ = KERNELS[kernel]
    opening.KERNEL, opening.NBYTES, opening.GRID_FIT = kind, int(mib * 2**20), fit
    return opening.make_launch(), opening.kernel_name()


def worker(spec, path):
    import torch
    from timing_common import rotating
    p = json.loads(spec)
    launch, _ = make_launch(p["kernel"])
    n, total = p["n"], KERNELS[p["kernel"]][3]
    R = total // n
    if p["variant"] == "blocked":
        R = min(R, BLOCKED_PACKETS // (n + 1))
        total = R * n
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s), torch.cuda.graph(g):
        for _ in range(n):
            launch()
    torch.cuda.synchronize()
    t = time.perf_counter()
    g.replay()
    torch.cuda.synchronize()
    n_warm = max(1, round(WARMUP_S / (time.perf_counter() - t)))
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    ref, end = Ev(), Ev()
    tr = ctypes.CDLL(rotating.roctx_path()) if p["variant"] == "traced" else None
    blk = None
    if p["variant"] == "blocked":
        from timing_common.blocker import Blocker
        blk = Blocker()
        blk.block()
        blk.release()
        torch.cuda.synchronize()
    time.sleep(2.0)
    for _ in range(n_warm):
        g.replay()
    if blk:
        torch.cuda.synchronize()  # the warm-up must not hold queue slots
        blk.block()
    if tr:
        tr.roctxProfilerResume(0)
    ref.record()
    t0 = time.perf_counter()
    for _ in range(R):
        g.replay()
    t1 = time.perf_counter()
    end.record()
    if blk:
        blk.release()
    end.synchronize()
    t2 = time.perf_counter()
    if tr:
        tr.roctxProfilerPause(0)
    if blk and blk.timed_out():
        raise RuntimeError("the blocking kernel timed out before the replays were enqueued")
    json.dump(dict(p, R=R, total=total, n_warm=n_warm, us_per_kernel=ref.elapsed_time(end) * 1e3 / total,
                   enqueue_us_per_replay=(t1 - t0) * 1e6 / R, host_ms=(t2 - t0) * 1e3), open(path, "w"))


def tag_of(p):
    return f"{p['kernel'].replace(' ', '_')}_n{p['n']}_{p['variant']}_r{p['rep']}"


def run():
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    pts = [dict(kernel=k, n=n, variant=v, rep=r) for k, (_, _, _, _, ns) in KERNELS.items() for n in ns
           for v in VARIANTS for r in range(REPS) if v != "traced" or k == "1 GiB read"]
    random.Random(0).shuffle(pts)
    for i, p in enumerate(pts):
        tag = tag_of(p)
        js = os.path.join(OUT, "runs", tag + ".json")
        if os.path.exists(js):
            continue
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p), js]
        env = None
        if p["variant"] == "traced":
            env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
            cmd = ["rocprofv3", "--kernel-trace", "--selected-regions", "--output-format", "csv",
                   "-d", os.path.join(OUT, "traces"), "-o", tag, "--"] + cmd
        pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
        if pr.returncode:
            print(pr.stderr[-3000:])
            raise SystemExit(tag + " failed")
        r = json.load(open(js))
        print(f"[{i + 1}/{len(pts)}] {tag}: {r['us_per_kernel']:.4f} us per kernel, "
              f"enqueue {r['enqueue_us_per_replay']:.1f} us per replay", flush=True)


def boundary(tag, n, name):
    """Traced run: trace durations of each replay's first kernel against the rest, and the gap
    (start - previous end) before first kernels against within a replay."""
    path = glob.glob(os.path.join(OUT, "traces", "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
    d = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"])) for r in csv.DictReader(open(path))
               if r["Kernel_Name"] == name)
    s, e = np.array(d).T
    dur = (e - s) / 1e3
    gap = np.r_[np.nan, (s[1:] - e[:-1]) / 1e3]
    first = np.arange(len(d)) % n == 0
    first[0] = False  # nothing before it in the region
    rest = np.arange(len(d)) % n != 0
    return dict(dispatches=len(d), first_us=float(np.mean(dur[first])), rest_us=float(np.mean(dur[rest])) if rest.any()
                else float("nan"), gap_first_us=float(np.mean(gap[first])),
                gap_rest_us=float(np.nanmean(gap[rest][1:])) if rest.sum() > 1 else float("nan"),
                span_us_per_kernel=float((e[-1] - s[0]) / 1e3 / len(d)))


def analyze():
    import pandas as pd
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "runs", "*.json")))]
    df = pd.DataFrame(rows)
    agg = df.groupby(["kernel", "variant", "n"]).agg(
        us=("us_per_kernel", "mean"), us_min=("us_per_kernel", "min"), us_max=("us_per_kernel", "max"),
        enqueue_us=("enqueue_us_per_replay", "mean")).reset_index()
    fits = []
    for (k, v), g in agg.groupby(["kernel", "variant"]):
        sub = df[(df.kernel == k) & (df.variant == v)]
        A = np.c_[np.ones(len(sub)), 1.0 / sub["n"].values]
        (t, c), *_ = np.linalg.lstsq(A, sub["us_per_kernel"].values, rcond=None)
        # without n = 1, where a replay of one kernel may not be a graph-sized cost
        s2 = sub[sub.n > 1]
        (t2, c2), *_ = np.linalg.lstsq(np.c_[np.ones(len(s2)), 1.0 / s2["n"].values], s2["us_per_kernel"].values,
                                       rcond=None)
        fits.append(dict(kernel=k, variant=v, t_us=t, c_us=c, t_us_n_gt_1=t2, c_us_n_gt_1=c2,
                         min_graph_ms=c / 0.001 / 1e3))
    fits = pd.DataFrame(fits)
    bnd = []
    for f in sorted(glob.glob(os.path.join(OUT, "runs", "1_GiB_read_*_traced_*.json"))):
        r = json.load(open(f))
        _, name = KERNELS["1 GiB read"][0], "read_nt_kernel"
        bnd.append(dict(n=r["n"], rep=r["rep"], **boundary(tag_of(r), r["n"], name)))
    bnd = pd.DataFrame(bnd).groupby("n").mean(numeric_only=True).drop(columns="rep").reset_index() if bnd else None
    return df, agg, fits, bnd


def plot(agg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
    cols = dict(zip(KERNELS, ("tab:gray", "tab:blue", "tab:green", "tab:red")))
    styles = dict(plain=("-", "o"), blocked=("--", "s"), traced=(":", "^"))
    for (k, v), g in agg.groupby(["kernel", "variant"]):
        g = g.sort_values("n")
        ref = float(g[g.n == 1000]["us"].iloc[0])
        ls, mk = styles[v]
        axs[0].plot(g.n, g.us / ref, ls, marker=mk, color=cols[k], ms=4, label=f"{k}, {v} ({ref:.3f} us at n = 1000)")
        if k == "32 MiB read":  # the share served from the Infinity Cache changes with n: not a replay cost
            continue
        big = g.n.max()
        base = float(g[g.n == big]["us"].iloc[0])
        sel = g[g.n <= (1 if k == "1 GiB read" else 100)]  # above that the difference is within the noise
        axs[1].plot(sel.n, (sel.us - base) * sel.n / (1 - sel.n / big), ls, marker=mk, color=cols[k], ms=4,
                    label=f"{k}, {v}")
    axs[0].set(xscale="log", xlabel="kernels per graph (n)", ylabel="time per kernel / its value at n = 1000",
               title="Time per kernel against graph size\n(same total kernels, mean of 3 processes)")
    axs[0].axhline(1.0, color="0.5", lw=0.8)
    axs[0].set_yscale("log")
    axs[0].set_ylim(0.95, 3.6)
    axs[0].set_yticks([1, 1.1, 1.25, 1.5, 2, 3])
    axs[0].set_yticklabels(["1", "1.1", "1.25", "1.5", "2", "3"])
    axs[0].legend(fontsize=7.5)
    axs[1].set(xscale="log", xlabel="kernels per graph (n)", ylabel="implied cost per replay (us)",
               title="Cost per replay, (t(n) - t(largest n)) x n / (1 - n / largest n)\n"
                     "1 GiB read: n = 1 only. 32 MiB read left out (its cache hit rate changes with n)")
    axs[1].title.set_fontsize(9.5)
    axs[1].axhline(0, color="0.5", lw=0.8)
    axs[1].set_ylim(0, 4.5)
    axs[1].legend(fontsize=7.5)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "graph_size.png"), dpi=130)
    plt.close(fig)


def plot_simple(kernel="1 MiB read", min_graph_ms=4.0):
    """graph_overhead_1mib.png: time per kernel against kernels per graph for one kernel (host
    enqueueing), with the fit t + c / n and the graph size that holds min_graph_ms of work."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df, agg, fits, _ = analyze()
    g = agg[(agg.kernel == kernel) & (agg.variant == "plain")].sort_values("n")
    f = fits[(fits.kernel == kernel) & (fits.variant == "plain")].iloc[0]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.errorbar(g.n, g.us, yerr=[g.us - g.us_min, g.us_max - g.us], fmt="o", color="tab:blue", ms=6, capsize=3,
                label=f"{kernel}: one event pair / kernels (mean of 3 processes, bars: range)")
    for _, r in g.iterrows():
        ax.annotate(f"{r.us:.2f} us", (r.n, r.us), xytext=(6, 6), textcoords="offset points", fontsize=8.5)
    x = np.logspace(0, 4, 200)
    ax.plot(x, f.t_us + f.c_us / x, "-", color="0.4", lw=1,
            label=f"fit: {f.t_us:.2f} us + ({f.c_us:.1f} us per replay) / (n kernels per replay)")
    n_min = min_graph_ms * 1e3 / f.t_us
    ax.axvline(n_min, color="tab:green", ls="--", lw=1)
    ax.text(n_min * 1.1, f.t_us + 0.6 * (g.us.max() - f.t_us), f"graphs of {min_graph_ms:g} ms of work\n"
            f"({n_min:,.0f} kernels)", fontsize=8.5, color="tab:green")
    ax.set_xscale("log")
    ax.set_xlabel("n, kernels per graph (10,000 kernels in total: the graph is replayed 10,000 / n times)")
    ax.set_ylabel("time per kernel (us)")
    ax.set_ylim(0, g.us.max() * 1.15)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left", frameon=False)
    ax.set_title(f"Each graph replay costs about {f.c_us:.1f} us", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "graph_overhead_1mib.png"), dpi=130)
    plt.close(fig)


def summarize():
    df, agg, fits, bnd = analyze()
    plot(agg)
    lines = ["# Graph-replay overhead", "",
             "Same total kernels per run (10,000; 1000 for the 1 GiB read), graphs of n kernels replayed "
             "total / n times inside one event pair, after 2 s idle and ~0.5 s of untimed replays. "
             "Mean of 3 processes (range in brackets). `graph_size.py`.", "",
             "## Time per kernel (us)", ""]
    for k in KERNELS:
        g = agg[agg.kernel == k]
        if g.empty:
            continue
        ns = sorted(g.n.unique())
        lines += [f"**{k}**", "", "| variant | " + " | ".join(f"n = {n}" for n in ns) + " | enqueue per replay (us) |",
                  "|---|" + "---|" * (len(ns) + 1)]
        for v in VARIANTS:
            gv = g[g.variant == v].set_index("n")
            if gv.empty:
                continue
            cells = [f"{gv.loc[n, 'us']:.4f} ({gv.loc[n, 'us_min']:.4f} to {gv.loc[n, 'us_max']:.4f})" for n in ns]
            enq = ", ".join(f"{gv.loc[n, 'enqueue_us']:.1f}" for n in ns)
            lines.append(f"| {v} | " + " | ".join(cells) + f" | {enq} |")
        lines.append("")
    lines += ["## Fit: time per kernel = t + c / n", "",
              "| kernel | variant | t (us) | c (us per replay) | t, n > 1 | c, n > 1 | G = c / 0.001 (ms) |",
              "|---|---|---|---|---|---|---|"]
    for _, f in fits.iterrows():
        lines.append(f"| {f.kernel} | {f.variant} | {f.t_us:.4f} | {f.c_us:.2f} | {f.t_us_n_gt_1:.4f} | "
                     f"{f.c_us_n_gt_1:.2f} | {f.min_graph_ms:.2f} |")
    if bnd is not None:
        lines += ["", "## 1 GiB read, traced: replay boundaries", "",
                  "Mean over 3 processes. First: each replay's first kernel (after the first replay); "
                  "rest: the other kernels. Gap: start - previous end.", "",
                  "| n | first kernel (us) | other kernels (us) | gap before first (us) | gap within (us) | "
                  "trace span / kernel (us) |", "|---|---|---|---|---|---|"]
        for _, b in bnd.iterrows():
            lines.append(f"| {int(b.n)} | {b.first_us:.2f} | {b.rest_us:.2f} | {b.gap_first_us:.3f} | "
                         f"{b.gap_rest_us:.3f} | {b.span_us_per_kernel:.2f} |")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    agg.to_csv(os.path.join(OUT, "graph_size.csv"), index=False, float_format="%.5f")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--simple", action="store_true", help="also draw graph_overhead_1mib.png (the 1 MiB read only)")
    a = ap.parse_args()
    if a.worker:
        return worker(*a.worker)
    if not a.replot:
        run()
    summarize()
    if a.simple:
        plot_simple()


if __name__ == "__main__":
    main()
