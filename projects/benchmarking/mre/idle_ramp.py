"""The transition out of idle: what the first dispatches after an idle gap cost, how long until
they reach the post-transition level, and after how much idle a warm-up is needed.

    HIP_VISIBLE_DEVICES=4 python idle_ramp.py        # ~35 min -> results/idle_ramp/
    python idle_ramp.py --replot

Scope: the wake-up in the first tens to hundreds of ms, not the minutes-long approach to the
long-run steady state (the power-bound GEMM's 0.75% drift over 60 to 100 s; left to the power study).

Kernels:
  read1g     1 GiB read (opening.py's read_nt_kernel, ~150 us), not power-bound
  stamped1m  1 MiB read_stamped_kernel (~3 us): per-dispatch span from s_memrealtime stamps
  gemm       AITER GEMM 4096 x 4096 x 8192, 256 x 256 tile, 3 rotating input sets: power-bound

Each process: build, ~0.5 s of untimed replays, synchronize, sleep for the idle gap (0: no
synchronize, the timed work queued straight behind the warm-up), then about 1 s of work (0.5 s for
the GEMM) with the 1 ms firmware sampler running. The timed work is a chain of graphs of 1, 9, 90,
900 (9000 for stamped1m) kernels, then repeated chunks, with an event recorded between graphs, so
the uninstrumented run gives the mean over dispatches 1, 2 to 10, 11 to 100, 101 to 1000, ...

Variants (3 processes each, all in shuffled order):
  none   uninstrumented: the sparse event pairs, the stamps, the sampler
  trace  the same under rocprofv3 --kernel-trace --selected-regions (the timed work only)
No --pmc variant: no counters are used.

Reference ("post-transition" level): the same kernel and variant at idle gap 0, over the same
dispatches. It is not the long-run steady state.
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
OUT = os.path.join(HERE, "results", "idle_ramp")
GAPS_S = [0.0, 1e-3, 1e-2, 0.1, 1.0, 5.0]
VARIANTS = ["none", "trace", "trace_early"]
REPS = 3
WARMUP_S = 0.5
KERNELS = {  # name -> (label, segment sizes before the chunks, chunk, window s, trace name)
    "read1g": ("1 GiB read", [1, 9, 90, 900], 1000, 1.0, "read_nt_kernel"),
    "stamped1m": ("1 MiB stamped read", [1, 9, 90, 900, 9000], 10000, 1.0, "read_stamped_kernel"),
    "gemm": ("GEMM 4096 x 4096 x 8192 (power-bound)", [1, 9, 90, 900], 300, 0.5,
             "_gemm_a16w16_compute_bound_kernel"),
    "read64rot": ("64 MiB read, 6 rotating buffers", [1, 9, 90, 900], 1002, 1.0, "read_nt_kernel"),
}
ROT64 = 6  # 6 x 64 MiB = 384 MiB > the 256 MiB Infinity Cache: every dispatch reads from HBM
FIRST_N = [1, 10, 100, 1000]


def build(kernel):
    """(launch(i) for the i-th dispatch of the timed sequence, stamps tensor or None, slots)."""
    import torch
    if kernel == "read1g":
        import opening
        opening.KERNEL, opening.NBYTES = "read", 2**30
        f = opening.make_launch()
        return (lambda i, slot=None: f()), None
    if kernel == "read64rot":
        import opening
        opening.KERNEL, opening.NBYTES, opening.GRID_FIT = "read", 64 * 2**20, True
        fs = [opening.make_launch() for _ in range(ROT64)]
        return (lambda i, slot=None: fs[i % ROT64]()), None
    if kernel == "stamped1m":
        from timing_common import kernels
        segs, chunk = KERNELS[kernel][1], KERNELS[kernel][2]
        launch, info = kernels.make_read_stamped(2**20, sum(segs) + chunk)
        launch(0)
        torch.cuda.synchronize()
        return (lambda i, slot: launch(slot)), info["stamps"]
    from timing_common import kernels
    fs = []
    for s in range(3):
        torch.manual_seed(1234 + s)
        launch, check, _ = kernels.make_skinny(8192, M=4096, N=4096, tile=(256, 256))
        if s == 0:
            check()
        fs.append(launch)
    return (lambda i, slot=None: fs[i % 3]()), None


def worker(spec, path):
    import torch
    from timing_common import pm_sampler as pm, rotating
    p = json.loads(spec)
    _, segs, chunk, window, _ = KERNELS[p["kernel"]]
    launch, stamps = build(p["kernel"])
    S = sum(segs)

    def capture(start, count, slot0):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s), torch.cuda.graph(g):
            for j in range(count):
                launch(start + j, slot0 + j)
        return g

    graphs, off = [], 0
    for c in segs:
        graphs.append(capture(off, c, off))
        off += c
    g_chunk = capture(S, chunk, S)  # the chunk is a multiple of the sets: their order holds over replays
    torch.cuda.synchronize()
    t = time.perf_counter()
    g_chunk.replay()
    torch.cuda.synchronize()
    t_chunk = time.perf_counter() - t
    n_warm = 0 if p.get("cold") else max(1, round(WARMUP_S / t_chunk))
    est_us = t_chunk * 1e6 / chunk
    n_chunks = max(1, round((window - S * est_us * 1e-6) / t_chunk))
    seq = graphs + [g_chunk] * n_chunks
    bounds = np.cumsum([0] + segs + [chunk] * n_chunks).tolist()
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    ev = [Ev() for _ in range(len(seq) + 1)]
    mode = os.environ.get("IDLE_TRACE")  # "1": region around the timed work; "early": from before the warm-up
    tr = ctypes.CDLL(rotating.roctx_path()) if mode else None
    npz = path.replace(".json", "_pm.npz")
    with pm.PmSampler(pm.bdf_of_current_device(), npz):
        time.sleep(0.2)
        if mode == "early":  # the profiler is running before the GPU goes idle
            tr.roctxProfilerResume(0)
        t_warm = time.monotonic_ns()
        for _ in range(n_warm):
            g_chunk.replay()
        if p["gap"] > 0:
            torch.cuda.synchronize()
            t_idle = time.monotonic_ns()
            time.sleep(p["gap"])
        else:
            t_idle = None
        if mode == "1":
            tr.roctxProfilerResume(0)
        for e, g in zip(ev, seq):
            e.record()
            g.replay()
        ev[-1].record()
        if tr:
            tr.roctxProfilerPause(0)
        ev[-1].synchronize()
        t_end = time.monotonic_ns()
        time.sleep(0.1)
    seg_ms = [ev[i].elapsed_time(ev[i + 1]) for i in range(len(seq))]
    res = dict(p, bounds=bounds, seg_ms=seg_ms, n_warm=n_warm, t_warm_ns=t_warm, t_idle_ns=t_idle,
               t_end_ns=t_end, t_first_ns=t_end - int(ev[0].elapsed_time(ev[-1]) * 1e6), npz=npz,
               est_us=est_us)
    if stamps is not None:
        st = stamps.cpu().numpy()  # [slots, programs, 2], 10 ns ticks
        st0, st1 = st[:, :, 0].min(axis=1), st[:, :, 1].max(axis=1)
        idx = np.r_[np.arange(S), bounds[-1] - chunk + np.arange(chunk)]
        np.savez(path.replace(".json", "_stamps.npz"), idx=idx, start_tick=st0, end_tick=st1)
    json.dump(res, open(path, "w"))


def tag_of(p):
    return f"{p['kernel']}_g{p['gap']:g}_{p['variant']}_r{p['rep']}"


def run(kernels, variants):
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    pts = [dict(kernel=k, gap=g, variant=v, rep=r) for k in kernels for g in GAPS_S for v in variants
           for r in range(REPS)]
    random.Random(1).shuffle(pts)
    for i, p in enumerate(pts):
        tag = tag_of(p)
        js = os.path.join(OUT, "runs", tag + ".json")
        if os.path.exists(js):
            continue
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p), js]
        env = dict(os.environ)
        if p["variant"] in ("trace", "trace_early"):
            env = {k: v for k, v in env.items() if not k.startswith("ROCPROFILER_REGISTER")}
            env["IDLE_TRACE"] = "1" if p["variant"] == "trace" else "early"
            cmd = ["rocprofv3", "--kernel-trace", "--selected-regions", "--output-format", "csv",
                   "-d", os.path.join(OUT, "traces"), "-o", tag, "--"] + cmd
        pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
        if pr.returncode:
            print(pr.stderr[-3000:])
            raise SystemExit(tag + " failed")
        r = json.load(open(js))
        b, s = r["bounds"], r["seg_ms"]
        print(f"[{i + 1}/{len(pts)}] {tag}: first {s[0] * 1e3:.2f} us, 2-10 {s[1] * 1e3 / 9:.2f} us, "
              f"rest {sum(s[4:]) * 1e3 / (b[-1] - b[4]):.3f} us", flush=True)


# ---- analysis ----------------------------------------------------------------------------------
def load_runs():
    runs = []
    for f in sorted(glob.glob(os.path.join(OUT, "runs", "*.json"))):
        r = json.load(open(f))
        r["tag"] = os.path.basename(f)[:-5]
        runs.append(r)
    return runs


def per_dispatch(r):
    """(time of each dispatch's start since the first, ms; duration, us) from the stamps or the
    trace; None if the run has neither (uninstrumented read1g and gemm)."""
    if r["kernel"] == "stamped1m":
        z = np.load(os.path.join(OUT, "runs", r["tag"] + "_stamps.npz"))
        t = (z["start_tick"] - z["start_tick"][0]) * 1e-5
        return t, (z["end_tick"] - z["start_tick"]) * 1e-2, z["idx"]
    d = trace_dispatches(r)
    if d is None:
        return None
    return (d[:, 0] - d[0, 0]) / 1e6, (d[:, 1] - d[:, 0]) / 1e3, np.arange(len(d))


def trace_dispatches(r):
    """The timed dispatches of a traced run, (start_ns, end_ns) each: the last ones in the trace
    (trace_early also holds the warm-up)."""
    if not r["variant"].startswith("trace"):
        return None
    path = glob.glob(os.path.join(OUT, "traces", "**", f"{r['tag']}_kernel_trace.csv"), recursive=True)[0]
    name = KERNELS[r["kernel"]][4]
    d = np.array(sorted((int(x["Start_Timestamp"]), int(x["End_Timestamp"])) for x in csv.DictReader(open(path))
                        if x["Kernel_Name"] == name))
    return d[-r["bounds"][-1]:]


def trace_first(r):
    """From the trace: durations of dispatches 0, 1 and 2 to 10, and the gaps (start - previous
    end) after dispatch 0 and within dispatches 1 to 10, in us."""
    d = trace_dispatches(r)
    dur = (d[:, 1] - d[:, 0]) / 1e3
    gap = (d[1:, 0] - d[:-1, 1]) / 1e3
    return dict(tr_d0_us=dur[0], tr_gap01_us=gap[0], tr_d1_us=dur[1], tr_d2_10_us=float(dur[2:11].mean()),
                tr_gap_1_10_us=float(gap[1:10].mean()), tr_s2s01_us=(d[1, 0] - d[0, 0]) / 1e3,
                tr_level_us=float(dur[len(dur) // 2:].mean()))


def first_n_events(r):
    """Mean time per dispatch over the first N dispatches, from the event pairs."""
    b, s = np.array(r["bounds"]), np.array(r["seg_ms"]) * 1e3
    cum = np.r_[0, np.cumsum(s)]
    return {n: float(cum[list(b).index(n)] / n) for n in FIRST_N if n in b}


def rest_events(r):
    b, s = r["bounds"], r["seg_ms"]
    return sum(s[4:]) * 1e3 / (b[-1] - b[4])


BINS_MS = [0, 1, 2, 5, 10, 20, 50, 100, 200]


def ramp(t, dur):
    """Against the run's own level (mean over the second half of the window; processes differ by
    0.5 to 1.4%, so the idle-0 level of another process is no reference here): mean slowdown per
    time bin (%), the excess time accumulated by 200 ms (us), and when 90% of it had accumulated."""
    lvl = dur[t > t[-1] / 2].mean()
    edges = BINS_MS + [np.inf]
    bins = [100 * (dur[(t >= a) & (t < b)].mean() / lvl - 1) if ((t >= a) & (t < b)).any() else np.nan
            for a, b in zip(edges[:-1], edges[1:])]
    c = np.cumsum(dur - lvl)
    tot = c[t <= 200][-1]
    t90 = float(t[np.argmax(c >= 0.9 * tot)]) if tot > 0 else 0.0
    return bins, float(tot), t90


def analyze():
    import pandas as pd
    runs = load_runs()
    rows = []
    pdx = {}
    for r in runs:
        pd_ = per_dispatch(r)
        pdx[r["tag"]] = pd_
        row = dict(kernel=r["kernel"], gap=r["gap"], variant=r["variant"], rep=r["rep"], rest_ev_us=rest_events(r))
        for n, v in first_n_events(r).items():
            row[f"ev_first{n}"] = v
        if pd_ is not None and r["kernel"] != "stamped1m":
            bins, row["excess_us"], row["t90_ms"] = ramp(*pd_[:2])
            for b, v in zip(BINS_MS, bins):
                row[f"bin{b}"] = v
            row.update(trace_first(r))
        if r["kernel"] == "stamped1m":
            t, span, _ = pd_
            row.update(span0_us=span[0], span_rest_us=float(span[100:].mean()),
                       s2s01_us=float(t[1] - t[0]) * 1e3, s2s_1_10_us=float(np.diff(t[1:11]).mean()) * 1e3,
                       s2s_100_1000_us=float(np.diff(t[100:1001]).mean()) * 1e3)
        rows.append(row)
    df = pd.DataFrame(rows)
    out = []
    for (k, v, g), sub in df.groupby(["kernel", "variant", "gap"]):
        ref = df[(df.kernel == k) & (df.variant == v) & (df.gap == 0)]
        row = dict(kernel=k, variant=v, gap=g)
        for n in FIRST_N:
            c = f"ev_first{n}"
            row[f"ev_first{n}_us"] = sub[c].mean()
            row[f"ev_extra{n}_us"] = (sub[c].mean() - ref[c].mean()) * n
            row[f"ev_err{n}_pct"] = 100 * (sub[c].mean() / ref[c].mean() - 1)
            row[f"ev_err{n}_max_pct"] = 100 * (sub[c].max() / ref[c].mean() - 1)
        row["rest_ev_us"] = sub["rest_ev_us"].mean()
        row["rest_ev_vs_gap0_pct"] = 100 * (sub["rest_ev_us"].mean() / ref["rest_ev_us"].mean() - 1)
        extra = [c for c in sub.columns if c.startswith(("bin", "span", "s2s", "tr_")) or c in ("excess_us",)]
        for c in extra:
            if sub[c].notna().all():
                row[c] = sub[c].mean()
        if "t90_ms" in sub and sub["t90_ms"].notna().all():
            row["t90_ms"] = sub["t90_ms"].median()
        out.append(row)
    return runs, df, pd.DataFrame(out), pdx


def plot(runs, df, pdx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from timing_common import pm_sampler as pm
    ks = [k for k in KERNELS if any(r["kernel"] == k for r in runs)]
    vs = [v for v in VARIANTS if any(r["variant"] == v for r in runs)]
    fig, axs = plt.subplots(2 * len(ks), len(vs), figsize=(7.5 * len(vs), 4.6 * len(ks)), squeeze=False,
                            gridspec_kw=dict(height_ratios=[2.2, 1] * len(ks)))
    cmap = plt.get_cmap("viridis")
    gcol = {g: cmap(i / (len(GAPS_S) - 1)) for i, g in enumerate(GAPS_S)}
    for ki, k in enumerate(ks):
        for vi, v in enumerate(vs):
            ax, axc = axs[2 * ki][vi], axs[2 * ki + 1][vi]
            sub = [r for r in runs if r["kernel"] == k and r["variant"] == v and r["rep"] == 0]
            if not sub:
                ax.axis("off")
                axc.axis("off")
                continue
            for r in sorted(sub, key=lambda r: r["gap"]):
                lab = f"idle {r['gap'] * 1e3:g} ms" if r["gap"] < 1 else f"idle {r['gap']:g} s"
                pd_ = pdx[r["tag"]]
                if pd_ is not None and k != "stamped1m":
                    t, dur, idx = pd_
                    lvl = dur[t > t[-1] / 2].mean()
                    w = 10
                    m = np.convolve(dur, np.ones(w) / w, mode="valid")
                    ax.plot(np.maximum(t[w - 1:], 1e-3), m / lvl, color=gcol[r["gap"]], lw=1, label=lab)
                else:
                    b, s = np.array(r["bounds"]), np.array(r["seg_ms"])
                    refs = [np.array(q["seg_ms"]) for q in runs if q["kernel"] == k and q["variant"] == v
                            and q["gap"] == 0]
                    m = min(len(x) for x in refs + [s])
                    s, b = s[:m], b[:m + 1]
                    te = np.r_[0, np.cumsum(s)]
                    per = s / np.mean([x[:m] for x in refs], axis=0)
                    ax.step(np.maximum(te, 1e-3), np.r_[per, per[-1]], where="post", color=gcol[r["gap"]],
                            lw=1.2, label=lab)
                w_ = pm.windows(pm.load(r["npz"]))
                tt = (w_["host_ns"] - r["t_first_ns"]) / 1e6
                sel = (tt > -5) & (tt < (r["t_end_ns"] - r["t_first_ns"]) / 1e6)
                axc.plot(np.maximum(tt[sel], 1e-3), w_["clk_mhz"][sel].mean(axis=1), color=gcol[r["gap"]], lw=1)
            src, ylab = "event pairs between graphs", "time per dispatch / idle 0,\nsame dispatches"
            if v != "none" and k != "stamped1m":
                src, ylab = "rocprofv3 trace (10-dispatch rolling mean)", "time per dispatch /\nthe run's late level"
            how = dict(none="uninstrumented", trace="under the kernel trace (started after the idle gap)",
                       trace_early="under the kernel trace (started before the warm-up)")[v]
            ax.set(xscale="log", ylabel=ylab, title=f"{KERNELS[k][0]}, {how}:\n{src}")
            ax.title.set_fontsize(9.5)
            ax.axhline(1, color="0.5", lw=0.8)
            ax.axhspan(0.99, 1.01, color="0.85", alpha=0.5)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, ncol=3)
            lo, hi = ax.get_ylim()
            ax.set_ylim(max(lo, 0.9), min(hi, 1.6))
            axc.set(xscale="log", xlabel="ms since the first timed dispatch", ylabel="clock (MHz), 1 ms\nmean of XCDs")
            axc.grid(alpha=0.3)
            axc.set_xlim(ax.get_xlim())
    fig.suptitle("Coming out of idle: time per dispatch after an idle gap (first process of 3), clock below",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "idle_ramp.png"), dpi=110)
    plt.close(fig)


def summarize():
    runs, df, agg, pdx = analyze()
    plot(runs, df, pdx)
    df.to_csv(os.path.join(OUT, "runs.csv"), index=False, float_format="%.4f")
    agg.to_csv(os.path.join(OUT, "idle_ramp.csv"), index=False, float_format="%.4f")
    gl = lambda g: f"{g * 1e3:g} ms" if g < 1 else f"{g:g} s"
    lines = ["# Coming out of idle", "",
             "0.5 s of untimed replays, then an idle gap, then ~1 s of work (0.5 s for the GEMM) as a chain of "
             "graphs with an event between them. Mean of 3 processes. `idle_ramp.py`.", "",
             "- **First N (event pairs):** mean time per dispatch over the first N against the same kernel and "
             "variant at idle 0, over the same dispatches (the graph boundaries and events are in both). Extra: "
             "(that difference) x N, the time lost in total.",
             "- **Ramp (trace, 1 GiB read and GEMM):** mean slowdown per time bin against the run's own level (mean "
             "over the second half of the window), the excess time accumulated by 200 ms, and when 90% of it had "
             "accumulated.",
             "- **Stamps (1 MiB read):** in-kernel span of dispatch 0 and the start-to-start time of consecutive "
             "dispatches.", ""]
    for k in KERNELS:
        a = agg[agg.kernel == k]
        if a.empty:
            continue
        lines += [f"## {KERNELS[k][0]}", "", "**First N, from the event pairs: error (%, mean of 3; max in brackets) "
                  "and extra time in total (us)**", "",
                  "| idle gap | variant | " + " | ".join(f"first {n}" for n in FIRST_N) +
                  " | extra, first 1000 (us) | from 1000 on (us) | vs idle 0 |",
                  "|---|---|" + "---|" * (len(FIRST_N) + 3)]
        for _, r in a.sort_values(["variant", "gap"]).iterrows():
            cells = [f"{r[f'ev_err{n}_pct']:+.2f} ({r[f'ev_err{n}_max_pct']:+.2f})" for n in FIRST_N]
            lines.append(f"| {gl(r.gap)} | {r.variant} | " + " | ".join(cells) +
                         f" | {r.ev_extra1000_us:.1f} | {r.rest_ev_us:.3f} | {r.rest_ev_vs_gap0_pct:+.2f}% |")
        if "excess_us" in a and a["excess_us"].notna().any():
            tr = a[a["excess_us"].notna()].sort_values(["variant", "gap"])
            lines += ["", "**Ramp, from the trace: slowdown per time bin (%, against the run's own level)**", "",
                      "| idle gap | variant | " + " | ".join(f"{b0:g} to {b1:g} ms" for b0, b1 in
                                                           zip(BINS_MS, BINS_MS[1:] + [None]) if b1) +
                      " | from 200 ms | excess by 200 ms (ms) | 90% by (ms) |",
                      "|---|---|" + "---|" * (len(BINS_MS) + 2)]
            for _, r in tr.iterrows():
                cells = [f"{r[f'bin{b}']:+.1f}" for b in BINS_MS]
                lines.append(f"| {gl(r.gap)} | {r.variant} | " + " | ".join(cells) +
                             f" | {r.excess_us / 1e3:.2f} | {r.t90_ms:.1f} |")
            lines += ["", "**The first dispatches, from the trace (us, mean of 3). Gap: start - previous end.**", "",
                      "| idle gap | variant | dispatch 0 | gap after 0 | dispatch 1 | dispatches 2 to 10 | "
                      "gaps within 1 to 10 | start 0 to start 1 | late level |", "|---|---|---|---|---|---|---|---|---|"]
            for _, r in tr.iterrows():
                lines.append(f"| {gl(r.gap)} | {r.variant} | {r.tr_d0_us:.2f} | {r.tr_gap01_us:.2f} | {r.tr_d1_us:.2f} | "
                             f"{r.tr_d2_10_us:.2f} | {r.tr_gap_1_10_us:.2f} | {r.tr_s2s01_us:.2f} | {r.tr_level_us:.2f} |")
        if k == "stamped1m":
            lines += ["", "**Stamps: where the time goes (us, mean of 3)**", "",
                      "| idle gap | variant | span of dispatch 0 | span from dispatch 100 | start 0 to start 1 | "
                      "start to start, 1 to 10 | start to start, 100 to 1000 |", "|---|---|---|---|---|---|---|"]
            for _, r in a.sort_values(["variant", "gap"]).iterrows():
                lines.append(f"| {gl(r.gap)} | {r.variant} | {r.span0_us:.2f} | {r.span_rest_us:.2f} | {r.s2s01_us:.2f} | "
                             f"{r.s2s_1_10_us:.2f} | {r.s2s_100_1000_us:.3f} |")
        lines.append("")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--kernels", nargs="+", default=["read1g", "stamped1m", "gemm"], choices=list(KERNELS))
    ap.add_argument("--variants", nargs="+", default=["none", "trace"], choices=VARIANTS)
    a = ap.parse_args()
    if a.worker:
        return worker(*a.worker)
    if not a.replot:
        run(a.kernels, a.variants)
    summarize()


if __name__ == "__main__":
    main()
