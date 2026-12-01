"""Stage 0 of stopping_method.md: the noise of the measurement itself.

A spin kernel (one workgroup) loops until a fixed number of ticks of the GPU's constant 100 MHz
clock (s_memrealtime) have passed, so its true duration is fixed: it does not depend on the GFX
clock, power, temperature or memory. Its graph is timed exactly like a benchmark (a graph of at
least 4 ms, an event after every replay, timing_common.boundary). The scatter of the measured
replays is then the measurement's own noise: event timestamps, the dispatch of each kernel and of
each replay.

Configurations (dispatches per graph x spin per dispatch): 40 x 100 us (a long kernel) and
1000 x 4 us (a short kernel, where dispatch cost is a large part). Each is replayed for SECONDS.

    HIP_VISIBLE_DEVICES=2 python3 stop_floor.py            # -> results/stop/floor/summary.md, ../stopping_method_figures/s0_floor.png
"""

import argparse
import json
import os

import numpy as np
import triton
import triton.language as tl

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "floor")
FIGS = os.path.join(os.path.dirname(sc.HERE), "stopping_method_figures")
CONFIGS = [(40, 100.0, 4), (1000, 4.0, 4), (40, 100.0, 32)]
SECONDS = 60.0


@triton.jit
def _realtime():
    return tl.inline_asm_elementwise("s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s", [],
                                     dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def spin_kernel(out_ptr, ticks):
    t0 = _realtime()
    t = t0
    while t - t0 < ticks:
        t = _realtime()
    tl.store(out_ptr, t - t0)


def measure(n, spin_us, seconds, max_inflight=4):
    import torch
    from timing_common import boundary
    out = torch.zeros(1, device="cuda", dtype=torch.int64)
    ticks = int(round(spin_us * 100))
    launch = lambda: spin_kernel[(1,)](out, ticks, num_warps=1)
    launch()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    st = torch.cuda.Stream()
    with torch.cuda.stream(st), torch.cuda.graph(g):
        for _ in range(n):
            launch()
    torch.cuda.synchronize()
    for _ in range(50):
        g.replay()
    r = boundary.run(g, seconds, max_inflight=max_inflight)
    return r, int(out.item())


def stats(span, rate):
    """Replay SD, lag-1 correlation and the SD of block means against the independent prediction (%)."""
    mu = span.mean()
    pct = 100 * (span / mu - 1)
    sd = float(pct.std(ddof=1))
    z = pct - pct.mean()
    lag1 = float((z[:-1] * z[1:]).sum() / (z * z).sum())
    blk = []
    for w in (0.01, 0.1, 1.0, 10.0):
        m = int(round(w * rate))
        if m < 1 or len(pct) // m < 4:
            continue
        v = pct[:len(pct) // m * m].reshape(-1, m).mean(axis=1)
        blk.append(dict(w=w, n=m, sd=float(v.std(ddof=1)), iid=sd / np.sqrt(m)))
    med = np.median(pct)
    robust = float(1.4826 * np.median(np.abs(pct - med)))
    out = np.abs(pct - med) > 1.0
    return dict(mean_us=float(mu), replay_sd_pct=sd, lag1=lag1, p999_pct=float(np.percentile(np.abs(pct), 99.9)),
                max_pct=float(np.abs(pct).max()), blocks=blk, robust_sd_pct=robust, outliers=int(out.sum()),
                outlier_share_of_mean_pct=float(pct[out].sum() / len(pct)),
                sd_without_outliers_pct=float(pct[~out].std(ddof=1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--plot", action="store_true", help="only redraw the figure from the saved spans")
    a = ap.parse_args()
    if a.plot:
        return plot(a.out)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    res = []
    spans = {}
    for n, spin, q in CONFIGS:
        r, last = measure(n, spin, a.seconds, q)
        span = r["us"]
        rate = len(span) / (span.sum() / 1e6)
        s = stats(span, rate)
        true = n * spin
        s.update(config=f"{n} x {spin:g} us, {q} replays queued", n=n, spin_us=spin, queued=q, true_us=true,
                 replays=len(span), overhead_us_per_dispatch=(s["mean_us"] - true) / n, last_spin_ticks=last)
        res.append(s)
        spans[s["config"]] = span
        np.savez_compressed(os.path.join(a.out, f"spin_{n}x{spin:g}_q{q}.npz"), us=span, host_ns=r["host_ns"])
        print(f"{s['config']}: {len(span)} replays, mean {s['mean_us']:.2f} us (spin {true:.0f} us, "
              f"+{s['overhead_us_per_dispatch']:.3f} us per dispatch), replay SD {s['replay_sd_pct']:.4f}%, "
              f"robust SD {s['robust_sd_pct']:.4f}%, {s['outliers']} replays more than 1% off "
              f"(adding {s['outlier_share_of_mean_pct']:+.4f}% to the mean), SD without them {s['sd_without_outliers_pct']:.4f}%",
              flush=True)
    json.dump(dict(results=res, env=sc.environment()), open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    L = ["# The noise of the measurement itself (stage 0)", "",
         "A spin kernel of fixed duration (the 100 MHz clock), timed like a benchmark: graphs of about 4 ms, an event after "
         f"every replay, {a.seconds:g} s per configuration. GPU: {sc.environment()['bdf']}.", ""]
    L += sc.md_table(["graph", "replays", "measured us per replay", "spin us", "overhead us per dispatch", "replay SD %",
                      "robust SD %", "replays > 1% off", "their effect on the mean %", "SD without them %",
                      "max |dev| %", "SD of 1 s means % (independent)"],
                     [[s["config"], s["replays"], f"{s['mean_us']:.2f}", f"{s['true_us']:.0f}", f"{s['overhead_us_per_dispatch']:.3f}",
                       f"{s['replay_sd_pct']:.4f}", f"{s['robust_sd_pct']:.4f}", s["outliers"], f"{s['outlier_share_of_mean_pct']:+.4f}",
                       f"{s['sd_without_outliers_pct']:.4f}", f"{s['max_pct']:.3f}",
                       next((f"{b['sd']:.5f} ({b['iid']:.5f})" for b in s["blocks"] if b["w"] == 1.0), "")] for s in res])
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    plot(a.out)


def plot(out):
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(20, 5))
    for i, f in enumerate(sorted(glob.glob(os.path.join(out, "spin_*.npz")))):
        span = np.load(f)["us"]
        name = os.path.basename(f)[5:-4].replace("x", " x ").replace("_q", " us, queued ")
        pct = 100 * (span / np.median(span) - 1)
        t = np.cumsum(span) / 1e6
        rob = 1.4826 * np.median(np.abs(pct))
        axs[0].plot(t, pct, ".", ms=1.5, alpha=0.5, color=f"C{i}", label=f"{name}: SD {pct.std():.3f}%")
        axs[1].plot(t, pct, ".", ms=1, alpha=0.3, color=f"C{i}", label=f"{name}: robust SD {rob:.4f}%")
        h, e = np.histogram(pct, bins=400)
        axs[2].semilogy((e[:-1] + e[1:]) / 2, np.maximum(h, 0.5), color=f"C{i}", label=name)
    axs[0].set(xlabel="time (s)", ylabel="replay vs median (%)", title="a spin kernel of fixed duration, timed like a benchmark")
    axs[1].set(xlabel="time (s)", ylabel="replay vs median (%)", ylim=(-0.06, 0.06), title="the same, y-axis 300x narrower")
    axs[2].set(xlabel="replay vs median (%)", ylabel="replays", title="distribution (log scale): the 10 s stalls at +16 to +19%")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "s0_floor.png"), dpi=95)

if __name__ == "__main__":
    main()
