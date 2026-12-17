"""Blog sweep, mistake 5: percent of peak at the boost clock against the clock the kernel actually ran at (CPU only).

From the recorded 300 s cold runs in mre/results/stop/long (MI355X, GPU f5; r3 of some kernels on e5), over each
run's last 60 s: time per dispatch, and from the firmware sampler the mean and slowest XCD clocks, FCLK, UCLK and
HBM traffic. Peaks:
  compute   PEAK_FLOP_PER_CLK x the clock: 256 CUs x 4,096 dense FP16 FLOP per clock (2,517 TFLOPS at the
            2,400 MHz boost clock, the published FP16 dense peak)
  memory    PEAK_HBM_TBS, the published HBM3E bandwidth; it does not move with the GFX clock
A kernel's percent of peak is quoted three ways: against the peak at the boost clock, at its mean XCD clock and
at its slowest XCD's clock.

    python3 roofline_clock.py          # seconds -> results/roofline_clock/summary.md, roofline_clock.png
"""

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mre"))
import stop_common as sc  # noqa: E402

OUT = os.path.join(HERE, "results", "roofline_clock")
SRC = os.path.join(sc.RESULTS, "long")
BOOST_MHZ = 2400.0
PEAK_FLOP_PER_CLK = 256 * 4096
PEAK_HBM_TBS = 8.0
LATE_S = 60.0
ORDER = ["gemm_pb", "gemm_short_pb", "gemm_lp", "gemm_short", "skinny64", "skinny64_nt", "read64", "read1g",
         "gemm_pb_bf16"]


def work(kernel):
    s = sc.KERNELS[kernel]
    if s["kind"] == "gemm":
        M, N, K = s["M"], s["N"], s["K"]
        return 2.0 * M * N * K, 2.0 * (M * K + N * K + M * N)
    return 0.0, float(s["nbytes"])


def raw_mean(p, name, sel):
    if "raw_" + name in p:
        return float(np.mean(p["raw_" + name][sel])) / 1024.0
    if "const_" + name in p:
        return float(np.asarray(p["const_" + name]).mean()) / 1024.0
    return float("nan")


def run_row(tag):
    m, r = sc.load_replays(SRC, tag)
    p = sc.load_pm(os.path.join(SRC, tag + "_pm.npz"))
    T = sc.duration(r)
    t0 = r["start_s"][0]
    us = sc.mean_between(r, T - LATE_S, T)
    a, b = t0 + T - LATE_S, t0 + T
    pm = sc.pm_between(p, a, b)
    sel = (p["t_s"] >= a) & (p["t_s"] <= b)
    flop, nbytes = work(m["kernel"])
    clk, slow = pm["clk_mhz"], pm["clk_slowest_mhz"]
    row = dict(tag=tag, kernel=m["kernel"], gpu=m["bdf"], us=us, clk_mhz=clk, clk_slowest_mhz=slow,
               fclk_mhz=raw_mean(p, "FclkFrequency", sel), uclk_mhz=raw_mean(p, "UclkFrequency", sel),
               socket_w=pm["socket_w"], ppt=pm["ppt"], dram_gbps=pm["dram_gbps"], tbs=nbytes / us / 1e6)
    if flop:
        tf = flop / us / 1e6
        peak = lambda mhz: PEAK_FLOP_PER_CLK * mhz * 1e6 / 1e12
        row.update(tflops=tf, peak_boost_tf=peak(BOOST_MHZ), pct_boost=100 * tf / peak(BOOST_MHZ),
                   pct_mean_clk=100 * tf / peak(clk), pct_slowest_clk=100 * tf / peak(slow))
    row["pct_hbm"] = 100 * row["tbs"] / PEAK_HBM_TBS
    return row


def main():
    global SRC, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC, help="run directory, under mre/results/stop or absolute")
    ap.add_argument("--pattern", default="*_r[0-9].json", help="the runs in --src, e.g. '*_cold_r[0-9].json'")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    SRC, OUT = os.path.join(sc.RESULTS, a.src), a.out
    os.makedirs(OUT, exist_ok=True)
    tags = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(SRC, a.pattern)))
    rows = [run_row(t) for t in tags]
    by = {}
    for r in rows:
        by.setdefault(r["kernel"], []).append(r)
    agg = {}
    for k in ORDER:
        rs = by.get(k, [])
        if not rs:
            continue
        agg[k] = {f: float(np.mean([r[f] for r in rs])) for f in rs[0] if isinstance(rs[0][f], float)}
        agg[k]["runs"] = len(rs)
        agg[k]["gpus"] = sorted({r["gpu"] for r in rs})
    L = ["# Percent of peak at the boost clock against the clock the kernel ran at (MI355X)", "",
         f"Recorded cold runs (`mre/results/stop/{os.path.relpath(SRC, sc.RESULTS)}`), the last {LATE_S:g} s of each, means "
         f"over the runs of each kernel. Compute peak: {PEAK_FLOP_PER_CLK:,} dense FP16 or BF16 FLOP per clock (the same "
         f"published peak for both), {PEAK_FLOP_PER_CLK * BOOST_MHZ / 1e6:,.0f} "
         f"TFLOPS at {BOOST_MHZ:.0f} MHz. Memory peak: {PEAK_HBM_TBS:g} TB/s (bytes the kernel must move, against "
         "the published HBM bandwidth). 'boost / ran at': the ratio by which the boost-clock percentage understates the "
         "kernel's efficiency at its own clock. FCLK and UCLK are NaN where the runs predate keeping the raw firmware "
         "fields (before 29 Nov); every blog-sweep run records them (1,500 and 2,000 MHz throughout so far).", ""]
    L += sc.md_table(["kernel", "runs", "us", "TFLOPS", "% of peak at 2,400 MHz", "% of peak at its mean clock",
                      "% at its slowest XCD's clock", "mean / slowest XCD MHz", "boost / ran at", "FCLK / UCLK MHz",
                      "TB/s (bytes / time)", "% of HBM peak", "HBM GB/s (firmware)", "socket W", "PPT"],
                     [[k, a["runs"], f"{a['us']:.3f}", sc.fmt(a.get("tflops"), ".0f"), sc.fmt(a.get("pct_boost"), ".1f"),
                       sc.fmt(a.get("pct_mean_clk"), ".1f"), sc.fmt(a.get("pct_slowest_clk"), ".1f"),
                       f"{a['clk_mhz']:.0f} / {a['clk_slowest_mhz']:.0f}", f"{BOOST_MHZ / a['clk_mhz']:.3f}",
                       f"{a['fclk_mhz']:.0f} / {a['uclk_mhz']:.0f}", f"{a['tbs']:.2f}", f"{a['pct_hbm']:.1f}",
                       f"{a['dram_gbps']:.0f}", f"{a['socket_w']:.0f}", f"{a['ppt']:.2f}"] for k, a in agg.items()])
    L += ["", "Per run:", ""]
    L += sc.md_table(["run", "GPU", "us", "mean / slowest XCD MHz", "% of peak at 2,400 / mean / slowest", "TB/s"],
                     [[r["tag"], r["gpu"], f"{r['us']:.3f}", f"{r['clk_mhz']:.0f} / {r['clk_slowest_mhz']:.0f}",
                       (f"{r['pct_boost']:.1f} / {r['pct_mean_clk']:.1f} / {r['pct_slowest_clk']:.1f}" if "tflops" in r else ""),
                       f"{r['tbs']:.2f}"] for r in rows])
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(kernels=agg, runs=rows, boost_mhz=BOOST_MHZ, peak_flop_per_clk=PEAK_FLOP_PER_CLK,
                   peak_hbm_tbs=PEAK_HBM_TBS), open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    plot(agg)
    print("\n".join(L[:len(agg) + 6]))


def plot(agg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gk = [k for k in agg if "pct_boost" in agg[k]]
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.8))
    y = np.arange(len(gk))
    axs[0].barh(y - 0.27, [agg[k]["pct_boost"] for k in gk], 0.27, label="peak at the 2,400 MHz boost clock")
    axs[0].barh(y, [agg[k]["pct_mean_clk"] for k in gk], 0.27, label="peak at its mean XCD clock")
    axs[0].barh(y + 0.27, [agg[k]["pct_slowest_clk"] for k in gk], 0.27, label="peak at its slowest XCD's clock")
    axs[0].set_yticks(y, [f"{k}\n{agg[k]['clk_mhz']:.0f} MHz, PPT {agg[k]['ppt']:.2f}" for k in gk])
    axs[0].invert_yaxis()
    axs[0].set(xlabel="% of FP16 dense peak", title="the same kernel, three percentages of peak")
    axs[0].legend(fontsize=8)
    ks = list(agg)
    y = np.arange(len(ks))
    axs[1].barh(y, [agg[k]["pct_hbm"] for k in ks], color="C2")
    axs[1].set_yticks(y, [f"{k} ({agg[k]['clk_mhz']:.0f} MHz)" for k in ks])
    axs[1].invert_yaxis()
    axs[1].set(xlabel=f"% of {PEAK_HBM_TBS:g} TB/s (bytes the kernel must move / time)", title="memory: the roof does not move with the GFX clock")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "roofline_clock.png"), dpi=95)


if __name__ == "__main__":
    main()
