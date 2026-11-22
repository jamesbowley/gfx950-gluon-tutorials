"""Host calls and GPU kernels on one time axis, from rocprofv3 --sys-trace CSVs.

The HIP API trace and the kernel trace share one clock, and each kernel dispatch carries the
Correlation_Id of the hipModuleLaunchKernel call that issued it. For a few steady-state
iterations this draws:
  host lane  hipModuleLaunchKernel (blue), hipEventRecordWithFlags (orange), other HIP (grey)
  GPU lane   the kernels (green); between kernels, the time the GPU spent on anything but a
             traced kernel (hatched: event packets and dispatch processing)
  arrows     from each launch call to its kernel, when both are in the window
and, for every run, the delay from the end of each launch call to the start of its kernel.

    python e1_trace_gantt.py results/e1/pftrace
"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

KERNEL = "read_kernel"
RUNS = [  # (file prefix, title)
    ("read1_noevents_unblocked", "1 MiB read, no events, unblocked"),
    ("read1_events_unblocked", "1 MiB read, event pair per iteration, unblocked"),
    ("read1_noevents_blocked", "1 MiB read, no events, blocked"),
    ("read1_events_blocked", "1 MiB read, event pair per iteration, blocked"),
    ("read1_hipevents_no_system_fence_blocked", "1 MiB read, events without system fence, blocked"),
    ("read1024_noevents_unblocked", "1 GiB read, no events, unblocked"),
    ("read1024_events_unblocked", "1 GiB read, event pair per iteration, unblocked"),
]


def load(d, prefix):
    k = sorted((r for r in csv.DictReader(open(os.path.join(d, f"{prefix}_kernel_trace.csv")))
                if r["Kernel_Name"] == KERNEL), key=lambda r: int(r["Start_Timestamp"]))[-200:]
    corr = {r["Correlation_Id"] for r in k}
    hip = [r for r in csv.DictReader(open(os.path.join(d, f"{prefix}_hip_api_trace.csv")))]
    t_lo = min(int(r["Start_Timestamp"]) for r in hip if r["Correlation_Id"] in corr) - 100_000
    hip = [(int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Function"], r["Correlation_Id"])
           for r in hip if int(r["Start_Timestamp"]) >= t_lo]
    launch = {c: (s, e) for s, e, f, c in hip if f == "hipModuleLaunchKernel" and c in corr}
    kern = [(int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Correlation_Id"]) for r in k]
    return kern, hip, launch


def gantt(ax, kern, hip, launch, first=100, count=6, title=""):
    w0 = kern[first][0]
    w1 = kern[first + count - 1][1]
    pad = 0.15 * (w1 - w0)
    w0, w1 = w0 - pad, w1 + pad
    us = lambda t: (t - w0) / 1e3
    colours = {"hipModuleLaunchKernel": "tab:blue", "hipEventRecordWithFlags": "tab:orange"}
    for s, e, f, c in hip:
        if e < w0 or s > w1 or f in ("hipGetDevice", "hipPointerGetAttribute", "hipStreamIsCapturing"):
            continue
        if f in ("hipDeviceSynchronize", "hipStreamSynchronize"):
            ax.add_patch(Rectangle((us(max(s, w0)), 1.9), (min(e, w1) - max(s, w0)) / 1e3, 0.2,
                                   color="tab:purple", alpha=0.6))
            continue
        ax.add_patch(Rectangle((us(s), 1.6), (e - s) / 1e3, 0.8, color=colours.get(f, "0.6"), alpha=0.9))
    prev_end = None
    for s, e, c in kern:
        if e < w0 or s > w1:
            prev_end = e
            continue
        if prev_end is not None and s > prev_end:
            g0 = max(prev_end, w0)
            ax.add_patch(Rectangle((us(g0), 0.1), (s - g0) / 1e3, 0.8, fill=False,
                                   hatch="///", edgecolor="0.5", lw=0.5))
            if prev_end >= w0:
                ax.text(us((prev_end + s) / 2), 0.5, f"{(s - prev_end) / 1e3:.1f}", ha="center",
                        va="center", fontsize=6.5, bbox=dict(fc="white", ec="none", pad=0.5))
        ax.add_patch(Rectangle((us(s), 0.1), (e - s) / 1e3, 0.8, color="tab:green"))
        if c in launch and w0 <= launch[c][1] <= w1:
            ax.annotate("", xy=(us(s), 0.95), xytext=(us(launch[c][1]), 1.55),
                        arrowprops=dict(arrowstyle="->", color="k", lw=0.7))
        prev_end = e
    ahead = [kern[i][0] - launch[kern[i][2]][1] for i in range(first, first + count) if kern[i][2] in launch]
    ax.set_xlim(0, (w1 - w0) / 1e3)
    ax.set_ylim(0, 2.5)
    ax.set_yticks([0.5, 2.0])
    ax.set_yticklabels(["GPU", "host"])
    ax.set_title(f"{title}   (launch call end -> kernel start: median {np.median(ahead) / 1e3:.1f} us)",
                 fontsize=9)
    ax.grid(alpha=0.3, axis="x")


def main():
    d = sys.argv[1]
    data = {p: load(d, p) for p, _ in RUNS if os.path.exists(os.path.join(d, f"{p}_kernel_trace.csv"))}
    for name, sel in (("gantt_read1.png", [r for r in RUNS if r[0].startswith("read1_")]),
                      ("gantt_read1024.png", [r for r in RUNS if r[0].startswith("read1024")])):
        sel = [r for r in sel if r[0] in data]
        fig, axes = plt.subplots(len(sel), 1, figsize=(14, 1.9 * len(sel) + 0.8), squeeze=False)
        for ax, (p, t) in zip(axes[:, 0], sel):
            gantt(ax, *data[p], count=6 if "1024" not in p else 4, title=t)
        axes[-1, 0].set_xlabel("us (window around iterations 100 onwards)")
        handles = [Rectangle((0, 0), 1, 1, color="tab:blue"), Rectangle((0, 0), 1, 1, color="tab:orange"),
                   Rectangle((0, 0), 1, 1, color="0.6"), Rectangle((0, 0), 1, 1, color="tab:purple", alpha=0.6),
                   Rectangle((0, 0), 1, 1, color="tab:green"),
                   Rectangle((0, 0), 1, 1, fill=False, hatch="///", edgecolor="0.5")]
        fig.legend(handles, ["hipModuleLaunchKernel", "hipEventRecordWithFlags", "other HIP call",
                             "hipDeviceSynchronize (host waiting)", "kernel on the GPU",
                             "GPU not running a traced kernel (us)"],
                   loc="upper center", ncol=6, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(os.path.join(d, name), dpi=110)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    for p, t in RUNS:
        if p not in data:
            continue
        kern, _, launch = data[p]
        lat = [(s - launch[c][1]) / 1e3 for s, _, c in kern if c in launch]
        ax.plot(lat, ".-", ms=2, lw=0.8, label=t)
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("end of launch call -> kernel start (us)")
    ax.set_title("How long each kernel waited between its launch call returning and starting on the GPU")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "launch_to_start.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
