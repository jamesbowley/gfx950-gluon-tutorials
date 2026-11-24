"""Is the ~10 us launch overhead of short kernels in a plain loop the Triton Python launcher?

Three launchers, the empty kernel and the 1 MiB read (4096 programs of 256 threads), a plain loop of
2000 launches after 200 warm-up launches, 3 processes each:
  triton  kernel[grid](...)  (what opening.py does)
  direct  the CompiledKernel's run() called directly with the stream looked up once: no argument
          binding, specialization or cache lookup per launch
  hip     a C++ loop of hipLaunchKernelGGL (launch_loop.cpp), no Python at all
Per run: host time per launch while enqueuing, time per kernel from one event pair around the loop,
and, from a separate run under rocprofv3 --kernel-trace, the median kernel duration and the median
gap between kernels.

    HIP_VISIBLE_DEVICES=4 python launcher_test.py --out results/launcher
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N = 2000
WARM = 200


def worker(launcher, kernel, path):
    import torch
    import opening
    from timing_common import kernels as K
    if kernel == "empty":
        x = torch.empty(1, device="cuda")
        fn, grid, args, kw = K.empty_kernel, (1,), (x,), dict(num_warps=4)
    else:
        x = torch.randn((1 << 20) // 4, device="cuda")
        out = torch.empty(opening.PROGRAMS, device="cuda")
        fn, grid = opening.read_nt_kernel, (opening.PROGRAMS,)
        args = (x, out, x.numel())
        kw = dict(BLOCK=opening.BLOCK, UNROLL=opening.UNROLL, NPROG=opening.PROGRAMS, num_warps=opening.WARPS)
    ck = fn[grid](*args, **kw)
    torch.cuda.synchronize()
    if launcher == "triton":
        launch = lambda: fn[grid](*args, **kw)
    else:
        from triton.runtime import driver
        dev = driver.active.get_current_device()
        stream = driver.active.get_current_stream(dev)
        ck._init_handles()
        consts = [kw[k] for k in ("BLOCK", "UNROLL", "NPROG") if k in kw]
        full = (*args, *consts)
        g0, g1, g2 = grid[0], 1, 1
        launch = lambda: ck.run(g0, g1, g2, stream, ck.function, ck.packed_metadata, None, None, None, *full)
    for _ in range(WARM):
        launch()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    a.record()
    for _ in range(N):
        launch()
    b.record()
    t1 = time.perf_counter()
    b.synchronize()
    t2 = time.perf_counter()
    json.dump(dict(launcher=launcher, kernel=kernel, n=N, enqueue_us=(t1 - t0) * 1e6 / N,
                   pair_us=a.elapsed_time(b) * 1e3 / N, host_us=(t2 - t0) * 1e6 / N), open(path, "w"))


def hip_binary(out):
    exe = os.path.join(out, "launch_loop")
    if not os.path.exists(exe):
        sdk = glob.glob(os.path.join(sys.prefix, "lib/python3*/site-packages/_rocm_sdk_devel"))
        hipcc = os.path.join(sdk[0], "bin/hipcc") if sdk else "hipcc"
        rpath = [f"-Wl,-rpath,{os.path.join(sdk[0], 'lib')}"] if sdk else []
        subprocess.run([hipcc, "-O2", "--offload-arch=gfx950", os.path.join(HERE, "launch_loop.cpp"), "-o", exe,
                        *rpath], check=True)
    return exe


def run_one(launcher, kernel, out, tag, traced):
    js = os.path.join(out, tag + ".json")
    if launcher == "hip":
        cmd = [hip_binary(out), kernel, str(N)]
    else:
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", launcher, kernel, js]
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    if traced:
        cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", out, "-o", tag, "--"] + cmd
    p = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, check=True)
    if launcher == "hip":
        m = json.loads([l for l in p.stdout.splitlines() if l.startswith("{")][-1])
    else:
        m = json.load(open(js))
        os.remove(js)
    if traced:
        path = glob.glob(os.path.join(out, "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
        name = "empty" if kernel == "empty" else "read"
        recs = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"])) for r in csv.DictReader(open(path))
                      if name in r["Kernel_Name"])[-N:]
        dur = [(e - s) / 1e3 for s, e in recs]
        gaps = [(recs[i + 1][0] - recs[i][1]) / 1e3 for i in range(len(recs) - 1)]
        m.update(trace_median_us=float(np.median(dur)), gap_median_us=float(np.median(gaps)),
                 period_median_us=float(np.median([(recs[i + 1][0] - recs[i][0]) / 1e3 for i in range(len(recs) - 1)])))
        for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
            os.remove(f)
    return m


def plot(out):
    """launch_latency.png: host time per launch in a plain loop, per launcher, without and with
    rocprofv3, against the kernel's back-to-back time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = json.load(open(os.path.join(out, "rows.json")))
    names = dict(triton="Triton kernel[grid](...)", direct="compiled kernel run()", hip="C++ hipLaunchKernelGGL")
    kernels = dict(empty="empty kernel", read="1 MiB read")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, (kernel, klabel) in zip(axs, kernels.items()):
        for i, launcher in enumerate(names):
            for traced, colour, dy in ((False, "tab:blue", -0.18), (True, "tab:red", 0.18)):
                v = np.mean([r["enqueue_us"] for r in rows if r["launcher"] == launcher and r["kernel"] == kernel
                             and r["traced"] == traced])
                ax.barh(i + dy, v, 0.34, color=colour, alpha=0.85,
                        label=("under rocprofv3" if traced else "no profiler") if i == 0 else None)
                ax.text(v + 0.2, i + dy, f"{v:.1f}", va="center", fontsize=8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names.values() if kernel == "empty" else [], fontsize=9)
        ax.invert_yaxis()
        ax.set_title(klabel, fontsize=10)
        ax.set_xlabel("host time per launch (us)")
        ax.grid(alpha=0.3, axis="x")
    axs[0].legend(fontsize=8, loc="lower right", frameon=False)
    fig.suptitle("Launch cost on the host, plain loop of 2000 launches (mean of 3 processes)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "launch_latency.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/launcher")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--worker", nargs=3)
    ap.add_argument("--plot", action="store_true", help="only draw launch_latency.png from rows.json")
    a = ap.parse_args()
    if a.worker:
        return worker(*a.worker)
    if a.plot:
        return plot(os.path.abspath(a.out))
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    rows = []
    for rep in range(a.reps):
        for launcher in ("triton", "direct", "hip"):
            for kernel in ("empty", "read"):
                for traced in (False, True):
                    time.sleep(1.0)
                    m = run_one(launcher, kernel, out, f"{launcher}_{kernel}_{rep}_{int(traced)}", traced)
                    m.update(rep=rep, traced=traced)
                    rows.append(m)
                    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}), flush=True)
    json.dump(rows, open(os.path.join(out, "rows.json"), "w"), indent=1)
    L = ["Plain loop of 2000 launches, mean of 3 processes. Untraced: host time per launch while enqueuing, time "
         "per kernel from one event pair. Traced (rocprofv3 --kernel-trace): median kernel duration, median gap "
         "between kernels, median start-to-start period.", "",
         "| launcher | kernel | enqueue per launch (us) | one pair per kernel (us) | trace kernel (us) | gap (us) | "
         "start-to-start (us) |", "|---|---|---|---|---|---|---|"]
    for launcher in ("triton", "direct", "hip"):
        for kernel in ("empty", "read"):
            u = [r for r in rows if r["launcher"] == launcher and r["kernel"] == kernel and not r["traced"]]
            t = [r for r in rows if r["launcher"] == launcher and r["kernel"] == kernel and r["traced"]]
            mean = lambda rs, f: float(np.mean([r[f] for r in rs]))
            L.append(f"| {launcher} | {'empty' if kernel == 'empty' else 'read 1 MiB'} | {mean(u, 'enqueue_us'):.2f} | "
                     f"{mean(u, 'pair_us'):.2f} | {mean(t, 'trace_median_us'):.2f} | {mean(t, 'gap_median_us'):.2f} | "
                     f"{mean(t, 'period_median_us'):.2f} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
