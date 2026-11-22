"""Stage 1 gates: is each kernel under the power cap, memory-bound, and cold when rotated?

For each kernel and size: rotate input sets over at least 1 GiB, capture a HIP graph of d
dispatches cycling through the sets, replay it back to back for --warmup + --seconds, and
sample the firmware metrics table at 1 ms (timing_common.pm_sampler). Over the measured
window (busy windows only) report:
  socket power, PPT residency (power limiter active), mean and slowest-XCD clock,
  DRAM bandwidth from the table vs bytes/time of the kernel (the cold check),
  time per dispatch from events around each replay.

Gate: power clearly below the limit, PPT ~0, clock near 2.4 GHz -> not power-bound.
"""

import argparse
import json
import os
import time

import torch

from timing_common import kernels, pm_sampler as pm


def run_point(kernel, size, d, warmup, seconds, out_dir, bdf):
    launchers, info, n_sets = kernels.make_rotating(kernel, size)
    d = -(-max(d, n_sets) // n_sets) * n_sets  # every set used once per replay
    for l in launchers:
        l()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g):
            for i in range(d):
                launchers[i % n_sets]()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    npz = os.path.join(out_dir, f"pm_{kernel}_{size:g}.npz")
    time.sleep(1.0)
    with pm.PmSampler(bdf, npz):
        t_start = time.monotonic_ns()
        t_meas = t_start + int(warmup * 1e9)
        t_end = t_meas + int(seconds * 1e9)
        while time.monotonic_ns() < t_end:
            st.record()
            g.replay()
            en.record()
            en.synchronize()
            if time.monotonic_ns() >= t_meas:
                times.append(st.elapsed_time(en) * 1e3 / d)
    w = pm.windows(pm.load(npz))
    summ = pm.summarize(w, t_meas, t_end)
    times.sort()
    us = times[len(times) // 2]
    r = dict(kernel=kernel, size=size, sets=n_sets, d=d, grid=info.get("grid"),
             us_per_dispatch=round(us, 3), kernel_gbps=round(info["bytes"] / us / 1e3, 1),
             tflops=round(info["flops"] / us / 1e6, 1) if info["flops"] else 0,
             **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items()})
    if "dram_gbps" in summ and r["kernel_gbps"]:
        r["dram_over_kernel"] = round(summ["dram_gbps"] / r["kernel_gbps"], 3)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default="read:1,read:16,read:256,read:1024,read:4096,"
                    "skinny:256,skinny:1024,skinny:4096,skinny:16384,square:512,square:2048,square:8192")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--warmup", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--out", default="results/s1_gates")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    bdf = pm.bdf_of_current_device()
    rows = []
    for p in args.points.split(","):
        k, s = p.split(":")
        r = run_point(k, float(s), args.d, args.warmup, args.seconds, args.out, bdf)
        rows.append(r)
        print(json.dumps(r), flush=True)
    with open(os.path.join(args.out, "gates.json"), "w") as f:
        json.dump(dict(bdf=bdf, args=vars(args), rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
