"""Is the 1 GiB read power-bound? Bandwidth against power for reads that draw different power.

Each point loops a 1 GiB read for about 1 s (plain loop, no profiler) after 1 s idle, with the 1 ms
firmware sampler. The points vary programs per CU (1 to 16) for timing_common.kernels.make_read,
plus opening.py's read_nt_kernel. If the read is power-bound, the points below the power limit
(PPT residency near 0) should not be slower per byte than the points at the limit.

    HIP_VISIBLE_DEVICES=6 python bw_power.py --out results/mi350x/bw_power
"""

import argparse
import json
import os
import time

import numpy as np
import torch

import opening
from timing_common import kernels, pm_sampler as pm

NBYTES = 2**30


def variants():
    block = 4096
    n_elem = NBYTES // 4
    x = torch.randn(n_elem, device="cuda")
    o = torch.empty(4096, device="cuda")
    for nprog in (32, 64, 96, 128, 160, 192):
        yield f"read {nprog} programs", (lambda nprog=nprog: kernels.read_kernel[(nprog,)](
            x, o, n_elem, BLOCK=block, NPROG=nprog, num_warps=4)), NBYTES
    for ppc in (1, 2, 4, 8, 16):
        launch, _, info = kernels.make_read(NBYTES, programs_per_cu=ppc)
        yield f"read ppc{ppc}", launch, info["bytes"]
    x = torch.randn(NBYTES // 4, device="cuda")
    o = torch.empty(opening.PROGRAMS, device="cuda")
    yield "opening read_nt", (lambda: opening.read_nt_kernel[(opening.PROGRAMS,)](
        x, o, x.numel(), BLOCK=opening.BLOCK, UNROLL=opening.UNROLL, NPROG=opening.PROGRAMS,
        num_warps=opening.WARPS)), NBYTES


def run(name, launch, nbytes, out, seconds):
    launch()
    torch.cuda.synchronize()
    t = time.monotonic_ns()
    launch()
    torch.cuda.synchronize()
    n = max(10, int(seconds / ((time.monotonic_ns() - t) * 1e-9)))
    bdf = pm.bdf_of_current_device()
    npz = os.path.join(out, "pm.npz")
    time.sleep(1.0)
    with pm.PmSampler(bdf, npz):
        t0 = time.monotonic_ns()
        for _ in range(n):
            launch()
        torch.cuda.synchronize()
        t1 = time.monotonic_ns()
    w = pm.windows(pm.load(npz))
    os.remove(npz)
    s = pm.summarize(w, t0 + 100_000_000, t1)
    s.update(name=name, n=n, us=(t1 - t0) / n / 1e3, kernel_tbps=nbytes * n / ((t1 - t0) * 1e-9) / 1e12)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/bw_power")
    ap.add_argument("--seconds", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name, launch, nbytes in variants():
        s = run(name, launch, nbytes, a.out, a.seconds)
        rows.append(s)
        print(f"{name}: {s['kernel_tbps']:.2f} TB/s, {s['socket_w']:.0f} W (XCD {s['xcd_w']:.0f}, AID {s['aid_w']:.0f}, "
              f"HBM {s['hbm_w']:.0f}), PPT {s['ppt_frac']:.2f}, clock {s['clk_mean_mhz']:.0f}, "
              f"fclk {s['fclk_mhz']:.0f}, uclk {s['uclk_mhz']:.0f}", flush=True)
    json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
