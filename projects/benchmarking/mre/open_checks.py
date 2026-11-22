"""Separate-run checks for the opening kernel (opening.py's 1 GiB streaming read):
is it cold (read from HBM) and not power-bound?

Run 1 (power and HBM): the plain loop (no events, no profiler) with the 1 ms firmware sampler.
  Over the busy windows: socket power vs the limit, PPT residency (power limiter active), GFX
  clock (mean and slowest XCD), and HBM bandwidth from the table vs bytes / time.
Runs 2-3 (L2 counters): opening.py's worker under rocprofv3 --pmc, two counter groups. Per
  dispatch: L2 hit rate and the bytes L2 requested from memory (TCC_EA0_RDREQ_32B/64B/128B),
  against the kernel's bytes. --pmc spaces the dispatches out, so only the counts are used.

    python open_checks.py --out results/opening/checks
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
import torch

import opening

HERE = os.path.dirname(os.path.abspath(__file__))
PMC_GROUPS = [
    "TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum TCC_EA0_WRREQ_sum",
    "TCC_EA0_RDREQ_32B_sum TCC_EA0_RDREQ_64B_sum TCC_EA0_RDREQ_128B_sum TCC_EA0_RDREQ_DRAM_sum",
]


def power_run(n, out):
    from timing_common import pm_sampler as pm
    x = torch.randn(opening.NBYTES // 4, device="cuda")
    o = torch.empty(opening.PROGRAMS, device="cuda")
    launch = lambda: opening.read_nt_kernel[(opening.PROGRAMS,)](
        x, o, x.numel(), BLOCK=opening.BLOCK, UNROLL=opening.UNROLL, NPROG=opening.PROGRAMS,
        num_warps=opening.WARPS)
    launch()
    torch.cuda.synchronize()
    bdf = pm.bdf_of_current_device()
    npz = os.path.join(out, "pm_loop.npz")
    time.sleep(1.0)
    with pm.PmSampler(bdf, npz):
        t0 = time.monotonic_ns()
        for _ in range(n):
            launch()
        torch.cuda.synchronize()
        t1 = time.monotonic_ns()
    w = pm.windows(pm.load(npz))
    s = pm.summarize(w, t0 + 20_000_000, t1)  # skip the first 20 ms of the load
    gbps = opening.NBYTES * n / ((t1 - t0) * 1e-9) / 1e9
    s.update(bdf=bdf, loop_ms=(t1 - t0) / 1e6, kernel_gbps_wall=gbps,
             power_limit_w=float(np.median(w["power_limit_w"])),
             dram_over_kernel=s.get("dram_gbps", np.nan) / gbps)
    return s


def pmc_runs(n, out):
    res = {}
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    for gi, group in enumerate(PMC_GROUPS):
        tag = f"pmc{gi}"
        cmd = ["rocprofv3", "--pmc", *group.split(), "--output-format", "csv", "-d", out, "-o", tag, "--",
               sys.executable, os.path.join(HERE, "opening.py"), "--n", str(n), "--worker", "none",
               os.path.join(out, tag + "_loop.json")]
        p = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
        if p.returncode:
            print(p.stderr[-3000:])
            raise SystemExit(tag + " failed")
        path = glob.glob(os.path.join(out, "**", f"{tag}_counter_collection.csv"), recursive=True)[0]
        per = {}
        for r in csv.DictReader(open(path)):
            if r["Kernel_Name"] == "read_nt_kernel":
                per.setdefault(r["Counter_Name"], {})[int(r["Dispatch_Id"])] = float(r["Counter_Value"])
        for name, vals in per.items():
            res[name] = float(np.median([vals[k] for k in sorted(vals)][-n:]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--pmc-n", type=int, default=50)
    ap.add_argument("--out", default="results/opening/checks")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    power = power_run(a.n, a.out)
    c = pmc_runs(a.pmc_n, a.out)
    hit, miss = c.get("TCC_HIT_sum", np.nan), c.get("TCC_MISS_sum", np.nan)
    ea_bytes = 32 * c.get("TCC_EA0_RDREQ_32B_sum", 0) + 64 * c.get("TCC_EA0_RDREQ_64B_sum", 0) \
        + 128 * c.get("TCC_EA0_RDREQ_128B_sum", 0)
    summary = dict(kernel_bytes=opening.NBYTES, power=power, counters=c, l2_hit_rate=hit / (hit + miss),
                   l2_read_bytes_from_memory=ea_bytes,
                   l2_read_bytes_over_kernel_bytes=ea_bytes / opening.NBYTES)
    json.dump(summary, open(os.path.join(a.out, "checks.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
