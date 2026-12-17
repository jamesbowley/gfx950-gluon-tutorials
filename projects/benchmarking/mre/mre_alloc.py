"""MRE: each separately allocated set of a rotating buffer runs at its own speed.

One GEMM (AITER gfx950 a16w16, 128x128 tile, M = N = 4096, K = 7168: A + B + C = 144 MiB per set),
16 sets, each tensor its own torch allocation (as bench.py), cycled in order. The footprint is 2.3 GiB,
so the ring is cold (HBM / D is printed to show it). The ring is timed twice (two graphs, one after the
other) under rocprofv3 --kernel-trace; each pass gives the median time of every set over 64 laps.

If the speed belongs to the allocation, the two passes agree set by set (correlation near 1) and the
spread between sets is larger than the pass-to-pass difference. A new process (run it again) gets new
allocations and a different order of fast and slow sets. The last column is how far the mean of N
randomly chosen sets is from the mean of all 16 (95th percentile): what a ring of N sets can be off by.

    HIP_VISIBLE_DEVICES=5 python mre_alloc.py           # about 1 min -> results/mi355x/mre/alloc/
    HIP_VISIBLE_DEVICES=5 python mre_alloc.py --dtype bfloat16 --tag p1 --out OUT    # a second process, BF16
"""

import argparse
import json
import os

import numpy as np

from timing_common import rotating

SETS, M, N, K, TILE = 16, 4096, 4096, 7168, (128, 128)


def worker(rows_path, dtype):
    import torch
    from timing_common import kernels
    from timing_common import pm_sampler as pm
    fs, info = [], None
    for _ in range(SETS):
        launch, check, info = kernels.make_skinny(K, M=M, N=N, tile=TILE, dtype=getattr(torch, dtype))
        fs.append(launch)
    check()
    bdf = pm.bdf_of_current_device()
    for p in range(2):
        m = rotating.measure(fs, info["bytes"], f"/tmp/mre_alloc_pm{p}.npz", bdf, warmup=0.5, seconds=1.0)
        rotating.emit(dict(pass_=p, d_mib=info["bytes"] / 2**20, **m), rows_path)
        print(f"pass {p}: {m['us']:.2f} us per dispatch, HBM/D {m.get('hbm_over_d', float('nan')):.3f}", flush=True)
    del fs
    torch.cuda.empty_cache()


def report(rows_path, out, tag, dtype):
    rows = [json.loads(l) for l in open(rows_path)][-2:]
    a, b = (np.array(r["trace_pos_us"]) for r in rows)
    mu = (a + b) / 2
    m = mu.mean()
    r = float(np.corrcoef(a, b)[0, 1])
    rng = np.random.default_rng(0)
    err = {n: float(np.percentile(np.abs([rng.choice(mu, n, replace=False).mean() / m - 1 for _ in range(5000)]), 95))
           for n in (1, 2, 4, 8)}
    print(f"\nAITER 128x128 GEMM {M}x{N}x{K}, {dtype}, {SETS} separately allocated sets, "
          f"HBM/D {rows[0].get('hbm_over_d', float('nan')):.3f} (1 = cold)")
    print("set   pass 1 us   pass 2 us   vs ring mean")
    for i in np.argsort(mu):
        print(f"{i:3d}   {a[i]:9.2f}   {b[i]:9.2f}   {100 * (mu[i] / m - 1):+6.2f}%")
    print(f"\nspread between sets (slowest - fastest): {100 * (mu.max() - mu.min()) / m:.2f}%   "
          f"sd between sets: {100 * mu.std() / m:.2f}%")
    print(f"pass-to-pass difference per set (sd): {100 * (a - b).std() / m / np.sqrt(2):.2f}%   "
          f"correlation of the two passes: {r:+.2f}")
    print("ring of N sets, 95th-percentile error of its mean: "
          + "  ".join(f"N={n}: {100 * v:.2f}%" for n, v in err.items()))
    stalls = sum(x.get("trace_stalls", 0) for x in rows)
    if stalls:
        print(f"WARNING: {stalls} traced dispatch(es) more than 300 us long (L2 emptied by a process attaching)")
    json.dump(dict(dtype=dtype, pass1=a.tolist(), pass2=b.tolist(), corr=r, ring_err=err, rows=rows),
              open(os.path.join(out, f"alloc_{tag}.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mi355x/mre/alloc")
    ap.add_argument("--tag", default="p0")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"], help="A, B and C")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows_path = os.path.join(a.out, f"rows_{a.tag}.jsonl")
    if rotating.launch_traced(rows_path, os.path.join(a.out, "traces"), f"alloc_{a.tag}"):
        report(rows_path, a.out, a.tag, a.dtype)
        return
    worker(rows_path, a.dtype)


if __name__ == "__main__":
    main()
