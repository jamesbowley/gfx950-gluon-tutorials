"""Rotating-buffer sweep on the two GEMMs: for each shape, N whole sets of (A, B, C) cycled in
order, N from --sets, with the cache hints of the global loads and stores as parameters.

D = (M*K + N*K + M*N) * 2 bytes (every tensor is rotated). The kernel's own order inside a
dispatch is whatever its workgroup schedule gives; there is no reversed variant.

    HIP_VISIBLE_DEVICES=4 python rot_gemm.py --kernel skinny --k 256,512,1024 --out results/rotating/skinny
    python rot_gemm.py --kernel square --k 8192 --hints none/none,.cg/.cs   # load/store pairs
    python rot_gemm.py --kernel skinny --m 16 --n 131072 --k 512             # other shapes
"""

import argparse
import json
import os
import random
import tempfile

import torch

from timing_common import kernels, rotating
from timing_common import pm_sampler as pm

SETS = "1,2,3,4,5,6,8"


def make_sets(kernel, M, N, K, tile, hints, n):
    if kernel == "skinny":
        mk = lambda: kernels.make_skinny(K, M=M, N=N, tile=tile, hints=hints)
    else:
        mk = lambda: kernels.make_square(K, M=M, N=N, hints=hints)
    launch, check, info = mk()
    check()
    return [launch] + [mk()[0] for _ in range(n - 1)], info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="skinny", choices=["skinny", "square"])
    ap.add_argument("--k", default="1024")
    ap.add_argument("--m", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--tile", default=None, help="BMxBN for skinny (default 64x256, 256x256 for M >= 256)")
    ap.add_argument("--sets", default=SETS)
    ap.add_argument("--hints", default="none/none", help="comma list of load/store pairs")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=float, default=None)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--out", default="results/rotating/gemm")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    M = a.m or (64 if a.kernel == "skinny" else 4096)
    N = a.n or (65536 if a.kernel == "skinny" else 4096)
    if a.tile:
        tile = tuple(int(v) for v in a.tile.split("x"))
    else:
        tile = (256, 256) if (a.kernel == "skinny" and M >= 256) else (64, 256) if a.kernel == "skinny" else (256, 256)
    warmup = a.warmup if a.warmup is not None else (1.0 if a.kernel == "square" else 0.5)
    seconds = a.seconds if a.seconds is not None else (2.0 if a.kernel == "square" else 1.0)
    sets = [int(v) for v in a.sets.split(",")]
    unh = lambda h: "" if h in ("none", "") else h
    hints = [tuple(unh(x) for x in p.split("/")) for p in a.hints.split(",")]
    os.makedirs(a.out, exist_ok=True)
    rows_path = os.path.join(a.out, f"rows_{a.kernel}_m{M}_n{N}{a.tag}.jsonl")
    if rotating.launch_traced(rows_path, os.path.join(a.out, "traces"), f"{a.kernel}_m{M}_n{N}{a.tag}"):
        return
    bdf = pm.bdf_of_current_device()
    tmp = tempfile.mkdtemp(prefix="rotg_")
    for K in (int(v) for v in a.k.split(",")):
        for hp in hints:
            launchers, info = make_sets(a.kernel, M, N, K, tile, hp, max(sets))
            d_mib = info["bytes"] / 2**20
            order = []
            for rep in range(a.repeats):
                ns = list(sets)
                random.Random(1000 * rep + K).shuffle(ns)
                order += [(rep, n) for n in ns]
            for rep, n in order:
                npz = os.path.join(tmp, "pm.npz")
                m = rotating.measure(launchers[:n], info["bytes"], npz, bdf, warmup, seconds)
                os.remove(npz)
                row = dict(kernel=a.kernel, M=M, N=N, K=K, tile=f"{tile[0]}x{tile[1]}",
                           lhint=hp[0] or "default", shint=hp[1] or "default", sets=n, rep=rep,
                           d_mib=d_mib, footprint_mib=n * d_mib, bdf=bdf,
                           tflops=info["flops"] / m["us"] / 1e6, **rotating.sets_rule(d_mib), **m)
                rotating.emit(row, rows_path)
                print(f"{a.kernel} M={M} N={N} K={K} D={d_mib:.0f}MiB {row['lhint']}/{row['shint']} "
                      f"sets={n} rep{rep}: {m['us']:.2f} us  hbm/D={m.get('hbm_over_d', float('nan')):.3f}  "
                      f"{m.get('socket_w', 0):.0f} W  {m.get('clk_mean_mhz', 0):.0f} MHz", flush=True)
            del launchers
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
