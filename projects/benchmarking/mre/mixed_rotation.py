"""Rotating sets whose tensors are used differently: can the re-read part outlast the rule?

Each set has three parts, used by three kernels in turn:
  A  read REUSE_A times (later passes shifted by one chunk, so each re-read comes from another
     XCD, misses L2 and hits the Infinity Cache: the part that gets protected)
  B  read once
  C  written once (default stores)
N sets are used in turn, every part walked first chunk to last, so every line's gap is the whole
footprint N x D (D = A + B + C). Orders: "a_first" (A, then B, then C: B and C are newer than A's
last read, the order that favours keeping A over LRU) and "a_last" (B, C, then A).

Cold, a visit costs A + B + C bytes of HBM (A misses once; its later passes hit). The fraction
still cached is 1 - (HBM per visit - floor) / D. Where B and C are certainly cold (gap >= 384 MiB),
A's own miss fraction is (HBM per visit - floor - B - C) / A.

    HIP_VISIBLE_DEVICES=4 python mixed_rotation.py --mix 32,16,16 --tag a32b16c16_p0
"""

import argparse
import os
import random
import tempfile

import torch

import cache_survival as cs
from timing_common import pm_sampler as pm
from timing_common import rotating

MIB = 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", default="32,16,16", help="A,B,C MiB per set")
    ap.add_argument("--reuse-a", type=int, default=3)
    ap.add_argument("--sets", default="3,4,5,6,7,8,9,10")
    ap.add_argument("--orders", default="a_first,a_last")
    ap.add_argument("--warmup", type=float, default=0.5)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--out", default="results/mi355x/survival/mixed")
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows_path = os.path.join(a.out, f"rows_{a.tag}.jsonl")
    bdf = pm.bdf_of_current_device()
    ra, rb, rc = (float(v) for v in a.mix.split(","))
    ca, cb, cc = cs.chunks(ra), cs.chunks(rb), cs.chunks(rc)
    sets = [int(v) for v in a.sets.split(",")]
    nmax = max(sets)
    xa = cs.Buffers(nmax, ca, 0)
    xb = cs.Buffers(nmax, cb, 0)
    yc = torch.empty(max(1, nmax * cc) * cs.CH, device="cuda")
    out = torch.empty(cs.NPROG, device="cuda")
    write_c = lambda j: lambda: cs.filler_kernel[(cs.NPROG,)](
        yc, out, j * cc, cc, BLOCK=cs.BLOCK, UNROLL=cs.UNROLL, NPROG=cs.NPROG, PK=1, SCACHE="", num_warps=cs.WARPS)
    pts = [(n, o) for n in sets for o in a.orders.split(",")] + [(0, "floor")] * 2
    random.Random(a.tag).shuffle(pts)
    tmp = tempfile.mkdtemp(prefix="mix_")
    d_b = (ca + cb + cc) * cs.CH * 4
    for n, order in pts:
        if order == "floor":
            fs, per_visit = [xa.probe(0, ca, 1) if ca else xb.probe(0, cb, 1)], 1
        else:
            fs = []
            for j in range(n):
                ka = [xa.probe(j, ca, a.reuse_a)] if ca else []
                kb = [xb.probe(j, cb, 1)] if cb else []
                kc = [write_c(j)] if cc else []
                fs += ka + kb + kc if order == "a_first" else kb + kc + ka
            per_visit = len(fs) // n
        npz = os.path.join(tmp, "pm.npz")
        m = rotating.measure(fs, d_b, npz, bdf, a.warmup, a.seconds, min_d=cs.MIN_D)
        os.remove(npz)
        hbm_visit = m.get("hbm_bytes_per_dispatch", float("nan")) * per_visit
        row = dict(mix=a.mix, a_mib=ra, b_mib=rb, c_mib=rc, reuse_a=a.reuse_a, d_mib=d_b / MIB, sets=n, order=order,
                   gap_mib=n * d_b / MIB, hbm_visit=hbm_visit, kernels_per_visit=per_visit, tag=a.tag, bdf=bdf, **m)
        rotating.emit(row, rows_path)
        print(f"{a.tag} {order:8s} N={n} gap={row['gap_mib']:.0f}: HBM/visit {hbm_visit / MIB:.2f} MiB "
              f"(D = {d_b / MIB:.0f})", flush=True)


if __name__ == "__main__":
    main()
