"""MRE: non-temporal (.cg) loads don't push other data out of the cache.

Two read kernels alternate: one reads copy j of a small tensor S (16 MiB, default loads), cycling
over N copies; the other reads one large tensor B (512 MiB, larger than the 256 MiB Infinity Cache)
with default or .cg loads. Per pair the cache sees S_j, then B. B misses every time either way (it is
twice the cache), so HBM per pair = B + the part of S that missed:

    S missed = (HBM per pair - B) / S        (firmware DRAM counter)

- B with default loads: B's 512 MiB flushes S between visits, so S is cold even with N = 2.
- B with .cg loads: misses don't install, so between visits only the other N - 1 copies of S pass
  through the cache, as if B were not there. S is cold only once (N - 1) x 16 MiB >= 512 MiB, N = 33.
- No B: the reference for the .cg row.

A rotating buffer sized with B counted (one set = S + B = 528 MiB, rule: 2 sets) leaves S cached
when B is loaded non-temporally.

    HIP_VISIBLE_DEVICES=5 python mre_nt.py            # under 1 min -> results/mi355x/mre/nt/nt.json
"""

import argparse

import torch
import triton
import triton.language as tl

from timing_common import mre
from timing_common import pm_sampler as pm

MIB = 2**20
S_MIB, B_MIB = 16, 512
NPROG, BLOCK, UNROLL = 2048, 1024, 4
COPIES = (2, 8, 17, 33)


@triton.jit
def read_kernel(x_ptr, out_ptr, n_elem, BLOCK: tl.constexpr, UNROLL: tl.constexpr, NPROG: tl.constexpr,
                CACHE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid * UNROLL * BLOCK, n_elem, NPROG * UNROLL * BLOCK):
        for u in tl.static_range(UNROLL):
            acc += tl.load(x_ptr + start + u * BLOCK + offs, cache_modifier=CACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def reader(x, out, cache):
    n = x.numel()
    return lambda: read_kernel[(NPROG,)](x, out, n, BLOCK=BLOCK, UNROLL=UNROLL, NPROG=NPROG, CACHE=cache,
                                         num_warps=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mi355x/mre/nt")
    a = ap.parse_args()
    bdf = pm.bdf_of_current_device()
    out = torch.empty(NPROG, device="cuda")
    s = [torch.randn(S_MIB * MIB // 4, device="cuda") for _ in range(max(COPIES))]
    b = torch.randn(B_MIB * MIB // 4, device="cuda")
    rows = []
    print(f"S = {S_MIB} MiB (default loads) over N copies, then B = {B_MIB} MiB; fraction of S read from HBM")
    print("B loads      " + "".join(f"N={n:<6d}" for n in COPIES))
    for name, cache in (("default", ""), (".cg", ".cg"), ("no B", None)):
        line = f"{name:12s} "
        for n in COPIES:
            fs = []
            for j in range(n):
                fs.append(reader(s[j], out, ""))
                if cache is not None:
                    fs.append(reader(b, out, cache))
            b_bytes = B_MIB * MIB if cache is not None else 0
            pair = S_MIB * MIB + b_bytes
            r = mre.measure(fs, pair / (2 if cache is not None else 1), bdf, warmup=0.2, seconds=0.5)
            hbm_pair = r["hbm_over_d"] * pair
            miss = (hbm_pair - b_bytes) / (S_MIB * MIB)
            mre.warn_stalls(r, f"{name} N={n}")
            rows.append(dict(b_loads=name, copies=n, s_missed=miss, hbm_per_pair_mib=hbm_pair / MIB, **r))
            line += f"{miss:<8.3f}"
        print(line, flush=True)
    print(f"-> {mre.save(rows, a.out, 'nt.json')}")


if __name__ == "__main__":
    main()
