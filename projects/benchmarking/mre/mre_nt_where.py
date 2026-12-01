"""MRE: is the .cg ring's residue in L2 (one per XCD) or in the Infinity Cache (shared)?

The tuned 64 MiB .cg read (4,096 programs, sc0 nt loads) over a ring of 9 buffers, as in
nt_residue.py, with one change: program p reads chunk p + SHIFT (mod the number of chunks) instead
of chunk p. Workgroups go round-robin over the 8 XCDs, so a shift of 1 moves every chunk to the
next XCD.

    same XCD      SHIFT = 0 on every lap: each chunk is read from the same XCD every lap
    next XCD      SHIFT = lap % 8: each lap reads every chunk from the XCD after the last one
    default       default loads, SHIFT = 0 (reference: nothing stays cached, 1.000)

A line left in an XCD's L2 can be hit only by that XCD, so in "next XCD" an L2 residue is never hit
and HBM / D goes to 1.000. A residue in the Infinity Cache, which every XCD shares, would still be hit.

    HIP_VISIBLE_DEVICES=5 python mre_nt_where.py          # about 15 s
"""

import argparse

import torch
import triton
import triton.language as tl

import nt_residue as nr
import stop_common as sc
from timing_common import mre
from timing_common import pm_sampler as pm

SETS, NPROG, BLOCK, UNROLL = 9, 4096, 2048, 2
CH = BLOCK * UNROLL


@triton.jit
def read_shift_kernel(x_ptr, out_ptr, n_chunks, shift, BLOCK: tl.constexpr, UNROLL: tl.constexpr,
                      NPROG: tl.constexpr, CACHE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in range(pid, n_chunks, NPROG):
        base = ((c + shift) % n_chunks).to(tl.int64) * (BLOCK * UNROLL)
        for u in tl.static_range(UNROLL):
            acc += tl.load(x_ptr + base + u * BLOCK + offs, cache_modifier=CACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mi355x/mre/nt_where")
    a = ap.parse_args()
    bdf = pm.bdf_of_current_device()
    n_elem = 64 * sc.MIB // 4
    xs = [torch.randn(n_elem, device="cuda") for _ in range(SETS)]
    out = torch.empty(NPROG, device="cuda")
    n_chunks = n_elem // CH
    D = n_elem * 4

    def launcher(x, shift, cache):
        return lambda: read_shift_kernel[(NPROG,)](x, out, n_chunks, shift, BLOCK=BLOCK, UNROLL=UNROLL, NPROG=NPROG,
                                                   CACHE=cache, num_warps=4)

    variants = {
        "same XCD": [launcher(xs[j % SETS], 0, ".cg") for j in range(SETS * 8)],
        "next XCD": [launcher(xs[j % SETS], (j // SETS) % 8, ".cg") for j in range(SETS * 8)],
        "default": [launcher(xs[j % SETS], 0, "") for j in range(SETS)],
    }
    rows = []
    print(f"{SETS} x 64 MiB ring, {NPROG} programs; HBM / D (1 = nothing served from cache)")
    for name in ("same XCD", "next XCD", "default", "same XCD"):
        nr.flush(sc.FLUSH_BYTES)
        r = mre.measure(variants[name], D, bdf, warmup=0.5, seconds=2.0)
        mre.warn_stalls(r, name)
        miss = (1 - r["hbm_over_d"]) * SETS * D / sc.MIB
        print(f"  {name:9s}  {r['us']:7.3f} us  HBM/D {r['hbm_over_d']:.4f}  from cache {miss:5.1f} MiB per lap", flush=True)
        rows.append(dict(variant=name, from_cache_mib_per_lap=miss, **r))
    print(f"-> {mre.save(rows, a.out, 'nt_where.json')}")


if __name__ == "__main__":
    main()
