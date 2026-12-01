"""MRE: how much other data a rotating buffer has to put between two uses of its data on MI355X.

A probe tensor A (64 MiB) and a filler (W MiB) alternate, every read or write its own launch. The
gap, the other data through the cache between two uses of A, is 64 + W MiB. Each point flushes
(reads 1 GiB once), warms up for 0.5 s and measures HBM bytes for 0.5 s (common/measure.py).

  A x1, streaming filler     A read once per visit; the filler never comes back
  A x2, streaming filler     A read twice per visit (two launches)
  A x1, filler x1            A and one reused filler window, each read once per visit
  A x2, filler x1            A read twice, the reused filler once; W / (64 + W) means all of A
                             cached and all of the filler from HBM
  A x1, .cg / .cs filler     streaming filler with non-temporal loads or stores

Printed: the fraction of the reused data that came from HBM, (HBM per visit - streaming filler) /
reused bytes (A, plus the reused filler). 0 = all cached, 1 = all from HBM. Floors and per-launch
overheads are not subtracted (under 0.01 here; rotation_gap.py does). The gaps avoid multiples of
64 MiB other than 512: there the aligned filler windows clear even re-read data (rotation_gap.py).

    HIP_VISIBLE_DEVICES=0 python mre_rotation_gap.py      # ~1 min
"""

import torch
import triton
import triton.language as tl

from common import measure
from common import pm_sampler as pm

MIB = 2**20
NPROG, BLOCK, UNROLL = 2048, 1024, 4
CH = BLOCK * UNROLL  # fp32 per chunk (16 KiB)
R_MIB, RING, PIECE_MIB = 64, 16, 32
GAPS = [256, 288, 360, 464, 504, 512, 576]
CASES = {  # name: (reads of A, filler reads (0 = streaming), filler load/store, cache modifier)
    "A x1, streaming filler": (1, 0, "load", ""),
    "A x2, streaming filler": (2, 0, "load", ""),
    "A x1, filler x1": (1, 1, "load", ""),
    "A x2, filler x1": (2, 1, "load", ""),
    "A x1, .cg load filler": (1, 0, "load", ".cg"),
    "A x1, .cs store filler": (1, 0, "store", ".cs"),
}


@triton.jit
def load_kernel(x_ptr, out_ptr, base_c, n_c, start, BLOCK: tl.constexpr, UNROLL: tl.constexpr,
                NPROG: tl.constexpr, CACHE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in range(pid, n_c, NPROG):
        off = (base_c + (c + start) % n_c).to(tl.int64) * (BLOCK * UNROLL)
        for u in tl.static_range(UNROLL):
            acc += tl.load(x_ptr + off + u * BLOCK + offs, cache_modifier=CACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def store_kernel(x_ptr, base_c, n_c, BLOCK: tl.constexpr, UNROLL: tl.constexpr, NPROG: tl.constexpr,
                 CACHE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    one = tl.full([BLOCK], 1.0, tl.float32)
    for c in range(pid, n_c, NPROG):
        off = (base_c + c).to(tl.int64) * (BLOCK * UNROLL)
        for u in tl.static_range(UNROLL):
            tl.store(x_ptr + off + u * BLOCK + offs, one, cache_modifier=CACHE)


def c_of(mib):
    return int(mib * MIB // (4 * CH))


def main():
    bdf = pm.bdf_of_current_device()
    out = torch.empty(NPROG, device="cuda")
    a = torch.randn(c_of(R_MIB) * CH, device="cuda")
    fill = torch.randn(RING * c_of(max(GAPS) - R_MIB) * CH, device="cuda")
    flush_buf = torch.randn(c_of(1024) * CH, device="cuda")
    load = lambda x, b, n, s=0, cache="": lambda: load_kernel[(NPROG,)](
        x, out, b, n, s, BLOCK=BLOCK, UNROLL=UNROLL, NPROG=NPROG, CACHE=cache, num_warps=4)
    store = lambda b, n, cache: lambda: store_kernel[(NPROG,)](
        fill, b, n, BLOCK=BLOCK, UNROLL=UNROLL, NPROG=NPROG, CACHE=cache, num_warps=4)

    def flush():
        load(flush_buf, 0, c_of(1024))()
        torch.cuda.synchronize()

    print("Fraction of the reused data read from HBM, against the gap (MiB) between two uses of A")
    print(f"{'':24s}" + "".join(f"{g:>8d}" for g in GAPS))
    last_cached = {}
    for name, (p, f, op, cache) in CASES.items():
        line = f"{name:24s}"
        for g in GAPS:
            w_c, r_c = c_of(g - R_MIB), c_of(R_MIB)
            probe = [load(a, 0, r_c, k) for k in range(p)]
            if f == 0:  # streaming: window j of a ring of RING, never reused while it could be cached
                filler = lambda j: load(fill, j * w_c, w_c, 0, cache) if op == "load" else store(j * w_c, w_c, cache)
                fs = [h for j in range(RING) for h in probe + [filler(j)]]
                stream_mib, reused_mib = g - R_MIB, R_MIB
            else:  # reused window, re-read in pieces so each repeat finds its piece still cached
                pc = c_of(PIECE_MIB)
                fs = probe + [load(fill, b, min(pc, w_c - b), k) for b in range(0, w_c, pc) for k in range(f)]
                stream_mib, reused_mib = 0, g
            r = measure.measure(fs, bdf, flush=flush, warmup=0.5, seconds=0.5)
            per_visit = len(fs) // (RING if f == 0 else 1)
            miss = (r["hbm_per_dispatch"] * per_visit - stream_mib * MIB) / (reused_mib * MIB)
            if miss < 0.99:
                last_cached[name] = g
            line += f"{miss:8.3f}"
        print(line, flush=True)
    print()
    default = [n for n in CASES if "." not in n]
    last = max(last_cached.get(n, 0) for n in default)
    later = [g for g in GAPS if g > last]
    if not later:
        print(f"Data is still cached at the largest gap measured ({last} MiB).")
        return
    need = later[0]
    print(f"With default loads and stores, data was still cached at a gap of {last} MiB, and gone in "
          f"every case from {need} MiB.")
    print(f"Non-temporal filler (.cg, .cs) doesn't push A out: count only bytes that install in the cache.")
    print(f"Rotation: N sets of D cache-installing bytes give a shortest gap of (N - 1) x D, so use the "
          f"smallest N >= 2 with (N - 1) x D >= {need} MiB.")


if __name__ == "__main__":
    main()
