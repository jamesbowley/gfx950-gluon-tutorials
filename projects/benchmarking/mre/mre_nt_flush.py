"""MRE: after a default-hint flush read, does the .cg ring's L2 residue come back, and how fast?

The tuned 64 MiB .cg read (stop_longsets read64nt: 4,096 programs, sc0 nt loads) over a ring of
--sets buffers. The graph is captured first. Then a 512 MiB read with default loads (no cache bits)
refills L2 with its own lines, and the ring is replayed straight after, in chunks. Between chunks
the firmware's DRAM counter is read, which gives the HBM bytes of each chunk over the bytes read.
If the residue were left over from before the flush, the first chunk would already read 0.97. If the
.cg loads rebuild it, the first chunk reads 1.000 and later chunks fall.

Run it with `l2probe` watching another GPU, to show that nothing empties L2 meanwhile.

    HIP_VISIBLE_DEVICES=5 python mre_nt_flush.py            # about 10 s
"""

import argparse
import time

import torch

import nt_residue as nr
import stop_common as sc
import stop_longsets as sl
from timing_common import pm_sampler as pm

CHUNK_MS = [10] * 10 + [50] * 40 + [200] * 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=int, default=9)
    ap.add_argument("--programs-per-cu", type=int, default=sl.TUNED["ppc"])
    a = ap.parse_args()
    shape = dict(sl.TUNED, ppc=a.programs_per_cu)
    fs = []
    for s in range(a.sets):
        launch, check, inf = sl.make_read_gen(64 * sc.MIB, cache=".cg", **shape)
        if s == 0:
            check()
        fs.append(launch)
    D = inf["bytes"]
    g, n, t_us = sc.graph(fs)
    g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    g.replay()
    torch.cuda.synchronize()
    replay_ms = (time.perf_counter() - t0) * 1e3
    bdf = pm.bdf_of_current_device()
    nr.flush(sc.FLUSH_BYTES)
    time.sleep(0.005)
    start = time.perf_counter()
    print(f"{a.sets} x 64 MiB .cg ring, {256 * a.programs_per_cu} programs; graph {n} dispatches ({replay_ms:.1f} ms); "
          "after a 512 MiB default-hint flush read")
    print("  t since flush (ms)   HBM / D   missing MiB per lap")
    prev = nr.dram(bdf)
    for ms in CHUNK_MS:
        k = max(1, round(ms / replay_ms))
        for _ in range(k):
            g.replay()
        torch.cuda.synchronize()
        time.sleep(0.003)  # let the firmware's 1 ms accumulator catch up
        cur = nr.dram(bdf)
        r = nr.hbm_bytes(prev, cur) / (k * n * D)
        print(f"  {1e3 * (time.perf_counter() - start):10.0f}         {r:.4f}    {(1 - r) * a.sets * D / sc.MIB:6.1f}",
              flush=True)
        prev = nr.dram(bdf)


if __name__ == "__main__":
    main()
