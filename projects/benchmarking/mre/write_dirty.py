"""How many written bytes are still dirty in the Infinity Cache after a write loop ends?

A write kernel rewriting S MiB in a hot loop sends 56% of its bytes to HBM per dispatch
(cache_rotating_buffers.md). Where do the rest go? The firmware's HBM counter sums reads and writes
and ticks every 1 ms, so the phases are separated in time:
  1. loop: rewrite X (S MiB) back to back for 0.3 s (or read it: the control), then synchronize
  2. gap: idle for G ms (HBM traffic here = write-back of dirty lines without any demand)
  3. flush: one read-only pass over an unrelated 512 MiB buffer, then 20 ms idle
Dirty bytes left at the flush = HBM bytes of phase 3 (write loop) - HBM bytes of phase 3 (read
loop), as a fraction of S.

    HIP_VISIBLE_DEVICES=4 python write_dirty.py --out results/mi350x/write_dirty
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch

from timing_common import pm_sampler as pm
import rot_read

FLUSH_MIB = 512


def bytes_between(w, t0, t1):
    s = (w["host_ns"] > t0) & (w["host_ns"] <= t1)
    return float(np.sum(w["dram_gbps"][s] * 1e9 * 1e-3 * w["ticks"][s]))


def trial(kind, s_mib, gap_ms, out):
    xr = rot_read.Ring(kind, s_mib << 20, 1.0)
    xfs, _ = xr.launchers(1.0, "fwd")
    fr = rot_read.Ring("read", FLUSH_MIB << 20, 1.0)
    ffs, _ = fr.launchers(1.0, "fwd")
    ffs[0]()
    xfs[0]()
    torch.cuda.synchronize()
    npz = os.path.join(out, f"pm_{os.getpid()}.npz")
    with pm.PmSampler(pm.bdf_of_current_device(), npz):
        ffs[0]()  # evict X and leave clean flush lines
        ffs[0]()
        torch.cuda.synchronize()
        time.sleep(0.02)
        t_loop = time.monotonic() + 0.3
        n = 0
        while time.monotonic() < t_loop:
            for _ in range(50):
                xfs[0]()
            n += 50
            torch.cuda.synchronize()
        t_sync = time.monotonic_ns()
        time.sleep(gap_ms * 1e-3)
        t0 = time.monotonic_ns()
        ffs[0]()
        torch.cuda.synchronize()
        time.sleep(0.02)
        t1 = time.monotonic_ns()
        time.sleep(0.02)
    w = pm.windows(pm.load(npz))
    os.remove(npz)
    gap_bytes = bytes_between(w, t_sync + 1.5e6, t0 - 1.5e6) if gap_ms >= 4 else float("nan")
    return dict(kind=kind, s_mib=s_mib, gap_ms=gap_ms, loop_dispatches=n,
                flush_bytes=bytes_between(w, t0 - 1.5e6, t1), gap_bytes=gap_bytes, s_bytes=xr.d_bytes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/write_dirty")
    ap.add_argument("--sizes", default="64,128,200")
    ap.add_argument("--gaps", default="5,100,1000")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    specs = [(k, int(s), int(g), r) for r in range(a.repeats) for s in a.sizes.split(",") for g in a.gaps.split(",")
             for k in ("write", "read")]
    random.Random(0).shuffle(specs)
    rows = []
    with open(os.path.join(out, "runs.jsonl"), "a") as f:
        for k, s, g, r in specs:
            m = dict(trial(k, s, g, out), rep=r)
            rows.append(m)
            f.write(json.dumps(m) + "\n")
            f.flush()
            print(f"{k} S={s} gap {g} ms: flush {m['flush_bytes'] / 2**20:.0f} MiB, gap {m['gap_bytes'] / 2**20:.1f} MiB",
                  flush=True)
    L = ["Dirty bytes left after a write loop, as a fraction of S: HBM bytes of a 512 MiB read-only flush after the "
         "write loop minus after a read loop (medians of the repeats). Gap traffic: HBM bytes during the idle gap.", "",
         "| S (MiB) | gap (ms) | flush after write (MiB) | flush after read (MiB) | dirty / S | gap traffic after write / S |",
         "|---|---|---|---|---|---|"]
    for s in sorted({r["s_mib"] for r in rows}):
        for g in sorted({r["gap_ms"] for r in rows}):
            fw = np.median([r["flush_bytes"] for r in rows if (r["kind"], r["s_mib"], r["gap_ms"]) == ("write", s, g)])
            fr = np.median([r["flush_bytes"] for r in rows if (r["kind"], r["s_mib"], r["gap_ms"]) == ("read", s, g)])
            gw = np.median([r["gap_bytes"] for r in rows if (r["kind"], r["s_mib"], r["gap_ms"]) == ("write", s, g)])
            sb = [r["s_bytes"] for r in rows if r["s_mib"] == s][0]
            L.append(f"| {s} | {g} | {fw / 2**20:.0f} | {fr / 2**20:.0f} | {(fw - fr) / sb:.3f} | {gw / sb:.3f} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
