"""What a .cg (nt sc0) load does in the Infinity Cache: does a hit evict the line, does a miss install it?

Each sequence is a flush (a default-hint read of an unrelated 512 MiB buffer) followed by reads of
one buffer X of S MiB, each with a chosen hint. One read of X is far shorter than the firmware's
1 ms counter period, so every prefix of the sequence is captured as a graph of many iterations
and replayed for about 1 s. HBM bytes per iteration come from the PM sampler; the HBM traffic of
step k, as a fraction of S, is (bytes of prefix k - bytes of prefix k - 1) / S.

Sequences (D = default load, C = .cg load):
  DDCCD   prime X hot, then .cg twice, then default. Hit-evict predicts 1, 0, 0, 1, 1.
  CDD     .cg first: does the miss install X (second step 0) or not (second step 1)?
  CCC     does a .cg read hit what an earlier .cg read installed?
  DDLCCD  as DDCCD with L, a 48 MiB default read of another buffer, first: it clears L2 but leaves
          X in the Infinity Cache, so the .cg reads cannot be served by L2. The L column is that
          read's own HBM traffic as a fraction of S.

    HIP_VISIBLE_DEVICES=6 python cg_probe.py --out results/mi350x/cg_probe
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch

from timing_common import pm_sampler as pm
from rot_read import BLOCK, CH, NPROG, UNROLL, WARPS, ring_kernel

HINT = {"D": "", "C": ".cg"}
SEQS = ["DDCCD", "CDD", "CCC", "DDLCCD"]
FLUSH_MIB = 512
L2_FLUSH_MIB = 48  # L: a default read of an unrelated buffer, larger than L2 (8 x 4 MiB), small next to the Infinity Cache


def reader(nbytes):
    n_c = nbytes // 4 // CH
    x = torch.randn(n_c * CH, device="cuda")
    out = torch.empty(NPROG, device="cuda")

    def launch(hint):
        ring_kernel[(NPROG,)](x, x, out, 0, n_c, n_c, 0, BLOCK=BLOCK, UNROLL=UNROLL, NPROG=NPROG, KIND=0,
                              LCACHE=hint, SCACHE="", num_warps=WARPS)
    return launch, n_c * CH * 4


def capture(steps, iters):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s), torch.cuda.graph(g):
        for _ in range(iters):
            for f in steps:
                f()
    torch.cuda.synchronize()
    return g


def measure(g, bdf, npz, seconds):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    g.replay()
    a.record()
    g.replay()
    b.record()
    b.synchronize()
    replay_ms = a.elapsed_time(b)
    reps = max(1, round(seconds * 1e3 / replay_ms))
    with pm.PmSampler(bdf, npz):
        for _ in range(max(1, reps // 5)):  # warm-up, queued
            g.replay()
        torch.cuda.synchronize()
        t0 = time.monotonic_ns()
        a.record()
        for _ in range(reps):
            g.replay()
        b.record()
        b.synchronize()
        t1 = time.monotonic_ns()
    w = pm.windows(pm.load(npz))
    os.remove(npz)
    m = (w["host_ns"] > t0 + 20e6) & (w["host_ns"] < t1 - 20e6)
    return dict(replay_ms=a.elapsed_time(b) / reps, dram_gbps=float(w["dram_gbps"][m].mean()), windows=int(m.sum()))


def run_seq(seq, s_mib, iters, seconds, out):
    bdf = pm.bdf_of_current_device()
    flush, _ = reader(FLUSH_MIB << 20)
    x, s_bytes = reader(s_mib << 20)
    l2, _ = reader(L2_FLUSH_MIB << 20)
    flush("")
    x("")
    l2("")
    torch.cuda.synchronize()
    steps = [lambda: flush("")] + [(lambda: l2("")) if c == "L" else (lambda h=HINT[c]: x(h)) for c in seq]
    prefixes = list(range(1, len(steps) + 1))
    random.shuffle(prefixes)
    res = {}
    for k in prefixes:
        g = capture(steps[:k], iters)
        m = measure(g, bdf, os.path.join(out, f"pm_{os.getpid()}.npz"), seconds)
        res[k] = m["dram_gbps"] * 1e9 * m["replay_ms"] * 1e-3 / iters
        del g
    frac = [(res[k] - res[k - 1]) / s_bytes for k in range(2, len(steps) + 1)]
    return dict(seq=seq, s_mib=s_mib, bdf=bdf, flush_hbm_over_flush=res[1] / (FLUSH_MIB << 20), step_hbm_over_s=frac)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cg_probe")
    ap.add_argument("--sizes", default="64,128")
    ap.add_argument("--seqs", default=",".join(SEQS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--seconds", type=float, default=1.0)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    rows = []
    with open(os.path.join(out, "runs.jsonl"), "a") as f:
        for rep in range(a.repeats):
            for s in [int(v) for v in a.sizes.split(",")]:
                for seq in a.seqs.split(","):
                    r = dict(run_seq(seq, s, a.iters, a.seconds, out), rep=rep)
                    rows.append(r)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    print(f"S={s} {seq} rep{rep}: flush {r['flush_hbm_over_flush']:.3f}, steps "
                          + " ".join(f"{c}:{v:.2f}" for c, v in zip(seq, r["step_hbm_over_s"])), flush=True)
    L = ["HBM traffic of each read of X as a fraction of S (median over repeats); the first column is the flush "
         "(HBM bytes / 512 MiB).", "", "| S (MiB) | sequence | flush | steps |", "|---|---|---|---|"]
    for s in sorted({r["s_mib"] for r in rows}):
        for seq in a.seqs.split(","):
            rs = [r for r in rows if r["s_mib"] == s and r["seq"] == seq]
            med = np.median([r["step_hbm_over_s"] for r in rs], axis=0)
            L.append(f"| {s} | {seq} | {np.median([r['flush_hbm_over_flush'] for r in rs]):.3f} | "
                     + ", ".join(f"{c} {v:.2f}" for c, v in zip(seq, med)) + " |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
