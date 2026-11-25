"""Same work, different row stride: is the power-of-two stride special, or is "unpadded" special?

GEMM 4096 x 4096 x K (AITER a16w16, fp16) with A (M, K) and B (N, K) views into rows of `stride`
bytes, K fixed, so every run does identical work and only the stride changes. 4 rotating sets,
graph timing, one process per (tile, round) running the strides in shuffled order. Also records
the base-address alignment of each allocation.

    HIP_VISIBLE_DEVICES=6 python stride_sweep.py --tiles 128x128,256x256 --k 4096
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
M = N = 4096
SETS = 4


def align(p):
    a = 1
    while p % (a * 2) == 0 and a < (1 << 30):
        a *= 2
    return a


def worker(spec):
    import torch
    from timing_common import graph_time, kernels
    p = json.loads(spec)
    tile = tuple(int(v) for v in p["tile"].split("x"))
    K = p["k"]
    res = []
    order = list(p["strides"])
    random.Random(p["seed"]).shuffle(order)
    for sb in order:
        ld = sb // 2
        fs, aligns = [], []
        for s in range(SETS):
            torch.manual_seed(1234 + s)
            x = torch.randn((M, ld), device="cuda", dtype=torch.float16)[:, :K]
            w = torch.randn((N, ld), device="cuda", dtype=torch.float16)[:, :K]
            launch, check, _ = kernels.make_skinny(K, M=M, N=N, tile=tile, x=x, w=w)
            if s == 0:
                check()
            aligns.append((align(x.data_ptr()), align(w.data_ptr())))
            fs.append(launch)
        torch.cuda.synchronize()
        time.sleep(1.0)
        r = graph_time.graph_time(fs, warmup_ms=600.0, min_graph_ms=4.0, seconds=1.0)
        res.append(dict(stride=sb, us=r["us"], min_align=min(min(a) for a in aligns)))
        del fs, x, w
        torch.cuda.empty_cache()
    print(json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mi350x/stride_sweep")
    ap.add_argument("--tiles", default="128x128,256x256")
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--strides", default=None, help="bytes; default covers 8 to 33 KiB")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    kb = 1024
    strides = ([int(v) for v in a.strides.split(",")] if a.strides else
               [8 * kb, 8 * kb + 512, 9 * kb, 10 * kb, 12 * kb, 12 * kb + 512, 14 * kb, 16 * kb, 16 * kb + 128,
                16 * kb + 512, 17 * kb, 18 * kb, 20 * kb, 24 * kb, 24 * kb + 512, 32 * kb, 32 * kb + 512, 33 * kb])
    strides = [s for s in strides if s >= 2 * a.k]
    tiles = a.tiles.split(",")
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    rows = []
    for rnd in range(a.rounds):
        for t in tiles:
            p = dict(tile=t, k=a.k, strides=strides, seed=time.time_ns() % 1000003)
            pr = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p)],
                                cwd=HERE, capture_output=True, text=True)
            line = [l for l in pr.stdout.splitlines() if l.startswith("[")]
            if pr.returncode or not line:
                print(pr.stderr[-3000:])
                raise SystemExit("worker failed")
            rows += [dict(r, tile=t, k=a.k, round=rnd) for r in json.loads(line[-1])]
            print(f"round {rnd} {t} done", flush=True)
    json.dump(rows, open(os.path.join(out, f"rows_k{a.k}.json"), "w"), indent=1)
    mean = lambda t, s: (lambda us: sum(us) / len(us))([r["us"] for r in rows if r["tile"] == t and r["stride"] == s])
    best = {t: min(mean(t, s) for s in strides) for t in tiles}
    L = [f"GEMM {M} x {N} x {a.k}, same work, row stride varied; mean of {a.rounds} rounds (min to max).", "",
         "| stride (B) | power of 2 | min base align (B) | " + " | ".join(f"{t} us | / best" for t in tiles) + " |",
         "|---|---|---|" + "---|---|" * len(tiles)]
    for s in strides:
        cells = []
        for t in tiles:
            us = [r["us"] for r in rows if r["tile"] == t and r["stride"] == s]
            cells.append(f"{mean(t, s):.1f} ({min(us):.1f} to {max(us):.1f}) | {mean(t, s) / best[t]:.3f}")
        al = min(r["min_align"] for r in rows if r["stride"] == s)
        L.append(f"| {s} | {'yes' if s & (s - 1) == 0 else ''} | {al} | " + " | ".join(cells) + " |")
    open(os.path.join(out, f"summary_k{a.k}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
