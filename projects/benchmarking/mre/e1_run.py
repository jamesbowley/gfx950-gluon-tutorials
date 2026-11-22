"""Experiment 1 driver: run e1_loop_timing.py over kernels, sizes and configurations.

Configurations (each run is its own process; order shuffled within each repeat):
  A  events only
  B  events, under rocprofv3 --kernel-trace (both timers on the same dispatches)
  C  rocprofv3 --kernel-trace only, no events in the loop
  D  one event pair around the whole loop, nothing per iteration, no trace
each with --block off and on.

Trace runs also get <tag>_trace.csv: the loop's dispatches (the last N of the kernel) with
start, end, duration and the gap before each.

    python e1_run.py --out results/e1/run1            # full matrix, N=1000, 3 repeats
    python e1_run.py --kernels square --sizes-square 8192 --n 300000 --reps 1 --configs A
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time

from timing_common import trace

HERE = os.path.dirname(os.path.abspath(__file__))
TRACE_NAME = dict(read="read_kernel", skinny="_gemm_a16w16_compute_bound_kernel",
                  square="v9_beyond_hotloop", empty="empty_kernel")


def run_one(out, kernel, size, config, block, rep, n, idle):
    tag = f"{kernel}_{size:g}_{config}_block{block}_r{rep}"
    cmd = [sys.executable, os.path.join(HERE, "e1_loop_timing.py"), "--kernel", kernel,
           "--size", str(size), "--n", str(n), "--idle-before", str(idle), "--block", block,
           "--events", dict(C="off", D="total").get(config, "on"), "--out", out, "--tag", tag]
    trace_dir = os.path.join(out, "traces")
    if config in ("B", "C"):
        cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", trace_dir,
               "-o", tag, "--"] + cmd
    t0 = time.time()
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-4000:])
        raise SystemExit(f"{tag} failed")
    if config in ("B", "C"):
        path = trace.find_kernel_trace(trace_dir, tag)
        rows = trace.last_n(path, TRACE_NAME[kernel], n)
        with open(os.path.join(out, tag + "_trace.csv"), "w") as f:
            f.write("i,start_ns,end_ns,trace_us,gap_us\n")
            for i, (s, e, d, g) in enumerate(rows):
                f.write(f"{i},{s},{e},{d:.3f},{g:.3f}\n")
    print(f"{tag} ({time.time() - t0:.1f} s)", flush=True)
    return tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--kernels", default="read,skinny,square")
    ap.add_argument("--sizes-read", default="1,16,256,1024", help="MiB")
    ap.add_argument("--sizes-skinny", default="256,1024,4096,16384", help="K")
    ap.add_argument("--sizes-square", default="512,2048,8192", help="K")
    ap.add_argument("--sizes-empty", default="1", help="grid")
    ap.add_argument("--configs", default="A,B,C")
    ap.add_argument("--blocks", default="off,on")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--idle-before", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    sizes = {k: [float(s) for s in getattr(args, f"sizes_{k}").split(",")] for k in
             ("read", "skinny", "square", "empty")}
    runs = [(k, s, c, b) for k in args.kernels.split(",") for s in sizes[k]
            for c in args.configs.split(",") for b in args.blocks.split(",")]
    with open(os.path.join(args.out, "run_args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    rng = random.Random(args.seed)
    for rep in range(args.reps):
        order = runs[:]
        rng.shuffle(order)
        for k, s, c, b in order:
            run_one(args.out, k, s, c, b, rep, args.n, args.idle_before)


if __name__ == "__main__":
    main()
