"""Stage 1 driver: run s1_methods.py for each point, plain and under rocprofv3 --kernel-trace,
interleaved, and attach the trace to each block.

The trace of a process is split at the marker dispatches (empty_kernel) that s1_methods.py
issues before each block; each segment's dispatches of the measured kernel are stored in the
block as trace_start_ns / trace_us / trace_gap_us.

    python s1_run.py --out results/s1/run1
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
DEFAULT_POINTS = ("empty:1,null:read,null:skinny,null:square,nullw:skinny,"
                  "read_st:1,read_st:16,read_st:1024,read:1,read:16,read:256,read:1024,"
                  "skinny:256,skinny:1024,skinny:4096,skinny:16384")
TRACE_NAME = dict(read="read_kernel", read_st="read_stamped_kernel", empty="empty_kernel",
                  null="null_lds_kernel", nullw="null_lds_kernel",
                  skinny="_gemm_a16w16_compute_bound_kernel", square="v9_beyond_hotloop")


def attach_trace(res, path, kernel):
    rows = []
    import csv
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]))
    rows.sort()
    target = TRACE_NAME[kernel]
    # markers are empty_kernel dispatches; for kernel=empty the marker and the kernel share a
    # name, so split by the expected dispatch counts instead
    blocks = res["blocks"]
    if kernel == "empty":
        seq = [r for r in rows if r[2] == "empty_kernel"]
        # first dispatches: warm-up launch, the warm-up marker; then per block: marker + n
        i = len(seq) - 1 - sum(b["dispatches"] + 1 for b in blocks)  # final marker at the end
        segs = []
        for b in blocks:
            i += 1  # the block's marker
            segs.append(seq[i:i + b["dispatches"]])
            i += b["dispatches"]
    else:
        marks = [k for k, r in enumerate(rows) if r[2] == "empty_kernel"]
        marks = marks[-(len(blocks) + 1):]
        segs = [[r for r in rows[marks[k] + 1:marks[k + 1]] if r[2] == target]
                for k in range(len(blocks))]
    for b, seg in zip(blocks, segs):
        b["trace_dispatches"] = len(seg)
        b["trace_start_ns"] = [s for s, _, _ in seg]
        b["trace_us"] = [(e - s) / 1e3 for s, e, _ in seg]
        b["trace_gap_us"] = [float("nan")] + [(seg[i][0] - seg[i - 1][1]) / 1e3 for i in range(1, len(seg))]


def run_one(out, kernel, size, traced, rep, a):
    tag = f"{kernel}_{size}_{'trace' if traced else 'plain'}_r{rep}"
    cmd = [sys.executable, os.path.join(HERE, "s1_methods.py"), "--kernel", kernel, "--size", size,
           "--n", str(a.n), "--replays", str(a.replays), "--out", out, "--tag", tag]
    tdir = os.path.join(out, "traces")
    if traced:
        cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", tdir, "-o", tag, "--"] + cmd
    t0 = time.time()
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-4000:])
        raise SystemExit(f"{tag} failed")
    if traced:
        jpath = os.path.join(out, tag + ".json")
        res = json.load(open(jpath))
        attach_trace(res, trace.find_kernel_trace(tdir, tag), kernel)
        json.dump(res, open(jpath, "w"))
    print(f"{tag} ({time.time() - t0:.1f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--points", default=DEFAULT_POINTS)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--replays", type=int, default=10)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "run_args.json"), "w"), indent=1)
    runs = [(p.split(":")[0], p.split(":")[1], t) for p in a.points.split(",") for t in (False, True)]
    rng = random.Random(a.seed)
    for rep in range(a.reps):
        order = runs[:]
        rng.shuffle(order)
        for k, s, t in order:
            run_one(a.out, k, s, t, rep, a)


if __name__ == "__main__":
    main()
