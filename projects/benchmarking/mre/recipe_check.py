"""Check timing_common.graph_time (the recipe) against the best values of graph_size.py and
idle_ramp.py.

    HIP_VISIBLE_DEVICES=4 python recipe_check.py --warmup-ms W --min-graph-ms G   # ~3 min -> results/recipe/

Kernels: empty, 1 MiB read, 1 GiB read, the power-bound GEMM (4096 x 4096 x 8192, 256 x 256, 3 rotating
sets). Each process: build, 2 s idle, graph_time. 3 processes per kernel, shuffled.
References:
  empty, 1 MiB read   graph_size.py, blocked, largest graph (the lowest time per kernel)
  1 GiB read          graph_size.py, plain, n = 1000; and idle_ramp.py, idle 0, dispatches 1000 on
  GEMM                idle_ramp.py, idle 0, uninstrumented, dispatches 1000 on
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("MRE_RESULTS", os.path.join(HERE, "results"))
OUT = os.path.join(RESULTS, "recipe")
KERNELS = ["empty", "1 MiB read", "1 GiB read", "gemm"]


def build(kernel):
    import torch
    if kernel == "gemm":
        from timing_common import kernels
        fs = []
        for s in range(3):
            torch.manual_seed(1234 + s)
            f, check, _ = kernels.make_skinny(8192, M=4096, N=4096, tile=(256, 256))
            if s == 0:
                check()
            fs.append(f)
        return fs
    import graph_size
    return graph_size.make_launch(kernel)[0]


def worker(spec, path):
    from timing_common.graph_time import graph_time
    p = json.loads(spec)
    launch = build(p["kernel"])
    time.sleep(2.0)
    r = graph_time(launch, warmup_ms=p["warmup_ms"], min_graph_ms=p["min_graph_ms"])
    json.dump(dict(p, **r), open(path, "w"))


def references():
    import pandas as pd
    ref = {}
    gs = os.path.join(RESULTS, "graph_size", "graph_size.csv")
    if os.path.exists(gs):
        d = pd.read_csv(gs)
        for k in ("empty", "1 MiB read"):
            b = d[(d.kernel == k) & (d.variant == "blocked")]
            ref[k] = ("graph_size, blocked, n = %d" % b.n.max(), float(b[b.n == b.n.max()].us.iloc[0]))
        p = d[(d.kernel == "1 GiB read") & (d.variant == "plain") & (d.n == 1000)]
        ref["1 GiB read"] = ("graph_size, plain, n = 1000", float(p.us.iloc[0]))
    ir = os.path.join(RESULTS, "idle_ramp", "runs.csv")
    if os.path.exists(ir):
        d = pd.read_csv(ir)
        for k, name in (("read1g", "1 GiB read"), ("gemm", "gemm")):
            s = d[(d.kernel == k) & (d.variant == "none") & (d.gap == 0)]
            if len(s):
                ref[name + " (idle_ramp)"] = ("idle_ramp, idle 0, dispatches >= 1000", float(s.rest_ev_us.mean()))
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    ap.add_argument("--warmup-ms", type=float, default=100.0)
    ap.add_argument("--min-graph-ms", type=float, default=3.0)
    ap.add_argument("--replot", action="store_true")
    a = ap.parse_args()
    if a.worker:
        return worker(*a.worker)
    os.makedirs(OUT, exist_ok=True)
    if not a.replot:
        pts = [dict(kernel=k, rep=r, warmup_ms=a.warmup_ms, min_graph_ms=a.min_graph_ms)
               for k in KERNELS for r in range(3)]
        random.Random(2).shuffle(pts)
        for p in pts:
            js = os.path.join(OUT, f"{p['kernel'].replace(' ', '_')}_r{p['rep']}.json")
            subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p), js],
                           cwd=HERE, check=True, capture_output=True)
            r = json.load(open(js))
            print(f"{p['kernel']} r{p['rep']}: {r['us']:.4f} us, n = {r['n']}, R = {r['replays']}", flush=True)
    ref = references()
    lines = ["# Recipe check", "",
             "`timing_common.graph_time` (warm-up, estimate t, n = ceil(G / t), replay >= 1 s in one event pair), "
             "3 processes per kernel after 2 s idle, against the best values of `graph_size.py` and `idle_ramp.py`.",
             "", "| kernel | recipe, mean (range) us | n | replays | reference | ref (us) | recipe / ref - 1 |",
             "|---|---|---|---|---|---|---|"]
    for k in KERNELS:
        rs = [json.load(open(os.path.join(OUT, f"{k.replace(' ', '_')}_r{i}.json"))) for i in range(3)]
        us = np.array([r["us"] for r in rs])
        for key in (k, k + " (idle_ramp)"):
            if key in ref:
                src, v = ref[key]
                lines.append(f"| {k} | {us.mean():.4f} ({us.min():.4f} to {us.max():.4f}) | {rs[0]['n']} | "
                             f"{rs[0]['replays']} | {src} | {v:.4f} | {100 * (us.mean() / v - 1):+.2f}% |")
    lines += ["", f"Warm-up {rs[0]['warmup_ms']:g} ms, minimum graph duration {rs[0]['min_graph_ms']:g} ms."]
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
