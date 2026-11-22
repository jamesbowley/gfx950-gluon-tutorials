"""Does initializing the rotating sets leave them in the cache for the first timed dispatches?

One process per trial, in this order:
  1. build the sets (whole sets of a rule-satisfying rotation), compile, capture a graph of
     3 periods (capture runs nothing)
  2. bring the GPU to its operating point and evict the sets: read a separate 1 GiB buffer
     for 0.3 s
  3. initialize the inputs of every set: on the GPU (normal_) or from pinned host memory
     (copy_), in set order (set 0 first) or reversed (set 0 last, so it is the most recently
     written when timing starts); outputs are left as allocated
  4. optionally flush: read a separate 512 MiB buffer twice
  5. with no synchronize since step 3 (no idle gap before the first dispatch), replay the graph
     once (the first 3 periods after initialization), then warm up for 0.5 s
     and replay it again (steady state)
The run is under rocprofv3: --kernel-trace (per-dispatch durations of both replays) or --pmc
(per-dispatch L2 counters; dispatches are serialized). One event pair around each replay.

    HIP_VISIBLE_DEVICES=4 python rot_init.py --out results/rotating/init
"""

import argparse
import csv
import ctypes
import glob
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = dict(read100=dict(kernel="read", d_mib=100, sets=4), read32=dict(kernel="read", d_mib=32, sets=10),
               skinny=dict(kernel="skinny", K=1024, sets=3), square=dict(kernel="square", K=8192, sets=3))
PMC = "TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum TCC_EA0_RDREQ_LEVEL_sum"
PERIODS = 3


def build(cfg):
    """(launchers of one period, list of input tensors per set, kernel name, D bytes)"""
    import torch
    if cfg["kernel"] == "read":
        import rot_read
        ring = rot_read.Ring("read", int(cfg["d_mib"] * 2**20), cfg["sets"])
        fs, s_c = ring.launchers(cfg["sets"], "fwd")
        n = ring.d_c * rot_read.CH
        tensors = [[ring.x[i * n:(i + 1) * n]] for i in range(cfg["sets"])]
        return fs, tensors, "ring_kernel", ring.d_bytes
    from timing_common import kernels
    fs, tensors = [], []
    for _ in range(cfg["sets"]):
        if cfg["kernel"] == "skinny":
            launch, _, info = kernels.make_skinny(cfg["K"])
        else:
            launch, _, info = kernels.make_square(cfg["K"])
        fs.append(launch)
        tensors.append(list(info["tensors"][:2]))
    name = "_gemm_a16w16_compute_bound_kernel" if cfg["kernel"] == "skinny" else "v9_beyond_hotloop"
    return fs, tensors, name, info["bytes"]


def worker(spec, path):
    import torch
    import rot_read
    from timing_common import rotating
    p = json.loads(spec)
    cfg = CONFIGS[p["config"]]
    fs, tensors, name, d_bytes = build(cfg)
    host = None
    if p["init"] == "h2d":
        host = [[torch.randn(t.shape, dtype=t.dtype).pin_memory() for t in ts] for ts in tensors]
    for f in fs:
        f()
    torch.cuda.synchronize()
    g, d = rotating.capture(fs, min_d=PERIODS * len(fs), prewarm=False)
    scratch = rot_read.Ring("read", 2**30, 1.0)
    sfs, _ = scratch.launchers(1.0, "fwd")
    flush = rot_read.Ring("read", 512 * 2**20, 1.0)
    ffs, _ = flush.launchers(1.0, "fwd")
    for f in sfs + ffs:
        f()
    torch.cuda.synchronize()
    tr = ctypes.CDLL(os.environ["ROT_ROCTX"]) if os.environ.get("ROT_ROCTX") else None
    t_end = time.monotonic() + 0.3
    while time.monotonic() < t_end:
        for _ in range(20):
            sfs[0]()
        torch.cuda.synchronize()
    order = range(len(tensors)) if p["order"] == "normal" else reversed(range(len(tensors)))
    for i in order:
        for j, t in enumerate(tensors[i]):
            if host is None:
                t.normal_()
            else:
                t.copy_(host[i][j], non_blocking=True)
    if p["flush"] == "read512":
        ffs[0]()
        ffs[0]()
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    a, b, c, e = Ev(), Ev(), Ev(), Ev()
    if tr:
        tr.roctxProfilerResume(0)
    a.record()
    g.replay()
    b.record()
    if tr:
        tr.roctxProfilerPause(0)
    b.synchronize()
    t_end = time.monotonic() + 0.5
    while time.monotonic() < t_end:
        for _ in range(4):
            g.replay()
        torch.cuda.synchronize()
    if tr:
        tr.roctxProfilerResume(0)
    c.record()
    g.replay()
    e.record()
    if tr:
        tr.roctxProfilerPause(0)
    e.synchronize()
    json.dump(dict(name=name, d=d, period=len(fs), d_bytes=d_bytes, first_us=a.elapsed_time(b) * 1e3 / d,
                   steady_us=c.elapsed_time(e) * 1e3 / d), open(path, "w"))


def run(p, out, idx, mode):
    tag = f"t{idx}_{mode}"
    meta = os.path.join(out, tag + ".json")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    from timing_common import rotating
    env["ROT_ROCTX"] = rotating.roctx_path()
    prof = (["--kernel-trace"] if mode == "trace" else ["--pmc", *PMC.split()]) + ["--selected-regions"]
    cmd = ["rocprofv3", *prof, "--output-format", "csv", "-d", out, "-o", tag, "--",
           sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p), meta]
    pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(f"{tag} failed")
    m = json.load(open(meta))
    os.remove(meta)
    n = m["d"]
    if mode == "trace":
        path = glob.glob(os.path.join(out, "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
        recs = sorted((int(r["Dispatch_Id"]), (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3)
                      for r in csv.DictReader(open(path)) if r["Kernel_Name"].startswith(m["name"]))
        durs = [u for _, u in recs]
        assert len(durs) == 2 * n, (len(durs), n)
        m.update(first=durs[:n], steady=durs[n:])
    else:
        path = glob.glob(os.path.join(out, "**", f"{tag}_counter_collection.csv"), recursive=True)[0]
        per = {}
        for r in csv.DictReader(open(path)):
            if r["Kernel_Name"].startswith(m["name"]):
                per.setdefault(int(r["Dispatch_Id"]), {})[r["Counter_Name"]] = float(r["Counter_Value"])
        ids = sorted(per)
        assert len(ids) == 2 * n, (len(ids), n)
        first, steady = ids[:n], ids[n:]
        lat = lambda c: c["TCC_EA0_RDREQ_LEVEL_sum"] / max(c["TCC_EA0_RDREQ_sum"], 1)
        hit = lambda c: c["TCC_HIT_sum"] / max(c["TCC_HIT_sum"] + c["TCC_MISS_sum"], 1)
        m.update(first_ea_lat=[lat(per[i]) for i in first], steady_ea_lat=[lat(per[i]) for i in steady],
                 first_l2_hit=[hit(per[i]) for i in first], steady_l2_hit=[hit(per[i]) for i in steady],
                 first_ea_rdreq=[per[i]["TCC_EA0_RDREQ_sum"] for i in first],
                 steady_ea_rdreq=[per[i]["TCC_EA0_RDREQ_sum"] for i in steady])
    for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
        os.remove(f)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/rotating/init")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--modes", default="trace,pmc")
    ap.add_argument("--worker", nargs=2)
    a = ap.parse_args()
    if a.worker:
        return worker(*a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    rows_path = os.path.join(out, "rows.jsonl")
    idx = 0
    for trial in range(a.trials):
        for config in a.configs.split(","):
            for init, order, flush in itertools.product(("gpu", "h2d"), ("normal", "reverse"), ("none", "read512")):
                for mode in a.modes.split(","):
                    p = dict(config=config, init=init, order=order, flush=flush)
                    m = run(p, out, idx, mode)
                    idx += 1
                    row = dict(trial=trial, mode=mode, **p, **m)
                    with open(rows_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    per = len(row.get("first", row.get("first_ea_lat", [])))
                    if mode == "trace":
                        P = row["period"]
                        print(f"{config} {init} {order} {flush} trial{trial}: first period "
                              f"{[round(x, 1) for x in row['first'][:P]]} steady {[round(x, 1) for x in row['steady'][:P]]}",
                              flush=True)
                    else:
                        P = row["period"]
                        print(f"{config} {init} {order} {flush} trial{trial}: EA read latency first "
                              f"{[round(x) for x in row['first_ea_lat'][:P]]} steady {[round(x) for x in row['steady_ea_lat'][:P]]}",
                              flush=True)


if __name__ == "__main__":
    main()
