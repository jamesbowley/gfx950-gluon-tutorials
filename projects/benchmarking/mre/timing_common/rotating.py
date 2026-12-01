"""Shared measurement for the rotating-buffer study.

A point is a fixed sequence of dispatches (one period: every set or ring position once),
captured as a graph of d >= min_d dispatches and replayed back to back:

  warm-up    replays for `warmup` seconds, not timed and not traced
  measured   one event pair around `seconds` worth of replays, queued with no synchronize in
             between; rocprofv3 --kernel-trace records the dispatches of the first replays of
             this window (roctxProfilerResume / Pause, rocprofv3 --selected-regions)

Time per dispatch = event pair / dispatches in the window. The trace gives per-dispatch
durations (median, p10, p90, and the median per position in the period, so a set that stays
warm is visible). The 1 ms firmware sampler runs throughout and gives HBM traffic, power and
clock over the measured window.

Scripts call `launch_traced(...)` first: outside rocprofv3 it re-runs the same command under
rocprofv3 and afterwards attaches the trace statistics to each row; inside (ROT_TRACE=1) it
returns False and the script measures, writing rows with `emit`.
"""

import csv
import ctypes
import glob
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

from timing_common import pm_sampler as pm

L_MIB = 256  # Infinity Cache (MALL)
_roctx = None


def roctx_path():
    """The roctx library rocprofv3 --selected-regions listens to: $ROT_ROCTX, else the ROCm SDK
    wheel in this Python environment, else a system ROCm install."""
    if os.environ.get("ROT_ROCTX"):
        return os.environ["ROT_ROCTX"]
    name = "librocprofiler-sdk-roctx.so"
    wheel_libs = [os.path.join(sys.prefix, "lib/python3*/site-packages/_rocm_sdk_devel/lib"),
                  "/opt/venv/lib/python3*/site-packages/_rocm_sdk_devel/lib",
                  "/usr/local/lib/python3*/dist-packages/_rocm_sdk_devel/lib"]
    cands = ([c for d in wheel_libs for n in (name, name + ".1") for c in glob.glob(os.path.join(d, n))]
             + [os.path.join("/opt/rocm/lib", name)] + sorted(glob.glob(os.path.join("/opt/rocm*/lib", name))))
    for c in cands:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"{name} not found; set ROT_ROCTX to its path")


def _tracer():
    global _roctx
    if _roctx is None and os.environ.get("ROT_TRACE") == "1":
        _roctx = ctypes.CDLL(roctx_path())
    return _roctx


def capture(launchers, min_d=128, prewarm=True):
    period = len(launchers)
    d = -(-max(min_d, period) // period) * period
    if prewarm:
        for f in launchers:
            f()
        torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s), torch.cuda.graph(g):
        for i in range(d):
            launchers[i % period]()
    torch.cuda.synchronize()
    return g, d


def measure(launchers, nbytes, npz, bdf, warmup=0.5, seconds=1.0, min_d=128, trace_min=1024):
    g, d = capture(launchers, min_d)
    t0 = time.monotonic_ns()
    g.replay()
    torch.cuda.synchronize()
    replay_s = max((time.monotonic_ns() - t0) * 1e-9, 1e-5)
    n_warm = max(1, round(warmup / replay_s))
    n_meas = max(2, round(seconds / replay_s))
    k_trace = min(n_meas, max(1, math.ceil(trace_min / d)))
    tr = _tracer()
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    ew, st, en = Ev(), Ev(), Ev()
    with pm.PmSampler(bdf, npz):
        for _ in range(n_warm):
            g.replay()
        ew.record()
        st.record()
        if tr:
            tr.roctxProfilerResume(0)
        t_meas = None
        for i in range(n_meas):
            g.replay()
            if tr and i == k_trace - 1:
                tr.roctxProfilerPause(0)
            if t_meas is None and ew.query():
                t_meas = time.monotonic_ns()
        en.record()
        if t_meas is None:
            ew.synchronize()
            t_meas = time.monotonic_ns()
        en.synchronize()
        t_end = time.monotonic_ns()
    w = pm.windows(pm.load(npz))
    summ = pm.summarize(w, t_meas, t_end, min_busy=95.0)
    us = st.elapsed_time(en) * 1e3 / (n_meas * d)
    r = dict(d=d, period=len(launchers), warm_replays=n_warm, replays=n_meas, us=us,
             kernel_gbps=nbytes / us / 1e3, pm_window_ms=(t_end - t_meas) / 1e6,
             trace_n=k_trace * d if tr else 0)
    r.update(summ)
    if "dram_gbps" in summ:
        r["hbm_bytes_per_dispatch"] = summ["dram_gbps"] * 1e3 * us
        r["hbm_over_d"] = r["hbm_bytes_per_dispatch"] / nbytes
    return r


def emit(row, rows_path):
    """Append a row: to the pending file while traced (the wrapper attaches the trace)."""
    path = os.environ.get("ROT_PENDING", rows_path)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def launch_traced(rows_path, trace_dir, tag):
    """Outside rocprofv3: re-run this command under it, attach the trace to the rows, return
    True. Inside (or with ROT_NOTRACE=1): return False."""
    if os.environ.get("ROT_TRACE") == "1" or os.environ.get("ROT_NOTRACE") == "1":
        return False
    os.makedirs(trace_dir, exist_ok=True)
    pending = os.path.join(trace_dir, f"{tag}_pending.jsonl")
    if os.path.exists(pending):
        os.remove(pending)
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    env.update(ROT_TRACE="1", ROT_PENDING=pending)
    cmd = ["rocprofv3", "--kernel-trace", "--selected-regions", "--output-format", "csv",
           "-d", trace_dir, "-o", tag, "--", sys.executable, *sys.argv]
    p = subprocess.run(cmd, env=env)
    if p.returncode:
        raise SystemExit(f"traced run failed ({p.returncode})")
    attach(pending, trace_dir, tag, rows_path)
    return True


def trace_stats(durs, period):
    durs = np.asarray(durs)
    pos = [float(np.median(durs[i::period])) for i in range(period)] if len(durs) >= period else []
    return dict(trace_us=float(np.median(durs)), trace_us_p10=float(np.percentile(durs, 10)),
                trace_us_p90=float(np.percentile(durs, 90)), trace_pos_us=pos,
                trace_stalls=int((durs > np.median(durs) + 300.0).sum()),
                trace_pos_spread=(max(pos) - min(pos)) / float(np.median(durs)) if pos else None)


def attach(pending, trace_dir, tag, rows_path):
    rows = [json.loads(l) for l in open(pending) if l.strip()]
    path = glob.glob(os.path.join(trace_dir, "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
    recs = sorted(((int(r["Dispatch_Id"]), (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3)
                   for r in csv.DictReader(open(path))))
    durs = [u for _, u in recs]
    need = sum(r.get("trace_n", 0) for r in rows)
    ok = need == len(durs)
    if not ok:
        print(f"warning: trace has {len(durs)} dispatches, rows expect {need}; trace not attached")
    pos = 0
    with open(rows_path, "a") as f:
        for r in rows:
            n = r.get("trace_n", 0)
            if ok and n:
                r.update(trace_stats(durs[pos:pos + n], r["period"]))
            pos += n
            f.write(json.dumps(r) + "\n")
    os.remove(pending)
    os.remove(path)


def sets_rule(d_mib, l_mib=L_MIB):
    """Sets each sizing rule asks for, for D MiB per set."""
    return dict(repeated_order=math.floor(l_mib / d_mib) + 1,
                any_order=math.ceil(l_mib / d_mib) + 1,
                twice_llc=math.ceil(2 * l_mib / d_mib))
