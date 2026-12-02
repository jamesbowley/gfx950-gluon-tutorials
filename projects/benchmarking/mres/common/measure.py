"""HBM bytes per dispatch of a repeating dispatch sequence (trimmed copy of mre/timing_common/mre.py
and graph_time.size_graph).

    r = measure(launchers, bdf, flush=flush, warmup=0.5, seconds=1.0)

The launchers are one period of the sequence, cycled in order and captured as a graph of at least
4 ms and a whole number of periods. Inside the HBM sampler: `flush` runs (if given), the graph is
replayed untimed for `warmup` s, then for `seconds` s with an event after every replay. Returns the
time per dispatch, HBM bytes per dispatch over the measured window and over each half of it, and the
replays that ran more than STALL_US (or 5 robust SDs, if larger) longer than the median: a kernel
paused when another process attached to the GPUs, which also empties L2.
"""

import math
import os
import tempfile
import time

import numpy as np
import torch

from common import pm_sampler as pm

STALL_US = 300.0


def _graph(launchers, n):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s), torch.cuda.graph(g):
        for i in range(n):
            launchers[i % len(launchers)]()
    torch.cuda.synchronize()
    return g


def _round_up(n, k):
    return max(k, -(-n // k) * k)


def _time(g, replays):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(replays):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1e3 / replays  # us per replay


def size_graph(launchers, min_graph_ms=4.0):
    """(graph, n): n launches, a multiple of len(launchers), spanning at least min_graph_ms."""
    k = len(launchers)
    for f in launchers:
        f()
    torch.cuda.synchronize()
    n = _round_up(5, k)
    g = _graph(launchers, n)
    g.replay()
    t = _time(g, 3) / n
    n = _round_up(math.ceil(min_graph_ms * 1e3 / t), k)
    g = _graph(launchers, n)
    g.replay()
    t = _time(g, 1) / n
    n2 = _round_up(math.ceil(min_graph_ms * 1e3 / t), k)
    if n2 > 1.2 * n:
        n = n2
        g = _graph(launchers, n)
    return g, n


def measure(launchers, bdf, flush=None, warmup=0.5, seconds=1.0, min_graph_ms=4.0, min_busy=95.0):
    g, n = size_graph(list(launchers), min_graph_ms)
    t = time.monotonic()
    g.replay()
    torch.cuda.synchronize()
    replay_s = max(time.monotonic() - t, 1e-5)
    npz = os.path.join(tempfile.mkdtemp(prefix="mres_"), "pm.npz")
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    with pm.PmSampler(bdf, npz):
        if flush is not None:
            flush()
        for _ in range(round(warmup / replay_s)):
            g.replay()
        torch.cuda.synchronize()
        evs = [Ev()]
        evs[0].record()
        t0 = time.monotonic_ns()
        for _ in range(max(2, round(seconds / replay_s))):
            g.replay()
            evs.append(Ev())
            evs[-1].record()
        evs[-1].synchronize()
        t1 = time.monotonic_ns()
    rep = np.array([a.elapsed_time(b) * 1e3 for a, b in zip(evs, evs[1:])])  # us per replay
    w = pm.windows(pm.load(npz))
    os.remove(npz)
    half = len(rep) // 2
    t_mid = t0 + int(rep[:half].sum() * 1e3)
    med = float(np.median(rep))
    thr = max(STALL_US, 5 * 1.4826 * float(np.median(np.abs(rep - med))))
    r = dict(us=float(rep.sum() / (len(rep) * n)), dispatches_per_replay=n, replays=len(rep), replay_us=med,
             stalls=int((rep > med + thr).sum()))
    for key, (a, b, reps) in dict(all=(t0, t1, rep), h1=(t0, t_mid, rep[:half]), h2=(t_mid, t1, rep[half:])).items():
        s = pm.summarize(w, a, b, min_busy=min_busy)
        us = float(reps.sum() / (len(reps) * n))
        hbm = s["dram_gbps"] * 1e3 * us if "dram_gbps" in s else float("nan")  # GB/s x us = 1e3 bytes
        if key == "all":
            r.update(s, hbm_per_dispatch=hbm)
        else:
            r[f"hbm_per_dispatch_{key}"] = hbm
            r[f"busy_windows_{key}"] = s["busy_windows"]
    return r
