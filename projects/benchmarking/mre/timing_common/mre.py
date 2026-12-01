"""Measurement shared by the small cache MREs (mre_*.py, ring_check.py).

    r = measure(launchers, nbytes, bdf)

The launchers are one period of the rotation, cycled in order. A graph of at least 4 ms and a whole
number of periods (graph_time.size_graph) is replayed untimed for `warmup` s, then for `seconds` s with
an event after every replay. Returns the time per dispatch (mean over the timed replays), HBM bytes
per dispatch over `nbytes` (the firmware's DRAM counter, 1 ms windows with every XCD busy), and the
replays that ran more than STALL_US (or 5 robust SDs of the replay times, if larger) longer than the
median: a kernel paused when a process attached to the GPUs, which also empties L2.
"""

import json
import os
import tempfile
import time

import numpy as np
import torch

from timing_common import pm_sampler as pm
from timing_common.graph_time import size_graph

STALL_US = 300.0


def measure(launchers, nbytes, bdf, warmup=0.3, seconds=1.0, min_graph_ms=4.0):
    g, n, _ = size_graph(list(launchers), min_graph_ms)
    t = time.monotonic()
    g.replay()
    torch.cuda.synchronize()
    replay_s = max(time.monotonic() - t, 1e-5)
    npz = os.path.join(tempfile.mkdtemp(prefix="mre_"), "pm.npz")
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    with pm.PmSampler(bdf, npz):
        for _ in range(max(1, round(warmup / replay_s))):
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
    rep = np.array([a.elapsed_time(b) * 1e3 for a, b in zip(evs, evs[1:])])
    summ = pm.summarize(pm.windows(pm.load(npz)), t0, t1, min_busy=95.0)
    os.remove(npz)
    med = float(np.median(rep))
    thr = max(STALL_US, 5 * 1.4826 * float(np.median(np.abs(rep - med))))
    r = dict(us=float(rep.sum() / (len(rep) * n)), dispatches_per_replay=n, replays=len(rep),
             replay_us=float(med), stalls=int((rep > med + thr).sum()), **summ)
    if "dram_gbps" in summ:
        r["hbm_over_d"] = summ["dram_gbps"] * 1e3 * r["us"] / nbytes
    return r


def warn_stalls(r, label=""):
    if r.get("stalls"):
        print(f"WARNING {label}: {r['stalls']} replay(s) more than {STALL_US:.0f} us long "
              "(a process attached to the GPUs; L2 was emptied)", flush=True)


def save(rows, out, name):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name)
    with open(path, "w") as f:
        json.dump(rows, f, indent=1)
    return path
