"""Stage 1: every timing method on one kernel, in one process.

Inputs rotate over at least 1 GiB of independent sets (cold by construction). Blocks run in
order, each preceded by a marker dispatch (empty_kernel, grid 1), a synchronize and a short
idle, so a kernel trace of the process can be split by block (see s1_run.py):

  eager_events    N iterations of: start event, launch, stop event          (method 1)
  blocked_events  the same, queued behind the blocking kernel (chunks)       (method 3)
  eager_bulk      one event pair and the host clock around N plain launches
  graph           a graph of N dispatches, replayed R times, events around each replay
                  -> time per dispatch = replay time / N                     (method 2)
  graph_inner     events recorded inside the captured graph (if HIP allows it)
  wall_single     host clock around (launch, synchronize), M iterations      (cross-check A)
  slope           graphs of n = 1, 2, 4 ... N dispatches, R replays each: T(n) = a + b n

Methods 4 and 5 (kernel trace on eager and graph launches) are the same process run under
rocprofv3 --kernel-trace. With --kernel read_st the read kernel also records each workgroup's
start and end on the 100 MHz clock (cross-check B): per-dispatch span and the gap with no
waves running between consecutive dispatches.

Writes <out>/<tag>.json.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from timing_common import kernels
from timing_common.blocker import Blocker


def build(kernel, size, n_dispatch, min_bytes):
    """Returns (launch(j) callables over sets, info, n_sets, stamp_reader or None)."""
    if kernel == "read_st":
        nbytes = int(size * 2**20)
        n_sets = max(1, -(-min_bytes // nbytes))
        slots = -(-n_dispatch // n_sets)
        insts = [kernels.make_read_stamped(nbytes, slots) for _ in range(n_sets)]
        info = dict(insts[0][1])

        def make_launch(j):
            inst = insts[j % n_sets][0]
            slot = (j // n_sets) % slots
            return lambda: inst(slot)

        def stamps(n):
            """[n, 2] (first wave start, last wave end) in us, for dispatch j = 0..n-1."""
            out = np.zeros((n, 2))
            cpu = [i[1]["stamps"].cpu().numpy() for i in insts]
            for j in range(n):
                s = cpu[j % n_sets][(j // n_sets) % slots]
                out[j] = s[:, 0].min() * 0.01, s[:, 1].max() * 0.01
            return out

        launchers = [make_launch(j) for j in range(n_dispatch)]
        return launchers, info, n_sets, stamps
    sets, info, n_sets = kernels.make_rotating(kernel, size, min_bytes)
    launchers = [sets[j % n_sets] for j in range(n_dispatch)]
    return launchers, info, n_sets, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--size", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--replays", type=int, default=10)
    ap.add_argument("--wall-iters", type=int, default=200)
    ap.add_argument("--min-bytes", type=int, default=2**30)
    ap.add_argument("--idle", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    size = args.size if args.kernel in ("null", "nullw") else float(args.size)
    N = args.n
    L, info, n_sets, stamps = build(args.kernel, size, N, args.min_bytes)
    marker, _, _ = kernels.make_empty(1)
    blk = Blocker()
    for f in L[:n_sets]:
        f()
    marker()
    blk.block()
    blk.release()
    torch.cuda.synchronize()
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    res = dict(vars(args), **{k: v for k, v in info.items() if k not in ("tensors", "stamps")},
               n_sets=n_sets, blocks=[])

    def start_block(name, n_dispatches):
        torch.cuda.synchronize()
        time.sleep(args.idle)
        marker()
        torch.cuda.synchronize()
        res["blocks"].append(dict(name=name, dispatches=n_dispatches))
        return res["blocks"][-1]

    def per_iter(b, ev, n):
        b["event_us"] = [ev[2 * i].elapsed_time(ev[2 * i + 1]) * 1e3 for i in range(n)]
        b["event_start_us"] = [ev[0].elapsed_time(ev[2 * i]) * 1e3 for i in range(n)]

    def take_stamps(b, n):
        if stamps:
            s = stamps(n)
            b["stamp_span_us"] = list(s[:, 1] - s[:, 0])
            b["stamp_gap_us"] = [float("nan")] + list(s[1:, 0] - s[:-1, 1])

    # 1. eager, events per iteration
    b = start_block("eager_events", N)
    ev = [Ev() for _ in range(2 * N)]
    t0 = time.perf_counter()
    for i in range(N):
        ev[2 * i].record()
        L[i]()
        ev[2 * i + 1].record()
    torch.cuda.synchronize()
    b["host_total_us"] = (time.perf_counter() - t0) * 1e6
    per_iter(b, ev, N)
    take_stamps(b, N)

    # 3. blocked, events per iteration
    b = start_block("blocked_events", N)
    ev = [Ev() for _ in range(2 * N)]
    chunk, timeouts = 4096, 0
    t0 = time.perf_counter()
    for s0 in range(0, N, chunk):
        blk.block()
        for i in range(s0, min(N, s0 + chunk)):
            ev[2 * i].record()
            L[i]()
            ev[2 * i + 1].record()
        blk.release()
        torch.cuda.synchronize()
        timeouts += int(blk.timed_out())
    b["host_total_us"] = (time.perf_counter() - t0) * 1e6
    b["timeouts"] = timeouts
    per_iter(b, ev, N)
    take_stamps(b, N)

    # eager, one event pair around N launches
    b = start_block("eager_bulk", N)
    e0, e1 = Ev(), Ev()
    t0 = time.perf_counter()
    e0.record()
    for i in range(N):
        L[i]()
    e1.record()
    torch.cuda.synchronize()
    b["host_total_us"] = (time.perf_counter() - t0) * 1e6
    b["event_total_us"] = e0.elapsed_time(e1) * 1e3
    take_stamps(b, N)

    # 2. graph of N dispatches, events around each replay
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g):
        for i in range(N):
            L[i]()
    torch.cuda.synchronize()
    b = start_block("graph", N * args.replays)
    reps = [(Ev(), Ev()) for _ in range(args.replays)]
    t0 = time.perf_counter()
    for a, z in reps:
        a.record()
        g.replay()
        z.record()
    torch.cuda.synchronize()
    b["host_total_us"] = (time.perf_counter() - t0) * 1e6
    b["replay_us"] = [a.elapsed_time(z) * 1e3 for a, z in reps]
    b["replay_start_us"] = [reps[0][0].elapsed_time(a) * 1e3 for a, _ in reps]
    take_stamps(b, N)  # the last replay's stamps

    # events recorded inside the captured graph
    try:
        gi = torch.cuda.CUDAGraph()
        evi = [Ev() for _ in range(2 * N)]
        with torch.cuda.stream(s), torch.cuda.graph(gi):
            for i in range(N):
                evi[2 * i].record()
                L[i]()
                evi[2 * i + 1].record()
        torch.cuda.synchronize()
        b = start_block("graph_inner", N)
        gi.replay()
        torch.cuda.synchronize()
        per_iter(b, evi, N)
        take_stamps(b, N)
    except Exception as exc:  # noqa: BLE001 - record why HIP refused it
        torch.cuda.synchronize()
        res["graph_inner_error"] = f"{type(exc).__name__}: {exc}".splitlines()[0][:300]
        if res["blocks"][-1]["name"] == "graph_inner":
            res["blocks"][-1]["error"] = res["graph_inner_error"]

    # cross-check A: host clock around launch + synchronize
    M = min(args.wall_iters, N)
    b = start_block("wall_single", M)
    w = []
    for i in range(M):
        t0 = time.perf_counter()
        L[i]()
        torch.cuda.synchronize()
        w.append((time.perf_counter() - t0) * 1e6)
    b["wall_us"] = w
    take_stamps(b, M)

    # slope: graphs of n dispatches
    ns = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096) if n <= N]
    graphs = {}
    for n in ns:
        gn = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s), torch.cuda.graph(gn):
            for i in range(n):
                L[i]()
        graphs[n] = gn
    torch.cuda.synchronize()
    b = start_block("slope", sum(ns) * args.replays)
    b["ns"] = ns
    b["replay_us"] = {}
    for n in ns:
        reps = [(Ev(), Ev()) for _ in range(args.replays)]
        for a, z in reps:
            a.record()
            graphs[n].replay()
            z.record()
        torch.cuda.synchronize()
        b["replay_us"][str(n)] = [a.elapsed_time(z) * 1e3 for a, z in reps]

    torch.cuda.synchronize()
    marker()  # closes the last block in the trace
    torch.cuda.synchronize()
    res["under_rocprof"] = any(k.startswith("ROCPROF") for k in os.environ)
    with open(os.path.join(args.out, args.tag + ".json"), "w") as f:
        json.dump(res, f)
    print(f"{args.tag} done")


if __name__ == "__main__":
    main()
