"""The timing recipe of kernel_timing.md as one function.

    us = graph_time(launch, warmup_ms=W, min_graph_ms=G)["us"]

1. estimate t, the time per kernel, from a graph of 5 launches, then once more from a graph of
   ceil(G / t) launches (the first estimate carries a replay's fixed cost over only 5 kernels)
2. capture a graph of n = ceil(G / t) launches (a multiple of the number of launchers, so a set of
   rotating inputs keeps its order)
3. warm up: replay it, untimed, for warmup_ms
4. replay it R times inside one event pair, R so the pair spans at least seconds
Time per kernel = event pair / (n R).

With stop=rule, step 4 records an event after every replay instead (timing_common.boundary) and
ends as soon as rule(us_per_replay) is true, or after seconds.
"""

import math

import numpy as np
import torch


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


def size_graph(launch, min_graph_ms=4.0):
    """Steps 1 and 2: (graph, n, t_estimate_us) with n launches spanning at least min_graph_ms."""
    launchers = list(launch) if isinstance(launch, (list, tuple)) else [launch]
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
    return g, n, t


def converged(us, rel_tol, window):
    """True when the mean of the last `window` values differs from the mean of the `window`
    before them by less than rel_tol (a fraction)."""
    if len(us) < 2 * window:
        return False
    a = float(np.mean(us[-2 * window:-window]))
    b = float(np.mean(us[-window:]))
    return abs(b / a - 1) < rel_tol


def graph_time(launch, warmup_ms=100.0, min_graph_ms=3.0, seconds=1.0, stop=None):
    """launch: a callable, or a list of them (rotating inputs, cycled in order).
    stop: None, or a callable on the list of us per replay so far."""
    g, n, t = size_graph(launch, min_graph_ms)
    replay_us = n * t
    for _ in range(math.ceil(warmup_ms * 1e3 / replay_us)):  # queued: no idle before the timed pair
        g.replay()
    if stop is None:
        R = max(1, math.ceil(seconds * 1e6 / replay_us))
        us = _time(g, R) / n
    else:
        from timing_common import boundary
        r = boundary.run(g, seconds, stop=stop)
        R = len(r["us"])
        us = float(np.mean(r["us"])) / n
    return dict(us=us, n=n, replays=R, t_estimate_us=t, warmup_ms=warmup_ms, min_graph_ms=min_graph_ms)
