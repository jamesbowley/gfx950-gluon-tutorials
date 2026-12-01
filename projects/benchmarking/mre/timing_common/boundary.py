"""Back-to-back graph replays with an event after every replay.

    r = run(g, seconds)          # r["us"][i]: span of replay i (us), r["end_s"][i]: its end (s)
    r = run_chain([(g1, 30), (g2, 20)])   # one graph after the other, no idle between them

The span of replay i is the time between the events after replays i-1 and i (the first one starts
at an event recorded before it), so consecutive spans tile the run with nothing left out. Each span
is its own elapsed_time: HIP returns the elapsed time as a float32 in ms, which over a 300 s run
would only resolve about 30 us; the ends are the float64 running sum of the spans.

At most max_inflight replays are queued ahead of the GPU: the host waits on the event of the
oldest one before queueing more, so the GPU never idles and the host never runs far ahead (the
host time when each wait returns maps event ends onto host monotonic time, the sampler's clock).
"""

import collections
import time

import numpy as np
import torch


def _ev():
    return torch.cuda.Event(enable_timing=True)


def run_chain(segments, max_inflight=4, stop=None):
    """segments: list of (graph, seconds of host time, or None with replays=) or
    (graph, None, replays). Segment k+1 is queued straight behind segment k.
    stop: optional callable on the list of us per replay so far (all segments); ends the run.
    Returns dict(us, end_s, seg, t0_ns, host_ns, replays, total_us)."""
    first = _ev()
    first.record()
    t0 = time.monotonic_ns()
    us, host, seg = [], [], []
    pend = collections.deque()
    prev = first
    n_total = 0
    t_seg = t0
    stopped = False
    for k, s in enumerate(segments):
        g, seconds = s[0], s[1]
        replays = s[2] if len(s) > 2 else None
        t_stop = t_seg + int(seconds * 1e9) if seconds is not None else None
        n = 0
        while not stopped:
            if replays is not None and n >= replays:
                break
            if t_stop is not None and time.monotonic_ns() >= t_stop:
                break
            if stop is not None and stop(us):
                stopped = True
                break
            g.replay()
            e = _ev()
            e.record()
            pend.append((prev, e, k))
            prev = e
            n += 1
            n_total += 1
            if len(pend) > max_inflight:
                a, z, kk = pend.popleft()
                z.synchronize()
                host.append(time.monotonic_ns())
                us.append(a.elapsed_time(z) * 1e3)
                seg.append(kk)
        t_seg = t_stop if t_stop is not None else time.monotonic_ns()
    while pend:
        a, z, kk = pend.popleft()
        z.synchronize()
        host.append(time.monotonic_ns())
        us.append(a.elapsed_time(z) * 1e3)
        seg.append(kk)
    us = np.array(us, dtype=np.float64)
    return dict(us=us, end_s=np.cumsum(us) / 1e6, seg=np.array(seg, dtype=np.int16), t0_ns=t0,
                host_ns=np.array(host, dtype=np.int64), replays=n_total, total_us=float(us.sum()))


def run(g, seconds, events=True, max_inflight=4, stop=None, replays=None):
    """Replay g for `seconds` of host time (or `replays` replays).

    events=False: no event per replay; one event pair around the whole run, and an untimed event
    every max_inflight * 16 replays only to keep the queue bounded."""
    if events:
        return run_chain([(g, seconds, replays)], max_inflight=max_inflight, stop=stop)
    first = _ev()
    first.record()
    t0 = time.monotonic_ns()
    t_stop = t0 + int(seconds * 1e9) if seconds is not None else None
    throttle = collections.deque()
    every = max_inflight * 16
    n = 0
    while (replays is None or n < replays) and (t_stop is None or time.monotonic_ns() < t_stop):
        g.replay()
        n += 1
        if n % every == 0:
            e = torch.cuda.Event()
            e.record()
            throttle.append(e)
            if len(throttle) > 1:
                throttle.popleft().synchronize()
    z = _ev()
    z.record()
    z.synchronize()
    total = first.elapsed_time(z) * 1e3
    return dict(us=np.array([]), end_s=np.array([]), seg=np.array([], dtype=np.int16), t0_ns=t0,
                host_ns=np.array([time.monotonic_ns()], dtype=np.int64), replays=n, total_us=total)
