"""The power limit on the power-bound GEMM (gemm_pb): from cold, and after short idle gaps.

For comparison with MI450X, where a kernel that starts below a power threshold runs above the
limit for its first tens of ms, and even a 1 ms gap brings that boost back.

Runs (one process each, stop_common.run_specs, resumable; the 1 ms firmware sampler throughout,
IDLE_S idle before and after):
  cold_r<i>     the rings are built, the GPU idles until its socket temperature stops falling
                (up to COOL_MAX_S), then FINE_S of fine graphs, COLD_S of the full graph and FINE_S
                of fine graphs (the steady reference)
  gap<g>_r<i>   HEAT_S of gemm_pb (its last REF_S as fine graphs: the pre-gap reference),
                synchronize, idle for g s, then PROBE_FINE_S of fine graphs and PROBE_FULL_S of the
                full graph. g = 0: the probe is queued straight behind the heating.
Full graph: one rotation period (32 dispatches, ~6 ms). Fine graphs: FINE_N dispatches each
(~0.75 ms); in order they cover one period, so the rotation holds across the switch. An event
follows every replay and every idle gap, so the spans tile the run.

--scale multiplies COLD_S, HEAT_S, PROBE_FULL_S and the gaps of 1 s or more (dry runs).

    HIP_VISIBLE_DEVICES=1 python3 power_limit.py                  # ~50 min -> results/stop/power_limit/
    HIP_VISIBLE_DEVICES=1 python3 power_limit.py --scale 0.05 --cool-max 0 --reps-scale 0.34 --out /tmp/pl_test
    python3 power_limit.py --summary
    python3 power_limit.py --existing     # the same analysis of the stop/long and stop/cooldown runs
"""

import argparse
import collections
import glob
import json
import math
import os
import random
import time

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "power_limit")
KERNEL = "gemm_pb"
FLOP = 2 * 4096 * 4096 * 8192
FINE_N = 4
FINE_S = 2.0
COLD_S = 300.0
COLD_REPS = 2
COOL_MAX_S = 300.0
HEAT_S = 30.0
REF_S = 1.0
PROBE_FINE_S = 1.0
PROBE_FULL_S = 4.0
GAPS = [0.0, 1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 8e-3, 10e-3, 20e-3, 50e-3, 0.1, 1.0, 60.0]
GAP_REPS = 3
IDLE_S = 1.0
MAX_INFLIGHT = 16
DEEP_MHZ = 1800      # the deep idle state reads ~503 MHz (PMFW 04.86.11) or ~1,405 MHz (04.86.18); the
                     # shallow one (the first ~5 s after work) 2,400
DEEP_HOLD_S = 1.0
DEEP_MAX_S = 300.0
HIGH_IDLE_S = 2.0    # cold_high: idle this long after an empty kernel, inside the shallow state
COLD_DEEP_REPS = 3
COLD_HIGH_REPS = 2
# light loads for the filled gaps: gemm_pb's kernel at M = 4096, K = 8192 and a smaller N, so it runs
# 16 N / 256 of gemm_pb's 256 tiles (one per CU); N for each target power from --calibrate
CAL_N = [256, 512, 768, 1024, 1536, 2048, 2560, 3072]
CAL_HEAT_S = 5.0
CAL_S = 1.5
FILL_S = 0.05
FILLS = {600: 512, 900: 1280, 1200: 2048}   # target W -> N (calibrate.md: 631, ~920, 1,147 W; limiter off)
FILL_REPS = 3
ROLL_MS = (28, 100)
BINS_MS = [(0, 5), (5, 20), (20, 100), (100, 1000)]


# ---------------------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------------------
def clock_reader(bdf):
    """read() -> (AccumulationCounter, GfxclkFrequencyAcc per XCD) from the metrics table."""
    path = f"/sys/bus/pci/devices/{bdf}/pm_metrics"

    def read():
        with open(path, "rb") as f:
            t = sc.pm.decode(f.read(sc.pm.READ_BYTES))
        return t["AccumulationCounter"], np.array(t["GfxclkFrequencyAcc"], dtype=np.float64)
    return read


def wait_deep_idle(bdf, below=DEEP_MHZ, hold_s=DEEP_HOLD_S, max_s=DEEP_MAX_S, poll_s=0.02):
    """Wait until the clock (mean of the XCDs) has stayed below `below` MHz for hold_s. Returns
    dict(reached, waited_s, wakes): wakes counts returns from below to above during the wait."""
    read = clock_reader(bdf)
    t0 = time.monotonic()
    c0, a0 = read()
    since, wakes, low_prev = None, 0, False
    while True:
        time.sleep(poll_s)
        c1, a1 = read()
        if c1 == c0:
            continue
        clk = float(((a1 - a0) / sc.pm.FIX / (c1 - c0)).mean())
        c0, a0 = c1, a1
        now = time.monotonic()
        low = clk < below
        if low and since is None:
            since = now
        if not low:
            wakes += low_prev
            since = None
        low_prev = low
        if since is not None and now - since >= hold_s:
            return dict(reached=True, waited_s=now - t0, wakes=int(wakes))
        if now - t0 > max_s:
            return dict(reached=False, waited_s=now - t0, wakes=int(wakes))


def chain(ops, max_inflight=MAX_INFLIGHT, *, audit_queue=False):
    """ops: dict(kind="run", graphs, seconds) replays the graphs in turn for `seconds` of host time,
    ending on a whole turn; dict(kind="idle", seconds) waits for the GPU, then sleeps. An event
    follows every replay and every idle, so the spans (us) tile the chain; seg: op of each span.
    Optional busy: 1 if the previous replay was unfinished before submission, 0 if finished,
    -1 for the first replay, the idle interval and the first replay after idle."""
    import torch
    ev = lambda: torch.cuda.Event(enable_timing=True)
    prev = ev()
    prev.record()
    t0 = time.monotonic_ns()
    us, seg, host = [], [], []
    pend = collections.deque()
    idle_host_s = {}
    busy = []
    after_replay = False

    def drain(keep):
        while len(pend) > keep:
            a, z, k = pend.popleft()
            z.synchronize()
            host.append(time.monotonic_ns())
            us.append(a.elapsed_time(z) * 1e3)
            seg.append(k)

    for k, op in enumerate(ops):
        if op["kind"] == "idle":
            drain(0)
            t = time.monotonic_ns()
            time.sleep(op["seconds"])
            e = ev()
            e.record()
            idle_host_s[k] = (time.monotonic_ns() - t) / 1e9
            pend.append((prev, e, k))
            prev = e
            if audit_queue:
                busy.append(-1)
                after_replay = False
            continue
        gs = op["graphs"]
        reps = op.get("replays")
        t_stop = time.monotonic_ns() + int(op.get("seconds", 0) * 1e9)
        i = 0
        while i == 0 or i % len(gs) or (i < reps if reps else time.monotonic_ns() < t_stop):
            if audit_queue:
                busy.append(int(not prev.query()) if after_replay else -1)
                after_replay = True
            gs[i % len(gs)].replay()
            e = ev()
            e.record()
            pend.append((prev, e, k))
            prev = e
            i += 1
            drain(max_inflight)
    drain(0)
    result = dict(us=np.array(us), seg=np.array(seg, dtype=np.int32), t0_ns=t0,
                  host_ns=np.array(host, dtype=np.int64), idle_host_s=idle_host_s)
    if audit_queue:
        result["busy"] = np.array(busy, dtype=np.int8)
    return result


_KEEP = []  # the launchers hold the tensors their graphs use


def light_graph(N):
    """(graph, dispatches per replay, us per dispatch estimate, info) of the light load at N."""
    from timing_common import rotation
    launchers, info = rotation.build(dict(kind="gemm", M=4096, N=N, K=8192, tile=(256, 256)), seed=7)
    g, n, t = sc.graph(launchers)
    _KEEP.append(launchers)
    return g, n, t, dict(N=N, tiles=16 * N // 256, period=info["period"])


def worker(spec):
    import torch
    from timing_common import graph_time
    out, tag, scale = spec["out"], spec["tag"], spec["scale"]
    launchers, info = sc.build(KERNEL, seed=spec["rep"])
    g, n, t = sc.graph(launchers)
    k = len(launchers)
    assert n % k == 0 and k % FINE_N == 0, (n, k)
    fine = [graph_time._graph(launchers[i:i + FINE_N], FINE_N) for i in range(0, k, FINE_N)]
    torch.cuda.synchronize()
    full = lambda name, s: dict(name=name, kind="run", graphs=[g], seconds=s, n=n)
    fin = lambda name, s: dict(name=name, kind="run", graphs=fine, seconds=s, n=FINE_N)
    meta = dict(spec, info=info, n_full=n, us_estimate=t, fine_n=FINE_N)
    if spec["kind"] == "calibrate":
        ops = [full("heat", CAL_HEAT_S * scale)]
        for N in CAL_N:
            lg, ln, lt, _ = light_graph(N)
            ops.append(dict(name=f"light{N}", kind="run", graphs=[lg], seconds=CAL_S, n=ln))
    elif spec["kind"] == "cold":
        ops = [fin("fine_start", FINE_S), full("full", COLD_S * scale), fin("ref", FINE_S)]
    else:
        gap = spec["gap"] * (scale if spec["gap"] >= 1 else 1.0)
        ops = [full("heat", HEAT_S * scale - REF_S), fin("ref", REF_S)]
        if spec["kind"] == "fill":
            lg, ln, lt, linfo = light_graph(spec["fill_n"])
            meta.update(fill_info=linfo, fill_us_estimate=lt)
            ops.append(dict(name="fill", kind="run", graphs=[lg], replays=max(1, math.ceil(FILL_S * 1e6 / (ln * lt))),
                            n=ln))
        elif gap > 0:
            ops.append(dict(name="idle", kind="idle", seconds=gap, n=0))
        ops += [fin("probe_fine", PROBE_FINE_S), full("probe_full", PROBE_FULL_S * scale)]
    meta["ops"] = [{k_: v for k_, v in o.items() if k_ != "graphs"} for o in ops]
    if spec.get("cool_max_s"):
        meta["cooling"] = sc.cool_down(spec["bdf"], max_s=spec["cool_max_s"])
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(IDLE_S)
        if spec.get("idle_state") == "deep":
            meta["deep_wait"] = wait_deep_idle(spec["bdf"])
        elif spec.get("idle_state") == "high":
            from timing_common import kernels
            e, _, _ = kernels.make_empty()
            e()
            torch.cuda.synchronize()
            time.sleep(HIGH_IDLE_S)
        r = chain(ops)
        time.sleep(IDLE_S)
    np.savez_compressed(os.path.join(out, f"{tag}_spans.npz"), us=r["us"], seg=r["seg"],
                        start_offset_s=(r["t0_ns"] - rec.t_ref_ns) / 1e9, host_s=(r["host_ns"] - rec.t_ref_ns) / 1e9)
    meta.update(spans=len(r["us"]), idle_host_s={str(k_): v for k_, v in r["idle_host_s"].items()}, env=sc.environment())
    sc.save_json(os.path.join(out, tag + ".json"), meta)


def describe(m):
    cool = f", cooled {m['cooling']['cool_s']:.0f} s to {m['cooling']['end_c']:.1f} C" if m.get("cooling") else ""
    if m.get("deep_wait"):
        d = m["deep_wait"]
        cool += f", deep idle {'after' if d['reached'] else 'NOT reached in'} {d['waited_s']:.1f} s ({d['wakes']} wakes)"
    what = dict(cold=f"cold, {m.get('idle_state', 'any')} idle", calibrate="calibration",
                fill=f"fill {m.get('fill_w')} W").get(m["kind"], f"gap {m.get('gap', 0):g} s")
    return f"{what}: {m['spans']} spans{cool}"


def specs_for(reps_scale, scale, cool_max_s, fills=None):
    n = lambda k: max(1, round(k * reps_scale))
    specs = [dict(tag=f"cold_{s}_r{r}", kind="cold", idle_state=s, rep=r, scale=scale, cool_max_s=cool_max_s)
             for r in range(max(n(COLD_DEEP_REPS), n(COLD_HIGH_REPS))) for s in ("deep", "high")
             if r < n(dict(deep=COLD_DEEP_REPS, high=COLD_HIGH_REPS)[s])]
    for rep in range(n(GAP_REPS)):
        block = [dict(tag=f"gap{g:g}_r{rep}", kind="gap", gap=g, rep=rep, scale=scale) for g in GAPS]
        block += [dict(tag=f"fill{w}W_r{rep}", kind="fill", fill_w=w, fill_n=N, gap=FILL_S, rep=rep, scale=scale)
                  for w, N in (fills or {}).items() if rep < n(FILL_REPS)]
        random.Random(2718 + rep).shuffle(block)
        specs += block
    return specs


def calibration(out):
    m = json.load(open(os.path.join(out, "calibrate.json")))
    p = sc.load_pm(os.path.join(out, "calibrate_pm.npz"))
    z = np.load(os.path.join(out, "calibrate_spans.npz"))
    end = np.cumsum(z["us"]) / 1e6 + float(z["start_offset_s"])
    rows = []
    for k, op in enumerate(m["ops"]):
        s = z["seg"] == k
        a, b = end[s][0] - z["us"][s][0] / 1e6, end[s][-1]
        a = max(a, b - 0.75)
        w = (p["t_s"] >= a) & (p["t_s"] <= b)
        rows.append(dict(name=op["name"], tiles=16 * int(op["name"][5:]) // 256 if op["name"].startswith("light") else 256,
                         w=float(p["socket_w"][w].mean()), clk=float(p["clk_mhz"][w].mean()),
                         ppt=float(p["ppt_frac"][w].mean()), us=float(z["us"][s][-20:].mean() / op["n"])))
    L = ["# Light loads for the filled gaps (last 0.75 s of each 1.5 s segment, after 5 s of gemm_pb)", ""]
    L += sc.md_table(["load", "tiles (of 256 CUs)", "socket W", "clock MHz", "limiter", "us per dispatch"],
                     [[r["name"], r["tiles"], f"{r['w']:.0f}", f"{r['clk']:.0f}", f"{r['ppt']:.2f}", f"{r['us']:.1f}"]
                      for r in rows])
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "calibrate.md"), "w").write(txt)
    print(txt)
    return rows


# ---------------------------------------------------------------------------------------
# views: one run as the plots and tables need it, from this script's runs or the older ones
# ---------------------------------------------------------------------------------------
def _view(tag, p, start, end, us, n, t_zero, ref_us, idle, end_s, kind, gap, source, phases):
    """start/end: s since t_ref per span; us per dispatch (NaN for an idle span); n dispatches
    per span. t_zero: the first measured dispatch (cold) or the probe's (gap). idle: (a, b) or
    None. phases: (label, a, b) in s since t_zero for the power table. ref_span: the reference of
    each span's graph size (view_own: fine and full graphs differ by the cost of the events
    between replays, ~0.4%); ref_us is the fine graphs'."""
    return dict(tag=tag, p=p, start=start, end=end, us=us, n=n, t_zero=t_zero, ref_us=ref_us, idle=idle,
                end_s=end_s, kind=kind, gap=gap, source=source, phases=phases, ref_span=np.full(len(us), ref_us),
                ref_full_us=ref_us)


def _set_full_ref(v, full, level):
    """Spans of the full graph (mask full) are compared with `level` (mask of the spans that give it)."""
    v["ref_full_us"] = float((v["us"][level] * v["n"][level]).sum() / v["n"][level].sum())
    v["ref_span"] = np.where(full, v["ref_full_us"], v["ref_us"])
    return v


def _cold_phases(T):
    return [("0-20 ms", 0, 0.02), ("20-100 ms", 0.02, 0.1), ("0.1-1 s", 0.1, 1), ("1-10 s", 1, 10),
            ("10 s-end", 10, T)]


def _gap_phases(idle_s, T):
    return [("heat, last 10 s", -idle_s - 10, -idle_s), ("0-20 ms", 0, 0.02), ("20-100 ms", 0.02, 0.1),
            ("0.1-1 s", 0.1, 1), ("1 s-end", 1, T)]


def view_own(out, tag):
    m = json.load(open(os.path.join(out, tag + ".json")))
    z = np.load(os.path.join(out, tag + "_spans.npz"))
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    span = z["us"]
    end = np.cumsum(span) / 1e6 + float(z["start_offset_s"])
    start = end - span / 1e6
    ops = m["ops"]
    names = np.array([ops[s]["name"] for s in z["seg"]])
    n = np.array([ops[s]["n"] for s in z["seg"]], dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        us = np.where((n > 0) & (names != "fill"), span / n, np.nan)  # the fill is another kernel
    ref = names == "ref"
    ref_us = float(span[ref].sum() / n[ref].sum())
    full = (n == m["n_full"]) & (names != "fill")
    if m["kind"] == "cold":
        t_zero = float(start[0])
        v = _view(tag, p, start, end, us, n, t_zero, ref_us, None, float(end[-1]), "cold", None, "power_limit",
                  _cold_phases(float(end[-1]) - t_zero))
        v["idle_state"] = m.get("idle_state", "any")
        f_end = end[names == "full"][-1]
        return _set_full_ref(v, full, (names == "full") & (end > f_end - sc.STEADY_S))
    probe = np.flatnonzero(names == "probe_fine")[0]
    t_zero = float(start[probe])
    idl = np.flatnonzero(names == "idle")
    idle = (float(start[idl[0]]), float(end[idl[0]])) if len(idl) else None
    idle_s = idle[1] - idle[0] if idle else 0.0
    v = _view(tag, p, start, end, us, n, t_zero, ref_us, idle, float(end[-1]), m["kind"], m["gap"], "power_limit",
              _gap_phases(idle_s, float(end[-1]) - t_zero))
    v["idle_s"] = idle_s
    if m["kind"] == "fill":
        f = names == "fill"
        v.update(fill=(float(start[f][0]), float(end[f][-1])), fill_w=m["fill_w"], fill_n=m["fill_n"])
    h_end = end[names == "heat"][-1]
    return _set_full_ref(v, full, (names == "heat") & (end > h_end - 5.0))


def view_long(out, tag):
    m, r = sc.load_replays(out, tag)
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    t_zero = float(r["start_s"][0])
    n = np.full(len(r["us"]), float(m["n"]))
    end_s = float(r["end_s"][-1])
    return _view(tag, p, r["start_s"], r["end_s"], r["us"], n, t_zero, sc.steady(r), None, end_s, "cold", None,
                 "stop/long", _cold_phases(end_s - t_zero))


def view_cooldown(out, tag):
    m, h = sc.load_replays(out, tag, "heat")
    _, r = sc.load_replays(out, tag, "reentry")
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    T = sc.duration(h)
    ref = sc.mean_between(h, T - 10.0, T)
    t_zero = float(r["start_s"][0])
    idle = (float(h["end_s"][-1]), t_zero) if m["gap_s"] > 0 else None
    cat = lambda k: np.concatenate([h[k], r[k]])
    n = np.full(len(h["us"]) + len(r["us"]), float(m["n"]))
    end_s = float(r["end_s"][-1])
    v = _view(tag, p, cat("start_s"), cat("end_s"), cat("us"), n, t_zero, ref, idle, end_s, "gap", m["gap"],
              "stop/cooldown", _gap_phases(t_zero - idle[0] if idle else 0.0, end_s - t_zero))
    v["idle_s"] = t_zero - idle[0] if idle else 0.0
    return v


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def rolling_w(p, ms):
    """Mean socket power over the last `ms` ticks (1 ms each) at the end of every window; NaN for the
    first ms - 1 windows."""
    k = p["ticks"].astype(np.float64)
    cE = np.r_[0, np.cumsum(p["socket_w"] * k)]
    cT = np.r_[0, np.cumsum(k)]
    j = np.searchsorted(cT, cT[1:] - ms, side="right") - 1
    out = np.full(len(k), np.nan)
    ok = j >= 0
    i = np.flatnonzero(ok)
    out[ok] = (cE[i + 1] - cE[j[ok]]) / (cT[i + 1] - cT[j[ok]])
    return out


def window_mid(p):
    return p["t_s"] - p["ticks"] * 0.5e-3


def limiter_engage_ms(v):
    """(ms from t_zero to the end of the first window with the limiter on, whether it was still on in
    the last window that ends before t_zero, i.e. never switched off)."""
    p = v["p"]
    t = p["t_s"] - v["t_zero"]
    on = p["ppt_frac"] > 0
    after = np.flatnonzero((t >= 0) & on)
    before = np.flatnonzero(t < 0)
    at_start = bool(on[before[-1]]) if len(before) else False
    return (float(t[after[0]] * 1e3) if len(after) else float("nan")), at_start


def limiter_off_in_gap_ms(v):
    if not v["idle"]:
        return 0.0
    p = v["p"]
    s = (window_mid(p) >= v["idle"][0]) & (window_mid(p) <= v["idle"][1])
    return float((p["ppt_frac"][s] == 0).sum() * 1.0)


def clock_drop(v):
    """Clock (mean of the XCDs) at the start (the highest in the first 5 ms), its lowest from then to
    50 ms, when that is and when 90% of the drop had happened (ms since t_zero); only
    windows with every XCD busy, so the climb out of a deep idle (~500 MHz) is not counted as the drop. idle_clk:
    the clock over the last 50 ms before t_zero that were idle (NaN with no gap)."""
    p = v["p"]
    t = window_mid(p) - v["t_zero"]
    c = p["clk_mhz"].mean(axis=1)
    busy = p["busy_min"] >= 99
    idle_from = -0.05 if v["kind"] == "cold" else (-min(v.get("idle_s", 0.0), 0.05) if v["idle"] else 0.0)
    si = (t >= idle_from + 0.0005) & (t < -0.0005)
    idle_clk = float(c[si].mean()) if si.any() else float("nan")
    s0 = busy & (t >= 0) & (t < 0.005)
    s1 = busy & (t >= 0) & (t < 0.05)
    if not s0.any() or not s1.any():
        return dict(c0=float("nan"), cmin=float("nan"), t_min_ms=float("nan"), t90_ms=float("nan"), idle_clk=idle_clk)
    i0 = np.flatnonzero(s0)
    ipk = i0[np.argmax(c[i0])]
    c0 = float(c[ipk])
    i1 = np.flatnonzero(s1 & (np.arange(len(c)) >= ipk))
    imin = i1[np.argmin(c[i1])]
    cmin = float(c[imin])
    t90 = float("nan")
    if c0 - cmin >= 200:  # below that it is the clock's jitter at the limit, not a drop
        hit = i1[c[i1] <= c0 - 0.9 * (c0 - cmin)]
        t90 = float(t[hit[0]] * 1e3)
    return dict(c0=c0, cmin=cmin, t_min_ms=float(t[imin] * 1e3), t90_ms=t90, idle_clk=idle_clk)


def faster_pct(v, a, b):
    """Throughput over the replays with their midpoint in [a, b) s since t_zero, against the
    reference of their graph size (% faster)."""
    mid = (v["start"] + v["end"]) / 2 - v["t_zero"]
    s = (mid >= a) & (mid < b) & np.isfinite(v["us"])
    if not s.any():
        return float("nan")
    return 100 * ((v["ref_span"][s] * v["n"][s]).sum() / (v["us"][s] * v["n"][s]).sum() - 1)


def net_ms(v, a=0.0, b=1.0):
    """Time lost (+) or gained (-) against the reference by the dispatches starting in [a, b) s
    since t_zero, ms."""
    st = v["start"] - v["t_zero"]
    s = (st >= a) & (st < b) & np.isfinite(v["us"])
    return float(((v["us"][s] - v["ref_span"][s]) * v["n"][s]).sum() / 1e3)


def socket_c_at_start(v):
    p = v["p"]
    s = (p["t_s"] <= v["t_zero"]) & (p["t_s"] > v["t_zero"] - 0.05)
    return float(p["socket_c"][s].mean()) if s.any() else float("nan")


def power_phases(v):
    p = v["p"]
    t = p["t_s"] - v["t_zero"]
    rolls = {ms: rolling_w(p, ms) for ms in ROLL_MS}
    lim = p["limit_w"]
    rows = []
    for label, a, b in v["phases"]:
        s = (t >= a) & (t < b)
        if s.sum() < 2:
            continue
        w = p["socket_w"][s]
        row = dict(phase=label, windows=int(s.sum()), mean_w=float(w.mean()), max_w=float(w.max()),
                   over_pct=float(100 * np.mean(w > lim[s])), limit_w=float(np.median(lim[s])),
                   smoothed_max_w=float(p["socket_power_smoothed_w"][s].max()),
                   ppt=float(p["ppt_frac"][s].mean()))
        for ms, r in rolls.items():
            x = r[s]
            row[f"roll{ms}_max_w"] = float(np.nanmax(x)) if np.isfinite(x).any() else float("nan")
        rows.append(row)
    return rows


def run_row(v):
    eng, at_start = limiter_engage_ms(v)
    row = dict(tag=v["tag"], kind=v["kind"], gap=v["gap"], idle_s=v.get("idle_s", float("nan")),
               ref_us=v["ref_us"], ref_full_us=v["ref_full_us"], ref_tflops=FLOP / (v["ref_full_us"] * 1e-6) / 1e12,
               socket_c=socket_c_at_start(v), engage_ms=eng, on_at_start=at_start,
               off_in_gap_ms=limiter_off_in_gap_ms(v), net_1s_ms=net_ms(v), net_100ms_ms=net_ms(v, 0, 0.1),
               bins=[faster_pct(v, a / 1e3, b / 1e3) for a, b in BINS_MS],
               first_us=float(v["us"][np.flatnonzero(v["start"] >= v["t_zero"] - 1e-9)[0]]),
               power=power_phases(v), pre_w=pre_power(v), label=label(v), **clock_drop(v))
    if v["kind"] == "cold":
        row["later"] = [faster_pct(v, 1, 10), faster_pct(v, 10, 60)]
        row["idle_state"] = v.get("idle_state", "any")
    if v.get("fill"):
        p = v["p"]
        s = (window_mid(p) >= v["fill"][0] + 0.005) & (window_mid(p) <= v["fill"][1])
        row.update(fill_w=v["fill_w"], fill_meas_w=float(p["socket_w"][s].mean()),
                   fill_clk=float(p["clk_mhz"][s].mean()), fill_ppt=float(p["ppt_frac"][s].mean()),
                   fill_ms=(v["fill"][1] - v["fill"][0]) * 1e3)
    return row


PRE_MS = (5, 10, 20)


def pre_power(v):
    """Mean socket power over the last 5, 10 and 20 ms before t_zero (W)."""
    p = v["p"]
    i = np.flatnonzero(p["t_s"] <= v["t_zero"])
    return {str(ms): (float(rolling_w(p, ms)[i[-1]]) if len(i) else float("nan")) for ms in PRE_MS}


def label(v):
    if v["kind"] == "fill":
        return f"{FILL_S * 1e3:g} ms of a light load, {v['fill_w']} W"
    if v["kind"] == "cold":
        return f"cold, {v.get('idle_state', 'any')} idle"
    return _gl(v["gap"])


# ---------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------
GREY, RED, BLUE, GREEN = "0.55", "tab:red", "tab:blue", "tab:green"


def _ticks(ax, t, on, lo, hi):
    """Black ticks along the bottom of ax where the limiter is on (one per 1 ms window); merged into
    bars when there are too many to draw."""
    import matplotlib.transforms as mt
    tr = mt.blended_transform_factory(ax.transData, ax.transAxes)
    s = (t >= lo) & (t <= hi)
    t, on = t[s], on[s]
    if len(t) <= 3000:
        ax.vlines(t[on], 0.015, 0.06, transform=tr, color="k", lw=0.8, label="limiter on (firmware tick at the power limit)")
        return
    edges = np.diff(np.r_[0, on.astype(np.int8), 0])
    a, b = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    ax.broken_barh([(t[i] - 0.0005, t[j] - t[i] + 0.001) for i, j in zip(a, b)], (0.015, 0.045), transform=tr,
                   color="k", label="limiter on (firmware tick at the power limit)")


def _shade(ax, v, info, scale):
    if v["idle"]:
        ax.axvspan((v["idle"][0] - v["t_zero"]) * scale, (v["idle"][1] - v["t_zero"]) * scale, color="0.85", lw=0,
                   label="idle gap")
    if v.get("fill"):
        ax.axvspan((v["fill"][0] - v["t_zero"]) * scale, (v["fill"][1] - v["t_zero"]) * scale, color="tab:cyan",
                   alpha=0.2, lw=0, label="light load")
    eng, t90 = info["engage_ms"], info["t90_ms"]
    if np.isfinite(eng) and not info["on_at_start"]:
        ax.axvspan(0, eng / 1e3 * scale, color="gold", alpha=0.35, lw=0, label="until the limiter engages")
    if np.isfinite(t90):
        a = eng if (np.isfinite(eng) and not info["on_at_start"]) else 0.0
        if t90 > a:
            ax.axvspan(a / 1e3 * scale, t90 / 1e3 * scale, color="orange", alpha=0.15, lw=0,
                       label="the clock is pulled down (90% of its drop)")


def draw(axs, v, info, lo, hi, unit="s", bin_s=None, legend=True, roll_ms=ROLL_MS[0]):
    """Power, clock and TFLOPS for one run over [lo, hi] s since t_zero, in axs[0..2]; with two axes,
    power and TFLOPS only. roll_ms: the rolling mean drawn in red."""
    scale = dict(s=1.0, ms=1e3)[unit]
    p = v["p"]
    tm = (window_mid(p) - v["t_zero"])
    te = (p["t_s"] - v["t_zero"])
    s = (te >= lo - 0.002) & (tm <= hi + 0.002)
    ax = axs[0]
    _shade(ax, v, info, scale)
    ax.plot(tm[s] * scale, p["socket_w"][s], color=GREY, lw=0.5, label="socket power (1 ms)")
    rr = rolling_w(p, roll_ms)
    ax.plot(te[s] * scale, rr[s], color=RED, lw=1.3, label=f"{roll_ms} ms average")
    ax.plot(te[s] * scale, p["socket_power_smoothed_w"][s], color=BLUE, lw=1.3,
            label="firmware smoothed power (SocketPower, ~100 ms)")
    lim = float(np.median(p["limit_w"]))
    ax.axhline(lim, color="k", ls="--", lw=0.9, label=f"power limit ({lim:.0f} W)")
    y = p["socket_w"][s]
    ax.set_ylim(min(y.min(), lim) - 0.12 * (max(y.max(), lim) - min(y.min(), lim)), max(y.max(), lim) * 1.03)
    _ticks(ax, tm * scale, p["ppt_frac"] > 0, lo * scale, hi * scale)
    ax.set_ylabel("socket power (W)")
    if legend:
        ax.legend(fontsize=6.5, ncol=2, loc="upper right")
    if len(axs) == 3:
        ax = axs[1]
        _shade(ax, v, info, scale)
        c = p["clk_mhz"]
        ax.plot(tm[s] * scale, c[s].mean(axis=1), color="tab:purple", lw=1.0, label="mean of the 8 XCDs")
        ax.plot(tm[s] * scale, c[s].min(axis=1), color="tab:purple", lw=0.5, alpha=0.5, label="slowest XCD")
        ax.set_ylabel("clock (MHz, 1 ms)")
        if legend:
            ax.legend(handles=ax.get_lines()[:2], fontsize=6.5, loc="upper right")
    ax = axs[-1]
    _shade(ax, v, info, scale)
    mid = (v["start"] + v["end"]) / 2 - v["t_zero"]
    ok = np.isfinite(v["us"]) & (mid >= lo) & (mid <= hi)
    tf = FLOP / (v["us"] * 1e-6) / 1e12
    ref_tf = FLOP / ((v["ref_us"] if hi <= 1 else v["ref_full_us"]) * 1e-6) / 1e12  # the graph size the view mostly holds
    if bin_s == "replay":  # every replay, not joined across a gap or fill
        for side in (mid < 0, mid >= 0):
            k = ok & side
            ax.plot(mid[k] * scale, tf[k], "-o", color=GREEN, ms=3, lw=0.9)
    else:
        if bin_s is None:
            ax.plot(mid[ok] * scale, tf[ok], ".", color=GREEN, ms=1.5, alpha=0.4)
            bin_s = 0.005
        edges = np.arange(lo, hi + bin_s, bin_s)
        idx = np.digitize(mid[ok], edges) - 1
        wsum = np.bincount(idx, weights=(v["us"] * v["n"])[ok], minlength=len(edges))[:len(edges) - 1]
        nsum = np.bincount(idx, weights=v["n"][ok], minlength=len(edges))[:len(edges) - 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            tb = np.where(nsum > 0, FLOP / (wsum / nsum * 1e-6) / 1e12, np.nan)
        ax.plot((edges[:-1] + bin_s / 2) * scale, tb, "-o", color=GREEN, ms=2, lw=0.9)
    ax.axhline(ref_tf, color="k", ls="--", lw=0.8)
    ax.set_ylabel("TFLOPS")
    lo_y, hi_y = ax.get_ylim()
    ax2 = ax.twinx()
    ax2.set_ylim(100 * (lo_y / ref_tf - 1), 100 * (hi_y / ref_tf - 1))
    ax2.set_ylabel("faster than steady state (%)" if v["kind"] == "cold" else "faster than before the gap (%)")
    for a in axs:
        a.set_xlim(lo * scale, hi * scale)
        a.grid(alpha=0.3)
    axs[-1].set_xlabel(f"time since the {'first dispatch' if v['kind'] == 'cold' else 'probe’s first dispatch'} ({unit})")


def _gl(g):
    return "no gap" if g == 0 else (f"{g * 1e3:g} ms" if g < 1 else f"{g:g} s")


def title(v, info):
    eng = "the limiter is already on at the start" if info["on_at_start"] else (
        f"the limiter engages at {info['engage_ms']:.0f} ms" if np.isfinite(info["engage_ms"]) else "the limiter never engages")
    clk = (f"clock {info['c0']:.0f} to {info['cmin']:.0f} MHz, 90% of the drop by {info['t90_ms']:.0f} ms"
           if np.isfinite(info["t90_ms"]) else f"clock {info['c0']:.0f} MHz, no drop")
    head = (f"{v['tag']} ({v['source']}): from cold" if v["kind"] == "cold" else
            f"{v['tag']} ({v['source']}): after the heating, {label(v)}"
            + (f" (measured {v['idle_s'] * 1e3:.2f} ms)" if v["idle"] and v["idle_s"] < 1 else "")
            + (f" (measured {info['fill_meas_w']:.0f} W at {info['fill_clk']:.0f} MHz, cyan)" if v.get("fill") else ""))
    idle = f", idle clock {info['idle_clk']:.0f} MHz" if np.isfinite(info["idle_clk"]) else ""
    return f"{head}; socket {info['socket_c']:.1f} C at the start{idle}\n{eng}; {clk}"


def fig_cold(v, info, path):
    import matplotlib.pyplot as plt
    T = v["end_s"] - v["t_zero"]
    cols = [(-0.05, 0.3, "ms", None), (-0.5, 10.0, "s", 0.05), (-2.0, T, "s", 1.0)]
    fig, axs = plt.subplots(3, 3, figsize=(20, 10), sharex="col", gridspec_kw=dict(height_ratios=[2.2, 1, 1.4]))
    for j, (lo, hi, unit, b) in enumerate(cols):
        draw(axs[:, j], v, info, lo, hi, unit, bin_s=b, legend=j == 0)
        axs[0, j].set_title(f"{lo:g} to {hi:.3g} s" + (" (TFLOPS: 5 ms means, dots: each replay)" if b is None
                                                        else f" (TFLOPS: {b * 1e3:g} ms means)"), fontsize=9)
    fig.suptitle(title(v, info), fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_gaps(vs, infos, path, lo=-0.06, hi=0.3):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, len(vs), figsize=(11 * len(vs), 8), sharex="col", squeeze=False,
                            gridspec_kw=dict(height_ratios=[2.2, 1, 1.4]))
    for i, (v, info) in enumerate(zip(vs, infos)):
        draw(axs[:, i], v, info, lo, hi, "s", legend=i == 0)
        axs[0, i].set_title(title(v, info), fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


PAIR_GAPS = [1e-3, 2e-3, 5e-3, 10e-3, 20e-3, 60.0]


def pair_title(v, info, roll_ms):
    eng = ("the limiter stays on" if info["on_at_start"] else f"the limiter engages at {info['engage_ms']:.0f} ms"
           if np.isfinite(info["engage_ms"]) else "the limiter never engages")
    clk = f", clock pulled down by {info['t90_ms']:.0f} ms" if np.isfinite(info["t90_ms"]) else ""
    gap = f"a {_gl(v['gap'])} gap" + (f" ({v['idle_s'] * 1e3:.2f} ms)" if v["idle_s"] < 1 else "")
    return (f"after 30 s of gemm_pb and {gap}: socket {info['socket_c']:.1f} C at the start,\n"
            f"{roll_ms} ms mean {info['pre_w'][str(roll_ms)]:.0f} W at the restart; {eng}{clk}")


def fig_pairs(vs, infos, path, roll_ms=10, lo=-0.06, hi=0.3, ncols=2, unit="s", bin_s=None):
    """The MI450X figure's layout for several gaps: per run, power (1 ms, the roll_ms mean, the
    firmware's smoothed value, the limit, the limiter ticks) above TFLOPS (bin_s: None for 5 ms
    means and each replay as a dot, "replay" for each replay as the line)."""
    import matplotlib.pyplot as plt
    nrows = math.ceil(len(vs) / ncols)
    fig = plt.figure(figsize=(10 * ncols, 6.2 * nrows), layout="constrained")
    subs = np.atleast_2d(fig.subfigures(nrows, ncols, hspace=0.04, wspace=0.02)).reshape(nrows, ncols)
    for i, v in enumerate(vs):
        sf = subs[i % nrows, i // nrows]   # down the first column, then the next
        a = sf.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[2.0, 1.25]))
        draw(a, v, infos[v["tag"]], lo, hi, unit, bin_s=bin_s, legend=False, roll_ms=roll_ms)
        a[0].set_title(pair_title(v, infos[v["tag"]], roll_ms), fontsize=9.5)
        if i == len(vs) - 1:
            a[0].legend(fontsize=7, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.1))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_gap_zoom(vs, path, lo=-0.015, hi=0.04, what="the short gaps"):
    """Runs overlaid around the probe's start: 1 ms power, clock, and TFLOPS per replay."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.2, 1.4]))
    cmap = plt.get_cmap("plasma")
    lim = None
    for i, v in enumerate(vs):
        col = cmap(i / max(1, len(vs) - 1) * 0.85)
        p = v["p"]
        tm = window_mid(p) - v["t_zero"]
        s = (tm >= lo - 0.001) & (tm <= hi + 0.001)
        lab = label(v) + (f" ({v['idle_s'] * 1e3:.2f} ms)" if v["idle"] and v["idle_s"] < 1 else "")
        axs[0].step(tm[s] * 1e3, p["socket_w"][s], where="mid", color=col, lw=1.1, label=lab)
        on = s & (p["ppt_frac"] > 0)
        axs[0].plot(tm[on] * 1e3, np.full(on.sum(), 300 - 40 * i), "|", color=col, ms=6)
        axs[1].step(tm[s] * 1e3, p["clk_mhz"][s].mean(axis=1), where="mid", color=col, lw=1.1)
        mid = (v["start"] + v["end"]) / 2 - v["t_zero"]
        for side in (mid < 0, mid >= 0):
            k = side & np.isfinite(v["us"]) & (mid >= lo) & (mid <= hi)
            axs[2].plot(mid[k] * 1e3, 100 * (v["ref_span"][k] / v["us"][k] - 1), "-o", color=col, ms=2.5, lw=0.9)
        span = v["idle"] or v.get("fill")
        if span:
            axs[2].axvspan(max(span[0] - v["t_zero"], lo) * 1e3, 0, color=col, alpha=0.06, lw=0)
        lim = float(np.median(p["limit_w"]))
    axs[0].axhline(lim, color="k", ls="--", lw=0.9, label=f"power limit ({lim:.0f} W)")
    axs[0].set(ylabel="socket power (W, 1 ms)",
               title=f"{what}, first run of each: power, clock and throughput around the probe's start\n"
                     "(ticks at the bottom: limiter on, one row per run, in legend order; shading: each gap or fill)")
    axs[0].legend(fontsize=8, ncol=3, loc="lower right")
    axs[1].set_ylabel("clock (MHz, 1 ms,\nmean of XCDs)")
    axs[2].axhline(0, color="k", lw=0.6)
    axs[2].set(ylabel="faster than before\nthe gap (%), per replay", xlabel="time since the probe's first dispatch (ms)")
    for a in axs:
        a.axvline(0, color="k", lw=0.6)
        a.grid(alpha=0.3)
        a.set_xlim(lo * 1e3, hi * 1e3)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_gap_effect(rows, path):
    import matplotlib.pyplot as plt
    gaps = sorted({r["gap"] for r in rows if r["kind"] == "gap"})
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    cmap = plt.get_cmap("viridis")
    for i, g in enumerate(gaps):
        xs = [r for r in rows if r["kind"] == "gap" and r["gap"] == g]
        b = np.array([r["bins"] for r in xs])
        axs[0].errorbar(np.arange(len(BINS_MS)) + (i - len(gaps) / 2) * 0.02, np.nanmean(b, axis=0),
                        yerr=[np.nanmean(b, 0) - np.nanmin(b, 0), np.nanmax(b, 0) - np.nanmean(b, 0)],
                        color=cmap(i / max(1, len(gaps) - 1)), marker="o", ms=4, lw=1, capsize=2, label=_gl(g))
    colds = [r for r in rows if r["kind"] == "cold"]
    if colds:
        b = np.array([r["bins"] for r in colds])
        axs[0].plot(np.arange(len(BINS_MS)), np.nanmean(b, axis=0), "k--", marker="s", ms=4, lw=1,
                    label="from cold (against steady state)")
    axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_xticks(range(len(BINS_MS)), [f"{a}-{b} ms" for a, b in BINS_MS])
    axs[0].set(xlabel="time since the probe's first dispatch", ylabel="faster than before the gap (%)",
               title="throughput after the gap, per time window (mean of the runs, min to max)")
    axs[0].legend(fontsize=7, ncol=2)
    for r in rows:
        if r["kind"] != "gap":
            continue
        x = max(r["idle_s"], 3e-5)
        col = cmap(gaps.index(r["gap"]) / max(1, len(gaps) - 1))
        axs[1].plot(x, r["net_100ms_ms"], "o", color=col, ms=5)
        axs[1].plot(x, r["net_1s_ms"], "o", mfc="none", color=col, ms=6)
    axs[1].plot([], [], "ko", ms=5, label="first 100 ms")
    axs[1].plot([], [], "ko", mfc="none", ms=6, label="first 1 s")
    axs[1].axhline(0, color="k", lw=0.6)
    axs[1].legend(fontsize=8)
    axs[1].set(xscale="log", xlabel="measured idle gap (s; no gap plotted at 30 us)",
               ylabel="time lost (+) or gained (-) against before the gap (ms)",
               title="net effect of the gap on the work after it (the idle time itself not counted)")
    for a in axs:
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_history(rows, path, ms="10"):
    """The slowdown after a restart against the mean power over the last `ms` ms before it: idle gaps
    (circles), gaps filled with a light load at a high clock (squares), and cold starts (triangles)."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.5))
    gaps = sorted({r["gap"] for r in rows if r["kind"] == "gap"})
    cmap = plt.get_cmap("viridis")
    ys = [("5-20 ms", lambda r: r["bins"][1], "faster than before (%), 5 to 20 ms"),
          ("0-5 ms", lambda r: r["bins"][0], "faster than before (%), 0 to 5 ms"),
          ("lost", lambda r: r["net_100ms_ms"], "time lost in the first 100 ms (ms)")]
    for ax, (_, fy, ylab) in zip(axs, ys):
        g = [r for r in rows if r["kind"] == "gap"]
        x = np.array([r["pre_w"][ms] for r in g])
        y = np.array([fy(r) for r in g])
        ax.scatter(x, y, c=[cmap(gaps.index(r["gap"]) / max(1, len(gaps) - 1)) for r in g], s=28, zorder=3)
        if len(g) > 2:
            c = np.polyfit(x, y, 1)
            xx = np.linspace(200, 1450, 10)
            ax.plot(xx, np.polyval(c, xx), "k--", lw=0.8, label="straight line through the idle gaps")
        seen = set()
        for r in [r for r in rows if r["kind"] == "fill"]:
            ax.plot(r["pre_w"][ms], fy(r), "s", color="tab:cyan", mec="k", ms=8, zorder=4)
            if r["fill_w"] not in seen:
                seen.add(r["fill_w"])
                ax.annotate(f"fill: {r['fill_meas_w']:.0f} W at {r['fill_clk']:.0f} MHz", (r["pre_w"][ms], fy(r)),
                            (6, -12), textcoords="offset points", fontsize=7)
        for r in [r for r in rows if r["kind"] == "cold"]:
            ax.plot(r["pre_w"][ms], fy(r), "^", color="k" if r["idle_state"] == "deep" else "0.6", ms=8, zorder=4)
        ax.axhline(0, color="k", lw=0.5)
        ax.set(xlabel=f"mean power over the last {ms} ms before the restart (W)", ylabel=ylab)
        ax.grid(alpha=0.3)
    h = [plt.Line2D([], [], marker="o", ls="", color=cmap(0.5), label="idle gap (colour: gap length)"),
         plt.Line2D([], [], marker="s", ls="", color="tab:cyan", mec="k", label=f"{FILL_S * 1e3:g} ms of a light load "
                    "(its power and clock)"),
         plt.Line2D([], [], marker="^", ls="", color="k", label="cold, deep idle (~500 MHz)"),
         plt.Line2D([], [], marker="^", ls="", color="0.6", label="cold, shallow idle (2,400 MHz)"),
         plt.Line2D([], [], ls="--", color="k", lw=0.8, label="straight line through the idle gaps")]
    axs[0].legend(handles=h, fontsize=7.5, loc="lower right")
    fig.suptitle("Does the slowdown follow the recent power or the clock? Light loads keep the clock high at a "
                 "lower power", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------------------
ZOOM_GAPS = [0.0, 1e-3, 2e-3, 4e-3, 6e-3, 10e-3, 20e-3]


def summarize(views, out, heading):
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(out, exist_ok=True)
    f = sc.fmt
    rows, infos = [], {}
    for v in views:
        r = run_row(v)
        rows.append(r)
        infos[v["tag"]] = r
    for v in views:
        if v["kind"] == "cold":
            fig_cold(v, infos[v["tag"]], os.path.join(out, f"{v['tag']}.png"))
    cz = [sorted([v for v in views if v["kind"] == "cold" and v.get("idle_state") == s], key=lambda v: v["tag"])
          for s in ("deep", "high")]
    if all(cz):
        fig_gap_zoom([cz[0][0], cz[1][0]], os.path.join(out, "cold_zoom.png"), lo=-0.005,
                     what="cold starts, deep (~500 MHz) and shallow (2,400 MHz) idle")
    gap_views = [v for v in views if v["kind"] == "gap"]
    for g in sorted({v["gap"] for v in gap_views}):
        vs = sorted([v for v in gap_views if v["gap"] == g], key=lambda v: v["tag"])
        fig_gaps(vs[:1], [infos[vs[0]["tag"]]], os.path.join(out, f"gap_{_gl(g).replace(' ', '')}.png"))
    pair = [sorted([v for v in gap_views if v["gap"] == g], key=lambda v: v["tag"]) for g in (1e-3, 60.0)]
    if all(pair):
        fig_gaps([pair[0][0], pair[1][0]], [infos[pair[0][0]["tag"]], infos[pair[1][0]["tag"]]],
                 os.path.join(out, "gap_pair.png"))
    first = lambda vs: sorted(vs, key=lambda v: v["tag"])[0]
    if gap_views:
        fig_gap_effect(rows, os.path.join(out, "gap_effect.png"))
        short = [first([v for v in gap_views if v["gap"] == g]) for g in ZOOM_GAPS if any(v["gap"] == g for v in gap_views)]
        fig_gap_zoom(short, os.path.join(out, "gap_zoom.png"))
        pv = [first([v for v in gap_views if v["gap"] == g]) for g in PAIR_GAPS if any(v["gap"] == g for v in gap_views)]
        if pv and all(v["source"] == "power_limit" for v in pv):
            fig_pairs(pv, infos, os.path.join(out, "gap_pairs_10ms.png"))
            fig_pairs(pv, infos, os.path.join(out, "gap_pairs_10ms_zoom.png"), lo=-0.012, hi=0.04, unit="ms",
                      bin_s="replay")
    fill_views = [v for v in views if v["kind"] == "fill"]
    for w in sorted({v["fill_w"] for v in fill_views}):
        vv = first([v for v in fill_views if v["fill_w"] == w])
        fig_gaps([vv], [infos[vv["tag"]]], os.path.join(out, f"fill_{w}W.png"))
    if fill_views:
        comp = [first([v for v in gap_views if v["gap"] == 0])] if any(v["gap"] == 0 for v in gap_views) else []
        comp += [first([v for v in fill_views if v["fill_w"] == w]) for w in sorted({v["fill_w"] for v in fill_views},
                                                                                    reverse=True)]
        comp += [first([v for v in gap_views if v["gap"] == FILL_S])] if any(v["gap"] == FILL_S for v in gap_views) else []
        fig_gap_zoom(comp, os.path.join(out, "fill_zoom.png"), lo=-0.06,
                     what=f"{FILL_S * 1e3:g} ms light loads before the probe, against no gap and idle")
    if gap_views or fill_views:
        fig_history(rows, os.path.join(out, "history.png"))

    L = [heading, "",
         "Power: 1 ms windows of the firmware's socket energy counter; smoothed: its `SocketPower` (a 0.99/0.01 "
         "per-tick average, ~100 ms); limiter: the fraction of firmware ticks at the PPT limit (`PptResidencyAcc`). "
         f"Throughput: {FLOP / 1e9:.0f} GFLOP per dispatch over the time per dispatch, against the reference "
         "of the same graph size (cold: the fine graphs at the end of the run and the full graph's last 60 s; gap: "
         "the fine graphs in the last second before the gap and the full graph's last 5 s before them), as % faster. "
         "Time lost: the dispatches' time over the reference, summed (the idle gap itself is not counted).", ""]
    colds = [r for r in rows if r["kind"] == "cold"]
    if colds:
        L += ["## From cold", ""]
        L += sc.md_table(
            ["run", "idle state", "socket C", "idle clock (MHz)", "limiter on after (ms)", "clock start / lowest (MHz)",
             "lowest at (ms)", "90% of the drop by (ms)", "first replay us/dispatch"]
            + [f"{a}-{b} ms %" for a, b in BINS_MS]
            + ["1-10 s %", "10-60 s %", "time lost, first 100 ms (ms)", "time lost, first 1 s (ms)",
               "steady us, fine / full graphs", "steady TFLOPS, full graphs"],
            [[r["tag"], r["idle_state"], f(r["socket_c"], ".1f"), f(r["idle_clk"], ".0f"), f(r["engage_ms"], ".1f"),
              f"{r['c0']:.0f} / {r['cmin']:.0f}",
              f(r["t_min_ms"], ".0f"), f(r["t90_ms"], ".0f"), f(r["first_us"], ".1f")]
             + [f(x, "+.1f") for x in r["bins"]] + [f(x, "+.2f") for x in r["later"]]
             + [f(r["net_100ms_ms"], "+.2f"), f(r["net_1s_ms"], "+.2f"),
                f"{r['ref_us']:.2f} / {r['ref_full_us']:.2f}", f(r["ref_tflops"], ".0f")] for r in colds])
        L.append("")
    gaps = [r for r in rows if r["kind"] == "gap"]
    if gaps:
        L += ["## After an idle gap", "",
              "Mean over the runs of each gap (min to max in brackets for the time lost). Measured idle: the GPU's "
              "time between the last heating replay's end event and the event after the sleep. Limiter off: 1 ms "
              "windows inside the gap with no tick at the limit.", ""]
        tab = []
        for g in sorted({r["gap"] for r in gaps}):
            xs = [r for r in gaps if r["gap"] == g]
            mn = lambda k: float(np.nanmean([r[k] for r in xs]))
            b = np.nanmean([r["bins"] for r in xs], axis=0)
            on = sum(r["on_at_start"] for r in xs)
            rng = lambda k: (lambda x: f"{np.mean(x):+.2f} ({min(x):+.2f} to {max(x):+.2f})")([r[k] for r in xs])
            tab.append([_gl(g), f(mn("idle_s") * 1e3, ".2f"), f(mn("off_in_gap_ms"), ".0f"), f(mn("socket_c"), ".1f"),
                        ", ".join(f(r["idle_clk"], ".0f") for r in xs),
                        f"{f(mn('engage_ms'), '.1f')}" + (f" ({on} of {len(xs)} on at the start)" if on else ""),
                        f"{mn('c0'):.0f} / {mn('cmin'):.0f}", f(mn("t_min_ms"), ".0f"), f(mn("first_us"), ".1f")]
                       + [f(x, "+.1f") for x in b] + [rng("net_100ms_ms"), rng("net_1s_ms"), len(xs)])
        L += sc.md_table(["gap", "measured idle (ms)", "limiter off (ms)", "socket C",
                          "idle clock, each run (MHz)", "limiter on after (ms)",
                          "clock start / lowest (MHz)", "lowest at (ms)", "first replay us/dispatch"]
                         + [f"{a}-{b} ms %" for a, b in BINS_MS]
                         + ["time lost, first 100 ms (ms)", "time lost, first 1 s (ms)", "runs"], tab)
        L.append("")
    fills = [r for r in rows if r["kind"] == "fill"]
    hist = gaps + fills + colds
    if fills:
        L += [f"## Gaps filled with a light load ({FILL_S * 1e3:g} ms)", "",
              "gemm_pb's kernel with fewer tiles (M = 4096, K = 8192, N below), queued straight behind the heating and "
              "followed straight by the probe: the clock stays high but the power falls. Mean of the runs.", ""]
        tab = []
        for w in sorted({r["fill_w"] for r in fills}):
            xs = [r for r in fills if r["fill_w"] == w]
            mn = lambda k: float(np.nanmean([r[k] for r in xs]))
            b = np.nanmean([r["bins"] for r in xs], axis=0)
            tab.append([f"{w} W", f(mn("fill_ms"), ".1f"), f(mn("fill_meas_w"), ".0f"), f(mn("fill_clk"), ".0f"),
                        f(mn("fill_ppt"), ".2f"), f(np.mean([r["pre_w"]["10"] for r in xs]), ".0f"),
                        f"{mn('c0'):.0f} / {mn('cmin'):.0f}", f(mn("first_us"), ".1f")]
                       + [f(x, "+.1f") for x in b] + [f(mn("net_100ms_ms"), "+.2f"), len(xs)])
        L += sc.md_table(["target", "fill (ms)", "power in the fill (W)", "clock in the fill (MHz)", "limiter in the fill",
                          "mean W, last 10 ms", "clock start / lowest (MHz)", "first replay us/dispatch"]
                         + [f"{a}-{b} ms %" for a, b in BINS_MS] + ["time lost, first 100 ms (ms)", "runs"], tab)
        L.append("")
    if hist:
        L += ["## What predicts the slowdown", "",
              "R^2 of a straight line through every run (idle gaps of up to 1 s, filled gaps, cold starts), for "
              "each predictor: the mean power over the last 5, 10 or 20 ms before the restart, and the clock just "
              "before it (the idle clock, the fill's clock, or the steady clock with no gap).", ""]
        sel = [r for r in hist if r["kind"] != "gap" or r["gap"] <= 1.0]

        def r2(x, y):
            A = np.c_[x, np.ones(len(x))]
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
            return 1 - (y - A @ c).var() / y.var()
        pre_clk = lambda r: (r["fill_clk"] if r["kind"] == "fill" else
                             r["idle_clk"] if np.isfinite(r["idle_clk"]) else r["c0"])
        preds = [(f"mean power, last {ms} ms", lambda r, ms=ms: r["pre_w"][str(ms)]) for ms in PRE_MS]
        preds.append(("clock just before", pre_clk))
        outs = [("0-5 ms %", lambda r: r["bins"][0]), ("5-20 ms %", lambda r: r["bins"][1]),
                ("time lost, first 100 ms", lambda r: r["net_100ms_ms"])]
        L += sc.md_table(["predictor"] + [o for o, _ in outs],
                         [[pn] + [f"{r2(np.array([pf(r) for r in sel]), np.array([of(r) for r in sel])):.2f}"
                                  for _, of in outs] for pn, pf in preds])
        L.append("")
    L += ["## Above the limit?", "",
          "Per phase (s since the first measured dispatch; gap runs: since the probe's): mean of the 1 ms windows, "
          f"the largest 1 ms window, the share of windows above the limit, the largest {ROLL_MS[0]} ms and "
          f"{ROLL_MS[1]} ms rolling means, the largest smoothed value, and the fraction of ticks at the limit.", ""]
    tab = []
    for r in rows:
        for ph in r["power"]:
            tab.append([r["tag"], ph["phase"], f(ph["limit_w"], ".0f"), f(ph["mean_w"], ".0f"), f(ph["max_w"], ".0f"),
                        f(ph["over_pct"], ".1f"), f(ph[f"roll{ROLL_MS[0]}_max_w"], ".0f"),
                        f(ph[f"roll{ROLL_MS[1]}_max_w"], ".0f"), f(ph["smoothed_max_w"], ".0f"), f(ph["ppt"], ".2f")])
    L += sc.md_table(["run", "phase", "limit W", "mean W", "max 1 ms W", "1 ms windows above %",
                      f"max {ROLL_MS[0]} ms W", f"max {ROLL_MS[1]} ms W", "max smoothed W", "limiter"], tab)
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print(txt)


def _mean_trace(vs, grid, kind):
    """The mean over runs of one quantity on a grid of ms since each run's t_zero: "w" (1 ms socket
    power), "w10" (10 ms mean), "clk" (mean of the XCDs), "ppt" (fraction of ticks at the limit),
    "tf" (TFLOPS of each replay)."""
    ys = []
    for v in vs:
        p = v["p"]
        if kind == "tf":
            mid = ((v["start"] + v["end"]) / 2 - v["t_zero"]) * 1e3
            k = np.isfinite(v["us"])
            y = np.interp(grid, mid[k], FLOP / (v["us"][k] * 1e-6) / 1e12)
            gap = v["idle"]
            if gap:  # no replay inside the gap
                y[(grid > (gap[0] - v["t_zero"]) * 1e3) & (grid < 0)] = np.nan
        else:
            t = (window_mid(p) - v["t_zero"]) * 1e3 if kind in ("w", "clk", "ppt") else (p["t_s"] - v["t_zero"]) * 1e3
            src = dict(w=p["socket_w"], w10=rolling_w(p, 10), clk=p["clk_mhz"].mean(axis=1), ppt=p["ppt_frac"])[kind]
            y = np.interp(grid, t, src)
        ys.append(y)
    return np.nanmean(ys, axis=0)


def fig_compare(out_old, out_new, gaps, path, lo=-12.0, hi=60.0, labels=("PMFW 04.86.11.02", "PMFW 04.86.18.00")):
    """Old and new firmware on the same axes for a few gaps (mean of the runs of each): socket power
    (1 ms and the 10 ms mean), clock, and TFLOPS of each replay; limiter ticks as one row per firmware."""
    import matplotlib.pyplot as plt
    grid = np.arange(lo, hi, 0.25)
    cols = ("tab:blue", "tab:orange")
    fig, axs = plt.subplots(3, len(gaps), figsize=(9 * len(gaps), 10), sharex=True, sharey="row", squeeze=False,
                            gridspec_kw=dict(height_ratios=[1.6, 1, 1.2]))
    for j, g in enumerate(gaps):
        for k, (out, lab, col) in enumerate(zip((out_old, out_new), labels, cols)):
            vs = [view_own(out, t) for t in tags_in(out, f"gap{g:g}_r*")]
            ref_tf = np.mean([FLOP / (v["ref_us"] * 1e-6) / 1e12 for v in vs])
            w, w10 = _mean_trace(vs, grid, "w"), _mean_trace(vs, grid, "w10")
            axs[0, j].plot(grid, w, color=col, lw=0.6, alpha=0.6)
            axs[0, j].plot(grid, w10, color=col, lw=2)
            ppt = _mean_trace(vs, grid[::4], "ppt")
            on = ppt > 0.5
            axs[0, j].plot(grid[::4][on], np.full(on.sum(), 120 - 70 * k), "|", color=col, ms=7)
            axs[1, j].plot(grid, _mean_trace(vs, grid, "clk"), color=col, lw=1.5, label=lab)
            tf = _mean_trace(vs, grid, "tf")
            axs[2, j].plot(grid, tf, color=col, lw=1.5, label=f"{lab} (steady {ref_tf:.0f} TFLOPS, dashed)")
            axs[2, j].axhline(ref_tf, color=col, ls="--", lw=0.9)
        idle = np.mean([view_own(out_new, t)["idle_s"] for t in tags_in(out_new, f"gap{g:g}_r*")]) * 1e3
        for a in axs[:, j]:
            a.axvspan(max(-idle, lo), 0, color="0.88", lw=0)
            a.grid(alpha=0.3)
        axs[0, j].axhline(1400, color="k", ls="--", lw=0.8)
        axs[0, j].set(ylim=(0, 1750), ylabel="socket power (W)",
                      title=f"after 30 s of gemm_pb and a {_gl(g)} gap (grey): mean of 3 runs per firmware")
        axs[1, j].set(ylabel="clock (MHz, mean of XCDs)")
        axs[2, j].set(ylabel="TFLOPS (each replay)", xlabel="time since the first dispatch after the gap (ms)")
        for a in axs[:, j]:
            a.tick_params(labelleft=True)
    L2 = plt.Line2D
    h = [L2([], [], color=cols[0], lw=2, label=labels[0]), L2([], [], color=cols[1], lw=2, label=labels[1]),
         L2([], [], color="0.3", lw=0.6, label="thin: 1 ms socket power"),
         L2([], [], color="0.3", lw=2, label="thick: 10 ms mean"),
         L2([], [], color="0.3", ls="", marker="|", ms=7, label="ticks: limiter on in most runs (top row old, bottom new)"),
         L2([], [], color="k", ls="--", lw=0.8, label="power limit (1,400 W)")]
    axs[0, 0].legend(handles=h, fontsize=7.5, loc="center right", bbox_to_anchor=(1.0, 0.42))
    axs[1, 0].legend(fontsize=7.5, loc="upper right")
    axs[2, 0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_compare2(outs, gaps, path, lo=-12.0, hi=60.0, labels=("PMFW 04.86.11.02", "PMFW 04.86.18.00"),
                 what="firmware"):
    """Several sets of runs (firmware or settings) for a few gaps (mean of the runs of each): socket
    power (1 ms, left axis) and clock (right axis) in one panel with the limiter ticks, TFLOPS of each
    replay below."""
    import matplotlib.pyplot as plt
    grid = np.arange(lo, hi, 0.25)
    cols = ("tab:blue", "tab:orange", "tab:green", "tab:red")
    tick_y = lambda k: 170 - 50 * k
    fig, axs = plt.subplots(2, len(gaps), figsize=(9.5 * len(gaps), 8.5), sharex=True, sharey="row", squeeze=False,
                            gridspec_kw=dict(height_ratios=[1.5, 1]))
    twins = []
    for j, g in enumerate(gaps):
        a, b = axs[0, j], axs[0, j].twinx()
        twins.append(b)
        for k, (out, lab, col) in enumerate(zip(outs, labels, cols)):
            vs = [view_own(out, t) for t in tags_in(out, f"gap{g:g}_r*")]
            ref_tf = np.mean([FLOP / (v["ref_us"] * 1e-6) / 1e12 for v in vs])
            a.plot(grid, _mean_trace(vs, grid, "w"), color=col, lw=1.4)
            b.plot(grid, _mean_trace(vs, grid, "clk"), color=col, lw=1.4, ls=(0, (2, 1.5)), alpha=0.9)
            ppt = _mean_trace(vs, grid[::4], "ppt")
            on = ppt > 0.5
            a.plot(grid[::4][on], np.full(on.sum(), tick_y(k)), "|", color=col, ms=7)
            axs[1, j].plot(grid, _mean_trace(vs, grid, "tf"), color=col, lw=1.5,
                           label=f"{lab} (steady {ref_tf:.0f} TFLOPS, dashed)")
            axs[1, j].axhline(ref_tf, color=col, ls="--", lw=0.9)
        idle = np.mean([view_own(outs[-1], t)["idle_s"] for t in tags_in(outs[-1], f"gap{g:g}_r*")]) * 1e3
        for x in axs[:, j]:
            x.axvspan(max(-idle, lo), 0, color="0.88", lw=0)
            x.grid(alpha=0.3)
        a.axhline(1400, color="k", ls="--", lw=0.8)
        a.set(ylim=(0, 1800), ylabel="socket power (W, solid)",
              title=f"after 30 s of gemm_pb and a {_gl(g)} gap (grey): mean of 3 runs per {what}")
        b.set(ylim=(0, 2700))
        b.set_ylabel("clock (MHz, mean of XCDs, dotted)")
        axs[1, j].set(ylabel="TFLOPS (each replay)", xlabel="time since the first dispatch after the gap (ms)")
        a.tick_params(labelleft=True)
        axs[1, j].tick_params(labelleft=True)
    L2 = plt.Line2D
    h = [L2([], [], color=c, lw=2, label=lab) for c, lab in zip(cols, labels)]
    h += [L2([], [], color="0.3", lw=1.4, label="solid: socket power (1 ms, left axis)"),
         L2([], [], color="0.3", lw=1.4, ls=(0, (2, 1.5)), label="dotted: clock (right axis)"),
         L2([], [], color="0.3", ls="", marker="|", ms=7, label="ticks: limiter on in most runs (one row each, top to bottom)"),
         L2([], [], color="k", ls="--", lw=0.8, label="power limit (1,400 W)")]
    axs[0, 0].legend(handles=h, fontsize=7.5, loc="center right", bbox_to_anchor=(1.0, 0.4))
    axs[1, 0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def tags_in(out, pat):
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(out, pat + ".json")))


def summary(out):
    views = [view_own(out, t) for t in tags_in(out, "cold_*_r*") + tags_in(out, "gap*_r*") + tags_in(out, "fill*_r*")]
    summarize(views, out, "# The power limit from cold and after an idle gap (gemm_pb, `power_limit.py`)")


def existing(out):
    lo, co = os.path.join(sc.RESULTS, "long"), os.path.join(sc.RESULTS, "cooldown")
    views = [view_long(lo, t) for t in tags_in(lo, "gemm_pb_r*")]
    views += [view_cooldown(co, t) for t in tags_in(co, "gap*_r*")]
    summarize(views, os.path.join(out, "existing"),
              "# The same analysis of the earlier runs (`stop_long.py`: 300 s from cool, 24-dispatch graphs; "
              "`stop_cooldown.py`: 120 s of heating, a gap, 60 s; 4.5 ms graphs, so no sub-ms resolution)")


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-scale", type=float, default=1.0, help="multiplies the rep counts (dry runs)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the long durations (dry runs)")
    ap.add_argument("--cool-max", type=float, default=COOL_MAX_S)
    ap.add_argument("--only", choices=["cold", "gap", "fill"])
    ap.add_argument("--gaps", type=float, nargs="+", help="with --only gap: just these gaps (s)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--existing", action="store_true")
    ap.add_argument("--calibrate", action="store_true", help="the light loads' power (calibrate.md); set FILLS from it")
    a = ap.parse_args()
    if a.existing:
        return existing(a.out)
    if a.summary:
        return summary(a.out)
    if a.calibrate:
        sc.run_specs(__file__, [dict(tag="calibrate", kind="calibrate", rep=0, scale=a.scale)], a.out, describe=describe)
        return calibration(a.out)
    specs = specs_for(a.reps_scale, a.scale, a.cool_max, FILLS)
    if a.only:
        specs = [s for s in specs if s["kind"] == a.only]
    if a.gaps:
        specs = [s for s in specs if s["kind"] == "gap" and any(math.isclose(s["gap"], g) for g in a.gaps)]
    sc.run_specs(__file__, specs, a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
