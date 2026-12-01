"""Does the number of input sets in rotation change a kernel's time, and how much do the sets differ?

One process builds the kernel's full ring (stop_recipe.build: up to 100 separately allocated sets
within a memory budget) and captures graphs that rotate through a subset of it:
    r8a, r8b, r8c   8 sets each: the first 8, the next 8, the last 8 (graph of about 4 ms)
    r8long          the first 8 sets, in a graph as long as the full ring's
    r16, r32        the first 16 and 32 sets
    rall            every set
After PREHEAT_S of rall, each graph is replayed for BLOCK_S, in a shuffled order then mirrored,
ROUNDS times, back to back, with the 1 ms sampler running. The buffers never move, so the graphs
differ only in how many sets are in rotation (and r8long in graph length).

Then every set is timed on its own: the kernel is launched eagerly, set after set, with an event
after every dispatch (a constant cost of about 5 us per dispatch), for LAPS laps over all sets, and
again over the first 8 sets only.

    HIP_VISIBLE_DEVICES=1 python3 stop_sets.py --kernels skinny64_nt,skinny64,gemm_pb   # -> results/stop/sets
    python3 stop_sets.py --summary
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

OUT = os.path.join(sc.RESULTS, "sets")
PREHEAT_S = 20.0
BLOCK_S = 3.0
ROUNDS = 4
SKIP_S = 0.3
LAPS = 300


def per_set(launchers, laps, max_inflight=4):
    """us per dispatch [laps, sets]: eager launches in set order, an event after each."""
    import torch
    ev = lambda: torch.cuda.Event(enable_timing=True)
    prev = ev()
    prev.record()
    pend, spans = collections.deque(), []
    for _ in range(laps):
        for f in launchers:
            f()
            e = ev()
            e.record()
            pend.append((prev, e))
            prev = e
            if len(pend) > max_inflight:
                a, z = pend.popleft()
                z.synchronize()
                spans.append(a.elapsed_time(z) * 1e3)
    while pend:
        a, z = pend.popleft()
        z.synchronize()
        spans.append(a.elapsed_time(z) * 1e3)
    return np.array(spans).reshape(laps, len(launchers))


def worker(spec):
    import torch
    import stop_recipe as sr
    from timing_common import boundary, graph_time
    out, tag = spec["out"], spec["tag"]
    launchers, info = sr.build(spec["kernel"], spec["max_sets"], spec["mem_gib"])
    N = len(launchers)
    _, n8, t = sc.graph(launchers[:8])
    up = lambda n, k: max(k, -(-n // k) * k)
    subsets = dict(r8a=(0, 8, n8), r8b=(8, 16, n8), r8c=(N - 8, N, n8), r8long=(0, 8, up(max(N, n8), 8)),
                   r16=(0, 16, up(n8, 16)), r32=(0, 32, up(n8, 32)), rall=(0, N, up(n8, N)))
    subsets = {k: v for k, v in subsets.items() if v[1] <= N and v[0] >= 0}
    graphs = {k: graph_time._graph(launchers[a:b], n) for k, (a, b, n) in subsets.items()}
    torch.cuda.synchronize()
    names = list(graphs)
    rng = random.Random(1)
    order = []
    for i in range(ROUNDS):
        if i % 2 == 0:
            o = names[:]
            rng.shuffle(o)
        else:
            o = order[-len(names):][::-1]
        order += o
    segs = [(graphs["rall"], PREHEAT_S * spec["scale"])] + [(graphs[k], BLOCK_S * spec["scale"]) for k in order]
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(0.5)
        r = boundary.run_chain(segs)
        time.sleep(0.5)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    laps = max(3, int(LAPS * spec["scale"]))
    ps_all = per_set(launchers, laps)
    ps_8 = per_set(launchers[:8], laps * max(1, N // 8))
    np.savez_compressed(os.path.join(out, tag + "_perset.npz"), all=ps_all, first8=ps_8)
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, sets=N, set_bytes=info["set_bytes"], ptrs=info["ptrs"], order=order,
                      graphs={k: dict(first=a, last=b, n=n) for k, (a, b, n) in subsets.items()},
                      us_estimate=t, replays=int(r["replays"]), env=sc.environment()))


def describe(m):
    return f"{m['kernel']}: {m['sets']} sets, graphs {list(m['graphs'])}, {m['replays']} replays"


def analyse(out, tag):
    m = json.load(open(os.path.join(out, tag + ".json")))
    z = np.load(os.path.join(out, tag + "_replays.npz"))
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    host = z["host_s"]
    res = {}
    for b, name in enumerate(m["order"]):
        s = z["seg"] == b + 1
        span, end = z["us"][s], z["end_s"][s]
        t = end - (end[0] - span[0] / 1e6)
        keep = t > SKIP_S * m["scale"]
        us = float(span[keep].mean() / m["graphs"][name]["n"])
        h = host[s][keep]
        w = (p["t_s"] >= h[0]) & (p["t_s"] <= h[-1])
        gb = float(p["dram_gbps"][w].mean()) if w.any() else float("nan")
        res.setdefault(name, []).append((us, gb * us * 1e-6 * 1e9 / m["set_bytes"], float(p["socket_w"][w].mean()) if w.any() else float("nan")))
    ps = np.load(os.path.join(out, tag + "_perset.npz"))
    return m, res, ps


def summary(out):
    L = ["# Sets in rotation, and time per set", "",
         f"One process per kernel; graphs over subsets of one ring, {BLOCK_S:g} s blocks, {ROUNDS} rounds (shuffled, mirrored) after "
         f"{PREHEAT_S:g} s of the full ring. HBM/D: firmware DRAM bytes per dispatch over the set's bytes.", ""]
    for p in sorted(glob.glob(os.path.join(out, "*_replays.npz"))):
        tag = os.path.basename(p)[:-12]
        m, res, ps = analyse(out, tag)
        ref = np.mean([u for u, _, _ in res["rall"]])
        L += [f"## {m['kernel']} ({m['sets']} sets of {m['set_bytes'] / 2 ** 20:.0f} MiB)", ""]
        rows = []
        for name, v in res.items():
            us = np.array([x[0] for x in v])
            g = m["graphs"][name]
            rows.append([name, f"{g['first']} to {g['last'] - 1}", g["n"], f"{us.mean():.3f}", f"{100 * (us.mean() / ref - 1):+.2f}",
                         f"{100 * us.std(ddof=1) / us.mean():.2f}", f"{np.mean([x[1] for x in v]):.3f}", f"{np.mean([x[2] for x in v]):.0f}"])
        rows.sort(key=lambda r: r[0])
        L += sc.md_table(["graph", "sets", "dispatches per graph", "us per dispatch", "vs the full ring %", "SD over rounds %", "HBM/D", "W"], rows)
        a, f8 = ps["all"][2:], ps["first8"][2:]
        med = np.median(a, axis=0)
        med8 = np.median(f8, axis=0)
        ci = 1.2533 * a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])
        sd = 100 * med.std(ddof=1) / med.mean()
        noise = 100 * np.sqrt(np.mean(ci ** 2)) / med.mean()
        true = math.sqrt(max(0.0, sd ** 2 - noise ** 2))
        dev = 100 * (med / np.median(med) - 1)
        rob = 1.4826 * np.median(np.abs(dev))
        outl = [int(i) for i in np.where(np.abs(dev) > 3 * max(rob, 1e-9))[0]]
        L += ["", f"Per set (eager launches, an event after each; median of {a.shape[0]} laps): mean {med.mean():.2f} us; "
                  f"SD between sets {sd:.3f}% (measurement part {noise:.3f}%, so about {true:.3f}% real); range {dev.min():+.2f} to {dev.max():+.2f}%; "
                  f"sets more than 3 robust SDs from the median: {outl or 'none'}.",
              f"If the sets were independent, the mean of {a.shape[1]} sets would carry {true / math.sqrt(a.shape[1]):.3f}% of allocation noise, "
              f"and the mean of 8 sets {true / math.sqrt(8):.3f}%.",
              f"The first 8 sets, timed in the full rotation: {med[:8].mean():.2f} us; in a rotation of only those 8: {med8.mean():.2f} us "
              f"({100 * (med8.mean() / med[:8].mean() - 1):+.2f}%). Per set, 8-rotation vs full: "
              + ", ".join(f"{100 * (x / y - 1):+.1f}" for x, y in zip(med8, med[:8])) + " %.", ""]
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    print(txt)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default="skinny64_nt,skinny64,gemm_pb")
    ap.add_argument("--max-sets", type=int, default=100)
    ap.add_argument("--mem-gib", type=float, default=64.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    # "-sets": a tag must not be a prefix of another tag plus "_" (run_specs deletes <tag>_* before a run)
    specs = [dict(tag=k + "-sets", kernel=k, max_sets=a.max_sets, mem_gib=a.mem_gib, scale=a.scale) for k in a.kernels.split(",")]
    sc.run_specs(__file__, specs, a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
