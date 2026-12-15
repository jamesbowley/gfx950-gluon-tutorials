"""Blog sweep, framing point 1 (mistakes 2 and 4): a kernel's time depends on the kernels around it.

Per target kernel, one process under rocprofv3 --kernel-trace (region open for TRACE_S of each measured
block), the paired-block protocol of blog_common (baseline none), conditions:
  none             the target's own rotating ring as a 4 ms graph, back to back
  spin<d>          the target alternating in one graph with a spin kernel on one workgroup (stop_floor's,
                   fixed duration on the 100 MHz clock, next to no power), sized so the target has about d% of
                   the time (90, 75, 50, 25)
  read50           alternating with a 64 MiB read with its own rotating ring (a different kernel name,
                   read_nb_kernel), about 50% each
  v9_50            alternating with the tutorial's v9 GEMM 4096 x 4096 x 8192 (power-bound, its own ring),
                   about 50% each
  gap<t>           the target launched on its own, the host waiting t after each dispatch has finished
                   (10us, 100us, 1ms, 20ms), an event pair around every dispatch
The target's own time per dispatch: from the kernel trace for the graph conditions (the trace is exact above
about 5 us, and every target is longer), from the event pairs for the gap conditions.

    HIP_VISIBLE_DEVICES=7 python3 blog_neighbours.py          # ~27 min -> results/blog/neighbours/
    python3 blog_neighbours.py --summary
"""

import collections
import csv
import glob
import gzip
import json
import math
import os

import numpy as np
import triton
import triton.language as tl

import blog_common as bc
import stop_common as sc

TARGETS = ["gemm_pb", "gemm_lp", "read64", "skinny64_nt"]
SPIN = [90, 75, 50, 25]
GAPS = dict(gap10us=10e-6, gap100us=100e-6, gap1ms=1e-3, gap20ms=20e-3)
CONDS = ["none"] + [f"spin{d}" for d in SPIN] + ["read50", "v9_50"] + list(GAPS)
MODEL_NEIGHBOURS = {f"{k}_50": k for k in bc.MODEL_KERNELS}
TRACE_S = 0.3
ROCPROF = ["--kernel-trace", "--selected-regions", "--output-format", "csv"]
GROUPS = {k: dict(kernel=k, conds=CONDS, baseline="none", label=sc.KERNELS[k]["label"] + ".") for k in TARGETS}


@triton.jit
def read_nb_kernel(x_ptr, out_ptr, n_elem, BLOCK: tl.constexpr, NPROG: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid * BLOCK, n_elem, NPROG * BLOCK):
        acc += tl.load(x_ptr + start + offs)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def read_ring(seed):
    """A 64 MiB read under its own kernel name, over 32 separately allocated buffers."""
    import torch
    from timing_common import kernels, rotation
    nbytes = 64 * sc.MIB
    n_elem = nbytes // 4 // 4096 * 4096
    nprog = kernels.NUM_CUS * 4
    out = torch.empty(nprog, device="cuda", dtype=torch.float32)
    ls = []
    for i in range(rotation.copies(nbytes)):
        torch.manual_seed(77_000 + 100 * seed + i)
        x = torch.randn(n_elem, device="cuda", dtype=torch.float32)
        ls.append(lambda x=x: read_nb_kernel[(nprog,)](x, out, n_elem, BLOCK=4096, NPROG=nprog, num_warps=4))
    return ls


def spin_launch(us):
    import torch
    from stop_floor import spin_kernel
    o = torch.zeros(1, device="cuda", dtype=torch.int64)
    ticks = max(1, int(round(us * 100)))
    return lambda: spin_kernel[(1,)](o, ticks, num_warps=1)


def estimate(launchers):
    from timing_common import graph_time
    _, _, t = graph_time.size_graph(launchers, 4.0)
    return t


def mixed(name, target, t_t, nb, t_n, share):
    """target and neighbour launchers alternating, a targets then b neighbours with a t_t / (a t_t + b t_n)
    about share, in whole periods of both rings."""
    r = (1 - share) / share * t_t / t_n        # neighbours per target
    a, b = (1, max(1, round(r))) if r >= 1 else (max(1, round(1 / r)), 1)
    units = math.lcm(len(target) // math.gcd(len(target), a), len(nb) // math.gcd(len(nb), b))
    seq = []
    it = jt = 0
    for _ in range(units):
        for _ in range(a):
            seq.append(target[it % len(target)])
            it += 1
        for _ in range(b):
            seq.append(nb[jt % len(nb)])
            jt += 1
    frac = a / (a + b)
    c = bc.graph_cond(name, seq, n=lambda d: d * frac,
                      meta=dict(a=a, b=b, share_planned=a * t_t / (a * t_t + b * t_n), target_us_estimate=t_t,
                                neighbour_us_estimate=t_n))
    c.keep = (seq, target, nb)
    return c


def build(spec):
    k = spec["group"]
    # Load FlyDSL from the real AITER package before the Gluon file-by-path
    # loader can install placeholder modules under aiter.ops.
    model_rings = {}
    if any(c in MODEL_NEIGHBOURS for c in spec["conds"]):
        from timing_common import rotation
        for c in spec["conds"]:
            if c in MODEL_NEIGHBOURS:
                model_rings[c] = rotation.build(
                    bc.MODEL_KERNELS[MODEL_NEIGHBOURS[c]], seed=spec["seed"] + 50)
        sc.flush_read()
    tgt, info = bc.kernel_cond("none", k, seed=spec["seed"])
    target = tgt.keep
    t_t = estimate(target)
    conds = []
    v9 = rd = None
    for c in spec["conds"]:
        if c == "none":
            conds.append(tgt)
        elif c.startswith("spin"):
            d = int(c[4:]) / 100
            us = t_t * (1 - d) / d
            sl = [spin_launch(us)]
            conds.append(mixed(c, target, t_t, sl, estimate(sl), d))
            conds[-1].meta["spin_us"] = us
        elif c == "read50":
            rd = rd or read_ring(spec["seed"])
            conds.append(mixed(c, target, t_t, rd, estimate(rd), 0.5))
        elif c == "v9_50":
            if v9 is None:
                from timing_common import rotation
                v9, _ = rotation.build(dict(kind="square", M=4096, N=4096, K=8192), seed=spec["seed"] + 50)
            conds.append(mixed(c, target, t_t, v9, estimate(v9), 0.5))
        elif c in MODEL_NEIGHBOURS:
            nb, nb_info = model_rings[c]
            cond = mixed(c, target, t_t, nb, estimate(nb), 0.5)
            cond.meta["neighbor_prefix"] = nb_info["name"]
            cond.meta["neighbor_ring"] = bc.ring_info(nb_info)
            conds.append(cond)
        else:
            state = dict(i=0)

            def launch(state=state):
                target[state["i"] % len(target)]()
                state["i"] += 1
            conds.append(bc.Cond(c, launch=launch, gap_s=GAPS[c], n=1, meta=dict(kernel=k, gap_planned_s=GAPS[c]),
                                 keep=target))
    return conds, dict(kernel=k, kernel_name=info["name"], target_us_estimate=t_t)


def specs(a):
    out = []
    for k in (a.groups.split(",") if a.groups else TARGETS):
        conds = CONDS if not a.conds else a.conds.split(",")
        unknown = set(conds) - set(CONDS) - set(MODEL_NEIGHBOURS)
        if unknown:
            raise ValueError(f"unknown neighbour conditions: {sorted(unknown)}")
        if "none" not in conds:
            raise ValueError("the paired comparison requires the none baseline")
        out.append(dict(exp="neighbours", group=k, tag=f"{k}{a.suffix}", conds=conds, mode="quick", rounds=a.rounds,
                        block_s=a.block_s, scale=a.scale, seed=a.seed, rocprof=ROCPROF, trace_s=TRACE_S))
    return out


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def trace(out, tag):
    f = glob.glob(os.path.join(out, "traces", tag, "**", "*kernel_trace.csv.gz"), recursive=True)
    if not f:
        return []
    return [(r["Kernel_Name"], int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
            for r in csv.DictReader(gzip.open(f[0], "rt"))]


SPLIT_S = 1.0
LAG_S = 4.0


def stretches(tr):
    """The trace in dispatch order, split where nothing ran for SPLIT_S: one stretch per traced window."""
    tr = sorted(tr, key=lambda x: x[1])
    out, cur = [], []
    for row in tr:
        if cur and row[1] - cur[-1][2] > SPLIT_S * 1e9:
            out.append(cur)
            cur = []
        cur.append(row)
    return out + ([cur] if cur else [])


def classify(st, name, conds):
    """Which condition a stretch of the trace belongs to, from what ran in it: the neighbour kernel, the
    spin's length, or the gaps between target dispatches."""
    names = {n for n, _, _ in st}
    tgt = [(s, e) for n, s, e in st if n.startswith(name)]
    for c in conds:
        prefix = c.get("neighbor_prefix")
        if prefix and any(n.startswith(prefix) for n in names):
            return c["name"]
    if any(n.startswith("v9_beyond_hotloop") for n in names):
        return "v9_50"
    if any(n.startswith("read_nb_kernel") for n in names):
        return "read50"
    spins = [(e - s) / 1e3 for n, s, e in st if n.startswith("spin_kernel")]
    if spins:
        med = float(np.median(spins))
        ratio = len(spins) / max(1, len(tgt))
        cands = [c for c in conds if c["name"].startswith("spin")]
        score = lambda c: (abs(math.log(ratio / (c["b"] / c["a"]))) +
                           0.5 * abs(math.log(max(med, 1e-3) / max(c["spin_us"], 1e-3))))
        return min(cands, key=score)["name"]
    gaps = [(b[0] - a[1]) / 1e3 for a, b in zip(tgt, tgt[1:])]
    g = float(np.median(gaps)) if gaps else 0.0
    if g < 5.0:
        return "none"
    return min(GAPS, key=lambda c: abs(math.log(g / (GAPS[c] * 1e6 + 15.0))))


def rows_with_target(out, m, trace_eager=True):
    """Block rows with target_us: the target's mean duration in the trace stretch of that block, matched to
    the measured blocks by what ran in them, for every condition (the gap conditions too, so that they are
    timed like the baseline; their event pairs stay in event_us). trace_eager=False: the gap conditions
    from their event pairs instead."""
    mm, z, p = bc.load(out, m["tag"])
    rows = bc.block_rows(mm, z, p)
    name = mm["kernel_name"]
    conds = {c["name"]: c for c in mm["conds"]}
    t_ref = mm["t_ref_ns"]
    sts = [(classify(s, name, mm["conds"]), (s[0][1] - t_ref) / 1e9, s) for s in stretches(trace(out, m["tag"]))]
    used = set()
    for r in rows:
        if r["round"] < 0:
            continue
        eager = conds[r["cond"]]["kind"] == "eager"
        if eager:
            r["event_us"] = r["us"]
            if not trace_eager:
                r["target_us"] = r["us"]
                continue
        r["target_us"] = None
        # a replay queued in the block's window runs up to max_inflight replays later
        cand = [j for j, (c, t, _) in enumerate(sts) if j not in used and c == r["cond"]
                and r["t0_s"] - 0.5 <= t <= r["t1_s"] + LAG_S]
        if not cand:
            continue
        j = cand[0]
        used.add(j)
        st = sts[j][2]
        d = np.array([(e - s) for n, s, e in st if n.startswith(name)], dtype=np.float64)
        if len(d):
            span = st[-1][2] - st[0][1]
            r["target_us"] = float(d.mean() / 1e3)
            r["traced"] = int(len(d))
            r["duty"] = float(d.sum() / span) if span > 0 else None
    return mm, rows


def summary(out):
    L = ["# A kernel's time next to other kernels (MI355X)", "",
         "Target time per dispatch: from the kernel trace (graph conditions: the target's dispatches inside each "
         "measured block's traced 0.3 s) or the event pair around each dispatch (gap conditions). 'duty': the target's "
         "share of the traced time. Clock, power and PPT: the whole block (the mix of target and neighbour). Each "
         "block's trace is matched to it by what ran in it (the neighbour kernel, the spin's length and count, the "
         "gaps). In the first run, skinny64_nt's mixed replays (0.4 to 0.7 s) were longer than the 0.3 s region, so "
         "some of its blocks have no trace (fewer rounds below); later runs size the region to 3 replays.", "",
         bc.CAVEAT, ""]
    summ = {}
    for k in TARGETS:
        ms = [m for m in bc.runs(out) if m["group"] == k]
        for m in ms:
            mm, rows = rows_with_target(out, m)
            res = paired(rows, mm)
            summ[m["tag"]] = res
            L += [f"## {k}", "", GROUPS[k]["label"], "",
                  f"Run `{m['tag']}` on {mm['gpu']['bdf']}: warm-up {'settled' if mm['warm']['settled'] else 'NOT settled'} "
                  f"after {mm['warm']['seconds'] or 0:.0f} s.", ""]
            L += bc.table(res, "none", "condition", extra_cols=[
                ("duty", lambda d: sc.fmt(d.get("duty"), ".2f")),
                ("eager gap us (measured)", lambda d: sc.fmt(d.get("gap_us"), ".1f")),
                ("gap: event pair us / vs none %", lambda d: (f"{d['event_us']:.3f} / {100 * (d['event_us'] / res['none']['us'] - 1):+.2f}"
                                                              if d.get("event_us") else ""))])
            fig = os.path.join(out, f"fig_{k}.png")
            bc.plot(res, "none", fig, f"next to other kernels: {k}")
            L += ["", f"![{k}]({os.path.basename(fig)})", ""]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(L))


def conds_kind(mm, name):
    return next(c["kind"] for c in mm["conds"] if c["name"] == name)


def paired(rows, mm):
    res = bc.paired(rows, "none", [c["name"] for c in mm["conds"]], value="target_us")
    for c, d in res.items():
        rs = [r for r in rows if r["cond"] == c and r["round"] >= 0]
        du = [r["duty"] for r in rs if r.get("duty") is not None]
        gp = [r["gap_us"] for r in rs if r.get("gap_us") is not None]
        ev = [r["event_us"] for r in rs if r.get("event_us") is not None]
        d["duty"] = float(np.mean(du)) if du and conds_kind(mm, c) == "graph" else None
        d["gap_us"] = float(np.mean(gp)) if gp else None
        d["event_us"] = float(np.mean(ev)) if ev else None
    return res


def main():
    spec = sc.worker_spec()
    if spec is not None:
        conds, meta = build(spec)
        # the region must span at least 3 replays of the longest graph, or a block can end up with none traced
        longest = max(c.meta.get("us_estimate", 0) * c.meta.get("dispatches_per_replay", 0) / 1e6
                      for c in conds if c.kind == "graph")
        trace_s = max(spec.get("trace_s") or TRACE_S, 3 * longest)
        bc.measure(spec, conds, extra=dict(meta, trace_s_used=trace_s), tracer=bc.Tracer(), trace_s=trace_s)
        return
    a = bc.arg_parser("neighbours").parse_args()
    if not a.summary:
        bc.run_specs(__file__, specs(a), a.out)
    summary(a.out)


if __name__ == "__main__":
    main()
