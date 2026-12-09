"""Blog sweep, outline B: the cumulative ladder, from a naive benchmark to the recipe.

Each step keeps every fix of the steps before it. One process per (kernel, step, repeat), each started on a
GPU cooled until its socket temperature stops falling (stop_common.cool_down), so every step is timed from an
idle GPU, as a benchmark started by hand would be:
  0 naive     one set of buffers, zero-filled (the stand-in for torch.empty, whose fresh memory this script
              checks), 10 warm-up launches, then 100 launches with an event pair around each; the mean of
              the per-kernel times
  1 graph     the same buffers, replayed as a graph of at least 4 ms: one warm-up replay, then enough replays
              for 100 kernels (at least one), one event pair around them
  2 cold      the kernel's per-tensor rotating ring instead of one set (still zero-filled), one 512 MiB read
              after initialising it, timed as in step 1
  3 data      the same ring filled with random normal data
  4 settled   step 3 with a warm-up to the stopping test, then ROUNDS_4 measured blocks of 5 s (blog_common)
  5 repeat    not a run: step 4 over the processes (3 repeats, fresh allocations, one named GPU)

    HIP_VISIBLE_DEVICES=6 python3 blog_ladder.py          # about 75 min -> results/blog/ladder/
    python3 blog_ladder.py --summary
"""

import collections
import json
import math
import os
import random
import time

import numpy as np

import blog_common as bc
import stop_common as sc

KERNELS = {
    "gemm_pb": dict(kernel="gemm_pb", overrides={}),
    "read64": dict(kernel="read64", overrides={}),
    "read1m": dict(kernel="read64", overrides=dict(nbytes=sc.MIB, label="1 MiB read (launch-bound)")),
}
STEPS = ["naive", "graph", "cold", "data", "settled"]
LABELS = dict(naive="0 naive loop", graph="1 graph replay", cold="2 cold data", data="3 random data",
              settled="4 settled warm-up", repeat="5 repeat")
N_TIMED = 100
N_WARM = 10
ROUNDS_4 = 8
COOL_MAX_S = 240.0


def _ev():
    import torch
    return torch.cuda.Event(enable_timing=True)


def empty_zero_fraction(nbytes=64 * sc.MIB):
    import torch
    x = torch.empty(nbytes // 4, device="cuda", dtype=torch.float32)
    f = float((x == 0).float().mean().item())
    del x
    return f


def build(spec):
    """(launchers, info) for the step: one set (steps 0, 1) or the ring (2 to 4), zeros (0 to 2) or randn."""
    k = KERNELS[spec["group"]]
    i = STEPS.index(spec["step"])
    fill = "zeros" if i <= 2 else "randn"
    cond, info = bc.kernel_cond(spec["step"], k["kernel"], seed=spec["seed"], fill=fill, **k["overrides"])
    if i >= 2:
        sc.flush_read()
    return cond, info, (cond.keep[:1] if i <= 1 else cond.keep)


def short_worker(spec):
    import torch
    bdf = spec["bdf"]
    zero_frac = empty_zero_fraction() if spec["step"] == "naive" else None
    cond, info, launchers = build(spec)
    one = launchers[0]
    g = d = None
    if spec["step"] != "naive":
        g, d, _ = sc.graph(launchers)
    torch.cuda.synchronize()
    cool = sc.cool_down(bdf, max_s=COOL_MAX_S)
    meta = dict(spec, gpu=bc.gpu_identity(bdf), git=bc.git_state(), env=sc.environment(), cool=cool,
                kernel_name=info["name"], bytes=info["bytes"], flops=info.get("flops", 0), empty_zero_fraction=zero_frac,
                ring_copies=len(cond.keep))
    with sc.Recording(spec["out"], spec["tag"], bdf) as rec:
        time.sleep(bc.IDLE_S)
        if spec["step"] == "naive":
            pairs = [(_ev(), _ev()) for _ in range(N_TIMED)]
            a, z = _ev(), _ev()
            for _ in range(N_WARM):
                one()
            t0 = time.monotonic_ns()
            a.record()
            for e0, e1 in pairs:
                e0.record()
                one()
                e1.record()
            z.record()
            z.synchronize()
            t1 = time.monotonic_ns()
            per = [e0.elapsed_time(e1) * 1e3 for e0, e1 in pairs]
            meta.update(us=float(np.mean(per)), us_median=float(np.median(per)), us_first=per[0],
                        whole_us=a.elapsed_time(z) * 1e3 / N_TIMED, kernels=N_TIMED)
        else:
            reps = max(1, math.ceil(N_TIMED / d))
            g.replay()
            a, z = _ev(), _ev()
            t0 = time.monotonic_ns()
            a.record()
            for _ in range(reps):
                g.replay()
            z.record()
            z.synchronize()
            t1 = time.monotonic_ns()
            meta.update(us=a.elapsed_time(z) * 1e3 / (reps * d), kernels=reps * d, replays=reps,
                        dispatches_per_replay=d)
        time.sleep(bc.IDLE_S)
    p = sc.load_pm(os.path.join(spec["out"], spec["tag"] + "_pm.npz"))
    a_s, b_s = (t0 - rec.t_ref_ns) / 1e9, (t1 - rec.t_ref_ns) / 1e9
    w = bc.pm_window(p, a_s - 0.001, b_s + 0.001)
    meta.update(window_s=b_s - a_s, pm=w, mode="ladder")
    sc.save_json(os.path.join(spec["out"], spec["tag"] + ".json"), meta)


def settled_worker(spec):
    cond, info, _ = build(spec)
    spec = dict(spec, rounds=ROUNDS_4, block_s=bc.BLOCK_S, warm=True, conds=[spec["step"]])
    bc.measure(spec, [cond], extra=dict(kernel_name=info["name"], bytes=info["bytes"], flops=info.get("flops", 0),
                                        ring_copies=len(cond.keep), mode="ladder"))


def specs(a):
    groups = a.groups.split(",") if a.groups else list(KERNELS)
    steps = a.conds.split(",") if a.conds else STEPS
    out = []
    for r in range(a.reps):
        block = [dict(exp="ladder", group=g, step=s, rep=r, seed=a.seed + r, tag=f"{g}_{s}_r{r}{a.suffix}")
                 for g in groups for s in steps]
        random.Random(a.seed + r).shuffle(block)
        out += block
    return out


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def load_runs(out):
    import glob
    ms = []
    for f in sorted(glob.glob(os.path.join(out, "*.json"))):
        if os.path.basename(f).startswith("summary"):
            continue
        m = json.load(open(f))
        if m.get("exp") != "ladder":
            continue
        if m["step"] == "settled":
            m["us"] = m["quick"]["settled"]
        ms.append(m)
    return ms


def summary(out):
    ms = load_runs(out)
    L = ["# The cumulative ladder (MI355X)", "", __doc__.split("\n\n")[1], "",
         "Each step's time is the mean over its processes; 'vs step 4' is against the mean of step 4. The clock is the "
         "firmware's mean over the timed window (steps 0 to 3: the window plus 1 ms either side; step 4: the "
         "measured blocks).", ""]
    res = {}
    for g in KERNELS:
        mg = [m for m in ms if m["group"] == g]
        if not mg:
            continue
        by = collections.defaultdict(list)
        for m in mg:
            by[m["step"]].append(m)
        ref = np.mean([m["us"] for m in by["settled"]]) if by["settled"] else None
        rows, res[g] = [], {}
        for s in STEPS:
            v = by.get(s, [])
            if not v:
                continue
            us = [m["us"] for m in v]
            clk = [(m.get("pm") or {}).get("clk_mhz") for m in v if s != "settled"]
            d = dict(us=float(np.mean(us)), sd_pct=float(100 * np.std(us, ddof=1) / np.mean(us)) if len(us) > 1 else None,
                     range_pct=float(100 * (max(us) - min(us)) / np.mean(us)) if len(us) > 1 else None, runs=len(us),
                     vs_settled_pct=float(100 * (np.mean(us) / ref - 1)) if ref else None,
                     clk_mhz=float(np.nanmean([c for c in clk if c is not None])) if any(c is not None for c in clk) else None)
            if s == "naive":
                d["whole_us"] = float(np.mean([m["whole_us"] for m in v]))
                d["first_us"] = float(np.mean([m["us_first"] for m in v]))
                d["empty_zero_fraction"] = float(np.mean([m["empty_zero_fraction"] for m in v]))
            res[g][s] = d
            rows.append([LABELS[s], d["runs"], f"{d['us']:.3f}", sc.fmt(d["sd_pct"], ".2f"), sc.fmt(d["range_pct"], ".2f"),
                         sc.fmt(d["vs_settled_pct"], "+.2f"), sc.fmt(d["clk_mhz"], ".0f")])
        if "settled" in res[g]:
            d = res[g]["settled"]
            rows.append([LABELS["repeat"], d["runs"], f"{d['us']:.3f}", sc.fmt(d["sd_pct"], ".2f"), sc.fmt(d["range_pct"], ".2f"),
                         "between processes", f"GPU {mg[0]['bdf']}"])
        L += [f"## {g}", "", sc.KERNELS[KERNELS[g]["kernel"]]["label"] if not KERNELS[g]["overrides"]
              else KERNELS[g]["overrides"]["label"], ""]
        L += sc.md_table(["step", "runs", "us", "SD between runs %", "range %", "vs step 4 %", "clock MHz"], rows) + [""]
        if "naive" in res[g]:
            n = res[g]["naive"]
            L += [f"Step 0 detail: first timed kernel {n['first_us']:.3f} us; the whole loop {n['whole_us']:.3f} us per kernel; "
                  f"fresh torch.empty memory was {100 * n['empty_zero_fraction']:.1f}% zeros.", ""]
    if res:
        plot(res, os.path.join(out, "fig_ladder.png"))
        L += ["![ladder](fig_ladder.png)", ""]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(L))


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gs = list(res)
    fig, axs = plt.subplots(1, len(gs), figsize=(4.6 * len(gs), 3.6))
    axs = np.atleast_1d(axs)
    for ax, g in zip(axs, gs):
        ss = [s for s in STEPS if s in res[g]]
        v = [res[g][s]["vs_settled_pct"] for s in ss]
        ax.bar(range(len(ss)), v, color=["C3" if x > 0 else "C0" for x in v])
        for i, x in enumerate(v):
            ax.annotate(f"{x:+.1f}%", (i, x), ha="center", va="bottom" if x >= 0 else "top", fontsize=8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(ss)), [LABELS[s] for s in ss], rotation=30, ha="right", fontsize=8)
        ax.set_title(g)
        ax.set_ylabel("time vs step 4 (%)")
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("The cumulative ladder (MI355X): each step keeps every fix before it")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        (settled_worker if spec["step"] == "settled" else short_worker)(spec)
        return
    ap = bc.arg_parser("ladder")
    a = ap.parse_args()
    if not a.summary:
        bc.run_specs(__file__, specs(a), a.out)
    summary(a.out)


if __name__ == "__main__":
    main()
