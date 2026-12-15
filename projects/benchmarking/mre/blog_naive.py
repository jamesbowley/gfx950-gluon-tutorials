"""Blog sweep, Figure 1 as a user would run it: each timing method called once, with no separate warm-up.

Per kernel and repeat, one fresh process per method, each started after the GPU has idled IDLE_BEFORE_S:
  dobench, cudagraph, proton   one call of the Triton helper as shipped (its own first call, warm-up and count);
                               the reported time is its default statistic, the mean
  events_each                  one untimed launch (compiles the kernel), then one loop of N launches with an
                               event pair around every launch, synchronized at the end; the mean of the pairs
  events_loop                  the same untimed launch, then one event pair around one loop of N launches
  trace                        events_loop under rocprofv3 --kernel-trace, the region open only around the loop;
                               the trace's mean duration of the kernel
  graph                        the post's fixed-window rule: rotating copies of every tensor, a graph of at least
                               4 ms replayed back to back; WARM_S discarded, then the mean over the next MEASURE_S
Every method but graph times one set of inputs. N is blog_tools' loop size: about blog_tools.CALL_S of GPU time
at the warmed-up reference speed (results/blog/tools), so the loops match the earlier runs.

For parallel runs use one GPU per group, --run-only and a common new --out directory.
GLM-5 needs the AITER checkout on PYTHONPATH. Bind its compiled dispatch before timing;
the rotating graph already captures the kernel once, outside replay timing.

    ROCR_VISIBLE_DEVICES=5 python3 blog_naive.py --groups read1m
    ROCR_VISIBLE_DEVICES=4 PYTHONPATH=/home/jbowley/repos/aiter python3 blog_naive.py \
        --groups glm5_direct --reps 10 --out results/blog/naive10 --run-only
    python3 blog_naive.py --summary
"""

import collections
import glob
import json
import os
import random
import time

import numpy as np

import blog_common as bc
import blog_tools as bt
import stop_common as sc

OUT = os.path.join(bc.ROOT, "naive")
DEFAULT_GROUPS = ["read1m", "read64", "gemm_pb"]
GROUPS = [*DEFAULT_GROUPS, "glm5_direct"]
METHODS = bt.METHODS
IDLE_BEFORE_S = 60.0
WARM_S = 25.0
MEASURE_S = 5.0
REPS = 3


def loop_n(group):
    root = os.path.join(bc.ROOT, "glm5_direct_fig1_dec11") if group == "glm5_direct" else bc.ROOT
    with open(os.path.join(root, "tools", "summary.json")) as f:
        ref = json.load(f)["full"][group]["graph"]["us"]
    return max(1, int(round(bt.CALL_S * 1e6 / ref)))


def inputs(group):
    """One set of the kernel's inputs, seeded as the first copy of its rotating ring; (launch, info)."""
    import torch
    from timing_common import rotation
    k = bt.KERNELS[group]
    spec = dict(bc.kernel_spec(k["kernel"]), **k["overrides"])
    t = {}
    for i, (name, (shape, dtype, filled)) in enumerate(rotation.tensors_of(spec).items()):
        torch.manual_seed(1009 * i)
        t[name] = (rotation.fill(name, shape, dtype, spec.get("fill", "randn")) if filled
                   else torch.empty(shape, device="cuda", dtype=dtype))
    launch, _, info = rotation.launch_of(spec, t)
    torch.cuda.synchronize()
    return launch, {k: v for k, v in info.items() if k not in ("tensors", "variants")}


def naive(spec):
    method, out, tag, bdf = spec["method"], spec["out"], spec["tag"], spec["bdf"]
    if method == "proton":
        bt.proton_preinit()
    import torch
    import triton.testing as tt
    socket_c_start = sc.socket_temp(bdf)
    wrapper, info = inputs(spec["group"])
    launch = wrapper
    direct = spec["group"] == "glm5_direct"
    if direct:
        # Keep wrapper alive: it owns the tensors whose pointers the dispatch uses.
        fixed, stream_aware = bt.direct_glm5_launch(wrapper)
        launch = stream_aware if method == "cudagraph" else fixed
        torch.cuda.synchronize()
    n = spec["n"]
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    a, z = Ev(), Ev()
    pairs = [(Ev(), Ev()) for _ in range(n)] if method == "events_each" else None
    tracer = bc.Tracer()
    res = {}
    with sc.Recording(out, tag, bdf) as rec:
        if not direct and method in ("events_each", "events_loop", "trace"):
            launch()
            torch.cuda.synchronize()
        t0 = time.monotonic_ns()
        if method in ("dobench", "cudagraph", "proton"):
            helper = dict(dobench=tt.do_bench, cudagraph=tt.do_bench_cudagraph, proton=tt.do_bench_proton)[method]
            ms = np.asarray(helper(launch, return_mode="all"), dtype=np.float64)
            res.update(us=float(ms.mean()) * 1e3, samples=int(len(ms)), median_us=float(np.median(ms)) * 1e3,
                       min_us=float(ms.min()) * 1e3, max_us=float(ms.max()) * 1e3)
        elif method == "events_each":
            a.record()
            for e0, e1 in pairs:
                e0.record()
                launch()
                e1.record()
            z.record()
            z.synchronize()
            per = np.array([e0.elapsed_time(e1) for e0, e1 in pairs]) * 1e3
            res.update(us=float(per.mean()), samples=n, median_us=float(np.median(per)), min_us=float(per.min()),
                       max_us=float(per.max()), whole_us=a.elapsed_time(z) / n * 1e3)
        else:
            if method == "trace":
                tracer.resume()
            a.record()
            for _ in range(n):
                launch()
            z.record()
            z.synchronize()
            if method == "trace":
                tracer.pause()
            res.update(us=a.elapsed_time(z) / n * 1e3, samples=1)
        t1 = time.monotonic_ns()
        time.sleep(bc.IDLE_S)
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    win = ((t0 - rec.t_ref_ns) / 1e9, (t1 - rec.t_ref_ns) / 1e9)
    meta = dict(spec, gpu=bc.gpu_identity(bdf), git=bc.git_state(), env=sc.environment(), kernel_name=info["name"],
                info=info, result=res, window_s=win, pm=bc.pm_window(p, *win), socket_c_start=socket_c_start,
                conds=[method])
    sc.save_json(os.path.join(out, tag + ".json"), meta)


def reference(spec):
    """The fixed window: bc.measure without a warm-up test, MEASURE_S blocks back to back, the last one kept."""
    k = bt.KERNELS[spec["group"]]
    post_init = sc.flush_read if k["kernel"] in bc.MODEL_KERNELS else None
    g, info = bc.kernel_cond("graph", k["kernel"], seed=spec["seed"], post_init=post_init, **k["overrides"])
    m = bc.measure(spec, [g], extra=dict(kernel=k["kernel"], kernel_name=info["name"]))
    z = np.load(os.path.join(spec["out"], spec["tag"] + "_replays.npz"))
    t = z["host_s"] - z["start_s"]
    sel = (t > WARM_S) & (t <= WARM_S + MEASURE_S)
    p = sc.load_pm(os.path.join(spec["out"], spec["tag"] + "_pm.npz"))
    win = (float(z["start_s"]) + WARM_S, float(z["start_s"]) + WARM_S + MEASURE_S)
    m["result"] = dict(us=float(z["us"][sel].sum() / (sel.sum() * g.n)), replays=int(sel.sum()), dispatches_per_replay=g.n,
                       warm_s=WARM_S, measure_s=MEASURE_S)
    m["window_s"], m["pm"] = win, bc.pm_window(p, *win)
    sc.save_json(os.path.join(spec["out"], spec["tag"] + ".json"), m)


def specs(groups, seed=0, reps=REPS):
    out = []
    for r in range(reps):
        for g in groups:
            ms = list(METHODS)
            random.Random(seed + 100 * r + GROUPS.index(g)).shuffle(ms)
            for c in ms:
                s = dict(exp="naive", group=g, method=c, proc=c, mode="naive", rep=r, seed=seed + r, tag=f"{g}_{c}_r{r}",
                         rocprof=bt.ROCPROF if c == "trace" else None)
                if c == "graph":
                    s.update(conds=["graph"], warm=False, rounds=int(round((WARM_S + MEASURE_S) / MEASURE_S)),
                             block_s=MEASURE_S, scale=1.0)
                else:
                    s.update(n=loop_n(g))
                out.append(s)
    return out


def run(groups, out, idle_s=IDLE_BEFORE_S, reps=REPS):
    todo = specs(groups, reps=reps)
    for i, s in enumerate(todo):
        s["idle_s"] = idle_s
        if os.path.exists(os.path.join(out, s["tag"] + ".json")):
            continue
        print(f"[{i + 1}/{len(todo)}] {s['tag']}: idle {idle_s:g} s", flush=True)
        time.sleep(idle_s)
        bc.run_specs(__file__, [s], out, describe=lambda m: f"{m['result']['us']:.3f} us")


def summary(out):
    ms = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out, "*_r[0-9]*.json")))]
    idle_s, = {m.get("idle_s", IDLE_BEFORE_S) for m in ms}
    vals = collections.defaultdict(lambda: collections.defaultdict(list))
    clocks = collections.defaultdict(lambda: collections.defaultdict(list))
    for m in ms:
        c = m["method"]
        u = m["result"]["us"]
        if c == "trace":
            t = bt.trace_rows(out, m)
            if not t or t["n"] != m["n"]:
                raise ValueError(f"{m['tag']}: expected {m['n']} target dispatches, got {t}")
            u = t["mean"]
        if not (np.isfinite(u) and u > 0):
            raise ValueError(f"{m['tag']}: invalid time {u}")
        vals[m["group"]][c].append(u)
        clocks[m["group"]][c].append(m["pm"].get("clk_slowest_mhz", float("nan")))
    full = {}
    L = ["# Figure 1, naive use (MI355X)", "",
         f"One fresh process per method, kernel and repeat, each after {idle_s:g} s of idle. The Triton helpers are "
         "called once as shipped; the event loops and the trace time one loop of N launches after one untimed launch; "
         f"graph replay over rotating copies discards {WARM_S:g} s and reports the next {MEASURE_S:g} s. Each value: "
         "the mean of the repeats. CV = sample SD of the process means divided by their mean.", ""]
    if "glm5_direct" in vals:
        L += ["GLM-5: BF16 64×4096×2048, compiled FlyDSL dispatch bound once before timing; "
              "the rotating graph captures the wrapper outside the timed replays.", ""]
    for g in GROUPS:
        if g not in vals:
            continue
        means = {c: float(np.mean(v)) for c, v in vals[g].items()}
        med = float(np.median(list(means.values())))
        full[g] = {c: dict(us=means[c], runs=len(vals[g][c]), min=float(np.min(vals[g][c])), max=float(np.max(vals[g][c])),
                           process_us=vals[g][c],
                           cv_pct=float(100 * np.std(vals[g][c], ddof=1) / means[c]) if len(vals[g][c]) > 1 else None,
                           pct_of_median=100 * means[c] / med, clk_slowest_mhz=float(np.nanmean(clocks[g][c])))
                   for c in means}
        full[g]["_spread_pct"] = 100 * (max(means.values()) / min(means.values()) - 1)
        full[g]["_median_us"] = med
        L += [f"## {g}", "", f"Spread {full[g]['_spread_pct']:.1f}%.", ""]
        L += sc.md_table(["method", "runs", "mean us", "min us", "max us", "range % of mean", "CV %", "slowest XCD MHz"],
                         [[bt.LABELS[c], full[g][c]["runs"], f"{full[g][c]['us']:.3f}", f"{full[g][c]['min']:.3f}",
                           f"{full[g][c]['max']:.3f}", f"{100 * (full[g][c]['max'] - full[g][c]['min']) / full[g][c]['us']:.2f}",
                           sc.fmt(full[g][c]["cv_pct"], ".2f"),
                           sc.fmt(full[g][c]["clk_slowest_mhz"], ".0f")] for c in METHODS if c in full[g]]) + [""]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(full=full), open(os.path.join(out, "summary.json"), "w"), indent=1)
    print("\n".join(L))


def main():
    spec = sc.worker_spec()
    if spec is not None:
        (reference if spec["method"] == "graph" else naive)(spec)
        return
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default=",".join(DEFAULT_GROUPS), help="comma separated; add glm5_direct for GLM-5")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--run-only", action="store_true", help="defer aggregation until all GPUs finish")
    ap.add_argument("--idle-s", type=float, default=IDLE_BEFORE_S, help="idle before every process (dry runs: less)")
    ap.add_argument("--reps", type=int, default=REPS)
    a = ap.parse_args()
    if a.reps < 1 or a.idle_s < 0:
        ap.error("--reps must be positive and --idle-s nonnegative")
    a.out = os.path.abspath(a.out)
    if not a.summary:
        run(a.groups.split(","), a.out, a.idle_s, a.reps)
    if not a.run_only:
        summary(a.out)


if __name__ == "__main__":
    main()
