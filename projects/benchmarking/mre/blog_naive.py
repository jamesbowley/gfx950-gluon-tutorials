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

The known-change test (--known-change): each base group against a partner with 31/32 of its work, in alternating
fresh processes; read1m's partner is unchanged (the control). One GPU per base group, as in Figure 1:
    ROCR_VISIBLE_DEVICES=6 python3 blog_naive.py --known-change --groups read64 --reps 10 --out OUT --run-only
    python3 blog_naive.py --known-change --summary --out OUT          # -> OUT/summary_known.md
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
KERNELS = dict(bt.KERNELS, gemm_pb_bf16=dict(kernel="gemm_pb", overrides=dict(
    dtype="bfloat16", label="GEMM 4096x4096x8192, 256x256 tile (power-bound), BF16")),
    skinny64_bf16=dict(kernel="skinny64", overrides=dict(dtype="bfloat16", label="GEMM M=64, N=65536, K=8192, "
                                                                                 "64x256 tile, BF16")))
# A loop of a memory-bound kernel sized from its FP16 twin's graph time (same bytes moved).
LOOP_REF = dict(skinny64_bf16="skinny64")
# Known change: each partner has 31/32 of its base's work on the same kernel, code path and grid
# (K a whole number of K tiles; the read keeps its workgroup count). read1m_same is the unchanged control.
PARTNERS = dict(read1m=("read1m_same", {}), read64=("read64_less", dict(nbytes=62 * sc.MIB)),
                glm5_direct=("glm5_direct_less", dict(K=1984)), gemm_pb_bf16=("gemm_pb_bf16_less", dict(K=7936)))
EXPECTED_PCT = dict(read1m=0.0, read64=-3.125, glm5_direct=-3.125, gemm_pb_bf16=-3.125)
BASE = {}
for _base, (_name, _extra) in PARTNERS.items():
    KERNELS[_name] = dict(KERNELS[_base], overrides=dict(KERNELS[_base]["overrides"], **_extra))
    BASE[_name] = _base
GROUPS = [*DEFAULT_GROUPS, "glm5_direct", "gemm_pb_bf16", *BASE, "skinny64_bf16"]
# The BF16 loop size comes from the warmed-up rotating time of the Figure 3 run on the same GPU.
BF16_REF = os.path.join(bc.ROOT, "figure3_bf16_dec15", "gpu5", "summary.json")
METHODS = bt.METHODS
IDLE_BEFORE_S = 60.0
WARM_S = 25.0
MEASURE_S = 5.0
REPS = 3


def loop_n(group):
    """A partner uses its base's loop size, so both time the same number of launches."""
    group = BASE.get(group, group)
    group = LOOP_REF.get(group, group)
    if group == "gemm_pb_bf16":
        with open(BF16_REF) as f:
            ref = json.load(f)[group][group]["rotating"]["us"]
    else:
        root = os.path.join(bc.ROOT, "glm5_direct_fig1_dec11") if group == "glm5_direct" else bc.ROOT
        with open(os.path.join(root, "tools", "summary.json")) as f:
            ref = json.load(f)["full"][group]["graph"]["us"]
    return max(1, int(round(bt.CALL_S * 1e6 / ref)))


def inputs(group):
    """One set of the kernel's inputs, seeded as the first copy of its rotating ring; (launch, info)."""
    import torch
    from timing_common import rotation
    k = KERNELS[group]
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
    direct = BASE.get(spec["group"], spec["group"]) == "glm5_direct"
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
    k = KERNELS[spec["group"]]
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


def one_spec(g, c, r, seed):
    s = dict(exp="naive", group=g, method=c, proc=c, mode="naive", rep=r, seed=seed + r, tag=f"{g}_{c}_r{r}",
             rocprof=bt.ROCPROF if c == "trace" else None)
    if c == "graph":
        s.update(conds=["graph"], warm=False, rounds=int(round((WARM_S + MEASURE_S) / MEASURE_S)),
                 block_s=MEASURE_S, scale=1.0)
    else:
        s.update(n=loop_n(g))
    return s


def specs(groups, seed=0, reps=REPS):
    out = []
    for r in range(reps):
        for g in groups:
            ms = list(METHODS)
            random.Random(seed + 100 * r + GROUPS.index(g)).shuffle(ms)
            out += [one_spec(g, c, r, seed) for c in ms]
    return out


def known_specs(bases, seed=0, reps=REPS):
    """The known-change test: per repeat, the methods in shuffled order, each timing the base and its partner in
    back-to-back fresh processes, with the order alternating so neither version always runs first."""
    out = []
    for r in range(reps):
        for g in bases:
            ms = list(METHODS)
            random.Random(seed + 100 * r + GROUPS.index(g)).shuffle(ms)
            for i, c in enumerate(ms):
                pair = (g, PARTNERS[g][0])
                out += [one_spec(v, c, r, seed) for v in (pair if (r + i) % 2 == 0 else pair[::-1])]
    return out


def run(groups, out, idle_s=IDLE_BEFORE_S, reps=REPS, known=False):
    todo = (known_specs if known else specs)(groups, reps=reps)
    for i, s in enumerate(todo):
        s["idle_s"] = idle_s
        if os.path.exists(os.path.join(out, s["tag"] + ".json")):
            continue
        print(f"[{i + 1}/{len(todo)}] {s['tag']}: idle {idle_s:g} s", flush=True)
        time.sleep(idle_s)
        bc.run_specs(__file__, [s], out, describe=lambda m: f"{m['result']['us']:.3f} us")


def reported_us(out, m):
    """The time the method reports; for the trace, the mean of the target's own dispatch durations."""
    u = m["result"]["us"]
    if m["method"] == "trace":
        t = bt.trace_rows(out, m)
        if not t or t["n"] != m["n"]:
            raise ValueError(f"{m['tag']}: expected {m['n']} target dispatches, got {t}")
        u = t["mean"]
    if not (np.isfinite(u) and u > 0):
        raise ValueError(f"{m['tag']}: invalid time {u}")
    return u


def summary(out):
    ms = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out, "*_r[0-9]*.json")))]
    idle_s, = {m.get("idle_s", IDLE_BEFORE_S) for m in ms}
    vals = collections.defaultdict(lambda: collections.defaultdict(list))
    clocks = collections.defaultdict(lambda: collections.defaultdict(list))
    for m in ms:
        c = m["method"]
        u = reported_us(out, m)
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


def known_summary(out):
    """Per base kernel and method: the change in reported time from base to partner, its 95% interval (Welch t on the
    process means, relative to the base mean) and the share of same-repeat process pairs that report the partner
    faster. A partner has 31/32 of the work, so a method that sees the change reports about -3.1%; for the
    unchanged control, 0% and about half the pairs."""
    from scipy import stats
    ms = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out, "*_r[0-9]*.json")))]
    vals = collections.defaultdict(dict)
    for m in ms:
        vals[(m["group"], m["method"])][m["rep"]] = reported_us(out, m)
    res, L = {}, ["# The known-change test (MI355X)", "",
                  "Each method timed each kernel and a version with 31/32 of its work (same kernel, code path and grid), "
                  "in alternating fresh processes, each after the Figure 1 idle. The 1 MiB read's partner is the same "
                  "kernel: the control. Change: partner mean / base mean - 1; interval: Welch t on the process means. "
                  "Right way: the share of same-repeat pairs in which the partner reports less time.", ""]
    for base, (partner, _) in PARTNERS.items():
        rows = []
        for c in METHODS:
            a, b = vals.get((base, c), {}), vals.get((partner, c), {})
            reps = sorted(set(a) & set(b))
            if len(reps) < 2:
                continue
            x, y = np.array([a[r] for r in reps]), np.array([b[r] for r in reps])
            pct = 100 * (y.mean() / x.mean() - 1)
            se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
            dof = se ** 4 / ((x.var(ddof=1) / len(x)) ** 2 / (len(x) - 1) + (y.var(ddof=1) / len(y)) ** 2 / (len(y) - 1))
            ci = 100 * stats.t.ppf(0.975, dof) * se / x.mean()
            right = float(np.mean(y < x))
            res.setdefault(base, {})[c] = dict(base_us=float(x.mean()), partner_us=float(y.mean()), pct=float(pct),
                                               ci95_pp=float(ci), right_share=right, pairs=len(reps),
                                               base_us_runs=x.tolist(), partner_us_runs=y.tolist())
            rows.append([bt.LABELS[c], len(reps), f"{x.mean():.3f}", f"{y.mean():.3f}", f"{pct:+.2f} ±{ci:.2f}",
                         f"{100 * right:.0f}%"])
        if rows:
            L += [f"## {base} against {partner} (expected {EXPECTED_PCT[base]:+.3f}%)", ""]
            L += sc.md_table(["method", "pairs", "base us", "partner us", "change % ± 95% pp", "partner faster"],
                             rows) + [""]
    open(os.path.join(out, "summary_known.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(expected_pct=EXPECTED_PCT, partners={k: v[0] for k, v in PARTNERS.items()}, results=res),
              open(os.path.join(out, "summary_known.json"), "w"), indent=1)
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
    ap.add_argument("--known-change", action="store_true",
                    help=f"time each of --groups ({', '.join(PARTNERS)}) against its 31/32-work partner")
    a = ap.parse_args()
    if a.reps < 1 or a.idle_s < 0:
        ap.error("--reps must be positive and --idle-s nonnegative")
    groups = a.groups.split(",")
    if a.known_change and not a.summary and not set(groups) <= set(PARTNERS):
        ap.error(f"--known-change takes base groups from: {', '.join(PARTNERS)}")
    a.out = os.path.abspath(a.out)
    if not a.summary:
        run(groups, a.out, a.idle_s, a.reps, a.known_change)
    if not a.run_only:
        (known_summary if a.known_change else summary)(a.out)


if __name__ == "__main__":
    main()
