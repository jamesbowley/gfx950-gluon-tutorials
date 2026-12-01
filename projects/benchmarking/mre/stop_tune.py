"""Phase 4 of the stopping-time study: do short measurements rank AITER GEMM configs correctly?

Configs of AITER's gfx950 Gluon a16w16 kernel (tile, GROUP_SIZE_M, schedule_hint):
  square  M = N = 4096, K = 8192: BLOCK_M, BLOCK_N in {64, 128, 256}, GROUP_SIZE_M in {1, 4},
          schedule in {mfma-schedule, none}: 36 configs
  m64     M = 64, N = 65536, K = 8192: BLOCK_M 64, BLOCK_N in {64, 128, 256}, GROUP_SIZE_M in
          {1, 4, 8}, schedule in {mfma-schedule, none}: 18 configs
All configs of a shape share the rotating input sets (max(8, ceil(256 MiB / D) + 2)); each config's
first set is checked against torch.

Runs per shape and rep (one process each; the 1 ms sampler throughout):
  reference  PREHEAT_S of gemm_pb, then two passes over the configs (each in its own shuffled
             order): REF_WARM_S of untimed-by-the-analysis replays, then REF_S. Reference time:
             the mean of the two passes' REF_S means.
  cold       from a cool GPU (up to 5 min idle first), every config in a shuffled order for
             SWEEP_S, an event after every replay, then stage 2 of the two-stage rule
  preheat    the same after PREHEAT_S of gemm_pb
Rules (from each config's replays in cold / preheat, in the order the tuner ran them):
  fixed T      the mean over the config's first T s
  drift x%     blocks of 0.1 s; stop at the first block whose mean is within x% of the previous one
  two-stage    fixed 0.1 s for all, then the TOP_K fastest measured again for STAGE2_S each, at the
               end of the sweep (real replays); ranking: the TOP_K by stage 2, then the rest
Per rule: error (median and max |estimate / reference - 1| over configs), Kendall tau against the
reference, regret (reference time of the config the rule picks against the best one), cost (s of
timed replays). Durations x --scale.

    HIP_VISIBLE_DEVICES=4 python3 stop_tune.py --reps 2    # ~1.3 h -> results/stop/tune/
    python3 stop_tune.py --summary
"""

import argparse
import glob
import itertools
import json
import os
import random
import time
import zlib

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "tune")
SHAPES = {
    "square": dict(M=4096, N=4096, K=8192,
                   configs=[dict(tile=(bm, bn), gsm=g, sched=s) for bm, bn, g, s in
                            itertools.product((64, 128, 256), (64, 128, 256), (1, 4), ("mfma-schedule", ""))]),
    "m64": dict(M=64, N=65536, K=8192,
                configs=[dict(tile=(64, bn), gsm=g, sched=s) for bn, g, s in
                         itertools.product((64, 128, 256), (1, 4, 8), ("mfma-schedule", ""))]),
}
CONDITIONS = ["reference", "cold", "preheat"]
PREHEAT_S = 60.0
REF_WARM_S = 2.0
REF_S = 5.0
SWEEP_S = 2.0
TOP_K = 4
STAGE1_S = 0.1
STAGE2_S = 1.0
DRIFT_BLOCK_S = 0.1
COOL_MAX_S = 300.0
FIXED = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
DRIFTS = [0.1, 0.25, 0.5, 1.0]


def cname(c):
    return f"{c['tile'][0]}x{c['tile'][1]} g{c['gsm']} {'mfma' if c['sched'] else 'nosched'}"


def build_shape(shape):
    """(graphs, dispatches per replay, sets, launchers) for every config of the shape. The
    launchers hold the tensors the graphs use: keep them alive with the graphs."""
    import torch
    from timing_common import kernels
    S = SHAPES[shape]
    M, N, K = S["M"], S["N"], S["K"]
    sets = sc.n_sets((M * K + N * K + M * N) * 2)
    xw = []
    for s in range(sets):
        torch.manual_seed(s)
        xw.append((torch.randn((M, K), device="cuda", dtype=torch.float16),
                   torch.randn((N, K), device="cuda", dtype=torch.float16)))
    graphs, ns, keep = [], [], []
    for c in S["configs"]:
        launchers = []
        keep.append(launchers)
        for s, (x, w) in enumerate(xw):
            launch, check, _ = kernels.make_skinny(K, M=M, N=N, tile=tuple(c["tile"]), x=x, w=w,
                                                   group_size_m=c["gsm"], schedule=c["sched"])
            if s == 0:
                check()
            launchers.append(launch)
        g, n, _ = sc.graph(launchers)
        graphs.append(g)
        ns.append(n)
    torch.cuda.synchronize()
    sc.flush_read()
    return graphs, ns, sets, keep


def worker(spec):
    import torch
    from timing_common import boundary
    out, tag, k = spec["out"], spec["tag"], spec["scale"]
    graphs, ns, sets, _keep = build_shape(spec["shape"])
    pre = None
    if spec["cond"] in ("reference", "preheat"):
        launchers, _ = sc.build("gemm_pb")
        pre = sc.graph(launchers)[0]
    torch.cuda.synchronize()
    rng = random.Random(zlib.crc32(tag.encode()))
    nc = len(graphs)
    meta = dict(spec, n=ns, sets=sets, configs=[cname(c) for c in SHAPES[spec["shape"]]["configs"]])
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(1.0)
        if pre is not None:
            boundary.run(pre, PREHEAT_S * k)
        if spec["cond"] == "reference":
            passes = []
            for _ in range(2):
                order = list(range(nc))
                rng.shuffle(order)
                res = {}
                for i in order:
                    r = boundary.run_chain([(graphs[i], REF_WARM_S * k), (graphs[i], REF_S * k)])
                    res[i] = float(r["us"][r["seg"] == 1].mean() / ns[i])
                passes.append(dict(order=order, us=[res[i] for i in range(nc)]))
            meta.update(passes=passes, ref_us=list(np.mean([p["us"] for p in passes], axis=0)), replays=0)
        else:
            order = list(range(nc))
            rng.shuffle(order)
            us, cfg, ends = [], [], []
            for i in order:
                r = boundary.run(graphs[i], SWEEP_S * k)
                us.append(r["us"] / ns[i])
                cfg.append(np.full(len(r["us"]), i, dtype=np.int16))
            us_all = np.concatenate(us)
            cfg_all = np.concatenate(cfg)
            # stage 2 of the two-stage rule: the TOP_K fastest by the first STAGE1_S, measured again
            s1 = stage1(us_all, cfg_all, ns, STAGE1_S * k)
            top = [int(i) for i in np.argsort(s1)[:TOP_K]]
            s2 = {}
            for i in top:
                r = boundary.run(graphs[i], STAGE2_S * k)
                s2[i] = float(r["us"].mean() / ns[i])
            np.savez_compressed(os.path.join(out, tag + "_sweep.npz"), us=us_all, cfg=cfg_all)
            meta.update(order=order, stage2_top=top, stage2_us=[s2[i] for i in top], replays=int(len(us_all)))
        time.sleep(1.0)
    meta["env"] = sc.environment()
    sc.save_json(os.path.join(out, tag + ".json"), meta)


def stage1(us, cfg, ns, T):
    """Mean us per dispatch over each config's first T s."""
    est = np.full(len(ns), np.nan)
    for i in range(len(ns)):
        u = us[cfg == i]
        t = np.cumsum(u * ns[i]) / 1e6
        s = t <= max(T, t[0])
        est[i] = u[s].mean()
    return est


def describe(m):
    if m["cond"] == "reference":
        best = int(np.argmin(m["ref_us"]))
        return f"{m['shape']} reference: best {m['configs'][best]} {m['ref_us'][best]:.3f} us"
    return f"{m['shape']} {m['cond']}: {m['replays']} replays over {len(m['configs'])} configs"


def specs_for(reps, scale):
    specs = []
    for rep in range(reps):
        for shape in SHAPES:
            for cond in CONDITIONS:
                specs.append(dict(tag=f"{shape}_{cond}_r{rep}", shape=shape, cond=cond, rep=rep, scale=scale,
                                  cool=cond == "cold"))
    return specs


# ---------------------------------------------------------------------------------------
# rules and analysis
# ---------------------------------------------------------------------------------------
def rule_estimates(m, z):
    """{rule: (estimates per config, cost s)} for one cold / preheat run."""
    us, cfg, ns = z["us"], z["cfg"], m["n"]
    nc = len(ns)
    per = []
    for i in range(nc):
        u = us[cfg == i]
        per.append((u, np.cumsum(u * ns[i]) / 1e6))
    out = {}
    for T in FIXED:
        T = T * m["scale"]
        est, cost = np.zeros(nc), 0.0
        for i, (u, t) in enumerate(per):
            s = t <= max(T, t[0])
            est[i] = u[s].mean()
            cost += t[s][-1]
        out[f"fixed {T / m['scale']:g} s"] = (est, cost)
    for x in DRIFTS:
        est, cost = np.zeros(nc), 0.0
        for i, (u, t) in enumerate(per):
            b = np.floor(t / (DRIFT_BLOCK_S * m["scale"])).astype(int)
            cnt = np.bincount(b)
            means = np.bincount(b, weights=u) / np.maximum(cnt, 1)
            full = np.nonzero(cnt)[0]
            stop = full[-1]
            for j in range(1, len(full)):
                if abs(means[full[j]] / means[full[j - 1]] - 1) * 100 < x:
                    stop = full[j]
                    break
            est[i] = means[stop]
            cost += t[b <= stop][-1]
        out[f"drift {x:g}%"] = (est, cost)
    out = {k: dict(est=e, key=e, cost=c) for k, (e, c) in out.items()}
    s1 = out[f"fixed {STAGE1_S:g} s"]
    est, key = s1["est"].copy(), s1["est"].copy()
    top = m["stage2_top"]
    est[top] = m["stage2_us"]
    key[top] = np.array(m["stage2_us"]) - 1e6  # the stage-2 configs rank ahead of the rest
    out["two-stage"] = dict(est=est, key=key, cost=s1["cost"] + len(top) * STAGE2_S * m["scale"])
    return out


def summary(out):
    from scipy.stats import kendalltau
    f = sc.fmt
    L = ["# Tuning AITER GEMM configs with short measurements", "",
         "Reference: after a preheat, two passes over the configs (each config: warm-up, then a longer window); "
         "the mean of the two. Per rule and condition: error (median and max |estimate / reference - 1| over configs), "
         "Kendall tau against the reference ranking, regret (reference time of the rule's pick against the best), cost "
         "(s of timed replays for the whole sweep). Means over reps (max regret over reps in brackets).", ""]
    res = {}
    for shape in SHAPES:
        refs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out, f"{shape}_reference_r*.json")))]
        if not refs:
            continue
        ref = np.mean([r["ref_us"] for r in refs], axis=0)
        names = refs[0]["configs"]
        S = SHAPES[shape]
        flops = 2 * S["M"] * S["N"] * S["K"]
        L += [f"## {shape}: M={S['M']}, N={S['N']}, K={S['K']}, {len(names)} configs", "", "### Reference ranking", ""]
        o = np.argsort(ref)
        tab = []
        for rank, i in enumerate(o):
            ps = [p["us"][i] for r in refs for p in r["passes"]]
            tab.append([rank + 1, names[i], f(ref[i], ".3f"), f(flops / ref[i] / 1e6, ".0f"),
                        f(100 * (ref[i] / ref[o[0]] - 1), "+.2f"), f(100 * np.ptp(ps) / ref[i], ".2f")])
        L += sc.md_table(["rank", "config", "us", "TFLOP/s", "vs best %", "spread over passes %"], tab)
        tau_ref = [kendalltau(refs[0]["passes"][0]["us"], r["passes"][1]["us"])[0] for r in refs]
        L += ["", f"Tau between passes (pass 1 of the first reference against pass 2 of each): "
              + ", ".join(f(t, ".3f") for t in tau_ref), ""]
        rows = {}
        for cond in ("cold", "preheat"):
            for p in sorted(glob.glob(os.path.join(out, f"{shape}_{cond}_r*.json"))):
                m = json.load(open(p))
                z = np.load(p[:-5] + "_sweep.npz")
                for rule, v in rule_estimates(m, z).items():
                    err = np.abs(v["est"] / ref - 1) * 100
                    pick = int(np.argmin(v["key"]))
                    rows.setdefault((cond, rule), []).append(dict(
                        err_med=float(np.median(err)), err_max=float(err.max()),
                        tau=float(kendalltau(v["key"], ref)[0]),
                        regret=float(100 * (ref[pick] / ref.min() - 1)), cost=float(v["cost"]), pick=names[pick]))
        L += ["### Rules", ""]
        tab = []
        for (cond, rule), xs in rows.items():
            mn = lambda k: float(np.mean([x[k] for x in xs]))
            tab.append([cond, rule, f(mn("err_med"), ".2f"), f(mn("err_max"), ".2f"), f(mn("tau"), ".3f"),
                        f"{f(mn('regret'), '.2f')} ({f(max(x['regret'] for x in xs), '.2f')})", f(mn("cost"), ".1f"),
                        ", ".join(sorted({x["pick"] for x in xs})), len(xs)])
        L += sc.md_table(["condition", "rule", "error median %", "error max %", "tau", "regret %", "cost s", "picks", "runs"],
                         tab)
        L.append("")
        res[shape] = dict(ref_us=list(ref), configs=names,
                          rules={f"{c} | {r}": xs for (c, r), xs in rows.items()})
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(txt)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    sc.run_specs(__file__, specs_for(a.reps, a.scale), a.out, cool_max_s=COOL_MAX_S * a.scale, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
