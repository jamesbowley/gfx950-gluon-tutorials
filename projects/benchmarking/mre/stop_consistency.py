"""Consistency of steady state and of the short stopping rules, between processes and between GPUs.

One process per kernel (a fresh allocation every time): build gemm_pb (the preheat) and the kernel,
then, with the 1 ms sampler running, PREHEAT_S of gemm_pb followed straight away by the kernel for
DURATION_S[kernel], an event after every 4 ms replay. No cooling: every kernel starts from the same
standard state (a GPU at the end of 30 s of the power-bound GEMM). --procs rounds, each over every
kernel in a shuffled order. Several GPUs run at once (one instance each, the same --out); the
tags carry the GPU's PCI bus.

    HIP_VISIBLE_DEVICES=4 python3 stop_consistency.py --procs 4 &   # one per GPU, in parallel
    python3 stop_consistency.py --summary                           # -> consistency/summary.md

Per kernel, from the kernel's own segment: steady (the mean over its last 60 s) and the short rules
of stop_sim read from the same replays. Spread between processes on one GPU, spread between GPUs
(of the per-GPU means), and each rule's offset from the same process's steady value.
"""

import argparse
import glob
import json
import os
import random
import time
import zlib

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "consistency")
PREHEAT_S = 30.0
DURATION_S = dict(gemm_pb=300.0, gemm_short_pb=300.0, skinny64=180.0, skinny64_nt=180.0)
DEFAULT_S = 90.0
STEADY_S = 60.0
RULES = ["fixed 0.25 s", "warm 1 s + 2 s", "warm 10 s + 30 s", "drift 0.25%", "nvbench stdrel",
         "nvbench entropy"]


def duration(kernel):
    return DURATION_S.get(kernel, DEFAULT_S)


def worker(spec):
    import torch
    from timing_common import boundary
    out, tag, k = spec["out"], spec["tag"], spec["scale"]
    pre_l, _ = sc.build("gemm_pb", seed=1000 + spec["proc"])
    g_pre, n_pre, _ = sc.graph(pre_l)
    ker_l, info = sc.build(spec["kernel"], seed=spec["proc"])
    g, n, _ = sc.graph(ker_l)
    torch.cuda.synchronize()
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(1.0)
        r = boundary.run_chain([(g_pre, PREHEAT_S * k), (g, duration(spec["kernel"]) * k)])
        time.sleep(1.0)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, info=info, n=[n_pre, n], replays=int((r["seg"] == 1).sum()),
                      us=float(r["us"][r["seg"] == 1].mean() / n), env=sc.environment()))


def describe(m):
    return f"{m['kernel']} proc {m['proc']}: {m['replays']} replays, {m['us']:.3f} us per dispatch"


def specs_for(procs, kernels, scale, bdf):
    bus = bdf.split(":")[1]
    specs = []
    for p in range(procs):
        block = [dict(tag=f"{kk}_b{bus}_p{p}", kernel=kk, proc=p, scale=scale) for kk in kernels]
        random.Random(zlib.crc32(f"{bus}-{p}".encode())).shuffle(block)
        specs += block
    return specs


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def kernel_segment(out, tag):
    m, r = sc.load_replays(out, tag)
    s = r["seg"] == 1
    return m, {key: v[s] for key, v in r.items()}


def analyse(out):
    import stop_sim as ss
    rules = {r["name"]: r for r in ss.rules()}
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "*_p*.json"))):
        tag = os.path.basename(p)[:-5]
        m, r = kernel_segment(out, tag)
        pm = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
        T = sc.duration(r)
        steady = sc.mean_between(r, T - min(STEADY_S, T / 2), T)
        vals = {"steady (last 60 s)": steady}
        for name in RULES:
            v = ss.apply(rules[name], r, pm, T)
            vals[name] = v[0] if v is not None else float("nan")
        st = sc.pm_between(pm, r["start_s"][0] + T - min(STEADY_S, T / 2), r["start_s"][0] + T)
        rows.append(dict(tag=tag, kernel=m["kernel"], bdf=m["bdf"], proc=m["proc"], seconds=T, vals=vals,
                         ppt=st.get("ppt"), socket_w=st.get("socket_w"), socket_c=st.get("socket_c")))
    return rows


def summary(out):
    f = sc.fmt
    rows = analyse(out)
    if not rows:
        print("no runs")
        return
    kernels = [k for k in sc.KERNELS if any(x["kernel"] == k for x in rows)]
    gpus = sorted({x["bdf"] for x in rows})
    names = ["steady (last 60 s)"] + RULES
    L = ["# Consistency between processes and GPUs", "",
         f"Every process: {PREHEAT_S:g} s of gemm_pb, then the kernel back to back (no idle), a fresh allocation "
         f"per process. GPUs: {', '.join(gpus)} (run at the same time). Steady: the mean over the kernel's last "
         "60 s. Within GPU: (max - min) / mean over the processes on one GPU, averaged over GPUs (SD in "
         "brackets). Between GPUs: (max - min) / mean of the per-GPU means. Offset: the rule against the same "
         "process's steady value, mean over all processes (min to max).", ""]
    hdr = ["kernel", "rule", "within GPU %", "between GPUs %", "offset vs steady %"]
    tab = []
    res = {}
    for k in kernels:
        xs = [x for x in rows if x["kernel"] == k]
        for name in names:
            per_gpu = {g: np.array([x["vals"][name] for x in xs if x["bdf"] == g]) for g in gpus}
            per_gpu = {g: v[np.isfinite(v)] for g, v in per_gpu.items() if np.isfinite(v).any()}
            within = [100 * np.ptp(v) / v.mean() for v in per_gpu.values() if len(v) > 1]
            sd = [100 * v.std(ddof=1) / v.mean() for v in per_gpu.values() if len(v) > 1]
            means = np.array([v.mean() for v in per_gpu.values()])
            between = 100 * np.ptp(means) / means.mean() if len(means) > 1 else float("nan")
            off = [100 * (x["vals"][name] / x["vals"]["steady (last 60 s)"] - 1) for x in xs]
            off = [o for o in off if np.isfinite(o)]
            res[(k, name)] = dict(within=float(np.mean(within)) if within else None, between=float(between),
                                  offset=float(np.mean(off)) if off else None)
            tab.append([k, name, f"{f(np.mean(within) if within else None, '.2f')} ({f(np.mean(sd) if sd else None, '.2f')})",
                        f(between, ".2f"),
                        f"{f(np.mean(off), '+.2f')} ({f(min(off), '+.2f')} to {f(max(off), '+.2f')})" if off else "NaN"])
    L += sc.md_table(hdr, tab)
    L += ["", "## Steady time per GPU (us per dispatch; mean, and range over processes)", ""]
    tab = []
    for k in kernels:
        line = [k]
        for g in gpus:
            v = np.array([x["vals"]["steady (last 60 s)"] for x in rows if x["kernel"] == k and x["bdf"] == g])
            line.append(f"{v.mean():.3f} ({v.min():.3f}-{v.max():.3f})" if len(v) else "n/a")
        ppt = np.nanmean([x["ppt"] if x["ppt"] is not None else np.nan for x in rows if x["kernel"] == k])
        line.append(f(float(ppt), ".2f"))
        tab.append(line)
    L += sc.md_table(["kernel"] + gpus + ["PPT"], tab)
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump(dict(rows=rows, table={f"{k} | {n}": v for (k, n), v in res.items()}),
              open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print(txt)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--kernels", default=",".join(sc.KERNELS))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    kernels = a.kernels.split(",")
    for k in kernels:
        assert k in sc.KERNELS, k
    specs = specs_for(a.procs, kernels, a.scale, sc.visible_bdf())
    sc.run_specs(__file__, specs, a.out, describe=describe)


if __name__ == "__main__":
    main()
