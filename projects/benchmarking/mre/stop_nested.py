"""Stage 3 of stopping_method.md: how much does a new allocation add, and a new process on top of it?

Per process (identical arguments every time), per kernel: RINGS rings of the kernel's rotating sets
(stop_common's rule, max(8, ceil(512 MiB / D) + 1) sets), every ring separately allocated and set s
of every ring holding the same seed-s data, so rings differ only in where their buffers sit. After a
512 MiB flush read and PREHEAT_S of the kernel itself (ring 0), every ring is replayed for one
block, in a shuffled order, then again in the mirrored order (ROUNDS = 2: the order reversed), so a
linear drift cancels in each ring's mean. Same kernel throughout, so the power profile is constant.
The first SKIP_S of each block (a graph switch) is not used. Every tensor address is recorded.

Block length: the kernel's block_s in results/stop/story/params.json (one wobble cycle where the
cycle is strong, else 10 s; written by stop_story.py), or BLOCK_S below without it.

Analysis: the balanced nested random-effects model
    y[p, r, b] = mu + P[p] + R[p, r] + E[p, r, b]
(process, ring within process, block within ring), fitted by the analysis of variance (Searle,
Casella and McCulloch 1992, Variance Components, ch. 3; Montgomery, Design and Analysis of
Experiments, ch. 14):
    MS_E = sum (y - ring mean)^2 / (P R (B - 1))            E = s_E^2
    MS_R = B sum (ring mean - process mean)^2 / (P (R - 1))  E = s_E^2 + B s_R^2
    MS_P = R B sum (process mean - grand mean)^2 / (P - 1)   E = s_E^2 + B s_R^2 + R B s_P^2
95% intervals: s_E exact (chi-square); s_R and s_P from the exact interval of the ratio of each
level to the one below (MS_R / MS_E and MS_P / MS_R are F-distributed times 1 + that ratio), turned
into an SD with the estimated lower level. Negative estimates are reported as 0.

Unit decision (fixed in the plan before the runs): if the upper bound of s_P is below half of s_R,
the independent unit is a ring in one process; otherwise a process.

    HIP_VISIBLE_DEVICES=4 python3 stop_nested.py --procs 6         # -> results/stop/nested/, about 3 h
    python3 stop_nested.py --summary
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

OUT = os.path.join(sc.RESULTS, "nested")
KERNELS = ["gemm_pb", "gemm_short", "read64", "skinny64_nt"]
BLOCK_S = dict(gemm_pb=33.0, gemm_short=33.0, read64=10.0, skinny64_nt=10.0)
RINGS = 8
ROUNDS = 2
PREHEAT_S = 60.0
SKIP_S = 1.0
PARAMS = os.path.join(sc.RESULTS, "story", "params.json")


def block_s(kernel):
    if os.path.exists(PARAMS):
        p = json.load(open(PARAMS)).get(kernel, {})
        if p.get("block_s"):
            return float(p["block_s"])
    return BLOCK_S.get(kernel, 10.0)


def build_ring(name):
    """One ring of separately allocated sets; set s holds seed-s data in every ring. (launchers, ptrs, sets)."""
    import torch
    from timing_common import kernels
    spec = sc.KERNELS[name]
    launchers, ptrs, sets, s = [], [], None, 0
    while sets is None or s < sets:
        torch.manual_seed(s)
        if spec["kind"] == "gemm":
            launch, check, inf = kernels.make_skinny(spec["K"], M=spec["M"], N=spec["N"], tile=spec["tile"],
                                                     hints=spec.get("hints"))
        else:
            launch, check, inf = kernels.make_read(spec["nbytes"])
        if s == 0:
            check()
            sets = sc.n_sets(inf["bytes"])
        ptrs.append([int(t.data_ptr()) for t in inf["tensors"]])
        launchers.append(launch)
        s += 1
    return launchers, ptrs, sets


def ring_order(tag, rounds=ROUNDS, rings=RINGS):
    rng = random.Random(zlib.crc32(tag.encode()))
    order = []
    for i in range(rounds):
        if i % 2 == 0:
            o = list(range(rings))
            rng.shuffle(o)
        else:
            o = order[-rings:][::-1]
        order += o
    return order


def worker(spec):
    import torch
    from timing_common import boundary
    out, tag, k = spec["out"], spec["tag"], spec["scale"]
    wall_proc = time.time()
    rings, keep, info = [], [], []
    for i in range(RINGS):
        launchers, ptrs, sets = build_ring(spec["kernel"])
        g, n, _ = sc.graph(launchers)
        rings.append(g)
        keep.append(launchers)
        info.append(dict(ring=i, n=n, sets=sets, ptrs=ptrs))
    torch.cuda.synchronize()
    sc.flush_read()
    order = ring_order(tag)
    segs = [(rings[0], PREHEAT_S * k)] + [(rings[j], spec["block_s"] * k) for j in order]
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(1.0)
        wall_start = time.time()
        r = boundary.run_chain(segs)
        wall_end = time.time()
        time.sleep(1.0)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, rings=info, order=order, replays=int(r["replays"]), wall_proc=wall_proc,
                      wall_start=wall_start, wall_end=wall_end, env=sc.environment()))


def describe(m):
    return f"{m['kernel']} proc {m['proc']}: {len(m['rings'])} rings, {m['block_s']:g} s blocks, {m['replays']} replays"


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def blocks_of(out, tag):
    """Per block in run order: (ring, mean us per dispatch, replay SD us, replays), first SKIP_S dropped."""
    m = json.load(open(os.path.join(out, tag + ".json")))
    z = np.load(os.path.join(out, tag + "_replays.npz"))
    res = []
    for b, j in enumerate(m["order"]):
        s = z["seg"] == b + 1
        span, end = z["us"][s], z["end_s"][s]
        t = end - (end[0] - span[0] / 1e6)
        v = span[t > SKIP_S * m["scale"]] / m["rings"][j]["n"]
        res.append((j, float(v.mean()), float(v.std(ddof=1)), len(v)))
    return m, res


def components(Y):
    """Nested analysis of variance of Y[P, R, B] (%): dict(block, allocation, process) of dict(sd, lo, hi)
    plus the mean squares."""
    from scipy import stats
    P, R, B = Y.shape
    ring = Y.mean(axis=2)
    proc = ring.mean(axis=1)
    grand = proc.mean()
    dfE, dfR, dfP = P * R * (B - 1), P * (R - 1), P - 1
    MSE = float(((Y - ring[:, :, None]) ** 2).sum() / dfE)
    MSR = float(B * ((ring - proc[:, None]) ** 2).sum() / dfR)
    MSP = float(R * B * ((proc - grand) ** 2).sum() / dfP)
    sE = np.sqrt(MSE)
    out = dict(block=dict(sd=float(sE), lo=float(sE * np.sqrt(dfE / stats.chi2.ppf(0.975, dfE))),
                          hi=float(sE * np.sqrt(dfE / stats.chi2.ppf(0.025, dfE))), df=dfE))

    def level(MS_hi, MS_lo, d1, d2, c):
        # MS_hi / MS_lo ~ (1 + phi) F(d1, d2), phi = c s^2 / E[MS_lo]
        F = MS_hi / MS_lo
        phi = F - 1
        lo = F / stats.f.ppf(0.975, d1, d2) - 1
        hi = F / stats.f.ppf(0.025, d1, d2) - 1
        sd = lambda ph: float(np.sqrt(max(0.0, ph) * MS_lo / c))
        return dict(sd=sd(phi), lo=sd(lo), hi=sd(hi), F=float(F), p=float(stats.f.sf(F, d1, d2)), df=(d1, d2))

    out["allocation"] = level(MSR, MSE, dfR, dfE, B)
    out["process"] = level(MSP, MSR, dfP, dfR, R * B)
    out["ms"] = dict(E=MSE, R=MSR, P=MSP)
    return out


def decide(c):
    if c["process"]["hi"] < 0.5 * c["allocation"]["sd"]:
        return "ring", (f"process SD upper bound {c['process']['hi']:.3f}% < half the allocation SD "
                        f"({c['allocation']['sd']:.3f}% / 2): the unit is a ring in one process")
    return "process", (f"process SD upper bound {c['process']['hi']:.3f}% >= half the allocation SD "
                       f"({c['allocation']['sd']:.3f}% / 2): the unit is a process")


def load_all(out=OUT):
    """Per kernel: Y[P, R, B] (% vs grand mean), within_half[P, R] (each ring's 95% half-width from its
    replays, as if they were independent), the components, the unit decision and per-unit overheads."""
    res = {}
    if not os.path.isdir(out):
        return res
    by_k = {}
    for p in sorted(glob.glob(os.path.join(out, "*_p*.json"))):
        tag = os.path.basename(p)[:-5]
        if not os.path.exists(os.path.join(out, tag + "_replays.npz")):
            continue
        m, bl = blocks_of(out, tag)
        by_k.setdefault(m["kernel"], []).append((m, bl))
    for k, runs in by_k.items():
        runs.sort(key=lambda x: x[0]["proc"])
        P = len(runs)
        R = len(runs[0][0]["rings"])
        B = len(runs[0][0]["order"]) // R
        if P < 2:
            continue
        Y = np.zeros((P, R, B))
        H = np.zeros((P, R))
        cnt = np.zeros((P, R), int)
        for i, (m, bl) in enumerate(runs):
            sd_n = np.zeros(R)
            n_n = np.zeros(R)
            for j, mean, sd, n in bl:
                Y[i, j, cnt[i, j]] = mean
                cnt[i, j] += 1
                sd_n[j] += sd ** 2 * n
                n_n[j] += n
            H[i] = 1.96 * np.sqrt(sd_n / n_n) / np.sqrt(n_n)
        grand = Y.mean()
        Yp = 100 * (Y / grand - 1)
        c = components(Yp)
        unit, why = decide(c)
        build = float(np.median([m["wall_start"] - m["wall_proc"] for m, _ in runs]))
        res[k] = dict(y=Yp, within_half=100 * H / grand, components=c, unit=unit, decision=why,
                      block_s=float(runs[0][0]["block_s"]), grand_us=float(grand), procs=P, rings=R,
                      overhead_s=SKIP_S if unit == "ring" else build + PREHEAT_S, build_s=build)
    return res


def same_twice(d, rng, draws=400):
    """The same kernel measured twice. naive: two rings of one process, each with its replay-based
    interval. unit: k units against k units (rings of one process, or processes), Welch's t on the
    unit means. Returns intervals and the fraction that exclude 0."""
    from scipy import stats
    Y, H = d["y"], d["within_half"]
    P, R, B = Y.shape
    ring = Y.mean(axis=2)
    naive, unit = [], []
    for _ in range(draws):
        p = rng.integers(P)
        a, b = rng.choice(R, 2, replace=False)
        diff = ring[p, b] - ring[p, a]
        half = np.sqrt(H[p, a] ** 2 + H[p, b] ** 2)
        naive.append((diff - half, diff + half))
        if d["unit"] == "ring":
            p = rng.integers(P)
            idx = rng.permutation(R)
            k = R // 2
            xa, xb = ring[p, idx[:k]], ring[p, idx[k:2 * k]]
        else:
            idx = rng.permutation(P)
            k = P // 2
            xa, xb = ring[idx[:k]].mean(axis=1), ring[idx[k:2 * k]].mean(axis=1)
        unit.append(welch(xb, xa))
    rate = lambda iv: float(np.mean([lo > 0 or hi < 0 for lo, hi in iv]))
    return dict(naive=naive, unit=unit, naive_rate=rate(naive), unit_rate=rate(unit), k=k, unit_name=d["unit"])


def welch(xb, xa, conf=0.95):
    """Welch's (1947) interval for mean(xb) - mean(xa)."""
    from scipy import stats
    na, nb = len(xa), len(xb)
    va, vb = np.var(xa, ddof=1) / na, np.var(xb, ddof=1) / nb
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1)) if se > 0 else na + nb - 2
    h = stats.t.ppf(0.5 + conf / 2, df) * se
    d = float(np.mean(xb) - np.mean(xa))
    return (d - h, d + h)


def summary(out):
    data = load_all(out)
    L = ["# Allocation and process (stage 3)", "",
         f"Per process and kernel: {RINGS} rings (same data, separate allocations), one block each per round, "
         f"{ROUNDS} rounds (shuffled, then mirrored), after {PREHEAT_S:g} s of the kernel. Components: nested analysis "
         "of variance on block means (% of the grand mean); intervals 95%.", ""]
    rows = []
    for k, d in data.items():
        c = d["components"]
        rows.append([k, d["procs"], d["rings"], f"{d['block_s']:g}", f"{d['grand_us']:.3f}"]
                    + [f"{c[n]['sd']:.3f} ({c[n]['lo']:.3f} to {c[n]['hi']:.3f})" for n in ("block", "allocation", "process")]
                    + [f"{c['allocation']['p']:.2g}", f"{c['process']['p']:.2g}", d["unit"]])
    L += sc.md_table(["kernel", "processes", "rings", "block s", "mean us", "block SD %", "allocation SD %", "process SD %",
                      "p (allocation = 0)", "p (process = 0)", "unit"], rows)
    L += [""] + [f"- **{k}:** {d['decision']}" for k, d in data.items()]
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump({k: dict(components=d["components"], unit=d["unit"], decision=d["decision"], block_s=d["block_s"],
                       grand_us=d["grand_us"], build_s=d["build_s"], ring_means=d["y"].mean(axis=2).tolist())
               for k, d in data.items()}, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(txt)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--kernels", default=",".join(KERNELS))
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the preheat and block durations")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    bus = sc.visible_bdf().split(":")[1]
    kernels = a.kernels.split(",")
    specs = []
    for p in range(a.procs):
        ks = kernels[p % len(kernels):] + kernels[:p % len(kernels)]  # rotate which kernel follows which
        specs += [dict(tag=f"{kk}_b{bus}_p{p}", kernel=kk, proc=p, scale=a.scale, block_s=block_s(kk)) for kk in ks]
    sc.run_specs(__file__, specs, a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
