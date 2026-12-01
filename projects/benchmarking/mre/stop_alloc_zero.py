"""E2b: the allocation effect with the input data fixed, and with zeroed inputs as a baseline.

Like stop_alloc (E2), with four groups of the kernel's rotating sets, every set's inputs either
seed 0 or zeros:
  A  seed 0
  B  seed 0, a new allocation (the same data at new addresses)
  Y  zeros
  Z  zeros, a new allocation
Zero inputs toggle no bits, so the GEMM draws much less power: Y and Z show the allocation effect
without any effect of the data on power, in a different (lower-power) regime. Blocks of 10 s in
the order ABYZZYBA ABYZZYBA after 30 s of gemm_pb (seed 100), then COOL_S idle and the same again.

    B vs A    allocation, real data          Z vs Y    allocation, zero data
    Y vs A    zero against real data (power)  A across processes: the process (same seed)

    HIP_VISIBLE_DEVICES=4 python3 stop_alloc_zero.py --procs 4
    python3 stop_alloc_zero.py --summary      # -> results/stop/alloc_zero/summary.md
"""

import argparse
import glob
import json
import os
import time

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "alloc_zero")
KERNELS = ["gemm_pb", "gemm_short"]
GROUPS = dict(A=0, B=0, Y=None, Z=None)  # seed, or None for zeros
PATTERN = "ABYZZYBA" * 2
BLOCK_S = 10.0
PREHEAT_S = 30.0
COOL_S = 120.0
SKIP_S = 1.0


def build_zero(name):
    """sc.build with every input set zeroed (outputs as usual)."""
    import torch
    from timing_common import kernels
    spec = sc.KERNELS[name]
    M, N, K = spec["M"], spec["N"], spec["K"]
    sets = sc.n_sets((M * K + N * K + M * N) * 2)
    launchers, ptrs = [], []
    for s in range(sets):
        x = torch.zeros((M, K), device="cuda", dtype=torch.float16)
        w = torch.zeros((N, K), device="cuda", dtype=torch.float16)
        launch, check, inf = kernels.make_skinny(K, M=M, N=N, tile=spec["tile"], x=x, w=w, hints=spec.get("hints"))
        if s == 0:
            check()
        ptrs.append([int(t.data_ptr()) for t in inf["tensors"]])
        launchers.append(launch)
    torch.cuda.synchronize()
    sc.flush_read()
    return launchers, dict(sets=sets, data_ptrs=ptrs, seed=None, zeros=True)


def worker(spec):
    import torch
    import stop_xcd
    from timing_common import boundary
    out, tag, k = spec["out"], spec["tag"], spec["scale"]
    graphs, keep, info, xprobe = {}, {}, {}, {}
    for gname, seed in GROUPS.items():
        if seed is None:
            launchers, inf = build_zero(spec["kernel"])
        else:
            launchers, inf = sc.build(spec["kernel"], seed=seed)
        _, n, _ = sc.graph(launchers)
        xprobe[gname] = torch.full((256,), -1, device="cuda", dtype=torch.int32)
        stop_xcd.xcc_probe_kernel[(256,)](xprobe[gname])
        g = torch.cuda.CUDAGraph()
        st = torch.cuda.Stream()
        with torch.cuda.stream(st), torch.cuda.graph(g):
            stop_xcd.xcc_probe_kernel[(256,)](xprobe[gname])
            for i in range(n):
                launchers[i % len(launchers)]()
        torch.cuda.synchronize()
        graphs[gname], keep[gname], info[gname] = (g, n), launchers, inf
    group_xcd = lambda: {c: stop_xcd.describe_map((xprobe[c].cpu().numpy() & 0xF).tolist()) for c in GROUPS}
    pre_l, _ = sc.build("gemm_pb", seed=100)
    pre = sc.graph(pre_l)[0]
    torch.cuda.synchronize()
    segs = [(graphs[c][0], BLOCK_S * k) for c in PATTERN]
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(1.0)
        r1 = boundary.run_chain([(pre, PREHEAT_S * k)] + segs)
        gx1 = group_xcd()
        time.sleep(COOL_S * k)
        r2 = boundary.run_chain(segs)
        gx2 = group_xcd()
        time.sleep(1.0)
    sc.save_replays(out, tag, r1, rec.t_ref_ns, name="pass1")
    sc.save_replays(out, tag, r2, rec.t_ref_ns, name="pass2")
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, pattern=PATTERN, n={c: graphs[c][1] for c in GROUPS}, group_xcd=dict(pass1=gx1, pass2=gx2),
                      replays=int(r1["replays"] + r2["replays"]),
                      groups={c: dict(seed=GROUPS[c], sets=info[c]["sets"], data_ptrs=info[c]["data_ptrs"])
                              for c in GROUPS}, env=sc.environment()))


def describe(m):
    return f"{m['kernel']} proc {m['proc']}: {m['replays']} replays, first XCD {m['group_xcd']['pass1']['A']['first']}"


def blocks(out, tag, name, offset):
    m = json.load(open(os.path.join(out, tag + ".json")))
    z = np.load(os.path.join(out, f"{tag}_{name}.npz"))
    res = []
    for b, c in enumerate(m["pattern"]):
        s = z["seg"] == b + offset
        span, end = z["us"][s], z["end_s"][s]
        t = end - (end[0] - span[0] / 1e6)
        res.append((c, float(span[t > SKIP_S * m["scale"]].mean() / m["n"][c])))
    return m, res


def blocks_power(out, tag, m, name, offset):
    """Mean socket power and slowest-XCD clock per group (steady part of each block)."""
    z = np.load(os.path.join(out, f"{tag}_{name}.npz"))
    pm = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    acc = {c: [] for c in GROUPS}
    for b, c in enumerate(m["pattern"]):
        s = z["seg"] == b + offset
        end = z["end_s"][s] + float(z["start_offset_s"])
        a, e = end[0] + SKIP_S * m["scale"], end[-1]
        st = sc.pm_between(pm, a, e)
        if st:
            acc[c].append((st["socket_w"], st["clk_slowest_mhz"], st["ppt"]))
    return {c: tuple(np.mean(v, axis=0)) if v else (np.nan,) * 3 for c, v in acc.items()}


def summary(out):
    L = ["# Allocation with fixed data, and zeroed inputs (E2b)", "",
         f"Groups: A seed 0, B seed 0 (new allocation), Y zeros, Z zeros (new allocation); {BLOCK_S:g} s blocks "
         f"{PATTERN} after {PREHEAT_S:g} s of gemm_pb, then {COOL_S:g} s idle and again (pass 2). Differences: mean "
         "over the ABYZ / ZYBA groups of the paired blocks (+- standard error).", ""]
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "*_p*.json"))):
        tag = os.path.basename(p)[:-5]
        m, b1 = blocks(out, tag, "pass1", 1)
        _, b2 = blocks(out, tag, "pass2", 0)
        pw = blocks_power(out, tag, m, "pass1", 1)
        row = dict(tag=tag, kernel=m["kernel"], proc=m["proc"], pw=pw,
                   xcd={ps: "/".join(str(m["group_xcd"][ps][c]["first"]) for c in GROUPS) for ps in m["group_xcd"]})
        for ps, bl in (("p1", b1), ("p2", b2)):
            quads = [dict(bl[i:i + 4]) for i in range(0, len(bl), 4)]
            for c in GROUPS:
                row[f"{c}_{ps}"] = float(np.mean([q[c] for q in quads]))
            for name, (x, y) in dict(BvsA=("B", "A"), ZvsY=("Z", "Y"), YvsA=("Y", "A")).items():
                d = [100 * (q[x] / q[y] - 1) for q in quads]
                row[f"{name}_{ps}"] = (float(np.mean(d)), float(np.std(d, ddof=1) / np.sqrt(len(d))))
        row["A_p2_vs_p1"] = 100 * (row["A_p2"] / row["A_p1"] - 1)
        rows.append(row)
    for k in KERNELS:
        xs = [x for x in rows if x["kernel"] == k]
        if not xs:
            continue
        L += [f"## {k}", ""]
        tab = [[x["proc"], f"{x['A_p1']:.3f}", f"{x['B_p1']:.3f}", f"{x['Y_p1']:.3f}", f"{x['Z_p1']:.3f}",
                f"{x['BvsA_p1'][0]:+.3f} +- {x['BvsA_p1'][1]:.3f}", f"{x['ZvsY_p1'][0]:+.3f} +- {x['ZvsY_p1'][1]:.3f}",
                f"{x['YvsA_p1'][0]:+.2f}", f"{x['BvsA_p2'][0]:+.3f}", f"{x['ZvsY_p2'][0]:+.3f}", f"{x['A_p2_vs_p1']:+.3f}",
                f"{x['pw']['A'][0]:.0f} / {x['pw']['Y'][0]:.0f}", f"{x['pw']['A'][1]:.0f} / {x['pw']['Y'][1]:.0f}",
                x["xcd"].get("pass1", "")] for x in xs]
        L += sc.md_table(["process", "A us", "B us", "Y us", "Z us", "B vs A %", "Z vs Y %", "Y vs A %",
                          "B vs A % (pass 2)", "Z vs Y % (pass 2)", "A pass 2 vs 1 %", "W (A / Y)",
                          "slowest XCD MHz (A / Y)", "first XCD A/B/Y/Z"], tab)
        a = np.array([x["A_p1"] for x in xs])
        y = np.array([x["Y_p1"] for x in xs])
        L += ["", f"- A across processes (same seed, same arguments): {100 * np.ptp(a) / a.mean():.3f}%; "
              f"Y (zeros) across processes: {100 * np.ptp(y) / y.mean():.3f}%.",
              f"- Mean |B vs A|: {np.mean([abs(x['BvsA_p1'][0]) for x in xs]):.3f}%; mean |Z vs Y|: "
              f"{np.mean([abs(x['ZvsY_p1'][0]) for x in xs]):.3f}%.", ""]
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print(txt)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--kernels", default=",".join(KERNELS))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    bus = sc.visible_bdf().split(":")[1]
    specs = [dict(tag=f"{kk}_b{bus}_p{p}", kernel=kk, proc=p, scale=a.scale)
             for p in range(a.procs) for kk in a.kernels.split(",")]
    sc.run_specs(__file__, specs, a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
