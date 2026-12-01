"""E2: is the process-to-process difference the process, the allocation or the input data?

Each process (identical arguments every time) builds three groups of the kernel's rotating sets:
  A  seed 0
  B  seed 0 again: the same input data at new addresses
  C  seed 1: new input data (and new addresses)
records every tensor's address and the XCD of program 0 (stop_xcd's probe), preheats with 30 s of
gemm_pb (its own allocation), then replays A, B and C in 10 s blocks back to back (ABC CBA ABC CBA
ABC CBA), idles COOL_S, and replays the same 18 blocks again. The 1 ms sampler runs throughout.
The three groups are the same kernel, so interleaving them does not mix power profiles.

    A against B                  the allocation alone (same data, same process)
    A against C                  allocation and data
    A, pass 1 against pass 2     the same allocation after a cool-down
    A across processes           the process (same seed, same arguments)

    HIP_VISIBLE_DEVICES=4 python3 stop_alloc.py --procs 4     # gemm_pb and gemm_short, alternating
    python3 stop_alloc.py --summary                           # -> results/stop/alloc/summary.md
"""

import argparse
import glob
import json
import os
import time

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "alloc")
KERNELS = ["gemm_pb", "gemm_short"]
GROUPS = dict(A=0, B=0, C=1)
PATTERN = "ABCCBA" * 3
BLOCK_S = 10.0
PREHEAT_S = 30.0
COOL_S = 120.0
SKIP_S = 1.0  # the start of each block is not used (a graph switch)


def worker(spec):
    import torch
    import stop_xcd
    from timing_common import boundary
    out, tag, k = spec["out"], spec["tag"], spec["scale"]
    graphs, keep, info, xprobe = {}, {}, {}, {}
    for gname, seed in GROUPS.items():
        launchers, inf = sc.build(spec["kernel"], seed=seed)
        _, n, _ = sc.graph(launchers)
        # the measured graph: an XCD probe, then the n dispatches (the probe costs a few us per replay,
        # the same in every group)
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
    xcd = [stop_xcd.describe_map(stop_xcd.probe(256))]
    segs = [(graphs[c][0], BLOCK_S * k) for c in PATTERN]
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(1.0)
        r1 = boundary.run_chain([(pre, PREHEAT_S * k)] + segs)
        gx1 = group_xcd()
        xcd.append(stop_xcd.describe_map(stop_xcd.probe(256)))
        time.sleep(COOL_S * k)
        r2 = boundary.run_chain(segs)
        gx2 = group_xcd()
        xcd.append(stop_xcd.describe_map(stop_xcd.probe(256)))
        time.sleep(1.0)
    n_of = {c: graphs[c][1] for c in GROUPS}
    sc.save_replays(out, tag, r1, rec.t_ref_ns, name="pass1")
    sc.save_replays(out, tag, r2, rec.t_ref_ns, name="pass2")
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, pattern=PATTERN, n=n_of, xcd=xcd, group_xcd=dict(pass1=gx1, pass2=gx2),
                      replays=int(r1["replays"] + r2["replays"]),
                      groups={c: dict(seed=GROUPS[c], sets=info[c]["sets"], data_ptrs=info[c]["data_ptrs"])
                              for c in GROUPS}, env=sc.environment()))


def describe(m):
    return f"{m['kernel']} proc {m['proc']}: {m['replays']} replays, XCD of program 0: {[x['first'] for x in m['xcd']]}"


def blocks(out, tag, name, offset):
    """Mean us per dispatch of each block (after SKIP_S), in pattern order."""
    m = json.load(open(os.path.join(out, tag + ".json")))
    z = np.load(os.path.join(out, f"{tag}_{name}.npz"))
    seg, span = z["seg"], z["us"]
    end = z["end_s"]
    res = []
    for b, c in enumerate(m["pattern"]):
        s = seg == b + offset
        t = end[s] - (end[s][0] - span[s][0] / 1e6)
        keep = t > SKIP_S * m["scale"]
        res.append((c, float(span[s][keep].mean() / m["n"][c])))
    return m, res


def analyse(out):
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "*_p*.json"))):
        tag = os.path.basename(p)[:-5]
        m, b1 = blocks(out, tag, "pass1", 1)
        _, b2 = blocks(out, tag, "pass2", 0)
        g = lambda bl, c: np.array([v for cc, v in bl if cc == c])
        row = dict(tag=tag, kernel=m["kernel"], proc=m["proc"], xcd=[x["first"] for x in m["xcd"]],
                   rr=all(x["round_robin"] for x in m["xcd"]))
        for passname, bl in (("p1", b1), ("p2", b2)):
            for c in GROUPS:
                row[f"{c}_{passname}"] = float(g(bl, c).mean())
            # paired: B and C against the A blocks of the same ABC / CBA triple
            tri = [bl[i:i + 3] for i in range(0, len(bl), 3)]
            for c in ("B", "C"):
                d = [100 * (dict(t)[c] / dict(t)["A"] - 1) for t in tri]
                row[f"{c}vsA_{passname}"] = (float(np.mean(d)), float(np.std(d, ddof=1) / np.sqrt(len(d))))
            row[f"blocksd_{passname}"] = float(100 * np.std(g(bl, "A"), ddof=1) / g(bl, "A").mean())
        row["A_p2_vs_p1"] = 100 * (row["A_p2"] / row["A_p1"] - 1)
        gx = m.get("group_xcd", {})
        row["group_xcd"] = {p: "/".join(str(gx[p][c]["first"]) for c in GROUPS) for p in gx}
        row["ptrA0"] = m["groups"]["A"]["data_ptrs"][0]
        row["ptrB0"] = m["groups"]["B"]["data_ptrs"][0]
        rows.append(row)
    return rows


def summary(out):
    f = sc.fmt
    rows = analyse(out)
    L = ["# Process, allocation or data? (E2)", "",
         f"Per process: groups A (seed 0), B (seed 0, new allocation) and C (seed 1) of the same kernel, "
         f"{BLOCK_S:g} s blocks in the order {PATTERN}, after {PREHEAT_S:g} s of gemm_pb; then {COOL_S:g} s idle "
         f"and the same blocks again (pass 2). The first {SKIP_S:g} s of each block is not used. B vs A and C vs A: "
         "mean of the paired differences within each ABC / CBA triple (+- standard error).", ""]
    for k in KERNELS:
        xs = [x for x in rows if x["kernel"] == k]
        if not xs:
            continue
        L += [f"## {k}", ""]
        tab = []
        for x in xs:
            tab.append([x["proc"], f"{x['A_p1']:.3f}", f"{x['B_p1']:.3f}", f"{x['C_p1']:.3f}",
                        f"{x['BvsA_p1'][0]:+.3f} +- {x['BvsA_p1'][1]:.3f}", f"{x['CvsA_p1'][0]:+.3f} +- {x['CvsA_p1'][1]:.3f}",
                        f"{x['BvsA_p2'][0]:+.3f}", f"{x['CvsA_p2'][0]:+.3f}", f"{x['A_p2_vs_p1']:+.3f}",
                        f"{x['blocksd_p1']:.3f}", x["group_xcd"].get("pass1", ""), x["group_xcd"].get("pass2", ""),
                        hex(x["ptrA0"][0]), hex(x["ptrB0"][0])])
        L += sc.md_table(["process", "A us", "B us", "C us", "B vs A %", "C vs A %", "B vs A % (pass 2)",
                          "C vs A % (pass 2)", "A pass 2 vs 1 %", "A block SD %",
                          "first XCD A/B/C (pass 1)", "(pass 2)", "A set 0 x", "B set 0 x"], tab)
        a = np.array([x["A_p1"] for x in xs])
        allv = np.array([x[f"{c}_p1"] for x in xs for c in GROUPS])
        L += ["", f"- A across processes (same seed, same arguments): {f(100 * np.ptp(a) / a.mean(), '.3f')}% "
              f"(max - min) / mean; all groups of all processes: {f(100 * np.ptp(allv) / allv.mean(), '.3f')}%.",
              f"- Mean |B vs A| (allocation only): {f(np.mean([abs(x['BvsA_p1'][0]) for x in xs]), '.3f')}%; "
              f"mean |C vs A|: {f(np.mean([abs(x['CvsA_p1'][0]) for x in xs]), '.3f')}%; "
              f"mean |A pass 2 vs pass 1|: {f(np.mean([abs(x['A_p2_vs_p1']) for x in xs]), '.3f')}%.", ""]
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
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
