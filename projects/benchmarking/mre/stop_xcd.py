"""E1: which XCD does each workgroup run on, and is that the same in every process and after other
dispatches?

A probe kernel stores HW_REG_XCC_ID for every program. Each fresh process dispatches the probe
with grids of 256, 256, 1, 256, 7, 256, 1024 and 256 programs, and also after building gemm_pb's
rotating sets (check(), graph capture and the flush read all dispatch kernels first). For each
dispatch: the XCD of program 0, and whether every program i is on XCD (i + offset) mod 8.

    HIP_VISIBLE_DEVICES=4 python3 stop_xcd.py --procs 4     # -> results/stop/xcd/
    python3 stop_xcd.py --summary
"""

import argparse
import glob
import json
import os

import numpy as np
import triton
import triton.language as tl

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "xcd")
GRIDS = [256, 256, 1, 256, 7, 256, 1024, 256]


@triton.jit
def xcc_probe_kernel(out_ptr):
    x = tl.inline_asm_elementwise("s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)", "=s", [], dtype=tl.int32,
                                  is_pure=False, pack=1)
    tl.store(out_ptr + tl.program_id(0), x)


def probe(grid, how="direct"):
    """XCC id (low 4 bits of HW_REG_XCC_ID) of each program of one dispatch.
    how: "direct" (the current stream), "stream" (a new stream), "graph" (a captured graph, replayed)."""
    import torch
    out = torch.full((grid,), -1, device="cuda", dtype=torch.int32)
    if how == "direct":
        xcc_probe_kernel[(grid,)](out)
    elif how == "stream":
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            xcc_probe_kernel[(grid,)](out)
    else:
        xcc_probe_kernel[(grid,)](out)  # compile outside the capture
        torch.cuda.synchronize()
        out.fill_(-1)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s), torch.cuda.graph(g):
            xcc_probe_kernel[(grid,)](out)
        g.replay()
    torch.cuda.synchronize()
    return (out.cpu().numpy() & 0xF).tolist()


def describe_map(x):
    x = np.asarray(x)
    off = int(x[0])
    rr = bool(np.all(x == (np.arange(len(x)) + off) % 8))
    return dict(first=off, round_robin=rr, xcds=sorted(set(x.tolist())))


def worker(spec):
    import torch
    res = []
    for g in GRIDS:
        res.append(dict(when="start, direct", grid=g, **describe_map(probe(g))))
    for how in ("stream", "graph", "direct", "graph"):
        res.append(dict(when=f"start, {how}", grid=256, **describe_map(probe(256, how))))
    if spec.get("with_gemm"):
        launchers, _ = sc.build("gemm_pb")
        g, _, _ = sc.graph(launchers)
        torch.cuda.synchronize()
        for how in ("direct", "stream", "graph"):
            res.append(dict(when=f"after gemm_pb build, {how}", grid=256, **describe_map(probe(256, how))))
        g.replay()
        torch.cuda.synchronize()
        res.append(dict(when="after a gemm_pb graph replay, direct", grid=256, **describe_map(probe(256))))
        # one graph: probe, 24 gemm_pb dispatches, probe; replayed 5 times
        a = torch.full((256,), -1, device="cuda", dtype=torch.int32)
        b = torch.full((256,), -1, device="cuda", dtype=torch.int32)
        gg = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s), torch.cuda.graph(gg):
            xcc_probe_kernel[(256,)](a)
            for i in range(24):
                launchers[i % len(launchers)]()
            xcc_probe_kernel[(256,)](b)
        for rep in range(5):
            gg.replay()
            torch.cuda.synchronize()
            res.append(dict(when=f"graph [probe, 24 gemm_pb, probe] replay {rep}: first probe", grid=256,
                            **describe_map((a.cpu().numpy() & 0xF).tolist())))
            res.append(dict(when=f"graph [probe, 24 gemm_pb, probe] replay {rep}: last probe", grid=256,
                            **describe_map((b.cpu().numpy() & 0xF).tolist())))
    sc.save_json(os.path.join(spec["out"], spec["tag"] + ".json"), dict(spec, probes=res))


def describe(m):
    firsts = [p["first"] for p in m["probes"]]
    return f"first XCD per dispatch {firsts}, round robin {all(p['round_robin'] for p in m['probes'])}"


def summary(out):
    L = ["# Which XCD each workgroup runs on (E1)", "",
         "Probe: HW_REG_XCC_ID per program. 'first': the XCD of program 0; 'round robin': every program i on "
         "XCD (i + first) mod 8.", ""]
    tab = []
    for p in sorted(glob.glob(os.path.join(out, "p*.json"))):
        m = json.load(open(p))
        for q in m["probes"]:
            tab.append([m["tag"], m["bdf"], q["when"], q["grid"], q["first"], q["round_robin"], len(q["xcds"])])
    L += sc.md_table(["process", "GPU", "when", "grid", "XCD of program 0", "round robin", "XCDs used"], tab)
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    print(txt)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    bus = sc.visible_bdf().split(":")[1]
    specs = [dict(tag=f"p{i}_b{bus}", with_gemm=i % 2 == 1) for i in range(a.procs)]
    sc.run_specs(__file__, specs, a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
