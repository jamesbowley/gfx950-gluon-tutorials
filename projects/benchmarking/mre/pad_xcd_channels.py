"""L2 requests per (XCD, channel) of the 4096x4096 GEMM for different row-stride pads, under rocprofv3 --pmc.

Each XCD has its own L2 with 16 channels. For every (XCD j, channel k) an extra counter (rocprofv3 -E)
selects TCC_REQ (requests arriving at the L2 tag block) or TCC_EA0_RDREQ (L2 reads to memory).

A whole dispatch can spread evenly over the channels and still crowd a few of them at any moment,
since every workgroup walks K in the same order. --k-slice runs the same strided layout with only
the first K columns (the row stride stays 8192 + pad), so the dispatch covers roughly one moment
of the full GEMM's address stream: the first K / 64 steps of every tile.

    HIP_VISIBLE_DEVICES=4 python pad_xcd_channels.py --out results/mi350x/pad_xcd_channels
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = N = 4096
K_FULL = 8192
SETS = 4
ITERS = 12
BASES = {"REQ": "TCC_REQ", "RD": "TCC_EA0_RDREQ"}
NX, NC = 8, 16


def names(base):
    return [f"{base}_X{j}C{k}" for j in range(NX) for k in range(NC)]


def write_yaml(path):
    L = ["rocprofiler-sdk:", "  counters-schema-version: 1", "  counters:"]
    for b, base in BASES.items():
        for j in range(NX):
            for k in range(NC):
                L += [f"    - name: {b}_X{j}C{k}", f"      description: {base} XCC {j} channel {k}",
                      "      properties: []", "      definitions:", "        - architectures:", "            - gfx950",
                      f"          expression: reduce(select({base},[DIMENSION_XCC=[{j}],DIMENSION_INSTANCE=[{k}]]),sum)"]
    open(path, "w").write("\n".join(L) + "\n")


def worker(spec):
    import torch
    from timing_common import kernels
    p = json.loads(spec)
    tile = tuple(int(v) for v in p["tile"].split("x"))
    k = p["k"]
    fs = []
    for s in range(SETS):
        torch.manual_seed(1234 + s)
        launch, _, _ = kernels.make_skinny(k, M=M, N=N, tile=tile, pad=K_FULL + p["pad"] - k)
        fs.append(launch)
    for i in range(ITERS):
        fs[i % SETS]()
    torch.cuda.synchronize()


def collect(p, out, yaml, ns):
    tag = f"{p['tile']}_k{p['k']}_pad{p['pad']}_{p['base']}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    cmd = ["rocprofv3", "-E", yaml, "--pmc", *ns, "--output-format", "csv", "-d", out, "-o", tag, "--",
           sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p)]
    pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(tag + " failed")
    path = glob.glob(os.path.join(out, "**", f"{tag}_counter_collection.csv"), recursive=True)[0]
    per = {}
    for r in csv.DictReader(open(path)):
        if "gemm" in r["Kernel_Name"]:
            per.setdefault(int(r["Dispatch_Id"]), {})[r["Counter_Name"]] = float(r["Counter_Value"])
    for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
        os.remove(f)
    ids = sorted(per)[-(ITERS - SETS):]
    return {n: float(np.median([per[i][n] for i in ids])) for n in ns}


def stats(a):
    """a: (8, 16) counts. Spread over channels within each XCD, and over all 128 (XCD, channel) pairs."""
    m = a / a.mean()
    per_x = a / a.mean(axis=1, keepdims=True)
    return dict(total=float(a.sum()), max=float(m.max()), min=float(m.min()), cv=float(a.std() / a.mean()),
                worst_xcd_channel_max=float(per_x.max()), xcd_max=float(a.sum(1).max() / a.sum(1).mean()),
                channel_max=float(a.sum(0).max() / a.sum(0).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pad_xcd_channels")
    ap.add_argument("--tiles", default="128x128,256x256")
    ap.add_argument("--pads", default="0,32,64,128,256,512")
    ap.add_argument("--ks", default="8192,1024,256")
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    yaml = os.path.join(out, "xcd_channel_counters.yaml")
    write_yaml(yaml)
    rows = []
    for k in [int(v) for v in a.ks.split(",")]:
        for tile in a.tiles.split(","):
            for pad in [int(v) for v in a.pads.split(",")]:
                r = dict(tile=tile, pad=pad, k=k)
                for b, base in BASES.items():
                    c = collect(dict(tile=tile, pad=pad, k=k, base=b), out, yaml, names(b))
                    arr = np.array([[c[f"{b}_X{j}C{kk}"] for kk in range(NC)] for j in range(NX)])
                    r[b] = arr.tolist()
                    r[b + "_stats"] = stats(arr)
                rows.append(r)
                s, d = r["REQ_stats"], r["RD_stats"]
                print(f"K {k} {tile} pad {pad}: requests {s['total']:.4g} max/mean {s['max']:.3f} min {s['min']:.3f} "
                      f"cv {s['cv']:.3f}; memory reads {d['total']:.4g} max/mean {d['max']:.3f} cv {d['cv']:.3f}",
                      flush=True)
                json.dump(rows, open(os.path.join(out, "rows.json"), "w"))
    L = ["L2 requests (TCC_REQ) and L2 reads to memory (TCC_EA0_RDREQ) per (XCD, channel), median over 8 dispatches "
         "under rocprofv3 --pmc. max, min: the largest and smallest of the 128 (XCD, channel) counts over their mean; "
         "cv over the 128.", "",
         "| K | tile | pad (B) | requests | req max | req min | req cv | req XCD max | req channel max | memory reads | "
         "rd max | rd min | rd cv |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s, d = r["REQ_stats"], r["RD_stats"]
        L.append(f"| {r['k']} | {r['tile']} | {2 * r['pad']} | {s['total']:.4g} | {s['max']:.3f} | {s['min']:.3f} | "
                 f"{s['cv']:.3f} | {s['xcd_max']:.3f} | {s['channel_max']:.3f} | {d['total']:.4g} | {d['max']:.3f} | "
                 f"{d['min']:.3f} | {d['cv']:.3f} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
