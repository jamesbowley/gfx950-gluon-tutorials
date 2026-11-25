"""How the 4096x4096x8192 GEMM's L2 traffic spreads over the 16 L2 channels, padded against unpadded.

rocprofv3's CSV gives one value per counter and dispatch, so the per-channel values are read
through extra counters (rocprofv3 -E): for each channel k, the counter summed over the 8 XCDs,
and for each XCD j, the counter summed over its 16 channels. Two base counters: TCC_REQ (all
requests at the L2 tag block) and TCC_EA0_RDREQ (L2 read requests to memory). --pmc serializes
dispatches and resets L2 before each one: fine for how traffic is spread, never for time.

    HIP_VISIBLE_DEVICES=4 python pad_channels.py --out results/mi350x/pad_channels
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
K = 8192
SETS = 4
ITERS = 20
TILES = ["256x256", "128x256", "256x128", "128x128"]
BASES = {"REQ": "TCC_REQ", "RD": "TCC_EA0_RDREQ"}
ARCHS = ["gfx950"]


def counter_names():
    return ([f"{b}_CH{k}" for b in BASES for k in range(16)] + [f"{b}_XCD{j}" for b in BASES for j in range(8)])


def write_yaml(path):
    L = ["rocprofiler-sdk:", "  counters-schema-version: 1", "  counters:"]
    for b, base in BASES.items():
        for dim, n, tag in (("DIMENSION_INSTANCE", 16, "CH"), ("DIMENSION_XCC", 8, "XCD")):
            for k in range(n):
                L += [f"    - name: {b}_{tag}{k}", f"      description: {base} {dim} {k}", "      properties: []",
                      "      definitions:", "        - architectures:"] + [f"            - {a}" for a in ARCHS] + [
                      f"          expression: reduce(select({base},[{dim}=[{k}]]),sum)"]
    open(path, "w").write("\n".join(L) + "\n")


def worker(spec):
    import torch
    from timing_common import kernels
    p = json.loads(spec)
    tile = tuple(int(v) for v in p["tile"].split("x"))
    fs = []
    for s in range(SETS):
        torch.manual_seed(1234 + s)
        launch, _, _ = kernels.make_skinny(K, M=M, N=N, tile=tile, pad=p["pad"])
        fs.append(launch)
    for i in range(ITERS):
        fs[i % SETS]()
    torch.cuda.synchronize()


def collect(p, out, yaml, names):
    tag = f"{p['tile']}_pad{p['pad']}_{p['group']}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    cmd = ["rocprofv3", "-E", yaml, "--pmc", *names, "--output-format", "csv", "-d", out, "-o", tag, "--",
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
    return {k: float(np.median([per[i][k] for i in ids])) for k in per[ids[0]]}


def spread(v):
    v = np.asarray(v, float)
    m = v.mean()
    return dict(max_over_mean=float(v.max() / m), min_over_mean=float(v.min() / m), cv=float(v.std() / m),
                active=int((v > 0.1 * m).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pad_channels")
    ap.add_argument("--tiles", default=",".join(TILES))
    ap.add_argument("--pads", default="0,128")
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    yaml = os.path.join(out, "channel_counters.yaml")
    write_yaml(yaml)
    names = counter_names()
    groups = {"ch_req": [n for n in names if n.startswith("REQ_CH")], "ch_rd": [n for n in names if n.startswith("RD_CH")],
              "xcd": [n for n in names if "_XCD" in n]}
    rows = []
    for tile in a.tiles.split(","):
        for pad in [int(v) for v in a.pads.split(",")]:
            c = {}
            for g, ns in groups.items():
                c.update(collect(dict(tile=tile, pad=pad, group=g), out, yaml, ns))
            r = dict(tile=tile, pad=pad, counters=c)
            for b in BASES:
                r[f"{b}_channels"] = [c[f"{b}_CH{k}"] for k in range(16)]
                r[f"{b}_xcds"] = [c[f"{b}_XCD{j}"] for j in range(8)]
                r[f"{b}_channel_spread"] = spread(r[f"{b}_channels"])
                r[f"{b}_xcd_spread"] = spread(r[f"{b}_xcds"])
            rows.append(r)
            s, d = r["REQ_channel_spread"], r["RD_channel_spread"]
            print(f"{tile} pad {pad}: L2 requests over channels max/mean {s['max_over_mean']:.3f} cv {s['cv']:.3f} "
                  f"active {s['active']}; memory reads max/mean {d['max_over_mean']:.3f} cv {d['cv']:.3f}", flush=True)
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
    L = ["Per-channel L2 traffic (summed over the 8 XCDs), median over 16 dispatches under rocprofv3 --pmc.", "",
         "| tile | pad | requests total | requests max/mean | requests min/mean | requests CV | channels > 10% of mean | "
         "memory reads total | reads max/mean | reads CV | XCD requests max/mean |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s, d, x = r["REQ_channel_spread"], r["RD_channel_spread"], r["REQ_xcd_spread"]
        L.append(f"| {r['tile']} | {r['pad']} | {sum(r['REQ_channels']):.4g} | {s['max_over_mean']:.3f} | "
                 f"{s['min_over_mean']:.3f} | {s['cv']:.3f} | {s['active']} | {sum(r['RD_channels']):.4g} | "
                 f"{d['max_over_mean']:.3f} | {d['cv']:.3f} | {x['max_over_mean']:.3f} |")
    L += ["", "Requests per channel (fraction of the mean):", ""]
    for r in rows:
        v = np.array(r["REQ_channels"])
        L.append(f"- {r['tile']} pad {r['pad']}: " + " ".join(f"{x:.2f}" for x in v / v.mean()))
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
