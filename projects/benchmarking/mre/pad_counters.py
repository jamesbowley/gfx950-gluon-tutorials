"""Where the row-stride padding cost of the 4096x4096x8192 GEMM goes: MFMA, TCP (vector L1), TA and
address-translation counters for each tile and pad, under rocprofv3 --pmc (counts only, never time).

The question is whether the 128x128 tile, which loads twice the bytes per FLOP of 256x256, is near a
TCP limit that a misaligned stride pushes it over: more TCP accesses or L2 requests per dispatch,
more TCP stall cycles, and fewer MFMA-busy cycles per kernel cycle.

    HIP_VISIBLE_DEVICES=4 python pad_counters.py --out results/mi350x/pad_counters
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
ITERS = 12
GROUPS = {
    "sq": ["GRBM_GUI_ACTIVE", "SQ_BUSY_CYCLES", "SQ_VALU_MFMA_BUSY_CYCLES", "SQ_INSTS_VALU_MFMA_MOPS_F16"],
    "tcp": ["TCP_TOTAL_CACHE_ACCESSES_sum", "TCP_TCC_READ_REQ_sum", "TCP_PENDING_STALL_CYCLES_sum",
            "TCP_TCR_TCP_STALL_CYCLES_sum"],
    "tcp2": ["TCP_READ_TAGCONFLICT_STALL_CYCLES_sum", "TCP_UTCL1_TRANSLATION_MISS_sum",
             "TCP_UTCL1_TRANSLATION_HIT_sum", "TCP_TCC_READ_REQ_LATENCY_sum"],
    "ta": ["TA_TA_BUSY_sum", "TA_ADDR_STALLED_BY_TC_CYCLES_sum"],
    "ta2": ["TA_DATA_STALLED_BY_TC_CYCLES_sum", "TD_TC_STALL_sum"],
    "tcc": ["TCC_HIT_sum", "TCC_MISS_sum", "TCC_TAG_STALL_sum", "TCC_EA0_RDREQ_sum"],
}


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


def collect(p, out, names):
    tag = f"{p['tile']}_pad{p['pad']}_{p['group']}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    cmd = ["rocprofv3", "--pmc", *names, "--output-format", "csv", "-d", out, "-o", tag, "--",
           sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p)]
    pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(tag + " failed")
    path = glob.glob(os.path.join(out, "**", f"{tag}_counter_collection.csv"), recursive=True)[0]
    per = {}
    for r in csv.DictReader(open(path)):
        if "gemm" in r["Kernel_Name"]:
            d = per.setdefault(int(r["Dispatch_Id"]), {})
            d[r["Counter_Name"]] = d.get(r["Counter_Name"], 0.0) + float(r["Counter_Value"])
    for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
        os.remove(f)
    ids = sorted(per)[-(ITERS - SETS):]
    return {k: float(np.median([per[i][k] for i in ids])) for k in per[ids[0]]}


def summary(rows, out):
    show = [("GRBM_GUI_ACTIVE", "kernel cycles"), ("mfma_busy_frac", "MFMA busy / (SQ busy)"),
            ("TCP_TOTAL_CACHE_ACCESSES_sum", "TCP accesses"), ("TCP_TCC_READ_REQ_sum", "TCP to L2 reads"),
            ("TCP_PENDING_STALL_CYCLES_sum", "TCP pending stall"), ("TCP_TCR_TCP_STALL_CYCLES_sum", "TCR-TCP stall"),
            ("TCP_READ_TAGCONFLICT_STALL_CYCLES_sum", "TCP tag-conflict stall"),
            ("TCP_UTCL1_TRANSLATION_MISS_sum", "UTCL1 misses"), ("l2_latency", "TCP to L2 latency (cycles)"),
            ("TA_TA_BUSY_sum", "TA busy"), ("TA_ADDR_STALLED_BY_TC_CYCLES_sum", "TA addr stalled by TC"),
            ("TA_DATA_STALLED_BY_TC_CYCLES_sum", "TA data stalled by TC"), ("TD_TC_STALL_sum", "TD stalled by TC")]
    L = ["Per-dispatch counters (median of the last 8 of 12 dispatches) under rocprofv3 --pmc, as a ratio to the "
         "same tile unpadded; the pad-0 row gives the absolute value.", "",
         "| counter | tile | " + " | ".join(f"pad {p}" for p in sorted({r['pad'] for r in rows})) + " |",
         "|---|---|" + "---|" * len({r['pad'] for r in rows})]
    for key, label in show:
        for tile in dict.fromkeys(r["tile"] for r in rows):
            rs = sorted((r for r in rows if r["tile"] == tile), key=lambda r: r["pad"])
            base = rs[0]["c"].get(key)
            cells = []
            for r in rs:
                v = r["c"].get(key)
                if v is None or base is None:
                    cells.append("-")
                elif r["pad"] == 0:
                    cells.append(f"{v:.4g}" if key not in ("mfma_busy_frac",) else f"{v:.3f}")
                else:
                    cells.append(f"{v / base:.3f}" if base else "-")
            L.append(f"| {label} | {tile} | " + " | ".join(cells) + " |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pad_counters")
    ap.add_argument("--tiles", default="128x128,256x256")
    ap.add_argument("--pads", default="0,32,64,128,256")
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    rows = []
    for tile in a.tiles.split(","):
        for pad in [int(v) for v in a.pads.split(",")]:
            c = {}
            for g, ns in GROUPS.items():
                c.update(collect(dict(tile=tile, pad=pad, group=g), out, ns))
            if c.get("SQ_BUSY_CYCLES"):
                c["mfma_busy_frac"] = c["SQ_VALU_MFMA_BUSY_CYCLES"] / c["SQ_BUSY_CYCLES"]
            if c.get("TCP_TCC_READ_REQ_sum"):
                c["l2_latency"] = c["TCP_TCC_READ_REQ_LATENCY_sum"] / c["TCP_TCC_READ_REQ_sum"]
            rows.append(dict(tile=tile, pad=pad, c=c))
            print(tile, pad, json.dumps({k: round(v, 4) for k, v in c.items()}), flush=True)
            json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
    summary(rows, out)


if __name__ == "__main__":
    main()
