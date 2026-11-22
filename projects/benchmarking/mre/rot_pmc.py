"""L2 counters for representative points of the rotating-buffer study, in separate runs under
rocprofv3 --pmc (counter collection serializes the dispatches, so only counts are used).

Each point is run once per counter group by a worker that replays the point's dispatch
sequence: 3 full periods (at least 12 dispatches) to reach steady state, then 2 periods
whose dispatches are kept. Per point: the median over kept dispatches of each counter.

    HIP_VISIBLE_DEVICES=4 python rot_pmc.py --out results/rotating/pmc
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
GROUPS = [
    "TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum TCC_EA0_RDREQ_LEVEL_sum",
    "TCC_EA0_RDREQ_32B_sum TCC_EA0_RDREQ_64B_sum TCC_EA0_RDREQ_128B_sum TCC_EA0_RDREQ_DRAM_sum",
    "TCC_EA0_WRREQ_sum TCC_EA0_WRREQ_64B_sum TCC_EA0_WRREQ_LEVEL_sum TCC_EA0_WRREQ_WRITE_DRAM_sum",
    "TCC_STREAMING_REQ_sum TCC_NC_REQ_sum TCC_UC_REQ_sum TCC_BYPASS_REQ_sum",
    "TCC_EA0_RD_UNCACHED_32B_sum TCC_EA0_WR_UNCACHED_32B_sum TCC_EA0_RDREQ_DRAM_CREDIT_STALL_sum "
    "TCC_EA0_WRREQ_DRAM_CREDIT_STALL_sum",
    "TCC_NORMAL_EVICT_sum TCC_NORMAL_WRITEBACK_sum TCC_ALL_TC_OP_WB_WRITEBACK_sum TCC_REQ_sum",
    "TCP_TCC_READ_REQ_LATENCY_sum TCP_TCC_READ_REQ_sum TCC_READ_sum TCC_WRITE_sum",
]


def points():
    pts = []
    for order in ("fwd", "alt"):
        for r in (1, 2, 2.5, 3, 3.5, 4, 5, 8):
            pts.append(dict(src="ring", kind="read", d_mib=100, r=r, order=order, lhint="", shint=""))
    for lh in (".cg", ".cv"):
        for r in (1, 3, 8):
            pts.append(dict(src="ring", kind="read", d_mib=100, r=r, order="fwd", lhint=lh, shint=""))
    for lh in ("", ".cg", ".cv"):
        for sh in ("", ".cs", ".wt"):
            for r in (1, 8):
                pts.append(dict(src="ring", kind="copy", d_mib=100, r=r, order="fwd", lhint=lh, shint=sh))
    for n in (1, 2, 3, 4, 5, 6):
        pts.append(dict(src="gemm", kernel="skinny", M=64, N=65536, K=1024, sets=n, lhint="", shint=""))
    for n in (1, 2, 3, 4):
        pts.append(dict(src="gemm", kernel="square", M=4096, N=4096, K=8192, sets=n, lhint="", shint=""))
    return pts


def build(p):
    """(launchers of one period, kernel name in the trace)"""
    if p["src"] == "ring":
        import rot_read
        ring = rot_read.Ring(p["kind"], int(p["d_mib"] * 2**20), p["r"])
        fs, _ = ring.launchers(p["r"], p["order"], p["lhint"], p["shint"])
        return fs, "ring_kernel"
    import rot_gemm
    tile = (64, 256) if p["kernel"] == "skinny" else (256, 256)
    fs, _ = rot_gemm.make_sets(p["kernel"], p["M"], p["N"], p["K"], tile, (p["lhint"], p["shint"]), p["sets"])
    return fs, "_gemm_a16w16_compute_bound_kernel" if p["kernel"] == "skinny" else "v9_beyond_hotloop"


def worker(spec, path):
    import torch
    p = json.loads(spec)
    fs, name = build(p)
    period = len(fs)
    reps = max(3, -(-12 // period))
    for i in range(reps * period):
        fs[i % period]()
    torch.cuda.synchronize()
    keep = 2 * period
    for i in range(keep):
        fs[i % period]()
    torch.cuda.synchronize()
    json.dump(dict(name=name, warm=reps * period, keep=keep), open(path, "w"))


def run_point(p, out, idx):
    res = {}
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    for gi, group in enumerate(GROUPS):
        tag = f"p{idx}_g{gi}"
        meta = os.path.join(out, tag + ".json")
        cmd = ["rocprofv3", "--pmc", *group.split(), "--output-format", "csv", "-d", out, "-o", tag, "--",
               sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p), meta]
        pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
        if pr.returncode:
            print(pr.stderr[-2000:])
            raise SystemExit(f"{tag} failed")
        m = json.load(open(meta))
        csvp = glob.glob(os.path.join(out, "**", f"{tag}_counter_collection.csv"), recursive=True)[0]
        per = {}
        for r in csv.DictReader(open(csvp)):
            if r["Kernel_Name"].startswith(m["name"]):
                per.setdefault(r["Counter_Name"], {})[int(r["Dispatch_Id"])] = float(r["Counter_Value"])
        for cname, vals in per.items():
            v = [vals[k] for k in sorted(vals)][-m["keep"]:]
            res[cname] = float(np.median(v))
        for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
            os.remove(f)
        os.remove(meta)
    return res


def derive(c, d_bytes):
    g = lambda k: c.get(k, np.nan)
    rd_bytes = 32 * g("TCC_EA0_RDREQ_32B_sum") + 64 * g("TCC_EA0_RDREQ_64B_sum") + 128 * g("TCC_EA0_RDREQ_128B_sum")
    wr_bytes = 64 * g("TCC_EA0_WRREQ_64B_sum") + 32 * (g("TCC_EA0_WRREQ_sum") - g("TCC_EA0_WRREQ_64B_sum"))
    return dict(l2_hit=g("TCC_HIT_sum") / (g("TCC_HIT_sum") + g("TCC_MISS_sum")),
                ea_read_bytes_over_d=rd_bytes / d_bytes, ea_write_bytes_over_d=wr_bytes / d_bytes,
                ea_read_latency_cyc=g("TCC_EA0_RDREQ_LEVEL_sum") / g("TCC_EA0_RDREQ_sum"),
                ea_write_latency_cyc=g("TCC_EA0_WRREQ_LEVEL_sum") / g("TCC_EA0_WRREQ_sum"),
                tcp_l2_read_latency_cyc=g("TCP_TCC_READ_REQ_LATENCY_sum") / g("TCP_TCC_READ_REQ_sum"),
                streaming_frac=g("TCC_STREAMING_REQ_sum") / g("TCC_REQ_sum"),
                rd_dram_credit_stall=g("TCC_EA0_RDREQ_DRAM_CREDIT_STALL_sum"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/rotating/pmc")
    ap.add_argument("--worker", nargs=2)
    ap.add_argument("--only", default=None, help="comma list of point indices")
    a = ap.parse_args()
    if a.worker:
        return worker(*a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    pts = points()
    sel = range(len(pts)) if a.only is None else [int(v) for v in a.only.split(",")]
    rows_path = os.path.join(out, "rows.jsonl")
    for i in sel:
        p = pts[i]
        c = run_point(p, out, i)
        if p["src"] == "ring":
            d_bytes = p["d_mib"] * 2**20
        else:
            M, N, K = p["M"], p["N"], p["K"]
            d_bytes = (M * K + N * K + M * N) * 2
        row = dict(idx=i, **p, counters=c, **derive(c, d_bytes))
        with open(rows_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "counters"}),
              flush=True)


if __name__ == "__main__":
    main()
