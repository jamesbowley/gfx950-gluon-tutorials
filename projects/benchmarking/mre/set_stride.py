"""Does a rotating set's time depend on which set it is, or where it sits in memory? 128x128 tile,
4096x4096x8192 fp16 GEMM (AITER gfx950), for a few row-stride pads.

Two layouts of 8 sets, each traced with rocprofv3 --kernel-trace over 50 laps of the rotation
(kernel time per dispatch, cold because 8 x 160 MiB >> 256 MiB):
- separate: every set's x and w are separate torch allocations (what a benchmark normally does);
- offsets:  all sets' x and w come from one buffer each; set s starts at s x (set size) + OFFSETS[s]
  bytes. Under a linear XOR L2 channel hash, moving a buffer only relabels the channels, so the
  offsets should not matter there; if they do, the cause is past the L2 hash (HBM banks, 2 MiB
  translation fragments, ...);
- wshift:   as offsets, but only w moves: set s has w shifted by 256 s bytes against x, which steps
  the channel offset between A's and B's rows through 0 to 7.

    HIP_VISIBLE_DEVICES=4 python set_stride.py --out results/mi350x/set_stride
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
SETS = 8
LAPS = 50
OFFSETS = [0, 256, 4096, 65536, 1 << 20, (1 << 20) + 512, 3 << 20, 7 << 20]


def worker(spec):
    import torch
    from timing_common import kernels
    p = json.loads(spec)
    ld = K + p["pad_b"] // 2
    fs = []
    if p["layout"] in ("offsets", "wshift"):
        rows = {"x": M, "w": N}
        bufs = {}
        for name, r in rows.items():
            per = r * ld * 2 + (8 << 20)
            bufs[name] = torch.randn(SETS * per // 2, device="cuda", dtype=torch.float16)
        for s in range(SETS):
            views = {}
            for name, r in rows.items():
                per = r * ld * 2 + (8 << 20)
                shift = OFFSETS[s] if p["layout"] == "offsets" else (256 * s if name == "w" else 0)
                start = (s * per + shift) // 2
                views[name] = bufs[name][start:start + r * ld].view(r, ld)[:, :K]
            launch, _, _ = kernels.make_skinny(K, M=M, N=N, tile=(128, 128), x=views["x"], w=views["w"])
            fs.append(launch)
    else:
        for s in range(SETS):
            torch.manual_seed(1234 + s)
            launch, _, _ = kernels.make_skinny(K, M=M, N=N, tile=(128, 128), pad=p["pad_b"] // 2)
            fs.append(launch)
    for i in range(SETS * 4):
        fs[i % SETS]()
    torch.cuda.synchronize()
    for i in range(SETS * LAPS):
        fs[i % SETS]()
    torch.cuda.synchronize()


def run(p, out):
    tag = f"{p['layout']}_pad{p['pad_b']}_r{p['rep']}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", out, "-o", tag, "--",
           sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p)]
    pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(tag + " failed")
    path = glob.glob(os.path.join(out, "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
    rs = [r for r in csv.DictReader(open(path)) if "gemm_a16w16" in r["Kernel_Name"]]
    rs.sort(key=lambda r: int(r["Dispatch_Id"]))
    for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
        os.remove(f)
    us = np.array([(int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3 for r in rs])[-SETS * LAPS:]
    per_set = us.reshape(LAPS, SETS)[5:]
    return dict(p, per_set_median=np.median(per_set, axis=0).tolist(), per_set_p10=np.percentile(per_set, 10, axis=0).tolist(),
                per_set_p90=np.percentile(per_set, 90, axis=0).tolist(), median=float(np.median(per_set)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/set_stride")
    ap.add_argument("--pads", default="0,128,512,1024")
    ap.add_argument("--layouts", default="separate,offsets")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    rows = []
    for rep in range(a.repeats):
        for layout in a.layouts.split(","):
            for pad in [int(v) for v in a.pads.split(",")]:
                r = run(dict(layout=layout, pad_b=pad, rep=rep), out)
                rows.append(r)
                ps = np.array(r["per_set_median"])
                print(f"{layout} pad {pad} B rep {rep}: median {r['median']:.1f} us; per set " +
                      " ".join(f"{v:.1f}" for v in ps) + f" (max/min {ps.max() / ps.min():.3f})", flush=True)
                json.dump(rows, open(os.path.join(out, "rows.json"), "w"), indent=1)
    L = ["Kernel-trace time per set (median over 45 laps of 8 sets), 128x128 tile. offsets layout: set s at "
         "s x size + " + ", ".join(f"{o}" for o in OFFSETS) + " bytes.", "",
         "| layout | pad (B) | rep | median us | " + " | ".join(f"set {s}" for s in range(SETS)) + " | max/min |",
         "|---|---|---|---|" + "---|" * SETS + "---|"]
    for r in rows:
        ps = np.array(r["per_set_median"])
        L.append(f"| {r['layout']} | {r['pad_b']} | {r['rep']} | {r['median']:.1f} | " +
                 " | ".join(f"{v:.1f}" for v in ps) + f" | {ps.max() / ps.min():.3f} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
