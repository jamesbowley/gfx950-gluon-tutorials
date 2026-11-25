"""Can placement inside one buffer change the time? 8 sets carved from one allocation, timed per set.

One buffer (kept under 2 GiB so Triton/Gluon compile the same buffer loads) holds 8 sets of A and B,
sets 2 MiB-multiples apart:
  same    every set at the same offsets inside its 2 MiB blocks: sets differ only in which physical
          pages back them (bits above 2 MiB), which software cannot choose
  shift   the same, with B moved 256 B x set past its 2 MiB boundary (bits the layout does control)
Kernels: tile_read 128x128x64 (alloc_read.py) and AITER's gfx950 a16w16 GEMM, 128x128 tile. Per-dispatch
times from rocprofv3 --kernel-trace, 45 laps of the 8-set ring after 5 warm-up laps. Each process is a
fresh allocation; two processes test whether a per-set pattern follows the layout (reproduces) or the
physical pages (does not).

    HIP_VISIBLE_DEVICES=3 python onebuf.py --out results/mi355x/onebuf
"""

import argparse
import csv
import glob
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STRIDES = [16384, 16512, 14336, 3072]
SETS = 8
LAPS = 50
DROP = 5
MIB = 1 << 20


def worker(spec):
    import torch
    import alloc_read as ar
    from timing_common import kernels
    p = json.loads(spec)
    s = p["stride"]
    K = ar.STRIDES[s][1]
    R, ld = ar.rows_for(s), s // 2
    tb = R * s
    b_off = ar.round_up(tb, ar.ALIGN) + ar.ALIGN
    sp = ar.round_up(b_off + tb + 4 * MIB, ar.ALIGN)
    buf = ar.Buffer(SETS * sp)
    assert buf.raw.untyped_storage().size() <= ar.MAX_INT_32
    out = torch.empty((R // 128) ** 2, device="cuda")
    log = []
    for layout in ("same", "shift"):
        views = [(buf.view(i * sp, R, ld), buf.view(i * sp + b_off + (256 * i if layout == "shift" else 0), R, ld))
                 for i in range(SETS)]
        for kern in ("tile_read", "aiter"):
            if kern == "tile_read":
                fs = [ar.make_launch(a, b, K, ar.VARIANTS[0], out) for a, b in views]
            else:
                fs = [kernels.make_skinny(K, M=R, N=R, tile=(128, 128), x=a[:, :K], w=b[:, :K])[0] for a, b in views]
            for lap in range(LAPS):
                for i, f in enumerate(fs):
                    f()
                    log.append((layout, kern, lap, i))
            torch.cuda.synchronize()
    print("JSON" + json.dumps(dict(log=log, base=buf.base)), flush=True)


def run(stride, proc, out):
    tag = f"onebuf_{stride}_{proc}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", out, "-o", tag, "--",
           sys.executable, os.path.abspath(__file__), "--worker", json.dumps(dict(stride=stride))]
    pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(tag + " failed")
    meta = json.loads([l for l in pr.stdout.splitlines() if l.startswith("JSON")][-1][4:])
    path = glob.glob(os.path.join(out, "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
    rs = [r for r in csv.DictReader(open(path)) if "tile_read" in r["Kernel_Name"] or "gemm_a16w16" in r["Kernel_Name"]]
    rs.sort(key=lambda r: int(r["Dispatch_Id"]))
    for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
        os.remove(f)
    log = meta["log"]
    # make_skinny's check() is not called, so only the logged launches are traced
    assert len(rs) == len(log), (len(rs), len(log))
    per = {}
    for (layout, kern, lap, i), r in zip(log, rs):
        if lap >= DROP:
            per.setdefault((layout, kern, i), []).append((int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3)
    rows = []
    for (layout, kern, i), ts in per.items():
        ts = np.array(ts)
        med = float(np.median(ts))
        ci = 1.96 * 1.2533 * float(np.median(np.abs(ts - med))) * 1.4826 / math.sqrt(len(ts))
        rows.append(dict(stride=stride, proc=proc, layout=layout, kern=kern, set=i, us=med, ci=ci))
    return rows


def summarize(rows, out):
    L = ["# 8 sets carved from one buffer, time per set (MI355X)", "",
         f"Kernel-trace median per set over {LAPS - DROP} laps. Spread: (slowest - fastest set) / median. CI: "
         "median 95% half-width of one set's median. r: per-set times of process 1 against process 2 (does the "
         "pattern follow the layout?). Shift effect: 'shift' ring mean minus 'same' ring mean.", "",
         "| stride | kernel | layout | median us | spread p1 | spread p2 | CI | r p1 vs p2 |", "|---|---|---|---|---|---|---|---|"]
    dec = []
    for s in STRIDES:
        for kern in ("tile_read", "aiter"):
            for layout in ("same", "shift"):
                v = {pr: np.array([r["us"] for r in sorted(rows, key=lambda r: r["set"])
                                   if r["stride"] == s and r["kern"] == kern and r["layout"] == layout and r["proc"] == pr])
                     for pr in (0, 1)}
                med = float(np.median(np.concatenate(list(v.values()))))
                ci = float(np.median([r["ci"] for r in rows if r["stride"] == s and r["kern"] == kern and r["layout"] == layout])) / med
                sp = {pr: (x.max() - x.min()) / med for pr, x in v.items()}
                rr = float(np.corrcoef(v[0], v[1])[0, 1])
                L.append(f"| {s} | {kern} | {layout} | {med:.1f} | {100 * sp[0]:.2f}% | {100 * sp[1]:.2f}% | {100 * ci:.2f}% | {rr:+.2f} |")
                dec.append((s, kern, layout, max(sp.values()), ci, rr))
    L += ["", "## Decision", ""]
    for s, kern, layout, sp, ci, rr in dec:
        if layout != "same":
            continue
        verdict = ("no per-set effect" if sp < max(0.005, 5 * ci) else
                   ("per-set effect that follows the layout" if rr >= 0.8 else "per-set effect from physical pages (does not reproduce)"))
        sh = [d for d in dec if d[0] == s and d[1] == kern and d[2] == "shift"][0]
        L.append(f"- {s} {kern}: same offsets spread {100 * sp:.2f}% ({verdict}); B shifted 256 B x set: spread "
                 f"{100 * sh[3]:.2f}%, r {sh[5]:+.2f}.")
    text = "\n".join(L)
    open(os.path.join(out, "summary.md"), "w").write(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mi355x/onebuf")
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    rows = []
    for proc in (0, 1):
        for s in STRIDES:
            rows += run(s, proc, out)
            json.dump(rows, open(os.path.join(out, "rows.json"), "w"), indent=1)
            print(f"stride {s} process {proc + 1} done", flush=True)
    summarize(rows, out)


if __name__ == "__main__":
    main()
