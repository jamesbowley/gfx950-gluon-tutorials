"""Time per set of a 32-set rotating ring of separately allocated tensors (as bench.py allocates them).

Does each set of a rotating buffer run at its own speed, and how many sets does the ring average need?
For each row stride, 32 sets of A and B (each tensor its own torch allocation, rows chosen so A + B
>= 96 MiB, so the ring is cold), two kernels: tile_read 128x128x64 (alloc_read.py) and AITER's gfx950
a16w16 GEMM with the 128x128 tile. Per-dispatch times from rocprofv3 --kernel-trace, 45 laps after 5
warm-up laps; two processes (fresh allocations).

Figure: time per set (median and 95% interval) for each process, and the 95th-percentile error of the
mean of N randomly chosen sets against the mean of all 32 (resampled), against N.

    HIP_VISIBLE_DEVICES=3 python per_set.py --out results/mi355x/per_set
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
# stride (bytes) -> (label, K)
STRIDES = {3072: ("K 1536", 1536), 14336: ("K 7168", 7168), 16512: ("K 8192 + 128 B pad", 8192)}
SETS = 32
LAPS = 50
DROP = 5
MIB = 1 << 20
# --large: every set larger than the 256 MiB MALL (the cache rule then asks for 2 sets)
LARGE_READ_MIB = 384                                  # tile_read: A + B per set
LARGE_GEMM_MN = {3072: 12288, 14336: 8192, 16512: 8192}  # AITER: M = N, A + B + C = 352 to 384 MiB


def worker(spec):
    import torch
    import alloc_read as ar
    from timing_common import kernels
    p = json.loads(spec)
    s = p["stride"]
    K = STRIDES[s][1]
    ld = s // 2
    log, ptrs, rows = [], [], {}
    for kern in ("tile_read", "aiter"):
        if p.get("large"):
            R = (-(-(LARGE_READ_MIB * MIB) // (2 * s)) + 127) // 128 * 128 if kern == "tile_read" else LARGE_GEMM_MN[s]
        else:
            R = ar.rows_for(s)
        rows[kern] = R
        sets = [(torch.zeros((R, ld), device="cuda", dtype=torch.float16),
                 torch.zeros((R, ld), device="cuda", dtype=torch.float16)) for _ in range(SETS)]
        if kern == "tile_read":
            out = torch.empty((R // 128) ** 2, device="cuda")
            fs = [ar.make_launch(a, b, K, ar.VARIANTS[0], out) for a, b in sets]
        else:
            fs = [kernels.make_skinny(K, M=R, N=R, tile=(128, 128), x=a[:, :K], w=b[:, :K])[0] for a, b in sets]
        for lap in range(LAPS):
            for i, f in enumerate(fs):
                f()
                log.append((kern, lap, i))
        torch.cuda.synchronize()
        ptrs += [(kern, a.data_ptr(), b.data_ptr()) for a, b in sets]
        del fs, sets
        torch.cuda.empty_cache()
    print("JSON" + json.dumps(dict(log=log, ptrs=ptrs, rows=rows)), flush=True)


def run(stride, proc, out, large=False):
    tag = f"per_set_{stride}_{proc}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", out, "-o", tag, "--",
           sys.executable, os.path.abspath(__file__), "--worker", json.dumps(dict(stride=stride, large=large))]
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
    assert len(rs) == len(log), (len(rs), len(log))
    per = {}
    for (kern, lap, i), r in zip(log, rs):
        if lap >= DROP:
            per.setdefault((kern, i), []).append((int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3)
    rows = []
    for (kern, i), ts in sorted(per.items()):
        ts = np.array(ts)
        med = float(np.median(ts))
        ci = 1.96 * 1.2533 * float(np.median(np.abs(ts - med))) * 1.4826 / math.sqrt(len(ts))
        ptr = [x for x in meta["ptrs"] if x[0] == kern][i]
        rows.append(dict(stride=stride, proc=proc, kern=kern, set=i, us=med, ci=ci,
                         a_ptr=ptr[1], b_ptr=ptr[2], rows=meta["rows"][kern]))
    return rows


def sets_curve(us, rng, ns=(1, 2, 4, 8, 16)):
    mu = us.mean()
    return {n: float(np.percentile(np.abs(np.array([rng.choice(us, n, replace=False).mean()
                                                    for _ in range(5000)]) / mu - 1), 95)) for n in ns}


def analyze(rows, out, large=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    kerns = [("tile_read", "read kernel (tile_read 128x128)"), ("aiter", "AITER GEMM 128x128")]
    strides = [s for s in STRIDES if any(r["stride"] == s for r in rows)]
    fig, axs = plt.subplots(len(kerns), len(strides) + 1, figsize=(5 * (len(strides) + 1), 4.2 * len(kerns)),
                            squeeze=False)
    size = (f"sets larger than the 256 MiB MALL (read: A + B >= {LARGE_READ_MIB} MiB; GEMM: M = N = "
            + ", ".join(f"{LARGE_GEMM_MN[s]} at {s} B" for s in LARGE_GEMM_MN) + ")") if large else "A + B >= 96 MiB per set"
    L = ["# Time per set: 32 separately allocated sets (MI355X)", "",
         f"Each tensor its own torch allocation (as bench.py), {size}, ring cold. Kernel-trace "
         f"median per set over {LAPS - DROP} laps; CI: median 95% half-width of one set's median. Spread: (slowest - "
         "fastest set) / mean. sd: standard deviation of the 32 set medians / mean. N sets: 95th percentile of "
         "|mean of N random sets - mean of all 32| / mean (resampled). Two processes = two fresh allocations.", "",
         "| stride | kernel | process | mean us | spread | sd | CI | N=1 | N=2 | N=4 | N=8 | N=16 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ki, (kern, klab) in enumerate(kerns):
        for si, s in enumerate(strides):
            ax = axs[ki][si]
            for proc, mk in ((0, "o"), (1, "s")):
                rr = sorted([r for r in rows if r["stride"] == s and r["kern"] == kern and r["proc"] == proc],
                            key=lambda r: r["set"])
                if not rr:
                    continue
                us = np.array([r["us"] for r in rr])
                ci = np.array([r["ci"] for r in rr])
                mu = us.mean()
                ax.errorbar(np.arange(len(us)) + (0.15 if proc else -0.15), 100 * (us / mu - 1), yerr=100 * ci / mu,
                            fmt=mk, ms=3.5, lw=0.8, capsize=1.5, label=f"process {proc + 1}")
                c = sets_curve(us, rng)
                L.append(f"| {s} | {kern} | {proc + 1} | {mu:.1f} | {100 * (us.max() - us.min()) / mu:.2f}% | "
                         f"{100 * us.std() / mu:.2f}% | {100 * np.median(ci) / mu:.2f}% | "
                         + " | ".join(f"{100 * c[n]:.2f}%" for n in (1, 2, 4, 8, 16)) + " |")
                axs[ki][-1].plot(list(c), [100 * v for v in c.values()], mk + "-", ms=4,
                                 label=f"{s} B ({STRIDES[s][0]}), p{proc + 1}")
            ax.axhline(0, color="0.5", lw=0.6)
            ax.set_title(f"{klab}\n{s} B rows ({STRIDES[s][0]})", fontsize=9)
            ax.set_xlabel("set (separate allocation)")
            ax.set_ylabel("time vs ring mean (%)")
            ax.legend(fontsize=7)
        ax = axs[ki][-1]
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        ax.set_xlabel("sets averaged (random choice of the 32)")
        ax.set_ylabel("95th percentile error of the mean (%)")
        ax.set_title(f"{klab}: error of an N-set ring", fontsize=9)
        ax.axhline(0.5, color="0.6", lw=0.6, ls="--")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "per_set.png"), dpi=120)
    L += ["", "![time per set](per_set.png)", ""]
    text = "\n".join(L)
    open(os.path.join(out, "summary.md"), "w").write(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mi355x/per_set")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--large", action="store_true", help="every set larger than the 256 MiB MALL")
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "rows.json")
    if not a.analyze:
        rows = []
        for proc in (0, 1):
            for s in STRIDES:
                rows += run(s, proc, out, a.large)
                json.dump(rows, open(path, "w"), indent=1)
                print(f"stride {s} process {proc + 1} done", flush=True)
    analyze(json.load(open(path)), out, a.large)


if __name__ == "__main__":
    main()
