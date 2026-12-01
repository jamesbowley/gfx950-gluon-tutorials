"""The Infinity Cache survival curve: the fraction of data still cached against the gap, the
distinct data that passes through the cache between two uses of a line.

Two kernels alternate:
  probe   reads one of N probe sets of R MiB in turn (set 0, 1, ..., N-1, 0, ...), first chunk to
          last, REUSE times per dispatch. Later passes are shifted by SHIFT chunks; with SHIFT = 1
          each line is re-read by the next program, which runs on another XCD (workgroups go
          round-robin over the 8 XCDs), so the re-read misses L2 and reaches the Infinity Cache.
  filler  streams W MiB that is never reused while it could still be cached: window j % 32 of a
          ring of 32 x W MiB (loads, default stores, or .cs stores)

The kernels of a stream run in order, so between the last use of a probe line and its next use the
cache sees the rest of its set, one filler, the other N - 1 sets each with its filler, and the start
of its set again: gap = N x (R + W) for every line, for any REUSE.

The firmware's HBM counter gives the bytes per probe + filler pair in steady state (rotating.measure:
graph of 384 dispatches for every point, 0.5 s warm-up, 1 s measured). The probe's miss fraction is
  (HBM per pair - filler cost - floor) / R
with the filler cost a * W + b fitted from filler-only points and the floor from a probe that fits
(N = 1, W = 0), both measured in the same process. Rows keep the raw numbers; survival_plot.py
does the subtraction.

    HIP_VISIBLE_DEVICES=0 python cache_survival.py --r-mib 64 --sets 2 --reuse 1,2,3 --tag head_p0
    python cache_survival.py --pmc-check --out results/mi355x/survival/pmc   # L2 counters of the re-read
"""

import argparse
import csv
import glob
import json
import math
import os
import random
import subprocess
import sys
import tempfile

import torch
import triton
import triton.language as tl

from timing_common import pm_sampler as pm
from timing_common import rotating

BLOCK, UNROLL, PPC, WARPS = 1024, 4, 8, 4
NPROG = 256 * PPC
CH = BLOCK * UNROLL  # fp32 per chunk (16 KiB)
M = 32               # filler windows: a filler line comes back after 32 pairs
MIN_D = 384          # dispatches per graph, the same for every point
KINDS = dict(read=(0, ""), write=(1, ""), write_cs=(1, ".cs"))
HEAD_GAPS = [128, 192, 224, 240] + list(range(248, 401, 8)) + [448, 512, 640]


@triton.jit
def probe_kernel(x_ptr, out_ptr, base_c, n_x, shift, BLOCK: tl.constexpr, UNROLL: tl.constexpr,
                 NPROG: tl.constexpr, REUSE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in range(pid, REUSE * n_x, NPROG):
        cc = c % n_x + (c // n_x) * shift
        cc = cc % n_x
        off = (base_c + cc).to(tl.int64) * (BLOCK * UNROLL)
        for u in tl.static_range(UNROLL):
            acc += tl.load(x_ptr + off + u * BLOCK + offs)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def filler_kernel(p_ptr, out_ptr, base_c, n_p, BLOCK: tl.constexpr, UNROLL: tl.constexpr,
                  NPROG: tl.constexpr, PK: tl.constexpr, SCACHE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    one = tl.full([BLOCK], 1.0, tl.float32)
    for c in range(pid, n_p, NPROG):
        off = (base_c + c).to(tl.int64) * (BLOCK * UNROLL)
        for u in tl.static_range(UNROLL):
            if PK == 0:
                acc += tl.load(p_ptr + off + u * BLOCK + offs)
            else:
                tl.store(p_ptr + off + u * BLOCK + offs, one, cache_modifier=SCACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def chunks(mib):
    return int(round(mib * 2**20 / 4 / CH))


class Buffers:
    def __init__(self, n_sets, r_c, w_max_c):
        self.x = torch.randn(max(1, n_sets * r_c) * CH, device="cuda")
        self.p = torch.randn(max(1, M * w_max_c) * CH, device="cuda")
        self.out = torch.empty(NPROG, device="cuda")

    def probe(self, s, r_c, reuse, shift=1):
        return lambda: probe_kernel[(NPROG,)](self.x, self.out, s * r_c, r_c, shift, BLOCK=BLOCK, UNROLL=UNROLL,
                                              NPROG=NPROG, REUSE=reuse, num_warps=WARPS)

    def filler(self, j, w_c, kind):
        pk, sc = KINDS[kind]
        return lambda: filler_kernel[(NPROG,)](self.p, self.out, (j % M) * w_c, w_c, BLOCK=BLOCK, UNROLL=UNROLL,
                                               NPROG=NPROG, PK=pk, SCACHE=sc, num_warps=WARPS)


def launchers(buf, n_sets, r_c, w_c, kind, reuse):
    """One period: pairs (probe set j % N, filler window j % M); no filler when W = 0, no probe when R = 0."""
    if w_c == 0:
        return [buf.probe(j, r_c, reuse) for j in range(n_sets)]
    if r_c == 0:
        return [buf.filler(j, w_c, kind) for j in range(M)]
    fs = []
    for j in range(n_sets * M // math.gcd(n_sets, M)):
        fs += [buf.probe(j % n_sets, r_c, reuse), buf.filler(j, w_c, kind)]
    return fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-mib", type=float, default=64)
    ap.add_argument("--sets", type=int, default=2)
    ap.add_argument("--kind", default="read", choices=list(KINDS))
    ap.add_argument("--reuse", default="1")
    ap.add_argument("--gaps", default=",".join(map(str, HEAD_GAPS)), help="target gaps, MiB")
    ap.add_argument("--ctrl-w", default="64,256", help="filler-only points (MiB) for the filler cost")
    ap.add_argument("--warmup", type=float, default=0.5)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--out", default="results/mi355x/survival/runs")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--prime", default=None,
                    help="hysteresis mode: comma list of priming gaps; each target gap is measured right after "
                         "0.5 s of each priming gap, in the same process")
    ap.add_argument("--pmc-check", action="store_true")
    ap.add_argument("--pmc-worker", default=None)
    a = ap.parse_args()
    if a.pmc_worker:
        return pmc_worker(a.pmc_worker)
    if a.pmc_check:
        return pmc_check(a.out)
    os.makedirs(a.out, exist_ok=True)
    rows_path = os.path.join(a.out, f"rows_{a.tag}.jsonl")
    if rotating.launch_traced(rows_path, os.path.join(a.out, "traces"), a.tag):
        return
    bdf = pm.bdf_of_current_device()
    r_c, n = chunks(a.r_mib), a.sets
    reuses = [int(v) for v in a.reuse.split(",")]
    w_of = lambda g: chunks(max(0.0, g / n - a.r_mib))
    primes = [float(v) for v in a.prime.split(",")] if a.prime else [None]
    pts = []
    for g in (float(v) for v in a.gaps.split(",")):
        if g / n - a.r_mib >= -1e-9:
            pts += [("probe", w_of(g), u, pg) for u in reuses for pg in primes]
    pts += [("floor", 0, 1, None)] * 2 + [("fill", chunks(float(w)), 1, None) for w in a.ctrl_w.split(",") if w]
    buf = Buffers(n, r_c, max([p[1] for p in pts] + [w_of(pg) for pg in primes if pg]))
    random.Random(a.tag).shuffle(pts)
    tmp = tempfile.mkdtemp(prefix="surv_")
    for what, w_c, reuse, prime in pts:
        if prime:
            fs = launchers(buf, n, r_c, w_of(prime), a.kind, reuse)
            npz = os.path.join(tmp, "prime.npz")
            rotating.measure(fs, r_c * CH * 4, npz, bdf, 0.5, 0.05, min_d=MIN_D)
            os.remove(npz)
        ns, rc = (1, r_c) if what == "floor" else (n, 0) if what == "fill" else (n, r_c)
        fs = launchers(buf, ns, rc, w_c, a.kind, reuse)
        npz = os.path.join(tmp, "pm.npz")
        r_b, w_b = rc * CH * 4, w_c * CH * 4
        m = rotating.measure(fs, (r_b * reuse + w_b) or 1, npz, bdf, a.warmup, a.seconds, min_d=MIN_D)
        os.remove(npz)
        assert MIN_D <= m["d"] < MIN_D + len(fs), m["d"]
        per_pair = 2 if (r_b and w_b) else 1
        hbm_pair = m.get("hbm_bytes_per_dispatch", float("nan")) * per_pair
        row = dict(what=what, kind=a.kind, sets=ns, r_mib=r_b / 2**20, w_mib=w_b / 2**20, reuse=reuse,
                   gap_mib=ns * (r_b + w_b) / 2**20, hbm_pair=hbm_pair, kernels_per_pair=per_pair, prime_gap=prime,
                   tag=a.tag, bdf=bdf, pid=os.getpid(), **m)
        rotating.emit(row, rows_path)
        raw = (hbm_pair - w_b) / r_b if (what == "probe") else hbm_pair / 2**20
        print(f"{a.tag} {what:5s} N={ns} R={row['r_mib']:.0f} x{reuse} W={row['w_mib']:.0f} "
              f"gap={row['gap_mib']:.0f}: {m['us']:.1f} us/dispatch  "
              f"{'miss~' if what == 'probe' else 'MiB/pair '}{raw:.3f}", flush=True)


# --- L2 check of the re-read: rocprofv3 --pmc resets L2 before each dispatch, so the counts are
# the dispatch's own: a re-read that hits L2 shows as hits, one that reaches the Infinity Cache as misses.

PMC = "TCC_HIT_sum TCC_MISS_sum TCC_REQ_sum"
PMC_CASES = [  # (name, R MiB, reuse, shift)
    ("64 MiB, read once", 64, 1, 1),
    ("64 MiB, twice, re-read by next program (other XCD)", 64, 2, 1),
    ("8 MiB, twice, re-read by next program (other XCD)", 8, 2, 1),
    ("8 MiB, twice, re-read by program + 8 (same XCD)", 8, 2, 8),
]
PMC_N = 10


def pmc_worker(meta):
    torch.cuda.init()
    buf = Buffers(1, chunks(64), 0)
    for _, r, reuse, shift in PMC_CASES:
        f = buf.probe(0, chunks(r), reuse, shift)
        for _ in range(PMC_N + 1):
            f()
        torch.cuda.synchronize()
    json.dump(dict(n=PMC_N), open(meta, "w"))


def pmc_check(out):
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    meta = os.path.join(out, "meta.json")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    cmd = ["rocprofv3", "--pmc", *PMC.split(), "--output-format", "csv", "-d", out, "-o", "pmc", "--",
           sys.executable, os.path.abspath(__file__), "--pmc-worker", meta]
    pr = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)), env=env, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit("pmc run failed")
    path = glob.glob(os.path.join(out, "**", "pmc_counter_collection.csv"), recursive=True)[0]
    per = {}
    for r in csv.DictReader(open(path)):
        if r["Kernel_Name"].startswith("probe_kernel"):
            per.setdefault(int(r["Dispatch_Id"]), {})[r["Counter_Name"]] = float(r["Counter_Value"])
    ids = sorted(per)
    assert len(ids) == len(PMC_CASES) * (PMC_N + 1), len(ids)
    L = ["L2 counters per probe dispatch under rocprofv3 --pmc (median of 10 dispatches after one "
         "untimed). Lines = R / 128 B.", "",
         "| case | lines | TCC_REQ | TCC_HIT | TCC_MISS | MISS / lines |", "|---|---|---|---|---|---|"]
    res = []
    for k, (name, r, reuse, shift) in enumerate(PMC_CASES):
        ds = [per[i] for i in ids[k * (PMC_N + 1) + 1:(k + 1) * (PMC_N + 1)]]
        med = {c: sorted(d[c] for d in ds)[len(ds) // 2] for c in PMC.split()}
        lines = r * 2**20 / 128
        res.append(dict(name=name, r_mib=r, reuse=reuse, shift=shift, lines=lines, **med))
        L.append(f"| {name} | {lines:.0f} | {med['TCC_REQ_sum']:.0f} | {med['TCC_HIT_sum']:.0f} | "
                 f"{med['TCC_MISS_sum']:.0f} | {med['TCC_MISS_sum'] / lines:.2f} |")
    json.dump(res, open(os.path.join(out, "pmc.json"), "w"), indent=1)
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
