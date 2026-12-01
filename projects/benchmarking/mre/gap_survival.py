"""How much other data has to pass through the Infinity Cache before data is gone from it.

One probe tensor A of R = 64 MiB. A visit reads A, then a filler kernel reads W MiB that is not
reused (window j % 16 of a ring of 16 windows). Between two visits to a line the cache sees the rest
of A, the filler and the start of A again: the gap is R + W, the same for every line of A.

Every point starts with a flush (one read of 1 GiB that is not used again), then replays its visit
sequence untimed for 0.5 s and measured for 1 s (timing_common.mre: firmware DRAM counter, stall
check). Variants, how A is read per visit:
  reads1, reads2, reads3  one launch reading A 1, 2 or 3 times; each later pass is shifted by one
                          chunk, so a line is re-read by the next workgroup, on another XCD, about
                          one pass after its first read
  reread_now              one launch; each workgroup reads its chunk, then at once the next
                          workgroup's chunk (on another XCD), which that workgroup is reading too
  launch2                 two one-pass launches, the second starting one chunk over
  launch2_same            two one-pass launches, the second not shifted (the same workgroups)
  ring1, ring2            no probe and no filler: launches of 64 MiB windows walk forward through a
                          ring of F MiB (the --gaps value), read once or twice; every line is used
                          alike and its gap is F
A variant can carry "@random": the filler windows then start at random 128 B lines inside 8 MiB of
slack each, instead of back to back at multiples of W.

The probe's miss fraction (gap_plot.py) is
  (HBM per visit - filler(W) - floor) / R
with filler(W) = a W + b fitted to the filler-only points and floor the variant's own point at
gap = R (W = 0 or F = R: A fits), all measured in the same process.

    HIP_VISIBLE_DEVICES=0 python gap_survival.py --tag p0      # ~5 min -> results/mi355x/gap/rows_p0.jsonl
    python gap_survival.py --pmc-check                        # L2 counters of the re-reads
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

import torch
import triton
import triton.language as tl

from timing_common import mre
from timing_common import pm_sampler as pm

MIB = 2**20
BLOCK, UNROLL, NPROG, WARPS = 1024, 4, 2048, 4
CH = BLOCK * UNROLL  # fp32 per chunk (16 KiB)
LINE = 32            # fp32 per 128 B line
R_MIB = 64
RING = 16            # filler windows
SLACK_MIB = 8        # room per window for a random start ("@random")
FLUSH_MIB = 1024
GAPS = [64, 128, 192, 224, 240, 248, 256] + list(range(264, 401, 8)) + [416, 448, 480, 512, 576, 640]
FILL_W = "64,256,576"
VARIANTS = {
    "reads1": dict(passes=1), "reads2": dict(passes=2), "reads3": dict(passes=3),
    "reread_now": dict(passes=2, now=True),
    "launch2": dict(launches=2, start=1), "launch2_same": dict(launches=2, start=0),
    "ring1": dict(ring=True), "ring2": dict(passes=2, ring=True),
}


def spec(name):
    s = dict(passes=1, launches=1, start=1, now=False, ring=False)
    s.update(VARIANTS[name])
    return s


@triton.jit
def probe_kernel(x_ptr, out_ptr, base_c, n_x, n_ring, start, shift, BLOCK: tl.constexpr, UNROLL: tl.constexpr,
                 NPROG: tl.constexpr, REUSE: tl.constexpr, NOW: tl.constexpr):
    """Reads chunks base_c .. base_c + n_x - 1 (mod n_ring) REUSE times."""
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    if NOW:
        for c in range(pid, n_x, NPROG):
            for k in tl.static_range(REUSE):
                cc = (base_c + (c + k) % n_x) % n_ring
                off = cc.to(tl.int64) * (BLOCK * UNROLL)
                for u in tl.static_range(UNROLL):
                    acc += tl.load(x_ptr + off + u * BLOCK + offs)
    else:
        for c in range(pid, REUSE * n_x, NPROG):
            cc = (base_c + (c % n_x + (c // n_x) * shift + start) % n_x) % n_ring
            off = cc.to(tl.int64) * (BLOCK * UNROLL)
            for u in tl.static_range(UNROLL):
                acc += tl.load(x_ptr + off + u * BLOCK + offs)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def read_kernel(p_ptr, out_ptr, base_e, n_c, BLOCK: tl.constexpr, UNROLL: tl.constexpr, NPROG: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in range(pid, n_c, NPROG):
        off = base_e + c.to(tl.int64) * (BLOCK * UNROLL)
        for u in tl.static_range(UNROLL):
            acc += tl.load(p_ptr + off + u * BLOCK + offs)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def chunks(mib):
    return int(round(mib * MIB / 4 / CH))


class Buffers:
    def __init__(self, r_mib, w_max_mib, ring_mib=0, slack_mib=0, flush_mib=FLUSH_MIB):
        self.r_c = chunks(r_mib)
        self.slack_c = chunks(slack_mib)
        self.x = torch.randn(max(self.r_c, chunks(ring_mib)) * CH, device="cuda")
        self.fill = torch.randn(max(1, RING * (chunks(w_max_mib) + self.slack_c)) * CH, device="cuda")
        self.flush_buf = torch.randn(max(1, chunks(flush_mib)) * CH, device="cuda")
        self.out = torch.empty(NPROG, device="cuda")

    def probe(self, passes, start=0, shift=1, now=False, base_c=0, n_ring=None):
        n_ring = n_ring or self.r_c
        return lambda: probe_kernel[(NPROG,)](self.x, self.out, base_c, self.r_c, n_ring, start, shift, BLOCK=BLOCK,
                                              UNROLL=UNROLL, NPROG=NPROG, REUSE=passes, NOW=now, num_warps=WARPS)

    def filler(self, base_e, w_c):
        return lambda: read_kernel[(NPROG,)](self.fill, self.out, base_e, w_c, BLOCK=BLOCK, UNROLL=UNROLL,
                                             NPROG=NPROG, num_warps=WARPS)

    def filler_bases(self, w_c, layout, seed):
        """Element offsets of the RING filler windows."""
        if layout == "aligned":
            return [j * w_c * CH for j in range(RING)]
        rng = random.Random(seed)
        return [j * (w_c + self.slack_c) * CH + rng.randrange(self.slack_c * CH // LINE) * LINE for j in range(RING)]

    def flush(self):
        read_kernel[(NPROG,)](self.flush_buf, self.out, 0, self.flush_buf.numel() // CH, BLOCK=BLOCK,
                              UNROLL=UNROLL, NPROG=NPROG, num_warps=WARPS)
        torch.cuda.synchronize()


def sequence(buf, what, layout, mib, seed):
    """One period of dispatches. Probe variants: RING visits (probe launches, then filler window j);
    ring variants: windows of R walking forward through a ring of `mib`; fill: the filler windows."""
    if what == "fill":
        w_c = chunks(mib)
        return [buf.filler(b, w_c) for b in buf.filler_bases(w_c, layout, seed)]
    s = spec(what)
    if s["ring"]:
        f_c = chunks(mib)
        n = f_c // math.gcd(f_c, buf.r_c)
        return [buf.probe(s["passes"], base_c=(k * buf.r_c) % f_c, n_ring=f_c) for k in range(n)]
    probe = [buf.probe(s["passes"], start=k * s["start"], now=s["now"]) for k in range(s["launches"])]
    w_c = chunks(mib)
    if w_c == 0:
        return probe
    return [f for b in buf.filler_bases(w_c, layout, seed) for f in probe + [buf.filler(b, w_c)]]


def run(a):
    bdf = pm.bdf_of_current_device()
    gaps = [float(g) for g in a.gaps.split(",")]
    specs = [(v.split("@") + ["aligned"])[:2] for v in a.variants.split(",")]
    pts = []
    for v, layout in specs:
        ring = spec(v)["ring"]
        pts += [(v, layout, g if ring else g - R_MIB) for g in gaps]
    layouts = sorted({lay for v, lay in specs if not spec(v)["ring"]})
    pts += [("fill", lay, float(w)) for lay in layouts for w in a.fill_w.split(",") if w]
    w_max = max([m for v, _, m in pts if v == "fill" or not spec(v)["ring"]], default=0)
    ring_max = max([m for v, _, m in pts if v != "fill" and spec(v)["ring"]], default=0)
    buf = Buffers(R_MIB, w_max, ring_max, SLACK_MIB if "random" in layouts else 0)
    random.Random(a.tag).shuffle(pts)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"rows_{a.tag}.jsonl")
    for what, layout, mib in pts:
        fs = sequence(buf, what, layout, mib, f"{a.tag}-{what}-{mib}")
        if what == "fill":
            passes, launches, per_visit, probe_mib, w_mib, gap = 0, 0, 1, 0.0, mib, None
        else:
            s = spec(what)
            passes, launches, probe_mib = s["passes"], s["launches"], float(R_MIB)
            w_mib = 0.0 if s["ring"] else mib
            gap = mib if s["ring"] else R_MIB + mib
            per_visit = launches + (1 if w_mib else 0)
        buf.flush()
        r = mre.measure(fs, (passes * launches * probe_mib + w_mib) * MIB / per_visit, bdf,
                        warmup=a.warmup, seconds=a.seconds)
        mre.warn_stalls(r, f"{what}@{layout} {mib:.0f}")
        hbm_visit = r["dram_gbps"] * 1e3 * r["us"] * per_visit if "dram_gbps" in r else float("nan")
        row = dict(tag=a.tag, bdf=bdf, pid=os.getpid(), what=what, layout=layout, passes=passes, launches=launches,
                   r_mib=probe_mib, w_mib=w_mib, gap_mib=gap, dispatches_per_visit=per_visit, hbm_visit=hbm_visit, **r)
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        raw = (hbm_visit - w_mib * MIB) / (R_MIB * MIB) if probe_mib else hbm_visit / MIB
        print(f"{a.tag} {what:12s} {layout:7s} gap={gap or 0:4.0f} W={w_mib:4.0f}: {r['us']:6.1f} us/dispatch  "
              f"{'miss~' if probe_mib else 'MiB/visit '}{raw:.3f}", flush=True)


# --- L2 check under rocprofv3 --pmc: TCC (L2) counters of each probe dispatch.

PMC = "TCC_HIT_sum TCC_MISS_sum TCC_REQ_sum"
PMC_CASES = [  # (name, R MiB, launches: [(passes, start, shift)])
    ("64 MiB, one pass", 64, [(1, 0, 1)]),
    ("64 MiB, two passes in one launch, re-read on another XCD", 64, [(2, 0, 1)]),
    ("64 MiB, two launches, second one chunk over", 64, [(1, 0, 1), (1, 1, 1)]),
    ("8 MiB, two passes in one launch, re-read on another XCD", 8, [(2, 0, 1)]),
    ("8 MiB, two passes in one launch, re-read on the same XCD", 8, [(2, 0, 8)]),
    ("8 MiB, two launches, second one chunk over", 8, [(1, 0, 1), (1, 1, 1)]),
    ("8 MiB, two launches, second eight chunks over", 8, [(1, 0, 1), (1, 8, 1)]),
    ("8 MiB, two launches, second not shifted", 8, [(1, 0, 1), (1, 0, 1)]),
]
PMC_N = 10


def pmc_worker(meta):
    buf = Buffers(64, 0, flush_mib=0)
    for _, r, ls in PMC_CASES:
        r_c = chunks(r)
        fs = [lambda p=p, s=s, sh=sh: probe_kernel[(NPROG,)](buf.x, buf.out, 0, r_c, r_c, s, sh, BLOCK=BLOCK,
                                                             UNROLL=UNROLL, NPROG=NPROG, REUSE=p, NOW=False,
                                                             num_warps=WARPS)
              for p, s, sh in ls]
        for _ in range(PMC_N + 1):
            for f in fs:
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
    assert len(ids) == sum(len(ls) for _, _, ls in PMC_CASES) * (PMC_N + 1), len(ids)
    L = ["L2 counters per probe launch under rocprofv3 --pmc (median of 10 repeats after one untimed). "
         "Lines = R / 128 B; a launch that reads each line once from beyond L2 has MISS / lines = 1 per pass.", "",
         "| case | launch | lines | TCC_REQ | TCC_HIT | TCC_MISS | MISS / lines |", "|---|---|---|---|---|---|---|"]
    res, pos = [], 0
    for name, r, ls in PMC_CASES:
        k = len(ls)
        block = ids[pos:pos + k * (PMC_N + 1)]
        pos += k * (PMC_N + 1)
        lines = r * MIB / 128
        for li in range(k):
            ds = [per[i] for i in block[k + li::k]]
            med = {c: sorted(d[c] for d in ds)[len(ds) // 2] for c in PMC.split()}
            res.append(dict(name=name, launch=li + 1, r_mib=r, lines=lines, **med))
            L.append(f"| {name} | {li + 1} | {lines:.0f} | {med['TCC_REQ_sum']:.0f} | {med['TCC_HIT_sum']:.0f} | "
                     f"{med['TCC_MISS_sum']:.0f} | {med['TCC_MISS_sum'] / lines:.2f} |")
    json.dump(res, open(os.path.join(out, "pmc.json"), "w"), indent=1)
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaps", default=",".join(str(g) for g in GAPS),
                    help="gaps, MiB (gap = 64 is the floor); for ring variants the ring size F")
    ap.add_argument("--variants", default="reads1,reads2,reads3,launch2", help="name[@random],...")
    ap.add_argument("--fill-w", default=FILL_W, help="filler-only points, MiB")
    ap.add_argument("--warmup", type=float, default=0.5)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--out", default="results/mi355x/gap")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--pmc-check", action="store_true")
    ap.add_argument("--pmc-worker", default=None)
    a = ap.parse_args()
    if a.pmc_worker:
        return pmc_worker(a.pmc_worker)
    if a.pmc_check:
        return pmc_check(os.path.join(a.out, "pmc"))
    run(a)


if __name__ == "__main__":
    main()
