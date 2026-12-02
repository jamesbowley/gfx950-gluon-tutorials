"""How much other data has to pass through the Infinity Cache before data is gone from it.

A probe tensor A of R = 64 MiB and a filler of W MiB alternate, every read or write its own launch:

    visit = P launches reading A, then the filler: F reads of one reused window, or one launch of a
            streaming window (window j % 16 of a ring of 16, never reused while it could be cached)

Between two visits to a line of A the cache sees the rest of A, the filler and the start of A again:
the gap is R + W for every line. Repeated launches of the same data start one chunk over, and
re-reads of the reused filler come in pieces of at most 32 MiB, so every repeat finds its data
still cached.

Cases (P = probe reads per visit, F = filler reads per visit, "s" = streaming filler):
  p1fs, p2fs         probe against streaming filler (default loads)
  p1f1, p2f2         probe and reused filler used equally
  p2f1, p3f2         probe used once more than the reused filler
  p3f1, p1f2         a third probe read in the unequal case; the mirror case (filler re-read)
  p1fs-cg, p1fs-store, p1fs-cs   streaming filler with .cg loads, default stores, .cs stores
  fill-<kind>        filler alone (its HBM cost per byte and per launch)

Every point: build the graph, flush (read 1 GiB once), replay untimed for --warmup s, then for
--seconds s under the firmware HBM counter (common/measure.py). Rows go to
results/mi355x/rotation_gap/rows_<tag>.jsonl; rotation_gap_plot.py turns them into miss fractions.

    HIP_VISIBLE_DEVICES=0 python rotation_gap.py --tag p0                 # ~10 min
    HIP_VISIBLE_DEVICES=0 python rotation_gap.py --plan warmup --tag w0   # ~1 min: warm-up 0 against 0.5 s
    HIP_VISIBLE_DEVICES=0 python rotation_gap.py --plan extra --tag e0    # ~5 min: p3f1, p1f2, more store gaps
"""

import argparse
import json
import math
import os
import random

import torch
import triton
import triton.language as tl

from common import measure
from common import pm_sampler as pm

MIB = 2**20
BLOCK, UNROLL, NPROG, WARPS = 1024, 4, 2048, 4
CH = BLOCK * UNROLL  # fp32 per chunk (16 KiB)
R_MIB = 64
RING = 16            # streaming filler windows
PIECE_MIB = 32       # reused filler re-read in pieces of this size
FLUSH_MIB = 1024
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "mi355x", "rotation_gap")

KINDS = {"load": ("load", ""), "cg": ("load", ".cg"), "store": ("store", ""), "cs": ("store", ".cs")}
CASES = {  # name: (P, F or "s", filler kind)
    "p1fs": (1, "s", "load"), "p2fs": (2, "s", "load"),
    "p1f1": (1, 1, "load"), "p2f2": (2, 2, "load"), "p2f1": (2, 1, "load"), "p3f2": (3, 2, "load"),
    "p3f1": (3, 1, "load"), "p1f2": (1, 2, "load"),
    "p1fs-cg": (1, "s", "cg"), "p1fs-store": (1, "s", "store"), "p1fs-cs": (1, "s", "cs"),
}
GAPS_AB = [64, 128, 192, 224, 240, 248, 256] + list(range(264, 521, 8)) + [544, 576, 640]
GAPS_C = [64, 256, 288, 320, 384, 448, 512, 640, 1024]
FILL_W = {"load": [64, 256, 576, 960], "cg": [64, 256, 576, 960], "store": [64, 256, 576, 960],
          "cs": [64, 256, 576, 960]}
WARMUP_GAPS = [64, 264, 272, 360, 464, 512]
PLANS = {
    "full": [(c, GAPS_AB) for c in ("p1f1", "p2f2", "p2f1", "p3f2", "p2fs")]
            + [("p1fs", sorted(set(GAPS_AB) | set(GAPS_C)))]
            + [(c, GAPS_C) for c in ("p1fs-cg", "p1fs-store", "p1fs-cs")],
    "warmup": [(c, WARMUP_GAPS) for c in ("p1fs", "p2fs", "p3f2")],
    "extra": [(c, GAPS_AB) for c in ("p3f1", "p1f2")]
             + [("p1fs-store", [64] + [g for g in GAPS_AB if g not in GAPS_C])],
}


@triton.jit
def load_kernel(x_ptr, out_ptr, base_c, n_c, start, BLOCK: tl.constexpr, UNROLL: tl.constexpr,
                NPROG: tl.constexpr, CACHE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in range(pid, n_c, NPROG):
        off = (base_c + (c + start) % n_c).to(tl.int64) * (BLOCK * UNROLL)
        for u in tl.static_range(UNROLL):
            acc += tl.load(x_ptr + off + u * BLOCK + offs, cache_modifier=CACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def store_kernel(x_ptr, base_c, n_c, BLOCK: tl.constexpr, UNROLL: tl.constexpr, NPROG: tl.constexpr,
                 CACHE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    one = tl.full([BLOCK], 1.0, tl.float32)
    for c in range(pid, n_c, NPROG):
        off = (base_c + c).to(tl.int64) * (BLOCK * UNROLL)
        for u in tl.static_range(UNROLL):
            tl.store(x_ptr + off + u * BLOCK + offs, one, cache_modifier=CACHE)


def chunks(mib):
    return int(round(mib * MIB / 4 / CH))


class Buffers:
    def __init__(self, w_max_mib):
        self.r_c = chunks(R_MIB)
        self.probe = torch.randn(self.r_c * CH, device="cuda")
        self.fill = torch.randn(max(1, RING * chunks(w_max_mib)) * CH, device="cuda")
        self.flush_buf = torch.randn(chunks(FLUSH_MIB) * CH, device="cuda")
        self.out = torch.empty(NPROG, device="cuda")

    def load(self, x, base_c, n_c, start=0, cache=""):
        return lambda: load_kernel[(NPROG,)](x, self.out, base_c, n_c, start, BLOCK=BLOCK, UNROLL=UNROLL,
                                             NPROG=NPROG, CACHE=cache, num_warps=WARPS)

    def store(self, base_c, n_c, cache=""):
        return lambda: store_kernel[(NPROG,)](self.fill, base_c, n_c, BLOCK=BLOCK, UNROLL=UNROLL, NPROG=NPROG,
                                              CACHE=cache, num_warps=WARPS)

    def filler(self, kind, base_c, n_c, start=0):
        op, cache = KINDS[kind]
        return self.load(self.fill, base_c, n_c, start, cache) if op == "load" else self.store(base_c, n_c, cache)

    def flush(self):
        self.load(self.flush_buf, 0, self.flush_buf.numel() // CH)()
        torch.cuda.synchronize()


def sequence(buf, case, w_mib):
    """One period of launches and the number of probe and filler launches per visit."""
    w_c = chunks(w_mib)
    if case.startswith("fill-"):
        kind = case[5:]
        return [buf.filler(kind, j * w_c, w_c) for j in range(RING)], 0, 1
    p, f, kind = CASES[case]
    probe = [buf.load(buf.probe, 0, buf.r_c, start=k) for k in range(p)]
    if w_c == 0:
        return probe, p, 0
    if f == "s":
        return [g for j in range(RING) for g in probe + [buf.filler(kind, j * w_c, w_c)]], p, 1
    piece = chunks(PIECE_MIB)
    pieces = [(b, min(piece, w_c - b)) for b in range(0, w_c, piece)]
    filler = [buf.filler(kind, b, n, start=k) for b, n in pieces for k in range(f)]
    return probe + filler, p, len(filler)


def points(plan):
    pts = []
    for case, gaps in plan:
        pts += [(case, float(g - R_MIB)) for g in gaps]
    kinds = sorted({CASES[c][2] for c, _ in plan})
    pts += [(f"fill-{k}", float(w)) for k in kinds for w in FILL_W[k]]
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="full", choices=list(PLANS))
    ap.add_argument("--cases", default=None, help="comma list of cases, instead of the plan's")
    ap.add_argument("--gaps", default=None, help="comma list of gaps (MiB) for --cases")
    ap.add_argument("--warmups", default=None, help="comma list of warm-up seconds (default: 0.5; warmup plan: 0,0.5)")
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    warmups = [float(x) for x in (a.warmups or ("0,0.5" if a.plan == "warmup" else "0.5")).split(",")]
    out = os.path.join(a.out, "warmup") if a.plan == "warmup" else a.out
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"rows_{a.tag}.jsonl")
    bdf = pm.bdf_of_current_device()
    plan = PLANS[a.plan]
    if a.cases:
        gaps = [float(g) for g in a.gaps.split(",")] if a.gaps else GAPS_AB
        plan = [(c, gaps) for c in a.cases.split(",")]
    pts = [(c, w, wu) for c, w in points(plan) for wu in warmups]
    buf = Buffers(max(w for _, w, _ in pts))
    random.Random(a.tag).shuffle(pts)
    for case, w_mib, warmup in pts:
        fs, n_probe, n_fill = sequence(buf, case, w_mib)
        r = measure.measure(fs, bdf, flush=buf.flush, warmup=warmup, seconds=a.seconds)
        per_visit = n_probe + n_fill
        row = dict(tag=a.tag, bdf=bdf, case=case, w_mib=w_mib, gap_mib=(R_MIB + w_mib) if n_probe else None,
                   r_mib=float(R_MIB) if n_probe else 0.0, warmup=warmup, probe_launches=n_probe,
                   filler_launches=n_fill, dispatches_per_visit=per_visit,
                   hbm_visit=r["hbm_per_dispatch"] * per_visit,
                   hbm_visit_h1=r["hbm_per_dispatch_h1"] * per_visit,
                   hbm_visit_h2=r["hbm_per_dispatch_h2"] * per_visit, **r)
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        if r["stalls"]:
            print(f"WARNING {case} W={w_mib:.0f}: {r['stalls']} replay(s) stalled (another process attached)")
        raw = (row["hbm_visit"] - w_mib * MIB) / (R_MIB * MIB) if n_probe else row["hbm_visit"] / MIB
        print(f"{a.tag} {case:11s} W={w_mib:5.0f} warmup={warmup:.1f}: {r['us']:6.1f} us/dispatch  "
              f"{'raw miss~' if n_probe else 'MiB/launch '}{raw:.3f}", flush=True)


if __name__ == "__main__":
    main()
