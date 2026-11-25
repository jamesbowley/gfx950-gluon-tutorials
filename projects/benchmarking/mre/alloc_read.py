"""How to allocate rotating buffers: does a tensor's address change a benchmark's time, and why?

A GEMM-like read with no math (tile_read: program (pm, pn) reads a BM-row tile of A and a BN-row
tile of B over the whole K, BK columns per step, both operands K-contiguous) over rings of 8 sets,
cold (each set >= 96 MiB). Each set's A and B are carved from that set's own 2 MiB-aligned buffer
(under 2 GiB) at offsets chosen here, so the address is the only thing that changes.

Triton on AMD compiles a pointer argument to buffer loads when the tensor's storage is at most
2^31 - 1 bytes and to global loads otherwise (HIPBackend.get_tensor_specialization,
AMDGCN_USE_BUFFER_OPS=1 by default). A view of a larger buffer therefore runs different code; part
F measures that, and every other part keeps all storages under 2 GiB.

  A  allocator: alignment of torch allocations made the way bench.py makes them, address reuse after
     free and after empty_cache, a spacer allocation, and a second process.
  B  placements, per stride and kernel variant, timed per dispatch by rocprofv3 --kernel-trace:
       latin  8 rings: set i in buffer i with B at 256 x ((i + r) % 8) bytes past a 2 MiB
              boundary, so every B-to-A offset meets every buffer once (offset and buffer separable)
       sep    1 ring: A and B at random 2 MiB-aligned offsets (what 2 MiB-aligned separate
              allocations give)
       rand   2 rings: A and B at random 256-byte-aligned offsets
       dist   8 rings: B at a set distance past A (back to back, the next power of two P2 above the
              tensor size, 2 P2, P2 + 256 B, P2 + 2 MiB, 2 MiB-rounded size + 2 MiB, 1.5 P2, 3 P2),
              every distance once in every buffer
  F    big    1 ring: the placements of the first rand ring, in buffers of 2050 MiB (global loads)
  C  the same placements in a second process (does the effect follow the virtual address?)
  D  rings built five ways, 5 fresh placements each, 8 sets, graph_time (event pair):
       S1 separate torch allocations (bench.py), a random spacer held before each ring
       S2 one buffer, tensors packed back to back, start moved by a random multiple of 2 MiB
       S3 one buffer, every tensor at a random 256-byte offset in its slot
       S4 separate torch allocations, each 2 MiB larger and viewed at a random 256-byte offset
          (the reference: production code path, random placement)
       S5 as S1, right after a 4 GiB tensor was freed (the caching allocator reuses its block)
  E  kernel variants at the same placements: how much a placement shifts their comparison

    HIP_VISIBLE_DEVICES=0 python alloc_read.py --out results/mi355x/alloc_read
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
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MIB = 1 << 20
ALIGN = 2 * MIB
SETS = 8
OFF_RANGE = 64 * MIB
MAX_INT_32 = 2**31 - 1
BIG = 2050 * MIB
# stride (bytes) -> (label, K read per row in elements)
STRIDES = {
    16384: ("16 KiB, power of two (control)", 8192),
    16512: ("16 KiB + 128 B (control, K 8192 padded)", 8192),
    14336: ("K 7168", 7168),
    3072: ("K 1536", 1536),
    8448: ("K 4224", 4224),
    71680: ("K 35840", 35840),
}
# (BM, BN, BK, num_warps)
VARIANTS = [(128, 128, 64, 4), (256, 256, 64, 8), (128, 128, 128, 4)]
GROUP_M = 8
STRATEGIES = ("S1", "S2", "S3", "S4", "S5")


def vname(v):
    return f"{v[0]}x{v[1]}x{v[2]}w{v[3]}"


def rows_for(stride):
    """Rows per operand: a multiple of 256, at least 4096, A + B >= 96 MiB."""
    return max(4096, -(-(48 * MIB) // stride // 256) * 256)


def align_of(p):
    a = 1
    while p % (a * 2) == 0 and a < (1 << 30):
        a *= 2
    return a


def round_up(x, a):
    return -(-x // a) * a


# ---------------------------------------------------------------------------------------
# kernel
# ---------------------------------------------------------------------------------------
_kernel = None


def tile_read_kernel():
    global _kernel
    if _kernel is not None:
        return _kernel
    import triton
    import triton.language as tl

    @triton.jit
    def tile_read(a_ptr, b_ptr, out_ptr, stride, K, GM, GN, BM: tl.constexpr, BN: tl.constexpr,
                  BK: tl.constexpr, GROUP_M: tl.constexpr):
        pid = tl.program_id(0)
        width = GROUP_M * GN
        first_m = (pid // width) * GROUP_M
        gsz = min(GM - first_m, GROUP_M)
        pm = first_m + (pid % width) % gsz
        pn = (pid % width) // gsz
        ra = pm * BM + tl.arange(0, BM)
        rb = pn * BN + tl.arange(0, BN)
        cols = tl.arange(0, BK)
        pa = a_ptr + ra[:, None].to(tl.int64) * stride + cols[None, :]
        pb = b_ptr + rb[:, None].to(tl.int64) * stride + cols[None, :]
        acc_a = tl.zeros([BM, BK], dtype=tl.float32)
        acc_b = tl.zeros([BN, BK], dtype=tl.float32)
        for k in range(0, K, BK):
            acc_a += tl.load(pa + k).to(tl.float32)
            acc_b += tl.load(pb + k).to(tl.float32)
        tl.store(out_ptr + pid, tl.sum(acc_a) + tl.sum(acc_b))

    _kernel = tile_read
    return _kernel


def make_launch(a, b, K, variant, out):
    """a, b: (R, ld) fp16 views (row stride ld elements); reads columns [0, K) of every row."""
    bm, bn, bk, nw = variant
    R, ld = a.shape[0], a.stride(0)
    gm, gn = R // bm, R // bn
    kern = tile_read_kernel()
    grid = (gm * gn,)

    def launch():
        kern[grid](a, b, out, ld, K, gm, gn, BM=bm, BN=bn, BK=bk, GROUP_M=GROUP_M, num_warps=nw)

    return launch


# ---------------------------------------------------------------------------------------
# placements
# ---------------------------------------------------------------------------------------
def distances(tb):
    """A-to-B distances of the dist rings: (label, bytes)."""
    p2 = 1 << (tb - 1).bit_length()
    return [("back to back", tb), ("P2", p2), ("2 P2", 2 * p2), ("P2 + 256 B", p2 + 256),
            ("P2 + 2 MiB", p2 + ALIGN), ("size rounded to 2 MiB + 2 MiB", round_up(tb, ALIGN) + ALIGN),
            ("1.5 P2", p2 + p2 // 2), ("3 P2", 3 * p2)]


def slot_layout(stride):
    R = rows_for(stride)
    tb = R * stride
    b_base = round_up(tb + OFF_RANGE, ALIGN)
    slot = round_up(max(b_base + tb + OFF_RANGE, max(d for _, d in distances(tb)) + tb), ALIGN)
    return R, tb, b_base, slot


def placement_rings(stride, seed=1234):
    """20 rings of 8 placements; a placement is (ring, set, kind, a_off, b_off) with offsets in bytes
    from the start of set i's own 2 MiB-aligned buffer (slot = i). The last ring (big) repeats the
    first rand ring in 2050 MiB buffers."""
    R, tb, b_base, slot = slot_layout(stride)
    rng = random.Random(seed + stride)
    dist = distances(tb)
    rings = []
    for r in range(8):
        rings.append([dict(kind="latin", k=(i + r) % 8, slot=i, a_off=0, b_off=b_base + 256 * ((i + r) % 8))
                      for i in range(SETS)])
    rings.append([dict(kind="sep", slot=i, a_off=ALIGN * rng.randrange(OFF_RANGE // ALIGN),
                       b_off=b_base + ALIGN * rng.randrange(OFF_RANGE // ALIGN)) for i in range(SETS)])
    for _ in range(2):
        rings.append([dict(kind="rand", slot=i, a_off=256 * rng.randrange(OFF_RANGE // 256),
                           b_off=b_base + 256 * rng.randrange(OFF_RANGE // 256)) for i in range(SETS)])
    for r in range(8):
        rings.append([dict(kind="dist", d=(i + r) % 8, d_label=dist[(i + r) % 8][0], slot=i, a_off=0,
                           b_off=dist[(i + r) % 8][1]) for i in range(SETS)])
    rings.append([dict(p, kind="big") for p in rings[9]])
    for ri, ring in enumerate(rings):
        for i, p in enumerate(ring):
            p.update(ring=ri, set=i)
    return rings


class Buffer:
    """One 2 MiB-aligned byte buffer; view(off, R, ld) gives an (R, ld) fp16 tensor at byte offset off."""

    def __init__(self, nbytes):
        import torch
        self.raw = torch.zeros(nbytes + ALIGN, dtype=torch.uint8, device="cuda")
        p = self.raw.data_ptr()
        self.start = round_up(p, ALIGN) - p
        self.base = p + self.start

    def view(self, off, R, ld):
        import torch
        o = self.start + off
        return self.raw[o:o + R * ld * 2].view(torch.float16).view(R, ld)


# ---------------------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------------------
def worker_alloc(p):
    """Part A: torch allocations as bench.py makes them."""
    import torch
    res = dict(proc=p["proc"], gpu=torch.cuda.get_device_name(), strides={})
    for stride in p["strides"]:
        R, ld = rows_for(stride), stride // 2

        def ring():
            ts = []
            for _ in range(SETS):
                ts.append(torch.randn((R, ld), device="cuda", dtype=torch.float16))
                ts.append(torch.randn((R, ld), device="cuda", dtype=torch.float16))
            return ts

        t = ring()
        first = [x.data_ptr() for x in t]
        del t
        t = ring()
        again = [x.data_ptr() for x in t]
        del t
        torch.cuda.empty_cache()
        t = ring()
        after_ec = [x.data_ptr() for x in t]
        spacer = torch.empty(37 * MIB + 4096, dtype=torch.uint8, device="cuda")
        t2 = ring()
        with_spacer = [x.data_ptr() for x in t2]
        del t, t2, spacer
        torch.cuda.empty_cache()
        res["strides"][str(stride)] = dict(
            first=first, again=again, after_empty_cache=after_ec, with_spacer=with_spacer,
            min_align=min(align_of(x) for x in first + again + after_ec + with_spacer),
            ab_dist=[first[2 * i + 1] - first[2 * i] for i in range(SETS)],
            align_hist={str(a): sum(align_of(x) == a for x in first) for a in sorted({align_of(x) for x in first})})
    print("JSON" + json.dumps(res), flush=True)


def worker_place(p):
    """Parts B, C, E: every ring of every variant, launches logged in order for the trace."""
    import torch
    stride, K = p["stride"], STRIDES[p["stride"]][1]
    R, ld = rows_for(stride), stride // 2
    rings = placement_rings(stride)
    _, _, _, slot = slot_layout(stride)
    bufs = {"small": [Buffer(slot) for _ in range(SETS)], "big": [Buffer(BIG) for _ in range(SETS)]}
    out = torch.empty((R // 128) ** 2, device="cuda")
    log = []
    runs = [(v, r) for v in range(len(VARIANTS)) for r in range(len(rings))]
    random.Random(p["seed"]).shuffle(runs)
    launchers = {}
    for v, r in runs:
        fs = []
        for q in rings[r]:
            b = bufs["big" if q["kind"] == "big" else "small"][q["slot"]]
            x, y = b.view(q["a_off"], R, ld), b.view(q["b_off"], R, ld)
            assert (x.untyped_storage().size() <= MAX_INT_32) == (q["kind"] != "big")
            fs.append(make_launch(x, y, K, VARIANTS[v], out))
        launchers[(v, r)] = fs
    # compile and warm the GPU up (about 2 s of reads)
    t0 = time.time()
    while time.time() - t0 < 2.0:
        for v in range(len(VARIANTS)):
            launchers[(v, 0)][0]()
            log.append(("warm", v, 0, -1, 0))
        torch.cuda.synchronize()
    for v, r in runs:
        fs = launchers[(v, r)]
        for lap in range(p["laps"]):
            for i, f in enumerate(fs):
                f()
                log.append(("run", v, r, lap, i))
        torch.cuda.synchronize()
    print("JSON" + json.dumps(dict(log=log, bases=[b.base for b in bufs["small"]], rings=rings)), flush=True)


def worker_strat(p):
    """Part D: ring average (graph_time, event pair) for five ways of building the ring."""
    import torch
    from timing_common import graph_time
    stride, K = p["stride"], STRIDES[p["stride"]][1]
    R, ld = rows_for(stride), stride // 2
    tb = R * stride
    _, _, b_base, slot = slot_layout(stride)
    out = torch.empty((R // 128) ** 2, device="cuda")
    v = VARIANTS[0]
    rng = random.Random(p["seed"])
    jobs = [(s, rep) for rep in range(p["reps"]) for s in STRATEGIES]
    rng.shuffle(jobs)
    res = []
    for s, rep in jobs:
        keep = []
        inside = None
        if s in ("S1", "S5"):
            if s == "S5":
                big = torch.empty(4 << 30, dtype=torch.uint8, device="cuda")
                lo, hi = big.data_ptr(), big.data_ptr() + (4 << 30)
                del big
            else:
                keep.append(torch.empty(ALIGN * rng.randrange(1, 64) + 256 * rng.randrange(1, 4096),
                                        dtype=torch.uint8, device="cuda"))
            ts = [(torch.zeros((R, ld), device="cuda", dtype=torch.float16),
                   torch.zeros((R, ld), device="cuda", dtype=torch.float16)) for _ in range(SETS)]
            if s == "S5":
                inside = sum(lo <= x.data_ptr() < hi for pr in ts for x in pr)
        elif s == "S4":
            ts = []
            for _ in range(SETS):
                pair = []
                for _ in range(2):
                    raw = torch.zeros(R * ld * 2 + ALIGN, dtype=torch.uint8, device="cuda")
                    o = 256 * rng.randrange(ALIGN // 256)
                    keep.append(raw)
                    pair.append(raw[o:o + R * ld * 2].view(torch.float16).view(R, ld))
                ts.append(tuple(pair))
        elif s == "S2":
            shift = ALIGN * rng.randrange(OFF_RANGE // ALIGN)
            buf = Buffer(shift + 2 * SETS * tb)
            ts = [(buf.view(shift + 2 * i * tb, R, ld), buf.view(shift + (2 * i + 1) * tb, R, ld)) for i in range(SETS)]
            keep.append(buf)
        else:
            buf = Buffer(SETS * slot)
            ts = [(buf.view(i * slot + 256 * rng.randrange(OFF_RANGE // 256), R, ld),
                   buf.view(i * slot + b_base + 256 * rng.randrange(OFF_RANGE // 256), R, ld)) for i in range(SETS)]
            keep.append(buf)
        fs = [make_launch(a, b, K, v, out) for a, b in ts]
        torch.cuda.synchronize()
        r = graph_time.graph_time(fs, warmup_ms=300.0, min_graph_ms=4.0, seconds=0.5)
        storage = max(x.untyped_storage().size() for pr in ts for x in pr)
        res.append(dict(strategy=s, rep=rep, us=r["us"], storage=storage,
                        loads="buffer" if storage <= MAX_INT_32 else "global", inside_freed=inside,
                        ptrs=[(a.data_ptr(), b.data_ptr()) for a, b in ts]))
        del fs, ts, keep
        torch.cuda.empty_cache()
    print("JSON" + json.dumps(res), flush=True)


def worker(spec):
    p = json.loads(spec)
    return dict(alloc=worker_alloc, place=worker_place, strat=worker_strat)[p["mode"]](p)


# ---------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------
def _json_out(stdout):
    line = [l for l in stdout.splitlines() if l.startswith("JSON")]
    return json.loads(line[-1][4:])


def run_plain(p):
    pr = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p)],
                        cwd=HERE, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(f"{p['mode']} worker failed")
    return _json_out(pr.stdout)


def run_traced(p, out):
    tag = f"place_s{p['stride']}_p{p['proc']}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", out, "-o", tag, "--",
           sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p)]
    pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(tag + " failed")
    meta = _json_out(pr.stdout)
    path = glob.glob(os.path.join(out, "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
    rs = [r for r in csv.DictReader(open(path)) if "tile_read" in r["Kernel_Name"]]
    rs.sort(key=lambda r: int(r["Dispatch_Id"]))
    for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
        os.remove(f)
    log = meta["log"]
    assert len(rs) == len(log), (len(rs), len(log))
    us = np.array([(int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3 for r in rs])
    rings = meta["rings"]
    per = {}
    for (kind, v, r, lap, i), t in zip(log, us):
        if kind == "run" and lap >= p["drop"]:
            per.setdefault((v, r, i), []).append(t)
    rows = []
    for (v, r, i), ts in sorted(per.items()):
        ts = np.array(ts)
        med = float(np.median(ts))
        mad = float(np.median(np.abs(ts - med))) * 1.4826
        ci = 1.96 * 1.2533 * mad / math.sqrt(len(ts))
        q = rings[r][i]
        rows.append(dict(q, stride=p["stride"], proc=p["proc"], variant=vname(VARIANTS[v]), v=v, us=med, ci=ci,
                         n=len(ts), loads="global" if q["kind"] == "big" else "buffer"))
    return rows, meta["bases"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mi355x/alloc_read")
    ap.add_argument("--strides", default=",".join(str(s) for s in STRIDES))
    ap.add_argument("--laps", type=int, default=30)
    ap.add_argument("--drop", type=int, default=5)
    ap.add_argument("--reps", type=int, default=5, help="fresh placements per strategy (part D)")
    ap.add_argument("--tol", type=float, default=0.5, help="percent")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--analyze", action="store_true", help="only rebuild summary.md from rows.json")
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "rows.json")
    if a.analyze:
        return analyze(json.load(open(path)), out, a.tol)
    if a.quick:
        a.laps, a.reps = 15, 3
    strides = [int(s) for s in a.strides.split(",")]
    data = dict(strides=strides, laps=a.laps, drop=a.drop, reps=a.reps, alloc=[], place=[], strat=[], bases={})
    t0 = time.time()
    for proc in (1, 2):
        data["alloc"].append(run_plain(dict(mode="alloc", proc=proc, strides=strides)))
    data["gpu"] = data["alloc"][0]["gpu"]
    print(f"[{time.time() - t0:.0f} s] part A done", flush=True)
    for proc in (1, 2):
        for s in strides:
            rows, base = run_traced(dict(mode="place", stride=s, proc=proc, laps=a.laps, drop=a.drop,
                                         seed=1000 * proc + s), out)
            data["place"] += rows
            data["bases"][f"{s}_{proc}"] = base
            json.dump(data, open(path, "w"))
            print(f"[{time.time() - t0:.0f} s] placements stride {s} process {proc} done", flush=True)
    for s in strides:
        data["strat"] += [dict(r, stride=s) for r in run_plain(dict(mode="strat", stride=s, reps=a.reps,
                                                                    seed=77 + s))]
        json.dump(data, open(path, "w"))
        print(f"[{time.time() - t0:.0f} s] strategies stride {s} done", flush=True)
    analyze(data, out, a.tol)


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def pct(x):
    return f"{100 * x:.2f}%"


def is_p2(x):
    return x > 0 and x & (x - 1) == 0


def factor(rows, key, levels):
    """Mean per level, (max - min) of the means / median, Kruskal-Wallis p over the placements."""
    from scipy.stats import kruskal
    groups = [[r["us"] for r in rows if r[key] == lv] for lv in levels]
    means = np.array([np.mean(g) for g in groups])
    med = float(np.median([r["us"] for r in rows]))
    p = float(kruskal(*groups).pvalue) if len({x for g in groups for x in g}) > 1 else 1.0
    return means, float((means.max() - means.min()) / med), p


def analyze(data, out, tol_pct):
    tol = tol_pct / 100
    strides = data["strides"]
    P = data["place"]
    rules = []

    # ---- A: allocator
    A = data["alloc"]
    A1, A2 = A[0]["strides"], A[1]["strides"]
    min_al = min(A1[str(s)]["min_align"] for s in strides)
    reuse = all(A1[str(s)]["first"] == A1[str(s)]["again"] for s in strides)
    reuse_ec = all(A1[str(s)]["first"] == A1[str(s)]["after_empty_cache"] for s in strides)
    spacer_moves = all(A1[str(s)]["with_spacer"] != A1[str(s)]["after_empty_cache"] for s in strides)
    same_proc = all(A1[str(s)]["first"] == A2[str(s)]["first"] for s in strides)
    LA = ["## A. What the allocator does (torch allocations made as bench.py does)", "",
          "| stride (B) | rows | tensor MiB | smallest alignment | alignment of the 16 tensors (bytes: count) | "
          "B - A distance of the 8 sets (MiB) |", "|---|---|---|---|---|---|"]
    ab_p2 = {}
    for s in strides:
        R = rows_for(s)
        dd = A1[str(s)]["ab_dist"]
        ab_p2[s] = all(is_p2(abs(d)) for d in dd)
        LA.append(f"| {s} | {R} | {R * s / MIB:.1f} | {A1[str(s)]['min_align']} | "
                  + ", ".join(f"{k}: {v}" for k, v in A1[str(s)]["align_hist"].items()) + " | "
                  + ", ".join(f"{d / MIB:g}" for d in dd) + " |")
    LA += ["", f"- Free, then allocate the same ring again: same addresses: **{'yes' if reuse else 'no'}**.",
           f"- After `torch.cuda.empty_cache()`: same addresses: **{'yes' if reuse_ec else 'no'}**.",
           f"- A 37 MiB spacer held first moves the ring: **{'yes' if spacer_moves else 'no'}**.",
           f"- A second process gets the same addresses: **{'yes' if same_proc else 'no'}**.",
           "- Each tensor is its own storage of its own size (largest here "
           f"{max(rows_for(s) * s for s in strides) / MIB:.0f} MiB), so Triton compiles buffer loads for all of them.",
           ""]

    # ---- B/C: placements, variant 0
    from scipy.stats import mannwhitneyu
    LB = ["## B, C. Does the address change the time, and why? (variant " + vname(VARIANTS[0]) + ")", "",
          "Per-dispatch kernel-trace time, median over the laps of each placement, process 1. A factor is the range "
          "of its level means over the median, with the Kruskal-Wallis p-value over the placements (the "
          "2-MiB-aligned row: aligned mean minus random mean, Mann-Whitney p). Offset: B at 256 B x k past a "
          "2 MiB boundary (latin square, 8 levels); buffer: which of the 8 per-set allocations (latin square); "
          "distance: B a set distance past A (8 levels, table below). A factor counts if its effect > tolerance "
          "and p < 0.001. Process 2 r: correlation of the 16 offset and distance level means between the two "
          "processes. CI: median 95% half-width of one placement's median. Every tensor here is a view of a "
          "storage under 2 GiB (buffer loads).", "",
          "| stride | label | median us | CI | offset | buffer | distance | 2 MiB aligned - random | address matters | "
          "process 2 r |", "|---|---|---|---|---|---|---|---|---|---|"]
    matters, reproducible, sig, sets_needed, dist_tab, facs = {}, {}, {}, {}, {}, {}
    for s in strides:
        rows = [r for r in P if r["stride"] == s and r["v"] == 0 and r["proc"] == 1 and r["kind"] != "big"]
        rows2 = [r for r in P if r["stride"] == s and r["v"] == 0 and r["proc"] == 2 and r["kind"] != "big"]
        med = float(np.median([r["us"] for r in rows]))
        ci = float(np.median([r["ci"] for r in rows])) / med
        f = {}
        for name, kind, key in (("offset", "latin", "k"), ("slot", "latin", "slot"), ("distance", "dist", "d")):
            f[name] = factor([r for r in rows if r["kind"] == kind], key, range(8))
        sep = [r["us"] for r in rows if r["kind"] == "sep"]
        rnd = [r["us"] for r in rows if r["kind"] == "rand"]
        f["aligned"] = (None, (np.mean(sep) - np.mean(rnd)) / med, float(mannwhitneyu(sep, rnd).pvalue))
        sig[s] = {k: v for k, v in f.items() if abs(v[1]) > tol and v[2] < 1e-3}
        facs[s] = f
        matters[s] = bool(sig[s])
        lv1 = np.concatenate([f["offset"][0], f["distance"][0]])
        lv2 = np.concatenate([factor([r for r in rows2 if r["kind"] == "latin"], "k", range(8))[0],
                              factor([r for r in rows2 if r["kind"] == "dist"], "d", range(8))[0]])
        r_rep = float(np.corrcoef(lv1, lv2)[0, 1])
        reproducible[s] = r_rep >= 0.8
        tb = rows_for(s) * s
        rmean = np.mean(rnd)
        dist_tab[s] = [(lab, d, f["distance"][0][i] / rmean - 1) for i, (lab, d) in enumerate(distances(tb))]
        rng = np.random.default_rng(0)
        curves = {}
        for pool, us in (("aligned", [r["us"] for r in rows if r["a_off"] % ALIGN == 0 and r["b_off"] % ALIGN == 0]),
                         ("random", rnd)):
            us = np.array(us)
            mu = us.mean()
            curves[pool] = (len(us), {n: float(np.percentile(np.abs(np.array(
                [rng.choice(us, n, replace=False).mean() for _ in range(4000)]) - mu) / mu, 95)) for n in (1, 2, 4, 8)})
        need = next((n for n in (1, 2, 4, 8) if curves["aligned"][1][n] < tol), None)
        sets_needed[s] = (need, curves)
        cell = lambda v: f"{pct(v[1])} (p {v[2]:.0e})" + (" **" if abs(v[1]) > tol and v[2] < 1e-3 else "")
        LB.append(f"| {s} | {STRIDES[s][0]} | {med:.1f} | {pct(ci)} | {cell(f['offset'])} | {cell(f['slot'])} | "
                  f"{cell(f['distance'])} | {cell(f['aligned'])} | **{'yes' if matters[s] else 'no'}** | {r_rep:.2f} |")
    LB += ["", "(** marks a factor that counts.)", "",
           "Time at each A-to-B distance relative to the mean of the random placements (P2: the next power of two "
           "at or above the tensor size):", ""]
    LB.append("| stride | " + " | ".join(lab for lab, _ in distances(rows_for(strides[0]) * strides[0])) + " |")
    LB.append("|---|" + "---|" * 8)
    for s in strides:
        LB.append(f"| {s} | " + " | ".join(f"{d / MIB:g} MiB{' (2^n)' if is_p2(d) else ''}: {100 * x:+.2f}%"
                                           for _, d, x in dist_tab[s]) + " |")
    LB += ["", "Ring average error against the number of sets: 95th percentile of |mean of N placements drawn from "
           "the pool - pool mean| / pool mean. Aligned pool: every placement with A and B on 2 MiB boundaries (what "
           "separate torch allocations give); random pool: the 16 random 256-byte placements (views at arbitrary "
           "offsets).", "", "| stride | pool (placements) | N = 1 | N = 2 | N = 4 | N = 8 |", "|---|---|---|---|---|---|"]
    for s in strides:
        for pool, (n_pl, c) in sets_needed[s][1].items():
            LB.append(f"| {s} | {pool} ({n_pl}) | " + " | ".join(pct(c[n]) for n in (1, 2, 4, 8)) + " |")
    LB.append("")

    # ---- F: storage over 2 GiB (global loads) against under (buffer loads), same placements
    LF = ["## F. Same addresses, storage over 2 GiB: Triton switches buffer loads to global loads", "",
          "The 8 placements of the first random ring, each set once in its own buffer under 2 GiB and once in a "
          "2050 MiB buffer at the same offsets (same address bits below 2 MiB). Ratio: global-load time / "
          "buffer-load time per placement; median and range over the 8, both processes.", "",
          "| stride | variant | process 1 median ratio (min to max) | process 2 median ratio |", "|---|---|---|---|"]
    codegen = {}
    for s in strides:
        for v in range(len(VARIANTS)):
            meds = []
            for proc in (1, 2):
                sm = {r["set"]: r["us"] for r in P if r["stride"] == s and r["v"] == v and r["proc"] == proc
                      and r["kind"] == "rand" and r["ring"] == 9}
                bg = {r["set"]: r["us"] for r in P if r["stride"] == s and r["v"] == v and r["proc"] == proc
                      and r["kind"] == "big"}
                meds.append(np.array([bg[i] / sm[i] for i in range(SETS)]))
            codegen[(s, v)] = float(np.median(np.concatenate(meds)))
            LF.append(f"| {s} | {vname(VARIANTS[v])} | {np.median(meds[0]):.3f} ({meds[0].min():.3f} to "
                      f"{meds[0].max():.3f}) | {np.median(meds[1]):.3f} |")
    LF.append("")

    # ---- D: strategies
    S = data["strat"]
    SK = ("S5", "S2", "S3", "S4")
    LD = [f"## D. Building the ring: {data['reps']} fresh placements per strategy, 8 sets, graph_time (event pair)", "",
          "S1 (the reference): separate torch allocations, as bench.py and a framework make standalone tensors; "
          "S5: S1 right after a 4 GiB tensor was freed; S2: one buffer, packed back to back; S3: one buffer, "
          "random 256-byte offsets; S4: separate allocations, each 2 MiB larger and viewed at a random 256-byte "
          "offset (tensors that are views at arbitrary offsets). Loads: what Triton compiles for the largest "
          "storage in the ring. Spread: (max - min) / mean over the fresh placements. Bias: strategy mean - S1 "
          "mean, with the 95% interval of the difference.", "",
          "| stride | S1 us | S1 spread | " + " | ".join(f"{k} us | {k} loads | {k} spread | {k} bias" for k in SK) + " |",
          "|---|---|---|" + "---|" * (4 * len(SK))]
    strat_bias, strat_spread, strat_loads, s5_inside = {}, {}, {}, []
    for s in strides:
        rs = {k: [r for r in S if r["stride"] == s and r["strategy"] == k] for k in ("S1",) + SK}
        g = {k: np.array([r["us"] for r in v]) for k, v in rs.items()}
        s5_inside += [r["inside_freed"] for r in rs["S5"]]
        m1 = g["S1"].mean()
        cells = []
        for k in ("S1",) + SK:
            sp = (g[k].max() - g[k].min()) / g[k].mean()
            strat_spread[(s, k)] = sp
            strat_loads[(s, k)] = "/".join(sorted({r["loads"] for r in rs[k]}))
            if k == "S1":
                cells.append(f"{g[k].mean():.1f} | {pct(sp)}")
                continue
            d = g[k].mean() - m1
            se = math.sqrt(g[k].var(ddof=1) / len(g[k]) + g["S1"].var(ddof=1) / len(g["S1"]))
            strat_bias[(s, k)] = (d / m1, 2.0 * se / m1)
            cells.append(f"{g[k].mean():.1f} | {strat_loads[(s, k)]} | {pct(sp)} | {pct(d / m1)} +/- {pct(2.0 * se / m1)}")
        LD.append(f"| {s} | " + " | ".join(cells) + " |")
    LD += ["", f"S5: {min(s5_inside)} to {max(s5_inside)} of the 16 tensors were placed inside the freed 4 GiB block.", ""]

    # ---- E: variants
    LE = ["## E. Comparing kernel variants at the same placements (process 1)", "",
          "Ratio of two variants' times at the same placement. One placement: 95th percentile over all 152 "
          "placements of |ratio / median ratio - 1|, how far one fixed allocation can move the comparison. "
          "8-set ring: the same for the ratio of ring totals over 8 placements drawn from the 2 MiB-aligned pool, "
          "what a ring of 8 separate allocations leaves. Flips: placements where the faster variant is not the "
          "one faster on the median.", "",
          "| stride | pair | median ratio | one placement | 8-set ring | flips |", "|---|---|---|---|---|---|"]
    shift_one, shift_ring = {}, {}
    for s in strides:
        t, aligned = {}, set()
        for r in P:
            if r["stride"] == s and r["proc"] == 1 and r["kind"] != "big":
                t.setdefault(r["v"], {})[(r["ring"], r["set"])] = r["us"]
                if r["a_off"] % ALIGN == 0 and r["b_off"] % ALIGN == 0:
                    aligned.add((r["ring"], r["set"]))
        keys = sorted(t[0])
        rk = sorted(aligned)
        rng = np.random.default_rng(1)
        one, ring = [], []
        for i in range(len(VARIANTS)):
            for j in range(i + 1, len(VARIANTS)):
                ratio = np.array([t[j][k] / t[i][k] for k in keys])
                mr = float(np.median(ratio))
                s1 = float(np.percentile(np.abs(ratio / mr - 1), 95))
                tj, ti = np.array([t[j][k] for k in rk]), np.array([t[i][k] for k in rk])
                full = tj.sum() / ti.sum()
                rr = []
                for _ in range(4000):
                    idx = rng.choice(len(rk), SETS, replace=False)
                    rr.append(tj[idx].sum() / ti[idx].sum() / full - 1)
                s8 = float(np.percentile(np.abs(rr), 95))
                flips = int(np.sum((ratio > 1) != (mr > 1)))
                one.append(s1)
                ring.append(s8)
                LE.append(f"| {s} | {vname(VARIANTS[j])} / {vname(VARIANTS[i])} | {mr:.3f} | {pct(s1)} | {pct(s8)} | "
                          f"{flips} of {len(keys)} |")
        shift_one[s], shift_ring[s] = max(one), max(ring)
    LE.append("")

    # ---- rules
    addr = [s for s in strides if matters[s]]
    names = dict(offset="B's offset from a 2 MiB boundary", slot="which allocation",
                 distance="the A-to-B distance", aligned="2 MiB-aligned against random offsets")
    cg = {s: [codegen[(s, v)] - 1 for v in range(len(VARIANTS))] for s in strides}
    cg_bad = [s for s in strides if max(abs(x) for x in cg[s]) > tol]
    rules.append(("Can a view of a large buffer change the result?",
                  ("Yes. A tensor whose storage is over 2 GiB makes Triton compile global loads instead of buffer "
                   "loads, at the same addresses: " + "; ".join(
                       f"{s}: " + ", ".join(f"{100 * x:+.1f}%" for x in cg[s]) for s in cg_bad)
                   + f" (variants {', '.join(vname(v) for v in VARIANTS)}). Never carve benchmark tensors from a "
                   "buffer over 2 GiB; give every tensor a storage of the size production gives it.")
                  if cg_bad else
                  f"Storage over 2 GiB switches Triton to global loads, but it moves the time by at most "
                  f"{pct(max(abs(x) for s in strides for x in cg[s]))} here.", "F"))
    rules.append(("What does the allocator do?",
                  f"Each tensor starts on a {min_al // MIB} MiB boundary or coarser. Freeing and reallocating "
                  f"{'returns the same addresses' if reuse else 'moves them'}; after empty_cache "
                  f"{'the same' if reuse_ec else 'different'} addresses; a second process gets "
                  f"{'the same' if same_proc else 'different'} addresses. Consecutive tensors are a power of two "
                  "apart at strides " + (", ".join(str(s) for s in strides if ab_p2[s]) or "none") + ".", "A"))
    rules.append(("Does the address change the time?",
                  ("Yes at " + "; ".join(f"{s} ({STRIDES[s][0]}): " + ", ".join(
                      f"{names[k]} {pct(abs(v[1]))}" for k, v in sig[s].items()) for s in addr)
                   + ". No at " + (", ".join(str(s) for s in strides if s not in addr) or "none") + ".")
                  if addr else f"No: no factor moves the time by more than {tol_pct}% at any stride.", "B"))
    why = []
    for s in addr:
        parts = []
        for k in sig[s]:
            means = facs[s][k][0]
            if k == "offset":
                parts.append(f"B {256 * int(means.argmax())} B past a 2 MiB boundary is slowest, "
                             f"{256 * int(means.argmin())} B fastest")
            elif k == "slot":
                parts.append("the 8 allocations differ at identical offsets (which memory, not which offset)")
            elif k == "distance":
                lab, d, x = max(dist_tab[s], key=lambda e: e[2])
                parts.append(f"B {d / MIB:g} MiB past A ({lab}) is slowest")
            else:
                parts.append(f"2 MiB-aligned starts are {pct(abs(facs[s][k][1]))} "
                             f"{'faster' if facs[s][k][1] < 0 else 'slower'} than random 256-byte starts")
        why.append(f"{s}: " + "; ".join(parts))
    if addr:
        rules.append(("Which part of the address?", ". ".join(why) + ".", "B"))
        rep = [s for s in addr if reproducible[s]]
        rules.append(("Does it follow the virtual address?",
                      ("Yes: the same offsets give the same pattern in a second process (r >= 0.8) at "
                       + ", ".join(map(str, rep)) + ". So the allocation layout decides it.") if rep else
                      "No: the pattern changes between processes; only averaging over placements helps.", "C"))
    real = [s for s in strides if "control" not in STRIDES[s][0]] or strides
    ctrl = [s for s in strides if s not in real]
    bad = lambda k, ss: [s for s in ss if abs(strat_bias[(s, k)][0]) > max(tol, strat_bias[(s, k)][1])]
    desc = lambda k, ss: ", ".join(f"{pct(strat_bias[(s, k)][0])} at {s} ({strat_loads[(s, k)]} loads)" for s in ss)
    big = lambda k, ss: pct(max(abs(strat_bias[(s, k)][0]) for s in ss))
    cnote = lambda k: (f" (controls: {desc(k, ctrl)})" if bad(k, ctrl) else "") if ctrl else ""
    s1r, s1c = max(strat_spread[(s, "S1")] for s in real), [strat_spread[(s, "S1")] for s in ctrl]
    rules.append(("How should the ring be allocated?",
                  "As production allocates the tensors: one torch allocation per tensor and set, of the production "
                  f"shape (S1, what bench.py does). At the real strides fresh S1 rings agree within {pct(s1r)}"
                  f"{' (inside tolerance): one allocation is enough' if s1r < tol else ''}"
                  + (f" (controls: up to {pct(max(s1c))})" if s1c else "")
                  + "; every other layout below is measured against S1.", "D"))
    s5 = bad("S5", real)
    rules.append(("Reusing memory the caching allocator kept (no empty_cache)?",
                  (f"OK at the real strides: rings carved from a freed 4 GiB block (S5) match S1 within {tol_pct}% "
                   f"(largest {big('S5', real)})" if not s5 else "Changes the result: " + desc("S5", s5))
                  + cnote("S5") + ".", "D"))
    s2, s3 = bad("S2", real), bad("S3", real)
    rules.append(("Carving the ring from one buffer?",
                  (("Do not: " + "; ".join(x for x in (("packed back to back (S2) " + desc("S2", s2)) if s2 else "",
                                                       ("at random offsets (S3) " + desc("S3", s3)) if s3 else "") if x))
                   if s2 or s3 else f"Within {tol_pct}% of S1 at the real strides (S2 {big('S2', real)}, S3 "
                   f"{big('S3', real)})")
                  + (f" (controls: S2 {desc('S2', bad('S2', ctrl)) or 'OK'}; S3 {desc('S3', bad('S3', ctrl)) or 'OK'})"
                     if ctrl else "")
                  + ". A buffer over 2 GiB also changes the compiled code (first rule): do not carve.", "D, F"))
    s4 = bad("S4", real)
    rules.append(("Random offsets (views at arbitrary offsets, S4)?",
                  ("Changes the result at " + desc("S4", s4) if s4 else
                   f"Within {tol_pct}% of S1 at the real strides (largest {big('S4', real)})") + cnote("S4")
                  + ". Add offsets only to model production tensors that are views at arbitrary offsets (slices of "
                  "fused weights, pools).", "B, D"))
    n_real = max((sets_needed[s][0] or 16) for s in real)
    n_ctrl = {s: sets_needed[s][0] for s in ctrl}
    rules.append(("Sets per ring",
                  (f"For placement, {n_real} set(s) of separate allocations keep the ring average within {tol_pct}% "
                   "of the placement mean at the real strides (95th percentile, 2 MiB-aligned pool)"
                   if n_real <= 8 else "8 sets are not enough at some real strides (see B)")
                  + (" (controls: " + ", ".join(f"{s}: {n if n else '> 8'}" for s, n in n_ctrl.items()) + ")" if ctrl else "")
                  + ". So the cache rule ceil(256 MiB / D) + 2 sets decides the count.", "B"))
    t1, t8 = max(shift_one[s] for s in real), max(shift_ring[s] for s in real)
    c8 = max((shift_ring[s] for s in ctrl), default=0.0)
    cg_var = max(max(cg[s]) - min(cg[s]) for s in strides)
    rules.append(("Tuning",
                  f"At the real strides one fixed allocation moves the comparison between two configurations by at "
                  f"most {pct(t1)}, and a ring of 8 separate allocations by at most {pct(t8)}"
                  + (f" (controls: {pct(c8)})" if ctrl else "")
                  + f": time every configuration on the same ring and treat differences below "
                  f"{pct(max(t8, tol / 2))} as ties. Storage over 2 GiB moves the variants by different amounts "
                  f"(up to {pct(cg_var)} apart, F), so a ring carved from a big buffer can reorder configurations.",
                  "E, F"))
    LR = ["# Allocation placement experiment (memory reads, tile_read)", "",
          f"GPU: {data.get('gpu', '?')}. Strides: " + ", ".join(f"{s} B ({STRIDES[s][0]})" for s in strides)
          + f". Tolerance {tol_pct}%. Laps {data['laps']} (first {data['drop']} dropped), {data['reps']} fresh "
          "placements per strategy.", "",
          "Scope: a read-only kernel is more load-bound than any GEMM. \"No\" carries over to GEMMs; \"yes\" needs "
          "the GEMM rerun with the same harness.", "", "## Rules", "", "| question | answer | evidence |", "|---|---|---|"]
    for q, ans, ev in rules:
        LR.append(f"| {q} | {ans} | {ev} |")
    LR.append("")
    text = "\n".join(LR + LA + LB + LF + LD + LE)
    open(os.path.join(out, "summary.md"), "w").write(text + "\n")
    print(text)
    plot(data, out)


def plot(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    strides = data["strides"]
    P = data["place"]
    fig, axs = plt.subplots(2, math.ceil(len(strides) / 2), figsize=(5 * math.ceil(len(strides) / 2), 8))
    for ax, s in zip(axs.flat, strides):
        for proc, mk in ((1, "o"), (2, "x")):
            rows = sorted([r for r in P if r["stride"] == s and r["v"] == 0 and r["proc"] == proc],
                          key=lambda r: (r["ring"], r["set"]))
            us = np.array([r["us"] for r in rows])
            med = np.median([r["us"] for r in P if r["stride"] == s and r["v"] == 0 and r["proc"] == 1])
            ax.errorbar(np.arange(len(rows)), us / med, yerr=np.array([r["ci"] for r in rows]) / med, fmt=mk,
                        ms=3, lw=0.6, label=f"process {proc}")
        ax.axvspan(63.5, 71.5, color="0.9")
        ax.axvspan(87.5, 151.5, color="0.95")
        ax.axvspan(151.5, 159.5, color="0.8")
        ax.set_title(f"{s} B ({STRIDES[s][0]})", fontsize=9)
        ax.set_xlabel("placement: 0-63 offset latin, 64-71 2 MiB aligned, 72-87 random, 88-151 distance latin, "
                      "152-159 storage > 2 GiB", fontsize=7)
        ax.set_ylabel("time / median")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "placements.png"), dpi=120)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for s in strides:
        rows = [r for r in P if r["stride"] == s and r["v"] == 0 and r["proc"] == 1]
        rmean = np.mean([r["us"] for r in rows if r["kind"] == "rand"])
        dm = [np.mean([r["us"] for r in rows if r["kind"] == "dist" and r["d"] == i]) / rmean - 1 for i in range(8)]
        axs[0].plot(range(8), 100 * np.array(dm), "o-", ms=4, label=f"{s} B")
        rand_us = np.array([r["us"] for r in rows if r["kind"] == "rand"])
        rng = np.random.default_rng(0)
        ns = [1, 2, 4, 8]
        axs[1].plot(ns, [100 * np.percentile(np.abs(np.array([rng.choice(rand_us, n, replace=False).mean()
                                                              for _ in range(2000)]) / rand_us.mean() - 1), 95)
                         for n in ns], "o-", ms=4, label=f"{s} B")
    axs[0].set_xticks(range(8), [lab for lab, _ in distances(1 << 26)], rotation=30, ha="right", fontsize=7)
    axs[0].set_ylabel("time against random placement (%)")
    axs[0].set_title("A-to-B distance (P2: next power of two above the tensor size)", fontsize=9)
    axs[0].axhline(0, color="0.5", lw=0.6)
    axs[1].set_xlabel("sets in the ring (random offsets)")
    axs[1].set_ylabel("95th percentile error of the ring average (%)")
    axs[1].set_xticks(ns)
    axs[1].set_title("Ring average against the number of sets", fontsize=9)
    for ax in axs:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "distance_sets.png"), dpi=120)


if __name__ == "__main__":
    main()
