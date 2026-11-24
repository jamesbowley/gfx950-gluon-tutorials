"""Rotating-buffer sweep on streaming kernels over a ring buffer.

Each dispatch touches D bytes. The rotating buffer is one slab of S = r * D bytes used as a ring:
dispatch i starts at (i * D) mod S and wraps around, so for any r (fractional included) the
dispatches walk the slab cyclically with footprint S. The slab is cut into chunks of
UNROLL * BLOCK fp32; each program takes chunks pid, pid + NPROG, ...

Orders:
  fwd  every dispatch walks its window first chunk to last (the order repeats exactly)
  alt  the window is walked in reverse on odd laps of the ring (lap = floor(i * D / S)), so the
       lines a dispatch touches last are the first its next visit touches: the worst case

Kinds:
  read   loads only (D = bytes read)
  copy   y = x over two rings of S/2 each (D = bytes read + bytes written)
  write  stores a constant (D = bytes written)

    HIP_VISIBLE_DEVICES=4 python rot_read.py --kind read --d-mib 100 --out results/rotating/read
    python rot_read.py --check   # correctness of the ring indexing (wrap, reverse)
"""

import argparse
import json
import math
import os
import random
import tempfile
import time

import torch
import triton
import triton.language as tl

from timing_common import pm_sampler as pm
from timing_common import rotating

BLOCK, UNROLL, PPC, WARPS = (int(v) for v in os.environ.get("ROT_SHAPE", "1024,4,8,4").split(","))
NPROG = 256 * PPC
CH = BLOCK * UNROLL  # fp32 per chunk (16 KiB)
KIND_ID = dict(read=0, copy=1, write=2)
LOAD_HINTS = ["", ".cg", ".cv"]          # distinct gfx950 load hints (.ca = "", .cs = .cg)
STORE_HINTS = ["", ".cs", ".wt"]         # distinct gfx950 store hints (.wb = .cg = "")
R_DEFAULT = "1,1.25,1.5,1.75,2,2.25,2.5,2.75,3,3.25,3.5,3.75,4,4.5,5,5.5,6,8"
R_LARGE = "1,1.25,1.5,1.75,2,2.5,3"


@triton.jit
def ring_kernel(x_ptr, y_ptr, out_ptr, base_c, n_c, ring_c, rev, BLOCK: tl.constexpr,
                UNROLL: tl.constexpr, NPROG: tl.constexpr, KIND: tl.constexpr,
                LCACHE: tl.constexpr, SCACHE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    one = tl.full([BLOCK], 1.0, tl.float32)
    for c in range(pid, n_c, NPROG):
        cc = c + rev * (n_c - 1 - 2 * c)
        g = base_c + cc
        g = tl.where(g >= ring_c, g - ring_c, g)
        off = g.to(tl.int64) * (BLOCK * UNROLL)
        for u in tl.static_range(UNROLL):
            p = off + u * BLOCK + offs
            if KIND == 0:
                acc += tl.load(x_ptr + p, cache_modifier=LCACHE)
            elif KIND == 1:
                tl.store(y_ptr + p, tl.load(x_ptr + p, cache_modifier=LCACHE), cache_modifier=SCACHE)
            else:
                tl.store(y_ptr + p, one, cache_modifier=SCACHE)
    if KIND == 0:
        tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def schedule(d_c, s_c, order):
    """(base chunk, reverse) of each dispatch of one period of the ring."""
    m = 2 * s_c if order == "alt" else s_c
    period = m // math.gcd(m, d_c)
    return [((i * d_c) % s_c, (i * d_c // s_c) % 2 if order == "alt" else 0) for i in range(period)]


class Ring:
    """Slabs sized for the largest ring of one D; rings of smaller r use a prefix."""

    def __init__(self, kind, d_bytes, r_max):
        self.kind = kind
        per_ring = d_bytes // 2 if kind == "copy" else d_bytes
        self.d_c = max(4, per_ring // 4 // CH // 4 * 4)  # multiple of 4 chunks: quarter steps of r are exact
        self.d_bytes = self.d_c * CH * 4 * (2 if kind == "copy" else 1)
        n = int(math.ceil(r_max * self.d_c)) * CH
        self.x = torch.randn(n, device="cuda") if kind != "write" else torch.empty(1, device="cuda")
        self.y = torch.empty(n, device="cuda") if kind != "read" else torch.empty(1, device="cuda")
        self.out = torch.empty(NPROG, device="cuda")

    def launchers(self, r, order, lcache="", scache=""):
        s_c = int(round(r * self.d_c))
        fs = []
        for base, rev in schedule(self.d_c, s_c, order):
            fs.append(lambda base=base, rev=rev: ring_kernel[(NPROG,)](
                self.x, self.y, self.out, base, self.d_c, s_c, rev, BLOCK=BLOCK, UNROLL=UNROLL,
                NPROG=NPROG, KIND=KIND_ID[self.kind], LCACHE=lcache, SCACHE=scache, num_warps=WARPS))
        return fs, s_c


def check():
    ring = Ring("read", 64 * CH * 4, 2.5)
    for r in (1, 1.25, 2.5):
        for order in ("fwd", "alt"):
            fs, s_c = ring.launchers(r, order, ".cg")
            sched = schedule(ring.d_c, s_c, order)
            xc = ring.x[:s_c * CH].view(s_c, CH).double()
            for f, (base, rev) in zip(fs, sched):
                f()
                torch.cuda.synchronize()
                idx = [(base + j) % s_c for j in range(ring.d_c)]
                ref = xc[idx].sum().item()
                assert abs(ring.out.double().sum().item() - ref) < 1e-2 * len(idx) ** 0.5, (r, order, base)
    cp = Ring("copy", 2 * 64 * CH * 4, 1.5)
    fs, s_c = cp.launchers(1.5, "alt", ".cg", ".cs")
    cp.y.zero_()
    for f in fs:
        f()
    torch.cuda.synchronize()
    assert torch.equal(cp.y[:s_c * CH], cp.x[:s_c * CH])
    print("ring indexing ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="read", choices=list(KIND_ID))
    ap.add_argument("--d-mib", type=float, default=100)
    ap.add_argument("--r", default=None)
    ap.add_argument("--lhints", default=None, help="comma list; 'none' for the default hint")
    ap.add_argument("--shints", default=None)
    ap.add_argument("--orders", default="fwd,alt")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=float, default=0.5)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--out", default="results/rotating/read")
    ap.add_argument("--tag", default="")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        os.environ["ROT_NOTRACE"] = "1"
        return check()
    unpack = lambda s, dflt: dflt if s is None else ["" if h in ("none", "") else h for h in s.split(",")]
    lhints = unpack(a.lhints, LOAD_HINTS if a.kind != "write" else [""])
    shints = unpack(a.shints, STORE_HINTS if a.kind != "read" else [""])
    rs = [float(v) for v in (a.r or (R_LARGE if a.d_mib >= 512 else R_DEFAULT)).split(",")]
    if a.r is None and a.d_mib < 64:
        rs += [9, 10, 12, 16, 18]
    os.makedirs(a.out, exist_ok=True)
    rows_path = os.path.join(a.out, f"rows_{a.kind}_d{a.d_mib:g}{a.tag}.jsonl")
    if rotating.launch_traced(rows_path, os.path.join(a.out, "traces"), f"{a.kind}_d{a.d_mib:g}{a.tag}"):
        return
    bdf = pm.bdf_of_current_device()
    ring = Ring(a.kind, int(a.d_mib * 2**20), max(rs))
    tmp = tempfile.mkdtemp(prefix="rot_")
    points = [(lh, sh, o, r) for lh in lhints for sh in shints for o in a.orders.split(",") for r in rs]
    for rep in range(a.repeats):
        random.Random(rep).shuffle(points)
        for lh, sh, order, r in points:
            fs, s_c = ring.launchers(r, order, lh, sh)
            npz = os.path.join(tmp, "pm.npz")
            m = rotating.measure(fs, ring.d_bytes, npz, bdf, a.warmup, a.seconds)
            os.remove(npz)
            row = dict(kind=a.kind, d_mib=ring.d_bytes / 2**20, r=s_c / ring.d_c, order=order,
                       lhint=lh or "default", shint=sh or "default", rep=rep,
                       block=BLOCK, unroll=UNROLL, ppc=PPC, warps=WARPS,
                       footprint_mib=s_c / ring.d_c * ring.d_bytes / 2**20, bdf=bdf, **m)
            rotating.emit(row, rows_path)
            print(f"{a.kind} D={row['d_mib']:.0f} r={row['r']:.2f} {order} {row['lhint']}/{row['shint']} "
                  f"rep{rep}: {m['us']:.2f} us  hbm/D={m.get('hbm_over_d', float('nan')):.3f}  "
                  f"{m.get('socket_w', 0):.0f} W", flush=True)


if __name__ == "__main__":
    main()
