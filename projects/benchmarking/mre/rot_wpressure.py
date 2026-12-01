"""Do written bytes push read data out of the Infinity Cache as well as read bytes do?

Each dispatch reads one probe set of R MiB (N sets, used in turn, forward order) and streams W MiB
of pressure traffic that is never reused within the cache's lifetime (a ring of M * W MiB,
M = 32 dispatches): either loads (`read`) or stores (`write`, `write_cs` with .cs stores).
A probe line's reuse distance is N * R of probe data plus N * W of pressure, so with read pressure
the probe goes cold once N * (R + W) reaches the cache's capacity. If a written byte occupies only
a fraction f of a byte of cache, write pressure needs W / f for the same effect.

Pressure lines are never re-touched, so in steady state each pressure byte costs one HBM byte
(checked with R = 0). The probe's miss fraction is (HBM bytes per dispatch - W) / R.

--reuse 2 reads the probe set twice per dispatch (the second pass one chunk over, so each line is
re-read by a program on another XCD and misses L2). The data between two visits to a set is the
same as with one pass, so under LRU the curve would not move; a policy that protects lines that
have been hit keeps the twice-read probe longer.

    HIP_VISIBLE_DEVICES=4 python rot_wpressure.py --out results/mi355x/wpressure
"""

import argparse
import json
import math
import os
import random
import tempfile

import torch
import triton
import triton.language as tl

from timing_common import pm_sampler as pm
from timing_common import rotating

BLOCK, UNROLL, PPC, WARPS = 1024, 4, 8, 4
NPROG = 256 * PPC
CH = BLOCK * UNROLL  # fp32 per chunk (16 KiB)
M = 32
PKIND = dict(read=0, write=1, write_cs=1)
SHINT = dict(read="", write="", write_cs=".cs")


@triton.jit
def probe_kernel(x_ptr, p_ptr, out_ptr, xbase_c, n_x, pbase_c, n_p, n_max, BLOCK: tl.constexpr,
                 UNROLL: tl.constexpr, NPROG: tl.constexpr, PK: tl.constexpr, SCACHE: tl.constexpr,
                 REUSE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    one = tl.full([BLOCK], 1.0, tl.float32)
    for c in range(pid, n_max, NPROG):
        if c < REUSE * n_x:
            cc = c % n_x + c // n_x  # later passes shift by a chunk: another program, on another XCD
            cc = tl.where(cc >= n_x, cc - n_x, cc)
            off = (xbase_c + cc).to(tl.int64) * (BLOCK * UNROLL)
            for u in tl.static_range(UNROLL):
                acc += tl.load(x_ptr + off + u * BLOCK + offs)
        if c < n_p:
            off = (pbase_c + c).to(tl.int64) * (BLOCK * UNROLL)
            for u in tl.static_range(UNROLL):
                if PK == 0:
                    acc += tl.load(p_ptr + off + u * BLOCK + offs)
                else:
                    tl.store(p_ptr + off + u * BLOCK + offs, one, cache_modifier=SCACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def chunks(mib):
    return int(round(mib * 2**20 / 4 / CH))


def launchers(x, p, out, n_sets, r_c, w_c, kind, reuse=1):
    period = n_sets * M // math.gcd(n_sets, M)
    n_max = max(reuse * r_c, w_c)
    fs = []
    for j in range(period):
        fs.append(lambda j=j: probe_kernel[(NPROG,)](
            x, p, out, (j % n_sets) * r_c, r_c, (j % M) * w_c, w_c, n_max, BLOCK=BLOCK, UNROLL=UNROLL,
            NPROG=NPROG, PK=PKIND[kind], SCACHE=SHINT[kind], REUSE=reuse, num_warps=WARPS))
    return fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-mib", type=float, default=64)
    ap.add_argument("--sets", default="2")
    ap.add_argument("--w", default="0,16,32,40,48,56,64,72,80,96,112,128,160,192,256")
    ap.add_argument("--kinds", default="read,write,write_cs")
    ap.add_argument("--ctrl-w", default="32,128,256", help="W of the R = 0 controls")
    ap.add_argument("--reuse", default="1", help="comma list: passes over the probe set per dispatch")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.5)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--out", default="results/mi355x/wpressure")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows_path = os.path.join(a.out, "rows.jsonl")
    bdf = pm.bdf_of_current_device()
    sets = [int(v) for v in a.sets.split(",")]
    ws = [float(v) for v in a.w.split(",")]
    kinds = a.kinds.split(",")
    r_c = chunks(a.r_mib)
    ctrl_ws = [float(v) for v in a.ctrl_w.split(",") if v]
    w_max_c = chunks(max(ws + ctrl_ws))
    x = torch.randn(max(sets) * r_c * CH, device="cuda")
    p = torch.randn(M * w_max_c * CH, device="cuda")
    out = torch.empty(NPROG, device="cuda")
    reuses = [int(v) for v in a.reuse.split(",")]
    points = [(k, n, w, a.r_mib, u) for k in kinds for n in sets for w in ws for u in reuses
              if not (w == 0 and k != "read")]
    points += [(k, 1, w, 0.0, 1) for k in kinds for w in ctrl_ws]
    tmp = tempfile.mkdtemp(prefix="wpr_")
    for rep in range(a.repeats):
        random.Random(rep).shuffle(points)
        for kind, n, w, r, reuse in points:
            rc, wc = (r_c if r else 0), chunks(w)
            fs = launchers(x, p, out, n, rc, wc, kind, reuse)
            npz = os.path.join(tmp, "pm.npz")
            r_b, w_b = rc * CH * 4, wc * CH * 4
            m = rotating.measure(fs, r_b + w_b, npz, bdf, a.warmup, a.seconds)
            os.remove(npz)
            hbm = m.get("hbm_bytes_per_dispatch", float("nan"))
            row = dict(kind=kind, sets=n, r_mib=r_b / 2**20, w_mib=w_b / 2**20, reuse=reuse, rep=rep, bdf=bdf,
                       probe_miss=(hbm - w_b) / r_b if r_b else None,
                       pressure_hbm_over_w=hbm / w_b if (w_b and not r_b) else None, **m)
            with open(rows_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            pm_ = row["probe_miss"]
            print(f"{kind:8s} N={n} R={row['r_mib']:.0f} x{reuse} W={row['w_mib']:.0f} rep{rep}: {m['us']:.1f} us "
                  f"hbm={hbm / 2**20:.1f} MiB  probe_miss={pm_ if pm_ is None else round(pm_, 3)}  "
                  f"ctrl={row['pressure_hbm_over_w']}", flush=True)


if __name__ == "__main__":
    main()
