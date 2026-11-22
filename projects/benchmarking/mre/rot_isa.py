"""Check that each cache hint reaches the ISA: for every kernel of the rotating study and every
load x store hint, compile, check the result, and count the modifiers on the global loads and
stores in the amdgcn.

    python rot_isa.py --out results/rotating/isa.json
"""

import argparse
import collections
import json
import os
import re

import torch

import rot_read
from timing_common import kernels

LOADS, STORES = rot_read.LOAD_HINTS, rot_read.STORE_HINTS
MEM = re.compile(r"^\s*(buffer_load_dword\w*|buffer_store_dword\w*|global_load_dword\w*|"
                 r"global_store_dword\w*|buffer_load_ushort|buffer_store_short\w*)\b(.*)$")


def modifiers(asm):
    """{(opcode, sorted cache bits): count} over the vector memory instructions."""
    out = collections.Counter()
    for line in asm.splitlines():
        m = MEM.match(line)
        if not m:
            continue
        rest = m.group(2).split(";")[0]
        bits = tuple(sorted(b for b in ("sc0", "sc1", "nt") if re.search(rf"\b{b}\b", rest)))
        lds = " lds" if re.search(r"\blds\b", rest) else ""
        out[f"{m.group(1)}{lds} [{' '.join(bits) or '-'}]"] += 1
    return dict(out)


def gemm_asm(kind, lh, sh, K):
    launch, check, info = (kernels.make_skinny(K, hints=(lh, sh)) if kind == "skinny"
                           else kernels.make_square(K, hints=(lh, sh)))
    check()
    return launch().asm["amdgcn"]


def ring_asm(kind, lh, sh):
    ring = rot_read.Ring(kind, 64 * rot_read.CH * 4 * 2, 1.0)
    fs, _ = ring.launchers(1.0, "fwd", lh, sh)
    k = rot_read.ring_kernel[(rot_read.NPROG,)](
        ring.x, ring.y, ring.out, 0, ring.d_c, ring.d_c, 0, BLOCK=rot_read.BLOCK, UNROLL=rot_read.UNROLL,
        NPROG=rot_read.NPROG, KIND=rot_read.KIND_ID[kind], LCACHE=lh, SCACHE=sh, num_warps=rot_read.WARPS)
    torch.cuda.synchronize()
    return k.asm["amdgcn"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/rotating/isa.json")
    a = ap.parse_args()
    res = []
    for kind in ("read", "copy", "write", "skinny", "square"):
        lhs = LOADS if kind != "write" else [""]
        shs = STORES if kind not in ("read",) else [""]
        for lh in lhs:
            for sh in shs:
                asm = gemm_asm(kind, lh, sh, 1024) if kind in ("skinny", "square") else ring_asm(kind, lh, sh)
                r = dict(kernel=kind, lhint=lh or "default", shint=sh or "default", mem=modifiers(asm))
                res.append(r)
                print(json.dumps(r), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
