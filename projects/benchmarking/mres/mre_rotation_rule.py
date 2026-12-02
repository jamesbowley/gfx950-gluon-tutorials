"""MRE: how much of each test kernel's data a rotating buffer leaves in cache, under each rule.

Every tensor has its own ring of copies; launch i uses copy i mod n_t of tensor t. A rule picks the
copy counts from the bytes D a launch moves:
  footprint512   hipBLASLt --rotating 512: whole sets, N = ceil(512 MiB / D), D counts all bytes
  lru256         the any-order bound of a 256 MiB LRU cache: whole sets, N = ceil(256 MiB / D) + 1
  approach 1     the hints are known: installing tensors share N with (N - 1) x D_inst >= 512 MiB
                 (D_inst: installing bytes per launch); each non-temporal (.cg / .cs) tensor
                 (N - 1) x s >= 2 GiB of its own copies, for the L2 residue (l2_residue.md); tensors
                 under 1 MiB not rotated; powers of two if the period would be over 4 times the
                 largest count
  approach 2     the hints are not known: every tensor (N_t - 1) x s_t >= 512 MiB of its own copies,
                 rounded up to a power of two, capped at 2048
  hot            one copy of everything (no rotation)
  cold           installing tensors at a 2 GiB gap of installing data, non-temporal ones at 2 GiB of
                 all data (the reference)

Each point: a graph of the rotation, a 1 GiB flush, 0.5 s of warm-up, 1 s of the firmware HBM
counter (common/measure.py), repeated 3 times round-robin; the lowest repeat is kept, because the
counter covers the whole GPU and traffic from other processes can only add to it. Printed per rule:
copies, memory, the shortest gap of installing data between two uses of a copy, HBM bytes per launch
over D, and the share of the cold traffic served from cache, 1 - HBM / HBM(cold). 0% means the rule
leaves nothing cached. Nothing is timed.

    HIP_VISIBLE_DEVICES=0 python mre_rotation_rule.py                        # ~2 min
    HIP_VISIBLE_DEVICES=0 python mre_rotation_rule.py --kernels read64 --read-cache ""   # default loads
    HIP_VISIBLE_DEVICES=0 python mre_rotation_rule.py --window 512 --count all --form gap --mode whole
    HIP_VISIBLE_DEVICES=0 python mre_rotation_rule.py --sweep --tag s0       # + gap sweep rows for the figure
"""

import argparse
import json
import math
import os

import torch

from common import kernels as K
from common import measure
from common import pm_sampler as pm

MIB = 2**20
SMALL = 1 * MIB  # tensors below this are not rotated
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "mi355x", "rotation_rule")
SWEEP_GAPS = [0, 64, 128, 192, 256, 320, 384, 448, 512, 640, 1024]
NT_SWEEP = [1, 2, 3, 5, 9, 17, 33]  # copies of the non-temporal tensors when nothing installs


def kernel_specs(read_cache):
    """name: (kind, shape, [(tensor, hint)])"""
    return {
        "gemm_pb": ("gemm", dict(M=4096, N=4096, K=8192, tile=(256, 256)), [("A", ""), ("B", ""), ("C", "")]),
        "read64": ("read", dict(nbytes=64 * MIB), [("x", read_cache), ("out", "")]),
        "skinny64_nt": ("gemm", dict(M=64, N=65536, K=8192, tile=(64, 256)), [("A", ""), ("B", ".cg"), ("C", "")]),
    }


class Kernel:
    def __init__(self, name, kind, shape, tensors):
        self.name, self.kind, self.shape, self.hints = name, kind, shape, dict(tensors)
        self.order = [t for t, _ in tensors]
        first = (K.read_tensors(shape["nbytes"]) if kind == "read"
                 else K.gemm_tensors(shape["M"], shape["N"], shape["K"]))
        self.copies = {t: [first[t]] for t in self.order}
        if kind == "read":
            K.read_check(first, self.hints["x"])
        else:
            K.gemm_check(first, shape["tile"], self._gemm_hints())
        self.bytes = {t: first[t].numel() * first[t].element_size() for t in self.order}

    def _gemm_hints(self):
        return (self.hints["A"], self.hints["B"], self.hints["C"])

    def _grow(self, n):
        """At least n[t] copies of each tensor t, each its own allocation."""
        for t in self.order:
            c = self.copies[t]
            while len(c) < n[t]:
                c.append(torch.randn_like(c[0]) if t not in ("C", "out") else torch.empty_like(c[0]))
        torch.cuda.synchronize()

    def _set(self, i, n=None):
        n = n or {t: 1 for t in self.order}
        return {t: self.copies[t][i % n[t]] for t in self.order}

    def nt(self, t):
        return self.hints[t] in (".cg", ".cs")

    def installing(self, t):
        return not self.nt(t) and self.bytes[t] >= SMALL

    def d_all(self):
        return sum(self.bytes.values())

    def d_inst(self):
        return sum(self.bytes[t] for t in self.order if self.installing(t))

    def launchers(self, n):
        """One period of launches for copy counts n {tensor: count}."""
        period = math.lcm(*n.values())
        self._grow(n)
        out = []
        for i in range(period):
            s = self._set(i, n)
            out.append(K.read_launch(s, self.hints["x"]) if self.kind == "read"
                       else K.gemm_launch(s, self.shape["tile"], self._gemm_hints()))
        return out

    def _gap(self, n, ts):
        """Shortest, over tensors t in ts, of the distinct bytes of tensors in ts between two uses of
        the same copy of t: the n_t - 1 launches in between use n_t - 1 other copies of t and
        min(n_t - 1, n_u) copies of each other tensor u."""
        if not ts:
            return 0
        return min(sum(min(n[t] - 1, n[u]) * self.bytes[u] if u != t else (n[t] - 1) * self.bytes[t] for u in ts)
                   for t in ts)

    def gap(self, n):
        """Shortest gap of installing data between two uses of a copy of an installing tensor."""
        return self._gap(n, [t for t in self.order if self.installing(t)])

    def gap_all(self, n):
        """Shortest gap of all data (non-temporal included) between two uses of a copy of a big tensor."""
        return self._gap(n, [t for t in self.order if self.bytes[t] >= SMALL])

    def memory(self, n):
        return sum(n[t] * self.bytes[t] for t in self.order)


def copies(k, window_mib, count, form, mode, nt_copies=1):
    """Copy counts {tensor: n} of a rule."""
    d = k.d_all() if count == "all" else k.d_inst()
    w = window_mib * MIB
    if d == 0:
        n = 1
    elif form == "footprint":
        n = max(1, math.ceil(w / d))
    else:
        n = math.ceil(w / d) + 1
    if mode == "whole":
        return {t: n for t in k.order}
    return {t: (nt_copies if k.nt(t) else n if k.installing(t) else 1) for t in k.order}


def short_period(n):
    """Round the counts up to powers of two when their lcm (the rotation period) would be more than
    4 times the largest count; the period is then the largest count."""
    if math.lcm(*n.values()) <= 4 * max(n.values()):
        return n
    return {t: 1 << (c - 1).bit_length() for t, c in n.items()}


def approach1(k, window_mib=512, window_nt_mib=2048):
    """The hints are known. Installing tensors share the smallest N >= 2 with
    (N - 1) x D_inst >= window (D_inst: installing bytes per launch); each non-temporal tensor the
    smallest N >= 2 with (N - 1) x s >= window_nt, for the L2 residue; tensors under 1 MiB not
    rotated; powers of two if the period would be long."""
    n_inst = math.ceil(window_mib * MIB / k.d_inst()) + 1 if k.d_inst() else 1
    n = {}
    for t in k.order:
        if k.bytes[t] < SMALL:
            n[t] = 1
        elif k.nt(t):
            n[t] = math.ceil(window_nt_mib * MIB / k.bytes[t]) + 1
        else:
            n[t] = n_inst
    return short_period(n)


def approach2(k, window_mib=512, cap=2048):
    """The hints are not known. Every tensor the smallest N_t >= 2 with (N_t - 1) x s_t >= window,
    rounded up to a power of two and capped at `cap`."""
    n = {}
    for t in k.order:
        c = math.ceil(window_mib * MIB / k.bytes[t]) + 1
        n[t] = min(cap, 1 << (c - 1).bit_length())
    return n


PRESETS = {
    "footprint512": lambda k: copies(k, 512, "all", "footprint", "whole"),
    "lru256": lambda k: copies(k, 256, "all", "gap", "whole"),
    "approach 1": approach1,
    "approach 2": approach2,
}


def fmt_bytes(b):
    return f"{b / 2**30:.1f} GiB" if b >= 2**30 else f"{b / MIB:.0f} MiB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default="gemm_pb,read64,skinny64_nt")
    ap.add_argument("--read-cache", default=".cg", help='cache modifier of the read\'s loads ("" for default)')
    ap.add_argument("--window", type=float, default=None, help="custom rule: window (MiB)")
    ap.add_argument("--count", default="installing", choices=["all", "installing"])
    ap.add_argument("--form", default="gap", choices=["gap", "footprint"])
    ap.add_argument("--mode", default="tensor", choices=["tensor", "whole"])
    ap.add_argument("--nt-copies", type=int, default=1)
    ap.add_argument("--sweep", action="store_true", help="also run per-tensor rotations at SWEEP_GAPS")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out-check", action="store_true",
                    help="read64: also x at 16 copies with its output at 1, 16 and 2048 copies")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    bdf = pm.bdf_of_current_device()
    flush_buf = torch.randn(2**30 // 4, device="cuda")
    out_buf = torch.empty(K.READ_NPROG, device="cuda")

    def flush():
        K.read_launch(dict(x=flush_buf, out=out_buf), "")()
        torch.cuda.synchronize()

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"rows_{a.tag}.jsonl")
    specs = kernel_specs(a.read_cache)
    for name in a.kernels.split(","):
        kind, shape, tensors = specs[name]
        k = Kernel(name, kind, shape, tensors)
        cold_nt = math.ceil(2048 * MIB / k.d_all()) + 1  # 2 GiB of all data between uses: clears L2 residue too
        rules = [("cold", copies(k, 2048, "installing", "gap", "tensor", nt_copies=cold_nt)),
                 ("hot", {t: 1 for t in k.order})]
        rules += [(p, f(k)) for p, f in PRESETS.items()]
        if a.window is not None:
            rules.append(("custom", copies(k, a.window, a.count, a.form, a.mode, a.nt_copies)))
        if a.out_check and name == "read64":  # approach 2's x with its 4 KiB output at 1, 16 and 2048 copies
            rules += [(f"x 16, out {c}", {"x": 16, "out": c}) for c in (1, 16, 2048)]
        if a.sweep and k.d_inst():
            seen = set()
            for g in SWEEP_GAPS:
                n = round(g * MIB / k.d_inst()) + 1
                if n not in seen:
                    seen.add(n)
                    rules.append((f"sweep {g}", {t: (n if k.installing(t) else 1) for t in k.order}))
        if a.sweep and not k.d_inst():  # only non-temporal data: sweep its copies, gap of all data
            for n in NT_SWEEP:
                rules.append((f"ntsweep {n}", {t: (n if k.nt(t) else 1) for t in k.order}))
        desc = ", ".join(f"{t} {fmt_bytes(k.bytes[t])}{' ' + k.hints[t] if k.hints[t] else ''}" for t in k.order)
        print(f"\n{name}  ({desc}; installing {fmt_bytes(k.d_inst())} per launch)", flush=True)
        hbm = {label: [] for label, _ in rules}
        for rep in range(a.repeats):  # round-robin, so a burst of other traffic hits different rules
            for label, n in rules:
                r = measure.measure(k.launchers(n), bdf, flush=flush, warmup=0.5, seconds=1.0)
                hbm[label].append(r["hbm_per_dispatch"])
                row = dict(tag=a.tag, kernel=name, rule=label, repeat=rep, copies=n, read_cache=a.read_cache,
                           d_all=k.d_all(), d_inst=k.d_inst(), gap_mib=k.gap(n) / MIB,
                           gap_all_mib=k.gap_all(n) / MIB, memory=k.memory(n), **r)
                with open(path, "a") as f:
                    f.write(json.dumps(row) + "\n")
        cold = min(hbm["cold"])
        print(f"{'rule':14s} {'copies (' + '/'.join(k.order) + ')':18s} {'memory':>9s} {'gap, installing':>16s} "
              f"{'gap, all':>10s} {'HBM/D':>7s} {'range':>6s}  served from cache")
        for label, n in rules:
            h = min(hbm[label])
            spread = (max(hbm[label]) - h) / k.d_all()
            flag = "  *" if spread > 0.02 else ""
            note = "  (reference)" if label == "cold" else ""
            print(f"{label:14s} {'/'.join(str(n[t]) for t in k.order):18s} {fmt_bytes(k.memory(n)):>9s} "
                  f"{k.gap(n) / MIB:>12.0f} MiB {k.gap_all(n) / MIB:>6.0f} MiB {h / k.d_all():7.3f} {spread:6.3f}  "
                  f"{100 * (1 - h / cold):5.1f}%  ({(cold - h) / MIB:.1f} MiB/launch){note}{flag}", flush=True)
        del k
        torch.cuda.empty_cache()
    print(f"\nHBM/D: the lowest of {a.repeats} repeats (traffic from other processes on the GPU can only add to it); "
          "range: highest minus lowest, * above 0.02.")


if __name__ == "__main__":
    main()
