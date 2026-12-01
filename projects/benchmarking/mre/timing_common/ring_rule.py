"""How many copies of each tensor a rotating buffer needs, and the ring built from them.

Between two uses of a copy, at least GAP bytes must pass through the Infinity Cache (the longest gap
at which any data survived: cache_rotating_buffers.md). Only accesses that install lines count:
.cg and .cs loads don't install in the Infinity Cache, and .cs stores take no space in it.

Rule A, no hints needed: every tensor's own copies make the gap,
    n_i = max(floor, ceil(GAP / s_i) + 1),    s_i = the tensor's bytes per dispatch.
Rule B, hints known: the other tensors' cached traffic counts too. T_c = the bytes per dispatch
that install in candidate c (a set of hints). Tensor i gets
    n_i = max(floor, ceil(GAP / T_i) + 1),    T_i = min T_c over the candidates in which i installs,
and a tensor no candidate installs needs copies only to average placement (floor). Since T_c >= s_i
whenever i installs, n_i never exceeds rule A's count; when the candidates include one in which i is
the only tensor that installs (tuning over every combination of hints), it equals rule A's.
A candidate with T_c = 0 (every access non-temporal) needs no gap in the Infinity Cache, but its .cg
lines build a residue in L2 that nothing else pushes out. Each residue line is hit at most once per
lap, so the residue serves at most L2 / (ring footprint) of the bytes: a footprint of RESIDUE_BYTES
(16 GiB) keeps it under 0.2%. Such a candidate is flagged.

floor (8) averages the speed of the separate allocations. Counts are rounded up to powers of two so
that one period of the ring, max n_i dispatches, is a whole number of periods of every tensor.
"""

import math
from dataclasses import dataclass

MIB = 2**20
GAP = 512 * MIB
FLOOR = 8
L2_BYTES = 32 * MIB
RESIDUE_BYTES = 512 * L2_BYTES   # L2 / 0.2%
NON_INSTALLING = {".cg", ".cs"}


@dataclass
class Tensor:
    name: str
    nbytes: int
    hints: tuple = ("",)   # the cache modifier of this tensor's accesses, one per candidate


def _pow2(n):
    return 1 << max(0, math.ceil(math.log2(n)))


def _n(nbytes, floor):
    return _pow2(max(floor, math.ceil(GAP / nbytes) + 1))


def rule_a(tensors, floor=FLOOR):
    return {t.name: _n(t.nbytes, floor) for t in tensors}


def cached_bytes(tensors):
    """T for each candidate (index into Tensor.hints)."""
    k = max(len(t.hints) for t in tensors)
    return [sum(t.nbytes for t in tensors if t.hints[min(c, len(t.hints) - 1)] not in NON_INSTALLING)
            for c in range(k)]


def rule_b(tensors, floor=FLOOR):
    """(copies per tensor, flag): flag is set when a candidate has no cached traffic at all."""
    T = cached_bytes(tensors)
    hint = lambda t, c: t.hints[min(c, len(t.hints) - 1)]
    counts = {}
    for t in tensors:
        Ti = [T[c] for c in range(len(T)) if hint(t, c) not in NON_INSTALLING]
        counts[t.name] = _n(min(Ti), floor) if Ti else _pow2(floor)
    if 0 in T:
        n = _pow2(math.ceil(RESIDUE_BYTES / sum(t.nbytes for t in tensors)))
        counts = {k: max(v, n) for k, v in counts.items()}
    return counts, 0 in T


def whole_sets(tensors, floor=FLOOR):
    """The previous rule: whole sets, D = every byte of the set, max(floor, ceil(GAP / D) + 1)."""
    n = max(floor, math.ceil(GAP / sum(t.nbytes for t in tensors)) + 1)
    return {t.name: n for t in tensors}


def ring_bytes(tensors, counts):
    return sum(t.nbytes * counts[t.name] for t in tensors)


def build(counts, alloc, make_launch):
    """Allocate counts[name] copies of each tensor (alloc(name), one torch allocation each) and one
    launcher per dispatch of a period: launcher j uses copy j % counts[name] of every tensor.
    Returns (launchers, copies)."""
    copies = {name: [alloc(name) for _ in range(n)] for name, n in counts.items()}
    period = max(counts.values())
    launchers = [make_launch({name: c[j % len(c)] for name, c in copies.items()}) for j in range(period)]
    return launchers, copies
