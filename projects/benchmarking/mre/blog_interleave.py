"""Exact launch-count sweep for Figure 8. One stream, same rings for solo and mixed conditions.

From mre/, set PYTHONPATH to include the AITER checkout and select one idle MI355X, e.g.
ROCR_VISIBLE_DEVICES=2 python3 blog_interleave.py --out results/blog/interleave_dec12
Postprocess with blog_interleave_report.py OUT. No timings are inferred from graph duration.
"""

import argparse
import json
import math
from pathlib import Path

import blog_common as bc
import blog_neighbours as bn
import stop_common as sc


RATIOS = [(3, 1), (2, 1), (1, 1), (1, 2), (1, 3), (1, 4), (1, 8), (1, 16)]


def sequence(first, second, a, b):
    """A^a B^b repeated; replay wraps both tensor rings at their original offsets."""
    cycles = math.lcm(len(first) // math.gcd(len(first), a), len(second) // math.gcd(len(second), b))
    return [ring[(i * count + j) % len(ring)] for i in range(cycles)
            for ring, count in ((first, a), (second, b)) for j in range(count)]


def build(seed, grouped=False, include_v9=False, below_limit=False, dtype="float16"):
    from timing_common import rotation
    # Import the real AITER package before the Gluon file-by-path loader.
    glm, gi = rotation.build(bc.MODEL_KERNELS["glm5_m64"], seed=seed + 50)
    if below_limit:
        # No power-bound graph, even in warm-up. Measure the same two rotating rings alone and together.
        read = bn.read_ring(seed)
        sc.flush_read()
        conds = []
        for key, ring in (("glm", glm), ("read", read)):
            solo = bc.graph_cond(key, ring, meta=dict(counts={key: 1}))
            conds.extend([solo, bc.Cond(f"{key}_repeat", graph=solo.graph, n=solo.n,
                                        meta=solo.meta.copy(), keep=solo.keep)])
        for a, b in ((1, 1), (2, 1), (1, 2), (4, 4)):
            conds.append(bc.graph_cond(f"read_{a}_{b}", sequence(glm, read, a, b),
                                       meta=dict(counts=dict(glm=a, read=b))))
        return conds, dict(prefixes=dict(glm=gi["name"], read="read_nb_kernel"))
    power, pi = rotation.build(dict(sc.KERNELS["gemm_pb"], dtype=dtype), seed=seed)
    if include_v9:  # reproduce the original run's allocations and shuffled block order
        v9, vi = rotation.build(dict(kind="square", M=4096, N=4096, K=8192), seed=seed + 50)
    read = bn.read_ring(seed)  # same read implementation and allocations in solo and mixed traces
    sc.flush_read()
    rings = dict(power=power, glm=glm, read=read)
    prefixes = dict(power=pi["name"], glm=gi["name"], read="read_nb_kernel")
    if include_v9:
        rings["v9"], prefixes["v9"] = v9, vi["name"]
    conds = [bc.graph_cond(k, ring, meta=dict(counts={k: 1})) for k, ring in rings.items()]
    # Replay the exact same captured graph and buffers under a separately shuffled label.
    solo = conds[0]
    conds.append(bc.Cond("power_repeat", graph=solo.graph, n=solo.n, meta=solo.meta.copy(), keep=solo.keep))
    for k in rings:
        if k == "power":
            continue
        if grouped:
            ratios = [(n, n) for n in (1, 2, 3, 4)]
        else:
            ratios = {"glm": RATIOS + [(1, 26)], "read": RATIOS, "v9": RATIOS[:5]}[k]
        for a, b in ratios:
            conds.append(bc.graph_cond(f"{k}_{a}_{b}", sequence(power, rings[k], a, b),
                                       meta=dict(counts=dict(power=a, **{k: b}))))
    return conds, dict(prefixes=prefixes)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        conds, meta = build(spec["seed"], spec.get("grouped", False), spec.get("include_v9", False),
                            spec.get("below_limit", False), spec.get("dtype", "float16"))
        bc.measure(spec, conds, extra=meta, tracer=bc.Tracer(), trace_s=0.25)
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", default=5, type=int)
    ap.add_argument("--block-s", default=3.0, type=float)
    ap.add_argument("--grouped", action="store_true", help="hold counts equal: 1:1, 2:2, 3:3 and 4:4, in a separate OUT")
    ap.add_argument("--below-limit", action="store_true", help="pair only the GLM-5 skinny GEMM and 64 MiB read")
    ap.add_argument("--include-v9", action="store_true", help="also collect the extra workload in the archived December 12 runs")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"], help="the power-bound GEMM's data type")
    args = ap.parse_args()
    if args.rounds < 2 or args.block_s < 2:
        ap.error("need at least two rounds and two seconds per block for separated trace windows")
    if args.below_limit and (args.grouped or args.include_v9):
        ap.error("--below-limit is a separate experiment; do not combine it with --grouped or --include-v9")
    spec = dict(exp="interleave", group="both", grouped=args.grouped, tag="ratios", mode="quick", seed=0,
                block_s=args.block_s, rounds=args.rounds, include_v9=args.include_v9, below_limit=args.below_limit,
                dtype=args.dtype, rocprof=bn.ROCPROF)
    metadata = args.out / "ratios.json"
    if metadata.exists():
        old = json.loads(metadata.read_text())
        if (("v9" in old["prefixes"]) != args.include_v9 or old.get("dtype", "float16") != args.dtype or
                any(old.get(k, False) != spec[k] for k in ("below_limit", "grouped", "rounds", "block_s", "seed"))):
            ap.error("OUT already contains a different experiment; use a new directory")
    bc.run_specs(__file__, [spec], str(args.out.resolve()))


if __name__ == "__main__":
    main()
