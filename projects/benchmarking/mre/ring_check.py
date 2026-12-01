"""Check the rotating-buffer rules (timing_common/ring_rule.py) on one kernel.

The copies of each tensor are allocated once, for the reference ring (twice the larger of the two
rules' counts, capped by --mem-gib). Every ring uses the first n_i copies of tensor i, so the rings
share allocations and differ only in how many copies they rotate:

    whole sets  the previous rule: max(8, ceil(512 MiB / D) + 1) whole sets, D = every byte of a set
    rule A      each tensor's own copies make the 512 MiB gap (no hints needed)
    rule B      the bytes that install in the cache make the gap (hints known)
    reference   2 x max(rule A, rule B) per tensor, timed first and last

Each ring is timed for --seconds after --warmup (timing_common.mre: graph of >= 4 ms, an event after
every replay, HBM from the firmware counter) after a 512 MiB read that flushes the initialisation.
HBM/D: HBM bytes per dispatch over every byte the kernel reads and writes (1 = all from memory).
A ring passes when its HBM/D is within 0.2% of the reference and its time within 0.3%, about what an
8-copy subset of the same allocations can differ by (mre_alloc.py).

    HIP_VISIBLE_DEVICES=5 python ring_check.py --kernel skinny64_nt    # about 1 min
    python ring_check.py --kernel all                                   # every kernel, one process each
"""

import argparse
import os
import subprocess
import sys

import stop_common as sc
import stop_longsets as sl
from timing_common import ring_rule as rr

MIB = 2**20
KERNELS = {**sc.KERNELS, "read64nt": sl.EXTRA["read64nt"]}


def tensors_of(spec):
    if spec["kind"] == "gemm":
        h = spec.get("hints") or ("", "", "")
        M, N, K = spec["M"], spec["N"], spec["K"]
        return [rr.Tensor("A", M * K * 2, (h[0],)), rr.Tensor("B", N * K * 2, (h[1] if len(h) == 3 else h[0],)),
                rr.Tensor("C", M * N * 2, (h[-1],))]
    cache = spec.get("cache", "")
    return [rr.Tensor("x", spec["nbytes"], (cache,))]


def maker(spec):
    """(alloc(name), make_launch(copies), check(copies))."""
    import torch
    from timing_common import kernels
    if spec["kind"] == "gemm":
        M, N, K = spec["M"], spec["N"], spec["K"]
        shapes = dict(A=(M, K), B=(N, K), C=(M, N))
        alloc = lambda n: (torch.empty if n == "C" else torch.randn)(shapes[n], device="cuda", dtype=torch.float16)
        mk = lambda c: kernels.make_skinny(K, M=M, N=N, tile=spec["tile"], hints=spec.get("hints"),
                                           x=c["A"], w=c["B"], y=c["C"])
        return alloc, lambda c: mk(c)[0], lambda c: mk(c)[1]()
    if spec["kind"] == "read":
        n_elem = spec["nbytes"] // 4
        n_elem -= n_elem % 4096
        alloc = lambda n: torch.randn(n_elem, device="cuda")
        mk = lambda c: kernels.make_read(spec["nbytes"], x=c["x"])
        return alloc, lambda c: mk(c)[0], lambda c: mk(c)[1]()
    nprog, block, unroll = 256 * spec["ppc"], spec["block"], spec["unroll"]
    n_elem = spec["nbytes"] // 4
    n_elem -= n_elem % (block * unroll)
    out = torch.empty(nprog, device="cuda")
    alloc = lambda n: torch.randn(n_elem, device="cuda")

    def launch(c):
        x = c["x"]
        return lambda: sl.read_gen_kernel[(nprog,)](x, out, n_elem, BLOCK=block, UNROLL=unroll, NPROG=nprog,
                                                    CACHE=spec["cache"], num_warps=4)
    return alloc, launch, lambda c: None


def reference(ts, a, b, budget):
    ref = {t.name: 2 * max(a[t.name], b[t.name]) for t in ts}
    while rr.ring_bytes(ts, ref) > budget:
        big = max(ts, key=lambda t: t.nbytes * ref[t.name] if ref[t.name] > max(a[t.name], b[t.name]) else 0)
        if ref[big.name] <= max(a[big.name], b[big.name]):
            break
        ref[big.name] = max(max(a[big.name], b[big.name]), ref[big.name] // 2)
    return ref


def run(name, a_args):
    import torch
    from timing_common import mre
    from timing_common import pm_sampler as pm
    spec = KERNELS[name]
    ts = tensors_of(spec)
    nbytes = sum(t.nbytes for t in ts)
    rule_a = rr.rule_a(ts)
    rule_b, no_cached = rr.rule_b(ts)
    rings = dict(whole_sets=rr.whole_sets(ts), rule_a=rule_a, rule_b=rule_b)
    ref = reference(ts, rule_a, rule_b, a_args.mem_gib * 2**30)
    alloc, make_launch, check = maker(spec)
    copies = {t.name: [alloc(t.name) for _ in range(ref[t.name])] for t in ts}
    check({k: v[0] for k, v in copies.items()})
    sc.flush_read()
    bdf = pm.bdf_of_current_device()
    print(f"{name}: {spec['label']}; D = {nbytes / MIB:.1f} MiB per dispatch; tensors "
          + ", ".join(f"{t.name} {t.nbytes / MIB:.1f} MiB{' ' + t.hints[0] if t.hints[0] else ''}" for t in ts)
          + (";  no cached traffic: rule B sizes the ring for the L2 residue" if no_cached else ""), flush=True)
    rows = []
    for ring in ("reference", "whole_sets", "rule_a", "rule_b", "reference"):
        counts = ref if ring == "reference" else rings[ring]
        period = max(counts.values())
        first = lambda t: ref[t.name] - counts[t.name] if a_args.subset == "last" else 0
        fs = [make_launch({t.name: copies[t.name][first(t) + j % counts[t.name]] for t in ts}) for j in range(period)]
        r = mre.measure(fs, nbytes, bdf, warmup=a_args.warmup, seconds=a_args.seconds)
        mre.warn_stalls(r, f"{name} {ring}")
        rows.append(dict(kernel=name, ring=ring, counts=counts, ring_gib=rr.ring_bytes(ts, counts) / 2**30,
                         d_mib=nbytes / MIB, no_cached_traffic=no_cached, **r))
        del fs
    ref_us = (rows[0]["us"] + rows[-1]["us"]) / 2
    ref_hbm = (rows[0]["hbm_over_d"] + rows[-1]["hbm_over_d"]) / 2
    print(f"{'ring':11s} {'copies per tensor':28s} {'GiB':>6s} {'us':>9s} {'vs ref':>7s} {'HBM/D':>6s}  pass")
    for r in rows:
        dt = r["us"] / ref_us - 1
        dh = r["hbm_over_d"] / ref_hbm - 1
        r.update(vs_ref=dt, hbm_vs_ref=dh, passed=bool(abs(dt) <= 0.003 and abs(dh) <= 0.002))
        cs = " ".join(f"{k}={v}" for k, v in r["counts"].items())
        print(f"{r['ring']:11s} {cs:28s} {r['ring_gib']:6.1f} {r['us']:9.3f} {100 * dt:+6.2f}% {r['hbm_over_d']:6.3f}  "
              f"{'' if r['ring'] == 'reference' else ('yes' if r['passed'] else 'NO')}", flush=True)
    suffix = "" if a_args.subset == "first" else "_last"
    print(f"-> {mre.save(rows, a_args.out, f'{name}{suffix}.json')}")
    for v in copies.values():
        v.clear()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True, help="a name from stop_common.KERNELS, read64nt, or all")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--warmup", type=float, default=0.5)
    ap.add_argument("--mem-gib", type=float, default=64.0, help="cap on the reference ring")
    ap.add_argument("--subset", choices=["first", "last"], default="first",
                    help="which of the reference ring's copies the smaller rings use")
    ap.add_argument("--out", default="results/mi355x/mre/ring_check")
    a = ap.parse_args()
    if a.kernel == "all":
        for k in KERNELS:
            subprocess.run([sys.executable, os.path.abspath(__file__), "--kernel", k, "--seconds", str(a.seconds),
                            "--warmup", str(a.warmup), "--mem-gib", str(a.mem_gib), "--subset", a.subset,
                            "--out", a.out], check=True)
        return
    run(a.kernel, a)


if __name__ == "__main__":
    main()
