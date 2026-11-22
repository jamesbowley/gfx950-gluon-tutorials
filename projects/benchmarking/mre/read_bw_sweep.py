"""How much read bandwidth can the read kernel reach? Sweep its launch and load shape.

Kernel: each program walks the buffer in steps of NPROG * UNROLL * BLOCK elements; per step it
issues UNROLL independent BLOCK-wide loads (separate accumulators) before using any of them, so
more bytes are in flight per wave. Timed as a graph of back-to-back dispatches (events around
the replay / N), buffer >= 1 GiB (cold without rotation). Reference: torch.sum on the same buffer.

    python read_bw_sweep.py --mib 1024
"""

import argparse
import itertools
import json
import os

import torch
import triton
import triton.language as tl

NUM_CUS = 256


@triton.jit
def read_unrolled_kernel(x_ptr, out_ptr, n_elem, BLOCK: tl.constexpr, UNROLL: tl.constexpr,
                         NPROG: tl.constexpr, CACHE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    step: tl.constexpr = NPROG * UNROLL * BLOCK
    for start in range(pid * UNROLL * BLOCK, n_elem, step):
        for u in tl.static_range(UNROLL):
            acc += tl.load(x_ptr + start + u * BLOCK + offs, cache_modifier=CACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def time_graph(fn, n=20, replays=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s), torch.cuda.graph(g):
        for _ in range(n):
            fn()
    torch.cuda.synchronize()
    a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(replays):
        a.record()
        g.replay()
        z.record()
        z.synchronize()
        ts.append(a.elapsed_time(z) * 1e3 / n)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=int, default=1024)
    ap.add_argument("--ppc", default="4,8,16")
    ap.add_argument("--warps", default="4,8")
    ap.add_argument("--block", default="2048,4096,8192")
    ap.add_argument("--unroll", default="1,2,4")
    ap.add_argument("--cache", default=",.cg")
    ap.add_argument("--out", default="results/read_bw_sweep.json")
    a = ap.parse_args()
    n_elem = a.mib * 2**20 // 4
    x = torch.randn(n_elem, device="cuda", dtype=torch.float32)
    nbytes = n_elem * 4
    rows = []
    out_sum = torch.empty((), device="cuda")
    us = time_graph(lambda: torch.sum(x, dim=0, out=out_sum))
    rows.append(dict(cfg="torch.sum", us=us, tbs=nbytes / us / 1e6))
    print(f"torch.sum                        {us:8.2f} us  {nbytes / us / 1e6:6.3f} TB/s", flush=True)
    for ppc, w, blk, un, cache in itertools.product(*(map(int, s.split(",")) for s in (a.ppc, a.warps, a.block, a.unroll)),
                                                    a.cache.split(",")):
        if n_elem % (blk * un):
            continue
        nprog = NUM_CUS * ppc
        out = torch.empty(nprog, device="cuda")
        fn = lambda: read_unrolled_kernel[(nprog,)](x, out, n_elem, BLOCK=blk, UNROLL=un, NPROG=nprog,
                                                    CACHE=cache, num_warps=w)
        try:
            us = time_graph(fn)
        except Exception as e:  # noqa: BLE001
            print("fail", ppc, w, blk, un, cache, str(e)[:100])
            continue
        ref = x.double().sum().item() if not rows[1:] else None
        r = dict(cfg=f"ppc{ppc} w{w} blk{blk} un{un} {cache or 'default'}", ppc=ppc, warps=w, block=blk,
                 unroll=un, cache=cache, bytes_per_thread_in_flight=blk * un * 4 // (64 * w),
                 us=us, tbs=nbytes / us / 1e6)
        rows.append(r)
        print(f"{r['cfg']:32s} {us:8.2f} us  {r['tbs']:6.3f} TB/s  ({r['bytes_per_thread_in_flight']} B/thread/step)", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(mib=a.mib, rows=rows), open(a.out, "w"), indent=1)
    best = sorted(rows[1:], key=lambda r: -r["tbs"])[:8]
    print("\nbest:")
    for r in best:
        print(f"  {r['cfg']:32s} {r['tbs']:6.3f} TB/s")


if __name__ == "__main__":
    main()
