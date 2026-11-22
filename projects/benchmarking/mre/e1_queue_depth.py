"""How many (start event, kernel, stop event) iterations can be queued behind the blocking
kernel before the host itself blocks (the HIP queue is full)?

For each count n: block, enqueue n iterations while timing the host, release, synchronize.
If the queue fills, the host waits until the spinner times out (``--timeout-iters``, about
1.2 us per iteration), so the enqueue time jumps to the timeout and ``timed_out`` is set.
"""

import argparse
import json
import time

import torch

from timing_common import kernels
from timing_common.blocker import Blocker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default="16,32,64,128,256,512,1024,2048,4096")
    ap.add_argument("--timeout-iters", type=int, default=1_000_000)
    ap.add_argument("--events", choices=["on", "off"], default="on")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    launch, check, info = kernels.make("empty", 1)
    check()
    launch()
    blk = Blocker(max_iter=args.timeout_iters)
    blk.block()
    blk.release()
    torch.cuda.synchronize()

    rows = []
    for n in map(int, args.counts.split(",")):
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2 * n)] if args.events == "on" else []
        blk.block()
        t0 = time.perf_counter()
        for i in range(n):
            if ev:
                ev[2 * i].record()
            launch()
            if ev:
                ev[2 * i + 1].record()
        t_enq = time.perf_counter() - t0
        blk.release()
        torch.cuda.synchronize()
        r = dict(n=n, enqueue_ms=round(t_enq * 1e3, 3), us_per_iter=round(t_enq / n * 1e6, 2),
                 timed_out=blk.timed_out(), spin_iters=int(blk.status.item()))
        rows.append(r)
        print(r, flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
