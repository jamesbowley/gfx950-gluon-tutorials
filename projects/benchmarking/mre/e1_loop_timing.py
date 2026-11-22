"""Experiment 1: time N dispatches of one kernel in a plain loop.

Inputs are allocated once and reused every iteration: no rotation, no cache flush. After one
untimed launch (JIT and correctness check) the GPU idles for --idle-before seconds, so every
run starts from the same idle state.

Per iteration, with --events on: start event, launch, stop event. The event time is
t_i = elapsed(start_i, stop_i); the iteration's place on the timeline is elapsed(ref, start_i),
where ref is recorded just before the loop. The host time of each enqueue is also recorded.

--block on queues the iterations behind a spinning kernel (timing_common.blocker) in chunks of
--chunk iterations and releases each chunk once it is fully queued.

Run under `rocprofv3 --kernel-trace` (see e1_run.py) to get the trace of the same dispatches.

Writes <out>/<tag>.csv (one row per iteration) and <out>/<tag>.json (metadata).
"""

import argparse
import json
import os
import socket
import time

import torch
import triton

from timing_common import kernels
from timing_common.blocker import Blocker


def device_meta():
    p = torch.cuda.get_device_properties(0)
    bus = getattr(p, "pci_bus_id", None)
    return dict(device=p.name, gcn_arch=getattr(p, "gcnArchName", ""), pci_bus_id=bus,
                hip_visible_devices=os.environ.get("HIP_VISIBLE_DEVICES"),
                torch=torch.__version__, triton=triton.__version__, host=socket.gethostname())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", choices=["read", "skinny", "square", "empty"], required=True)
    ap.add_argument("--size", type=float, required=True, help="K for GEMMs, MiB for read, grid for empty")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--idle-before", type=float, default=2.0)
    ap.add_argument("--events", choices=["on", "off", "total"], default="on",
                    help="on: an event pair per iteration; total: one pair around the whole loop")
    ap.add_argument("--block", choices=["off", "on"], default="off")
    ap.add_argument("--chunk", type=int, default=4096, help="iterations per blocked chunk (queue holds ~5,400 with events)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    launch, check, info = kernels.make(args.kernel, args.size)
    check()
    blk = Blocker() if args.block == "on" else None
    if blk:
        blk.block()
        blk.release()
    torch.cuda.synchronize()

    n = args.n
    use_ev = args.events == "on"
    total = args.events == "total"
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2 * n)] if use_ev else None
    ref = torch.cuda.Event(enable_timing=True) if (use_ev or total) else None
    end = torch.cuda.Event(enable_timing=True) if total else None
    host_ns = [0] * n

    time.sleep(args.idle_before)
    t_host0 = time.perf_counter_ns()
    timeouts = 0
    chunks = [(s, min(s + args.chunk, n)) for s in range(0, n, args.chunk)] if blk else [(0, n)]
    for ci, (s, e) in enumerate(chunks):
        if blk:
            blk.block()
        if ref is not None and ci == 0:
            ref.record()
        for i in range(s, e):
            host_ns[i] = time.perf_counter_ns() - t_host0
            if use_ev:
                ev[2 * i].record()
            launch()
            if use_ev:
                ev[2 * i + 1].record()
        if total and ci == len(chunks) - 1:
            end.record()  # queued before the last release, so no host time is included
        if blk:
            blk.release()
            torch.cuda.synchronize()
            timeouts += int(blk.timed_out())
    torch.cuda.synchronize()
    t_host_total = (time.perf_counter_ns() - t_host0) / 1e6

    with open(os.path.join(args.out, args.tag + ".csv"), "w") as f:
        f.write("i,host_enqueue_us,event_us,event_start_us\n")
        for i in range(n):
            if use_ev:
                t = ev[2 * i].elapsed_time(ev[2 * i + 1]) * 1e3
                x = ref.elapsed_time(ev[2 * i]) * 1e3
                f.write(f"{i},{host_ns[i] / 1e3:.3f},{t:.3f},{x:.3f}\n")
            else:
                f.write(f"{i},{host_ns[i] / 1e3:.3f},,\n")

    if total:
        total_us = ref.elapsed_time(end) * 1e3
    elif use_ev:
        total_us = ref.elapsed_time(ev[2 * n - 1]) * 1e3
    else:
        total_us = None
    meta = dict(vars(args), **{k: v for k, v in info.items() if k != "tensors"}, **device_meta(),
                host_total_ms=t_host_total, block_timeouts=timeouts, event_total_us=total_us,
                under_rocprof=any(k.startswith("ROCPROF") for k in os.environ),
                time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(args.out, args.tag + ".json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{args.tag}: host loop {t_host_total:.1f} ms, timeouts {timeouts}")


if __name__ == "__main__":
    main()
