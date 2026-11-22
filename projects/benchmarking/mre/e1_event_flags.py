"""What an event record costs on the GPU, and how much of it is the memory fence.

torch.cuda.Event cannot set HIP's event flags, so the events here are created through
libamdhip64 directly (the library torch has loaded) and recorded on torch's current stream.
Variants:
  default              hipEventCreateWithFlags(0): timing, system-scope release fence
  no_system_fence      hipEventDisableSystemFence
  release_to_device    hipEventReleaseToDevice (device-scope release)
  untimed              hipEventDisableTiming (no timestamps; the loop is timed by one outer pair)
  none                 no events in the loop at all (the reference)

For each variant, N iterations of (event, launch, event) are queued behind the blocking kernel
and released at once, so the host is not in the measurement. Reported: median per-iteration
event time (bracket) where timing is on, and the GPU time per iteration from one outer
default event pair around the whole loop.

    python e1_event_flags.py --kernel read --size 1 --n 1000
"""

import argparse
import ctypes
import json
import os

import numpy as np
import torch

from timing_common import kernels
from timing_common.blocker import Blocker

FLAGS = dict(default=0x0, no_system_fence=0x20000000, release_to_device=0x40000000,
             untimed=0x2)


def hip_lib():
    for line in open("/proc/self/maps"):
        if "libamdhip64.so" in line:
            return ctypes.CDLL(line.split()[-1])
    raise RuntimeError("libamdhip64 not loaded")


class HipEvents:
    def __init__(self, lib, n, flags):
        self.lib = lib
        self.ev = (ctypes.c_void_p * n)()
        for i in range(n):
            assert lib.hipEventCreateWithFlags(ctypes.byref(self.ev, i * ctypes.sizeof(ctypes.c_void_p)), flags) == 0

    def record(self, i, stream):
        assert self.lib.hipEventRecord(self.ev[i], stream) == 0

    def elapsed_us(self, a, b):
        ms = ctypes.c_float()
        assert self.lib.hipEventElapsedTime(ctypes.byref(ms), self.ev[a], self.ev[b]) == 0
        return ms.value * 1e3

    def destroy(self):
        for e in self.ev:
            self.lib.hipEventDestroy(ctypes.c_void_p(e))


def run(variant, launch, n, lib, blk):
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    outer = HipEvents(lib, 2, 0)
    inner = HipEvents(lib, 2 * n, FLAGS[variant]) if variant != "none" else None
    torch.cuda.synchronize()
    blk.block()
    outer.record(0, stream)
    for i in range(n):
        if inner:
            inner.record(2 * i, stream)
        launch()
        if inner:
            inner.record(2 * i + 1, stream)
    outer.record(1, stream)
    blk.release()
    torch.cuda.synchronize()
    r = dict(variant=variant, gpu_us_per_iter=outer.elapsed_us(0, 1) / n, timeout=blk.timed_out())
    if inner and variant != "untimed":
        t = [inner.elapsed_us(2 * i, 2 * i + 1) for i in range(n)]
        p = [inner.elapsed_us(2 * i, 2 * i + 2) for i in range(n - 1)]
        r.update(bracket_us=float(np.median(t)), period_us=float(np.median(p)))
    outer.destroy()
    if inner:
        inner.destroy()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="read")
    ap.add_argument("--size", default="1")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--variants", default="none,default,no_system_fence,release_to_device,untimed")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    size = a.size if a.kernel in ("null", "nullw") else float(a.size)
    launch, check, info = kernels.make(a.kernel, size)
    check()
    lib = hip_lib()
    blk = Blocker()
    rows = []
    for rep in range(a.reps):
        for v in a.variants.split(","):
            r = run(v, launch, min(a.n, 5000), lib, blk)
            r["rep"] = rep
            rows.append(r)
    out = {}
    for v in a.variants.split(","):
        rs = [r for r in rows if r["variant"] == v]
        out[v] = {k: float(np.median([r[k] for r in rs])) for k in ("gpu_us_per_iter", "bracket_us", "period_us") if k in rs[0]}
        print(f"{a.kernel} {a.size} {v:18s} " + "  ".join(f"{k}={x:8.2f}" for k, x in out[v].items()), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(dict(args=vars(a), rows=rows, median=out), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
