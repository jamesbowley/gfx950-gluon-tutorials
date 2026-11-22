"""Does an event change the kernel's own fences? Run under rocprofv3 --kernel-trace.

A stamped read or write kernel, queued behind the blocking kernel (GPU back to back), in loops:
  none      kernel, kernel, ...
  default   event, kernel, event, ... (HIP events, default flags: system-scope barrier packets)
  nofence   the same with hipEventDisableSystemFence (barrier packets without a fence)
Writes per-dispatch in-kernel (first wave start, last wave end) to <out>.npz; the trace gives
the command processor's start and end of the same dispatches. If the kernel's release (the
write-back of its dirty L2 lines) stays in the kernel packet, trace end - last wave end is
larger for the write kernel than for the read kernel in every loop.
"""

import argparse
import ctypes

import numpy as np
import torch

from e1_event_flags import FLAGS, HipEvents, hip_lib
from timing_common import kernels
from timing_common.blocker import Blocker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=float, default=256)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lib = hip_lib()
    blk = Blocker()
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    res = {}
    for kind in ("read", "write"):
        launch, info = kernels.make_stamped(kind, int(a.mib * 2**20), a.n)
        for s in range(a.n):
            launch(s)
        torch.cuda.synchronize()
        for variant in ("none", "default", "nofence"):
            ev = None if variant == "none" else HipEvents(lib, 2 * a.n, FLAGS["default" if variant == "default" else "no_system_fence"])
            blk.block()
            for s in range(a.n):
                if ev:
                    ev.record(2 * s, stream)
                launch(s)
                if ev:
                    ev.record(2 * s + 1, stream)
            blk.release()
            torch.cuda.synchronize()
            st = info["stamps"].cpu().numpy()
            res[f"{kind}_{variant}"] = np.stack([st[:, :, 0].min(1), st[:, :, 1].max(1)], 1)  # 10 ns ticks
            print(kind, variant, "span us", np.median(res[f"{kind}_{variant}"][:, 1] - res[f"{kind}_{variant}"][:, 0]) * 0.01, flush=True)
            if ev:
                ev.destroy()
    np.savez(a.out, **res)


if __name__ == "__main__":
    main()
