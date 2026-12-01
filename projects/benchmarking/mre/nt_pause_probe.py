"""Is a running kernel paused in the middle, or does the pause wait for the kernel to finish?

One workgroup spins until SPIN_MS of the GPU's constant 100 MHz clock have passed, counting its loop iterations.
Its duration is fixed by that clock, so a pause in the middle does not make it longer: it only lowers the count.
A pause that waited for the kernel to end would leave the count alone and delay the next launch instead.
The kernel is launched again and again for SECONDS (one launch, wait, read the count); every launch whose count is
more than 1% low, or which took more than 0.3 ms longer than the spin, is listed with its wall-clock second.

    HIP_VISIBLE_DEVICES=5 python3 nt_pause_probe.py
"""
import time

import numpy as np
import torch
import triton
import triton.language as tl

SPIN_MS = 20.0
SECONDS = 45.0


@triton.jit
def _realtime():
    return tl.inline_asm_elementwise("s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s", [], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def spin_count_kernel(out_ptr, ticks):
    t0 = _realtime()
    t = t0
    n = t0 - t0
    while t - t0 < ticks:
        t = _realtime()
        n += 1
    tl.store(out_ptr, n)
    tl.store(out_ptr + 1, t - t0)


def main():
    out = torch.zeros(2, device="cuda", dtype=torch.int64)
    ticks = int(SPIN_MS * 1e5)
    for _ in range(3):
        spin_count_kernel[(1,)](out, ticks, num_warps=1)
    torch.cuda.synchronize()
    rows = []
    t_end = time.time() + SECONDS
    while time.time() < t_end:
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        spin_count_kernel[(1,)](out, ticks, num_warps=1)
        b.record()
        b.synchronize()
        w = time.time()
        n, el = out.tolist()
        rows.append((w, n, el / 100.0, a.elapsed_time(b) * 1e3))
    r = np.array(rows)
    med_n, med_us = np.median(r[:, 1]), np.median(r[:, 3])
    low = r[:, 1] < 0.99 * med_n
    late = r[:, 3] - med_us > 300
    print(f"{len(r)} launches of a {SPIN_MS:g} ms spin: median count {med_n:.0f} iterations, median time between events {med_us / 1e3:.3f} ms")
    print(f"launches with a low count (paused in the middle): {int(low.sum())}; launches more than 0.3 ms long (pause outside the kernel): {int(late.sum())}")
    for i in np.where(low | late)[0]:
        lost = SPIN_MS * (1 - r[i, 1] / med_n)
        print(f"   wall-clock second {r[i, 0] % 10:5.2f}: count {100 * (r[i, 1] / med_n - 1):+.2f}% (about {lost:.2f} ms of spinning missing), "
              f"spin by its own clock {r[i, 2] / 1e3:.3f} ms, event-to-event {r[i, 3] / 1e3:.3f} ms ({(r[i, 3] - med_us) / 1e3:+.3f})")


if __name__ == "__main__":
    main()
