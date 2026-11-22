"""Hold a stream with a spinning kernel until the host sets a flag (the nvbench / primbench
"blocking kernel"). Work queued behind the spinner does not start until ``release()``, so the
start event, kernel and stop event run back to back however slowly the host enqueued them.

The flag lives in pinned host memory, read with volatile loads. The spin has an iteration
cap, so a mistake (or a host that blocks because the queue is full) ends in a timeout rather
than a hung GPU; ``timed_out()`` reports it.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def spin_kernel(flag_ptr, status_ptr, max_iter):
    v = tl.load(flag_ptr, volatile=True)
    i = 0
    while (v == 0) & (i < max_iter):
        v = tl.load(flag_ptr, volatile=True)
        i += 1
    tl.store(status_ptr, i)


class Blocker:
    def __init__(self, max_iter=20_000_000, device="cuda"):
        self.flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.status = torch.zeros(1, dtype=torch.int32, device=device)
        self.max_iter = max_iter

    def block(self):
        self.flag[0] = 0
        spin_kernel[(1,)](self.flag, self.status, self.max_iter, num_warps=1)

    def release(self):
        self.flag[0] = 1

    def timed_out(self):
        return int(self.status.item()) >= self.max_iter
