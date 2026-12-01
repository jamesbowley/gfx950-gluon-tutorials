"""Which action by another process stalls a running kernel for a fraction of a ms?

A spin kernel of fixed duration (stop_floor) is replayed back to back for about 45 s on the visible GPU, timed per
replay. Meanwhile, at fixed times, other commands are started (each a new process). Every replay more than 0.3 ms
long is listed with its wall-clock second and the command that was running, if any.

    HIP_VISIBLE_DEVICES=5 python3 nt_stall_probe.py
"""
import os
import subprocess
import sys
import threading
import time

import numpy as np
import torch

import stop_common as sc
import stop_floor as sf

PY = sys.executable
OTHER = "7"      # another GPU (HIP index), for the control
CMDS = [("amd-smi process", ["amd-smi", "process"], None),
        ("amd-smi metric (everything)", ["amd-smi", "metric"], None),
        ("amd-smi static", ["amd-smi", "static"], None),
        ("rocminfo", ["rocminfo"], None),
        ("new torch process on this GPU", [PY, "-c", "import torch; torch.zeros(1, device='cuda'); torch.cuda.synchronize()"], "same"),
        ("new torch process on another GPU", [PY, "-c", "import torch; torch.zeros(1, device='cuda'); torch.cuda.synchronize()"], OTHER),
        ("new torch process on this GPU, again", [PY, "-c", "import torch; torch.zeros(1, device='cuda'); torch.cuda.synchronize()"], "same")]


# --amd-smi: the amd-smi metric options one at a time (each twice), to find which one pauses the GPU
SMI = [(f"amd-smi metric {o}", ["amd-smi", "metric"] + ([o] if o else []), None)
       for o in ("", "--usage", "--mem-usage", "--clock", "--temperature", "--pcie", "--ecc", "--ecc-blocks", "--voltage",
                 "--fan", "--perf-level", "--xgmi-err", "--energy", "--violation", "--partition", "--base-board", "--gpu-board", "")]
GAP_S = 6.0
# --kfd: commands that may open /dev/kfd, several times each
OPEN_KFD = [PY, "-c", "import os; fd = os.open('/dev/kfd', os.O_RDWR); os.close(fd)"]
KFD = ([("amd-smi list --json", ["amd-smi", "list", "--json"], None)] * 4 + [("amd-smi process --json", ["amd-smi", "process", "--json"], None)] * 3
       + [("rocminfo", ["rocminfo"], None)] * 3 + [("open and close /dev/kfd", OPEN_KFD, None)] * 3
       + [("amd-smi list --json", ["amd-smi", "list", "--json"], None)] * 2)


def main():
    global CMDS, GAP_S
    if "--amd-smi" in sys.argv:
        CMDS, GAP_S = SMI, 2.7
    if "--kfd" in sys.argv:
        CMDS, GAP_S = KFD, 3.3
    if "--hold" in sys.argv:       # is the pause at the open or at the close? hold /dev/kfd open for 1.5 s in between
        hold = [PY, "-c", "import os, time; fd = os.open('/dev/kfd', os.O_RDWR); time.sleep(1.5); os.close(fd); time.sleep(1.0)"]
        CMDS, GAP_S = [("open /dev/kfd, hold 1.5 s, close, wait 1 s", hold, None)] * 4, 5.0
    mine = os.environ.get("HIP_VISIBLE_DEVICES", "0")
    log = []

    def driver():
        time.sleep(3.0)
        for name, cmd, gpu in CMDS:
            env = dict(os.environ)
            if gpu is not None:
                env["HIP_VISIBLE_DEVICES"] = mine if gpu == "same" else gpu
            t0 = time.time()
            try:
                subprocess.run(cmd, env=env, capture_output=True, timeout=60)
            except (FileNotFoundError, subprocess.TimeoutExpired) as e:
                name += f" ({type(e).__name__})"
            log.append((name, t0, time.time()))
            time.sleep(max(0.0, GAP_S - (time.time() - t0)))

    th = threading.Thread(target=driver)
    wall0 = time.time()
    th.start()
    r, _ = sf.measure(40, 100.0, 3.0 + GAP_S * len(CMDS) + 2.0)
    th.join()
    span = r["us"]
    wall = (time.time() - time.monotonic()) + r["host_ns"] / 1e9      # host time of each replay's end, on the wall clock
    med = np.median(span)
    periodic = (wall % 10 > 9.45) & (wall % 10 < 9.80)                   # the node's own 10 s event; not counted below
    print(f"spin kernel, {len(span)} replays of {med / 1e3:.2f} ms; commands and the replays more than 0.3 ms long while they ran:")
    used = np.zeros(len(span), bool)
    for name, a, b in log:
        s = (wall >= a - 0.05) & (wall <= b + 0.3) & (span - med > 300) & ~periodic
        used |= s
        ex = span[s] - med
        print(f"  {name:40s} ran {b - a:5.2f} s: {int(s.sum()):3d} long replays, {ex.sum() / 1e3:7.2f} ms lost in total, longest {ex.max() / 1e3 if s.any() else 0:.2f} ms"
              + (", at s after its start: " + ", ".join(f"{w - a:.2f}" for w in wall[s]) if s.any() else ""))
    rest = np.where((span - med > 300) & ~used & ~periodic)[0]
    print(f"  (the node's 10 s event, left out above: {int(((span - med > 300) & periodic).sum())} long replays at 9.45 to 9.80 s past the 10 s)")
    print("  long replays outside any command, at wall-clock second (mod 10): "
          + ", ".join(f"{wall[i] % 10:.2f} ({(span[i] - med) / 1e3:.2f} ms)" for i in rest))


if __name__ == "__main__":
    main()
