"""Build-up of the .cg residue in L2 after L2 was refilled with ordinary lines.

One 64 MiB buffer read with .cg loads by N programs (one 16 KiB load per program per step). A 512 MiB
default-hint read refills L2, then the read's graph is replayed in small chunks; between chunks the
firmware's DRAM counter is read, giving how much of each 64 MiB read was served from cache, against the
number of passes since the refill.

    HIP_VISIBLE_DEVICES=5 python3 nt_buildup.py 16 256 4096
    HIP_VISIBLE_DEVICES=5 python3 nt_buildup.py --continuous 1 16 4096     # no pauses, 1 buffer; stalls marked
    HIP_VISIBLE_DEVICES=5 python3 nt_buildup.py --trigger 1 16             # the same, with a new process started on another GPU 2 s in
"""
import sys
import time

import numpy as np
import torch

import nt_residue as nr
import stop_common as sc
import stop_longsets as sl


def run(nprog, bdf):
    n_elem = 64 * sc.MIB // 4
    x = torch.randn(n_elem, device="cuda")
    out = torch.empty(nprog, device="cuda")
    f = lambda: sl.read_gen_kernel[(nprog,)](x, out, n_elem, BLOCK=4096, UNROLL=1, NPROG=nprog, CACHE=".cg", num_warps=4)
    f()
    torch.cuda.synchronize()
    g, n, t = sc.graph([f])
    torch.cuda.synchronize()
    nr.flush(sc.FLUSH_BYTES)
    time.sleep(0.05)
    rows, passes = [], 0
    prev = nr.dram(bdf)
    for i in range(140):
        k = 3 if i < 60 else 30
        for _ in range(k):
            g.replay()
        torch.cuda.synchronize()
        time.sleep(0.004)
        cur = nr.dram(bdf)
        rows.append((passes, passes + k * n, 64 * (1 - nr.hbm_bytes(prev, cur) / (k * n * n_elem * 4))))
        passes += k * n
        prev = cur
    r = np.array(rows)
    print(f"{nprog} programs ({t:.1f} us per read): MiB of each 64 MiB read served from cache, by passes since the refill")
    for a, b in ((0, 3), (3, 8), (8, 16), (16, 30), (30, 60), (60, 70), (70, 100), (100, 140)):
        print(f"   passes {int(r[a, 0]):7d} to {int(r[b - 1, 1]):7d}: {r[a:b, 2].mean():5.1f} MiB")


def run_continuous(nprog, bdf, seconds=24.0, sets=1, trigger_s=None):
    """The same without pauses: the graph is replayed back to back for `seconds` after the refill, with an event after
    every replay; a thread reads the firmware counter every 20 ms. Prints the MiB served from cache per read in 0.5 s
    bins and the times of the stalls (replays more than 5% long)."""
    import threading
    from timing_common import boundary
    n_elem = 64 * sc.MIB // 4
    fs = []
    for s in range(sets):
        x = torch.randn(n_elem, device="cuda")
        out = torch.empty(nprog, device="cuda")
        fs.append(lambda x=x, out=out: sl.read_gen_kernel[(nprog,)](x, out, n_elem, BLOCK=4096, UNROLL=1, NPROG=nprog,
                                                                    CACHE=".cg", num_warps=4))
    fs[0]()
    torch.cuda.synchronize()
    g, n, t = sc.graph(fs)
    torch.cuda.synchronize()
    if trigger_s is not None:
        # the periodic stall comes at about 9.6 s past each 10 s of wall clock: start at 1.6 s past, so it is 8 s away
        while not 1.5 < time.time() % 10 < 1.7:
            time.sleep(0.02)
    nr.flush(sc.FLUSH_BYTES)
    samples, stop = [], threading.Event()

    def sample():
        while not stop.is_set():
            samples.append((time.monotonic_ns(), nr.dram(bdf)))
            time.sleep(0.02)

    th = threading.Thread(target=sample)
    th.start()
    trig = []
    if trigger_s is not None:
        # a new process that initialises torch on another GPU: it pauses this GPU a few times (nt_stall_probe.py)
        import os
        import subprocess

        def fire():
            time.sleep(trigger_s)
            env = dict(os.environ, HIP_VISIBLE_DEVICES="7")
            a = time.monotonic_ns()
            cmd = [sys.executable, "-c", "import torch; torch.zeros(1, device='cuda'); torch.cuda.synchronize()"]
            if os.environ.get("NT_TRIGGER") == "kfd":     # a process that only opens and closes /dev/kfd, then exits
                cmd = [sys.executable, "-c", "import os; os.close(os.open('/dev/kfd', os.O_RDWR))"]
            subprocess.run(cmd, env=env, capture_output=True)
            trig.append((a, time.monotonic_ns()))

        threading.Thread(target=fire).start()
    r = boundary.run(g, seconds)
    torch.cuda.synchronize()
    time.sleep(0.05)
    stop.set()
    th.join()
    host = (r["host_ns"] - r["t0_ns"]) / 1e9
    span = r["us"]
    med = np.median(span[len(span) // 2:])
    slow = host[span > 1.05 * med]
    # before the residue is in place every replay is slower; the last of that unbroken run of slow replays is the jump
    gaps = np.where(np.diff(slow) > 0.5)[0]
    jump = float(slow[gaps[0]]) if len(gaps) else float("nan")
    stalls = slow[gaps[0] + 1:] if len(gaps) else slow[:0]
    ts = np.array([(a - r["t0_ns"]) / 1e9 for a, _ in samples])
    before = span[(host > 0.2) & (host < jump - 0.2)].mean() / n if jump > 0.6 else float("nan")
    after = np.median(span[host > jump + 0.5]) / n if np.isfinite(jump) else float("nan")
    print(f"{nprog} programs, {sets} buffer(s), continuous: replays are slow until {jump:.2f} s ({before:.3f} us per read before, "
          f"{after:.3f} after: {100 * (before / after - 1):+.1f}%); single slow replays (the 10 s stall) after that at s "
          f"{np.round(stalls, 2).tolist()}")
    if trig:
        print(f"   the triggering process ran from {(trig[0][0] - r['t0_ns']) / 1e9:.2f} to {(trig[0][1] - r['t0_ns']) / 1e9:.2f} s")
    line = []
    for a in np.arange(0, seconds - 0.5, 0.5):
        i, j = np.searchsorted(ts, a), np.searchsorted(ts, a + 0.5) - 1
        if j <= i:
            continue
        disp = ((host >= ts[i]) & (host < ts[j])).sum() * n
        mib = 64 * (1 - nr.hbm_bytes(samples[i][1], samples[j][1]) / (disp * n_elem * 4)) if disp else float("nan")
        line.append(f"{a:.1f}s:{mib:.1f}")
    print("   MiB from cache per read, 0.5 s bins: " + "  ".join(line))


def run_refill(bdf, mib=16, nprog=256, seconds=14.0):
    """Where does a kernel refetch L2-resident data from after L2 is emptied? One `mib` MiB buffer read with default
    loads back to back (it fits in L2, so no HBM traffic); every 3 s a process opens /dev/kfd and exits, which pauses the
    GPU and empties L2. Prints, per pause: the HBM MiB in the 100 ms after it against the 100 ms before, and how slow
    the replays after it were."""
    import os
    import subprocess
    import threading
    from timing_common import boundary
    n_elem = mib * sc.MIB // 4
    x = torch.randn(n_elem, device="cuda")
    out = torch.empty(nprog, device="cuda")
    f = lambda: sl.read_gen_kernel[(nprog,)](x, out, n_elem, BLOCK=4096, UNROLL=1, NPROG=nprog, CACHE="", num_warps=4)
    f()
    torch.cuda.synchronize()
    g, n, t = sc.graph([f])
    torch.cuda.synchronize()
    samples, stop = [], threading.Event()

    def sample():
        while not stop.is_set():
            samples.append((time.monotonic_ns(), nr.dram(bdf)))
            time.sleep(0.004)

    def fire():
        for _ in range(4):
            time.sleep(3.0)
            subprocess.run([sys.executable, "-c", "import os; os.close(os.open('/dev/kfd', os.O_RDWR))"], capture_output=True)

    th = threading.Thread(target=sample)
    th.start()
    threading.Thread(target=fire).start()
    r = boundary.run(g, seconds)
    torch.cuda.synchronize()
    time.sleep(0.2)
    stop.set()
    th.join()
    host = (r["host_ns"] - r["t0_ns"]) / 1e9
    span = r["us"]
    med = np.median(span)
    ts = np.array([(a - r["t0_ns"]) / 1e9 for a, _ in samples])
    rate = lambda a, b: nr.hbm_bytes(samples[np.searchsorted(ts, a)][1], samples[np.searchsorted(ts, b)][1]) / sc.MIB
    print(f"{mib} MiB buffer, default loads, {nprog} programs: {t:.2f} us per read ({n} reads per {med / 1e3:.2f} ms replay); "
          f"HBM traffic over the whole run {rate(0.5, seconds - 0.5) / (seconds - 1):.1f} MiB per s")
    for i in np.where(span - med > 400)[0]:
        c = host[i]
        if c < 1 or c > seconds - 1:
            continue
        after = [100 * (span[i + k] / med - 1) for k in (1, 2, 3)]
        print(f"   pause at {c:.2f} s ({(span[i] - med) / 1e3:.2f} ms): HBM MiB in the 100 ms before {rate(c - 0.11, c - 0.01):.2f}, in the 100 ms after "
              f"{rate(c - 0.01, c + 0.09):.2f}; next three replays {after[0]:+.1f}%, {after[1]:+.1f}%, {after[2]:+.1f}% "
              f"({sum(a for a in after) / 100 * med / 1e3:+.3f} ms)")


if __name__ == "__main__":
    bdf = sc.visible_bdf()
    args = sys.argv[1:]
    if args and args[0] == "--refill":
        for m in args[1:]:
            run_refill(bdf, mib=int(m))
        sys.exit()
    if args and args[0] in ("--continuous", "--trigger"):
        sets = int(args[1])
        for p in args[2:]:
            run_continuous(int(p), bdf, sets=sets, trigger_s=2.0 if args[0] == "--trigger" else None, seconds=14.0 if args[0] == "--trigger" else 24.0)
    else:
        for p in args:
            run(int(p), bdf)
