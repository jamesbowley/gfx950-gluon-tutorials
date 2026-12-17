"""Is do_bench's slow mode on the 62 MiB read a property of where the buffers land, and of its writing flush?

In the known-change test (blog_naive.py --known-change) some fresh processes timed the 62 MiB read 20 to 50%
slower than others with do_bench and do_bench_proton, while methods without a flush did not. Per process here:
BUFFERS separately allocated read buffers of each size, all alive at once. In shuffled order, each buffer is timed
REPS times with triton.testing.do_bench as shipped (zero: its 256 MiB cache.zero_() before every call) and with
that flush replaced by a 512 MiB read (read; blog_dobench.flush_as). Each call's mean, median, min and max are
recorded with the read buffer's address and the address of the scratch buffer do_bench allocates.

If a buffer is consistently slow or fast across its repeats while buffers differ, the slow mode follows the
allocation; if it disappears with the read flush, it needs the write.

    ROCR_VISIBLE_DEVICES=6 python3 blog_flush_placement.py --procs 4 --out results/blog/flush_placement_dec17
    python3 blog_flush_placement.py --summary --out results/blog/flush_placement_dec17
"""

import argparse
import glob
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

import stop_common as sc

SIZES_MIB = (62, 64)
FLUSHES = ("zero", "read")
SLOW = 1.15   # a call is slow if its mean exceeds this multiple of the median call for its size and flush


def worker(out, proc, buffers, reps):
    import torch
    import triton
    import triton.testing as tt
    from blog_dobench import flush_as
    from timing_common import kernels, rotation

    driver = triton.runtime.driver.active
    scratch = []
    allocate = driver.get_empty_cache_for_benchmark

    def logged():
        cache = allocate()
        scratch.append(int(cache.data_ptr()))
        return cache
    driver.get_empty_cache_for_benchmark = logged

    bufs = []
    for size in SIZES_MIB:
        spec = dict(sc.KERNELS["read64"], nbytes=size * sc.MIB)
        for b in range(buffers):
            torch.manual_seed(1009 * b + size)
            t = {name: (rotation.fill(name, shape, dtype, "randn") if filled
                        else torch.empty(shape, device="cuda", dtype=dtype))
                 for name, (shape, dtype, filled) in rotation.tensors_of(spec).items()}
            launch, _, info = rotation.launch_of(spec, t)
            bufs.append(dict(size=size, buffer=b, launch=launch, tensors=t, x_ptr=int(t["x"].data_ptr())))
    read_launch, _, _ = kernels.make_read(sc.FLUSH_BYTES)
    torch.cuda.synchronize()

    t_end = time.monotonic() + 5
    while time.monotonic() < t_end:
        tt.do_bench(bufs[0]["launch"], return_mode="all")

    rng = random.Random(proc)
    calls = []
    for rep in range(reps):
        order = [(i, how) for i in range(len(bufs)) for how in FLUSHES]
        rng.shuffle(order)
        for i, how in order:
            with flush_as(how, read_launch):
                ms = np.asarray(tt.do_bench(bufs[i]["launch"], return_mode="all"), dtype=np.float64) * 1e3
            calls.append(dict(rep=rep, size=bufs[i]["size"], buffer=bufs[i]["buffer"], flush=how,
                              x_ptr=bufs[i]["x_ptr"], scratch_ptr=scratch[-1], mean_us=float(ms.mean()),
                              median_us=float(np.median(ms)), min_us=float(ms.min()), max_us=float(ms.max()),
                              samples=int(len(ms))))
    sc.save_json(os.path.join(out, f"proc{proc}.json"),
                 dict(proc=proc, buffers=buffers, reps=reps, env=sc.environment(), calls=calls))


def summary(out):
    L = ["# do_bench's slow mode on the 62 MiB read: allocation and flush (MI355X)", "", __doc__.split("\n\n")[1], ""]
    res = {}
    for path in sorted(glob.glob(os.path.join(out, "proc*.json"))):
        d = json.load(open(path))
        calls = d["calls"]
        L += [f"## Process {d['proc']} ({d['env'].get('bdf')})", ""]
        rows = []
        for size in SIZES_MIB:
            for how in FLUSHES:
                sel = [c for c in calls if c["size"] == size and c["flush"] == how]
                med = float(np.median([c["mean_us"] for c in sel]))
                per = {}
                for c in sel:
                    per.setdefault(c["buffer"], []).append(c["mean_us"])
                slow_calls = sum(c["mean_us"] > SLOW * med for c in sel)
                always = sum(all(v > SLOW * med for v in vs) for vs in per.values())
                mixed = sum(any(v > SLOW * med for v in vs) and not all(v > SLOW * med for v in vs) for vs in per.values())
                res.setdefault(str(d["proc"]), {})[f"{size}_{how}"] = dict(
                    median_us=med, slow_calls=slow_calls, calls=len(sel), buffers_always_slow=always,
                    buffers_sometimes_slow=mixed, per_buffer_us=per)
                rows.append([f"{size} MiB", how, f"{med:.2f}", f"{slow_calls}/{len(sel)}", f"{always}/{len(per)}",
                             f"{mixed}/{len(per)}",
                             " ".join(f"{np.mean(v):.1f}" for _, v in sorted(per.items()))])
        L += sc.md_table(["size", "flush", "median us", "slow calls", "buffers slow every time",
                          "buffers slow sometimes", "mean us per buffer"], rows) + [""]
        scratch = sorted({c["scratch_ptr"] for c in calls})
        L += [f"Scratch buffer addresses seen: {', '.join(hex(s) for s in scratch)}", ""]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--buffers", type=int, default=12)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--idle-s", type=float, default=30.0)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    if a.worker is not None:
        worker(a.out, a.worker, a.buffers, a.reps)
        return
    if not a.summary:
        os.makedirs(a.out, exist_ok=True)
        for p in range(a.procs):
            if os.path.exists(os.path.join(a.out, f"proc{p}.json")):
                continue
            time.sleep(a.idle_s)
            print(f"process {p}", flush=True)
            subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", str(p), "--out", a.out,
                            "--buffers", str(a.buffers), "--reps", str(a.reps)], cwd=sc.HERE, check=True)
    summary(a.out)


if __name__ == "__main__":
    main()
