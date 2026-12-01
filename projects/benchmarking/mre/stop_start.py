"""Start-state validation: each kernel run from an idle-cold GPU or straight after the previous run.

One process per run, as in stop_long: the kernel's rotating sets (seed 0) are built, a graph of at
least 4 ms is captured and replayed back to back for the kernel's duration with an event after
every replay, the 1 ms firmware sampler running throughout (1 s idle before and after).
- --mode cold: before every run the GPU idles until its socket temperature stops falling (up to
  5 min, stop_common.cool_down);
- --mode b2b: no wait; each process starts as soon as the previous one ends.
--procs rounds, each over every kernel in an order shuffled per GPU and round. Several GPUs can run
at once into one --out (one instance each); the tags carry the mode and the GPU's PCI bus. The
JSON records wall_start and wall_end (time.time() around the timed replays), from which
stop_bounds derives the idle gap and the preceding kernel, and stop_shifts matches the node log.

    HIP_VISIBLE_DEVICES=4 python3 stop_start.py --mode cold --procs 4 --out results/stop/start/alone
    HIP_VISIBLE_DEVICES=4 python3 stop_start.py --mode b2b --procs 4 --out results/stop/start/alone
    HIP_VISIBLE_DEVICES=4 python3 stop_start.py --mode cold --seconds 1800 --kernels read64 --out results/stop/long1800
    python3 stop_bounds.py start/alone start/busy                # analysis
"""

import argparse
import os
import random
import time
import zlib

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "start")
SECONDS = dict(gemm_pb=300.0, gemm_short_pb=300.0, skinny64_nt=300.0, read64=300.0, skinny64=180.0,
               gemm_short=120.0, gemm_lp=120.0, read1g=120.0)
IDLE_S = 1.0
COOL_MAX_S = 300.0


def worker(spec):
    import torch
    from timing_common import boundary
    wall_proc = time.time()
    launchers, info = sc.build(spec["kernel"], seed=0)
    g, n, t = sc.graph(launchers)
    torch.cuda.synchronize()
    out, tag = spec["out"], spec["tag"]
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(IDLE_S)
        wall_start = time.time()
        r = boundary.run(g, spec["seconds"])
        wall_end = time.time()
        time.sleep(IDLE_S)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, info=info, n=n, replays=r["replays"], us_estimate=t, us=float(r["us"].mean() / n),
                      wall_proc=wall_proc, wall_start=wall_start, wall_end=wall_end, env=sc.environment()))


def describe(m):
    gap = f", built in {m['wall_start'] - m['wall_proc']:.1f} s"
    cool = f", cooled {m['cooling']['cool_s']:.0f} s to {m['cooling']['end_c']:.1f} C" if m.get("cooling") else ""
    return f"{m['kernel']} {m['mode']} p{m['round']}: {m['replays']} replays, {m['us']:.3f} us per dispatch{gap}{cool}"


def specs_for(mode, procs, kernels, seconds, scale, bdf):
    bus = bdf.split(":")[1]
    specs = []
    for p in range(procs):
        block = [dict(tag=f"{k}_{mode}_b{bus}_p{p}", kernel=k, mode=mode, round=p, bus=bus,
                      seconds=(seconds or SECONDS[k]) * scale, cool=mode == "cold") for k in kernels]
        random.Random(zlib.crc32(f"{bus}-{p}".encode())).shuffle(block)
        specs += block
    return specs


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cold", "b2b"], required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--kernels", default=",".join(SECONDS))
    ap.add_argument("--seconds", type=float, default=None, help="every kernel's duration (default: SECONDS)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the durations and the cooling limit")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    kernels = a.kernels.split(",")
    for k in kernels:
        assert k in sc.KERNELS, k
    specs = specs_for(a.mode, a.procs, kernels, a.seconds, a.scale, sc.visible_bdf())
    sc.run_specs(__file__, specs, a.out, cool_max_s=COOL_MAX_S * a.scale, describe=describe)


if __name__ == "__main__":
    main()
