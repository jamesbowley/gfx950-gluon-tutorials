"""Stage 1 of stopping_method.md: one allocation per kernel, timed in several long cold repeats.

One process per kernel: the kernel's rotating sets (seed 0) are built and a graph of at least 4 ms
is captured once; then, --reps times, the GPU idles until its socket temperature stops falling (up
to 300 s, stop_common.cool_down) and the graph is replayed back to back for --seconds with an event
after every replay, the 1 ms firmware sampler running throughout (1 s idle before and after). So
the repeats differ only in time and heating, never in where the buffers are.

Files per repeat i: <kernel>_p<proc>_r<i>.json, _replays.npz, _pm.npz (a sampler per repeat: it
keeps its raw tables in memory). <kernel>_p<proc>.json is written last; a process without it is run
again from the start (all its repeat files are deleted first).

    HIP_VISIBLE_DEVICES=4 python3 stop_repeat.py                       # 6 kernels x 5 x 900 s, about 10 h
    HIP_VISIBLE_DEVICES=4 python3 stop_repeat.py --kernels gemm_pb,read64 --reps 2 --seconds 10 --scale 0.05 --out /tmp/rep
    python3 stop_story.py                                              # figures (reads results/stop/repeat)
"""

import argparse
import os
import time

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "repeat")
KERNELS = ["gemm_pb", "gemm_short_pb", "skinny64_nt", "read64", "read1g", "gemm_short"]
REPS = 5
SECONDS = 900.0
IDLE_S = 1.0
COOL_MAX_S = 300.0


def worker(spec):
    import torch
    from timing_common import boundary
    out, tag = spec["out"], spec["tag"]
    wall_proc = time.time()
    launchers, info = sc.build(spec["kernel"], seed=0)
    g, n, t = sc.graph(launchers)
    torch.cuda.synchronize()
    reps = []
    for i in range(spec["reps"]):
        rtag = f"{tag}_r{i}"
        cooling = sc.cool_down(spec["bdf"], max_s=COOL_MAX_S * spec["scale"])
        with sc.Recording(out, rtag, spec["bdf"]) as rec:
            time.sleep(IDLE_S)
            wall_start = time.time()
            r = boundary.run(g, spec["seconds"])
            wall_end = time.time()
            time.sleep(IDLE_S)
        sc.save_replays(out, rtag, r, rec.t_ref_ns)
        m = dict(spec, tag=rtag, rep=i, mode="cold", cooling=cooling, info=info, n=n, replays=r["replays"],
                 us_estimate=t, us=float(r["us"].mean() / n), wall_proc=wall_proc, wall_start=wall_start,
                 wall_end=wall_end, env=sc.environment())
        sc.save_json(os.path.join(out, rtag + ".json"), m)
        reps.append(dict(tag=rtag, us=m["us"], replays=m["replays"], cooling=cooling))
        print(f"  {rtag}: {m['us']:.3f} us per dispatch, cooled {cooling['cool_s']:.0f} s to {cooling['end_c']:.1f} C",
              flush=True)
    sc.save_json(os.path.join(out, tag + ".json"), dict(spec, info=info, n=n, repeats=reps, env=sc.environment()))


def describe(m):
    return f"{m['kernel']} p{m['proc']}: " + ", ".join(f"{r['us']:.3f}" for r in m["repeats"]) + " us per dispatch"


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default=",".join(KERNELS))
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--proc", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the cooling limit")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    kernels = a.kernels.split(",")
    for k in kernels:
        assert k in sc.KERNELS, k
    specs = [dict(tag=f"{k}_p{a.proc}", kernel=k, proc=a.proc, reps=a.reps, seconds=a.seconds, scale=a.scale)
             for k in kernels]
    sc.run_specs(__file__, specs, a.out, describe=describe)


if __name__ == "__main__":
    main()
