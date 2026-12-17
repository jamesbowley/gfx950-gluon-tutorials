"""Start-state experiment: each kernel timed from three starting states, long enough to know its own
steady level, so that every (discard, measure) setting can be scored against it (mres/start_state.py).

Conditions (one process per run; the kernel's per-tensor ring and, for the hot ones, a separate
gemm_pb ring as the heater, gemm_pb_bf16 for a BF16 kernel, are built and captured before the sampler starts):
  cold    the GPU idles until its socket temperature stops falling (up to COOL_MAX_S,
          stop_common.cool_down), then the kernel for its duration
  hot0    HEAT_S of gemm_pb (more than 3 warm-up time constants of about 40 s, so the start does
          not depend on what ran before), the kernel queued straight behind it, no idle
  hot60   HEAT_S of gemm_pb, synchronize, GAP_S idle, then the kernel
The kernel is replayed back to back as a graph of at least 4 ms with an event after every replay,
the 1 ms firmware sampler running throughout (IDLE_S idle before and after). Runs are shuffled
within each rep, so the coolant's slow wander is not tied to one condition or kernel.

    HIP_VISIBLE_DEVICES=1 python3 stop_startstate.py                    # ~4.5 h -> results/stop/startstate/
    HIP_VISIBLE_DEVICES=1 python3 stop_startstate.py --scale 0.05 --out /tmp/startstate_test
    python3 stop_startstate.py --summary
"""

import argparse
import glob
import os
import random
import time

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "startstate")
KERNELS = dict(gemm_pb=(300.0, 3), gemm_short=(180.0, 2), gemm_lp=(180.0, 2), read1g=(180.0, 2), read64=(300.0, 2),
               gemm_pb_bf16=(300.0, 3))
CONDITIONS = ["cold", "hot0", "hot60"]
HEATER = "gemm_pb"   # gemm_pb_bf16 for the _bf16 kernels (heater_of)
HEATER_SEED = 99
HEAT_S = 180.0
GAP_S = 60.0
IDLE_S = 1.0
COOL_MAX_S = 300.0
REF_S = 10.0     # the heater's last REF_S: its hot level


def heater_of(kernel):
    return HEATER + "_bf16" if kernel.endswith("_bf16") else HEATER


def _part(r, k):
    s = r["seg"] == k
    return dict(us=r["us"][s], end_s=r["end_s"][s], seg=r["seg"][s], t0_ns=r["t0_ns"], host_ns=r["host_ns"][s],
                replays=int(s.sum()))


def worker(spec):
    import torch
    from timing_common import boundary
    out, tag, cond, scale = spec["out"], spec["tag"], spec["condition"], spec["scale"]
    wall_proc = time.time()
    launchers, info = sc.build(spec["kernel"], seed=spec["seed"])
    g, n, t = sc.graph(launchers)
    meta = dict(spec, info=info, n=n, us_estimate=t)
    if cond != "cold":
        heater = heater_of(spec["kernel"])
        hl, hinfo = sc.build(heater, seed=HEATER_SEED)
        gh, nh, _ = sc.graph(hl)
        meta.update(heater=heater, heater_info=hinfo, n_heat=nh)
    torch.cuda.synchronize()
    T, heat_s, gap_s = spec["seconds"] * scale, HEAT_S * scale, GAP_S * scale
    heat = None
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(IDLE_S)
        wall_start = time.time()
        if cond == "cold":
            r = boundary.run(g, T)
        elif cond == "hot0":
            c = boundary.run_chain([(gh, heat_s), (g, T)])
            heat, r = _part(c, 0), _part(c, 1)
        else:
            heat = boundary.run(gh, heat_s)
            t_idle = time.monotonic_ns()
            time.sleep(gap_s)
            r = boundary.run(g, T)
            meta["idle_s"] = (r["t0_ns"] - t_idle) / 1e9
        wall_end = time.time()
        time.sleep(IDLE_S)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    if heat is not None:
        sc.save_replays(out, tag, heat, rec.t_ref_ns, name="heat")
    meta.update(replays=r["replays"], us=float(r["us"].mean() / n), wall_proc=wall_proc, wall_start=wall_start,
                wall_end=wall_end, env=sc.environment())
    sc.save_json(os.path.join(out, tag + ".json"), meta)


def describe(m):
    cool = f", cooled {m['cooling']['cool_s']:.0f} s to {m['cooling']['end_c']:.1f} C" if m.get("cooling") else ""
    idle = f", idle {m['idle_s']:.2f} s" if "idle_s" in m else ""
    return f"{m['kernel']} {m['condition']} r{m['rep']}: {m['replays']} replays, {m['us']:.3f} us{idle}{cool}"


def specs_for(kernels, reps_scale, scale):
    specs = []
    reps = max(KERNELS[k][1] for k in kernels)
    for rep in range(reps):
        block = [dict(tag=f"{k}_{c}_r{rep}", kernel=k, condition=c, rep=rep, seed=rep,
                      seconds=KERNELS[k][0], scale=scale, cool=c == "cold")
                 for k in kernels for c in CONDITIONS if rep < max(1, round(KERNELS[k][1] * reps_scale))]
        random.Random(7919 + rep).shuffle(block)
        specs += block
    return specs


# ---------------------------------------------------------------------------------------
# summary (the full analysis is mres/start_state.py)
# ---------------------------------------------------------------------------------------
def run_row(out, tag):
    m, r = sc.load_replays(out, tag)
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    ref = sc.steady(r)
    t0 = r["start_s"][0]
    row = dict(tag=tag, kernel=m["kernel"], condition=m["condition"], rep=m["rep"], T=sc.duration(r), ref=ref,
               offsets=sc.offsets(r, ref), settle_05=sc.settling_time(r, ref, 0.5),
               settle_025=sc.settling_time(r, ref, 0.25), idle_s=m.get("idle_s", float("nan")),
               start=sc.pm_between(p, t0, t0 + 1.0), early=sc.pm_between(p, t0 + 2.0, t0 + 10.0),
               late=sc.pm_between(p, t0 + sc.duration(r) - sc.STEADY_S, t0 + sc.duration(r)))
    if m["condition"] != "cold":
        _, h = sc.load_replays(out, tag, "heat")
        nh = m["n_heat"]
        hT = sc.duration(h)
        s = (h["start_s"] - h["start_s"][0]) >= hT - REF_S
        row["heat_us"] = float(h["span_us"][s].sum() / (s.sum() * nh))
    return row


def summary(out):
    tags = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(out, "*.json")) if "summary" not in f)
    rows = [run_row(out, t) for t in tags]
    L = ["# Start-state runs", "",
         "Per run: steady = mean over the last 60 s; offsets = mean over 50 ms-1 s, 1-10 s, 10-60 s against it; "
         "settling = end of the last 1 s bin outside 0.5% (0.25%) of steady; socket C and PPT (fraction of firmware "
         "ticks at the power limit) over the first second, 2-10 s and the steady window.", ""]
    L += sc.md_table(["run", "s", "steady us", "50ms-1s %", "1-10s %", "10-60s %", "settle 0.5% s", "settle 0.25% s",
                      "idle s", "socket C start / 2-10 s / steady", "PPT 2-10 s / steady", "W steady"],
                     [[r["tag"], f"{r['T']:.0f}", sc.fmt(r["ref"], ".3f")] + [sc.fmt(x, "+.2f") for x in r["offsets"]]
                      + [sc.fmt(r["settle_05"], ".0f"), sc.fmt(r["settle_025"], ".0f"), sc.fmt(r["idle_s"], ".2f"),
                         " / ".join(sc.fmt(r[w].get("socket_c"), ".1f") for w in ("start", "early", "late")),
                         " / ".join(sc.fmt(r[w].get("ppt"), ".2f") for w in ("early", "late")),
                         sc.fmt(r["late"].get("socket_w"), ".0f")] for r in rows])
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    print(txt)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default=",".join(KERNELS))
    ap.add_argument("--reps-scale", type=float, default=1.0, help="multiplies each kernel's rep count (dry runs)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the durations, the gap and the cooling limit")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    kernels = a.kernels.split(",")
    for k in kernels:
        assert k in KERNELS, k
    specs = specs_for(kernels, a.reps_scale, a.scale)
    sc.run_specs(__file__, specs, a.out, cool_max_s=COOL_MAX_S * a.scale, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
