"""nvbench's cold mode on MI355X: every sample is one launch, timed on its own.

One sample, in the order of nvbench's measure_cold (nvbench/detail/measure_cold.cuh), except that
the cache flush is a read instead of nvbench's L2-sized memset:

  flush     read_kernel over F bytes with ordinary cached loads. A read, so the previous sample's
            dirty output is written back here and not by the timed kernel; F >= 512 MiB so the
            256 MiB Infinity Cache is cleared as well (data read twice survives up to ~512 MiB of
            other traffic, cache_rotating_buffers.md). F = 0: no flush.
  sync      torch.cuda.synchronize()
  block     timing_common.blocker: a spinning kernel holds the stream
  timed     start event, one launch, stop event (default events, as nvbench's cudaEvent pair)
  release   the host sets the flag; synchronize; elapsed_time is the sample

One untimed warm-up sample first. The same buffers every sample (nvbench has no rotating sets).
The 1 ms firmware sampler runs throughout (stop_common.Recording).

Runs (one process each, stop_common.run_specs, resumable; cooled before each run):
  cold_<k>_r<i>      kernel k with a 1 GiB flush for 60 s (gemm_pb x 6, gemm_lp x 3)
  preheat_r<i>       30 s of gemm_pb graph replays (rotating sets, back to back), then straight
                     into the cold loop for 60 s (x 3)
  sweep_r<i>         flush sizes 0, 4 MiB (nvbench's size: HIP's L2_cache_size), 256 MiB, 512 MiB
                     and 1 GiB in shuffled 5 s blocks, 4 of each, after a 5 s warm block (x 3)
  empty              the empty kernel (grid 1) instead of the GEMM: the event pair's floor
  trace              the gemm_pb cold run for 20 s under rocprofv3 --kernel-trace: the kernel's
                     own duration against the event bracket

    HIP_VISIBLE_DEVICES=4 python3 nvb_cold.py               # every run above
    HIP_VISIBLE_DEVICES=4 python3 nvb_cold.py --scale 0.05 --cool-max 0 --out /tmp/nvb_test   # dry run
    python3 nvb_cold.py --summary                           # -> nvb_cold/summary.md, nvb_cold.png

The steady-state reference is stop_long.py --out results/stop/nvb_cold/steady (logs/chain_nvb.sh).
"""

import argparse
import csv
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "nvb_cold")
STEADY_OUT = os.path.join(OUT, "steady")
MIB = sc.MIB
FLUSH_MIB = 1024
SWEEP_MIB = [0, 4, 256, 512, 1024]
SWEEP_BLOCK_S = 5.0
SWEEP_ROUNDS = 4
COLD_S = 60.0
PREHEAT_S = 30.0
EMPTY_S = 10.0
TRACE_S = 20.0
IDLE_S = 1.0
COOL_MAX_S = 300.0
NV_MIN_SAMPLES = 10
NV_MIN_TIME_S = 0.5
NV_MAX_NOISE = 0.005
NV_TIMEOUT_S = 15.0


# ---------------------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------------------
def make_kernel(name, seed):
    """One set of buffers of kernel `name` (checked): (launch, info)."""
    import torch
    from timing_common import kernels
    torch.manual_seed(1000 * seed)
    if name == "empty":
        launch, check, info = kernels.make_empty(1)
    else:
        s = sc.KERNELS[name]
        launch, check, info = kernels.make_skinny(s["K"], M=s["M"], N=s["N"], tile=s["tile"])
    check()
    return launch, {k: v for k, v in info.items() if k != "tensors"}, info["tensors"]


class Flushes:
    """Read flushes of each size in MiB, all over the start of one buffer of the largest size."""

    def __init__(self, sizes):
        import torch
        from timing_common import kernels
        big = max(sizes)
        self.x = torch.randn(big * MIB // 4, device="cuda", dtype=torch.float32) if big else None
        self.f = {0: None}
        for m in sizes:
            if m:
                self.f[m] = kernels.make_read(m * MIB, x=self.x[:m * MIB // 4])[0]
        for f in self.f.values():
            if f:
                f()
        torch.cuda.synchronize()


def cold_loop(launch, flush, blk, seconds, t_ref_ns, rec):
    """Samples for `seconds` of host time; appends to rec (lists)."""
    import torch
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t_stop = time.monotonic_ns() + int(seconds * 1e9)
    while time.monotonic_ns() < t_stop:
        if flush:
            flush()
        torch.cuda.synchronize()
        h0 = time.monotonic_ns()
        blk.block()
        e0.record()
        launch()
        e1.record()
        blk.release()
        torch.cuda.synchronize()
        h1 = time.monotonic_ns()
        rec["us"].append(e0.elapsed_time(e1) * 1e3)
        rec["h0_s"].append((h0 - t_ref_ns) / 1e9)
        rec["h1_s"].append((h1 - t_ref_ns) / 1e9)
        rec["spin"].append(int(blk.status.item()))


def warm_up(launch, flush, blk):
    """nvbench's untimed warm-up run: one sample, not recorded."""
    import torch
    if flush:
        flush()
    torch.cuda.synchronize()
    blk.block()
    launch()
    blk.release()
    torch.cuda.synchronize()


def measure(spec):
    import torch
    from timing_common import boundary
    from timing_common.blocker import Blocker
    out, tag, k = spec["out"], spec["tag"], spec.get("scale", 1.0)
    launch, info, _keep = make_kernel(spec["kernel"], spec["rep"])
    sizes = SWEEP_MIB if spec["kind"] == "sweep" else [spec["flush_mib"]]
    fl = Flushes(sizes)
    pre = None
    if spec["kind"] == "preheat":
        pre_l, _ = sc.build("gemm_pb", seed=1000 + spec["rep"])
        pre = sc.graph(pre_l)
    blk = Blocker()
    blk.block()
    blk.release()
    torch.cuda.synchronize()
    rec = dict(us=[], h0_s=[], h1_s=[], spin=[], flush_mib=[], block=[])
    meta = dict(spec, info=info)

    def run(flush_mib, seconds, block, t_ref):
        n0 = len(rec["us"])
        cold_loop(launch, fl.f[flush_mib], blk, seconds, t_ref, rec)
        rec["flush_mib"] += [flush_mib] * (len(rec["us"]) - n0)
        rec["block"] += [block] * (len(rec["us"]) - n0)

    with sc.Recording(out, tag, spec["bdf"]) as r:
        time.sleep(IDLE_S)
        if pre is not None:
            g, n, _ = pre
            rp = boundary.run(g, PREHEAT_S * k)
            meta.update(preheat_n=n, preheat_replays=rp["replays"])
        if spec["kind"] == "sweep":
            warm_up(launch, fl.f[FLUSH_MIB], blk)
            run(FLUSH_MIB, SWEEP_BLOCK_S * k, -1, r.t_ref_ns)
            order = []
            rng = random.Random(4321 + spec["rep"])
            for _ in range(SWEEP_ROUNDS):
                o = list(SWEEP_MIB)
                rng.shuffle(o)
                order += o
            for b, m in enumerate(order):
                run(m, SWEEP_BLOCK_S * k, b, r.t_ref_ns)
            meta["order_mib"] = order
        else:
            warm_up(launch, fl.f[spec["flush_mib"]], blk)
            run(spec["flush_mib"], spec["seconds"] * k, 0, r.t_ref_ns)
        time.sleep(IDLE_S)
    if pre is not None:
        sc.save_replays(out, tag, rp, r.t_ref_ns, name="preheat")
    np.savez_compressed(os.path.join(out, tag + "_samples.npz"),
                        us=np.array(rec["us"]), h0_s=np.array(rec["h0_s"]), h1_s=np.array(rec["h1_s"]),
                        spin=np.array(rec["spin"], dtype=np.int32), flush_mib=np.array(rec["flush_mib"], dtype=np.int32),
                        block=np.array(rec["block"], dtype=np.int16))
    us = np.array(rec["us"])
    meta.update(samples=len(us), us=float(us.mean()), timeouts=int((np.array(rec["spin"]) >= blk.max_iter).sum()),
                env=sc.environment())
    return meta


def traced(spec):
    """Run measure() under rocprofv3 --kernel-trace; the timed kernel's trace durations, aligned with
    the samples, go to <tag>_trace.npz."""
    out, tag = spec["out"], spec["tag"]
    tdir = os.path.join(out, tag + "_rocprof")
    shutil.rmtree(tdir, ignore_errors=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    env["NVB_TRACED"] = "1"
    cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", tdir, "-o", tag, "--",
           sys.executable, os.path.abspath(__file__), "--worker", json.dumps(spec)]
    p = subprocess.run(cmd, env=env, cwd=sc.HERE)
    if p.returncode:
        raise SystemExit(f"traced run failed ({p.returncode})")
    meta = json.load(open(os.path.join(out, tag + "_meta.json")))
    path = glob.glob(os.path.join(tdir, "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
    name = meta["info"]["name"]
    recs = sorted((int(r["Dispatch_Id"]), int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
                  for r in csv.DictReader(open(path)) if name in r["Kernel_Name"])
    n = meta["samples"]
    # check() and the warm-up sample come before the n timed dispatches
    assert len(recs) == n + 2, (len(recs), n)
    a = np.array(recs[2:], dtype=np.int64)
    np.savez_compressed(os.path.join(out, tag + "_trace.npz"), us=(a[:, 2] - a[:, 1]) / 1e3)
    shutil.rmtree(tdir)
    os.remove(os.path.join(out, tag + "_meta.json"))
    sc.save_json(os.path.join(out, tag + ".json"), dict(meta, traced=True))


def worker(spec):
    if spec.get("trace") and os.environ.get("NVB_TRACED") != "1":
        return traced(spec)
    meta = measure(spec)
    name = "_meta.json" if spec.get("trace") else ".json"
    sc.save_json(os.path.join(spec["out"], spec["tag"] + name), meta)


def describe(m):
    return (f"{m['kernel']} {m['kind']}: {m['samples']} samples, mean {m['us']:.3f} us, "
            f"{m['timeouts']} blocker timeouts")


def all_specs():
    cold = lambda k, i: dict(tag=f"cold_{k}_r{i}", kind="cold", kernel=k, rep=i, flush_mib=FLUSH_MIB,
                             seconds=COLD_S, cool=True)
    specs = [cold("gemm_pb", i) for i in range(6)]
    specs += [dict(tag=f"preheat_r{i}", kind="preheat", kernel="gemm_pb", rep=i, flush_mib=FLUSH_MIB,
                   seconds=COLD_S, cool=True) for i in range(3)]
    specs += [dict(tag=f"sweep_r{i}", kind="sweep", kernel="gemm_pb", rep=i, cool=True) for i in range(3)]
    specs += [dict(tag="empty", kind="cold", kernel="empty", rep=0, flush_mib=FLUSH_MIB, seconds=EMPTY_S,
                   cool=True)]
    specs += [cold("gemm_lp", i) for i in range(3)]
    specs += [dict(tag="trace", kind="cold", kernel="gemm_pb", rep=0, flush_mib=FLUSH_MIB, seconds=TRACE_S,
                   cool=True, trace=True)]
    return specs


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--steady", default=STEADY_OUT)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies every duration (dry runs)")
    ap.add_argument("--cool-max", type=float, default=COOL_MAX_S, help="s of cooling before each run at most (0: none)")
    ap.add_argument("--only", default=None, help="comma-separated tags")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out, a.steady)
    specs = [dict(s, scale=a.scale) for s in all_specs()]
    if a.only:
        specs = [s for s in specs if s["tag"] in a.only.split(",")]
    sc.run_specs(__file__, specs, a.out, cool_max_s=a.cool_max, describe=describe)


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def nv_stdrel(us, wall_s):
    """nvbench's stdrel criterion on cold samples (stdrel_criterion.cxx, measure_cold.cu): once the
    summed GPU time exceeds 0.5 s and there are more than 10 samples, stop when the relative SD of the
    samples is under 0.5%, or (every 16 samples, more than 64 noise values) when the last 512 noise
    values deviate from the current one by less than 5% (SD about it); else stop at the 15 s wall-clock
    timeout. wall_s: wall time at each sample's end since the first sample's start.
    Returns (index of the last sample, its wall time, why)."""
    n = np.arange(1, len(us) + 1, dtype=np.float64)
    s1 = np.cumsum(us)
    s2 = np.cumsum(us * us)
    with np.errstate(all="ignore"):
        noise = np.sqrt(np.maximum((s2 - s1 * s1 / n) / (n - 1), 0)) / (s1 / n)
    for i in range(1, len(us)):
        if s1[i] * 1e-6 > NV_MIN_TIME_S and n[i] > NV_MIN_SAMPLES:
            if noise[i] < NV_MAX_NOISE:
                return i, float(wall_s[i]), "noise"
            if i > 64 and int(n[i]) % 16 == 0:
                w = noise[max(1, i - 511):i + 1]
                cur = noise[i]
                if np.sqrt(((w - cur) ** 2).sum() / (len(w) - 1)) / cur < 0.05:
                    return i, float(wall_s[i]), "noise stable"
        if wall_s[i] > NV_TIMEOUT_S:
            return i, float(wall_s[i]), "timeout"
    return len(us) - 1, float(wall_s[-1]), "end"


def load_samples(out, tag):
    m = json.load(open(os.path.join(out, tag + ".json")))
    z = dict(np.load(os.path.join(out, tag + "_samples.npz")))
    return m, z


def pm_window(p, a, b):
    """pm_between plus the window's HBM bytes (firmware DRAM bandwidth x duration)."""
    st = sc.pm_between(p, a, b)
    if st:
        st["hbm_bytes"] = st["dram_gbps"] * 1e9 * (b - a)
    return st


def analyse_cold(out, tag):
    m, z = load_samples(out, tag)
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    us, t0 = z["us"], z["h0_s"][0]
    t = z["h1_s"] - t0
    flops = m["info"]["flops"]
    _, y1 = sc.binned(t, us, 1.0)
    i, t_nv, why = nv_stdrel(us, t)
    a, b = z["h0_s"][0], z["h1_s"][-1]
    pmw = pm_window(p, a, b)
    exp_bytes = m["flush_mib"] * MIB + m["info"]["bytes"]
    early, late = us[t <= 15.0], us[t > 15.0]
    r = dict(tag=tag, kernel=m["kernel"], kind=m["kind"], rep=m["rep"], flops=flops, samples=len(us), seconds=float(t[-1]),
             us=float(us.mean()), us_med=float(np.median(us)), tflops=flops / us.mean() / 1e6 if flops else None,
             sd_pct=float(100 * us.std(ddof=1) / us.mean()), sd1s_pct=float(100 * y1.std(ddof=1) / y1.mean()),
             early_us=float(early.mean()), late_us=float(late.mean()) if len(late) else float("nan"),
             drift_pct=float(100 * (late.mean() / early.mean() - 1)) if len(late) else float("nan"),
             first100_pct=float(100 * (us[:100].mean() / us.mean() - 1)),
             nv_us=float(us[:i + 1].mean()), nv_n=i + 1, nv_s=t_nv, nv_why=why,
             period_us=float(1e6 * np.median(np.diff(z["h1_s"]))),
             host_us=float(1e6 * np.median(z["h1_s"] - z["h0_s"])), timeouts=m["timeouts"],
             hbm_over_expected=pmw["hbm_bytes"] / len(us) / exp_bytes if pmw else None, pm=pmw,
             cooling=m.get("cooling", {}))
    tp = os.path.join(out, tag + "_trace.npz")
    if os.path.exists(tp):
        tr = np.load(tp)["us"]
        r.update(trace_us=float(tr.mean()), trace_med=float(np.median(tr)),
                 event_minus_trace_us=float(np.median(us - tr)))
    return r


def analyse_sweep(out, tag):
    m, z = load_samples(out, tag)
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    D = m["info"]["bytes"]
    rows = []
    for f in SWEEP_MIB:
        blocks = sorted({int(b) for b, ff in zip(z["block"], z["flush_mib"]) if b >= 0 and ff == f})
        us_b, hbm_b, w, ppt, clk = [], [], [], [], []
        for b in blocks:
            s = z["block"] == b
            a, e = z["h0_s"][s][0], z["h1_s"][s][-1]
            pmw = pm_window(p, a, e)
            us_b.append(z["us"][s].mean())
            hbm_b.append(pmw["hbm_bytes"] / s.sum() / (f * MIB + D))
            w.append(pmw["socket_w"])
            ppt.append(pmw["ppt"])
            clk.append(pmw["clk_slowest_mhz"])
        rows.append(dict(tag=tag, flush_mib=f, blocks=len(blocks), us=float(np.mean(us_b)),
                         us_blocks=[float(x) for x in us_b], hbm_over_expected=float(np.mean(hbm_b)),
                         socket_w=float(np.mean(w)), ppt=float(np.mean(ppt)), clk_slowest_mhz=float(np.mean(clk)),
                         period_us=float(1e6 * np.median(np.diff(z["h1_s"][z["flush_mib"] == f])))))
    return rows


def analyse_steady(steady):
    rows = []
    for f in sorted(glob.glob(os.path.join(steady, "*.json"))):
        tag = os.path.basename(f)[:-5]
        if tag == "summary":
            continue
        m, r = sc.load_replays(steady, tag)
        p = sc.load_pm(os.path.join(steady, tag + "_pm.npz"))
        ref = sc.steady(r)
        t0, T = r["start_s"][0], sc.duration(r)
        info = m["info"]
        rows.append(dict(tag=tag, kernel=m["kernel"], rep=m["rep"], us=ref, tflops=info["flops"] / ref / 1e6,
                         first60_us=sc.mean_between(r, 0.0, 60.0), pm=sc.pm_between(p, t0 + T - sc.STEADY_S, t0 + T),
                         pm_first60=sc.pm_between(p, t0, t0 + 60.0)))
    return rows


def spread(xs):
    xs = np.asarray(xs, dtype=np.float64)
    return float(100 * (xs.max() - xs.min()) / xs.mean()) if len(xs) > 1 else float("nan")


def summary(out, steady):
    f = sc.fmt
    tags = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(out, "*.json"))
                  if not p.endswith("summary.json"))
    cold = [analyse_cold(out, t) for t in tags if not t.startswith("sweep")]
    sweep = [r for t in tags if t.startswith("sweep") for r in analyse_sweep(out, t)]
    st = analyse_steady(steady) if os.path.isdir(steady) else []
    ref = {k: float(np.mean([x["us"] for x in st if x["kernel"] == k])) for k in {x["kernel"] for x in st}}
    flops = {x["kernel"]: x["flops"] for x in cold if x["flops"]}
    for x in cold:
        x["vs_steady_pct"] = 100 * (x["us"] / ref[x["kernel"]] - 1) if x["kernel"] in ref else float("nan")
        x["nv_vs_steady_pct"] = 100 * (x["nv_us"] / ref[x["kernel"]] - 1) if x["kernel"] in ref else float("nan")

    L = ["# nvbench cold mode against steady state (MI355X, GPU A)", "",
         "Cold mode: per sample, a read flush of F bytes (cached loads), synchronize, the blocking kernel, then one "
         "launch between a start and a stop event, release, synchronize (nvbench `measure_cold` with a read instead of "
         "its L2-sized memset). One set of buffers, as in nvbench. F = 1 GiB unless stated. Steady: `stop_long.py`, "
         "graphs of at least 4 ms over rotating sets, the mean over the last 60 s of 300 s from a cool GPU. "
         "Times in us per dispatch; TFLOP/s = 2MNK / time.", ""]

    L += ["## Steady-state reference (same session)", ""]
    hdr = ["run", "us", "TFLOP/s", "first 60 s us", "W", "PPT", "slowest XCD MHz", "socket C"]
    L += sc.md_table(hdr, [[x["tag"], f(x["us"], ".2f"), f(x["tflops"], ".0f"), f(x["first60_us"], ".2f"),
                            f(x["pm"].get("socket_w"), ".0f"), f(x["pm"].get("ppt"), ".2f"),
                            f(x["pm"].get("clk_slowest_mhz"), ".0f"), f(x["pm"].get("socket_c"), ".1f")] for x in st])

    L += ["", "## Cold-mode runs", "",
          "sd: SD of single samples; 1 s: SD of 1 s means; drift: mean after 15 s against the first 15 s; first 100: "
          "the first 100 samples against the run's mean. nvbench: "
          "where its stdrel criterion stops and the mean it reports. HBM/exp: firmware HBM bytes per sample over "
          "(F + the kernel's bytes); 1.00 means flush and kernel both came from HBM. Period: one sample, host time.", ""]
    hdr = ["run", "samples", "us", "TFLOP/s", "vs steady %", "sd %", "1 s %", "drift %", "first 100 %", "nvbench stop",
           "nvbench us", "nvbench vs steady %", "W", "PPT", "slowest XCD MHz", "socket C", "HBM/exp", "period us",
           "timeouts"]
    tab = []
    for x in cold:
        p = x["pm"]
        tab.append([x["tag"], x["samples"], f(x["us"], ".2f"), f(x["tflops"], ".0f") if x["tflops"] else "-",
                    f(x["vs_steady_pct"], "+.2f"), f(x["sd_pct"], ".2f"), f(x["sd1s_pct"], ".3f"),
                    f(x["drift_pct"], "+.2f"), f(x["first100_pct"], "+.2f"), f"{x['nv_n']} ({x['nv_s']:.2f} s, {x['nv_why']})", f(x["nv_us"], ".2f"),
                    f(x["nv_vs_steady_pct"], "+.2f"), f(p.get("socket_w"), ".0f"), f(p.get("ppt"), ".2f"),
                    f(p.get("clk_slowest_mhz"), ".0f"), f(p.get("socket_c"), ".1f"),
                    f(x["hbm_over_expected"], ".3f"), f(x["period_us"], ".0f"), x["timeouts"]])
    L += sc.md_table(hdr, tab)

    L += ["", "## Each condition across processes", "",
          "Mean of the per-process values; spread: (max - min) / mean over the processes. vs steady: against the "
          "mean of the same kernel's steady runs.", ""]
    groups = [("steady", "gemm_pb", [x["us"] for x in st if x["kernel"] == "gemm_pb"]),
              ("cold, from cool: whole 60 s", "gemm_pb", [x["us"] for x in cold if x["tag"].startswith("cold_gemm_pb")]),
              ("cold, from cool: nvbench stdrel", "gemm_pb", [x["nv_us"] for x in cold if x["tag"].startswith("cold_gemm_pb")]),
              ("cold, after preheat: whole 60 s", "gemm_pb", [x["us"] for x in cold if x["kind"] == "preheat"]),
              ("cold, after preheat: nvbench stdrel", "gemm_pb", [x["nv_us"] for x in cold if x["kind"] == "preheat"]),
              ("steady", "gemm_lp", [x["us"] for x in st if x["kernel"] == "gemm_lp"]),
              ("cold, from cool: whole 60 s", "gemm_lp", [x["us"] for x in cold if x["tag"].startswith("cold_gemm_lp")]),
              ("cold, from cool: nvbench stdrel", "gemm_lp", [x["nv_us"] for x in cold if x["tag"].startswith("cold_gemm_lp")])]
    tab = []
    for name, k, xs in groups:
        if not xs:
            continue
        mu = float(np.mean(xs))
        tab.append([k, name, len(xs), f(mu, ".2f"), f(flops[k] / mu / 1e6, ".0f") if k in flops else "-",
                    f(spread(xs), ".2f"), f(100 * (mu / ref[k] - 1), "+.2f") if k in ref else "-"])
    L += sc.md_table(["kernel", "condition", "processes", "us", "TFLOP/s", "spread %", "vs steady %"], tab)
    groups_out = [dict(name=n, kernel=k, values=[float(v) for v in xs]) for n, k, xs in groups]

    tr = [x for x in cold if "trace_us" in x]
    em = [x for x in cold if x["kernel"] == "empty"]
    L += ["", "## What the event pair adds", ""]
    for x in em:
        L.append(f"- **Empty kernel, cold mode:** the event pair reads {x['us_med']:.2f} us (median; mean "
                 f"{x['us']:.2f} us, sd {x['sd_pct']:.1f}%). That is the floor of a single timed launch.")
    for x in tr:
        L.append(f"- **`gemm_pb` under rocprofv3 --kernel-trace:** the trace's duration is {x['trace_med']:.2f} us "
                 f"(median), the event pair {x['us_med']:.2f} us; the pair reads {x['event_minus_trace_us']:.2f} us "
                 f"longer (median of the per-sample differences). The traced run's mean is {x['us']:.2f} us, "
                 f"{f(x['vs_steady_pct'], '+.2f')}% against steady.")

    L += ["", "## Flush size (in one process, shuffled 5 s blocks)", "",
          "Mean over the 3 processes of each size's block means. vs 1 GiB: against the 1 GiB flush in the same "
          "processes. HBM/exp: firmware HBM bytes per sample over (F + the kernel's bytes).", ""]
    tab = []
    base = {r["tag"]: r["us"] for r in sweep if r["flush_mib"] == FLUSH_MIB}
    for fm in SWEEP_MIB:
        rs = [r for r in sweep if r["flush_mib"] == fm]
        if not rs:
            continue
        rel = [100 * (r["us"] / base[r["tag"]] - 1) for r in rs]
        tab.append([("none" if fm == 0 else f"{fm} MiB"), f(np.mean([r["us"] for r in rs]), ".2f"),
                    f"{np.mean(rel):+.2f} ({min(rel):+.2f} to {max(rel):+.2f})",
                    f(np.mean([r["hbm_over_expected"] for r in rs]), ".3f"), f(np.mean([r["socket_w"] for r in rs]), ".0f"),
                    f(np.mean([r["ppt"] for r in rs]), ".2f"), f(np.mean([r["clk_slowest_mhz"] for r in rs]), ".0f"),
                    f(np.mean([r["period_us"] for r in rs]), ".0f")])
    L += sc.md_table(["flush", "us", "vs 1 GiB % (range)", "HBM/exp", "W", "PPT", "slowest XCD MHz", "period us"], tab)

    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump(dict(steady=st, cold=cold, sweep=sweep, groups=groups_out), open(os.path.join(out, "summary.json"), "w"),
              indent=1)
    print(txt)
    plot(out, steady, cold, sweep, st, groups_out, ref, flops)


COLD_C = dict(cold="tab:blue", preheat="tab:orange")


def full_bins(t, y, width=1.0):
    """1 s means, without the last (partial) bin."""
    xs, ys = sc.binned(t, y, width)
    keep = xs + width / 2 <= t.max()
    return xs[keep], ys[keep]


def plot(out, steady, cold, sweep, st, groups, ref, flops):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(20, 10))
    fl = flops.get("gemm_pb")
    pb_st = [x for x in st if x["kernel"] == "gemm_pb"]

    # (a) TFLOP/s over time: cold runs (1 s means), steady runs' 1 s means, the steady band
    ax = axs[0, 0]
    pb_cold = [x for x in cold if x["kernel"] == "gemm_pb" and "trace_us" not in x]
    for x in pb_cold:
        _, z = load_samples(out, x["tag"])
        xs, ys = full_bins(z["h1_s"] - z["h0_s"][0], z["us"])
        ax.plot(xs, fl / ys / 1e6, "-", color=COLD_C[x["kind"]], lw=0.9, alpha=0.8)
    for x in pb_st:
        _, r = sc.load_replays(steady, x["tag"])
        xs, ys = full_bins(r["end_s"] - r["start_s"][0], r["us"])
        ax.plot(xs, fl / ys / 1e6, "-", color="k", lw=0.8, alpha=0.6)
    if pb_st:
        v = [fl / x["us"] / 1e6 for x in pb_st]
        ax.axhspan(min(v), max(v), color="0.6", alpha=0.4)
    ax.plot([], [], color="tab:blue", label="cold mode, from cool (1 s means)")
    ax.plot([], [], color="tab:orange", label="cold mode, after 30 s preheat")
    ax.plot([], [], color="k", label="steady runs, graph replays (1 s means)")
    ax.fill_between([], [], color="0.6", alpha=0.4, label="steady value (last 60 s), range over runs")
    ax.set(xscale="symlog", xlim=(0, 300), xlabel="time since the start of timing (s)", ylabel="TFLOP/s",
           title="gemm_pb 4096 x 4096 x 8192: cold mode against steady state")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="center left")

    # (b, c) socket power and slowest XCD clock, 1 s means
    def pm_series(p, t0, t1):
        s = (p["t_s"] >= t0) & (p["t_s"] <= t1)
        xs, w = full_bins(p["t_s"][s] - t0, p["socket_w"][s])
        _, c = full_bins(p["t_s"][s] - t0, p["clk_mhz"][s].min(axis=1))
        return xs, w, c

    series = []
    for x in pb_cold:
        _, z = load_samples(out, x["tag"])
        p = sc.load_pm(os.path.join(out, x["tag"] + "_pm.npz"))
        series.append((COLD_C[x["kind"]], pm_series(p, z["h0_s"][0], z["h1_s"][-1])))
    for x in pb_st:
        _, r = sc.load_replays(steady, x["tag"])
        p = sc.load_pm(os.path.join(steady, x["tag"] + "_pm.npz"))
        series.append(("k", pm_series(p, r["start_s"][0], r["end_s"][-1])))
    for ax, k, ylab, title in ((axs[0, 1], 1, "socket power (W)", "Socket power"),
                               (axs[0, 2], 2, "slowest XCD clock (MHz)", "Slowest XCD clock")):
        for c, s in series:
            ax.plot(s[0], s[k], color=c, lw=0.8, alpha=0.7)
        ax.set(xscale="symlog", xlim=(0, 300), xlabel="time since the start of timing (s)", ylabel=ylab,
               title=f"{title}, 1 s means\n(cold mode: averaged over flush, idle and GEMM)")
        ax.grid(alpha=0.3, which="both")
        ax.plot([], [], color="tab:blue", label="cold mode, from cool")
        ax.plot([], [], color="tab:orange", label="cold mode, after preheat")
        ax.plot([], [], color="k", label="steady runs")
        ax.legend(fontsize=7)

    # (d) what nvbench sees: the running mean of the samples and where stdrel stops
    ax = axs[1, 0]
    for x in pb_cold:
        _, z = load_samples(out, x["tag"])
        us = z["us"][:min(len(z["us"]), 40000)]
        n = np.arange(1, len(us) + 1)
        ax.semilogx(n, 100 * (np.cumsum(us) / n / x["us"] - 1), color=COLD_C[x["kind"]], lw=0.8, alpha=0.8)
        ax.plot([x["nv_n"]], [100 * (x["nv_us"] / x["us"] - 1)], "o", color=COLD_C[x["kind"]], ms=4)
    ax.axhline(0, color="k", lw=0.6)
    ax.set(ylim=(-1.5, 1.5), xlabel="samples", ylabel="running mean vs the run's 60 s mean (%)",
           title="What nvbench sees: running mean of the samples;\ndots: where stdrel stops")
    ax.grid(alpha=0.3, which="both")

    # (e) flush size
    ax = axs[1, 1]
    if sweep:
        xs = np.arange(len(SWEEP_MIB))
        base = {r["tag"]: r["us"] for r in sweep if r["flush_mib"] == FLUSH_MIB}
        for tag in sorted(base):
            rs = sorted([r for r in sweep if r["tag"] == tag], key=lambda r: r["flush_mib"])
            ax.plot(xs, [100 * (r["us"] / base[tag] - 1) for r in rs], "o-", lw=1, ms=4, label=f"time, {tag}")
        ax.set(xticks=xs, xticklabels=["none" if m == 0 else f"{m} MiB" for m in SWEEP_MIB],
               xlabel="read flush before each sample", ylabel="time per sample vs 1 GiB flush (%)",
               title="Flush size: time, and HBM traffic per sample")
        ax2 = ax.twinx()
        hb = [np.mean([r["hbm_over_expected"] for r in sweep if r["flush_mib"] == m]) for m in SWEEP_MIB]
        ax2.plot(xs, hb, "s--", color="k", ms=5, lw=1, label="HBM bytes / (F + set bytes), mean")
        ax2.set_ylabel("HBM bytes per sample / (F + set bytes)")
        ax2.set_ylim(0, 1.1)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")
        ax.grid(alpha=0.3)

    # (f) every condition's per-process values, against the kernel's steady mean
    ax = axs[1, 2]
    labels = []
    for i, g in enumerate([g for g in groups if g["values"] and g["kernel"] in ref]):
        v = 100 * (np.array(g["values"]) / ref[g["kernel"]] - 1)
        c = "k" if g["name"] == "steady" else ("tab:blue" if "cool" in g["name"] else "tab:orange")
        ax.plot(v, np.full(len(v), i), "o", color=c, ms=5, alpha=0.8)
        ax.plot([v.mean()], [i], "|", color=c, ms=16, mew=2)
        labels.append(f"{g['kernel']}: {g['name']}")
    ax.axvline(0, color="k", lw=0.6)
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="time per dispatch vs the kernel's steady mean (%)",
           title="Each process's value (dots) and the mean (bar)")
    ax.invert_yaxis()
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "nvb_cold.png"), dpi=110)


if __name__ == "__main__":
    main()
