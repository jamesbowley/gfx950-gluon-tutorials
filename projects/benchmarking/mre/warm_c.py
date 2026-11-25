"""Why is a warm output buffer C fast or slow depending on its allocation? And what does writing C cost
when the lines it evicts are clean?

v9 (tutorial, 256x256x64) at 4096 x 4096 x K fp16, A and B fixed, 16 separately allocated C tensors.
Each C is timed warm: one graph of back-to-back launches that all write the same C (graph_time, event
pair). Every variant below runs on the same 16 allocations in the same process (fast and slow are a
property of the physical pages, which change between processes); two processes.

  W1 base    time, clock, power, PPT residency, busy % per XCD, HBM bytes per launch (firmware sampler);
             repeated at the end of the process to check the labels held
  W2 flush   a 64 MiB read of another buffer between launches (replaces every XCD's 4 MB L2, keeps
             A, B, C and itself in the 256 MiB MALL); GEMM time = graph time - the flush alone
  W3 serial  launches one at a time, synchronize + 50 us sleep between, event pair per launch
  W4 hint    hinted v9 with C stored with .cs (streaming) and .wt (write-through)
  W5 k       K = 2048 and 4096 (A and B reallocated), same C allocations

Theory T-L2: C's lines survive in L2 between launches (assuming a fully written line stays valid after
the kernel-end write-back), and how many survive depends on how C's physical pages fall into L2
sets. Predicts: W2 removes the fast group, W4 removes it, W5 shrinks it, W3 is ambiguous.

  W7 victims (separate mode, kernel trace): GEMM time and HBM bytes with (a) warm C; (b) C rotated
             over 16 copies; (c) as (b) with a 512 MiB clean read between launches; (d) as (b) with a
             512 MiB write between launches; (e) A, B, C rotated over 16 sets

    HIP_VISIBLE_DEVICES=1 python warm_c.py --out results/mi355x/warm_c
"""

import argparse
import csv
import glob
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = N = 4096
NC = 16
MIB = 1 << 20


def v9_launcher(a, b, c, K, hinted=False, store=""):
    import triton
    from timing_common import kernels
    mod = kernels._load_v9(hinted=hinted)
    kern = mod.v9_beyond_hotloop
    grid = (triton.cdiv(M, 256) * triton.cdiv(N, 256), 1)
    kw = dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=64, GRID_MN=grid[0], NUM_XCDS=8, GROUP_SIZE_M=4, num_warps=4,
              schedule_hint="mfma-schedule")
    if hinted:
        kw.update(LOAD_CACHE="", STORE_CACHE=store)
    args = (a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1))
    return lambda: kern[grid](*args, **kw)


def sampled(fn, bdf, seconds=0.6):
    """graph_time of fn with the firmware sampler: us and window means (clock, busy, power, PPT, HBM)."""
    from timing_common import graph_time, pm_sampler as pm
    npz = f"/tmp/warm_c_{os.getpid()}.npz"
    with pm.PmSampler(bdf, npz):
        time.sleep(0.15)
        r = graph_time.graph_time(fn, warmup_ms=300.0, min_graph_ms=4.0, seconds=seconds)
        t_end = time.monotonic_ns()
    w = pm.windows(pm.load(npz))
    os.remove(npz)
    m = (w["host_ns"] >= t_end - int(0.9 * seconds * 1e9)) & (w["host_ns"] <= t_end)
    return dict(us=r["us"], clk=float(w["clk_mhz"][m].mean()), busy=float(w["busy_pct"][m].mean()),
                busy_min=float(w["busy_pct"][m].min(axis=1).mean()), socket_w=float(w["socket_w"][m].mean()),
                ppt=float(w["ppt_frac"][m].mean()), dram_gbps=float(w["dram_gbps"][m].mean()))


def worker_place(p):
    import torch
    from timing_common import graph_time, pm_sampler as pm
    rng = random.Random(p["seed"])
    bdf = pm.bdf_of_current_device()
    torch.manual_seed(0)
    K = 1024
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((N, K), device="cuda", dtype=torch.float16).T
    cs = [torch.empty((M, N), device="cuda", dtype=torch.float16) for _ in range(NC)]
    flush = torch.ones((64 * MIB // 4 // 4096, 4096), device="cuda")
    acc = torch.empty((1, 4096), device="cuda")
    do_flush = lambda: torch.sum(flush, dim=0, keepdim=True, out=acc)
    rows = []

    def put(variant, i, **kw):
        rows.append(dict(variant=variant, c=i, ptr=cs[i].data_ptr(), **kw))

    order = list(range(NC)) * 2
    rng.shuffle(order)
    for i in order:                                                   # W1
        put("base", i, **sampled(v9_launcher(a, b, cs[i], K), bdf))
    t_flush = graph_time.graph_time(do_flush, warmup_ms=200.0, min_graph_ms=4.0, seconds=0.5)["us"]
    for i in rng.sample(range(NC), NC):                               # W2
        f = v9_launcher(a, b, cs[i], K)
        t = graph_time.graph_time([f, do_flush], warmup_ms=300.0, min_graph_ms=4.0, seconds=0.6)["us"]
        put("flush", i, us=2 * t - t_flush, pair_us=2 * t, flush_us=t_flush)
    for i in rng.sample(range(NC), NC):                               # W3
        f = v9_launcher(a, b, cs[i], K)
        for _ in range(20):
            f()
        torch.cuda.synchronize()
        ts = []
        for _ in range(150):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            f()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
            time.sleep(50e-6)
        put("serial", i, us=float(np.median(ts[20:])))
    for store in (".cs", ".wt"):                                      # W4
        try:
            f0 = v9_launcher(a, b, cs[0], K, hinted=True, store=store)
            f0()
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            rows.append(dict(variant=f"hint{store}", error=str(e)[:300]))
            continue
        for i in rng.sample(range(NC), NC):
            put(f"hint{store}", i, **sampled(v9_launcher(a, b, cs[i], K, hinted=True, store=store), bdf, 0.5))
    for K2 in (2048, 4096):                                           # W5
        a2 = torch.randn((M, K2), device="cuda", dtype=torch.float16)
        b2 = torch.randn((N, K2), device="cuda", dtype=torch.float16).T
        for i in rng.sample(range(NC), NC):
            put(f"k{K2}", i, **sampled(v9_launcher(a2, b2, cs[i], K2), bdf, 0.5))
        del a2, b2
    for i in rng.sample(range(NC), NC):                               # W1 again
        put("base_end", i, **sampled(v9_launcher(a, b, cs[i], K), bdf))
    print("JSON" + json.dumps(rows), flush=True)


def worker_victims(p):
    import torch
    from timing_common import pm_sampler as pm, graph_time
    bdf = pm.bdf_of_current_device()
    K = 1024
    sets = 16
    A = [torch.randn((M, K), device="cuda", dtype=torch.float16) for _ in range(sets)]
    B = [torch.randn((N, K), device="cuda", dtype=torch.float16).T for _ in range(sets)]
    C = [torch.empty((M, N), device="cuda", dtype=torch.float16) for _ in range(sets)]
    big = torch.ones((512 * MIB // 4 // 4096, 4096), device="cuda")
    acc = torch.empty((1, 4096), device="cuda")
    rd = lambda: torch.sum(big, dim=0, keepdim=True, out=acc)
    wr = lambda: big.fill_(1.0)
    states = {
        "a_warm": [v9_launcher(A[0], B[0], C[0], K)],
        "b_c_rot": [v9_launcher(A[0], B[0], C[i], K) for i in range(sets)],
        "c_c_rot_clean": sum([[v9_launcher(A[0], B[0], C[i], K), rd] for i in range(sets)], []),
        "d_c_rot_dirty": sum([[v9_launcher(A[0], B[0], C[i], K), wr] for i in range(sets)], []),
        "e_all_rot": [v9_launcher(A[i], B[i], C[i], K) for i in range(sets)],
    }
    res = []
    for name in p["order"]:
        fs = states[name]
        t0 = time.monotonic_ns()
        npz = f"/tmp/warm_c_v_{os.getpid()}.npz"
        with pm.PmSampler(bdf, npz):
            time.sleep(0.15)
            r = graph_time.graph_time(fs, warmup_ms=400.0, min_graph_ms=8.0, seconds=0.8)
            t_end = time.monotonic_ns()
        w = pm.windows(pm.load(npz))
        os.remove(npz)
        m = (w["host_ns"] >= t_end - int(0.7e9)) & (w["host_ns"] <= t_end)
        res.append(dict(state=name, us_per_launch=r["us"], launches_per_period=len(fs), t0=t0, t1=t_end,
                        dram_gbps=float(w["dram_gbps"][m].mean()), clk=float(w["clk_mhz"][m].mean())))
    print("JSON" + json.dumps(res), flush=True)


def worker_pmc(p):
    """W8 (run under rocprofv3 --pmc, which resets L2 but not the MALL before each counted dispatch):
    kernel cycles and L2-to-memory traffic of v9 dispatches, eager launches.
      states: the five W7 cache states, 3 periods each
      cs:     16 C allocations, 30 launches each with an event pair (time) and a synchronize"""
    import torch
    K = 1024
    sets = 16
    A = [torch.randn((M, K), device="cuda", dtype=torch.float16) for _ in range(sets)]
    B = [torch.randn((N, K), device="cuda", dtype=torch.float16).T for _ in range(sets)]
    C = [torch.empty((M, N), device="cuda", dtype=torch.float16) for _ in range(sets)]
    big = torch.ones((512 * MIB // 4 // 4096, 4096), device="cuda")
    acc = torch.empty((1, 4096), device="cuda")
    rd = lambda: torch.sum(big, dim=0, keepdim=True, out=acc)
    wr = lambda: big.fill_(1.0)
    g = lambda i, j=0: v9_launcher(A[j], B[j], C[i], K)
    states = {
        "a_warm": [g(0)] * sets,
        "b_c_rot": [g(i) for i in range(sets)],
        "c_c_rot_clean": sum([[g(i), rd] for i in range(sets)], []),
        "d_c_rot_dirty": sum([[g(i), wr] for i in range(sets)], []),
        "e_all_rot": [g(i, i) for i in range(sets)],
    }
    log = []
    for name, fs in states.items():
        for period in range(3):
            for f in fs:
                f()
                if f not in (rd, wr):
                    log.append(("state", name, period))
        torch.cuda.synchronize()
    cs = [torch.empty((M, N), device="cuda", dtype=torch.float16) for _ in range(NC)]
    times = {}
    for i in range(NC):
        f = v9_launcher(A[0], B[0], cs[i], K)
        for rep in range(30):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            f()
            e1.record()
            e1.synchronize()
            times.setdefault(i, []).append(e0.elapsed_time(e1) * 1e3)
            log.append(("c", i, rep))
    print("JSON" + json.dumps(dict(log=log, times=times)), flush=True)


def run_pmc(out):
    groups = [["GRBM_GUI_ACTIVE", "TCC_EA0_WRREQ_sum", "TCC_EA0_RDREQ_sum"],
              ["GRBM_GUI_ACTIVE", "TCC_WRITEBACK_sum", "TCC_HIT_sum", "TCC_MISS_sum"]]
    res = []
    for gi, grp in enumerate(groups):
        tag = f"w8_{gi}"
        env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
        cmd = ["rocprofv3", "--pmc", *grp, "--output-format", "csv", "-d", out, "-o", tag, "--",
               sys.executable, os.path.abspath(__file__), "--worker", json.dumps(dict(mode="pmc"))]
        pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
        if pr.returncode:
            print(pr.stderr[-3000:])
            raise SystemExit(tag + " failed")
        meta = _json(pr.stdout)
        path = glob.glob(os.path.join(out, "**", f"{tag}_counter_collection.csv"), recursive=True)[0]
        per = {}
        for r in csv.DictReader(open(path)):
            if "v9" in r["Kernel_Name"]:
                d = per.setdefault(int(r["Dispatch_Id"]), {})
                d[r["Counter_Name"]] = d.get(r["Counter_Name"], 0.0) + float(r["Counter_Value"])
        for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
            os.remove(f)
        disp = [per[i] for i in sorted(per)]
        log = meta["log"]
        assert len(disp) == len(log), (len(disp), len(log))
        res.append(dict(group=grp, log=log, counters=disp, times=meta["times"]))
    return res


def worker_limits(p):
    """W9: which firmware limiter holds the clock for each C allocation (warm, back-to-back). Residency
    accumulators of the metrics table, differenced over the timed window: GfxclkBelowHostLimit{Ppt,Thm,
    Total}Acc and GfxclkLowUtilizationAcc (per XCD), plus the per-XCD clock."""
    import torch
    from timing_common import graph_time, pm_sampler as pm
    bdf = pm.bdf_of_current_device()
    K = 1024
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((N, K), device="cuda", dtype=torch.float16).T
    cs = [torch.empty((M, N), device="cuda", dtype=torch.float16) for _ in range(NC)]
    rows = []
    keys = ["GfxclkBelowHostLimitPptAcc", "GfxclkBelowHostLimitThmAcc", "GfxclkBelowHostLimitTotalAcc",
            "GfxclkLowUtilizationAcc", "AccumulationCounter"]
    for rep in range(2):
        for i in random.Random(rep).sample(range(NC), NC):
            npz = f"/tmp/warm_c_l_{os.getpid()}.npz"
            with pm.PmSampler(bdf, npz):
                time.sleep(0.15)
                r = graph_time.graph_time(v9_launcher(a, b, cs[i], K), warmup_ms=300.0, min_graph_ms=4.0, seconds=0.8)
                t_end = time.monotonic_ns()
            rec = pm.load(npz)
            os.remove(npz)
            host = (rec["t0_ns"] + rec["t1_ns"]) / 2
            T = rec["tables"]
            j1 = int(np.searchsorted(host, t_end)) - 1
            j0 = int(np.searchsorted(host, t_end - 0.7e9))
            d = {k: np.asarray(T[j1][k], dtype=np.float64) - np.asarray(T[j0][k], dtype=np.float64) for k in keys}
            ticks = d["AccumulationCounter"]
            w = pm.windows(rec)
            m = (w["host_ns"] >= t_end - 0.7e9) & (w["host_ns"] <= t_end)
            rows.append(dict(c=i, rep=rep, us=r["us"], clk_xcd=w["clk_mhz"][m].mean(axis=0).tolist(),
                             **{k: (d[k] / ticks).tolist() for k in keys[:-1]}))
    print("JSON" + json.dumps(rows), flush=True)


def _json(stdout):
    return json.loads([l for l in stdout.splitlines() if l.startswith("JSON")][-1][4:])


def run_victims(out):
    tag = "victims"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    order = ["a_warm", "b_c_rot", "c_c_rot_clean", "d_c_rot_dirty", "e_all_rot"]
    cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", out, "-o", tag, "--",
           sys.executable, os.path.abspath(__file__), "--worker", json.dumps(dict(mode="victims", order=order))]
    pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit("victims failed")
    meta = _json(pr.stdout)
    path = glob.glob(os.path.join(out, "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
    rs = sorted(csv.DictReader(open(path)), key=lambda r: int(r["Dispatch_Id"]))
    for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
        os.remove(f)
    for m in meta:  # kernel-trace timestamps are CLOCK_MONOTONIC, like the worker's state window
        d = [(int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3 for r in rs
             if "v9" in r["Kernel_Name"] and m["t0"] <= int(r["Start_Timestamp"]) <= m["t1"]]
        m["v9_n"] = len(d)
        m["v9_us"] = float(np.median(d[len(d) // 2:])) if d else None
    return meta


def analyze(data, out):
    L = ["# Warm C: why a single output buffer is fast or slow by allocation (v9, 4096 x 4096 x 1024)", "",
         "16 C allocations per process, 2 processes; every variant on the same allocations in the same process. "
         "Fast/slow: split at the largest gap in the sorted W1 baseline times of that process. Gap: mean slow - "
         "mean fast in the variant, with the same labels. r: correlation of the variant's per-C time with the "
         "baseline's.", ""]
    rules = []
    for proc, rows in enumerate(data["place"]):
        base = {}
        for r in rows:
            if r.get("variant") == "base":
                base.setdefault(r["c"], []).append(r["us"])
        bm = {c: float(np.mean(v)) for c, v in base.items()}
        srt = sorted(bm.values())
        cut_i = int(np.argmax(np.diff(srt)))
        cut = (srt[cut_i] + srt[cut_i + 1]) / 2
        fast = {c for c, v in bm.items() if v < cut}
        L += [f"## Process {proc + 1}: {len(fast)} fast, {NC - len(fast)} slow (cut at {cut:.2f} us)", "",
              "| variant | fast us | slow us | gap us | gap % | r with base | clock fast / slow MHz | busy % fast / slow | "
              "PPT fast / slow | HBM bytes / C fast / slow |", "|---|---|---|---|---|---|---|---|---|---|"]
        variants = []
        for r in rows:
            if r.get("variant") and r["variant"] not in variants:
                variants.append(r["variant"])
        for v in variants:
            vr = [r for r in rows if r.get("variant") == v and "us" in r]
            if not vr:
                err = [r for r in rows if r.get("variant") == v and "error" in r]
                L.append(f"| {v} | not run: {err[0]['error'][:80] if err else '?'} |||||||||")
                continue
            per = {}
            for r in vr:
                per.setdefault(r["c"], []).append(r)
            agg = lambda cs_, key: float(np.mean([np.mean([x[key] for x in per[c]]) for c in cs_ if c in per])) \
                if all(key in x for c in cs_ if c in per for x in per[c]) else float("nan")
            slow = set(per) - fast
            f_us, s_us = agg(fast, "us"), agg(slow, "us")
            xs = [bm[c] for c in sorted(per)]
            ys = [np.mean([x["us"] for x in per[c]]) for c in sorted(per)]
            rr = float(np.corrcoef(xs, ys)[0, 1])
            hb = lambda cs_: agg(cs_, "dram_gbps") * 1e3 * agg(cs_, "us") / (M * N * 2)
            L.append(f"| {v} | {f_us:.2f} | {s_us:.2f} | {s_us - f_us:+.2f} | {100 * (s_us - f_us) / f_us:+.1f}% | {rr:+.2f} | "
                     f"{agg(fast, 'clk'):.0f} / {agg(slow, 'clk'):.0f} | {agg(fast, 'busy'):.1f} / {agg(slow, 'busy'):.1f} | "
                     f"{agg(fast, 'ppt'):.2f} / {agg(slow, 'ppt'):.2f} | {hb(fast):.2f} / {hb(slow):.2f} |")
            rules.append((proc, v, s_us - f_us, rr))
        L.append("")
    V = data.get("victims")
    if V:
        L += ["## W7: what writing C costs, by what the cache holds (kernel trace, v9 dispatches only)", "",
              "graph us per launch includes the read or write kernel in (c) and (d); HBM GB/s is the whole "
              "period's traffic.", "",
              "| state | v9 us per dispatch (median, kernel trace) | v9 / warm | graph us per launch | HBM GB/s | clock MHz |",
              "|---|---|---|---|---|---|"]
        w0 = V[0]["v9_us"]
        for m in V:
            L.append(f"| {m['state']} | {m['v9_us']:.2f} | {m['v9_us'] / w0:.3f} | {m['us_per_launch']:.2f} | "
                     f"{m['dram_gbps']:.0f} | {m['clk']:.0f} |")
        L.append("")
    W8 = data.get("pmc")
    if W8:
        L += ["## W8: cycles instead of time (rocprofv3 --pmc: L2 reset before each counted dispatch, MALL kept)", "",
              "GRBM_GUI_ACTIVE = kernel cycles (clock-independent). Median over periods 2-3 of each state.", "",
              "| state | cycles | / warm | L2->memory writes / warm | L2->memory reads / warm | L2 writebacks / warm |",
              "|---|---|---|---|---|---|"]
        g0, g1 = W8[0], W8[1]

        def med(gr, key, sel):
            return float(np.median([c[key] for (lg, c) in zip(gr["log"], gr["counters"]) if sel(lg)]))
        names = ["a_warm", "b_c_rot", "c_c_rot_clean", "d_c_rot_dirty", "e_all_rot"]
        st = lambda n: (lambda lg: lg[0] == "state" and lg[1] == n and lg[2] >= 1)
        base = {k: med(g0, k, st("a_warm")) for k in ("GRBM_GUI_ACTIVE", "TCC_EA0_WRREQ_sum", "TCC_EA0_RDREQ_sum")}
        wb0 = med(g1, "TCC_WRITEBACK_sum", st("a_warm"))
        for n in names:
            cyc = med(g0, "GRBM_GUI_ACTIVE", st(n))
            L.append(f"| {n} | {cyc:.0f} | {cyc / base['GRBM_GUI_ACTIVE']:.3f} | "
                     f"{med(g0, 'TCC_EA0_WRREQ_sum', st(n)) / base['TCC_EA0_WRREQ_sum']:.2f} | "
                     f"{med(g0, 'TCC_EA0_RDREQ_sum', st(n)) / base['TCC_EA0_RDREQ_sum']:.2f} | "
                     f"{med(g1, 'TCC_WRITEBACK_sum', st(n)) / wb0:.2f} |")
        cyc = {i: float(np.median([c["GRBM_GUI_ACTIVE"] for (lg, c) in zip(g0["log"], g0["counters"])
                                   if lg[0] == "c" and lg[1] == i and lg[2] >= 5])) for i in range(NC)}
        tm = {i: float(np.median(v[5:])) for i, v in ((int(k), v) for k, v in g0["times"].items())}
        srt = sorted(tm.values())
        cut = (srt[int(np.argmax(np.diff(srt)))] + srt[int(np.argmax(np.diff(srt))) + 1]) / 2
        fast = [i for i in range(NC) if tm[i] < cut]
        slow = [i for i in range(NC) if tm[i] >= cut]
        rr = float(np.corrcoef([cyc[i] for i in range(NC)], [tm[i] for i in range(NC)])[0, 1])
        tr = np.mean([tm[i] for i in slow]) / np.mean([tm[i] for i in fast])
        cr = np.mean([cyc[i] for i in slow]) / np.mean([cyc[i] for i in fast])
        L += ["", f"16 C allocations, serialized launches under --pmc: event time slow/fast {tr:.4f} "
              f"({len(fast)} fast, {len(slow)} slow), kernel cycles slow/fast {cr:.4f}, r(cycles, time) = {rr:+.2f}. "
              "Equal cycle ratios mean the slow allocations take more cycles; a time ratio above the cycle ratio "
              "means a lower clock.", ""]
    W9 = data.get("limits")
    if W9:
        per = {}
        for r in W9:
            per.setdefault(r["c"], []).append(r)
        agg = {c: dict(us=np.mean([x["us"] for x in v]), clk=np.mean([np.mean(x["clk_xcd"]) for x in v]),
                       slow_xcd=np.mean([np.min(x["clk_xcd"]) for x in v]),
                       **{k: np.mean([np.mean(x[k]) for x in v]) for k in ("GfxclkBelowHostLimitPptAcc",
                          "GfxclkBelowHostLimitThmAcc", "GfxclkBelowHostLimitTotalAcc", "GfxclkLowUtilizationAcc")})
               for c, v in per.items()}
        us = np.array([agg[c]["us"] for c in sorted(agg)])
        L += ["## W9: which limiter holds the clock (firmware residency, fraction of the window, mean over XCDs)", "",
              "| quantity | r with time over the 16 allocations | fastest 4 | slowest 4 |", "|---|---|---|---|"]
        order = sorted(agg, key=lambda c: agg[c]["us"])
        for k, lab in (("us", "time us"), ("clk", "clock MHz"), ("slow_xcd", "slowest XCD MHz"),
                       ("GfxclkBelowHostLimitPptAcc", "below limit: PPT"), ("GfxclkBelowHostLimitThmAcc", "below limit: thermal"),
                       ("GfxclkBelowHostLimitTotalAcc", "below limit: total"), ("GfxclkLowUtilizationAcc", "low utilization")):
            x = np.array([agg[c][k] for c in sorted(agg)])
            rr = float(np.corrcoef(x, us)[0, 1]) if x.std() > 0 else float("nan")
            L.append(f"| {lab} | {rr:+.2f} | {np.mean([agg[c][k] for c in order[:4]]):.3f} | "
                     f"{np.mean([agg[c][k] for c in order[-4:]]):.3f} |")
        L.append("")
    if rules:
        g = {v: [x[2] for x in rules if x[1] == v] for v in dict.fromkeys(x[1] for x in rules)}
        base_gap = float(np.mean(g.get("base", [np.nan])))
        L += ["## Decision", "", f"- Baseline fast/slow gap: {base_gap:+.2f} us (mean of the processes)."]
        for v, gaps in g.items():
            if v in ("base",):
                continue
            L.append(f"- {v}: gap {np.mean(gaps):+.2f} us ({100 * np.mean(gaps) / base_gap:.0f}% of the baseline gap).")
        L.append("- T-L2 predicts: flush ~0%, hint.cs ~0%, k2048/k4096 smaller than base; base_end ~100% (labels held).")
    text = "\n".join(L)
    open(os.path.join(out, "summary.md"), "w").write(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mi355x/warm_c")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--skip-place", action="store_true")
    ap.add_argument("--skip-victims", action="store_true")
    ap.add_argument("--pmc", action="store_true", help="only run W8 (counters) and re-analyze")
    ap.add_argument("--limits", action="store_true", help="only run W9 (firmware limiters) and re-analyze")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        p = json.loads(a.worker)
        return dict(victims=worker_victims, pmc=worker_pmc, limits=worker_limits).get(p["mode"], worker_place)(p)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "rows.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    if a.pmc:
        data["pmc"] = run_pmc(out)
        json.dump(data, open(path, "w"))
    elif a.limits:
        pr = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", json.dumps(dict(mode="limits"))],
                            cwd=HERE, capture_output=True, text=True)
        if pr.returncode:
            print(pr.stderr[-3000:])
            raise SystemExit("limits worker failed")
        data["limits"] = _json(pr.stdout)
        json.dump(data, open(path, "w"))
    elif not a.analyze:
        if not a.skip_place:
            data["place"] = []
            for proc in range(a.procs):
                pr = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker",
                                     json.dumps(dict(mode="place", seed=proc * 31 + 7))],
                                    cwd=HERE, capture_output=True, text=True)
                if pr.returncode:
                    print(pr.stderr[-3000:])
                    raise SystemExit("place worker failed")
                data["place"].append(_json(pr.stdout))
                json.dump(data, open(path, "w"))
                print(f"process {proc + 1} done", flush=True)
        if not a.skip_victims:
            data["victims"] = run_victims(out)
            json.dump(data, open(path, "w"))
    analyze(data, out)


if __name__ == "__main__":
    main()
