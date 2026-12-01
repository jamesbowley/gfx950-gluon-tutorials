"""Where does the HBM shortfall of the non-temporal (.cg) 64 MiB read come from?

In the long runs the firmware's DRAM counter shows 0.9688 of the bytes a 9-set ring of 64 MiB .cg
reads moves (2.00 MiB per dispatch, constant), although a 512 MiB default-hint read runs after
allocation. Each variant below is one process: the ring is built, optionally flushed, a graph of at
least 4 ms is captured and replayed back to back for SECONDS; HBM bytes are the firmware's DRAM
bandwidth integrated between two reads of pm_metrics around the timed replays (no sampler).

    base        9 sets, 512 MiB flush after allocation (as stop_longsets)
    flush2g     the flush read is 2 GiB
    noflush     no flush read
    lateflush   512 MiB flush after the graph was captured and tried, straight before the timed replays
    sets1 / sets3 / sets30 / sets100    other ring sizes (is the shortfall per lap or per dispatch?)
    clear       after every .cg dispatch, a default-hint 64 MiB read of one scratch buffer (which stays in
                the Infinity Cache, so it adds no HBM traffic once warm, and refills L2 every time)
    plain       default loads, same shape (the counter's reference: 1.000)
    std_cg      .cg loads in stop_common's launch shape

--pmc: the base ring launched eagerly under rocprofv3 --pmc, once per counter group: L2 hits and misses,
requests to memory, streaming requests, per dispatch (median over the kept dispatches). rocprofv3 resets
L2 before every dispatch, so these show what one dispatch does to an empty L2, not what survives a lap.
The eager loop lasts a few ms, too short for the firmware counter (1 ms ticks), so no HBM / D is reported for it.

    HIP_VISIBLE_DEVICES=5 python3 nt_residue.py          # -> results/stop/nt_residue/summary.md
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

import stop_common as sc
from timing_common import pm_sampler as pm

OUT = os.path.join(sc.RESULTS, "nt_residue")
SECONDS = 6.0
D_MIB = 64
VARIANTS = ["base", "flush2g", "noflush", "lateflush", "sets1", "sets3", "sets30", "sets100", "clear", "plain", "std_cg"]
GROUPS = ["TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum TCC_EA0_RDREQ_LEVEL_sum",
          "TCC_EA0_RDREQ_32B_sum TCC_EA0_RDREQ_64B_sum TCC_EA0_RDREQ_128B_sum TCC_EA0_RDREQ_DRAM_sum",
          "TCC_STREAMING_REQ_sum TCC_NC_REQ_sum TCC_UC_REQ_sum TCC_REQ_sum",
          "TCC_READ_sum TCC_NORMAL_EVICT_sum TCC_BYPASS_REQ_sum TCC_EA0_RD_UNCACHED_32B_sum"]
EAGER_LAPS, EAGER_KEEP_LAPS = 40, 20


def dram(bdf):
    d = pm.decode(open(f"/sys/bus/pci/devices/{bdf}/pm_metrics", "rb").read(pm.READ_BYTES))
    return float(d["DramBandwidthAcc"]), float(d["AccumulationCounter"]), float(d["Timestamp"])


def hbm_bytes(a, b):
    """HBM bytes between two dram() readings: mean GB/s over the ticks x elapsed time."""
    return (b[0] - a[0]) / pm.FIX / (b[1] - a[1]) * (b[2] - a[2]) * pm.TS_S * 1e9


def flush(nbytes):
    import torch
    from timing_common import kernels
    launch, _, info = kernels.make_read(nbytes)
    launch()
    torch.cuda.synchronize()
    del info["tensors"]


def worker(spec):
    import torch
    import stop_longsets as sl
    from timing_common import boundary, graph_time
    v = spec["variant"]
    sets = dict(sets1=1, sets3=3, sets30=30, sets100=100).get(v, 9)
    shape = sl.STD if v == "std_cg" else sl.TUNED
    cache = "" if v == "plain" else ".cg"
    launchers, D = [], None
    for s in range(sets):
        torch.manual_seed(s)
        launch, check, inf = sl.make_read_gen(D_MIB * sc.MIB, cache=cache, **shape)
        if s == 0:
            check()
        launchers.append(launch)
        D = inf["bytes"]
    torch.cuda.synchronize()
    if v == "flush2g":
        flush(2 ** 31)
    elif v != "noflush":
        flush(sc.FLUSH_BYTES)
    if v == "clear":
        scratch, _, _ = sl.make_read_gen(D_MIB * sc.MIB, cache="", **sl.STD)
        launchers = [f for l in launchers for f in (l, scratch)]
    bdf = spec["bdf"]
    res = dict(spec, sets=sets, set_bytes=D)
    if v == "eager" or spec.get("pmc"):
        laps = EAGER_LAPS
        for i in range((laps - EAGER_KEEP_LAPS) * sets):
            launchers[i % sets]()
        torch.cuda.synchronize()
        a = dram(bdf)
        t0 = time.perf_counter()
        for i in range(EAGER_KEEP_LAPS * sets):
            launchers[i % sets]()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        time.sleep(0.02)
        b = dram(bdf)
        n = EAGER_KEEP_LAPS * sets
        res.update(dispatches=n, us=(t1 - t0) / n * 1e6, hbm_over_d=hbm_bytes(a, b) / (n * D), keep=n, name="read_gen_kernel")
    else:
        g, n, _ = sc.graph(launchers)
        torch.cuda.synchronize()
        if v == "lateflush":
            flush(sc.FLUSH_BYTES)
        for _ in range(20):
            g.replay()
        torch.cuda.synchronize()
        a = dram(bdf)
        r = boundary.run(g, SECONDS * spec["scale"])
        torch.cuda.synchronize()
        time.sleep(0.02)
        b = dram(bdf)
        per = 2 if v == "clear" else 1      # dispatches per .cg read
        cg = r["replays"] * n / per
        res.update(dispatches=int(cg), us=float(r["us"].mean() / n * per), hbm_over_d=hbm_bytes(a, b) / (cg * D), graph_n=n)
    res["missing_mib_per_dispatch"] = (1 - res["hbm_over_d"]) * D / sc.MIB
    res["missing_mib_per_lap"] = res["missing_mib_per_dispatch"] * sets
    sc.save_json(spec["path"], res)


PATTERNS = ["S", "S A", "S A A", "S A A A", "S A A A A A", "S A B A", "S A B C A", "A", "A B", "S a", "S A a", "S a A A"]


def pattern_worker(spec):
    """One repeated sequence of 64 MiB reads: S a default-hint read of a scratch buffer (it stays in the Infinity
    Cache, so it adds no HBM traffic, and it refills L2); A, B, C .cg reads of three other buffers; a a default-hint
    read of buffer A. Result: HBM MiB per sequence, against 64 MiB for every read that is not S."""
    import torch
    import stop_longsets as sl
    from timing_common import boundary, graph_time
    toks = spec["pattern"].split()
    bufs = {}

    def reader(name, cache, shape):
        import torch as _t
        if name not in bufs:
            _t.manual_seed(len(bufs))
            n_elem = D_MIB * sc.MIB // 4
            bufs[name] = (_t.randn(n_elem, device="cuda", dtype=_t.float32), n_elem)
        x, n_elem = bufs[name]
        nprog = 256 * shape["ppc"]
        out = _t.empty(nprog, device="cuda", dtype=_t.float32)
        return lambda: sl.read_gen_kernel[(nprog,)](x, out, n_elem, BLOCK=shape["block"], UNROLL=shape["unroll"], NPROG=nprog,
                                                    CACHE=cache, num_warps=4)

    mk = {"S": lambda: reader("S", "", sl.STD), "A": lambda: reader("A", ".cg", sl.TUNED), "B": lambda: reader("B", ".cg", sl.TUNED),
          "C": lambda: reader("C", ".cg", sl.TUNED), "a": lambda: reader("A", "", sl.STD)}
    fs = [mk[t]() for t in toks]
    for f in fs:
        f()
    torch.cuda.synchronize()
    flush(sc.FLUSH_BYTES)
    reps = max(1, int(np.ceil(4000 / (11.0 * len(fs)))))
    g = graph_time._graph(fs, len(fs) * reps)
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    a = dram(spec["bdf"])
    r = boundary.run(g, 3.0)
    torch.cuda.synchronize()
    time.sleep(0.02)
    b = dram(spec["bdf"])
    seqs = r["replays"] * reps
    sc.save_json(spec["path"], dict(spec, sequences=int(seqs), hbm_mib_per_seq=hbm_bytes(a, b) / seqs / sc.MIB,
                                    expected_mib=D_MIB * sum(t != "S" for t in toks), us_per_seq=float(r["us"].mean() / reps)))


CONC_PROGRAMS = [16, 64, 256, 1024, 4096]
CONC_BLOCKS = [4096, 1024]     # elements per load of one program: 16 KiB and 4 KiB
CONC_SETS = [1, 9]


def conc_worker(spec):
    """A ring of 64 MiB .cg reads with a chosen number of programs and block size (one load per program per step):
    fewer programs or smaller blocks mean fewer L2 misses in flight. HBM / D as in worker()."""
    import torch
    import stop_longsets as sl
    from timing_common import boundary
    nprog, block, sets = spec["nprog"], spec["block"], spec["sets"]
    n_elem = D_MIB * sc.MIB // 4
    fs = []
    for s in range(sets):
        torch.manual_seed(s)
        x = torch.randn(n_elem, device="cuda", dtype=torch.float32)
        out = torch.empty(nprog, device="cuda", dtype=torch.float32)
        fs.append(lambda x=x, out=out: sl.read_gen_kernel[(nprog,)](x, out, n_elem, BLOCK=block, UNROLL=1, NPROG=nprog,
                                                                    CACHE=spec["cache"], num_warps=4))
    fs[0]()
    torch.cuda.synchronize()
    flush(sc.FLUSH_BYTES)
    g, n, _ = sc.graph(fs)
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    a = dram(spec["bdf"])
    r = boundary.run(g, 3.0)
    torch.cuda.synchronize()
    time.sleep(0.02)
    b = dram(spec["bdf"])
    D = n_elem * 4
    disp = r["replays"] * n
    us = float(r["us"].mean() / n)
    h = hbm_bytes(a, b) / (disp * D)
    sc.save_json(spec["path"], dict(spec, us=us, tbs=D / (us * 1e-6) / 1e12, hbm_over_d=h, missing_mib_per_dispatch=(1 - h) * D / sc.MIB,
                                    missing_mib_per_lap=(1 - h) * D / sc.MIB * sets))


def run_pmc(out, bdf):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    res = {}
    for gi, group in enumerate(GROUPS):
        tag = f"pmc_g{gi}"
        meta = os.path.join(out, tag + ".json")
        spec = dict(variant="base", pmc=True, bdf=bdf, scale=1.0, path=meta)
        cmd = ["rocprofv3", "--pmc", *group.split(), "--output-format", "csv", "-d", out, "-o", tag, "--",
               sys.executable, os.path.abspath(__file__), "--worker", json.dumps(spec)]
        pr = subprocess.run(cmd, cwd=sc.HERE, env=env, capture_output=True, text=True)
        if pr.returncode or not os.path.exists(meta):
            print(pr.stderr[-1500:])
            raise SystemExit(f"{tag} failed")
        m = json.load(open(meta))
        csvp = glob.glob(os.path.join(out, "**", f"{tag}_counter_collection.csv"), recursive=True)[0]
        per = {}
        for r in csv.DictReader(open(csvp)):
            if r["Kernel_Name"].startswith(m["name"]):
                per.setdefault(r["Counter_Name"], {})[int(r["Dispatch_Id"])] = float(r["Counter_Value"])
        for cname, vals in per.items():
            res[cname] = float(np.median([vals[k] for k in sorted(vals)][-m["keep"]:]))
        res.setdefault("_runs", []).append(dict(group=group, hbm_over_d=m["hbm_over_d"], us=m["us"]))
        for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
            if os.path.isfile(f):
                os.remove(f)
        os.remove(meta)
    sc.save_json(os.path.join(out, "pmc.json"), res)
    return res


def summary(out):
    L = ["# The HBM shortfall of the non-temporal 64 MiB read", "",
         f"Ring of 64 MiB .cg reads (tuned shape unless stated), graph replays for {SECONDS:g} s; HBM bytes from the firmware's DRAM "
         "counter between two reads around the timed part. Missing: bytes the kernel read that did not come from HBM.", ""]
    rows = []
    for v in VARIANTS:
        p = os.path.join(out, v + ".json")
        if os.path.exists(p):
            m = json.load(open(p))
            rows.append([v, m["sets"], f"{m['us']:.3f}", f"{m['hbm_over_d']:.4f}", f"{m['missing_mib_per_dispatch']:.2f}",
                         f"{m['missing_mib_per_lap']:.1f}"])
    L += sc.md_table(["variant", "sets", "us per .cg dispatch", "HBM / D", "missing MiB per dispatch", "missing MiB per lap"], rows)
    p = os.path.join(out, "pmc.json")
    if os.path.exists(p):
        c = json.load(open(p))
        D = D_MIB * sc.MIB
        g = lambda k: c.get(k, float("nan"))
        rd = 32 * g("TCC_EA0_RDREQ_32B_sum") + 64 * g("TCC_EA0_RDREQ_64B_sum") + 128 * g("TCC_EA0_RDREQ_128B_sum")
        L += ["", "## L2 counters under rocprofv3 --pmc (base variant, eager launches, median per dispatch)", ""]
        L += sc.md_table(["counter", "per dispatch"], [[k, f"{v:,.0f}"] for k, v in sorted(c.items()) if not k.startswith("_")])
        L += ["", f"- L2 hit fraction: {g('TCC_HIT_sum') / (g('TCC_HIT_sum') + g('TCC_MISS_sum')):.4f} "
                  f"({g('TCC_HIT_sum') * 128 / sc.MIB:.2f} MiB at 128 B per line)",
              f"- bytes L2 requested from memory / D: {rd / D:.4f}",
              f"- streaming requests / all requests: {g('TCC_STREAMING_REQ_sum') / g('TCC_REQ_sum'):.4f}",
              f"- memory read latency: {g('TCC_EA0_RDREQ_LEVEL_sum') / g('TCC_EA0_RDREQ_sum'):.1f} cycles",
              f"- misses that evicted a line: {g('TCC_NORMAL_EVICT_sum'):,.0f} of {g('TCC_MISS_sum'):,.0f}; the others filled an empty "
              f"slot, {(g('TCC_MISS_sum') - g('TCC_NORMAL_EVICT_sum')) * 128 / sc.MIB:.1f} MiB at 128 B per line"]
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    print(txt)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        spec = json.loads(sys.argv[2])
        return pattern_worker(spec) if "pattern" in spec else conc_worker(spec) if "nprog" in spec else worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--pmc", action="store_true", help="also the L2 counters under rocprofv3")
    ap.add_argument("--patterns", action="store_true", help="only the read sequences (PATTERNS) -> patterns.md")
    ap.add_argument("--concurrency", action="store_true", help="only the residue against programs and block size -> concurrency.md")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.patterns:
        bdf = sc.visible_bdf()
        rows = []
        for i, pat in enumerate(PATTERNS):
            path = os.path.join(a.out, f"pattern_{i}.json")
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", json.dumps(dict(pattern=pat, bdf=bdf, path=path))],
                               cwd=sc.HERE, capture_output=True, text=True)
            if p.returncode or not os.path.exists(path):
                print(p.stderr[-1500:])
                raise SystemExit(f"{pat} failed")
            m = json.load(open(path))
            rows.append([pat, f"{m['expected_mib']}", f"{m['hbm_mib_per_seq']:.1f}", f"{m['expected_mib'] - m['hbm_mib_per_seq']:.1f}",
                         f"{m['us_per_seq']:.1f}"])
            print(rows[-1], flush=True)
        L = ["# Sequences of 64 MiB reads: how much comes from cache", "",
             "S: default-hint read of a scratch buffer (served from the Infinity Cache; refills L2). A, B, C: .cg reads of three buffers. "
             "a: default-hint read of buffer A. Each sequence repeated back to back for 3 s.", ""]
        L += sc.md_table(["sequence", "MiB read, S excluded", "MiB from HBM", "MiB from cache", "us per sequence"], rows)
        open(os.path.join(a.out, "patterns.md"), "w").write("\n".join(L) + "\n")
        return
    if a.concurrency:
        bdf = sc.visible_bdf()
        rows = []
        for cache in (".cg", ""):
            for block in CONC_BLOCKS:
                for nprog in CONC_PROGRAMS:
                    if cache == "" and (block != 4096 or nprog not in (256, 4096)):
                        continue                      # default loads: two reference points only
                    row = [".cg" if cache else "default", nprog, f"{block * 4 // 1024} KiB"]
                    for sets in CONC_SETS:
                        path = os.path.join(a.out, f"conc_{'cg' if cache else 'pl'}_{nprog}_{block}_{sets}.json")
                        spec = dict(nprog=nprog, block=block, sets=sets, cache=cache, bdf=bdf, path=path)
                        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", json.dumps(spec)], cwd=sc.HERE,
                                           capture_output=True, text=True)
                        if p.returncode or not os.path.exists(path):
                            print(p.stderr[-1500:])
                            raise SystemExit(f"{spec} failed")
                        m = json.load(open(path))
                        row += [f"{m['tbs']:.2f}", f"{m['hbm_over_d']:.4f}", f"{m['missing_mib_per_lap']:.1f}"]
                    rows.append(row)
                    print(row, flush=True)
        L = ["# The .cg residue against the number of programs and the load size", "",
             "64 MiB reads, one load per program per step, ring of 1 or 9 buffers, 512 MiB default-hint flush after allocation, "
             "graph replays for 3 s. Missing: MiB per lap of the ring that did not come from HBM.", ""]
        L += sc.md_table(["loads", "programs", "bytes per load", "1 buffer: TB/s", "HBM / D", "missing MiB per lap",
                          "9 buffers: TB/s", "HBM / D", "missing MiB per lap"], rows)
        open(os.path.join(a.out, "concurrency.md"), "w").write("\n".join(L) + "\n")
        return
    if not a.summary:
        bdf = sc.visible_bdf()
        for v in [x for x in a.variants.split(",") if x]:
            path = os.path.join(a.out, v + ".json")
            spec = dict(variant=v, bdf=bdf, scale=a.scale, path=path)
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", json.dumps(spec)], cwd=sc.HERE,
                               capture_output=True, text=True)
            if p.returncode or not os.path.exists(path):
                print(p.stderr[-1500:])
                raise SystemExit(f"{v} failed")
            m = json.load(open(path))
            print(f"{v}: HBM/D {m['hbm_over_d']:.4f}, missing {m['missing_mib_per_dispatch']:.2f} MiB per dispatch", flush=True)
        if a.pmc:
            run_pmc(a.out, bdf)
    summary(a.out)


if __name__ == "__main__":
    main()
