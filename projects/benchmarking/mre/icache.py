"""Instruction cache: the s_icache_inv flush kernel against rotating copies of the same code.

Kernel A is timed back to back in a graph (rotating.measure) under six conditions:
  warm         [A]                  the same code every dispatch
  dummy        [D, A]               D = the flush kernel without s_icache_inv (cost of a dispatch)
  flush        [F, A]               F = ck_tile's flush_icache (60 one-wave workgroups per CU)
  copies_l2    [A_1 .. A_N]         N x code of about 1 MiB: past the 64 KB icache, inside L2
  copies_mall  [A_1 .. A_N]         about 32 MiB: past L2, inside the 256 MiB Infinity Cache
  copies_hbm   [A_1 .. A_N]         about 512 MiB: code from HBM
  dummy_read   [D, R, A]            R = a 512 MiB read (evicts L2 and the Infinity Cache)
  flush_read   [F, R, A]            the flush plus the read: the cheap way to get code from HBM
A_i are loads of the same binary at different code addresses (kernels.copies), so the copies
conditions add no dispatch. Each module load takes its own 2 MiB, so N is capped at MAX_COPIES.

Kernels: the straight-line kernel (kernels.make_straight, code 16 to 256 KB, 1 or 4 waves per
SIMD, data none) and the skinny and square GEMMs with one warm data set or a cold rotation over
>= 1 GiB. One process per point under rocprofv3 --kernel-trace (A's own duration, F's duration,
the gap before A); the firmware sampler gives clock, power and HBM traffic; the straight kernel
also stamps s_memtime / s_memrealtime (the clock inside the last dispatch). A counter pass
(--pmc, counts only) checks where the code comes from.

    HIP_VISIBLE_DEVICES=0 python icache.py --out results/icache
    HIP_VISIBLE_DEVICES=0 python icache.py --out results/icache --pmc
    python icache.py --out results/icache --plot
"""

import argparse
import csv
import glob
import json
import math
import os
import random
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_CONDS = ["warm", "dummy", "flush", "copies_l2", "copies_mall", "copies_hbm"]
READ_CONDS = ["dummy_read", "flush_read"]
CONDS = BASE_CONDS + READ_CONDS
PRE = dict(dummy=1, flush=1, dummy_read=2, flush_read=2)  # dispatches before each A
READ_MIB = 512
COPY_TARGET = dict(copies_l2=2**20, copies_mall=32 * 2**20, copies_hbm=512 * 2**20)
MAX_COPIES = 16384
CODE_KB = [16, 32, 64, 128, 256]
GEMMS = dict(skinny=1024, square=8192)
GROUPS = [
    "SQC_ICACHE_REQ SQC_ICACHE_HITS SQC_ICACHE_MISSES SQC_ICACHE_MISSES_DUPLICATE",
    "SQC_TC_INST_REQ SQ_IFETCH SQ_WAIT_INST_ANY SQ_WAVES SQ_BUSY_CYCLES",
    "TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum TCC_EA0_RDREQ_DRAM_sum",
    "TCP_UTCL1_TRANSLATION_MISS_sum TCP_UTCL1_TRANSLATION_HIT_sum GRBM_UTCL2_BUSY GRBM_GUI_ACTIVE",
]


def points(pmc=False):
    pts = [dict(kernel="straight", code_kb=kb, wps=w, data="none", cond=c)
           for kb in CODE_KB for w in ((1,) if pmc else (1, 4)) for c in BASE_CONDS]
    pts += [dict(kernel=k, K=kk, data=d, cond=c) for k, kk in GEMMS.items() for d in ("warm", "cold")
            for c in BASE_CONDS]
    # the read also evicts the GEMMs' data, so only their cold-data runs get it
    pts += [dict(kernel="straight", code_kb=kb, wps=w, data="none", cond=c)
            for kb in CODE_KB for w in ((1,) if pmc else (1, 4)) for c in READ_CONDS]
    pts += [dict(kernel=k, K=kk, data="cold", cond=c) for k, kk in GEMMS.items() for c in READ_CONDS]
    return pts


def build(p):
    """(launchers of one period, info of A, A's code bytes, copies)"""
    import torch
    from timing_common import kernels
    if p["kernel"] == "straight":
        launch, check, info = kernels.make_straight(p["code_kb"], p["wps"])
        check()
        data = [launch]
    else:
        mk = (lambda: kernels.make_skinny(p["K"])) if p["kernel"] == "skinny" else (lambda: kernels.make_square(p["K"]))
        torch.manual_seed(1234)
        launch, check, info = mk()
        check()
        data = [launch]
        if p["data"] == "cold":
            for s in range(1, max(1, math.ceil(2**30 / info["bytes"]))):
                torch.manual_seed(1234 + s)
                data.append(mk()[0])
    ck = data[0]()
    torch.cuda.synchronize()
    code = kernels.code_bytes(ck)
    c = p["cond"]
    n = 1
    if c == "warm":
        period = data
    elif c in ("dummy", "flush"):
        f = kernels.make_icache_flush(dummy=c == "dummy")[0]
        period = [g for d in data for g in (f, d)]
    elif c in READ_CONDS:
        f = kernels.make_icache_flush(dummy=c == "dummy_read")[0]
        r = kernels.make_read(READ_MIB * 2**20)[0]
        period = [g for d in data for g in (f, r, d)]
    else:
        n = max(2, math.ceil(COPY_TARGET[c] / code))
        n = min(MAX_COPIES, -(-n // len(data)) * len(data))
        period = kernels.copies(data, n)
    return period, info, code, n, len(data)


def worker(spec, path):
    import torch
    from timing_common import kernels, pm_sampler as pm, rotating
    p = json.loads(spec)
    period, info, code, n, n_sets = build(p)
    nbytes = code if p["kernel"] == "straight" else info["bytes"]
    npz = path.replace(".json", "_pm.npz")
    r = rotating.measure(period, nbytes, npz, pm.bdf_of_current_device(), warmup=0.5, seconds=1.0,
                         min_d=max(128, len(period)), trace_min=max(1024, len(period)))
    os.remove(npz)
    torch.cuda.synchronize()
    a_per_period = len(period) // (1 + PRE.get(p["cond"], 0))
    r.update(p, name=info["name"], a_bytes=info["bytes"], code_bytes=code, copies=n, sets=n_sets, period=len(period),
             code_footprint=code * n, us_per_a=r["us"] * len(period) / a_per_period)
    if "dram_gbps" in r:
        r["hbm_bytes_per_a"] = r["dram_gbps"] * 1e3 * r["us_per_a"]
    if p["kernel"] == "straight":
        s = info["stamps"].double()
        r.update(stamp_mhz=kernels.clock_mhz(info["stamps"]), stamp_cycles=float((s[:, 1] - s[:, 0]).median()),
                 stamp_us=float((s[:, 3] - s[:, 2]).median() / 100))
    json.dump(r, open(path, "w"))


def pmc_worker(spec, path):
    import torch
    p = json.loads(spec)
    period, info, code, n, n_sets = build(p)
    for f in period:
        f()
    torch.cuda.synchronize()
    keep = min(len(period), max(16, 256))
    for i in range(keep):
        period[i]()
    torch.cuda.synchronize()
    a_keep = keep // (1 + PRE.get(p["cond"], 0))
    json.dump(dict(name=info["name"], warm=len(period), keep=keep, a_keep=a_keep, code_bytes=code, copies=n),
              open(path, "w"))


def _clean(out, tag):
    for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
        os.remove(f)


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    env["ROT_TRACE"] = "1"
    return env


def run(p, out, tag):
    meta = os.path.join(out, tag + ".json")
    cmd = ["rocprofv3", "--kernel-trace", "--selected-regions", "--output-format", "csv", "-d", out, "-o", tag,
           "--", sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p), meta]
    pr = subprocess.run(cmd, cwd=HERE, env=_env(), capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(tag + " failed")
    m = json.load(open(meta))
    os.remove(meta)
    path = glob.glob(os.path.join(out, "**", f"{tag}_kernel_trace.csv"), recursive=True)[0]
    recs = sorted((int(r["Dispatch_Id"]), r["Kernel_Name"], int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
                  for r in csv.DictReader(open(path)))
    a_dur, f_dur, r_dur, gap = [], [], [], []
    for j, (_, name, s, e) in enumerate(recs):
        if name.startswith(m["name"]):
            a_dur.append((e - s) / 1e3)
            if j:
                gap.append((s - recs[j - 1][3]) / 1e3)
        elif name.startswith("icache_flush_kernel"):
            f_dur.append((e - s) / 1e3)
        elif name.startswith("read_kernel"):
            r_dur.append((e - s) / 1e3)
    if len(recs) != m["trace_n"]:
        print(f"warning: {tag}: trace has {len(recs)} dispatches, expected {m['trace_n']}")
    q = lambda x, v: float(np.percentile(x, v)) if x else None
    m.update(a_us=q(a_dur, 50), a_us_p10=q(a_dur, 10), a_us_p90=q(a_dur, 90), a_n=len(a_dur),
             f_us=q(f_dur, 50), r_us=q(r_dur, 50), gap_us=q(gap, 50))
    _clean(out, tag)
    return m


def run_pmc(p, out, tag):
    res = {}
    for gi, group in enumerate(GROUPS):
        t = f"{tag}_g{gi}"
        meta = os.path.join(out, t + ".json")
        cmd = ["rocprofv3", "--pmc", *group.split(), "--output-format", "csv", "-d", out, "-o", t, "--",
               sys.executable, os.path.abspath(__file__), "--pmc-worker", json.dumps(p), meta]
        pr = subprocess.run(cmd, cwd=HERE, env=_env(), capture_output=True, text=True)
        if pr.returncode:
            print(pr.stderr[-3000:])
            raise SystemExit(t + " failed")
        m = json.load(open(meta))
        os.remove(meta)
        csvp = glob.glob(os.path.join(out, "**", f"{t}_counter_collection.csv"), recursive=True)[0]
        per = {}
        for r in csv.DictReader(open(csvp)):
            if r["Kernel_Name"].startswith(m["name"]):
                per.setdefault(r["Counter_Name"], {})[int(r["Dispatch_Id"])] = float(r["Counter_Value"])
        for cname, vals in per.items():
            res[cname] = float(np.median([vals[k] for k in sorted(vals)][-m["a_keep"]:]))
        res.update(code_bytes=m["code_bytes"], copies=m["copies"])
        _clean(out, t)
    return res


def load(out, name):
    path = os.path.join(out, name)
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def key(r):
    return (r["kernel"], r.get("code_kb", r.get("K")), r.get("wps", 0), r["data"])


def summarize(out):
    runs, pmc = load(out, "runs.jsonl"), load(out, "pmc.jsonl")
    rows = []
    for pt in points():
        rs = [r for r in runs if key(r) == key(pt) and r["cond"] == pt["cond"]]
        if not rs:
            continue
        mean = lambda k: float(np.mean([r[k] for r in rs])) if all(r.get(k) is not None for r in rs) else None
        row = dict(pt, n=len(rs), code_bytes=rs[0]["code_bytes"], copies=rs[0]["copies"],
                   code_footprint_mib=rs[0]["code_footprint"] / 2**20, a_us=mean("a_us"),
                   a_us_min=float(min(r["a_us"] for r in rs)), a_us_max=float(max(r["a_us"] for r in rs)),
                   us_per_a=mean("us_per_a"), f_us=mean("f_us"), r_us=mean("r_us"), gap_us=mean("gap_us"),
                   clk=mean("clk_mean_mhz"), socket_w=mean("socket_w"), hbm_per_a=mean("hbm_bytes_per_a"),
                   stamp_mhz=mean("stamp_mhz"))
        clk = row["stamp_mhz"] or row["clk"]
        row["a_kcycles"] = row["a_us"] * clk / 1e3 if clk else None
        if pt["cond"] in READ_CONDS:
            pass  # the period's HBM traffic is the 512 MiB read
        elif pt["kernel"] == "straight":
            row["hbm_over_code"] = row["hbm_per_a"] / row["code_bytes"] if row["hbm_per_a"] is not None else None
        elif row["hbm_per_a"] is not None:
            row["hbm_over_d"] = row["hbm_per_a"] / rs[0]["a_bytes"]
        c = [r for r in pmc if key(r) == key(pt) and r["cond"] == pt["cond"]]
        if c:
            cc = c[0]["counters"]
            g = lambda k: cc.get(k, float("nan"))
            row.update(icache_miss=g("SQC_ICACHE_MISSES"), icache_hit=g("SQC_ICACHE_HITS"),
                       inst_req_l2=g("SQC_TC_INST_REQ"), wait_inst=g("SQ_WAIT_INST_ANY"),
                       l2_hit=g("TCC_HIT_sum") / (g("TCC_HIT_sum") + g("TCC_MISS_sum")),
                       ea_rd=g("TCC_EA0_RDREQ_sum"), ea_rd_dram=g("TCC_EA0_RDREQ_DRAM_sum"),
                       utcl1_miss=g("TCP_UTCL1_TRANSLATION_MISS_sum"), utcl2_busy=g("GRBM_UTCL2_BUSY"))
        rows.append(row)
    for r in rows:
        w = [x for x in rows if key(x) == key(r) and x["cond"] == "warm"]
        if w and w[0]["a_kcycles"] and r["a_kcycles"]:
            r["us_vs_warm"] = r["a_us"] / w[0]["a_us"]
            r["cycles_vs_warm"] = r["a_kcycles"] / w[0]["a_kcycles"]
            r["us_per_a_vs_warm"] = r["us_per_a"] / w[0]["us_per_a"]
    return rows


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = summarize(out)
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
    f = lambda v, n=2: "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{n}f}"
    L = ["A = the timed kernel. a_us: median traced duration of A (mean over repeats, min to max); per A: "
         "event-pair time per A dispatch, including the flush or dummy kernel; cycles and us vs warm: A's "
         "duration against the warm condition, in cycles (traced us x clock inside the kernel for straight, "
         "firmware clock for the GEMMs) and in us. HBM/code (straight): HBM bytes per dispatch over A's code size.",
         "", "| kernel | size | waves/SIMD | data | condition | copies | code MiB | A us (min to max) | per A us | "
         "F (/ R) us | gap us | clock MHz | us vs warm | cycles vs warm | HBM/code or HBM/D | icache misses | "
         "inst req to L2 | L2 hit | HBM read req | UTCL1 miss |",
         "|" + "---|" * 20]
    for r in rows:
        size = f"{r['code_kb']} KB" if r["kernel"] == "straight" else f"K={r['K']}"
        hb = r.get("hbm_over_code") if r["kernel"] == "straight" else r.get("hbm_over_d")
        L.append(f"| {r['kernel']} | {size} | {r.get('wps', '-')} | {r['data']} | {r['cond']} | {r['copies']} | "
                 f"{f(r['code_footprint_mib'], 1)} | {f(r['a_us'])} ({f(r['a_us_min'])} to {f(r['a_us_max'])}) | "
                 f"{f(r['us_per_a'])} | {f(r['f_us'])}{' / ' + f(r['r_us']) if r.get('r_us') else ''} | {f(r['gap_us'])} | {f(r['stamp_mhz'] or r['clk'], 0)} | "
                 f"{f(r.get('us_vs_warm'), 3)} | {f(r.get('cycles_vs_warm'), 3)} | {f(hb, 2)} | "
                 f"{f(r.get('icache_miss'), 0)} | {f(r.get('inst_req_l2'), 0)} | {f(r.get('l2_hit'), 3)} | "
                 f"{f(r.get('ea_rd_dram'), 0)} | {f(r.get('utcl1_miss'), 0)} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    for ci, wps in enumerate((1, 4)):
        for cond in CONDS:
            rs = sorted([r for r in rows if r["kernel"] == "straight" and r["wps"] == wps and r["cond"] == cond],
                        key=lambda r: r["code_kb"])
            if not rs:
                continue
            x = [r["code_kb"] for r in rs]
            axs[0][ci].plot(x, [r["a_us"] for r in rs], "o-", ms=4, lw=1.2, label=cond)
            axs[1][ci].plot(x, [r.get("cycles_vs_warm") for r in rs], "o-", ms=4, lw=1.2, label=cond)
        axs[0][ci].set(xscale="log", yscale="log", xlabel="code size (KB)", ylabel="A duration, traced (us)",
                       title=f"straight-line kernel, {wps} wave(s) per SIMD")
        axs[1][ci].set(xscale="log", xlabel="code size (KB)", ylabel="A cycles / warm cycles",
                       title=f"{wps} wave(s) per SIMD: against warm, in cycles")
        axs[1][ci].axhline(1, color="0.6", lw=0.8)
        for ax in axs[:, ci]:
            ax.minorticks_off()
            ax.set_xticks(CODE_KB, [str(k) for k in CODE_KB])
            ax.grid(alpha=0.3)
    axs[0][0].legend(fontsize=8)
    fig.suptitle("Instruction cache: warm, after a dummy or flush kernel, and rotating code copies", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "icache.png"), dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/icache")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--pmc", action="store_true", help="the counter pass instead of the timed runs")
    ap.add_argument("--only", default=None, help="comma list of point indices")
    ap.add_argument("--worker", nargs=2)
    ap.add_argument("--pmc-worker", nargs=2)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.worker:
        return worker(*a.worker)
    if a.pmc_worker:
        return pmc_worker(*a.pmc_worker)
    out = os.path.abspath(a.out)
    if a.plot:
        return plot(out)
    os.makedirs(out, exist_ok=True)
    pts = points(pmc=a.pmc)
    sel = range(len(pts)) if a.only is None else [int(v) for v in a.only.split(",")]
    if a.pmc:
        with open(os.path.join(out, "pmc.jsonl"), "a") as fo:
            for i in sel:
                c = run_pmc(pts[i], out, f"c{i}")
                fo.write(json.dumps(dict(pts[i], counters=c)) + "\n")
                fo.flush()
                print(f"pmc {i}/{len(pts)} {pts[i]}: icache misses {c.get('SQC_ICACHE_MISSES')}, "
                      f"L2 hits {c.get('TCC_HIT_sum')} misses {c.get('TCC_MISS_sum')}", flush=True)
        return plot(out)
    runs = [(i, rep) for rep in range(a.repeats) for i in sel]
    random.Random(0).shuffle(runs)
    with open(os.path.join(out, "runs.jsonl"), "a") as fo:
        for j, (i, rep) in enumerate(runs):
            m = run(pts[i], out, f"t{i}_r{rep}")
            m["rep"] = rep
            fo.write(json.dumps(m) + "\n")
            fo.flush()
            print(f"{j + 1}/{len(runs)} {pts[i]}: A {m['a_us']:.2f} us, per A {m['us_per_a']:.2f} us, "
                  f"copies {m['copies']}, clock {m.get('clk_mean_mhz', 0):.0f}", flush=True)
    plot(out)


if __name__ == "__main__":
    main()
