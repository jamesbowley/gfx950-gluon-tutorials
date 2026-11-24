"""TLB: warm against cold translations by rotation footprint alone.

The same kernel runs back to back in a graph (rotating.measure) over a footprint of 1 to
128 GiB. The data is cold at every footprint (HBM/D at its plateau from 1 GiB on), there is no
extra dispatch, so the only thing that changes is how many translations the kernel needs
between two visits to the same pages: with 2 MiB fragments, 512 at 1 GiB and 65,536 at
128 GiB, against about 16,384 UTCL2 entries per XCD (Chips and Cheese, MI300X).

Kernels:
  read64  streaming read, D = 64 MiB per dispatch, one slab used as a ring (rot_read's layout)
  read16  the same at D = 16 MiB, where start-up misses are a larger share of the time
  skinny  AITER's skinny GEMM (M = 64, N = 65536, K = 1024), separate input sets
The read kernels stamp s_memtime / s_memrealtime (the clock inside the last dispatch). One
process per point (fresh allocations) under rocprofv3 --kernel-trace; the firmware sampler
gives clock, power and HBM traffic. A counter pass (--pmc) gives UTCL1 translation counts.

    HIP_VISIBLE_DEVICES=0 python tlb.py --out results/tlb
    HIP_VISIBLE_DEVICES=0 python tlb.py --out results/tlb --pmc
    python tlb.py --out results/tlb --plot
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
import triton
import triton.language as tl

from icache import _clean, _env, load

HERE = os.path.dirname(os.path.abspath(__file__))
FOOT_GIB = [1, 4, 16, 32, 64, 128]
KERNELS = dict(read64=64, read16=16, skinny=None)
BLOCK, UNROLL, NPROG = 1024, 4, 256 * 8
CH = BLOCK * UNROLL
SKINNY_K = 1024
GROUPS = [
    "TCP_UTCL1_TRANSLATION_MISS_sum TCP_UTCL1_TRANSLATION_HIT_sum TCP_UTCL1_REQUEST_sum GRBM_UTCL2_BUSY",
    "TCP_UTCL1_TRANSLATION_MISS_UNDER_MISS_sum TCP_UTCL1_STALL_MULTI_MISS_sum "
    "TCP_UTCL1_STALL_UTCL2_REQ_OUT_OF_CREDITS_sum GRBM_GUI_ACTIVE",
    "TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum TCC_EA0_RDREQ_DRAM_sum",
]


@triton.jit
def _clocks():
    return tl.inline_asm_elementwise("s_memtime $0\ns_memrealtime $1\ns_waitcnt lgkmcnt(0)", "=s,=s", [],
                                     dtype=(tl.int64, tl.int64), is_pure=False, pack=1)


@triton.jit
def tlb_read_kernel(x_ptr, out_ptr, stamp_ptr, base_c, n_c, BLOCK: tl.constexpr, UNROLL: tl.constexpr,
                    NPROG: tl.constexpr):
    """rot_read's ring read (forward order, the window never wraps), with each program's start and
    end on the shader clock and the 100 MHz clock."""
    c0, r0 = _clocks()
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in range(pid, n_c, NPROG):
        off = (base_c + c).to(tl.int64) * (BLOCK * UNROLL)
        for u in tl.static_range(UNROLL):
            acc += tl.load(x_ptr + off + u * BLOCK + offs)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))
    c1, r1 = _clocks()
    tl.store(stamp_ptr + 4 * pid, c0)
    tl.store(stamp_ptr + 4 * pid + 1, c1)
    tl.store(stamp_ptr + 4 * pid + 2, r0)
    tl.store(stamp_ptr + 4 * pid + 3, r1)


def points():
    return [dict(kernel=k, foot_gib=f) for k in KERNELS for f in FOOT_GIB]


def build(p):
    """(launchers of one period, info)"""
    import torch
    from timing_common import kernels
    foot = p["foot_gib"] * 2**30
    free, _ = torch.cuda.mem_get_info()
    if foot + 8 * 2**30 > free:
        raise SystemExit(f"footprint {p['foot_gib']} GiB needs more than the {free / 2**30:.0f} GiB free")
    if p["kernel"] == "skinny":
        torch.manual_seed(1234)
        launch, check, info = kernels.make_skinny(SKINNY_K)
        check()
        fs = [launch]
        for s in range(1, max(1, round(foot / info["bytes"]))):
            torch.manual_seed(1234 + s)
            fs.append(kernels.make_skinny(SKINNY_K)[0])
        return fs, dict(info, sets=len(fs), name=info["name"], stamps=None)
    d_c = KERNELS[p["kernel"]] * 2**20 // 4 // CH
    sets = max(1, foot // (d_c * CH * 4))
    x = torch.randn(sets * d_c * CH, device="cuda")
    out = torch.empty(NPROG, device="cuda")
    stamps = torch.zeros((NPROG, 4), device="cuda", dtype=torch.int64)
    fs = [lambda b=b: tlb_read_kernel[(NPROG,)](x, out, stamps, b * d_c, d_c, BLOCK=BLOCK, UNROLL=UNROLL,
                                                 NPROG=NPROG, num_warps=4) for b in range(sets)]
    fs[1 % sets]()
    torch.cuda.synchronize()
    ref = x[(1 % sets) * d_c * CH:((1 % sets) + 1) * d_c * CH].double().sum().item()
    assert abs(out.double().sum().item() - ref) < 1e-2 * (d_c * CH) ** 0.5, "tlb_read_kernel check"
    info = dict(kernel=p["kernel"], name="tlb_read_kernel", bytes=d_c * CH * 4, sets=sets, stamps=stamps,
                tensors=(x, out, stamps))
    return fs, info


def worker(spec, path):
    import torch
    from timing_common import kernels, pm_sampler as pm, rotating
    p = json.loads(spec)
    fs, info = build(p)
    npz = path.replace(".json", "_pm.npz")
    r = rotating.measure(fs, info["bytes"], npz, pm.bdf_of_current_device(), warmup=0.5, seconds=1.0,
                         min_d=max(128, len(fs)), trace_min=max(1024, len(fs)))
    os.remove(npz)
    torch.cuda.synchronize()
    r.update(p, name=info["name"], bytes=info["bytes"], sets=info["sets"],
             footprint=info["bytes"] * info["sets"])
    if info["stamps"] is not None:
        s = info["stamps"].double()
        r.update(stamp_mhz=kernels.clock_mhz(info["stamps"]), stamp_cycles=float((s[:, 1] - s[:, 0]).median()))
    json.dump(r, open(path, "w"))


def pmc_worker(spec, path):
    import torch
    p = json.loads(spec)
    fs, info = build(p)
    for f in fs:
        f()
    torch.cuda.synchronize()
    keep = min(len(fs), 64)
    for f in fs[:keep]:
        f()
    torch.cuda.synchronize()
    json.dump(dict(name=info["name"], keep=keep), open(path, "w"))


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
    d = [(int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3 for r in csv.DictReader(open(path))
         if r["Kernel_Name"].startswith(m["name"])]
    m.update(a_us=float(np.median(d)), a_us_p10=float(np.percentile(d, 10)),
             a_us_p90=float(np.percentile(d, 90)), a_n=len(d))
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
            res[cname] = float(np.median([vals[k] for k in sorted(vals)][-m["keep"]:]))
        _clean(out, t)
    return res


def summarize(out):
    runs, pmc = load(out, "runs.jsonl"), load(out, "pmc.jsonl")
    rows = []
    for pt in points():
        rs = [r for r in runs if r["kernel"] == pt["kernel"] and r["foot_gib"] == pt["foot_gib"]]
        if not rs:
            continue
        mean = lambda k: float(np.mean([r[k] for r in rs])) if all(r.get(k) is not None for r in rs) else None
        row = dict(pt, n=len(rs), sets=rs[0]["sets"], d_mib=rs[0]["bytes"] / 2**20, a_us=mean("a_us"),
                   a_us_min=float(min(r["a_us"] for r in rs)), a_us_max=float(max(r["a_us"] for r in rs)),
                   us=mean("us"), hbm_over_d=mean("hbm_over_d"), clk=mean("clk_mean_mhz"),
                   slowest_xcd=mean("clk_slowest_xcd_mhz"), socket_w=mean("socket_w"), stamp_mhz=mean("stamp_mhz"),
                   fragments_2m=rs[0]["footprint"] / 2**21)
        clk = row["stamp_mhz"] or row["clk"]
        row["a_kcycles"] = row["a_us"] * clk / 1e3 if clk else None
        c = [r for r in pmc if r["kernel"] == pt["kernel"] and r["foot_gib"] == pt["foot_gib"]]
        if c:
            cc = c[0]["counters"]
            g = lambda k: cc.get(k, float("nan"))
            row.update(utcl1_miss=g("TCP_UTCL1_TRANSLATION_MISS_sum"), utcl1_hit=g("TCP_UTCL1_TRANSLATION_HIT_sum"),
                       utcl1_req=g("TCP_UTCL1_REQUEST_sum"), utcl2_busy=g("GRBM_UTCL2_BUSY"),
                       gui_active=g("GRBM_GUI_ACTIVE"), miss_under_miss=g("TCP_UTCL1_TRANSLATION_MISS_UNDER_MISS_sum"),
                       l2_hit=g("TCC_HIT_sum") / (g("TCC_HIT_sum") + g("TCC_MISS_sum")))
        rows.append(row)
    for r in rows:
        b = [x for x in rows if x["kernel"] == r["kernel"] and x["foot_gib"] == FOOT_GIB[0]]
        if b and b[0]["a_us"] and r["a_kcycles"] and b[0]["a_kcycles"]:
            r["us_vs_1g"] = r["a_us"] / b[0]["a_us"]
            r["cycles_vs_1g"] = r["a_kcycles"] / b[0]["a_kcycles"]
    return rows


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = summarize(out)
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
    f = lambda v, n=2: "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{n}f}"
    L = ["Traced duration of the kernel (median per run, mean over runs, min to max), against the 1 GiB "
         "footprint in us and in cycles (clock inside the kernel for the reads, firmware clock for the GEMM).", "",
         "| kernel | D MiB | footprint GiB | sets | 2 MiB fragments | us (min to max) | us vs 1 GiB | "
         "cycles vs 1 GiB | HBM/D | clock MHz | slowest XCD MHz | socket W | UTCL1 miss | UTCL1 hit | "
         "UTCL2 busy / GUI active | L2 hit |", "|" + "---|" * 16]
    for r in rows:
        ub = r.get("utcl2_busy", float("nan")) / r["gui_active"] if r.get("gui_active") else None
        L.append(f"| {r['kernel']} | {f(r['d_mib'], 0)} | {r['foot_gib']} | {r['sets']} | {f(r['fragments_2m'], 0)} | "
                 f"{f(r['a_us'])} ({f(r['a_us_min'])} to {f(r['a_us_max'])}) | {f(r.get('us_vs_1g'), 3)} | "
                 f"{f(r.get('cycles_vs_1g'), 3)} | {f(r['hbm_over_d'], 3)} | {f(r['stamp_mhz'] or r['clk'], 0)} | "
                 f"{f(r['slowest_xcd'], 0)} | {f(r['socket_w'], 0)} | {f(r.get('utcl1_miss'), 0)} | "
                 f"{f(r.get('utcl1_hit'), 0)} | {f(ub, 3)} | {f(r.get('l2_hit'), 3)} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for k in KERNELS:
        rs = sorted([r for r in rows if r["kernel"] == k], key=lambda r: r["foot_gib"])
        if not rs:
            continue
        x = [r["foot_gib"] for r in rs]
        axs[0].plot(x, [r.get("us_vs_1g") for r in rs], "o-", ms=4, label=k)
        axs[1].plot(x, [r.get("cycles_vs_1g") for r in rs], "o-", ms=4, label=k)
        axs[2].plot(x, [r["hbm_over_d"] for r in rs], "o-", ms=4, label=k)
    for ax, yl, lim in zip(axs, ("time / time at 1 GiB", "cycles / cycles at 1 GiB", "HBM bytes per dispatch / D"),
                           ((0.95, 1.10), (0.95, 1.10), (0.95, 1.05))):
        ax.set(xscale="log", xlabel="rotation footprint (GiB)", ylabel=yl, ylim=lim)
        ax.minorticks_off()
        ax.set_xticks(FOOT_GIB, [str(v) for v in FOOT_GIB])
        ax.axhline(1, color="0.6", lw=0.8)
        ax.axvline(32, color="0.8", ls="--", lw=0.8)
        ax.grid(alpha=0.3)
    axs[0].legend()
    fig.suptitle("TLB: the same kernel with data cold, rotation footprint 1 to 128 GiB (dashed: 16,384 x 2 MiB)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "tlb.png"), dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tlb")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--pmc", action="store_true")
    ap.add_argument("--only", default=None)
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
    pts = points()
    sel = range(len(pts)) if a.only is None else [int(v) for v in a.only.split(",")]
    if a.pmc:
        with open(os.path.join(out, "pmc.jsonl"), "a") as fo:
            for i in sel:
                c = run_pmc(pts[i], out, f"c{i}")
                fo.write(json.dumps(dict(pts[i], counters=c)) + "\n")
                fo.flush()
                print(f"pmc {pts[i]}: UTCL1 miss {c.get('TCP_UTCL1_TRANSLATION_MISS_sum')}", flush=True)
        return plot(out)
    runs = [(i, rep) for rep in range(a.repeats) for i in sel]
    random.Random(0).shuffle(runs)
    with open(os.path.join(out, "runs.jsonl"), "a") as fo:
        for j, (i, rep) in enumerate(runs):
            m = run(pts[i], out, f"t{i}_r{rep}")
            m["rep"] = rep
            fo.write(json.dumps(m) + "\n")
            fo.flush()
            print(f"{j + 1}/{len(runs)} {pts[i]}: {m['a_us']:.2f} us, HBM/D {m.get('hbm_over_d', 0):.3f}, "
                  f"clock {m.get('clk_mean_mhz', 0):.0f}", flush=True)
    plot(out)


if __name__ == "__main__":
    main()
