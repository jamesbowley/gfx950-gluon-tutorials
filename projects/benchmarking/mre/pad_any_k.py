"""Does row-stride padding matter away from the 16 KiB stride, and where in the load path does it cost?

AITER a16w16 GEMM 4096 x 4096 x K (fp16) at the tuned K values plus K 8192, A and B padded by pad_a
and pad_b bytes per row (stride 2 K + pad). 8 rotating sets, every tensor its own allocation (as
bench.py), graph_time, one process per round with the configurations shuffled.

--time  times every (K, pad, tile) with the firmware sampler running: clock, busy, power, PPT
        residency, so cycles = time x clock
--pmc   counters under rocprofv3 --pmc: per-bank tag-RAM requests, tag-conflict and pending stalls,
        TA coalescing and stalls, TCP stalling TA, UTCL1 misses, TCP misses, SQ busy, GRBM cycles
--ab    A-only against B-only padding, and the 128x256 / 256x128 tiles (BLOCK_K is fixed at 64 in
        AITER's kernel, so it is not swept)

    HIP_VISIBLE_DEVICES=0 python pad_any_k.py --time --pmc --ab --out results/mi355x/pad_any_k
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
SETS = 8
KS = [7168, 4224, 1536, 8192]
PADS_B = [0, 64, 128, 256, 512]
TILES = ["128x128", "256x256"]
PMC = [["TCP_TAGRAM0_REQ_sum", "TCP_TAGRAM1_REQ_sum", "TCP_TAGRAM2_REQ_sum", "TCP_TAGRAM3_REQ_sum"],
       ["TCP_READ_TAGCONFLICT_STALL_CYCLES_sum", "TCP_PENDING_STALL_CYCLES_sum", "TCP_TOTAL_CACHE_ACCESSES_sum",
        "GRBM_GUI_ACTIVE"],
       ["TA_BUFFER_COALESCED_READ_CYCLES_sum", "TA_BUFFER_COALESCEABLE_WAVEFRONTS_sum", "GRBM_GUI_ACTIVE"],
       ["TA_BUFFER_READ_WAVEFRONTS_sum", "TA_ADDR_STALLED_BY_TC_CYCLES_sum", "GRBM_GUI_ACTIVE"],
       ["TCP_TCP_TA_ADDR_STALL_CYCLES_sum", "TCP_UTCL1_TRANSLATION_MISS_sum", "TCP_CACHE_MISS",
        "TCP_TOTAL_CACHE_ACCESSES_sum"],
       ["SQ_BUSY_CYCLES", "TD_TC_STALL_sum", "TA_TA_BUSY_sum", "GRBM_GUI_ACTIVE"]]
# counters absent on this stack (rocprofv3 --list-avail): TA_BUFFER_COALESCABLE_ADDR_MULTICYCLED_CYCLES,
# TCP_READCONFLICT_STALL_CYCLES, TCP_UNALIGNED, TCC_EVICT
CORR = [("TCP_PENDING_STALL_CYCLES_sum", "TCP pending stall"), ("TA_ADDR_STALLED_BY_TC_CYCLES_sum", "TA stalled by TCP"),
        ("TCP_TCP_TA_ADDR_STALL_CYCLES_sum", "TCP stalls TA address"), ("TA_TA_BUSY_sum", "TA busy"),
        ("TA_BUFFER_COALESCED_READ_CYCLES_sum", "TA coalesced read cycles"),
        ("TCP_UTCL1_TRANSLATION_MISS_sum", "UTCL1 misses"), ("TCP_CACHE_MISS", "TCP misses"),
        ("TD_TC_STALL_sum", "TD stalled by TC"), ("SQ_BUSY_CYCLES", "SQ busy"), ("GRBM_GUI_ACTIVE", "kernel cycles")]
AB_PADS = [(0, 0), (128, 0), (0, 128), (128, 128), (256, 0), (0, 256), (256, 256)]
AB_KS = [8192, 4224, 1536]
AB_TILES = ["128x256", "256x128"]


def configs():
    return [(k, pad, pad, t) for k in KS for pad in PADS_B for t in TILES]


def ab_configs():
    return ([(k, pa, pb, "128x128") for k in AB_KS for pa, pb in AB_PADS]
            + [(k, p, p, t) for k in AB_KS for p in (0, 128, 256) for t in AB_TILES])


def make(k, pad_a, pad_b, tile):
    import torch
    from timing_common import kernels
    fs = []
    for s in range(SETS):
        torch.manual_seed(1234 + s)
        x = torch.randn((M, k + pad_a // 2), device="cuda", dtype=torch.float16)[:, :k]
        w = torch.randn((N, k + pad_b // 2), device="cuda", dtype=torch.float16)[:, :k]
        launch, check, _ = kernels.make_skinny(k, M=M, N=N, tile=tuple(int(v) for v in tile.split("x")), x=x, w=w)
        if s == 0:
            check()
        fs.append(launch)
    return fs


def worker(spec):
    import torch
    from timing_common import graph_time, pm_sampler as pm
    p = json.loads(spec)
    cs = [tuple(c) for c in p["configs"]]
    if p["mode"] == "time":
        random.Random(p["seed"]).shuffle(cs)
        bdf = pm.bdf_of_current_device()
    res = []
    for k, pad_a, pad_b, tile in cs:
        fs = make(k, pad_a, pad_b, tile)
        torch.cuda.synchronize()
        row = dict(k=k, pad=pad_a if pad_a == pad_b else None, pad_a=pad_a, pad_b=pad_b, tile=tile)
        if p["mode"] == "time":
            time.sleep(0.5)
            npz = os.path.join("/tmp", f"pad_any_k_{os.getpid()}.npz")
            with pm.PmSampler(bdf, npz):
                r = graph_time.graph_time(fs, warmup_ms=500.0, min_graph_ms=4.0, seconds=0.7)
                t_end = time.monotonic_ns()
            s = pm.summarize(pm.windows(pm.load(npz)), t_from_ns=t_end - int(0.6e9), t_to_ns=t_end, min_busy=90.0)
            os.remove(npz)
            row.update(us=r["us"], clk=s.get("clk_mean_mhz"), slowest=s.get("clk_slowest_xcd_mhz"),
                       socket_w=s.get("socket_w"), ppt=s.get("ppt_frac"), busy_windows=s.get("busy_windows"))
        else:
            for _ in range(3):
                for f in fs:
                    f()
            torch.cuda.synchronize()
        res.append(row)
        del fs
        torch.cuda.empty_cache()
    print("JSON" + json.dumps(res), flush=True)


def _json(stdout):
    return json.loads([l for l in stdout.splitlines() if l.startswith("JSON")][-1][4:])


def run_time(rounds, cfgs):
    rows = []
    for rnd in range(rounds):
        p = dict(mode="time", configs=cfgs, seed=rnd * 7919 + int(time.time()) % 1000)
        pr = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p)],
                            cwd=HERE, capture_output=True, text=True)
        if pr.returncode:
            print(pr.stderr[-3000:])
            raise SystemExit("time worker failed")
        rows += [dict(r, round=rnd) for r in _json(pr.stdout)]
        print(f"round {rnd} done", flush=True)
    return rows


def run_pmc(out):
    rows = {}
    cfgs = configs()
    for gi, group in enumerate(PMC):
        tag = f"pmc{gi}"
        env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
        p = dict(mode="pmc", configs=cfgs)
        cmd = ["rocprofv3", "--pmc", *group, "--output-format", "csv", "-d", out, "-o", tag, "--",
               sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p)]
        pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
        if pr.returncode:
            print(pr.stderr[-3000:])
            raise SystemExit(tag + " failed")
        path = glob.glob(os.path.join(out, "**", f"{tag}_counter_collection.csv"), recursive=True)[0]
        per = {}
        for r in csv.DictReader(open(path)):
            if "gemm_a16w16" in r["Kernel_Name"]:
                d = per.setdefault(int(r["Dispatch_Id"]), {})
                d[r["Counter_Name"]] = d.get(r["Counter_Name"], 0.0) + float(r["Counter_Value"])
        for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
            os.remove(f)
        disp = [per[i] for i in sorted(per)]
        n = 1 + 3 * SETS  # check() then 3 laps
        assert len(disp) == n * len(cfgs), (len(disp), n * len(cfgs))
        for ci, c in enumerate(cfgs):
            ds = disp[ci * n + 1 + SETS:(ci + 1) * n]
            rows.setdefault(c, {}).update({name: float(np.median([d[name] for d in ds])) for name in group})
        print(f"pmc group {gi} done", flush=True)
    return [dict(k=k, pad=pa, pad_a=pa, pad_b=pb, tile=t, **v) for (k, pa, pb, t), v in rows.items()]


def mean_us(T, k, pa, pb, t, key="us"):
    v = [r[key] for r in T if r["k"] == k and r["pad_a"] == pa and r["pad_b"] == pb and r["tile"] == t
         and r.get(key) is not None]
    return (float(np.mean(v)), float(min(v)), float(max(v))) if v else (float("nan"),) * 3


def summarize(data, out):
    for key in ("time", "pmc"):
        for r in data.get(key, []):
            r.setdefault("pad_a", r["pad"])
            r.setdefault("pad_b", r["pad"])
    L = [f"# Row-stride padding at the tuned K values (AITER a16w16, {M} x {N} x K, MI355X)", "",
         f"{SETS} rotating sets, every tensor its own allocation, graph_time; pad in bytes per row (stride = 2 K + "
         "pad). Time: mean of the rounds (min to max); ratio to the unpadded stride of the same K and tile. "
         "512 | stride: the stride is a multiple of 512 B (the MI300 guide's hotspot condition).", ""]
    T = data.get("time", [])
    if T:
        L += ["## Time", "", "| K | pad (B) | stride (B) | 512 \\| stride | " +
              " | ".join(f"{t} us | {t} / unpadded" for t in TILES) + " |", "|---|---|---|---|" + "---|---|" * len(TILES)]
        for k in KS:
            for pad in PADS_B:
                cells = []
                for t in TILES:
                    m, lo, hi = mean_us(T, k, pad, pad, t)
                    cells.append(f"{m:.1f} ({lo:.1f} to {hi:.1f}) | {m / mean_us(T, k, 0, 0, t)[0]:.3f}")
                st = 2 * k + pad
                L.append(f"| {k} | {pad} | {st} | {'yes' if st % 512 == 0 else ''} | " + " | ".join(cells) + " |")
        L.append("")
        if any(r.get("clk") for r in T):
            L += ["## Cycles against clock (S3)", "",
                  "Firmware sampler over the last 0.6 s of each timed window: mean clock over the XCDs, power, PPT "
                  "residency. Cycles = time x clock. Ratios to the unpadded stride of the same K and tile.", "",
                  "| K | pad (B) | tile | time ratio | clock MHz | clock ratio | cycles ratio | socket W | PPT |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for t in TILES:
                for k in KS:
                    u0, c0 = mean_us(T, k, 0, 0, t)[0], mean_us(T, k, 0, 0, t, "clk")[0]
                    for pad in PADS_B:
                        u, c = mean_us(T, k, pad, pad, t)[0], mean_us(T, k, pad, pad, t, "clk")[0]
                        w, ppt = mean_us(T, k, pad, pad, t, "socket_w")[0], mean_us(T, k, pad, pad, t, "ppt")[0]
                        L.append(f"| {k} | {pad} | {t} | {u / u0:.3f} | {c:.0f} | {c / c0:.3f} | {u * c / (u0 * c0):.3f} | "
                                 f"{w:.0f} | {ppt:.2f} |")
            L.append("")
    Pm = data.get("pmc", [])
    if Pm:
        L += ["## Tag RAM (rocprofv3 --pmc, median of the last 16 of 24 dispatches)", "",
              "Share of TCP tag lookups per tag-RAM bank (TCP_TAGRAM0..3_REQ), the largest share / 0.25 (1.00 = "
              "even), tag-conflict stall cycles, and TCP pending stall per kernel cycle.", "",
              "| K | pad (B) | tile | bank 0 | bank 1 | bank 2 | bank 3 | max share / 0.25 | tag-conflict stall | "
              "TCP pending stall / cycle |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(Pm, key=lambda r: (r["k"], r["tile"], r["pad"])):
            b = np.array([r[f"TCP_TAGRAM{i}_REQ_sum"] for i in range(4)])
            sh = b / b.sum() if b.sum() else b
            L.append(f"| {r['k']} | {r['pad']} | {r['tile']} | " + " | ".join(f"{x:.3f}" for x in sh)
                     + f" | {sh.max() / 0.25:.3f} | {r['TCP_READ_TAGCONFLICT_STALL_CYCLES_sum']:.0f} | "
                     f"{r['TCP_PENDING_STALL_CYCLES_sum'] / r['GRBM_GUI_ACTIVE']:.2f} |")
        L.append("")
        if T and all(name in Pm[0] for name, _ in CORR):
            L += ["## Which counter tracks the time? (S2)", "",
                  "Each counter as a ratio to the unpadded stride of the same K and tile (median dispatch under "
                  "--pmc), correlated with the time ratio. 'all K' uses every K; 'K != 8192' leaves out the 16 KiB "
                  "case. Pads that are not a multiple of 128 B excluded (64 B splits every row over two lines).", "",
                  "| counter | 128x128 all K | 128x128 K != 8192 | 256x256 all K |", "|---|---|---|---|"]
            for name, lab in CORR:
                cells = []
                for t, ks in (("128x128", KS), ("128x128", [k for k in KS if k != 8192]), ("256x256", KS)):
                    xs, ys = [], []
                    for k in ks:
                        base = [r for r in Pm if r["k"] == k and r["pad"] == 0 and r["tile"] == t][0]
                        for pad in PADS_B:
                            if pad % 128:
                                continue
                            r = [r for r in Pm if r["k"] == k and r["pad"] == pad and r["tile"] == t][0]
                            xs.append(r[name] / base[name] if base[name] else 0.0)
                            ys.append(mean_us(T, k, pad, pad, t)[0] / mean_us(T, k, 0, 0, t)[0])
                    xs, ys = np.array(xs), np.array(ys)
                    cells.append(f"{np.corrcoef(xs, ys)[0, 1]:+.2f}" if xs.std() > 0 else "const")
                L.append(f"| {lab} | " + " | ".join(cells) + " |")
            L += ["", "Per configuration (ratio to unpadded, 128x128):", "",
                  "| K | pad (B) | time | " + " | ".join(lab for _, lab in CORR) + " |",
                  "|---|---|---|" + "---|" * len(CORR)]
            for k in KS:
                base = [r for r in Pm if r["k"] == k and r["pad"] == 0 and r["tile"] == "128x128"][0]
                for pad in PADS_B:
                    r = [r for r in Pm if r["k"] == k and r["pad"] == pad and r["tile"] == "128x128"][0]
                    tr = mean_us(T, k, pad, pad, "128x128")[0] / mean_us(T, k, 0, 0, "128x128")[0]
                    L.append(f"| {k} | {pad} | {tr:.3f} | " + " | ".join(
                        f"{r[n] / base[n]:.2f}" if base[n] else "-" for n, _ in CORR) + " |")
            L.append("")
    AB = data.get("ab", [])
    if AB:
        L += ["## A-only against B-only padding, and other tiles (S5)", "",
              "Mean of the rounds; ratio to the unpadded run of the same K and tile in this set.", "",
              "| K | tile | pad A (B) | pad B (B) | us | / unpadded |", "|---|---|---|---|---|---|"]
        for k, pa, pb, t in ab_configs():
            m = mean_us(AB, k, pa, pb, t)[0]
            L.append(f"| {k} | {t} | {pa} | {pb} | {m:.1f} | {m / mean_us(AB, k, 0, 0, t)[0]:.3f} |")
        L.append("")
    text = "\n".join(L)
    open(os.path.join(out, "summary.md"), "w").write(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mi355x/pad_any_k")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--pmc", action="store_true")
    ap.add_argument("--ab", action="store_true")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "rows.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    if a.pmc:
        data["pmc"] = run_pmc(out)
        json.dump(data, open(path, "w"), indent=1)
    if a.time:
        data["time"] = run_time(a.rounds, configs())
        json.dump(data, open(path, "w"), indent=1)
    if a.ab:
        data["ab"] = run_time(2, ab_configs())
        json.dump(data, open(path, "w"), indent=1)
    summarize(data, out)


if __name__ == "__main__":
    main()
