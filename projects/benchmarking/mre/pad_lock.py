"""Row-stride padding on the 4096x4096x8192 fp16 GEMM (AITER gfx950 a16w16), timed with the recipe.

tiles_pad.py found the 128x128 tile 7.6% slower with the leading dimension padded from K to K + 128,
timed from a rocprofv3 trace. This reruns the comparison with timing_common.graph_time (graphs of
at least 4 ms, about 1 s of warm-up, 2 s in one event pair), no profiler, 4 rotating sets (D =
160 MiB, the rule needs 3 to 4), one process per (tile, pad, repeat) in shuffled order, each after
2 s idle. The PM sampler records clock, power and HBM traffic over the timed window.

--label names the clock state of the run (free, or the locked frequency set by hand with amd-smi),
so locked and free-running runs can be compared in one summary.

    HIP_VISIBLE_DEVICES=6 python pad_lock.py --label free
    HIP_VISIBLE_DEVICES=6 python pad_lock.py --label lock1900 --tiles 128x128
    python pad_lock.py --summary
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = N = 4096
K = 8192
SETS = 4
TILES = ["256x256", "128x256", "256x128", "128x128"]
PADS = [0, 128]


def worker(spec):
    import torch
    from timing_common import graph_time, kernels, pm_sampler as pm
    p = json.loads(spec)
    tile = tuple(int(v) for v in p["tile"].split("x"))
    k, pad = (K + p["pad"], 0) if p.get("contig") else (K, p["pad"])
    fs = []
    for s in range(SETS):
        torch.manual_seed(1234 + s)
        launch, check, info = kernels.make_skinny(k, M=M, N=N, tile=tile, pad=pad)
        if s == 0:
            check()
        fs.append(launch)
    torch.cuda.synchronize()
    bdf = pm.bdf_of_current_device()
    npz = os.path.join(p["out"], f"pm_{os.getpid()}.npz")
    seconds = 2.0
    with pm.PmSampler(bdf, npz):
        time.sleep(2.0)
        r = graph_time.graph_time(fs, warmup_ms=1000.0, min_graph_ms=4.0, seconds=seconds)
        t_end = time.monotonic_ns()
    w = pm.windows(pm.load(npz))
    os.remove(npz)
    s = pm.summarize(w, t_from_ns=t_end - int(seconds * 0.95e9), t_to_ns=t_end)
    hbm_over_d = s["dram_gbps"] * 1e9 * r["us"] * 1e-6 / info["bytes"] if s.get("busy_windows") else None
    print(json.dumps(dict(p, bdf=bdf, k=k, bytes=info["bytes"], flops=info["flops"], hbm_over_d=hbm_over_d,
                          **{k: v for k, v in r.items()}, pm=s)), flush=True)


def summary(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "runs.jsonl")) if l.strip()]
    keys = sorted({(r["label"], r["tile"], r["pad"]) for r in rows}, key=lambda k: (k[0], TILES.index(k[1]), k[2]))
    L = ["| label | tile | pad | K | n | us mean (min to max) | us x 8192 / K | TFLOPS | clock MHz | slowest XCD MHz | "
         "socket W | PPT residency | HBM/D |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    table = []
    for lab, tile, pad in keys:
        rs = [r for r in rows if (r["label"], r["tile"], r["pad"]) == (lab, tile, pad)]
        us = np.array([r["us"] for r in rs])
        k = rs[0].get("k", K)
        m = lambda f: float(np.mean([r["pm"][f] for r in rs if f in r["pm"]]))
        t = dict(label=lab, tile=tile, pad=pad, k=k, n=len(rs), us=float(us.mean()), us_min=float(us.min()),
                 us_max=float(us.max()), tflops=rs[0]["flops"] / us.mean() / 1e6, clk=m("clk_mean_mhz"),
                 slowest=m("clk_slowest_xcd_mhz"), socket_w=m("socket_w"), ppt=m("ppt_frac"),
                 hbm_over_d=float(np.mean([r["hbm_over_d"] for r in rs if r["hbm_over_d"] is not None])))
        table.append(t)
        L.append(f"| {lab} | {tile} | {pad} | {k} | {t['n']} | {t['us']:.2f} ({t['us_min']:.2f} to {t['us_max']:.2f}) | "
                 f"{t['us'] * K / k:.2f} | {t['tflops']:.0f} | {t['clk']:.0f} | {t['slowest']:.0f} | {t['socket_w']:.0f} | {t['ppt']:.2f} | "
                 f"{t['hbm_over_d']:.3f} |")
    L += ["", "| label | tile | padded / unpadded time |", "|---|---|---|"]
    for lab, tile in sorted({(t["label"], t["tile"]) for t in table}, key=lambda k: (k[0], TILES.index(k[1]))):
        a = [t for t in table if (t["label"], t["tile"], t["pad"]) == (lab, tile, 0)]
        b = [t for t in table if (t["label"], t["tile"], t["pad"]) == (lab, tile, 128)]
        if a and b:
            L.append(f"| {lab} | {tile} | {b[0]['us'] / a[0]['us']:.4f} |")
    json.dump(table, open(os.path.join(out, "summary.json"), "w"), indent=1)
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pad_lock")
    ap.add_argument("--label", default="free")
    ap.add_argument("--tiles", default=",".join(TILES))
    ap.add_argument("--pads", default="0,128")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--contig", action="store_true", help="contiguous GEMM with K + pad instead of a padded stride")
    ap.add_argument("--worker")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if a.summary:
        return summary(out)
    runs = [dict(label=a.label, tile=t, pad=int(pd), rep=r, out=out, contig=a.contig) for r in range(a.repeats)
            for t in a.tiles.split(",") for pd in a.pads.split(",")]
    random.Random(time.time_ns()).shuffle(runs)
    with open(os.path.join(out, "runs.jsonl"), "a") as f:
        for i, p in enumerate(runs):
            pr = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p)],
                                cwd=HERE, capture_output=True, text=True)
            line = [l for l in pr.stdout.splitlines() if l.startswith("{")]
            if pr.returncode or not line:
                print(pr.stderr[-3000:])
                raise SystemExit(f"run {p} failed")
            m = json.loads(line[-1])
            f.write(json.dumps(m) + "\n")
            f.flush()
            print(f"{i + 1}/{len(runs)} {m['label']} {m['tile']} pad {m['pad']} on {m['bdf']}: {m['us']:.2f} us, "
                  f"clock {m['pm'].get('clk_mean_mhz', float('nan')):.0f} MHz, HBM/D {m['hbm_over_d']:.3f}",
                  flush=True)
    summary(out)


if __name__ == "__main__":
    main()
