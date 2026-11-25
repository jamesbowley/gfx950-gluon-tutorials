"""ATT (thread trace) of the 4096x4096x8192 GEMM for different row-stride pads: instruction counts,
cycles, and where the waves wait.

One dispatch (the 5th, after 4 warm-up dispatches) is traced on CU 1 of shader engine 0 with
rocprofv3 --att. The decoder's per-instruction statistics (hit count, latency, stall, idle cycles,
summed over the traced waves) are grouped into instruction classes, and the waves' begin and end
times give the time the CU spent on its tiles.

    HIP_VISIBLE_DEVICES=4 python att_pad.py --out results/mi350x/att_pad
"""

import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DECODER = "/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/lib"
CONFIGS = [("128x128", 0), ("128x128", 32), ("128x128", 64), ("128x128", 128), ("128x128", 256),
           ("256x256", 0), ("256x256", 32)]
MFMA_CYCLES = {"v_mfma_f32_16x16x32_f16": 16, "v_mfma_f32_32x32x16_f16": 32,
               "v_mfma_f32_16x16x32_bf16": 16, "v_mfma_f32_32x32x16_bf16": 32}
CLASSES = ["mfma", "buffer_load", "global_load", "ds_read", "ds_write", "wait_vm", "wait_lgkm", "wait_vm_lgkm",
           "barrier", "valu", "salu", "branch", "other"]


def classify(ins):
    op = ins.split()[0] if ins.split() else ""
    if op.startswith("v_mfma"):
        return "mfma"
    if op.startswith("buffer_load"):
        return "buffer_load"
    if op.startswith(("global_load", "flat_load")):
        return "global_load"
    if op.startswith(("ds_read", "ds_load")):
        return "ds_read"
    if op.startswith(("ds_write", "ds_store")):
        return "ds_write"
    if op == "s_waitcnt":
        vm, lg = "vmcnt" in ins, "lgkmcnt" in ins
        return "wait_vm_lgkm" if vm and lg else "wait_vm" if vm else "wait_lgkm" if lg else "other"
    if op.startswith("s_barrier"):
        return "barrier"
    if op.startswith(("s_branch", "s_cbranch")):
        return "branch"
    if op.startswith("v_"):
        return "valu"
    if op.startswith("s_"):
        return "salu"
    return "other"


def mfma_cycles(ins):
    op = ins.split()[0]
    return MFMA_CYCLES.get(op, 16)


def trace(tile, pad, cu, out):
    d = os.path.join(out, f"{tile}_pad{pad}_cu{cu}")
    shutil.rmtree(d, ignore_errors=True)
    env = dict(os.environ, ROCPROF_ATT_LIBRARY_PATH=DECODER)
    env = {k: v for k, v in env.items() if not k.startswith("ROCPROFILER_REGISTER")}
    cmd = ["rocprofv3", "--att", "--kernel-include-regex", "gemm_a16w16", "--kernel-iteration-range", "[5]",
           "--att-target-cu", str(cu), "--att-shader-engine-mask", "0x1", "-d", d, "-o", "t", "--",
           sys.executable, os.path.join(HERE, "pad_counters.py"), "--worker", json.dumps(dict(tile=tile, pad=pad))]
    pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(f"{tile} pad {pad} failed")
    return d


def analyse(d):
    stats = glob.glob(os.path.join(d, "stats_ui_output_*.csv"))[0]
    ui = glob.glob(os.path.join(d, "ui_output_*"))[0]
    cls = {c: dict(count=0, latency=0, stall=0, idle=0) for c in CLASSES}
    mfma_busy = 0
    top = []
    for r in csv.DictReader(open(stats)):
        ins = r["Instruction"]
        if ins.startswith(";"):
            continue
        h, lat, st, idle = (int(r[k]) for k in ("Hitcount", "Latency", "Stall", "Idle"))
        c = classify(ins)
        for k, v in (("count", h), ("latency", lat), ("stall", st), ("idle", idle)):
            cls[c][k] += v
        if c == "mfma":
            mfma_busy += h * mfma_cycles(ins)
        top.append((lat, h, st, ins))
    waves = []
    for f in glob.glob(os.path.join(ui, "se*_sm*_sl*_wv*.json")):
        w = json.load(open(f))["wave"]
        simd = int(re.search(r"_sm(\d+)_", f).group(1))
        waves.append((simd, w["begin"], w["end"]))
    if not waves:
        return None
    span = max(e for _, _, e in waves) - min(b for _, b, _ in waves)
    simds = sorted({s for s, _, _ in waves})
    wave_cycles = sum(e - b for _, b, e in waves)
    top.sort(reverse=True)
    return dict(classes=cls, mfma_busy=mfma_busy, span=span, n_waves=len(waves), n_simds=len(simds),
                wave_cycles=wave_cycles, mfma_util=mfma_busy / (span * len(simds)),
                top=[dict(latency=t[0], hits=t[1], stall=t[2], ins=t[3]) for t in top[:12]])


def summary(rows, out):
    import numpy as np
    keys = list(dict.fromkeys((r["tile"], r["pad"]) for r in rows))
    L = ["ATT of one dispatch (the 5th) per traced CU on shader engine 0, one run per CU; values are the mean over "
         "the traced CUs (min to max for the span). Cycles are shader-clock cycles. pad in bytes of row stride. "
         "MFMA util = MFMA busy cycles / (CU span x SIMDs), 16 cycles per 16x16x32 MFMA. Shares are of the summed "
         "wave cycles.", "",
         "| tile | pad (B) | CUs | CU span (cycles) | span / unpadded | MFMA util | buffer_load cycles (share) | "
         "barrier (share) | wait_vm (share) | wait_lgkm (share) | ds_read (share) | mfma issue (share) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    base = {}
    for tile, pad in keys:
        rs = [r["att"] for r in rows if (r["tile"], r["pad"]) == (tile, pad)]
        span = np.array([a["span"] for a in rs], float)
        base.setdefault(tile, span.mean())
        wc = np.mean([a["wave_cycles"] for a in rs])
        lat = lambda k: np.mean([a["classes"][k]["latency"] for a in rs])
        sh = lambda v: f"{v:.3g} ({v / wc:.0%})"
        L.append(f"| {tile} | {2 * pad} | {len(rs)} | {span.mean():.0f} ({span.min():.0f} to {span.max():.0f}) | "
                 f"{span.mean() / base[tile]:.3f} | {np.mean([a['mfma_util'] for a in rs]):.1%} | "
                 f"{sh(lat('buffer_load'))} | {sh(lat('barrier'))} | {sh(lat('wait_vm') + lat('wait_vm_lgkm'))} | "
                 f"{sh(lat('wait_lgkm'))} | {sh(lat('ds_read'))} | {sh(lat('mfma'))} |")
    L += ["", "Instruction counts (hits summed over the traced waves) and latency cycles per class:", "",
          "| tile | pad (B) | " + " | ".join(CLASSES) + " |", "|---|---|" + "---|" * len(CLASSES)]
    first = [next(r for r in rows if (r["tile"], r["pad"]) == k) for k in keys]
    for r in first:
        c = r["att"]["classes"]
        L.append(f"| {r['tile']} | {2 * r['pad']} | " + " | ".join(f"{c[k]['count']} / {c[k]['latency']:.3g}" for k in CLASSES) + " |")
    L += ["", "Top instructions by latency cycles (first traced CU):", ""]
    for r in first:
        L.append(f"- {r['tile']} pad {2 * r['pad']} B: " + "; ".join(
            f"`{t['ins'][:48]}` {t['latency']:.3g} cyc, {t['hits']} hits, stall {t['stall']:.3g}" for t in r["att"]["top"][:6]))
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/att_pad")
    ap.add_argument("--configs", default=",".join(f"{t}:{p}" for t, p in CONFIGS))
    ap.add_argument("--cus", default="0,1,2,3,4,5,6,7", help="target CUs, one trace each")
    ap.add_argument("--keep", action="store_true", help="keep the raw traces")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    rows = []
    for cu in [int(v) for v in a.cus.split(",")]:
        for spec in a.configs.split(","):
            tile, pad = spec.split(":")
            d = trace(tile, int(pad), cu, out)
            r = dict(tile=tile, pad=int(pad), cu=cu, att=analyse(d))
            if r["att"] is None:
                print(f"CU {cu} {tile} pad {2 * int(pad)} B: no waves traced, skipped", flush=True)
                shutil.rmtree(d, ignore_errors=True)
                continue
            rows.append(r)
            print(f"CU {cu} {tile} pad {2 * int(pad)} B: span {r['att']['span']} cycles, "
                  f"MFMA util {r['att']['mfma_util']:.1%}", flush=True)
            if not a.keep:
                shutil.rmtree(d, ignore_errors=True)
            json.dump(rows, open(os.path.join(out, "rows.json"), "w"), indent=1)
    summary(rows, out)


if __name__ == "__main__":
    main()
