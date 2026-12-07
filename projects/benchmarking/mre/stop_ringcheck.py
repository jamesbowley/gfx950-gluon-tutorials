"""Check the per-tensor rotating buffer (timing_common.rotation) before the start-state runs.

Per kernel, one process: the per-tensor ring (stop_common.build) and stop_recipe's whole-set ring
(up to 100 sets within 64 GiB) are built in the same process, and the 1 ms firmware sampler runs
throughout:
  1. HBM: for each ring, a 512 MiB flush read, WARM_S of untimed replays, then HBM_S with an event
     after every replay; HBM bytes per dispatch over D from the sampler's DRAM bandwidth.
  2. Time: HEAT_S of the per-tensor ring (the warm-up), then BLOCKS pairs of BLOCK_S blocks, per
     tensor then whole set, back to back with no idle. The difference is the mean of the per-pair
     differences, with its 95% interval from their spread, so the slow drift cancels.

    HIP_VISIBLE_DEVICES=1 python3 stop_ringcheck.py                 # ~25 min -> results/stop/ringcheck/
    python3 stop_ringcheck.py --summary
"""

import argparse
import glob
import json
import os
import time

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "ringcheck")
KERNELS = ["gemm_pb", "gemm_short", "gemm_lp", "read1g", "read64", "skinny64_nt"]
WARM_S = 1.0
HBM_S = 3.0
HEAT_S = 60.0
BLOCK_S = 3.0
BLOCKS = 20
IDLE_S = 1.0
MIN_BUSY = 95.0


def worker(spec):
    import torch
    import stop_recipe
    from timing_common import boundary
    out, tag, k, scale = spec["out"], spec["tag"], spec["kernel"], spec["scale"]
    lp, info = sc.build(k)
    gp, n_p, _ = sc.graph(lp)
    lw, winfo = stop_recipe.build(k)
    gw, n_w, _ = sc.graph(lw)
    torch.cuda.synchronize()
    hbm = {}
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(IDLE_S)
        for name, g in (("per_tensor", gp), ("whole_sets", gw)):
            sc.flush_read()
            boundary.run(g, WARM_S * scale, events=False)
            r = boundary.run(g, HBM_S * scale)
            hbm[name] = r
        heat = boundary.run(gp, HEAT_S * scale)
        segs = [(g, BLOCK_S * scale) for _ in range(BLOCKS) for g in (gp, gw)]
        alt = boundary.run_chain(segs)
        time.sleep(IDLE_S)
    t_ref = rec.t_ref_ns
    for name, r in hbm.items():
        sc.save_replays(out, tag, r, t_ref, name="hbm_" + name)
    sc.save_replays(out, tag, heat, t_ref, name="heat")
    sc.save_replays(out, tag, alt, t_ref, name="alt")
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, info=info, whole_sets=winfo, n=n_p, n_whole=n_w, bytes=info["bytes"],
                      hbm_windows={name: [(r["t0_ns"] - t_ref) / 1e9, (r["host_ns"][-1] - t_ref) / 1e9]
                                   for name, r in hbm.items()},
                      us_hbm={name: float(r["us"].sum() / (len(r["us"]) * (n_p if name == "per_tensor" else n_w)))
                              for name, r in hbm.items()},
                      replays=heat["replays"] + alt["replays"], env=sc.environment()))


def describe(m):
    return f"{m['kernel']}: per tensor {m['info']['copies']}, whole sets {m['whole_sets']['sets']}"


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def analyse(out, tag):
    m = json.load(open(os.path.join(out, tag + ".json")))
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    row = dict(kernel=m["kernel"], copies=m["info"]["copies"], period=m["info"]["period"],
               ring_gib=m["info"]["ring_bytes"] / 2**30, sets=m["whole_sets"]["sets"], D=m["bytes"])
    for name, (a, b) in m["hbm_windows"].items():
        s = (p["t_s"] > a + 0.05) & (p["t_s"] < b - 0.05) & (p["busy_min"] >= MIN_BUSY)
        gbps = float(p["dram_gbps"][s].mean()) if s.any() else float("nan")
        row["hbm_" + name] = gbps * 1e3 * m["us_hbm"][name] / m["bytes"]
        row["us_" + name] = m["us_hbm"][name]
    z = np.load(os.path.join(out, f"{tag}_alt.npz"))
    us, seg = z["us"], z["seg"]
    n = np.where(seg % 2 == 0, m["n"], m["n_whole"])
    blk = np.array([float((us[seg == j]).sum() / (n[seg == j]).sum()) for j in range(seg.max() + 1)])
    pt, ws = blk[0::2], blk[1::2]
    k = min(len(pt), len(ws))
    d = 100 * (ws[:k] / pt[:k] - 1)
    row.update(us_pt=float(pt.mean()), us_ws=float(ws.mean()), diff=float(d.mean()),
               ci=float(1.96 * d.std(ddof=1) / np.sqrt(k)) if k > 1 else float("nan"), pairs=k)
    return row


def summary(out):
    tags = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(out, "*.json")))
    rows = [analyse(out, t) for t in tags]
    L = ["# Per-tensor ring against stop_recipe's whole-set ring", "",
         "Per kernel, one process, both rings built side by side. HBM / D: HBM bytes per dispatch (firmware DRAM "
         f"bandwidth x time per dispatch, windows with every XCD at least {MIN_BUSY:g}% busy) over the bytes a dispatch "
         f"moves, after a 512 MiB flush and {WARM_S:g} s of warm-up, over {HBM_S:g} s. Time: after {HEAT_S:g} s of the "
         f"per-tensor ring, {BLOCKS} pairs of {BLOCK_S:g} s blocks (per tensor, then whole sets); whole sets against "
         "per tensor, the mean of the pair differences with its 95% interval.", ""]
    L += sc.md_table(["kernel", "copies per tensor", "period", "ring GiB", "whole sets", "HBM / D, per tensor",
                      "HBM / D, whole sets", "us per tensor", "us whole sets", "whole - per tensor %"],
                     [[r["kernel"], ", ".join(f"{a} {b}" for a, b in r["copies"].items()), r["period"],
                       f"{r['ring_gib']:.1f}", r["sets"], f"{r['hbm_per_tensor']:.4f}", f"{r['hbm_whole_sets']:.4f}",
                       f"{r['us_pt']:.3f}", f"{r['us_ws']:.3f}", f"{r['diff']:+.3f} ± {r['ci']:.3f}"] for r in rows])
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    sc.save_json(os.path.join(out, "summary.json"), rows)
    print(txt)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default=",".join(KERNELS))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    specs = [dict(tag=k, kernel=k, scale=a.scale) for k in a.kernels.split(",")]
    sc.run_specs(__file__, specs, a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
