"""Export the MI450 curves the kernel-timing blog post draws next to MI355X's (CPU only, one small JSON).

    # kept in gfx950-gluon-tutorials/projects/benchmarking/mi450/; it uses the MI450 study's own modules, so copy it
    # into gfx12-gluon-tutorials/projects/benchmarking/mres/ on the MI450 node and run it there:
    python export_blog_curves.py        # -> results/blog_curves_mi450.json (tens of KB)

Reads recorded runs only, never the GPU. Three curves, each binned so the file stays small:
  warmup      the 900 s cold run of gemm_pb (results/long/single/gemm_pb_r0): time per dispatch against the run's
              own last 60 s (%), in log-spaced bins of time since the first dispatch (1 ms to the end); the slowest
              XCD clock and the socket temperature on the same bins from 1 s on (the firmware's 1 s bins)
  cold_start  run 1 of up to COLD_CELLS boost_gap.py cells (results/long/boost), each from a cooled GPU: time per
              dispatch against the hot level (cells.json hot_us), in BIN_MS bins over the first 200 ms; mean,
              min and max over the cells
  pause       the boost_short.py probes after a GPU pause (results/long/boost_short, pause "gpu"): time per dispatch
              against run 1's last 0.2 s (%), in 1 ms bins from 20 ms before the pause to 100 ms after it; the mean
              over the cells of each pause length (both run-1 lengths and every repeat)
Sign convention everywhere: time against the reference, so negative is faster.
"""

import glob
import json
import os
import socket
import subprocess
import traceback

import numpy as np

from common import MRES, data, study

OUT = os.path.join(MRES, "results", "blog_curves_mi450.json")
COLD_CELLS = 6
BIN_MS = 2.0
LOG_BINS = 150


def _git():
    try:
        return subprocess.run(["git", "-c", "safe.directory=*", "rev-parse", "HEAD"], cwd=MRES, capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return None


def binned(t, v, edges):
    """Mean of v in each [edges[i], edges[i + 1]); None where empty."""
    k = np.digitize(t, edges) - 1
    out, cnt = [], []
    for i in range(len(edges) - 1):
        s = (k == i) & np.isfinite(v)
        out.append(float(v[s].mean()) if s.any() else None)
        cnt.append(int(s.sum()))
    return out, cnt


def warmup():
    x = data.load_run("single", "gemm_pb_r0")
    t, pct = np.asarray(x["t"]), np.asarray(x["pct"])
    edges = np.logspace(-3, np.log10(x["T"]), LOG_BINS + 1)
    mean, cnt = binned(t, pct, edges)
    t_pm = np.arange(len(x["pm"]["clk_min"])) + 0.5
    clk, _ = binned(t_pm, np.asarray(x["pm"]["clk_min"], float), edges)
    temp, _ = binned(t_pm, np.asarray(x["pm"]["socket_c"], float), edges)
    return dict(source="results/long/single/gemm_pb_r0", kernel=x["kernel"], late_us=x["late"], T_s=x["T"],
                t_lo_s=edges[:-1].tolist(), t_hi_s=edges[1:].tolist(), pct=mean, replays=cnt,
                clk_slowest_mhz=clk, socket_c=temp)


def cold_start():
    d = os.path.join(study.RESULTS, "boost")
    cells = json.load(open(os.path.join(d, "cells.json")))
    hot = cells["hot_us"]["gemm_pb"]
    tags = [c["tag"] for c in cells["cells"] if c.get("kernel") == "gemm_pb"
            and os.path.exists(os.path.join(d, c["tag"] + "_replays.npz"))][:COLD_CELLS]
    if not tags:
        raise FileNotFoundError(f"no gemm_pb cell with a _replays.npz in {d}")
    edges = np.arange(0.0, 0.2 + 1e-9, BIN_MS / 1e3)
    per = []
    for tag in tags:
        m, r1 = study.load_replays(d, tag)
        tt = r1["end_s"] - r1["start_s"][0]
        v, _ = binned(tt, 100 * (r1["us"] / hot - 1), edges)
        per.append([np.nan if a is None else a for a in v])
    a = np.array(per, dtype=float)
    with np.errstate(all="ignore"):
        stats = dict(mean=np.nanmean(a, axis=0), lo=np.nanmin(a, axis=0), hi=np.nanmax(a, axis=0))
    clean = lambda v: [None if not np.isfinite(x) else float(x) for x in v]
    return dict(source="results/long/boost (run 1 of each cell)", hot_us=hot, cells=tags, t_lo_s=edges[:-1].tolist(),
                t_hi_s=edges[1:].tolist(), **{k: clean(v) for k, v in stats.items()})


def pause():
    d = os.path.join(study.RESULTS, "boost_short")
    edges_pre = np.arange(-0.020, 0.0 + 1e-9, 0.001)
    edges = np.arange(0.0, 0.100 + 1e-9, 0.001)
    groups = {}
    for f in sorted(glob.glob(os.path.join(d, "gemm_pb_L*_gpu*_r*.json"))):
        tag = os.path.basename(f)[:-5]
        if not os.path.exists(os.path.join(d, tag + "_probe.npz")):
            continue
        m, r1 = study.load_replays(d, tag)
        _, r2 = study.load_replays(d, tag, name="probe")
        e1 = r1["end_s"]
        ref = float(np.median((r1["span_us"] / m["n"])[e1 > e1[-1] - 0.2]))
        pre, _ = binned(e1 - e1[-1], 100 * ((r1["span_us"] / m["n"]) / ref - 1), edges_pre)
        tt = r2["end_s"] - r2["start_s"][0]
        post, _ = binned(tt, 100 * ((r2["span_us"] / m["n_probe"]) / ref - 1), edges)
        g = groups.setdefault(f"{float(m['G']):g}", dict(pre=[], post=[], tags=[], gap_s=[]))
        g["pre"].append([np.nan if a is None else a for a in pre])
        g["post"].append([np.nan if a is None else a for a in post])
        g["tags"].append(tag)
        g["gap_s"].append(float(m["gap"].get("event_s", np.nan)))
    if not groups:
        raise FileNotFoundError(f"no gpu-pause cell with a _probe.npz in {d}")
    out = {}
    clean = lambda v: [None if not np.isfinite(x) else float(x) for x in v]
    for G, g in sorted(groups.items(), key=lambda kv: float(kv[0])):
        with np.errstate(all="ignore"):
            out[G] = dict(cells=g["tags"], gap_measured_s=float(np.nanmean(g["gap_s"])),
                          pre=clean(np.nanmean(np.array(g["pre"], float), axis=0)),
                          post=clean(np.nanmean(np.array(g["post"], float), axis=0)))
    return dict(source="results/long/boost_short (pause gpu)", pre_t_lo_s=edges_pre[:-1].tolist(),
                post_t_lo_s=edges[:-1].tolist(), bin_s=0.001, by_pause_s=out)


def main():
    res = dict(gpu="MI450", host=socket.gethostname(), git=_git(), sign="time against the reference, % (negative: faster)")
    for name, fn in (("warmup", warmup), ("cold_start", cold_start), ("pause", pause)):
        try:
            res[name] = fn()
        except Exception:  # noqa: BLE001  keep the other curves if one source is missing
            res[name] = dict(error=traceback.format_exc()[-2000:])
            print(f"{name}: FAILED\n{res[name]['error']}")
    json.dump(res, open(OUT, "w"), indent=0)
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1024:.0f} KB):",
          ", ".join(f"{k} {'FAILED' if 'error' in res[k] else 'ok'}" for k in ("warmup", "cold_start", "pause")))


if __name__ == "__main__":
    main()
