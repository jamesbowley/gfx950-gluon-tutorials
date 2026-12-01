"""Load the cache_survival.py rows and turn them into probe miss fractions.

Per process (tag): the filler cost a * W + b is the line through its filler-only points, the floor
is its probe-only point that fits (N = 1, W = 0). For a probe point,
  miss = (HBM per pair - (a * W + b if W else 0) - floor) / R
"""

import collections
import glob
import json
import os

import numpy as np

MIB = 2**20


def rows(run_dir):
    out = []
    for f in sorted(glob.glob(os.path.join(run_dir, "rows_*.jsonl"))):
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out


def calibrate(rs):
    """{tag: (a, b, floor)} with b and floor in bytes."""
    cal = {}
    for tag in {r["tag"] for r in rs}:
        fill = sorted((r["w_mib"] * MIB, r["hbm_pair"]) for r in rs if r["tag"] == tag and r["what"] == "fill")
        floor = [r["hbm_pair"] for r in rs if r["tag"] == tag and r["what"] == "floor"]
        if len(fill) >= 2:
            a, b = np.polyfit([w for w, _ in fill], [h for _, h in fill], 1)
        else:
            a, b = 1.0, float(np.mean(floor)) if floor else 0.0
        cal[tag] = (float(a), float(b), float(np.mean(floor)) if floor else 0.0)
    return cal


def points(run_dir):
    """One dict per probe point with its miss fraction."""
    rs = rows(run_dir)
    cal = calibrate(rs)
    pts = []
    for r in rs:
        if r["what"] != "probe":
            continue
        a, b, floor = cal[r["tag"]]
        w = r["w_mib"] * MIB
        filler = a * w + b if w else 0.0
        miss = (r["hbm_pair"] - filler - floor) / (r["r_mib"] * MIB)
        pts.append(dict(r, miss=miss, process=r["tag"]))
    return pts, cal


def curves(pts, keys=("kind", "r_mib", "sets", "reuse"), gpu_split=False, primed=False):
    """{config: [(gap, mean, min, max, n), ...]} over processes; primed: the hysteresis points only,
    with the priming gap as the last key."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in pts:
        if bool(p.get("prime_gap")) != primed:
            continue
        if primed:
            p = dict(p, kind=(p["kind"], p["prime_gap"]))
        k = tuple(p[x] for x in keys) + ((p["bdf"],) if gpu_split else ())
        acc[k][round(p["gap_mib"], 3)].append(p["miss"])
    return {k: [(g, float(np.mean(v)), float(np.min(v)), float(np.max(v)), len(v)) for g, v in sorted(d.items())]
            for k, d in acc.items()}
