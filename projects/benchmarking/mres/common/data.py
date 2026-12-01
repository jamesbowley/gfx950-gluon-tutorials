"""Read-only access to the recorded runs in mre/results/stop (MI355X, smci355-ccs-aus-m01-29).

Nothing here writes to mre/: the only file written is a cache of 1 s sampler bins per run under
mres/results/existing/cache/, which can be deleted at any time.

A run is a dict:
    dir, tag, kernel, gpu (PCI bus, e.g. "f5"), mode ("cold": after a cool-down; "hot": queued straight
    behind other heating), alloc (an id shared by runs on the same allocation), wall_start (s since the
    epoch, None where not recorded),
    t (s: each replay's end since the first replay's start), y (us per dispatch), T (s), late (us: the mean
    over the last LATE_S s), pct (% against late),
    pm: 1 s bins on the grid [i, i + 1), i < ceil(T), of the firmware sampler (where recorded):
        clk_min (slowest XCD at each sample, MHz), socket_c, hbm_c (hottest stack), ppt (fraction of ticks at
        the power limit), socket_w, xcd_w, aid_w, hbm_w (W), dram_gbps, limit_w.

Sources (all on MI355X; GPUs are named by PCI bus, and GPUs differ, so absolute times are compared only
within one GPU):
    repeat/       one allocation per kernel, 5 cold repeats of 900 s, cooled before each (GPU 05)
    long/         a new process and allocation per run, cold, 300 s (GPU f5; r3 on e5)
    long900/      the same, 900 s (GPU f5)
    long1800/     the same, 1800 s, read64, skinny64_nt, read1g (GPU f5)
    start/alone/  cold and back-to-back ("hot") starts, 300 s, nothing else on the node (GPU f5)
    thermal/      cold runs of 900 s after 30 min idle, 1 Dec 2026 (GPU f5, the pair also e5)
    nested/       6 processes x 8 rings x 2 blocks (GPU 05)
    ringsize/     rings of 8 to 64 (gemm_pb) or 33 to 264 (gemm_short) sets, interleaved (GPU f5)
    sets/         time per set over 100 (gemm_pb) or 63 (skinny) sets (GPU 05)
    recipe/       one process per run, up to 100 sets, 0.5 s warm-up + 2 s timed (GPU 05)
"""

import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MRES = os.path.dirname(HERE)
RESULTS = os.path.join(os.path.dirname(MRES), "mre", "results", "stop")
CACHE = os.path.join(MRES, "results", "existing", "cache")
LATE_S = 60.0
PM_FIELDS = ("clk_min", "socket_c", "hbm_c", "ppt", "socket_w", "xcd_w", "aid_w", "hbm_w", "dram_gbps", "limit_w")

# (directory, tag pattern, mode); a pattern's runs share an allocation only in repeat/
LONG_SOURCES = [
    ("repeat", "*_p0_r[0-9]", "cold"),
    ("long", "*_r[0-9]", "cold"),
    ("long900", "*_r[0-9]", "cold"),
    ("long1800", "*_cold_*", "cold"),
    ("start/alone", "*_cold_*", "cold"),
    ("start/alone", "*_b2b_*", "hot"),
    ("thermal", "*_s0_*", "cold"),
]


def rdir(d):
    return os.path.join(RESULTS, d)


# ---------------------------------------------------------------------------------------
# the sampler (a copy of mre/stop_common.load_pm, which decodes the compacted files)
# ---------------------------------------------------------------------------------------
def load_pm(path):
    z = np.load(path)
    out = {}
    for k in z.files:
        if k.startswith("d_"):
            continue
        if k.startswith("f_"):
            d = z["d_" + k[2:]].astype(np.int64)
            first = z[k].astype(np.int64)
            out["raw_" + k[2:]] = np.concatenate([first[None], first + np.cumsum(d, axis=0)])
        elif k.startswith("c_"):
            out["const_" + k[2:]] = z[k]
        else:
            out[k] = z[k].astype(np.float64) if z[k].dtype.kind == "f" else z[k]
    return out


def bin1(t, v, n):
    """Means of v over [i, i + 1), i < n; NaN where empty."""
    s = (t >= 0) & (t < n) & np.isfinite(v)
    k = t[s].astype(np.int64)
    cnt = np.bincount(k, minlength=n)[:n]
    with np.errstate(all="ignore"):
        return np.bincount(k, weights=v[s], minlength=n)[:n] / cnt


def _pm_bins(args):
    pm_path, t0, n, cache = args
    if os.path.exists(cache):
        return cache
    p = load_pm(pm_path)
    tp = p["t_s"] - t0
    with np.errstate(all="ignore"):
        ch = dict(clk_min=np.nanmin(p["clk_mhz"], axis=1), socket_c=p["socket_c"], hbm_c=p["hbm_max_c"],
                  ppt=p["ppt_frac"], socket_w=p["socket_w"], xcd_w=p["xcd_w"], aid_w=p["aid_w"], hbm_w=p["hbm_w"],
                  dram_gbps=p["dram_gbps"], limit_w=p["limit_w"])
    out = {k: bin1(tp, np.asarray(v, float), n) for k, v in ch.items()}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = cache + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, cache)
    return cache


# ---------------------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------------------
def load_replays(d, tag):
    """(meta, start_s, end_s, us per dispatch), times relative to the sampler's t_ref."""
    m = json.load(open(os.path.join(rdir(d), tag + ".json")))
    z = np.load(os.path.join(rdir(d), tag + "_replays.npz"))
    span = z["us"]
    end = z["end_s"] + float(z["start_offset_s"])
    n = np.asarray(m["n"], dtype=np.float64)
    if n.ndim:
        n = n[z["seg"]]
    return m, end - span / 1e6, end, span / n


def _tags(d, pattern):
    return [os.path.basename(p)[:-5] for p in sorted(glob.glob(os.path.join(rdir(d), pattern + ".json")))
            if os.path.exists(os.path.join(rdir(d), os.path.basename(p)[:-5] + "_replays.npz"))]


def _cache_path(d, tag):
    return os.path.join(CACHE, d.replace("/", "__") + "__" + tag + "_pm1.npz")


_RUNS = {}


def load_run(d, tag, mode, pm=True):
    key = (d, tag)
    if key in _RUNS:
        return _RUNS[key]
    m, start, end, us = load_replays(d, tag)
    t0 = float(start[0])
    t = end - t0
    T = float(t[-1])
    late = float(us[t > T - LATE_S].mean())
    alloc = f"{d}/{m['kernel']}_p{m.get('proc', 0)}" if d == "repeat" else f"{d}/{tag}"
    bdf = m.get("bdf") or ""
    x = dict(dir=d, tag=tag, kernel=m["kernel"], gpu=bdf.split(":")[1] if ":" in bdf else m.get("bus", "?"),
             mode=mode, alloc=alloc, wall_start=m.get("wall_start"), meta=m, t=t, y=us, T=T, late=late,
             pct=100 * (us / late - 1), t0=t0, pm=None)
    if pm:
        cache = _cache_path(d, tag)
        pm_path = os.path.join(rdir(d), tag + "_pm.npz")
        if not os.path.exists(cache) and os.path.exists(pm_path):
            _pm_bins((pm_path, t0, int(np.ceil(T)), cache))
        if os.path.exists(cache):
            z = np.load(cache)
            x["pm"] = {k: z[k] for k in z.files}
    _RUNS[key] = x
    return x


def long_runs(kernel=None, modes=("cold", "hot"), pm=True):
    """Every long run (LONG_SOURCES) of a kernel, or of all kernels."""
    out = []
    for d, pat, mode in LONG_SOURCES:
        if mode not in modes:
            continue
        for tag in _tags(d, pat if kernel is None else f"{kernel}{pat[1:]}" if pat.startswith("*_") else pat):
            x = load_run(d, tag, mode, pm=pm)
            if kernel is None or x["kernel"] == kernel:
                out.append(x)
    return out


def build_cache(workers=48):
    """Make the 1 s sampler bins of every long run, in parallel (the raw files are about 50 MB each)."""
    jobs = []
    for d, pat, mode in LONG_SOURCES:
        for tag in _tags(d, pat):
            cache = _cache_path(d, tag)
            pm_path = os.path.join(rdir(d), tag + "_pm.npz")
            if os.path.exists(cache) or not os.path.exists(pm_path):
                continue
            m, start, end, _ = load_replays(d, tag)
            jobs.append((pm_path, float(start[0]), int(np.ceil(end[-1] - start[0])), cache))
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            list(ex.map(_pm_bins, jobs))
    return len(jobs)


# ---------------------------------------------------------------------------------------
# allocation and process experiments
# ---------------------------------------------------------------------------------------
NESTED_SKIP_S = 1.0


def nested():
    """Per kernel: Y[P, R, B] (us per block mean), wall start per process, sets per ring, block s, GPU."""
    out_dir = rdir("nested")
    by_k = {}
    for p in sorted(glob.glob(os.path.join(out_dir, "*_p*.json"))):
        tag = os.path.basename(p)[:-5]
        if not os.path.exists(os.path.join(out_dir, tag + "_replays.npz")):
            continue
        m = json.load(open(p))
        z = np.load(os.path.join(out_dir, tag + "_replays.npz"))
        R = len(m["rings"])
        B = len(m["order"]) // R
        Y = np.zeros((R, B))
        cnt = np.zeros(R, int)
        for b, j in enumerate(m["order"]):
            s = z["seg"] == b + 1
            span, end = z["us"][s], z["end_s"][s]
            tt = end - (end[0] - span[0] / 1e6)
            Y[j, cnt[j]] = float((span[tt > NESTED_SKIP_S * m["scale"]] / m["rings"][j]["n"]).mean())
            cnt[j] += 1
        by_k.setdefault(m["kernel"], []).append((m["proc"], Y, m["wall_start"], m["rings"][0]["sets"], m["block_s"],
                                                 m["bdf"].split(":")[1]))
    res = {}
    for k, v in by_k.items():
        v.sort(key=lambda r: r[0])
        res[k] = dict(Y=np.stack([r[1] for r in v]), wall=np.array([r[2] for r in v]), sets=v[0][3],
                      block_s=float(v[0][4]), gpu=v[0][5])
    return res


def ringsize():
    """Per kernel: {sets per ring: [(process, ring value us, [block means])]}, block means with the first
    second of each block dropped."""
    out_dir = rdir("ringsize")
    res = {}
    for p in sorted(glob.glob(os.path.join(out_dir, "*_p*.json"))):
        tag = os.path.basename(p)[:-5]
        m = json.load(open(p))
        z = np.load(os.path.join(out_dir, tag + "_replays.npz"))
        rm = {}
        for b, j in enumerate(m["order"]):
            s = z["seg"] == b + 1
            span, end = z["us"][s], z["end_s"][s]
            tt = end - (end[0] - span[0] / 1e6)
            rm.setdefault(j, []).append(float(span[tt > 1.0 * m["scale"]].mean() / m["rings"][j]["n"]))
        for j, blocks in rm.items():
            res.setdefault(m["kernel"], {}).setdefault(m["rings"][j]["size"], []).append(
                (m["proc"], float(np.mean(blocks)), blocks))
    return res


def per_set():
    """Per kernel: laps x sets array of us per dispatch (eager, an event after each; first 2 laps dropped)."""
    res = {}
    for p in sorted(glob.glob(os.path.join(rdir("sets"), "*-sets_perset.npz"))):
        k = os.path.basename(p)[:-len("-sets_perset.npz")]
        res[k] = np.load(p)["all"][2:]
    return res


def recipe():
    """Every recipe run: dict(name, kernel, mode, us, wall_start, sets, warm_s, measure_s)."""
    out = []
    for p in sorted(glob.glob(os.path.join(rdir("recipe"), "*.json"))):
        m = json.load(open(p))
        if "us" not in m or "name" not in m:
            continue
        out.append(dict(name=m["name"], kernel=m["kernel"], mode=m["mode"], us=float(m["us"]),
                        wall_start=m.get("wall_start"), sets=m.get("sets"), warm_s=m.get("warm_s"),
                        measure_s=m.get("measure_s"), extra=m.get("extra", 0)))
    return out
