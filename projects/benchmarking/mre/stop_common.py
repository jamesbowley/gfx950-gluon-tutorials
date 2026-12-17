"""Shared pieces of the "when to stop timing" study (stop_event_ab, stop_long, stop_cooldown,
stop_sim, stop_tune; runbook: ../stop_runbook.md).

Kernels: KERNELS below. Each tensor of a kernel rotates over its own copies (timing_common.rotation;
build(rule="sets") gives the earlier whole sets, max(8, ceil(512 MiB / D) + 1) of them, D: bytes one
dispatch moves), and a 512 MiB read runs once after allocation, so the first timed dispatch does not
find the inputs' initialisation writes in the caches.

Timing: a graph of at least 4 ms of dispatches (graph_time.size_graph), replayed back to back with
an event after every replay (timing_common.boundary). Power, clocks and temperatures: the 1 ms
firmware metrics table (timing_common.pm_sampler), sampled in its own process to <tag>_pmraw.npz
and compacted at the end of the run to <tag>_pm.npz (load_pm), times relative to the run's t_ref.

Runs: one process per run (run_specs); a run whose <tag>.json exists is skipped, so a restarted
script resumes. The .json is written last (atomically): a run without it is incomplete, and its
other files are deleted before it is run again.
"""

import glob
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

from timing_common import pm_sampler as pm

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "stop")
MIB = 2 ** 20
ROT_BYTES = 512 * MIB    # (N - 1) D >= 512 MiB between visits to a set
FLUSH_BYTES = 512 * MIB
SETS_RULE = "max(8, ceil(512 MiB / D) + 1)"
MIN_GRAPH_MS = 4.0
SAMPLER_PERIOD_US = 250

KERNELS = {
    "gemm_pb": dict(kind="gemm", M=4096, N=4096, K=8192, tile=(256, 256),
                    label="GEMM 4096x4096x8192, 256x256 tile (power-bound)"),
    "gemm_lp": dict(kind="gemm", M=2048, N=2048, K=8192, tile=(256, 256),
                    label="GEMM 2048x2048x8192, 256x256 tile (64 tiles)"),
    "gemm_short": dict(kind="gemm", M=2048, N=2048, K=1024, tile=(128, 128),
                       label="GEMM 2048x2048x1024, 128x128 tile"),
    "skinny64": dict(kind="gemm", M=64, N=65536, K=8192, tile=(64, 256),
                     label="GEMM M=64, N=65536, K=8192, 64x256 tile"),
    # gemm_pb with K / 8: same tile and 256 workgroups, so only the K loop differs
    "gemm_short_pb": dict(kind="gemm", M=4096, N=4096, K=1024, tile=(256, 256),
                          label="GEMM 4096x4096x1024, 256x256 tile (gemm_pb at K/8)"),
    # skinny64 with non-temporal (.cg) loads of B, the 1 GiB streamed once per dispatch
    "skinny64_nt": dict(kind="gemm", M=64, N=65536, K=8192, tile=(64, 256), hints=("", ".cg", ""),
                        label="GEMM M=64, N=65536, K=8192, 64x256 tile, .cg loads of B"),
    "read1g": dict(kind="read", nbytes=2 ** 30, label="1 GiB read"),
    "read64": dict(kind="read", nbytes=64 * MIB, label="64 MiB read"),
    # BF16 A, B and C (FP32 accumulation); gemm_pb_bf16 matches blog_warm's and blog_naive's groups of that name
    "gemm_pb_bf16": dict(kind="gemm", M=4096, N=4096, K=8192, tile=(256, 256), dtype="bfloat16",
                         label="GEMM 4096x4096x8192, 256x256 tile (power-bound), BF16"),
    "gemm_lp_bf16": dict(kind="gemm", M=2048, N=2048, K=8192, tile=(256, 256), dtype="bfloat16",
                         label="GEMM 2048x2048x8192, 256x256 tile (64 tiles), BF16"),
    "skinny64_bf16": dict(kind="gemm", M=64, N=65536, K=8192, tile=(64, 256), dtype="bfloat16",
                          label="GEMM M=64, N=65536, K=8192, 64x256 tile, BF16"),
}

OFFSET_WINDOWS = [(0.05, 1.0), (1.0, 10.0), (10.0, 60.0)]  # s since the start of timing
OFFSET_NAMES = ["50ms-1s", "1-10s", "10-60s"]
STEADY_S = 60.0  # steady state: the mean over the last 60 s of a run of at least 120 s


# ---------------------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------------------
def n_sets(set_bytes):
    return max(8, math.ceil(ROT_BYTES / set_bytes) + 1)


def flush_read():
    """One 512 MiB read (pushes the inputs' initialisation writes out of L2 and MALL)."""
    import torch
    from timing_common import kernels
    launch, _, info = kernels.make_read(FLUSH_BYTES)
    launch()
    torch.cuda.synchronize()
    del info["tensors"]


def _strip(info):
    return {k: v for k, v in info.items() if k != "tensors"}


def build(name, seed=0, rule="per_tensor"):
    """Rotating inputs of kernel `name`: (launchers, info). The first dispatch is checked.
    rule: "per_tensor" (timing_common.rotation: each tensor its own copies) or "sets" (whole sets,
    n_sets of the bytes of a set, as in the runs before 2026-12-07)."""
    import torch
    from timing_common import kernels
    spec = KERNELS[name]
    if rule == "per_tensor":
        from timing_common import rotation
        launchers, info = rotation.build(spec, seed=seed)
        flush_read()
        info.update(kernel_name=name, label=spec["label"], sets=info["period"], set_bytes=info["bytes"],
                    sets_rule=rotation.RULE, flush_bytes=FLUSH_BYTES, seed=seed)
        return launchers, info
    assert rule == "sets", rule
    launchers, info, sets, ptrs = [], None, None, []
    s = 0
    while sets is None or s < sets:
        torch.manual_seed(1000 * seed + s)
        if spec["kind"] == "gemm":
            launch, check, inf = kernels.make_skinny(spec["K"], M=spec["M"], N=spec["N"], tile=spec["tile"],
                                                     hints=spec.get("hints"),
                                                     dtype=getattr(torch, spec.get("dtype", "float16")))
        else:
            launch, check, inf = kernels.make_read(spec["nbytes"])
        if s == 0:
            check()
            info = _strip(inf)
            sets = n_sets(info["bytes"])
        ptrs.append([int(t.data_ptr()) for t in inf["tensors"]])
        launchers.append(launch)
        s += 1
    torch.cuda.synchronize()
    flush_read()
    info.update(kernel_name=name, label=spec["label"], sets=sets, set_bytes=info["bytes"],
                sets_rule=SETS_RULE, flush_bytes=FLUSH_BYTES, seed=seed, data_ptrs=ptrs)
    return launchers, info


def graph(launchers):
    """(graph, dispatches per replay, estimated us per dispatch)."""
    from timing_common import graph_time
    return graph_time.size_graph(launchers, MIN_GRAPH_MS)


# ---------------------------------------------------------------------------------------
# firmware metrics
# ---------------------------------------------------------------------------------------
_DT = np.dtype([(name, ("<u8" if t == "Q" else "<u4"), (n,)) if n > 1 else
                (name, ("<u8" if t == "Q" else "<u4")) for name, t, n in pm.FIELDS])
assert _DT.itemsize == pm.TABLE.size


def _tables(raw):
    pm.decode(raw[0].tobytes())  # raises on a table version the decoder does not know
    return np.ascontiguousarray(raw[:, pm.HEADER.size:pm.HEADER.size + pm.TABLE.size]).view(_DT).reshape(-1)


def _temps(a, hi):
    """Per-die temperatures (integer degC in the table); 0 and values above hi are not valid."""
    a = a.astype(np.float32)
    a[(a <= 0) | (a > hi)] = np.nan
    return a.astype(np.float16)


# table fields that compact_pm turns into the derived channels; every other field is kept raw
DERIVED_FIELDS = {"AccumulationCounter", "Timestamp", "SocketEnergyAcc", "XcdEnergyAcc", "AidEnergyAcc", "HbmEnergyAcc",
                  "GfxclkFrequencyLimit", "GfxclkFrequencyAcc", "GfxBusyAcc", "PptResidencyAcc", "DramBandwidthAcc",
                  "SocketPower", "MaxSocketTemperature", "MaxHbmTemperature", "XcdTemperature", "AidTemperature",
                  "HbmTemperature", "SocketPowerLimit",
                  # not kept: duplicates of a derived channel (clk_mhz, dram_gbps) or of a kept field
                  "GfxclkFrequency", "DramBandwidthUtilizationAcc", "MaxSocketTemperatureAcc",
                  "MaxHbmTemperatureAcc", "MaxVrTemperatureAcc"}


def _smallest_int(d):
    for dt in (np.int8, np.int16, np.int32):
        info = np.iinfo(dt)
        if d.min() >= info.min and d.max() <= info.max:
            return d.astype(dt)
    return d


def _raw_fields(T):
    """Every table field not in DERIVED_FIELDS, losslessly and compactly, on the same rows as the
    derived channels: c_<name> (constant over the run), or f_<name> (first row) and d_<name> (the change
    from each row to the next, in the smallest int type). Units are the table's (load_pm rebuilds them)."""
    out = {}
    for name, _, _ in pm.FIELDS:
        if name in DERIVED_FIELDS:
            continue
        v = T[name][1:].astype(np.int64)
        d = np.diff(v, axis=0)
        if not d.any():
            out["c_" + name] = v[0]
        else:
            out["f_" + name] = v[0]
            out["d_" + name] = _smallest_int(d)
    return out


def compact_pm(raw_path, out_path, t_ref_ns):
    """Decode a sampler file into per-window arrays (see load_pm), save them compressed and
    delete the raw file."""
    z = np.load(raw_path)
    raw = z["raw"]
    if len(raw) < 2:
        raise RuntimeError(f"{raw_path}: {len(raw)} tables")
    T = _tables(raw)
    f = lambda k: T[k].astype(np.float64)
    ts = f("Timestamp") * pm.TS_S
    dt = np.diff(ts)
    dcnt = np.diff(f("AccumulationCounter"))
    e = lambda k: (np.diff(f(k)) * pm.ENERGY_J / dt).astype(np.float32)
    lim = f("GfxclkFrequencyLimit") / pm.FIX
    lim_tick = np.full(len(T) - 1, np.nan)
    ok = dcnt == 1
    lim_tick[ok] = (lim[1:][ok] - 0.99 * lim[:-1][ok]) / 0.01
    host = (z["t0_ns"] + z["t1_ns"]) / 2
    out = dict(
        t_s=((host[1:] - t_ref_ns) / 1e9),
        ticks=dcnt.astype(np.int32),
        socket_w=e("SocketEnergyAcc"), xcd_w=e("XcdEnergyAcc"), aid_w=e("AidEnergyAcc"), hbm_w=e("HbmEnergyAcc"),
        clk_mhz=(np.diff(f("GfxclkFrequencyAcc"), axis=0) / pm.FIX / dcnt[:, None]).astype(np.float32),
        busy_min=(np.diff(f("GfxBusyAcc"), axis=0) / pm.FIX / dcnt[:, None]).min(axis=1).astype(np.float32),
        busy_xcd=(np.diff(f("GfxBusyAcc"), axis=0) / pm.FIX / dcnt[:, None]).astype(np.float16),
        ppt_frac=(np.diff(f("PptResidencyAcc")) / dcnt).astype(np.float32),
        dram_gbps=(np.diff(f("DramBandwidthAcc")) / pm.FIX / dcnt).astype(np.float32),
        ppt0_limit_mhz=lim_tick.astype(np.float32),
        socket_power_smoothed_w=(f("SocketPower")[1:] / pm.FIX).astype(np.float32),
        socket_c=(f("MaxSocketTemperature")[1:] / pm.FIX).astype(np.float32),
        hbm_max_c=(f("MaxHbmTemperature")[1:] / pm.FIX).astype(np.float32),
        xcd_c=_temps(T["XcdTemperature"][1:], 200),
        aid_c=_temps(T["AidTemperature"][1:], 200),
        hbm_c=_temps(T["HbmTemperature"][1:], 150),
        limit_w=(f("SocketPowerLimit")[1:] / pm.FIX).astype(np.float32),
        pmfw_version=int(z["pmfw_version"]), bdf=str(z["bdf"]),
        **_raw_fields(T),
    )
    np.savez_compressed(out_path, **out)
    os.remove(raw_path)


def load_pm(path):
    """Per-window arrays of a compacted sampler file. t_s: window end, s since the run's t_ref;
    socket/xcd/aid/hbm W; clk_mhz [n, 8]; busy_min (least busy XCD, %); busy_xcd [n, 8] (%, files
    written since 2026-12-12); ppt_frac (fraction of ticks
    at the PPT limit); socket_c, hbm_max_c, xcd_c [n, 8], aid_c [n, 4], hbm_c [n, 8] (degC, NaN where
    not valid); limit_w (socket power limit). Files written since 2026-11-29 also hold every other
    table field: raw_<name> (int64, the table's units, one row per window) where it varied, and
    const_<name> where it did not."""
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


def socket_temp(bdf):
    with open(f"/sys/bus/pci/devices/{bdf}/pm_metrics", "rb") as f:
        raw = f.read(pm.READ_BYTES)
    return pm.decode(raw)["MaxSocketTemperature"] / pm.FIX


def cool_down(bdf, max_s=300.0, window_s=30.0, settle_c=0.3):
    """Wait, idle, until the socket temperature fell less than settle_c over the last window_s,
    or max_s. Returns dict(cool_s, start_c, end_c)."""
    t0 = time.monotonic()
    hist = [(0.0, socket_temp(bdf))]
    while True:
        time.sleep(1.0)
        el = time.monotonic() - t0
        hist.append((el, socket_temp(bdf)))
        if el >= max_s:
            break
        if el >= window_s:
            old = [T for t, T in hist if t <= el - window_s][-1]
            if old - hist[-1][1] < settle_c:
                break
    return dict(cool_s=round(hist[-1][0], 1), start_c=hist[0][1], end_c=hist[-1][1])


class Recording:
    """The sampler for the duration of a with-block; t_ref_ns is set on entry (after the sampler
    started). On exit the raw file becomes <tag>_pm.npz."""

    def __init__(self, out, tag, bdf=None):
        self.raw = os.path.join(out, tag + "_pmraw.npz")
        self.path = os.path.join(out, tag + "_pm.npz")
        self.bdf = bdf

    def __enter__(self):
        self.bdf = self.bdf or pm.bdf_of_current_device()
        self.s = pm.PmSampler(self.bdf, self.raw, period_us=SAMPLER_PERIOD_US)
        self.s.__enter__()
        self.t_ref_ns = time.monotonic_ns()
        return self

    def __exit__(self, *exc):
        self.s.__exit__(*exc)
        if exc[0] is None:
            compact_pm(self.raw, self.path, self.t_ref_ns)
        return False


def save_replays(out, tag, r, t_ref_ns, name="replays", **extra):
    """Per-replay spans of a boundary run, ends relative to t_ref (s)."""
    np.savez_compressed(os.path.join(out, f"{tag}_{name}.npz"), us=r["us"], end_s=r["end_s"],
                        seg=r["seg"], start_offset_s=(r["t0_ns"] - t_ref_ns) / 1e9,
                        host_s=(r["host_ns"] - t_ref_ns) / 1e9, **extra)


# ---------------------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------------------
def save_json(path, d):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, path)


def clean(out, tag):
    for f in glob.glob(os.path.join(glob.escape(out), glob.escape(tag) + "_*")) + [os.path.join(out, tag + ".json.tmp")]:
        if os.path.exists(f):
            os.remove(f)


def worker_spec():
    """The spec of a --worker invocation, or None in the parent."""
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        return json.loads(sys.argv[2])
    return None


def visible_bdf():
    """PCI address of HIP device 0 (HIP_VISIBLE_DEVICES), without initialising HIP here."""
    return pm.bdfs_of_visible_devices(1)[0]


def run_specs(script, specs, out, cool_max_s=None, describe=None):
    """Run each spec in its own process (python script --worker <spec>), skipping specs whose
    <tag>.json exists. cool_max_s: cool_down before every run (up to that many s) where the spec
    has cool=True. describe(meta) -> text after the progress counter."""
    os.makedirs(out, exist_ok=True)
    bdf = visible_bdf()
    N = len(specs)
    for i, spec in enumerate(specs):
        tag = spec["tag"]
        path = os.path.join(out, tag + ".json")
        if os.path.exists(path):
            print(f"[{i + 1}/{N}] {tag}: done, skipped", flush=True)
            continue
        clean(out, tag)
        spec = dict(spec, out=out, bdf=bdf)
        if spec.get("cool") and cool_max_s:
            spec["cooling"] = cool_down(bdf, max_s=cool_max_s)
        t0 = time.time()
        p = subprocess.run([sys.executable, os.path.abspath(script), "--worker", json.dumps(spec)], cwd=HERE)
        if p.returncode or not os.path.exists(path):
            # a worker that aborted (e.g. a GPU memory fault) leaves its sampler process running
            subprocess.run(["pkill", "-INT", "-f", os.path.join(os.path.abspath(out), tag + "_pmraw.npz")])
            raise SystemExit(f"{tag} failed (exit {p.returncode})")
        m = json.load(open(path))
        txt = describe(m) if describe else ""
        print(f"[{i + 1}/{N}] {tag}: {txt} ({time.time() - t0:.0f} s)", flush=True)


def environment():
    import torch
    import triton
    return dict(host=os.uname().nodename, torch=torch.__version__, triton=triton.__version__,
                gpu=torch.cuda.get_device_name(0), bdf=pm.bdf_of_current_device())


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def load_replays(out, tag, name="replays"):
    """(meta, dict(start_s, end_s, us, seg)) with us per dispatch (span / dispatches per replay)."""
    m = json.load(open(os.path.join(out, tag + ".json")))
    z = np.load(os.path.join(out, f"{tag}_{name}.npz"))
    span = z["us"]
    end = z["end_s"] + float(z["start_offset_s"])
    n = np.asarray(m["n"], dtype=np.float64)
    if n.ndim:
        n = n[z["seg"]]
    return m, dict(start_s=end - span / 1e6, end_s=end, us=span / n, span_us=span, seg=z["seg"])


def mean_between(r, a, b):
    """Mean us per dispatch over the replays that start at or after a and end by b (s since
    the start of timing, r["start_s"][0])."""
    t0 = r["start_s"][0]
    s = (r["start_s"] - t0 >= a) & (r["end_s"] - t0 <= b)
    return float(r["us"][s].mean()) if s.any() else float("nan")


def duration(r):
    return float(r["end_s"][-1] - r["start_s"][0])


def steady(r, last=STEADY_S):
    T = duration(r)
    if T < 2 * last:
        return float("nan")
    return mean_between(r, T - last, T)


def offsets(r, ref):
    return [100 * (mean_between(r, a, b) / ref - 1) for a, b in OFFSET_WINDOWS]


def binned(t, y, width, t_max=None):
    t_max = t.max() if t_max is None else t_max
    edges = np.arange(0, t_max + width, width)
    idx = np.digitize(t, edges) - 1
    cnt = np.bincount(idx[idx >= 0], minlength=len(edges))[:len(edges) - 1]
    sm = np.bincount(idx[idx >= 0], weights=y[idx >= 0], minlength=len(edges))[:len(edges) - 1]
    ok = cnt > 0
    return (edges[:-1] + width / 2)[ok], sm[ok] / cnt[ok]


def settling_time(r, ref, tol_pct, bin_s=1.0, last=STEADY_S):
    """End of the last bin_s bin before the steady window whose mean is outside tol_pct of ref
    (0 if none): from then on every bin is within the tolerance."""
    if not np.isfinite(ref):
        return float("nan")
    t0 = r["start_s"][0]
    T = duration(r)
    x, y = binned(r["end_s"] - t0, r["us"], bin_s, t_max=T - last)
    bad = np.abs(y / ref - 1) * 100 > tol_pct
    return float(x[bad][-1] + bin_s / 2) if bad.any() else 0.0


def pm_between(p, a, b, busy=None):
    """Means of the sampler fields over windows ending in [a, b] (s since t_ref)."""
    s = (p["t_s"] >= a) & (p["t_s"] <= b)
    if busy is not None:
        s &= p["busy_min"] >= busy
    if not s.any():
        return {}
    with np.errstate(all="ignore"):
        return dict(socket_w=float(p["socket_w"][s].mean()), xcd_w=float(p["xcd_w"][s].mean()),
                    hbm_w=float(p["hbm_w"][s].mean()), ppt=float(p["ppt_frac"][s].mean()),
                    clk_mhz=float(p["clk_mhz"][s].mean()),
                    clk_slowest_mhz=float(p["clk_mhz"][s].mean(axis=0).min()),
                    socket_c=float(p["socket_c"][s].mean()),
                    xcd_c=float(np.nanmean(np.nanmax(p["xcd_c"][s], axis=1))),
                    hbm_c=float(np.nanmean(np.nanmax(p["hbm_c"][s], axis=1))),
                    limit_w=float(p["limit_w"][s].mean()), dram_gbps=float(p["dram_gbps"][s].mean()))


def pct_per_c(r, p, ref, t_min=10.0, bin_s=1.0):
    """Slope of time per dispatch against socket temperature, % of ref per degC, over 1 s bins
    from t_min s on."""
    if not np.isfinite(ref):
        return float("nan")
    t0 = r["start_s"][0]
    x, y = binned(r["end_s"] - t0, r["us"], bin_s)
    tp = p["t_s"] - t0
    xc, c = binned(tp[tp >= 0], p["socket_c"][tp >= 0], bin_s)
    s = x >= t_min
    if s.sum() < 10:
        return float("nan")
    cc = np.interp(x[s], xc, c)
    if np.ptp(cc) < 1.0:
        return float("nan")
    return float(np.polyfit(cc, y[s], 1)[0] / ref * 100)


def md_table(header, rows):
    L = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    L += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return L


def fmt(x, spec=".2f"):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NaN"
    return format(x, spec)
