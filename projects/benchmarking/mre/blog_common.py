"""Shared protocol of the blog experiment sweep (results/blog/<experiment>/).

A run is one process (run_specs). It builds every condition's rotating ring (stop_common.build: each
tensor its own copies, 512 MiB of other data between two uses of a copy, then a 512 MiB read) and
captures one graph of at least 4 ms per condition, all before the firmware sampler starts. Then, with
the sampler running from IDLE_S of idle before to IDLE_S after:

  warm-up   rounds of one BLOCK_S block per condition, in a shuffled order, back to back, until the
            stopping test passes on the round means (WarmTest), or WARM_CAP_S
  measured  ROUNDS more such rounds

A block of a graph condition replays its graph back to back with an event after every replay; nothing
idles between two such blocks. A block of an eager condition launches the kernel on its own, with an
event pair around every dispatch, waits for it, then waits gap_s more on the host before the next.

Per block: us per dispatch (the replays that ended after the block's first SKIP_S, span / dispatches),
and the sampler's means over the same window. Against the baseline condition: the paired differences
within each measured round, their mean and 95% t interval; drift slower than a round cancels.

--full: one process per condition and repeat (the same machinery with one condition, ROUNDS_FULL
rounds); conditions are compared by Welch's t over the processes (stop_recipe.compare).

Kept per run (tag), nothing deleted:
  <tag>.json           spec, conditions, warm-up checks, GPU identity and clock state before and after,
                       git state, environment, each condition's ring layout
  <tag>_replays.npz    every replay's (or eager dispatch's) span, block and host time; the block table
  <tag>_pm.npz         the firmware metrics table, every field, every 250 us (stop_common.compact_pm)
  logs/<tag>.log       the process's stdout and stderr
  traces/<tag>/        rocprofv3 output for runs under it, gzipped
"""

import argparse
import collections
import ctypes
import glob
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time

import numpy as np

import stop_common as sc

ROOT = os.path.join(sc.HERE, "results", "blog")
ROUNDS = 4
ROUNDS_FULL = 8
REPS_FULL = 3
BLOCK_S = 5.0
SKIP_S = 1.0
X_PCT = 0.25
W_SHORT_S = 10.0
W_LONG_S = 33.0
PPT_POWER_BOUND = 0.5
PPT_FROM_S = 2.0
WARM_CAP_S = 300.0
IDLE_S = 1.0
MIN_FREE_GB = 8.0


# ---------------------------------------------------------------------------------------
# what a run records about the GPU and the code
# ---------------------------------------------------------------------------------------
def _sysfs(bdf, name):
    try:
        with open(f"/sys/bus/pci/devices/{bdf}/{name}") as f:
            return f.read().strip()
    except OSError:
        return None


def amd_smi_index(bdf):
    """amd-smi numbers the GPUs of this node in PCI order."""
    bdfs = sorted(os.path.basename(p) for p in glob.glob("/sys/bus/pci/drivers/amdgpu/0000:*"))
    return bdfs.index(bdf) if bdf in bdfs else None


def clock_state(bdf):
    """Performance level (auto, manual, perf_determinism, ...) and the OD_SCLK range from sysfs: what
    `amd-smi set` changes. No amd-smi call (it would open /dev/kfd and pause every GPU)."""
    od = _sysfs(bdf, "pp_od_clk_voltage") or ""
    sclk = []
    if "OD_SCLK:" in od:
        for ln in od.split("OD_SCLK:")[1].splitlines()[1:]:
            m = re.match(r"\s*\d+:\s*(\d+)\s*Mhz", ln, re.I)
            if not m:
                break
            sclk.append(int(m.group(1)))
    return dict(perf_level=_sysfs(bdf, "power_dpm_force_performance_level"),
                od_sclk_min_mhz=sclk[0] if sclk else None, od_sclk_max_mhz=sclk[-1] if sclk else None,
                pp_dpm_sclk=_sysfs(bdf, "pp_dpm_sclk"), pp_dpm_fclk=_sysfs(bdf, "pp_dpm_fclk"),
                pp_dpm_mclk=_sysfs(bdf, "pp_dpm_mclk"), pp_od_clk_voltage=od)


def gpu_identity(bdf):
    caps = glob.glob(f"/sys/bus/pci/devices/{bdf}/hwmon/hwmon*/power1_cap")
    cap = int(open(caps[0]).read()) / 1e6 if caps else None
    return dict(bdf=bdf, hip_visible_devices=os.environ.get("HIP_VISIBLE_DEVICES"), amd_smi_index=amd_smi_index(bdf),
                product=_sysfs(bdf, "product_name"), serial=_sysfs(bdf, "serial_number"),
                unique_id=_sysfs(bdf, "unique_id"), vbios=_sysfs(bdf, "vbios_version"),
                vbios_build=_sysfs(bdf, "vbios_build"), power_cap_w=cap, numa_node=_sysfs(bdf, "numa_node"),
                clock_state=clock_state(bdf), socket_c=sc.socket_temp(bdf))


_GIT = None


def git_state():
    global _GIT
    if _GIT is None:
        def g(*a):
            return subprocess.run(["git", "-c", "safe.directory=*", *a], cwd=sc.HERE, capture_output=True,
                                  text=True).stdout
        diff = g("diff", "HEAD")
        _GIT = dict(commit=g("rev-parse", "HEAD").strip(), diff_sha256=hashlib.sha256(diff.encode()).hexdigest(),
                    diff_bytes=len(diff), modified=g("status", "--porcelain", "--untracked-files=no").splitlines())
    return _GIT


def free_gb(path="/"):
    return shutil.disk_usage(path).free / 1e9


def busy(bdf, max_w=300.0, max_vram_gib=2.0):
    """None if the GPU looks idle from sysfs (socket power, VRAM in use), else why not. Unlike amd-smi this
    does not open /dev/kfd, which would pause the work on every GPU of the node."""
    from timing_common import pm_sampler as pm
    w = pm.decode(open(f"/sys/bus/pci/devices/{bdf}/pm_metrics", "rb").read(pm.READ_BYTES))["SocketPower"] / pm.FIX
    vram = int(_sysfs(bdf, "mem_info_vram_used") or 0) / 2 ** 30
    return None if w <= max_w and vram <= max_vram_gib else f"{bdf}: {w:.0f} W, {vram:.1f} GiB VRAM in use"


# ---------------------------------------------------------------------------------------
# conditions
# ---------------------------------------------------------------------------------------
class Cond:
    """A graph condition (graph: one replay; n: the dispatches one replay's time is divided by), an
    eager one (launch: one dispatch; gap_s: host wait after each dispatch has finished), or a call (call():
    one measurement by some other method, returning its per-kernel times in ms, as do_bench's "all").
    keep: whatever holds the tensors the graph uses (their launchers). A captured graph holds no reference
    to them, so without it the caching allocator would hand their memory to the next allocation."""

    def __init__(self, name, graph=None, n=1, launch=None, gap_s=None, call=None, meta=None, keep=None,
                 probe=None, probe_n=None):
        self.name, self.graph, self.n, self.launch, self.gap_s, self.call = name, graph, n, launch, gap_s, call
        self.kind = "graph" if graph is not None else "call" if call is not None else "eager"
        self.meta = meta or {}
        self.keep = keep
        self.probe, self.probe_n = probe, probe_n   # graph conditions: one replay of probe, alone in the trace region

    def describe(self):
        return dict(name=self.name, kind=self.kind, n=self.n, gap_s=self.gap_s, probe_n=self.probe_n, **self.meta)


def ring_info(info):
    return {k: v for k, v in info.items() if k not in ("variant_launchers",)}


def graph_cond(name, launchers, n=None, meta=None):
    """A graph of at least 4 ms of launchers, in whole periods; n defaults to every dispatch."""
    g, d, t = sc.graph(launchers)
    return Cond(name, graph=g, n=n(d) if callable(n) else (n or d),
                meta=dict(meta or {}, dispatches_per_replay=d, us_estimate=t), keep=launchers)


# AITER model tuning CSVs for gfx950: 256 output tiles, one K partition.
MODEL_KERNELS = {
    "llama405b_m64": dict(kind="flydsl_gemm", M=64, N=16384, K=2048, dtype="bfloat16",
                          config=dict(block_m=64, block_n=64, block_k=64, stages=7, split_k=1,
                                      m_waves=2, n_waves=2, k_waves=2, group_m=0),
                          label="Llama 405B GEMM 64x16384x2048, BF16, AITER FlyDSL"),
    "glm5_m64": dict(kind="flydsl_gemm", M=64, N=4096, K=2048, dtype="bfloat16",
                     config=dict(block_m=32, block_n=32, block_k=64, stages=8, split_k=1,
                                 m_waves=2, n_waves=2, k_waves=1, group_m=0),
                     label="GLM-5 GEMM 64x4096x2048, BF16, AITER FlyDSL"),
    "qwen35_m64": dict(kind="flydsl_gemm", M=64, N=4096, K=512, dtype="bfloat16",
                       config=dict(block_m=32, block_n=32, block_k=64, stages=9, split_k=1,
                                   m_waves=1, n_waves=2, k_waves=1, group_m=0),
                       label="Qwen3.5-397B GEMM 64x4096x512, BF16, AITER FlyDSL"),
}
def kernel_spec(name):
    return MODEL_KERNELS[name] if name in MODEL_KERNELS else sc.KERNELS[name]


def kernel_cond(name, kernel, seed=0, min_copies=None, post_init=None, **overrides):
    """(graph condition, ring info) of one stop_common kernel; overrides: spec keys such as fill, dtype,
    kind, variants. min_copies: the ring's floor instead of rotation.MIN_COPIES. post_init runs once after
    ring initialization and before any graph-sizing launches."""
    from timing_common import rotation
    spec = dict(kernel_spec(kernel), **overrides)
    kw = {} if min_copies is None else dict(min_copies=min_copies)
    launchers, info = rotation.build(spec, seed=seed, **kw)
    if post_init is not None:
        post_init()
    meta = dict(kernel=kernel, ring=ring_info(info), **{k: v for k, v in overrides.items() if k != "variants"})
    return graph_cond(name, launchers, meta=meta), info


# ---------------------------------------------------------------------------------------
# the measurement
# ---------------------------------------------------------------------------------------
class WarmTest:
    """The stopping test of stop_recipe.Stopper on round means: the mean over conditions of each
    condition's mean over the last k rounds against the k rounds before, k = ceil(W / round), W =
    W_LONG_S when the firmware has shown the GPU at the power limit more than half the time since
    PPT_FROM_S, else W_SHORT_S. Passes when they agree within X_PCT."""

    def __init__(self, bdf, round_s, scale=1.0, x=X_PCT):
        from timing_common import pm_sampler as pm
        self.pm, self.path = pm, f"/sys/bus/pci/devices/{bdf}/pm_metrics"
        self.round_s, self.scale, self.x = round_s, scale, x
        self.t0 = time.monotonic()
        self.ppt0, self.ppt = None, 0.0
        self.rounds, self.checks = [], []

    def _acc(self):
        d = self.pm.decode(open(self.path, "rb").read(self.pm.READ_BYTES))
        return float(d["PptResidencyAcc"]), float(d["AccumulationCounter"])

    def add(self, means):
        el = time.monotonic() - self.t0
        if el >= PPT_FROM_S * self.scale:
            acc = self._acc()
            if self.ppt0 is None:
                self.ppt0 = acc
            elif acc[1] > self.ppt0[1]:
                self.ppt = (acc[0] - self.ppt0[0]) / (acc[1] - self.ppt0[1])
        self.rounds.append(np.asarray(means, dtype=np.float64))
        W = (W_LONG_S if self.ppt > PPT_POWER_BOUND else W_SHORT_S) * self.scale
        k = max(1, math.ceil(W / self.round_s))
        if len(self.rounds) < 2 * k:
            self.checks.append(dict(t_s=el, W_s=W, k=k, diff_pct=None, ppt=self.ppt))
            return False
        with np.errstate(all="ignore"):
            late = np.nanmean(np.array(self.rounds[-k:]), axis=0)
            early = np.nanmean(np.array(self.rounds[-2 * k:-k]), axis=0)
            d = 100 * abs(float(np.nanmean(late / early)) - 1)
        self.checks.append(dict(t_s=el, W_s=W, k=k, diff_pct=d, ppt=self.ppt))
        return d < self.x


class Tracer:
    """roctx resume / pause for rocprofv3 --selected-regions, when run under it (BLOG_TRACE=1)."""

    def __init__(self):
        self.lib, self.on = None, False
        if os.environ.get("BLOG_TRACE") == "1":
            from timing_common import rotating
            self.lib = ctypes.CDLL(rotating.roctx_path())

    def resume(self):
        if self.lib is not None and not self.on:
            self.lib.roctxProfilerResume(0)
            self.on = True

    def pause(self):
        if self.lib is not None and self.on:
            self.lib.roctxProfilerPause(0)
            self.on = False


def _spin_wait(s):
    if s >= 2e-3:
        time.sleep(s)
        return
    t = time.perf_counter() + s
    while time.perf_counter() < t:
        pass


def run_blocks(conds, bdf, rounds=ROUNDS, block_s=BLOCK_S, warm=True, warm_cap_s=WARM_CAP_S, seed=0, scale=1.0,
               tracer=None, trace_s=None, max_inflight=4, skip_s=SKIP_S):
    """The warm-up and measured rounds (module docstring). tracer / trace_s: trace the trace_s s after the
    first skip_s of every measured block. Returns the per-entry arrays, the block table and the warm-up."""
    import torch
    Ev = lambda: torch.cuda.Event(enable_timing=True)
    rng = random.Random(seed)
    ns = lambda s: int(s * 1e9)
    us, blk, host, gap, call = [], [], [], [], []
    B = dict(cond=[], round=[], t0=[], t1=[])
    sums = collections.defaultdict(float)
    cnts = collections.defaultdict(int)
    pend = collections.deque()
    prev = Ev()
    prev.record()
    t_start = time.monotonic_ns()
    n_calls = 0

    def note(span, b, t_host, g=float("nan"), k=-1):
        us.append(span)
        blk.append(b)
        host.append(t_host)
        gap.append(g)
        call.append(k)
        if t_host >= B["t0"][b] + ns(skip_s * scale):
            sums[b] += span
            cnts[b] += 1

    def drain(k):
        while len(pend) > k:
            a, z, b, kk = pend.popleft()
            z.synchronize()
            note(a.elapsed_time(z) * 1e3, b, time.monotonic_ns(), k=kk)

    wt = WarmTest(bdf, len(conds) * block_s * scale, scale) if warm else None
    warm_round, settled, r = (None if warm else 0), (None if warm else True), 0
    while True:
        order = list(range(len(conds)))
        rng.shuffle(order)
        measuring = warm_round is not None
        for ci in order:
            c = conds[ci]
            b = len(B["cond"])
            B["cond"].append(ci)
            B["round"].append(r - warm_round if measuring else -1)
            t0 = time.monotonic_ns()
            B["t0"].append(t0)
            t_stop = t0 + ns(block_s * scale)
            tr_a = t0 + ns(skip_s * scale) if (tracer is not None and measuring and trace_s) else None
            tr_b = tr_a + ns(trace_s * scale) if tr_a else None
            if c.kind == "graph":
                probed = False
                while (now := time.monotonic_ns()) < t_stop:
                    g, kk = c.graph, -1
                    if tr_a and c.probe is not None:
                        if not probed and now >= tr_a:
                            tracer.resume()
                            g, kk, probed = c.probe, -2, True
                    elif tr_a and not tracer.on and tr_a <= now < tr_b:
                        tracer.resume()
                    elif tr_a and tracer.on and now >= tr_b:
                        tracer.pause()
                    g.replay()
                    e = Ev()
                    e.record()
                    if kk == -2:
                        tracer.pause()
                    pend.append((prev, e, b, kk))
                    prev = e
                    if len(pend) > max_inflight:
                        drain(max_inflight)
            elif c.kind == "call":
                drain(0)
                while time.monotonic_ns() < t_stop:
                    vals = c.call()
                    t_host = time.monotonic_ns()
                    for v in vals:
                        note(float(v) * 1e3, b, t_host, k=n_calls)
                    n_calls += 1
                torch.cuda.synchronize()
                prev = Ev()
                prev.record()
            else:
                drain(0)
                last = None
                while (now := time.monotonic_ns()) < t_stop:
                    if tr_a and not tracer.on and tr_a <= now < tr_b:
                        tracer.resume()
                    elif tr_a and tracer.on and now >= tr_b:
                        tracer.pause()
                    e0, e1 = Ev(), Ev()
                    e0.record()
                    c.launch()
                    e1.record()
                    e1.synchronize()
                    note(e0.elapsed_time(e1) * 1e3, b, time.monotonic_ns(),
                         last.elapsed_time(e0) * 1e3 if last is not None else float("nan"))
                    last = e1
                    _spin_wait(c.gap_s)
                prev = Ev()
                prev.record()
            if tracer is not None:
                tracer.pause()
            B["t1"].append(time.monotonic_ns())
        if not measuring:
            means = [float("nan")] * len(conds)
            for b in range(len(B["cond"]) - len(conds), len(B["cond"])):
                if cnts[b]:
                    means[B["cond"][b]] = sums[b] / (cnts[b] * conds[B["cond"][b]].n)
            ok = wt.add(means)
            if ok or time.monotonic_ns() - t_start >= ns(warm_cap_s * scale):
                warm_round, settled = r + 1, bool(ok)
        elif r - warm_round + 1 >= rounds:
            break
        r += 1
    drain(0)
    warm_info = dict(settled=settled, rounds=warm_round, seconds=(B["t0"][warm_round * len(conds)] - t_start) / 1e9
                     if warm_round * len(conds) < len(B["t0"]) else None,
                     checks=wt.checks if wt else [], ppt=wt.ppt if wt else None)
    return dict(us=np.array(us), block=np.array(blk, dtype=np.int32), host_ns=np.array(host, dtype=np.int64),
                gap_us=np.array(gap), call=np.array(call, dtype=np.int32), b_cond=np.array(B["cond"], dtype=np.int16),
                b_round=np.array(B["round"], dtype=np.int16), b_t0_ns=np.array(B["t0"], dtype=np.int64),
                b_t1_ns=np.array(B["t1"], dtype=np.int64), t_start_ns=t_start, warm=warm_info)


def measure(spec, conds, extra=None, tracer=None, trace_s=None):
    """Run the rounds of conds under the sampler and write <tag>.json and <tag>_replays.npz. Returns the
    run's metadata."""
    import torch
    out, tag, bdf = spec["out"], spec["tag"], spec["bdf"]
    torch.cuda.synchronize()
    meta = dict(spec, gpu=gpu_identity(bdf), git=git_state(), pid=os.getpid(), wall_proc=spec.get("_wall_proc"))
    with sc.Recording(out, tag, bdf) as rec:
        time.sleep(IDLE_S)
        wall_start = time.time()
        r = run_blocks(conds, bdf, rounds=spec["rounds"], block_s=spec["block_s"], warm=spec.get("warm", True),
                       warm_cap_s=spec.get("warm_cap_s", WARM_CAP_S), seed=spec.get("seed", 0),
                       scale=spec.get("scale", 1.0), tracer=tracer, trace_s=trace_s)
        wall_end = time.time()
        time.sleep(IDLE_S)
    t_ref = rec.t_ref_ns
    rel = lambda a: (np.asarray(a, dtype=np.int64) - t_ref) / 1e9
    np.savez_compressed(os.path.join(out, f"{tag}_replays.npz"), us=r["us"], block=r["block"], host_s=rel(r["host_ns"]),
                        gap_us=r["gap_us"], call=r["call"], b_cond=r["b_cond"], b_round=r["b_round"], b_t0_s=rel(r["b_t0_ns"]),
                        b_t1_s=rel(r["b_t1_ns"]), start_s=rel([r["t_start_ns"]])[0])
    meta.update(conds=[c.describe() for c in conds], warm=r["warm"], t_ref_ns=t_ref, wall_start=wall_start,
                wall_end=wall_end, entries=int(len(r["us"])), blocks=int(len(r["b_cond"])), env=sc.environment(),
                clock_state_end=clock_state(bdf), socket_c_end=sc.socket_temp(bdf), skip_s=SKIP_S * spec.get("scale", 1.0))
    if extra:
        meta.update(extra)
    rows = block_rows(meta, np.load(os.path.join(out, f"{tag}_replays.npz")), sc.load_pm(os.path.join(out, tag + "_pm.npz")))
    meta["quick"] = {c.name: float(np.mean([x["us"] for x in rows if x["cond"] == c.name and x["round"] >= 0]))
                     for c in conds}
    sc.save_json(os.path.join(out, tag + ".json"), meta)
    return meta


# ---------------------------------------------------------------------------------------
# processes
# ---------------------------------------------------------------------------------------
def _gzip_tree(d):
    for f in glob.glob(os.path.join(d, "**", "*"), recursive=True):
        if os.path.isfile(f) and not f.endswith(".gz"):
            with open(f, "rb") as a, gzip.open(f + ".gz", "wb") as z:
                shutil.copyfileobj(a, z)
            os.remove(f)


def run_specs(script, specs, out, describe=None):
    """One process per spec (python script --worker <spec>), skipping specs whose <tag>.json exists;
    under rocprofv3 when the spec has "rocprof" (its arguments). Output to logs/<tag>.log; rocprofv3
    output to traces/<tag>/, gzipped. Stops if less than MIN_FREE_GB is free."""
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    bdf = sc.visible_bdf()
    for i, spec in enumerate(specs):
        tag = spec["tag"]
        if os.path.exists(os.path.join(out, tag + ".json")):
            print(f"[{i + 1}/{len(specs)}] {tag}: done, skipped", flush=True)
            continue
        if free_gb() < MIN_FREE_GB:
            raise SystemExit(f"only {free_gb():.0f} GB free, less than {MIN_FREE_GB:g}: stopped before {tag}")
        sc.clean(out, tag)
        tdir = os.path.join(out, "traces", tag)
        shutil.rmtree(tdir, ignore_errors=True)
        spec = dict(spec, out=out, bdf=bdf, _wall_proc=time.time())
        cmd = [sys.executable, os.path.abspath(script), "--worker", json.dumps(spec)]
        env = dict(os.environ)
        if spec.get("rocprof") is not None:
            env = {k: v for k, v in env.items() if not k.startswith("ROCPROFILER_REGISTER")}
            env["BLOG_TRACE"] = "1"
            cmd = ["rocprofv3", *spec["rocprof"], "-d", tdir, "-o", tag, "--"] + cmd
        t0 = time.time()
        log = os.path.join(out, "logs", tag + ".log")
        with open(log, "w") as f:
            f.write(" ".join(cmd) + "\n")
            f.flush()
            p = subprocess.run(cmd, cwd=sc.HERE, stdout=f, stderr=subprocess.STDOUT, env=env)
        if os.path.isdir(tdir):
            _gzip_tree(tdir)
        if p.returncode or not os.path.exists(os.path.join(out, tag + ".json")):
            subprocess.run(["pkill", "-INT", "-f", os.path.join(os.path.abspath(out), tag + "_pmraw.npz")])
            print(open(log).read()[-4000:])
            raise SystemExit(f"{tag} failed (exit {p.returncode}); log {log}")
        m = json.load(open(os.path.join(out, tag + ".json")))
        txt = describe(m) if describe else default_describe(m)
        print(f"[{i + 1}/{len(specs)}] {tag}: {txt} ({time.time() - t0:.0f} s)", flush=True)


def default_describe(m):
    w = m.get("warm", {})
    q = ", ".join(f"{k} {v:.3f}" for k, v in m.get("quick", {}).items())
    return (f"warm-up {'settled' if w.get('settled') else 'NOT settled'} after {w.get('seconds') or 0:.0f} s "
            f"(PPT {w.get('ppt') or 0:.2f}); us: {q}")


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def runs(out):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out, "*.json")))
            if not os.path.basename(p).startswith("summary") and "conds" in json.load(open(p))]


def load(out, tag):
    m = json.load(open(os.path.join(out, tag + ".json")))
    return m, np.load(os.path.join(out, f"{tag}_replays.npz")), sc.load_pm(os.path.join(out, tag + "_pm.npz"))


def _raw(p, name, s):
    if "raw_" + name in p:
        return float(np.mean(p["raw_" + name][s])) / 1024.0
    if "const_" + name in p:
        return float(np.asarray(p["const_" + name]).mean()) / 1024.0
    return float("nan")


def pm_window(p, a, b):
    """stop_common.pm_between plus FCLK and UCLK (MHz), AID power, the PPT clock limit and busy."""
    d = sc.pm_between(p, a, b)
    s = (p["t_s"] >= a) & (p["t_s"] <= b)
    if s.any():
        with np.errstate(all="ignore"):
            d.update(fclk_mhz=_raw(p, "FclkFrequency", s), uclk_mhz=_raw(p, "UclkFrequency", s),
                     aid_w=float(p["aid_w"][s].mean()), busy_min=float(p["busy_min"][s].mean()),
                     ppt_limit_mhz=float(np.nanmedian(p["ppt0_limit_mhz"][s])), windows=int(s.sum()))
    return d


def block_rows(m, z, p, skip_s=None):
    """One row per block: condition, round (-1: warm-up), us per dispatch over the replays that ended
    after its first skip_s, the replay SD, the eager gap, and the sampler's means over the same window."""
    skip = m.get("skip_s", SKIP_S) if skip_s is None else skip_s
    rows = []
    for b in range(len(z["b_cond"])):
        c = m["conds"][int(z["b_cond"][b])]
        a, e = float(z["b_t0_s"][b]) + skip, float(z["b_t1_s"][b])
        s = (z["block"] == b) & (z["host_s"] >= a)
        if "call" in z:
            s &= z["call"] != -2   # a probe replay (Cond.probe) has its own dispatch count
        u = z["us"][s]
        row = dict(block=b, cond=c["name"], round=int(z["b_round"][b]), t0_s=a, t1_s=e, entries=int(len(u)),
                   us=float(u.sum() / (len(u) * c["n"])) if len(u) else float("nan"),
                   span_sd_pct=float(100 * u.std() / u.mean()) if len(u) > 1 else float("nan"),
                   gap_us=float(np.nanmedian(z["gap_us"][s])) if len(u) and np.isfinite(z["gap_us"][s]).any() else None)
        row.update(pm_window(p, a, e))
        rows.append(row)
    return rows


FIELDS = [("clk_mhz", "clock MHz", ".0f"), ("clk_slowest_mhz", "slowest XCD MHz", ".0f"), ("fclk_mhz", "FCLK MHz", ".0f"),
          ("uclk_mhz", "UCLK MHz", ".0f"), ("socket_w", "socket W", ".0f"), ("xcd_w", "XCD W", ".0f"), ("hbm_w", "HBM W", ".0f"),
          ("ppt", "PPT", ".2f"), ("socket_c", "socket C", ".1f"), ("dram_gbps", "HBM GB/s", ".0f")]


def _tci(x):
    from scipy import stats
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def paired(rows, baseline, names=None, value="us"):
    """Per condition: means over the measured rounds of the time (row[value]) and FIELDS, cycles per
    dispatch at the mean and the slowest XCD's clock, and the paired difference against baseline with its
    95% interval (time and cycles)."""
    meas = [r for r in rows if r["round"] >= 0 and r.get(value) is not None and np.isfinite(r[value])]
    names = names or list(dict.fromkeys(r["cond"] for r in meas))
    by = collections.defaultdict(dict)
    for r in meas:
        by[r["cond"]][r["round"]] = r
    res = {}
    for c in names:
        rs = list(by[c].values())
        if not rs:
            continue
        d = dict(cond=c, rounds=len(rs), us=float(np.mean([r[value] for r in rs])))
        for f, _, _ in FIELDS:
            v = [r.get(f) for r in rs if r.get(f) is not None and np.isfinite(r.get(f))]
            d[f] = float(np.mean(v)) if v else float("nan")
        d["cycles"] = d["us"] * d["clk_mhz"]
        d["cycles_slowest"] = d["us"] * d["clk_slowest_mhz"]
        common = sorted(set(by[c]) & set(by[baseline]))
        for key, fn in (("us", lambda r: r[value]), ("cycles", lambda r: r[value] * r.get("clk_mhz", float("nan"))),
                        ("cycles_slowest", lambda r: r[value] * r.get("clk_slowest_mhz", float("nan")))):
            diffs = [100 * (fn(by[c][k]) / fn(by[baseline][k]) - 1) for k in common]
            d[f"{key}_vs_base_pct"], d[f"{key}_vs_base_ci"] = _tci(diffs) if c != baseline else (0.0, 0.0)
        res[c] = d
    return res


def table(res, baseline, label="condition", extra_cols=()):
    hdr = [label, "rounds", "us per dispatch", f"vs {baseline} % (95%)", "cycles vs base % (95%)"]
    hdr += [h for _, h, _ in FIELDS] + [h for h, _ in extra_cols]
    rows = []
    for c, d in res.items():
        rows.append([c, d["rounds"], sc.fmt(d["us"], ".3f"),
                     f"{d['us_vs_base_pct']:+.2f} ({d['us_vs_base_ci']:.2f})" if c != baseline else "baseline",
                     f"{d['cycles_vs_base_pct']:+.2f} ({d['cycles_vs_base_ci']:.2f})" if c != baseline else "baseline"]
                    + [sc.fmt(d.get(f), s) for f, _, s in FIELDS] + [fn(d) for _, fn in extra_cols])
    return sc.md_table(hdr, rows)


def plot(res, baseline, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(res)
    y = np.arange(len(names))
    fig, axs = plt.subplots(1, 4, figsize=(20, 0.45 * len(names) + 2.2), sharey=True)
    v = [res[c]["us_vs_base_pct"] for c in names]
    e = [res[c]["us_vs_base_ci"] for c in names]
    vc = [res[c]["cycles_vs_base_pct"] for c in names]
    axs[0].barh(y - 0.2, v, 0.4, xerr=e, color="C0", label="time")
    axs[0].barh(y + 0.2, vc, 0.4, xerr=[res[c]["cycles_vs_base_ci"] for c in names], color="C1",
                label="cycles (time x mean clock)")
    axs[0].axvline(0, color="k", lw=0.8)
    axs[0].set(xlabel=f"vs {baseline} (%)", title="time per dispatch")
    axs[0].legend(fontsize=8)
    axs[1].plot([res[c]["clk_mhz"] for c in names], y, "o", label="mean XCD")
    axs[1].plot([res[c]["clk_slowest_mhz"] for c in names], y, "s", label="slowest XCD")
    axs[1].plot([res[c]["fclk_mhz"] for c in names], y, "^", label="FCLK")
    axs[1].set(xlabel="MHz", title="clocks")
    axs[1].legend(fontsize=8)
    for f, lab in (("socket_w", "socket"), ("xcd_w", "XCD"), ("hbm_w", "HBM")):
        axs[2].plot([res[c][f] for c in names], y, "o", label=lab)
    axs[2].set(xlabel="W", title="power")
    axs[2].legend(fontsize=8)
    axs[3].barh(y, [res[c]["ppt"] for c in names], color="C3")
    axs[3].set(xlabel="fraction of firmware ticks", title="at the power limit (PPT)", xlim=(0, 1))
    axs[0].set_yticks(y, names)
    axs[0].invert_yaxis()
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def full_compare(ms, baseline):
    """--full runs: per condition the per-process results (mean over measured blocks), and Welch's t against
    baseline (stop_recipe.compare)."""
    import stop_recipe as sr
    vals = collections.defaultdict(list)
    for m in ms:
        for c, u in m["quick"].items():
            vals[c].append(u)
    res = {}
    for c, v in vals.items():
        r = dict(cond=c, runs=len(v), us=float(np.mean(v)), sd_pct=float(100 * np.std(v, ddof=1) / np.mean(v)) if len(v) > 1 else None)
        if c != baseline and baseline in vals and len(v) >= 3 and len(vals[baseline]) >= 3:
            r.update(sr.compare(vals[baseline], v))
        res[c] = r
    return res


CAVEAT = ("Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a "
          "warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects "
          "well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).")


def summarize_groups(out, title, groups, intro=(), label="condition", extra=None):
    """summary.md and fig_<group>.png per group for every run in out; extra(group, ms, res) -> more lines."""
    ms_all = runs(out)
    L = [f"# {title}", ""] + list(intro) + ["", CAVEAT, ""]
    summ = {}
    for g, gspec in groups.items():
        ms = [m for m in ms_all if m.get("group") == g]
        if not ms:
            continue
        base = gspec["baseline"]
        quick = [m for m in ms if m.get("mode", "quick") == "quick"]
        full = [m for m in ms if m.get("mode") == "full"]
        L += [f"## {g}", ""]
        if gspec.get("label"):
            L += [gspec["label"], ""]
        for m in quick:
            rows = block_rows(*load(out, m["tag"]))
            names = [c for c in gspec["conds"] if any(r["cond"] == c for r in rows)]
            run_base = base if base in names else names[0]
            res = paired(rows, run_base, names)
            w = m["warm"]
            L += [f"Run `{m['tag']}` on {m['gpu']['bdf']} (amd-smi {m['gpu']['amd_smi_index']}): warm-up "
                  f"{'settled' if w['settled'] else 'NOT settled'} after {w['seconds'] or 0:.0f} s ({w['rounds']} rounds, "
                  f"PPT {w['ppt'] or 0:.2f}), then {m['rounds']} measured rounds of {m['block_s']:g} s blocks.", ""]
            L += table(res, run_base, label)
            L.append("")
            fig = os.path.join(out, f"fig_{g}.png" if len(quick) == 1 else f"fig_{g}_{m['tag']}.png")
            plot(res, run_base, fig, f"{title}: {g}")
            L += [f"![{g}]({os.path.basename(fig)})", ""]
            summ.setdefault(g, {})[m["tag"]] = res
            if extra:
                L += extra(g, m, res)
        if full:
            res = full_compare(full, base)
            L += ["--full runs (one process per condition and repeat):", ""]
            L += sc.md_table(["condition", "runs", "us", "SD between runs %", f"vs {base} % (95%)", "verdict"],
                             [[c, d["runs"], f"{d['us']:.3f}", sc.fmt(d.get("sd_pct"), ".3f"),
                               f"{d['diff_pct']:+.2f} ({d['ci95'][0]:+.2f} to {d['ci95'][1]:+.2f})" if "diff_pct" in d else "",
                               d.get("verdict", "")] for c, d in res.items()])
            L.append("")
            summ.setdefault(g, {})["full"] = res
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print(txt)
    return summ


# ---------------------------------------------------------------------------------------
# a generic experiment's command line
# ---------------------------------------------------------------------------------------
def specs_for(exp, groups, args):
    """Quick: one process per group (every condition). --full: one per condition and repeat."""
    specs = []
    sel = args.groups.split(",") if args.groups else list(groups)
    for g in sel:
        conds = groups[g]["conds"] if not args.conds else [c for c in groups[g]["conds"] if c in args.conds.split(",")]
        base = dict(exp=exp, group=g, block_s=args.block_s, scale=args.scale, seed=args.seed)
        if not args.full:
            specs.append(dict(base, tag=f"{g}{args.suffix}", conds=conds, mode="quick", rounds=args.rounds))
        else:
            block = [dict(base, tag=f"{g}_{c}_r{r}{args.suffix}", conds=[c], mode="full", rounds=args.rounds_full, rep=r,
                          seed=args.seed + r) for r in range(args.reps) for c in conds]
            random.Random(args.seed).shuffle(block)
            specs += block
    return specs


def arg_parser(exp):
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", help="comma separated (default: all)")
    ap.add_argument("--conds", help="comma separated subset of conditions")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--block-s", type=float, default=BLOCK_S)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies every duration (dry runs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full", action="store_true", help="one process per condition and repeat")
    ap.add_argument("--reps", type=int, default=REPS_FULL)
    ap.add_argument("--rounds-full", type=int, default=ROUNDS_FULL)
    ap.add_argument("--suffix", default="", help="appended to every tag")
    ap.add_argument("--out", default=os.path.join(ROOT, exp))
    ap.add_argument("--summary", action="store_true")
    return ap


def main(script, exp, groups, build, title, intro=(), label="condition", extra=None, add_args=None, spec_hook=None,
         after=None):
    """Worker: build(spec) -> (conds, extra metadata), then measure. Parent: the specs of the selected groups
    (spec_hook(spec, args) may change each one), run, summarise. after(args): runs after the summary."""
    spec = sc.worker_spec()
    if spec is not None:
        conds, meta = build(spec)
        tracer = Tracer() if spec.get("rocprof") is not None else None
        measure(spec, conds, extra=meta, tracer=tracer, trace_s=spec.get("trace_s"))
        return
    ap = arg_parser(exp)
    if add_args:
        add_args(ap)
    a = ap.parse_args()
    if not a.summary:
        specs = specs_for(exp, groups, a)
        if spec_hook:
            specs = [spec_hook(s, a) for s in specs]
        run_specs(script, specs, a.out)
    summarize_groups(a.out, title, groups, intro, label, extra)
    if after:
        after(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="checks for the chain scripts")
    ap.add_argument("--idle", help="comma separated PCI addresses: exit 1 if any looks busy")
    ap.add_argument("--free-gb", type=float, help="exit 1 if less than this is free on /")
    a = ap.parse_args()
    bad = [m for b in (a.idle.split(",") if a.idle else []) if (m := busy(b))]
    if a.free_gb is not None and free_gb() < a.free_gb:
        bad.append(f"only {free_gb():.0f} GB free on /")
    print("\n".join(bad) if bad else "ok")
    sys.exit(1 if bad else 0)
