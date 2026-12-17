"""Blog check: how accurately can a reader measure the clock a kernel ran at?

The post converts cycles to time at a kernel's clock, so a clock error goes straight into the answer. The
reference is the kernel's own clock: AITER's gfx950 a16w16 kernel (the post's GEMMs) with each workgroup
reading s_memtime (shader-clock cycles) and s_memrealtime (the constant 100 MHz clock) when it starts and
after its last stores complete, and its XCD (HW_REG_XCC_ID). A workgroup's clock is its cycles over its
ticks; these GEMMs run one workgroup per CU for the whole dispatch, so the workgroups of an XCD give that
XCD's clock over the kernel's own execution, and the last workgroup to finish gives the dispatch's cycles.

Methods compared with it over the same span (none opens /dev/kfd while the kernel runs):
  fw_acc        pm_metrics GfxclkFrequencyAcc: exact 1 ms averages per XCD (timing_common.pm_sampler; every
                clock in the post)
  fw_smoothed   pm_metrics GfxclkFrequency: the firmware's ~100 ms exponential average, the value amd-smi
                and gpu_metrics report
  gpu_metrics   /sys/bus/pci/devices/<bdf>/gpu_metrics current_gfxclk, read every 1 ms (timing_common.gm_sampler)
  amd_smi       `amd-smi metric --clock` every 5 s, only with --smi (blog_disrupt.py decides whether it may run)

Conditions (one after another, each WARM_S then MEASURE_S, graph replay back to back):
  pb_randn, pb_zeros       the power-bound GEMM (4096 x 4096 x 8192), random normal or zero inputs
  lp_randn                 the GEMM below the power limit (2048 x 2048 x 8192)
  lp_cap1670, lp_cap1400   the same with the clock capped through sysfs (OD_SCLK max); 1,400 is where the
                           2026-12 cap runs found it held (1,334 MHz): the check that s_memtime counts the
                           shader clock
  pb_gaps                  bursts of 4 GEMMs, each after a 1 ms spin on one workgroup (a mostly idle GPU)
  pb_neighbour             each GEMM followed by 64 MiB reads, about half the time
Each also as <name>_bf16 on gemm_pb_bf16 or gemm_lp_bf16 (BF16 A, B and C; only when named in --only).
Before them, `overhead`: the stamped kernel against the original, alternating 2 s blocks, events per replay.

    HIP_VISIBLE_DEVICES=2 python3 blog_clock_accuracy.py --bdf 0000:65:00.0     # ~15 min -> results/blog/checks/clock/
    python3 blog_clock_accuracy.py --summary
"""

import argparse
import collections
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np

import blog_common as bc
import stop_common as sc
from timing_common import gm_sampler as gm
from timing_common import pm_sampler as pm

OUT = os.path.join(bc.ROOT, "checks", "clock")
GEN_NAME = "gemm_a16w16_clock.py"
WARM_S = 30.0
FIRST_WARM_S = 60.0
MEASURE_S = 60.0
BATCH_MS = 50.0
SMI_PERIOD_S = 5.0
CONDS = {
    "pb_randn": dict(kernel="gemm_pb", fill="randn"),
    "pb_zeros": dict(kernel="gemm_pb", fill="zeros"),
    "lp_randn": dict(kernel="gemm_lp", fill="randn"),
    "lp_cap1670": dict(kernel="gemm_lp", fill="randn", cap=1670),
    "lp_cap1400": dict(kernel="gemm_lp", fill="randn", cap=1400),
    "pb_gaps": dict(kernel="gemm_pb", fill="randn", spin_us=1000.0, burst=4),
    "pb_neighbour": dict(kernel="gemm_pb", fill="randn", read_share=0.5),
}
CONDS.update({f"{n}_bf16": dict(c, kernel=c["kernel"] + "_bf16") for n, c in list(CONDS.items())})
NW = 6  # stamp words per workgroup: memtime start, realtime start, memtime end, realtime end, xcc, unused

STAMP_HELPERS = '''
@gluon.jit
def _clk_start_memtime():
    return gl.inline_asm_elementwise("s_memtime $0\\ns_waitcnt lgkmcnt(0)", "=s", [], dtype=gl.int64,
                                     is_pure=False, pack=1)


@gluon.jit
def _clk_end_memtime():
    return gl.inline_asm_elementwise("s_waitcnt vmcnt(0)\\ns_memtime $0\\ns_waitcnt lgkmcnt(0)", "=s", [],
                                     dtype=gl.int64, is_pure=False, pack=1)


@gluon.jit
def _clk_realtime():
    return gl.inline_asm_elementwise("s_memrealtime $0\\ns_waitcnt lgkmcnt(0)", "=s", [], dtype=gl.int64,
                                     is_pure=False, pack=1)


@gluon.jit
def _clk_xcc():
    return gl.inline_asm_elementwise("s_getreg_b32 $0, hwreg(HW_REG_XCC_ID, 0, 4)", "=s", [], dtype=gl.int32,
                                     is_pure=False, pack=1)


'''


# ---------------------------------------------------------------------------------------
# the stamped kernel
# ---------------------------------------------------------------------------------------
def stamped_module():
    """AITER's kernel with st_ptr after EVEN_K; workgroup pid writes NW int64 words at st_ptr[NW pid]."""
    from timing_common import hinted, kernels
    kernels._load_aiter_gemm()
    src = open(kernels.AITER_GEMM).read()
    head = "@gluon.jit\ndef _gemm_a16w16_compute_bound_kernel("
    i = src.index(head)
    sig_end = "    EVEN_K: gl.constexpr,\n):"
    j = src.index(sig_end, i)
    src = src[:j] + "    EVEN_K: gl.constexpr,\n    st_ptr,\n):" + src[j + len(sig_end):]
    k = src.index("    pid_m, pid_n = _get_pids(", j)
    src = src[:k] + "    c0 = _clk_start_memtime()\n    r0 = _clk_realtime()\n" + src[k:]
    e = src.index("\n\n\nMFMA_SCHEDULE_HINT", k)
    src = (src[:e] + "\n    c1 = _clk_end_memtime()\n    r1 = _clk_realtime()\n    xcc = _clk_xcc()\n"
           f"    pid = gl.program_id(0)\n    gl.store(st_ptr + {NW} * pid, c0)\n    gl.store(st_ptr + {NW} * pid + 1, r0)\n"
           f"    gl.store(st_ptr + {NW} * pid + 2, c1)\n    gl.store(st_ptr + {NW} * pid + 3, r1)\n"
           f"    gl.store(st_ptr + {NW} * pid + 4, xcc.to(gl.int64))" + src[e:])
    src = src[:i] + STAMP_HELPERS.lstrip("\n") + src[i:]
    os.makedirs(hinted.GEN, exist_ok=True)
    path = os.path.join(hinted.GEN, GEN_NAME)
    if not os.path.exists(path) or open(path).read() != src:
        with open(path, "w") as f:
            f.write(src)
    spec = importlib.util.spec_from_file_location("gemm_a16w16_clock", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_ring(kernel, fill, mod):
    """(stamped launchers, plain launchers, stamps [period, grid, NW], tensors, info)."""
    import torch
    import triton
    from timing_common import kernels, rotation
    spec = sc.KERNELS[kernel]
    M, N, K = spec["M"], spec["N"], spec["K"]
    bm, bn = spec["tile"]
    dt = getattr(torch, spec.get("dtype", "float16"))
    shapes = dict(A=(M, K), B=(N, K), C=(M, N))
    counts = {k: rotation.copies(math.prod(s) * 2) for k, s in shapes.items()}
    period = max(counts.values())
    t = {}
    for name, s in shapes.items():
        t[name] = []
        for c in range(counts[name]):
            torch.manual_seed(1009 * list(shapes).index(name) + c)
            t[name].append(rotation.fill(name, s, dt, fill) if name != "C"
                           else torch.empty(s, device="cuda", dtype=dt))
    grid = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    stamps = torch.zeros((period, grid, NW), device="cuda", dtype=torch.int64)
    kern = mod._gemm_a16w16_compute_bound_kernel
    kw = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=mod.BLOCK_K, GRID_MN=grid, NUM_XCDS=mod.NUM_XCDS,
              GROUP_SIZE_M=mod.GROUP_SIZE_M, ADD_BIAS=False, EVEN_M=M % bm == 0, EVEN_N=N % bn == 0,
              EVEN_K=K % (2 * mod.BLOCK_K) == 0, num_warps=mod.NUM_WARPS, schedule_hint=mod.schedule_hint())
    stamped, plain = [], []
    for j in range(period):
        x, w, y = t["A"][j % counts["A"]], t["B"][j % counts["B"]], t["C"][j % counts["C"]]
        b = w.T
        args = (x, b, y, None, M, N, K, x.stride(0), x.stride(1), b.stride(0), b.stride(1), y.stride(0), y.stride(1))
        stamped.append(lambda args=args, st=stamps[j]: kern[(grid, 1)](*args, st_ptr=st, **kw))
        launch, check, _ = kernels.make_skinny(K, M=M, N=N, tile=(bm, bn), x=x, w=w, y=y)
        if j == 0 and fill == "randn":
            check()
        plain.append(launch)
    y0 = t["C"][0]
    y0.zero_()
    stamped[0]()
    torch.cuda.synchronize()
    ref = t["A"][0].float() @ t["B"][0].float().T
    err = (y0.float() - ref).abs().max().item()
    assert err <= 0.02 * ref.abs().max().item() + 0.5, err
    st = stamps[0].cpu().numpy()
    assert (st[:, 2] > st[:, 0]).all() and (st[:, 3] > st[:, 1]).all(), "stamps not written"
    xcc = st[:, 4]
    assert set(np.unique(xcc)) <= set(range(8)) and len(np.unique(xcc)) == 8, f"XCC ids {np.unique(xcc)}"
    sc.flush_read()
    info = dict(kernel=kernel, fill=fill, label=spec["label"], dtype=str(dt), copies=counts, period=period, grid=grid,
                xcc_counts=np.bincount(xcc, minlength=8).tolist())
    return stamped, plain, stamps, t, info


def capture(seq):
    import torch
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    for f in seq:
        f()
    torch.cuda.synchronize()
    with torch.cuda.stream(s), torch.cuda.graph(g):
        for f in seq:
            f()
    torch.cuda.synchronize()
    return g


def sequence(cond, stamped):
    """One replay's launches, and which of them are the stamped GEMMs."""
    if "spin_us" in cond:
        from blog_neighbours import spin_launch
        spin = spin_launch(cond["spin_us"])
        seq = []
        for j, f in enumerate(stamped):
            if j % cond["burst"] == 0:
                seq.append(spin)
            seq.append(f)
        return seq
    if "read_share" in cond:
        from timing_common import kernels
        read, _, _ = kernels.make_read(64 * 2 ** 20)
        n = max(1, round(cond["read_share"] / (1 - cond["read_share"]) * 187.0 / 12.0))
        seq = []
        for f in stamped:
            seq.append(f)
            seq += [read] * n
        return seq
    return list(stamped)


# ---------------------------------------------------------------------------------------
# clocks
# ---------------------------------------------------------------------------------------
def _write(path, text):
    with open(path, "w") as f:
        f.write(text)


class CapNotSet(Exception):
    pass


def set_cap(bdf, mhz):
    """Cap the clock through sysfs. Where /sys is read-only (a container), the cap has to be set outside first
    (`amd-smi set -g <gpu> -L sclk max <mhz>` as root on the host): then only check that it is in place."""
    d = f"/sys/bus/pci/devices/{bdf}"
    try:
        _write(f"{d}/power_dpm_force_performance_level", "manual")
        _write(f"{d}/pp_od_clk_voltage", f"s 1 {mhz}")
        _write(f"{d}/pp_od_clk_voltage", "c")
    except OSError:
        pass
    st = bc.clock_state(bdf)
    if st["od_sclk_max_mhz"] != mhz:
        raise CapNotSet(f"OD_SCLK max is {st['od_sclk_max_mhz']} MHz, not {mhz}: set the cap outside first")
    return st


def restore(bdf):
    d = f"/sys/bus/pci/devices/{bdf}"
    try:
        _write(f"{d}/pp_od_clk_voltage", "r")
        _write(f"{d}/pp_od_clk_voltage", "c")
        _write(f"{d}/power_dpm_force_performance_level", "auto")
    except OSError:
        pass
    return bc.clock_state(bdf)


class SmiPoller:
    def __init__(self, idx):
        self.idx, self.readings, self._stop = idx, [], threading.Event()

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            a = time.monotonic_ns()
            p = subprocess.run(["amd-smi", "metric", "-g", str(self.idx), "--clock", "--json"], capture_output=True,
                               text=True)
            b = time.monotonic_ns()
            try:
                d = json.loads(p.stdout)
                d = d["gpu_data"][0] if isinstance(d, dict) and "gpu_data" in d else d[0]
                clk = [d["clock"][f"gfx_{i}"]["clk"]["value"] for i in range(8)]
                self.readings.append(dict(t0_ns=a, t1_ns=b, gfx_mhz=clk))
            except Exception as e:  # keep polling; record what came back
                self.readings.append(dict(t0_ns=a, t1_ns=b, error=f"{e}: {p.stdout[:200]}"))
            self._stop.wait(SMI_PERIOD_S)

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        return False


def reduce_sample(st):
    """One replay's stamps [period, grid, NW] -> per-dispatch arrays."""
    st = st.astype(np.int64)
    dc = (st[:, :, 2] - st[:, :, 0]).astype(np.float64)
    dr = (st[:, :, 3] - st[:, :, 1]).astype(np.float64)
    xcc = st[:, :, 4]
    span_us = (st[:, :, 3].max(axis=1) - st[:, :, 1].min(axis=1)) * 0.01
    last = st[:, :, 3].argmax(axis=1)
    rows = np.arange(len(st))
    crit_cycles = dc[rows, last]
    crit_xcd = xcc[rows, last]
    cyc_x = np.zeros((len(st), 8))
    tck_x = np.zeros((len(st), 8))
    for x in range(8):
        m = xcc == x
        cyc_x[:, x] = (dc * m).sum(axis=1)
        tck_x[:, x] = (dr * m).sum(axis=1)
    return dict(span_us=span_us, crit_cycles=crit_cycles, crit_xcd=crit_xcd, cyc_x=cyc_x, tck_x=tck_x,
                r_start=st[:, :, 1].min(axis=1), r_end=st[:, :, 3].max(axis=1))


def run_cond(name, cond, bdf, mod, warm_s, smi):
    import torch
    stamped, plain, stamps, tensors, info = build_ring(cond["kernel"], cond["fill"], mod)
    seq = sequence(cond, stamped)
    g = capture(seq)
    t0 = time.monotonic()
    g.replay()
    torch.cuda.synchronize()
    replay_ms = (time.monotonic() - t0) * 1e3
    batch = max(1, math.ceil(BATCH_MS / max(replay_ms, 0.1)))
    cap_state = set_cap(bdf, cond["cap"]) if "cap" in cond else None
    try:
        end = time.monotonic() + warm_s
        while time.monotonic() < end:
            for _ in range(batch):
                g.replay()
            torch.cuda.synchronize()
        pin = [torch.empty(stamps.shape, dtype=stamps.dtype, pin_memory=True) for _ in range(3)]
        pm_raw = os.path.join(OUT, f"{name}_pmraw.npz")
        gm_raw = os.path.join(OUT, f"{name}_gmraw.npz")
        samples = []
        smi_ctx = SmiPoller(bc.amd_smi_index(bdf)) if smi else None
        with pm.PmSampler(bdf, pm_raw), gm.GmSampler(bdf, gm_raw):
            if smi_ctx:
                smi_ctx.__enter__()
            t_start = time.monotonic_ns()
            pending = collections.deque()
            k = 0
            end = time.monotonic() + MEASURE_S
            while time.monotonic() < end:
                for _ in range(batch):
                    g.replay()
                buf = pin[k % 3]
                buf.copy_(stamps, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
                pending.append((ev, k % 3))
                k += 1
                if len(pending) >= 2:
                    ev0, i0 = pending.popleft()
                    ev0.synchronize()
                    samples.append((time.monotonic_ns(), reduce_sample(pin[i0].numpy())))
            for ev0, i0 in pending:
                ev0.synchronize()
                samples.append((time.monotonic_ns(), reduce_sample(pin[i0].numpy())))
            t_stop = time.monotonic_ns()
            if smi_ctx:
                smi_ctx.__exit__(None, None, None)
    finally:
        end_state = restore(bdf) if cap_state else None
    w = pm.windows(pm.load(pm_raw))
    gmd = gm.load(gm_raw)
    host = np.array([h for h, _ in samples], dtype=np.float64)
    keys = samples[0][1].keys()
    stk = {key: np.stack([s[key] for _, s in samples]) for key in keys}
    np.savez_compressed(os.path.join(OUT, f"{name}_data.npz"), host_ns=host, t_start=t_start, t_stop=t_stop,
                        fw_host_ns=w["host_ns"], fw_clk=w["clk_mhz"], fw_smooth=w["gfxclk_smoothed_mhz"],
                        fw_ticks=w["ticks"], fw_socket_w=w["socket_w"], fw_busy=w["busy_pct"],
                        gm_host_ns=gmd["host_ns"], gm_clk=gmd["gfxclk_mhz"], gm_fw_ts=gmd["fw_ts_s"],
                        gm_counter=gmd["counter"], **{f"st_{k}": v for k, v in stk.items()})
    os.remove(pm_raw)
    os.remove(gm_raw)
    meta = dict(name=name, cond=cond, info=info, replay_ms=replay_ms, batch=batch, samples=len(samples),
                launches_per_replay=len(seq), gm_reads=gmd["reads"], gm_tables=len(gmd["host_ns"]),
                gm_version=list(gmd["version"]) if gmd["version"] else None, cap_state=cap_state,
                cap_end_state=end_state, smi_readings=smi_ctx.readings if smi_ctx else None)
    del g, stamped, plain, tensors, stamps
    torch.cuda.empty_cache()
    return meta


def overhead(mod, kernels=("gemm_pb", "gemm_lp"), blocks=10, block_s=2.0):
    """Stamped against the original kernel on the same tensors: events per replay, alternating blocks."""
    import torch
    res = {}
    for kernel in kernels:
        stamped, plain, stamps, tensors, info = build_ring(kernel, "randn", mod)
        gs, gp = capture(stamped), capture(plain)
        per = {"stamped": [], "plain": []}
        end = time.monotonic() + 20
        while time.monotonic() < end:
            gs.replay()
            gp.replay()
        torch.cuda.synchronize()
        for b in range(blocks):
            for name, g in (("stamped", gs), ("plain", gp)) if b % 2 == 0 else (("plain", gp), ("stamped", gs)):
                us = []
                end = time.monotonic() + block_s
                while time.monotonic() < end:
                    a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    g.replay()
                    z.record()
                    z.synchronize()
                    us.append(a.elapsed_time(z) * 1e3 / len(stamped))
                per[name].append(float(np.mean(us[5:])))
        s, p = np.array(per["stamped"]), np.array(per["plain"])
        d = 100 * (s / p - 1)
        res[kernel] = dict(stamped_us=float(s.mean()), plain_us=float(p.mean()), pct=float(d.mean()),
                           pct_ci=float(1.96 * d.std(ddof=1) / math.sqrt(len(d))), blocks=blocks)
        print(f"overhead {kernel}: stamped {s.mean():.3f} us, plain {p.mean():.3f} us, {d.mean():+.3f}%", flush=True)
        del gs, gp, stamped, plain, tensors, stamps
        torch.cuda.empty_cache()
    return res


def run(bdf, smi, only):
    os.makedirs(OUT, exist_ok=True)
    if os.listdir("/sys/class/kfd/kfd/proc"):
        sys.exit(f"node not idle: {os.listdir('/sys/class/kfd/kfd/proc')}")
    why = bc.busy(bdf)
    if why:
        sys.exit(why)
    import torch
    assert pm.bdf_of_current_device() == bdf, (pm.bdf_of_current_device(), bdf)
    mod = stamped_module()
    path = os.path.join(OUT, "accuracy.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res.update(bdf=bdf, identity=bc.gpu_identity(bdf), amdgpu=open("/sys/module/amdgpu/version").read().strip(),
               git=bc.git_state(), smi=smi)
    res.setdefault("conds", {})
    try:
        if "overhead" in only and "overhead" not in res:
            res["overhead"] = overhead(mod, tuple(dict.fromkeys(CONDS[n]["kernel"] for n in only if n in CONDS))
                                       or ("gemm_pb", "gemm_lp"))
            sc.save_json(path, res)
        first = True
        for name, cond in CONDS.items():
            if name not in only or name in res["conds"]:
                continue
            print(f"{name}: {cond}", flush=True)
            if "cap" in cond and bc.clock_state(bdf)["od_sclk_max_mhz"] != cond["cap"]:
                print(f"  skipped: {CapNotSet.__name__}, OD_SCLK max is {bc.clock_state(bdf)['od_sclk_max_mhz']} MHz",
                      flush=True)
                continue
            res["conds"][name] = run_cond(name, cond, bdf, mod, FIRST_WARM_S if first else WARM_S, smi)
            first = False
            sc.save_json(path, res)
            print(f"  {analyse_one(name)['line']}", flush=True)
    finally:
        restore(bdf)
    summary()


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def _fw_mean(host, clk, a, b):
    m = (host >= a) & (host <= b)
    return clk[m].mean(axis=0) if m.any() else np.full(8, np.nan)


def analyse_one(name):
    z = np.load(os.path.join(OUT, f"{name}_data.npz"))
    meta = json.load(open(os.path.join(OUT, "accuracy.json")))["conds"][name]
    cyc_x, tck_x = z["st_cyc_x"], z["st_tck_x"]               # [samples, period, 8]
    ref_x = cyc_x.sum(axis=(0, 1)) / tck_x.sum(axis=(0, 1)) * 100.0
    ref_mean, ref_slow = float(ref_x.mean()), float(ref_x.min())
    a, b = float(z["t_start"]), float(z["t_stop"])
    fw_x = _fw_mean(z["fw_host_ns"], z["fw_clk"], a, b)
    fs_x = _fw_mean(z["fw_host_ns"], z["fw_smooth"], a, b)
    gm_x = _fw_mean(z["gm_host_ns"], z["gm_clk"], a, b)
    out = dict(name=name, ref_x=ref_x.tolist(), ref_mean=ref_mean, ref_slowest=ref_slow,
               ref_slowest_xcd=int(ref_x.argmin()))
    for key, x in (("fw_acc", fw_x), ("fw_smoothed", fs_x), ("gpu_metrics", gm_x)):
        out[key] = dict(x=x.tolist(), mean=float(np.nanmean(x)), slowest=float(np.nanmin(x)),
                        mean_pct=100 * (float(np.nanmean(x)) / ref_mean - 1),
                        slowest_pct=100 * (float(np.nanmin(x)) / ref_slow - 1),
                        per_xcd_pct=(100 * (x / ref_x - 1)).tolist())
    # sample by sample: each stamped replay against the fw_acc windows inside it
    host = z["host_ns"]
    span_ns = (z["st_r_end"][:, -1] - z["st_r_start"][:, 0]) * 10.0
    ref_s = (cyc_x.sum(axis=1) / tck_x.sum(axis=1) * 100.0)  # [samples, 8]
    fw_s = np.array([_fw_mean(z["fw_host_ns"], z["fw_clk"], h - s, h) for h, s in zip(host, span_ns)])
    ok = ~np.isnan(fw_s).any(axis=1)
    d = 100 * (fw_s[ok] / ref_s[ok] - 1)
    out["fw_acc_by_sample"] = dict(n=int(ok.sum()), bias_pct=float(d.mean()), sd_pct=float(d.std()),
                                   p95_abs_pct=float(np.percentile(np.abs(d), 95)))
    # single readings and means of N readings 1 s apart (gpu_metrics, and fw_smoothed as amd-smi's value)
    for key, hk, ck in (("gpu_metrics", "gm_host_ns", "gm_clk"), ("fw_smoothed", "fw_host_ns", "fw_smooth")):
        hh, cc = z[hk], z[ck]
        m = (hh >= a) & (hh <= b)
        hh, cc = hh[m], cc[m]
        if len(hh) == 0:
            continue
        ticks = np.arange(a, b, 1e9)
        idx = np.clip(np.searchsorted(hh, ticks), 0, len(hh) - 1)
        rd = cc[idx]
        res_n = {}
        for nn in (1, 5, 10, 30):
            if len(rd) < nn:
                continue
            means = np.array([rd[i:i + nn].mean(axis=0) for i in range(0, len(rd) - nn + 1)])
            em = 100 * (means.mean(axis=1) / ref_mean - 1)
            es = 100 * (means.min(axis=1) / ref_slow - 1)
            res_n[nn] = dict(mean_bias=float(em.mean()), mean_p95_abs=float(np.percentile(np.abs(em), 95)),
                             slowest_bias=float(es.mean()), slowest_p95_abs=float(np.percentile(np.abs(es), 95)))
        out[key]["readings_1s"] = res_n
    # cycles: dispatch time x clock, against the cycles of the workgroup that finished last
    span_us = z["st_span_us"].ravel()
    crit = z["st_crit_cycles"].ravel()
    out["cycles"] = dict(
        stamp_crit_cycles=float(crit.mean()), span_us=float(span_us.mean()),
        span_x_ref_mean_pct=100 * (float((span_us * ref_mean).mean()) / float(crit.mean()) - 1),
        span_x_ref_slowest_pct=100 * (float((span_us * ref_slow).mean()) / float(crit.mean()) - 1),
        span_x_fw_mean_pct=100 * (float((span_us * out["fw_acc"]["mean"]).mean()) / float(crit.mean()) - 1),
        span_x_fw_slowest_pct=100 * (float((span_us * out["fw_acc"]["slowest"]).mean()) / float(crit.mean()) - 1),
        crit_xcd_counts=np.bincount(z["st_crit_xcd"].ravel().astype(int), minlength=8).tolist())
    smi = meta.get("smi_readings")
    if smi:
        good = [r for r in smi if "gfx_mhz" in r]
        if good:
            v = np.array([r["gfx_mhz"] for r in good], dtype=float)
            out["amd_smi"] = dict(n=len(good), mean=float(v.mean()), slowest=float(v.mean(axis=0).min()),
                                  mean_pct=100 * (float(v.mean()) / ref_mean - 1),
                                  slowest_pct=100 * (float(v.mean(axis=0).min()) / ref_slow - 1),
                                  single_sd_pct=float(100 * v.mean(axis=1).std() / ref_mean))
    out["line"] = (f"stamps {ref_mean:.0f} / {ref_slow:.0f} MHz (mean / slowest XCD); fw_acc {out['fw_acc']['mean_pct']:+.2f}% / "
                   f"{out['fw_acc']['slowest_pct']:+.2f}%; gpu_metrics {out['gpu_metrics']['mean_pct']:+.2f}% / "
                   f"{out['gpu_metrics']['slowest_pct']:+.2f}%; time x clock vs last workgroup's cycles: fw mean "
                   f"{out['cycles']['span_x_fw_mean_pct']:+.2f}%, fw slowest {out['cycles']['span_x_fw_slowest_pct']:+.2f}%")
    return out


def summary():
    path = os.path.join(OUT, "accuracy.json")
    res = json.load(open(path))
    an = {n: analyse_one(n) for n in res["conds"]}
    res["analysis"] = an
    sc.save_json(path, res)
    f2 = lambda v: "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.2f}"
    L = ["# How accurately can the clock be measured? (MI355X)", "",
         f"GPU {res['bdf']}, amdgpu {res['amdgpu']}. Reference: the kernel's own clock, from s_memtime / s_memrealtime "
         "read by every workgroup at its start and after its last stores, grouped by XCD (HW_REG_XCC_ID). Each "
         "method is compared with it over the same 60 s of back-to-back graph replays. 'mean' compares the mean "
         "over the eight XCDs, 'slowest' the slowest XCD with the slowest XCD.", ""]
    if "overhead" in res:
        L += ["## What the stamps cost", "", "| kernel | stamped us | original us | stamped vs original % (95%) |",
              "|---|---|---|---|"]
        for k, o in res["overhead"].items():
            L.append(f"| {k} | {o['stamped_us']:.3f} | {o['plain_us']:.3f} | {o['pct']:+.3f} ({o['pct_ci']:.3f}) |")
        L.append("")
    L += ["## Each method against the kernel's own clock", "",
          "| condition | reference MHz (mean / slowest XCD) | fw_acc mean / slowest % | fw_smoothed mean / slowest % | "
          "gpu_metrics mean / slowest % | amd-smi mean / slowest % |", "|---|---|---|---|---|---|"]
    for n, a in an.items():
        smi = a.get("amd_smi")
        L.append(f"| {n} | {a['ref_mean']:.1f} / {a['ref_slowest']:.1f} | {f2(a['fw_acc']['mean_pct'])} / "
                 f"{f2(a['fw_acc']['slowest_pct'])} | {f2(a['fw_smoothed']['mean_pct'])} / {f2(a['fw_smoothed']['slowest_pct'])} | "
                 f"{f2(a['gpu_metrics']['mean_pct'])} / {f2(a['gpu_metrics']['slowest_pct'])} | "
                 f"{(f2(smi['mean_pct']) + ' / ' + f2(smi['slowest_pct'])) if smi else 'not run'} |")
    L += ["", "## fw_acc replay by replay", "",
          "Each sampled replay (one period of the ring, 4 to 12 ms) against the firmware's 1 ms windows inside it, per XCD.", "",
          "| condition | replays | bias % | SD % | 95th percentile of the error % |", "|---|---|---|---|---|"]
    for n, a in an.items():
        s = a["fw_acc_by_sample"]
        L.append(f"| {n} | {s['n']} | {s['bias_pct']:+.2f} | {s['sd_pct']:.2f} | {s['p95_abs_pct']:.2f} |")
    L += ["", "## Readings 1 s apart: how many are needed", "",
          "The mean of N single readings taken 1 s apart (sliding over the run), against the reference: bias, and the "
          "95th percentile of the absolute error.", "",
          "| condition | method | N | mean: bias % | mean: 95th pct % | slowest: bias % | slowest: 95th pct % |",
          "|---|---|---|---|---|---|---|"]
    for n, a in an.items():
        for key in ("gpu_metrics", "fw_smoothed"):
            for nn, r in a[key].get("readings_1s", {}).items():
                L.append(f"| {n} | {key} | {nn} | {r['mean_bias']:+.2f} | {r['mean_p95_abs']:.2f} | "
                         f"{r['slowest_bias']:+.2f} | {r['slowest_p95_abs']:.2f} |")
    L += ["", "## Which clock turns time into cycles", "",
          "Dispatch time (latest end minus earliest start, 100 MHz clock) times a clock, against the cycles of the "
          "workgroup that finished last (s_memtime).", "",
          "| condition | last workgroup's cycles | time x stamp mean % | time x stamp slowest % | time x fw mean % | "
          "time x fw slowest % | XCD of the last workgroup |", "|---|---|---|---|---|---|---|"]
    for n, a in an.items():
        c = a["cycles"]
        L.append(f"| {n} | {c['stamp_crit_cycles']:,.0f} | {c['span_x_ref_mean_pct']:+.2f} | {c['span_x_ref_slowest_pct']:+.2f} | "
                 f"{c['span_x_fw_mean_pct']:+.2f} | {c['span_x_fw_slowest_pct']:+.2f} | {c['crit_xcd_counts']} |")
    L += ["", "## Per-XCD reference clocks", "", "| condition | XCD 0-7 MHz (stamps) | fw_acc per XCD % |", "|---|---|---|"]
    for n, a in an.items():
        L.append(f"| {n} | {', '.join(f'{v:.0f}' for v in a['ref_x'])} | "
                 f"{', '.join(f'{v:+.1f}' for v in a['fw_acc']['per_xcd_pct'])} |")
    L += ["", "## Runs", ""]
    for n, m in res["conds"].items():
        cs = m.get("cap_state") or {}
        L.append(f"- {n}: {m['samples']} sampled replays, {m['launches_per_replay']} launches per replay, "
                 f"{m['replay_ms']:.1f} ms per replay; gpu_metrics v{m['gm_version']} ({m['gm_tables']} distinct "
                 f"tables in {m['gm_reads']} reads)" + (f"; perf level {cs.get('perf_level')}, OD_SCLK max "
                 f"{cs.get('od_sclk_max_mhz')} MHz" if cs else ""))
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdf", default="0000:65:00.0")
    ap.add_argument("--smi", action="store_true", help="also poll amd-smi metric every 5 s")
    ap.add_argument("--only", default=",".join(["overhead", *(n for n in CONDS if not n.endswith("_bf16"))]))
    ap.add_argument("--out", default=OUT, help="results directory (an accuracy.json in it makes finished parts skip)")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    OUT = os.path.abspath(a.out)
    if a.summary:
        summary()
    else:
        run(a.bdf, a.smi, a.only.split(","))


if __name__ == "__main__":
    main()
