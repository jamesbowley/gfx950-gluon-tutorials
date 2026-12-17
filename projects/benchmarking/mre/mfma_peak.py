"""How close does a pure bf16 MFMA loop get to the 2.5 PFLOPS peak (256 CUs x 4096 FLOP/clk x 2.4 GHz)?

The kernel keeps everything in registers: each workgroup (4 waves, one per SIMD) loads a 256x64 A and a
64x256 B (bf16) once, then runs `iters` iterations of four independent 128x128x64 dots into four fp32
accumulators (256 AGPRs). That is 2048 MFMA-pipe cycles per iteration per CU at full issue (16 cycles per
16x16x32 MFMA, 32 per 32x32x16), and the register use (> 256 per lane) leaves room for one wave per SIMD,
so one workgroup per CU. The grid is 8 x c workgroups, round-robin over the XCDs: c CUs per XCD.

Each workgroup stamps s_memtime (shader-clock cycles) and s_memrealtime (100 MHz) at start and end, its
XCD (HW_REG_XCC_ID) and HW_REG_HW_ID (to check one workgroup per CU). From those: the clock inside the
kernel, the MFMA-pipe utilisation (iters x 2048 / cycles) and the rate while every workgroup is running.

Per run (own process, stop_common.run_specs): build, capture, then with the 1 ms firmware sampler: IDLE_S
idle, a burst of short dispatches (the clock in the first ~20 ms from idle), RUN_S of back-to-back
replays with an event after each, IDLE_S idle.

    HIP_VISIBLE_DEVICES=1 python3 mfma_peak.py            # -> results/stop/mfma_peak/
    python3 mfma_peak.py --summary
"""

import argparse
import json
import os
import random
import time

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "mfma_peak")
CUS = 256
XCDS = 8
PEAK_MHZ = 2400.0
FLOP_PER_CLK_CU = 4096
PEAK_TFLOPS = CUS * FLOP_PER_CLK_CU * PEAK_MHZ * 1e6 / 1e12
TILE = 128
KB = 64
FLOP_PER_ITER = 4 * 2 * TILE * TILE * KB  # per workgroup
CYCLES_PER_ITER = FLOP_PER_ITER // FLOP_PER_CLK_CU
ITERS = 1024        # ~1 ms per dispatch
SLOTS = 8           # launchers (stamp slots) in the main graph
BURST_ITERS = 128   # ~0.1 ms per dispatch
BURST_N = 160
NW = 8              # stamp words per workgroup: memtime0, realtime0, memtime1, realtime1, xcc, hw_id
REPS = 2
IDLE_S = 2.0
RUN_S = 10.0
STEADY = (5.0, 10.0)
LIMIT_W = 1400.0

KERNEL_SRC = '''
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _memtime():
    return gl.inline_asm_elementwise("s_memtime $0\\ns_waitcnt lgkmcnt(0)", "=s", [], dtype=gl.int64,
                                     is_pure=False, pack=1)


@gluon.jit
def _realtime():
    return gl.inline_asm_elementwise("s_memrealtime $0\\ns_waitcnt lgkmcnt(0)", "=s", [], dtype=gl.int64,
                                     is_pure=False, pack=1)


@gluon.jit
def _xcc():
    return gl.inline_asm_elementwise("s_getreg_b32 $0, hwreg(HW_REG_XCC_ID, 0, 4)", "=s", [], dtype=gl.int32,
                                     is_pure=False, pack=1)


@gluon.jit
def _hw_id():
    return gl.inline_asm_elementwise("s_getreg_b32 $0, hwreg(HW_REG_HW_ID)", "=s", [], dtype=gl.int32,
                                     is_pure=False, pack=1)


@gluon.jit
def mfma_peak_kernel(a_ptr, b_ptr, out_ptr, st_ptr, iters, INSTR_M: gl.constexpr, INSTR_K: gl.constexpr):
    c0 = _memtime()
    r0 = _realtime()
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[INSTR_M, INSTR_M, INSTR_K],
                                              transposed=True, warps_per_cta=[2, 2])
    opA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    opB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    am = gl.arange(0, 128, gl.SliceLayout(1, opA))
    ak = gl.arange(0, 64, gl.SliceLayout(0, opA))
    bk = gl.arange(0, 64, gl.SliceLayout(1, opB))
    bn = gl.arange(0, 128, gl.SliceLayout(0, opB))
    a_top = gl.load(a_ptr + am[:, None] * 64 + ak[None, :])
    a_bot = gl.load(a_ptr + (am[:, None] + 128) * 64 + ak[None, :])
    b_left = gl.load(b_ptr + bk[:, None] * 256 + bn[None, :])
    b_right = gl.load(b_ptr + bk[:, None] * 256 + bn[None, :] + 128)
    acc_tl = gl.zeros((128, 128), gl.float32, mfma)
    acc_bl = gl.zeros((128, 128), gl.float32, mfma)
    acc_tr = gl.zeros((128, 128), gl.float32, mfma)
    acc_br = gl.zeros((128, 128), gl.float32, mfma)
    for i in range(iters):
        acc_tl = gl.amd.cdna3.mfma(a_top, b_left, acc_tl, cd_regclass="a")
        acc_bl = gl.amd.cdna3.mfma(a_bot, b_left, acc_bl, cd_regclass="a")
        acc_tr = gl.amd.cdna3.mfma(a_top, b_right, acc_tr, cd_regclass="a")
        acc_br = gl.amd.cdna3.mfma(a_bot, b_right, acc_br, cd_regclass="a")
    s = gl.sum(gl.sum(acc_tl + acc_bl + acc_tr + acc_br, 1), 0)
    pid = gl.program_id(0)
    gl.store(out_ptr + pid, s)
    c1 = _memtime()
    r1 = _realtime()
    gl.store(st_ptr + 8 * pid, c0)
    gl.store(st_ptr + 8 * pid + 1, r0)
    gl.store(st_ptr + 8 * pid + 2, c1)
    gl.store(st_ptr + 8 * pid + 3, r1)
    gl.store(st_ptr + 8 * pid + 4, _xcc().to(gl.int64))
    gl.store(st_ptr + 8 * pid + 5, _hw_id().to(gl.int64))
'''

INSTR = {"16x16x32": (16, 32), "32x32x16": (32, 16)}


def kernel_module():
    import importlib.util
    import sys
    from timing_common import hinted
    os.makedirs(hinted.GEN, exist_ok=True)
    path = os.path.join(hinted.GEN, "mfma_peak_kernel.py")
    if not os.path.exists(path) or open(path).read() != KERNEL_SRC:
        with open(path, "w") as f:
            f.write(KERNEL_SRC)
    spec = importlib.util.spec_from_file_location("mfma_peak_kernel", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def operands(data, seed=0):
    import torch
    g = torch.Generator(device="cuda").manual_seed(seed)
    shape_a, shape_b = (2 * TILE, KB), (KB, 2 * TILE)
    if data == "randn":
        a = torch.randn(shape_a, device="cuda", generator=g).bfloat16()
        b = torch.randn(shape_b, device="cuda", generator=g).bfloat16()
    elif data == "zeros":
        a = torch.zeros(shape_a, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(shape_b, device="cuda", dtype=torch.bfloat16)
    elif data == "ones":
        a = torch.ones(shape_a, device="cuda", dtype=torch.bfloat16)
        b = torch.ones(shape_b, device="cuda", dtype=torch.bfloat16)
    else:
        raise ValueError(data)
    return a, b


def make(mod, cus_per_xcd, instr, data, iters, slots, seed=0):
    """(launchers, stamps [slots, grid, NW], out, a, b, compiled kernel)."""
    import torch
    grid = cus_per_xcd * XCDS
    a, b = operands(data, seed)
    out = torch.zeros(grid, device="cuda", dtype=torch.float32)
    stamps = torch.zeros((slots, grid, NW), device="cuda", dtype=torch.int64)
    im, ik = INSTR[instr]
    kern = mod.mfma_peak_kernel
    compiled = kern[(grid,)](a, b, out, stamps[0], iters, INSTR_M=im, INSTR_K=ik, num_warps=4)
    launchers = [lambda st=stamps[j]: kern[(grid,)](a, b, out, st, iters, INSTR_M=im, INSTR_K=ik, num_warps=4)
                 for j in range(slots)]
    return launchers, stamps, out, a, b, compiled


def check(mod, instr, data):
    """Result and one-workgroup-per-CU check on the full grid, 16 iterations."""
    import torch
    launchers, stamps, out, a, b, compiled = make(mod, CUS // XCDS, instr, data, 16, 1)
    launchers[0]()
    torch.cuda.synchronize()
    ref = 16 * (a.float() @ b.float()).sum().item()
    got = out[0].item()
    assert abs(got - ref) <= 1e-3 * max(1.0, abs(ref)) + 1.0, (got, ref)
    st = stamps[0].cpu().numpy()
    cu_key = st[:, 4] * 256 + ((st[:, 5] >> 8) & 0xFF)
    asm = compiled.asm["amdgcn"]
    md = compiled.metadata
    n_mfma = sum(1 for ln in asm.splitlines() if ln.strip().startswith("v_mfma"))
    mfma_ops = sorted({ln.split()[0] for ln in asm.splitlines() if ln.strip().startswith("v_mfma")})
    info = dict(distinct_cus=int(len(np.unique(cu_key))), xcc_counts=np.bincount(st[:, 4], minlength=8).tolist(),
                result=got, ref=ref, n_mfma_static=n_mfma, mfma_ops=mfma_ops,
                vgpr=int(getattr(md, "num_vgprs", -1) if hasattr(md, "num_vgprs") else -1),
                n_regs=int(getattr(compiled, "n_regs", -1)), n_spills=int(getattr(compiled, "n_spills", -1)))
    assert info["distinct_cus"] == CUS, f"{info['distinct_cus']} distinct CUs, not {CUS}: occupancy above 1"
    return info


def label(s):
    return f"{s['cus_per_xcd']} CU/XCD, {s['instr']}, {s['data']}"


def worker(spec):
    import torch
    from timing_common import boundary
    out, tag = spec["out"], spec["tag"]
    mod = kernel_module()
    info = check(mod, spec["instr"], spec["data"])
    launchers, stamps, _, _, _, _ = make(mod, spec["cus_per_xcd"], spec["instr"], spec["data"], ITERS, SLOTS,
                                         seed=spec["rep"])
    bl, bst, _, _, _, _ = make(mod, spec["cus_per_xcd"], spec["instr"], spec["data"], BURST_ITERS, BURST_N,
                               seed=spec["rep"])
    g, n, t = sc.graph(launchers)
    burst = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s), torch.cuda.graph(burst):
        for f in bl:
            f()
    torch.cuda.synchronize()
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(IDLE_S)
        t_burst = (time.monotonic_ns() - rec.t_ref_ns) / 1e9
        burst.replay()
        torch.cuda.synchronize()
        r = boundary.run(g, spec.get("run_s", RUN_S))
        torch.cuda.synchronize()
        time.sleep(IDLE_S)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    np.savez_compressed(os.path.join(out, tag + "_stamps.npz"), main=stamps.cpu().numpy(), burst=bst.cpu().numpy())
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, check=info, n=n, us_estimate=t, replays=r["replays"], t_burst_s=t_burst,
                      iters=ITERS, burst_iters=BURST_ITERS, env=sc.environment()))


def describe(m):
    return f"{label(m)}, {m['replays']} replays of {m['n']}"


SWEEP = ([dict(cus_per_xcd=c, instr="16x16x32", data="randn") for c in (1, 2, 4, 8, 16, 24, 32)]
         + [dict(cus_per_xcd=32, instr="16x16x32", data=d) for d in ("zeros", "ones")]
         + [dict(cus_per_xcd=32, instr="32x32x16", data="randn")])


def tag_of(s, rep):
    return f"c{s['cus_per_xcd']}_{s['instr']}_{s['data']}_r{rep}"


def specs(reps, run_s):
    out = []
    for rep in range(reps):
        block = [dict(s, tag=tag_of(s, rep), rep=rep, run_s=run_s) for s in SWEEP]
        random.Random(57 + rep).shuffle(block)
        out += block
    return out


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def kernel_stats(st, iters):
    """st [slots, grid, NW] -> per-dispatch in-kernel numbers, averaged over the slots."""
    cyc = (st[..., 2] - st[..., 0]).astype(np.float64)
    tick = (st[..., 3] - st[..., 1]).astype(np.float64)
    clk = cyc / tick * 100.0                        # MHz per workgroup
    util = iters * CYCLES_PER_ITER / cyc
    span_us = (st[..., 3].max(1) - st[..., 1].min(1)) * 0.01
    overlap_us = (st[..., 3].min(1) - st[..., 1].max(1)) * 0.01
    xcc = st[0, :, 4]
    clk_x = np.array([clk[:, xcc == x].mean() for x in range(XCDS)])
    grid = st.shape[1]
    flop = grid * iters * FLOP_PER_ITER
    return dict(clk=float(clk.mean()), clk_x=clk_x.tolist(), clk_min=float(clk_x.min()), clk_max=float(clk_x.max()),
                util=float(util.mean()), util_min=float(util.min()),
                span_us=float(span_us.mean()), overlap_us=float(overlap_us.mean()),
                skew_us=float(((st[..., 1].max(1) - st[..., 1].min(1)) * 0.01).mean()),
                tflops_span=float(flop / (span_us.mean() * 1e-6) / 1e12),
                tflops_busy=float(grid * FLOP_PER_CLK_CU * (clk * util).mean() * 1e6 / 1e12))


def load(out, tag):
    m, r = sc.load_replays(out, tag)
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    z = np.load(os.path.join(out, tag + "_stamps.npz"))
    t0 = r["start_s"][0]
    p["t"] = p["t_s"] - t0
    r["t"] = r["end_s"] - t0
    return m, r, p, z


def row(m, r, p, z):
    a, b = STEADY
    if sc.duration(r) < b:
        a, b = sc.duration(r) / 2, sc.duration(r)
    t0 = r["start_s"][0]
    q = sc.pm_between(p, a + t0, b + t0)
    s = (p["t"] >= a) & (p["t"] <= b)
    us = sc.mean_between(r, a, b)
    grid = m["cus_per_xcd"] * XCDS
    flop = grid * ITERS * FLOP_PER_ITER
    k = kernel_stats(z["main"], m["iters"])
    idle = (p["t_s"] >= 0.2) & (p["t_s"] <= IDLE_S - 0.2)
    socket_idle, xcd_idle = float(p["socket_w"][idle].mean()), float(p["xcd_w"][idle].mean())
    tflops = flop / (us * 1e-6) / 1e12
    # burst: per dispatch, from idle
    bst = z["burst"]
    bcyc = (bst[..., 2] - bst[..., 0]).astype(np.float64)
    btick = (bst[..., 3] - bst[..., 1]).astype(np.float64)
    bclk = (bcyc / btick * 100).mean(1)
    bstart = (bst[:, :, 1].min(1) - bst[0, :, 1].min()) * 1e-5  # ms since the burst's first start
    return dict(tag=m["tag"], cus_per_xcd=m["cus_per_xcd"], cus=grid, instr=m["instr"], data=m["data"], rep=m["rep"],
                us=us, tflops=tflops, pct_peak=100 * tflops / PEAK_TFLOPS,
                ceiling_at_clock=grid * FLOP_PER_CLK_CU * k["clk"] * 1e6 / 1e12,
                fw_clk=float(p["clk_mhz"][s].mean()), fw_clk_x=p["clk_mhz"][s].mean(axis=0).tolist(),
                ppt0=float(np.nanmean(p["ppt0_limit_mhz"][s])),
                socket_w=q["socket_w"], xcd_w=q["xcd_w"], hbm_w=q["hbm_w"], aid_w=float(p["aid_w"][s].mean()),
                ppt=q["ppt"], socket_c=q["socket_c"], xcd_c=q["xcd_c"],
                socket_idle_w=socket_idle, xcd_idle_w=xcd_idle,
                pj_per_flop_socket=q["socket_w"] / (tflops * 1e12) * 1e12,
                pj_per_flop_xcd_above_idle=(q["xcd_w"] - xcd_idle) / (tflops * 1e12) * 1e12,
                xcd_w_per_cu=(q["xcd_w"] - xcd_idle) / grid,
                burst_clk=bclk.tolist(), burst_ms=bstart.tolist(),
                burst_clk_first=float(bclk[0]), burst_clk_max=float(bclk.max()),
                burst_clk_last=float(bclk[-10:].mean()),
                **{"k_" + kk: v for kk, v in k.items()})


def summary(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tags = sorted(f[:-5] for f in os.listdir(out) if f.startswith("c") and f.endswith(".json"))
    runs = {t: load(out, t) for t in tags}
    rows = [row(*v) for v in runs.values()]
    json.dump(rows, open(os.path.join(out, "rows.json"), "w"), indent=1)
    keys = [(s["cus_per_xcd"], s["instr"], s["data"]) for s in SWEEP]
    by = {k: [x for x in rows if (x["cus_per_xcd"], x["instr"], x["data"]) == k] for k in keys}
    by = {k: v for k, v in by.items() if v}
    mean = lambda k, f: float(np.mean([x[f] for x in by[k]]))
    rng = lambda k, f: float(np.ptp([x[f] for x in by[k]]))
    m0 = next(iter(runs.values()))[0]

    L = ["# A pure bf16 MFMA loop against the 2.5 PFLOPS peak (`mfma_peak.py`)", "",
         f"Peak: {CUS} CUs x {FLOP_PER_CLK_CU} FLOP/clk x {PEAK_MHZ:.0f} MHz = {PEAK_TFLOPS:.1f} TFLOPS. Kernel: one "
         f"workgroup (4 waves, one per SIMD) per CU, operands in registers, four independent 128x128x64 dots per "
         f"iteration ({CYCLES_PER_ITER} MFMA-pipe cycles per CU at full issue), {ITERS} iterations per dispatch, "
         f"c CUs on each of the 8 XCDs. Per run: a graph of >= 4 ms replayed back to back for {RUN_S:.0f} s, an "
         f"event after each replay, the 1 ms firmware sampler; steady state {STEADY[0]:.0f} to {STEADY[1]:.0f} s. "
         f"In-kernel clock and utilisation: s_memtime / s_memrealtime of every workgroup in the last replay. "
         f"Mean of {REPS} runs (shuffled); +- is half the range.", "",
         f"Check (full grid): {m0['check']['distinct_cus']} distinct CUs for {CUS} workgroups; "
         f"MFMA ops {', '.join(m0['check']['mfma_ops'])}; spills {m0['check']['n_spills']}.", ""]
    hdr = ["CUs (per XCD)", "MFMA", "data", "TFLOPS", "% of 2516.6", "clock in kernel MHz (slowest to fastest XCD)",
           "MFMA util", "ceiling at that clock", "socket W", "XCD W", "at PPT limit", "socket C",
           "pJ/FLOP socket", "pJ/FLOP XCD above idle", "XCD W above idle per CU"]
    tab = []
    for k in by:
        tab.append([f"{k[0] * XCDS} ({k[0]})", k[1], k[2],
                    f"{mean(k, 'tflops'):.0f} +- {rng(k, 'tflops') / 2:.0f}", f"{mean(k, 'pct_peak'):.1f}",
                    f"{mean(k, 'k_clk'):.0f} ({mean(k, 'k_clk_min'):.0f} to {mean(k, 'k_clk_max'):.0f})",
                    f"{100 * mean(k, 'k_util'):.1f}%", f"{mean(k, 'ceiling_at_clock'):.0f}",
                    f"{mean(k, 'socket_w'):.0f}", f"{mean(k, 'xcd_w'):.0f}", f"{mean(k, 'ppt'):.2f}",
                    f"{mean(k, 'socket_c'):.1f}", f"{mean(k, 'pj_per_flop_socket'):.3f}",
                    f"{mean(k, 'pj_per_flop_xcd_above_idle'):.3f}", f"{mean(k, 'xcd_w_per_cu'):.2f}"])
    L += sc.md_table(hdr, tab)
    L += ["", f"Idle, before each run: socket {np.mean([x['socket_idle_w'] for x in rows]):.0f} W, "
          f"XCDs {np.mean([x['xcd_idle_w'] for x in rows]):.0f} W.", ""]
    L += ["Inside one dispatch (last replay): the in-kernel rate while all workgroups run (CUs x 4096 x clock x "
          "utilisation), the rate over the dispatch's own span, and the event-timed rate; the firmware's clock "
          "against the kernel's.", ""]
    L += sc.md_table(["CUs", "MFMA", "data", "TFLOPS all busy", "TFLOPS over span", "TFLOPS by events",
                      "start skew us", "span us", "firmware clock MHz", "kernel clock MHz", "PPT clock limit MHz"],
                     [[k[0] * XCDS, k[1], k[2], f"{mean(k, 'k_tflops_busy'):.0f}", f"{mean(k, 'k_tflops_span'):.0f}",
                       f"{mean(k, 'tflops'):.0f}", f"{mean(k, 'k_skew_us'):.1f}", f"{mean(k, 'k_span_us'):.0f}",
                       f"{mean(k, 'fw_clk'):.0f}", f"{mean(k, 'k_clk'):.0f}", f"{mean(k, 'ppt0'):.0f}"] for k in by])
    L += ["", f"Burst from {IDLE_S:.0f} s idle: {BURST_N} dispatches of {BURST_ITERS} iterations back to back "
          "(in-kernel clock per dispatch, mean of workgroups).", ""]
    L += sc.md_table(["CUs", "MFMA", "data", "first dispatch MHz", "highest MHz", "last 10 MHz", "burst length ms"],
                     [[k[0] * XCDS, k[1], k[2], f"{mean(k, 'burst_clk_first'):.0f}", f"{mean(k, 'burst_clk_max'):.0f}",
                       f"{mean(k, 'burst_clk_last'):.0f}", f"{np.mean([x['burst_ms'][-1] for x in by[k]]):.1f}"]
                      for k in by])
    L += ["", "Clock per XCD in the kernel (MHz, mean of runs):", ""]
    L += sc.md_table(["CUs", "MFMA", "data"] + [f"XCD {i}" for i in range(XCDS)],
                     [[k[0] * XCDS, k[1], k[2]] + [f"{v:.0f}" for v in np.mean([x["k_clk_x"] for x in by[k]], axis=0)]
                      for k in by])
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    # figures: the CU sweep (randn, 16x16x32) and the burst
    sweep = [k for k in by if k[1] == "16x16x32" and k[2] == "randn"]
    if len(sweep) < 2:
        return
    x = np.array([k[0] * XCDS for k in sweep])
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    a = axs[0]
    a.plot(x, [mean(k, "k_clk") for k in sweep], "o-", label="kernel clock (mean of XCDs)")
    a.plot(x, [mean(k, "k_clk_min") for k in sweep], "o:", label="slowest XCD")
    a.plot(x, [mean(k, "ppt0") for k in sweep], "s--", label="PPT clock limit")
    a.axhline(PEAK_MHZ, color="k", ls="--", lw=0.8)
    a.set_ylabel("MHz")
    a.set_title("clock")
    a = axs[1]
    a.plot(x, [mean(k, "tflops") for k in sweep], "o-", label="measured (events)")
    a.plot(x, x * FLOP_PER_CLK_CU * PEAK_MHZ * 1e6 / 1e12, "k--", lw=0.8, label="peak at 2400 MHz")
    a.plot(x, [mean(k, "ceiling_at_clock") for k in sweep], "s:", label="peak at the kernel's clock")
    a.set_ylabel("TFLOPS")
    a.set_title("throughput")
    a = axs[2]
    for f, lab in [("socket_w", "socket"), ("xcd_w", "XCDs"), ("aid_w", "AIDs"), ("hbm_w", "HBM")]:
        a.plot(x, [mean(k, f) for k in sweep], "o-", label=lab)
    a.axhline(LIMIT_W, color="k", ls="--", lw=0.8)
    a.set_ylabel("W")
    a.set_title("power")
    for a in axs:
        a.set_xscale("log", base=2)
        a.set_xticks(x)
        a.set_xticklabels([str(v) for v in x])
        a.set_xlabel("active CUs (8 XCDs)")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle("Pure bf16 MFMA loop (16x16x32, random operands): steady state against active CUs")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sweep.png"), dpi=110)
    plt.close(fig)

    fig, a = plt.subplots(figsize=(9, 5))
    for k in by:
        x0 = by[k][0]
        a.plot(x0["burst_ms"], x0["burst_clk"], lw=1.2, label=f"{k[0] * XCDS} CUs, {k[1]}, {k[2]}")
    a.axhline(PEAK_MHZ, color="k", ls="--", lw=0.8)
    a.set_xlabel("ms since the burst's first dispatch")
    a.set_ylabel("kernel clock, mean of workgroups (MHz)")
    a.set_title(f"From {IDLE_S:.0f} s idle: {BURST_ITERS}-iteration dispatches back to back (run 0)")
    a.grid(alpha=0.3)
    a.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "burst.png"), dpi=110)
    plt.close(fig)


def main():
    w = sc.worker_spec()
    if w is not None:
        worker(w)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--run-s", type=float, default=RUN_S)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if not a.summary:
        sc.run_specs(__file__, specs(a.reps, a.run_s), a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
