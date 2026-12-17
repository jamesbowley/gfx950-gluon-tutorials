"""Energy per cycle of the matrix core and the vector ALU, and which operand bits cost it.

Register-only loops, one workgroup (4 waves, one per SIMD) per CU, c CUs on each XCD:
  bf16      mfma_peak's kernel (v_mfma_f32_16x16x32_bf16), with operand bit patterns:
              randn, zeros, ones, a_rand_b_zero (A random, B zero), repeat (one random 16x32 / 32x16
              block in every MFMA: no change between instructions), sign (random +-1), mant (random
              mantissa, exponent fixed), expo (random power of two), sparse50 (randn, half zeroed)
  e4m3      v_mfma_scale_f32_16x16x128_f8f6f4 on fp8 (random from randn, or zeros)
  e2m1      the same on fp4 (random bytes, or zeros)
  valu_f16  x = fma(x, x, c) on fp16 (c in [-1.99, -1.6]: a chaotic orbit in [-2, 2], or all zero),
            v_pk_fma_f16, 16 waves per workgroup (4 per SIMD)
  valu_f32  the same on fp32 (v_pk_fma_f32)

Each configuration runs at 8 and 16 CUs per XCD (64 and 128 CUs, where the clock stays near 2400 MHz),
and the XCD power's slope between them is the power of one more busy CU; / 4 SIMDs / clock gives the
energy per SIMD-cycle. Iterations per dispatch are calibrated to ~1 ms; in-kernel stamps give the clock
and the FLOP per clock per CU. Per run as in mfma_peak (shorter).

    HIP_VISIBLE_DEVICES=1 python3 mfma_energy.py           # -> results/stop/mfma_energy/
    python3 mfma_energy.py --summary
"""

import argparse
import json
import os
import random
import time

import numpy as np

import mfma_peak as mp
import stop_common as sc

OUT = os.path.join(sc.RESULTS, "mfma_energy")
XCDS = 8
TARGET_MS = 1.0
SLOTS = 8
IDLE_S = 1.5
RUN_S = 8.0
STEADY = (3.0, 8.0)
CU_POINTS = (8, 16)
VALU_E = 32   # values per thread
VALU_W = 16   # waves per workgroup (4 per SIMD: one wave per SIMD issues a VALU op every ~5 cycles, not 4)

KERNEL_SRC = mp.KERNEL_SRC + '''

@gluon.jit
def mfma_scaled_kernel(a_ptr, b_ptr, out_ptr, st_ptr, iters, FMT: gl.constexpr, KA: gl.constexpr,
                       KW: gl.constexpr):
    c0 = _memtime()
    r0 = _realtime()
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 128], transposed=True,
                                              warps_per_cta=[2, 2])
    opA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=KW)
    opB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=KW)
    am = gl.arange(0, 128, gl.SliceLayout(1, opA))
    ak = gl.arange(0, KA, gl.SliceLayout(0, opA))
    bk = gl.arange(0, KA, gl.SliceLayout(1, opB))
    bn = gl.arange(0, 128, gl.SliceLayout(0, opB))
    a_top = gl.load(a_ptr + am[:, None] * KA + ak[None, :])
    a_bot = gl.load(a_ptr + (am[:, None] + 128) * KA + ak[None, :])
    b_left = gl.load(b_ptr + bk[:, None] * 256 + bn[None, :])
    b_right = gl.load(b_ptr + bk[:, None] * 256 + bn[None, :] + 128)
    acc_tl = gl.zeros((128, 128), gl.float32, mfma)
    acc_bl = gl.zeros((128, 128), gl.float32, mfma)
    acc_tr = gl.zeros((128, 128), gl.float32, mfma)
    acc_br = gl.zeros((128, 128), gl.float32, mfma)
    for i in range(iters):
        acc_tl = gl.amd.cdna4.mfma_scaled(a_top, None, FMT, b_left, None, FMT, acc_tl, cd_regclass="a")
        acc_bl = gl.amd.cdna4.mfma_scaled(a_bot, None, FMT, b_left, None, FMT, acc_bl, cd_regclass="a")
        acc_tr = gl.amd.cdna4.mfma_scaled(a_top, None, FMT, b_right, None, FMT, acc_tr, cd_regclass="a")
        acc_br = gl.amd.cdna4.mfma_scaled(a_bot, None, FMT, b_right, None, FMT, acc_br, cd_regclass="a")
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


@gluon.jit
def valu_kernel(x_ptr, c_ptr, out_ptr, st_ptr, iters, E: gl.constexpr, W: gl.constexpr):
    c0 = _memtime()
    r0 = _realtime()
    layout: gl.constexpr = gl.BlockedLayout([E], [64], [W], [0])
    offs = gl.arange(0, E * 64 * W, layout)
    x = gl.load(x_ptr + offs)
    c = gl.load(c_ptr + offs)
    for i in range(iters):
        x = gl.fma(x, x, c)
    s = gl.sum(x.to(gl.float32), 0)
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

KINDS = {  # kind -> (FLOP per iteration per workgroup, peak FLOP per clock per CU or None)
    "bf16": (4 * 2 * 128 * 128 * 64, 4096),
    "e4m3": (4 * 2 * 128 * 128 * 128, 8192),
    "e2m1": (4 * 2 * 128 * 128 * 128, 16384),
    "valu_f16": (2 * VALU_E * 64 * VALU_W, 256),
    "valu_f32": (2 * VALU_E * 64 * VALU_W, 256),
}
BF16_DATA = ["randn", "zeros", "ones", "a_rand_b_zero", "repeat", "sign", "mant", "expo", "sparse50"]
CONFIGS = ([("bf16", d) for d in BF16_DATA] + [("e4m3", d) for d in ("randn", "zeros")]
           + [("e2m1", d) for d in ("randn", "zeros")] + [("valu_f16", d) for d in ("chaos", "zeros")]
           + [("valu_f32", d) for d in ("chaos", "zeros")])
FULL = [("e4m3", "randn"), ("e2m1", "randn")]  # also on all 256 CUs


def kernel_module():
    import importlib.util
    import sys
    from timing_common import hinted
    os.makedirs(hinted.GEN, exist_ok=True)
    path = os.path.join(hinted.GEN, "mfma_energy_kernel.py")
    if not os.path.exists(path) or open(path).read() != KERNEL_SRC:
        with open(path, "w") as f:
            f.write(KERNEL_SRC)
    spec = importlib.util.spec_from_file_location("mfma_energy_kernel", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _bf16_bits(bits):
    import torch
    return bits.to(torch.int16).view(torch.bfloat16)


def bf16_operands(data, g):
    import torch
    sa, sb = (256, 64), (64, 256)
    rn = lambda s: torch.randn(s, device="cuda", generator=g).bfloat16()
    ri = lambda s, lo, hi: torch.randint(lo, hi, s, device="cuda", generator=g)
    if data == "randn":
        return rn(sa), rn(sb)
    if data == "zeros":
        return torch.zeros(sa, device="cuda", dtype=torch.bfloat16), torch.zeros(sb, device="cuda", dtype=torch.bfloat16)
    if data == "ones":
        return torch.ones(sa, device="cuda", dtype=torch.bfloat16), torch.ones(sb, device="cuda", dtype=torch.bfloat16)
    if data == "a_rand_b_zero":
        return rn(sa), torch.zeros(sb, device="cuda", dtype=torch.bfloat16)
    if data == "repeat":
        return rn((16, 32)).repeat(16, 2).contiguous(), rn((32, 16)).repeat(2, 16).contiguous()
    if data == "sign":
        return (_bf16_bits(0x3F80 | (ri(sa, 0, 2) << 15)), _bf16_bits(0x3F80 | (ri(sb, 0, 2) << 15)))
    if data == "mant":
        return _bf16_bits(0x3F80 | ri(sa, 0, 128)), _bf16_bits(0x3F80 | ri(sb, 0, 128))
    if data == "expo":
        return _bf16_bits((127 + ri(sa, -10, 11)) << 7), _bf16_bits((127 + ri(sb, -10, 11)) << 7)
    if data == "sparse50":
        a, b = rn(sa), rn(sb)
        return a * (ri(sa, 0, 2) > 0), b * (ri(sb, 0, 2) > 0)
    raise ValueError(data)


def make(mod, kind, data, cus_per_xcd, iters, slots, seed=0):
    """(launchers, stamps [slots, grid, NW], out, operands, compiled)."""
    import torch
    g = torch.Generator(device="cuda").manual_seed(seed)
    grid = cus_per_xcd * XCDS
    out = torch.zeros(grid, device="cuda", dtype=torch.float32)
    stamps = torch.zeros((slots, grid, mp.NW), device="cuda", dtype=torch.int64)
    if kind == "bf16":
        a, b = bf16_operands(data, g)
        kern, kw = mod.mfma_peak_kernel, dict(INSTR_M=16, INSTR_K=32)
    elif kind == "e4m3":
        if data == "zeros":
            a = torch.zeros((256, 128), device="cuda").to(torch.float8_e4m3fn)
            b = torch.zeros((128, 256), device="cuda").to(torch.float8_e4m3fn)
        else:
            a = torch.randn((256, 128), device="cuda", generator=g).to(torch.float8_e4m3fn)
            b = torch.randn((128, 256), device="cuda", generator=g).to(torch.float8_e4m3fn)
        kern, kw = mod.mfma_scaled_kernel, dict(FMT="e4m3", KA=128, KW=32)
    elif kind == "e2m1":
        if data == "zeros":
            a = torch.zeros((256, 64), device="cuda", dtype=torch.uint8)
            b = torch.zeros((64, 256), device="cuda", dtype=torch.uint8)
        else:
            a = torch.randint(0, 256, (256, 64), device="cuda", generator=g, dtype=torch.uint8)
            b = torch.randint(0, 256, (64, 256), device="cuda", generator=g, dtype=torch.uint8)
        kern, kw = mod.mfma_scaled_kernel, dict(FMT="e2m1", KA=64, KW=16)
    else:
        dt = torch.float16 if kind == "valu_f16" else torch.float32
        n = VALU_E * 64 * VALU_W
        if data == "zeros":
            a = torch.zeros(n, device="cuda", dtype=dt)
            b = torch.zeros(n, device="cuda", dtype=dt)
        else:
            a = (torch.rand(n, device="cuda", generator=g) * 2 - 1).to(dt)
            b = (-1.6 - 0.39 * torch.rand(n, device="cuda", generator=g)).to(dt)
        kern, kw = mod.valu_kernel, dict(E=VALU_E, W=VALU_W)
    nw = kw.get("W", 4)
    compiled = kern[(grid,)](a, b, out, stamps[0], iters, num_warps=nw, **kw)
    launchers = [lambda st=stamps[j]: kern[(grid,)](a, b, out, st, iters, num_warps=nw, **kw) for j in range(slots)]
    return launchers, stamps, out, (a, b), compiled


def isa_info(compiled):
    asm = compiled.asm["amdgcn"]
    ops = {}
    for ln in asm.splitlines():
        t = ln.strip().split()
        if t and (t[0].startswith("v_mfma") or "fma" in t[0]):
            ops[t[0]] = ops.get(t[0], 0) + 1
    regs = {k: int(ln.split(":")[1]) for ln in asm.splitlines() for k in ("NumVgprs", "NumAgprs", "Occupancy")
            if ln.strip().startswith(f"; {k}:")}
    return dict(ops=ops, **regs, n_spills=int(compiled.n_spills))


def calibrate(mod, kind, data, cus_per_xcd, seed):
    """Cycles per iteration per workgroup (in-kernel) and iterations for TARGET_MS at 2400 MHz."""
    import torch
    l, st, out, _, compiled = make(mod, kind, data, cus_per_xcd, 64, 1, seed)
    for _ in range(3):
        l[0]()
    torch.cuda.synchronize()
    s0 = st[0].cpu().numpy()
    l2, st2, _, _, _ = make(mod, kind, data, cus_per_xcd, 576, 1, seed)
    for _ in range(3):
        l2[0]()
    torch.cuda.synchronize()
    s1 = st2[0].cpu().numpy()
    cyc = lambda s: (s[:, 2] - s[:, 0]).astype(np.float64).mean()
    cpi = (cyc(s1) - cyc(s0)) / 512
    iters = int(round(TARGET_MS * 1e-3 * 2.4e9 / cpi))
    return cpi, max(iters, 64), isa_info(compiled), float(out[0].item())


def label(s):
    return f"{s['kind']} {s['data']}, {s['cus_per_xcd'] * XCDS} CUs"


def worker(spec):
    import torch
    from timing_common import boundary
    out, tag = spec["out"], spec["tag"]
    mod = kernel_module()
    kind, data, c = spec["kind"], spec["data"], spec["cus_per_xcd"]
    cpi, iters, isa, first_out = calibrate(mod, kind, data, c, spec["rep"])
    launchers, stamps, o, _, _ = make(mod, kind, data, c, iters, SLOTS, spec["rep"])
    g, n, t = sc.graph(launchers)
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(IDLE_S)
        r = boundary.run(g, spec.get("run_s", RUN_S))
        torch.cuda.synchronize()
        time.sleep(IDLE_S)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    np.savez_compressed(os.path.join(out, tag + "_stamps.npz"), main=stamps.cpu().numpy())
    res = o.cpu().numpy()
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, iters=iters, cycles_per_iter=cpi, isa=isa, n=n, us_estimate=t, replays=r["replays"],
                      out_finite=bool(np.isfinite(res).all()), out0=float(res[0]), env=sc.environment()))


def describe(m):
    return f"{label(m)}, {m['cycles_per_iter']:.0f} cycles/iter, {m['iters']} iters, {m['replays']} replays"


def tag_of(kind, data, c, rep):
    return f"{kind}_{data}_c{c}_r{rep}"


def specs(run_s):
    out = [dict(tag=tag_of(k, d, c, 0), kind=k, data=d, cus_per_xcd=c, rep=0, run_s=run_s)
           for k, d in CONFIGS for c in CU_POINTS]
    out += [dict(tag=tag_of(k, d, 32, 0), kind=k, data=d, cus_per_xcd=32, rep=0, run_s=run_s) for k, d in FULL]
    random.Random(91).shuffle(out)
    return out


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def row(out, tag):
    m, r = sc.load_replays(out, tag)
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    st = np.load(os.path.join(out, tag + "_stamps.npz"))["main"]
    t0 = r["start_s"][0]
    a, b = STEADY
    q = sc.pm_between(p, a + t0, b + t0)
    s = (p["t_s"] - t0 >= a) & (p["t_s"] - t0 <= b)
    idle = (p["t_s"] >= 0.2) & (p["t_s"] <= IDLE_S - 0.2)
    flop_iter, peak = KINDS[m["kind"]]
    grid = m["cus_per_xcd"] * XCDS
    us = sc.mean_between(r, a, b)
    cyc = (st[..., 2] - st[..., 0]).astype(np.float64)
    tick = (st[..., 3] - st[..., 1]).astype(np.float64)
    clk = float((cyc / tick * 100).mean())
    fpc = flop_iter * m["iters"] / cyc.mean()  # FLOP per clock per CU, in-kernel
    cu_key = st[0, :, 4] * 256 + ((st[0, :, 5] >> 8) & 0xFF)
    return dict(tag=tag, kind=m["kind"], data=m["data"], cus=grid, clk=clk, fw_clk=float(p["clk_mhz"][s].mean()),
                flop_per_clk_cu=fpc, util=fpc / peak if peak else float("nan"),
                tflops=grid * flop_iter * m["iters"] / (us * 1e-6) / 1e12,
                socket_w=q["socket_w"], xcd_w=q["xcd_w"], aid_w=float(p["aid_w"][s].mean()), hbm_w=q["hbm_w"],
                ppt=q["ppt"], socket_c=q["socket_c"], xcd_idle_w=float(p["xcd_w"][idle].mean()),
                distinct_cus=int(len(np.unique(cu_key))), isa=m["isa"], out_finite=m["out_finite"])


def summary(out):
    tags = sorted(f[:-5] for f in os.listdir(out) if f.endswith(".json") and f != "rows.json" and "_r" in f)
    rows = [row(out, t) for t in tags]
    json.dump(rows, open(os.path.join(out, "rows.json"), "w"), indent=1)
    get = lambda k, d, c: next((x for x in rows if x["kind"] == k and x["data"] == d and x["cus"] == c * XCDS), None)
    c_lo, c_hi = CU_POINTS
    L = ["# Energy per cycle of the matrix core and the vector ALU (`mfma_energy.py`)", "",
         f"Register-only loops, one workgroup per CU (MFMA: 4 waves, one per SIMD; VALU: {VALU_W} waves), "
         f"{c_lo * XCDS} and {c_hi * XCDS} CUs. "
         f"Marginal power of a busy CU: the XCD power's slope between the two (W per CU); energy per SIMD-cycle = "
         f"slope / 4 / clock (mean clock of the two runs). FLOP/clk/CU from the in-kernel cycle counts. Steady "
         f"state {STEADY[0]:.0f} to {STEADY[1]:.0f} s of {RUN_S:.0f} s; one run per point.", ""]
    hdr = ["kind", "data", "FLOP/clk/CU (% of peak)", f"clock MHz ({c_lo * XCDS} / {c_hi * XCDS} CUs)",
           f"XCD W ({c_lo * XCDS} / {c_hi * XCDS})", "W per busy CU", "pJ per SIMD-cycle", "pJ/FLOP",
           f"socket W at {c_hi * XCDS}", "intercept W (XCD at 0 CUs)", "distinct CUs"]
    tab, derived = [], {}
    for k, d in CONFIGS:
        lo, hi = get(k, d, c_lo), get(k, d, c_hi)
        if lo is None or hi is None:
            continue
        slope = (hi["xcd_w"] - lo["xcd_w"]) / ((c_hi - c_lo) * XCDS)
        f = (lo["clk"] + hi["clk"]) / 2 * 1e6
        pj_cyc = slope / 4 / f * 1e12
        fpc = (lo["flop_per_clk_cu"] + hi["flop_per_clk_cu"]) / 2
        pj_flop = slope / (fpc * f) * 1e12
        derived[(k, d)] = dict(slope=slope, pj_cyc=pj_cyc, pj_flop=pj_flop, fpc=fpc)
        peak = KINDS[k][1]
        tab.append([k, d, f"{fpc:.0f}" + (f" ({100 * fpc / peak:.1f}%)" if peak else ""),
                    f"{lo['clk']:.0f} / {hi['clk']:.0f}", f"{lo['xcd_w']:.0f} / {hi['xcd_w']:.0f}", f"{slope:.2f}",
                    f"{pj_cyc:.0f}", f"{pj_flop:.3f}", f"{hi['socket_w']:.0f}",
                    f"{lo['xcd_w'] - slope * c_lo * XCDS:.0f}", f"{lo['distinct_cus']} / {hi['distinct_cus']}"])
    L += sc.md_table(hdr, tab)
    L += ["", f"XCD idle before the runs: {np.mean([x['xcd_idle_w'] for x in rows]):.0f} W.", ""]
    full = [x for x in rows if x["cus"] == 256]
    if full:
        L += ["All 256 CUs:", ""]
        L += sc.md_table(["kind", "data", "TFLOPS", "peak at 2400 MHz", "% of peak", "clock MHz", "util at that clock",
                          "socket W", "XCD W", "at PPT limit"],
                         [[x["kind"], x["data"], f"{x['tflops']:.0f}", f"{256 * KINDS[x['kind']][1] * 2.4e9 / 1e12:.0f}",
                           f"{100 * x['tflops'] / (256 * KINDS[x['kind']][1] * 2.4e9 / 1e12):.1f}", f"{x['clk']:.0f}",
                           f"{100 * x['util']:.1f}%", f"{x['socket_w']:.0f}", f"{x['xcd_w']:.0f}", f"{x['ppt']:.2f}"]
                          for x in full])
        L += [""]
    L += ["Instructions in each kernel (static count of the FMA / MFMA opcodes) and registers:", ""]
    seen = {}
    for x in rows:
        seen.setdefault(x["kind"], x["isa"])
    L += sc.md_table(["kind", "opcodes", "VGPRs", "AGPRs", "occupancy", "spills"],
                     [[k, ", ".join(f"{o} x{n}" for o, n in v["ops"].items()), v.get("NumVgprs"), v.get("NumAgprs"),
                       v.get("Occupancy"), v["n_spills"]] for k, v in seen.items()])
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump({f"{k}|{d}": v for (k, d), v in derived.items()}, open(os.path.join(out, "derived.json"), "w"), indent=1)
    print("\n".join(L))


def main():
    w = sc.worker_spec()
    if w is not None:
        worker(w)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--run-s", type=float, default=RUN_S)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if not a.summary:
        sc.run_specs(__file__, specs(a.run_s), a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
