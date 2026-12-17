"""Does memory traffic through the AIDs lower the GEMM's clock? (follow-up to xcd_pack.py)

xcd_pack.py found the clock below 2,400 MHz, with the PPT limiter off, whenever AID power passed about
160 W. Here the GEMM is held fixed at 16 CUs on each of XCDs 0-3 (full clock alone, AID ~153 W) and
XCDs 4-7 add load in the same launch: a copy of AITER's kernel (patched into timing_common/_gen/)
reads HW_REG_XCC_ID; workgroup slot s = pid // 8 (its index on its XCD) runs a GEMM tile on XCDs 0-3
if s < 16, a read on XCDs 4-7 if s < READ_CUS, and returns otherwise. Grid 256 (32 per XCD).

Reads (float32, 16 KiB per workgroup per iteration, summed and stored so they are not removed):
  hbm  each workgroup streams its own span of up to 8 MiB; consecutive dispatches use 4 different
       1 GiB regions of a 4 GiB buffer, so every byte comes from HBM through the AIDs
  l2   each workgroup re-reads its own 64 KiB (misses the 32 KiB L1, hits L2): XCDs 4-7 just as
       active, almost no traffic through the AIDs (the control)
The read length is calibrated in each run to READ_FRAC of the GEMM's time alone, so the dispatch
stays as long as the GEMM.

Each run as in tile_power.py (rotation, flush read, graph of at least 4 ms, sampler, IDLE_S idle,
RUN_S of replays with an event after each, IDLE_S idle), specs shuffled within each repeat.

    HIP_VISIBLE_DEVICES=1 python3 aid_load.py             # ~5 min -> results/stop/aid_load/
    python3 aid_load.py --summary
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np

import stop_common as sc
import tile_power as tp
import xcd_pack as xp

OUT = os.path.join(sc.RESULTS, "aid_load")
GEMM_MASK, GEMM_CUS = 0x0F, 16
READ_MASK = 0xF0
GRID = 256
R_BLOCK = 4096           # float32 per workgroup per iteration
MAX_ITERS = 512          # hbm: 8 MiB per workgroup; 128 workgroup spans make one 1 GiB region
REGIONS = 4
HOT_ITERS = 4            # l2: 64 KiB per workgroup
HOT_MAX_ITERS = 8192
READ_FRAC = 0.75
MAX_STRETCH = 1.03
CONDS = ([("none", 0)] + [("hbm", r) for r in (4, 8, 16, 32)] + [("l2", r) for r in (8, 32)]
         + [("mfma", r) for r in (4, 8, 16, 32)] + [("mfmar", r) for r in (4, 8, 16, 32)])
REPS = 2
IDLE_S = 1.0
RUN_S = 10.0
STEADY = (5.0, 10.0)
GUARD = ('    xcc = gl.inline_asm_elementwise("s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)", "=s", [], dtype=gl.int32,\n'
         '                                   is_pure=False, pack=1) & 15\n'
         '    slot = gl.program_id(0) // 8\n'
         '    if (((READ_MASK >> xcc) & 1) != 0) & (slot < READ_CUS):\n'
         '        if READ_KIND >= 1:\n'
         '            _xcd_mfma(r_ptr, r_out_ptr, r_iters, ((xcc & 3) * 32 + slot) * 32768, READ_KIND == 2)\n'
         '        else:\n'
         '            _xcd_read(r_ptr, r_out_ptr, r_off + ((xcc & 3) * 32 + slot) * r_iters * R_BLOCK, r_iters,\n'
         '                      r_region_iters, R_BLOCK)\n'
         '    if (((XCD_MASK >> xcc) & 1) == 0) | (slot >= GEMM_CUS):\n'
         '        return\n')
READER = '''

@gluon.jit
def _xcd_read(r_ptr, r_out_ptr, base, r_iters, r_region_iters, R_BLOCK: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([4], [64], [4], [0])
    offs = gl.arange(0, R_BLOCK, layout=layout)
    acc = gl.zeros([R_BLOCK], gl.float32, layout)
    for i in range(r_iters):
        acc += gl.load(r_ptr + base + (i % r_region_iters) * R_BLOCK + offs)
    gl.store(r_out_ptr + gl.program_id(0), gl.sum(acc, 0))


@gluon.jit
def _xcd_mfma(r_ptr, r_out_ptr, r_iters, base, RANDOM: gl.constexpr):
    mfmaLayout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[2, 2])
    opA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfmaLayout, k_width=8)
    opB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfmaLayout, k_width=8)
    if RANDOM:
        ld: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])
        rA = gl.arange(0, 128, layout=gl.SliceLayout(1, ld))
        cA = gl.arange(0, 64, layout=gl.SliceLayout(0, ld))
        offA = base + rA[:, None] * 64 + cA[None, :]
        rB = gl.arange(0, 64, layout=gl.SliceLayout(1, ld))
        cB = gl.arange(0, 128, layout=gl.SliceLayout(0, ld))
        offB = base + 16384 + rB[:, None] * 128 + cB[None, :]
        a_top = gl.convert_layout((gl.load(r_ptr + offA) - 0.5).to(gl.float16), opA)
        a_bot = gl.convert_layout((gl.load(r_ptr + offA + 8192) - 0.5).to(gl.float16), opA)
        b_left = gl.convert_layout((gl.load(r_ptr + offB) - 0.5).to(gl.float16), opB)
        b_right = gl.convert_layout((gl.load(r_ptr + offB + 8192) - 0.5).to(gl.float16), opB)
    else:
        a_top = gl.full([128, 64], 0.001, gl.float16, opA)
        a_bot = gl.full([128, 64], 0.002, gl.float16, opA)
        b_left = gl.full([64, 128], 0.003, gl.float16, opB)
        b_right = gl.full([64, 128], 0.004, gl.float16, opB)
    acc_tl = gl.zeros((128, 128), gl.float32, mfmaLayout)
    acc_bl = gl.zeros((128, 128), gl.float32, mfmaLayout)
    acc_tr = gl.zeros((128, 128), gl.float32, mfmaLayout)
    acc_br = gl.zeros((128, 128), gl.float32, mfmaLayout)
    for i in range(r_iters):
        acc_tl = gl.amd.cdna3.mfma(a_top, b_left, acc_tl, cd_regclass="a")
        acc_bl = gl.amd.cdna3.mfma(a_bot, b_left, acc_bl, cd_regclass="a")
        acc_tr = gl.amd.cdna3.mfma(a_top, b_right, acc_tr, cd_regclass="a")
        acc_br = gl.amd.cdna3.mfma(a_bot, b_right, acc_br, cd_regclass="a")
    s = gl.sum(gl.sum(acc_tl + acc_bl + acc_tr + acc_br, 1), 0)
    gl.store(r_out_ptr + gl.program_id(0), s)
'''


def fused_kernel():
    import importlib.util
    from timing_common import hinted, kernels
    name = "aiter_gemm_a16w16_aidload"
    if name in sys.modules:
        return sys.modules[name]
    kernels._load_aiter_gemm()
    src = open(kernels.AITER_GEMM).read()
    i = src.index("def _gemm_a16w16_compute_bound_kernel(")
    j = src.index("bias_ptr,", i) + len("bias_ptr,")
    src = src[:j] + " r_ptr, r_out_ptr, r_off, r_iters, r_region_iters," + src[j:]
    j = src.index("GROUP_SIZE_M: gl.constexpr,", i) + len("GROUP_SIZE_M: gl.constexpr,")
    src = (src[:j] + " XCD_MASK: gl.constexpr, GEMM_CUS: gl.constexpr, READ_MASK: gl.constexpr,"
           " READ_CUS: gl.constexpr, READ_KIND: gl.constexpr, R_BLOCK: gl.constexpr," + src[j:])
    k = src.index("\n", src.index("pid_m, pid_n = _get_pids(", j)) + 1
    src = src[:k] + GUARD + src[k:] + READER
    os.makedirs(hinted.GEN, exist_ok=True)
    path = os.path.join(hinted.GEN, "gemm_a16w16_aidload.py")
    if not os.path.exists(path) or open(path).read() != src:
        open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_READ = {}  # the read buffer and per-pid sums, shared by every launcher of a process


def read_buffers():
    import torch
    if not _READ:
        _READ["buf"] = torch.rand(REGIONS * 128 * MAX_ITERS * R_BLOCK, device="cuda", dtype=torch.float32)
        _READ["out"] = torch.zeros(GRID, device="cuda", dtype=torch.float32)
    return _READ["buf"], _READ["out"]


def launch_of(spec, t, j=None):
    """Launcher of dispatch j (the read region rotates with j). check(): exactly GEMM_CUS x 4 tiles
    are written when the GEMM is on, and they match the reference."""
    import torch
    import triton
    g = fused_kernel()
    if j is None:
        j = spec.setdefault("_count", [0])[0]
        spec["_count"][0] += 1
    buf, rout = read_buffers()
    x, w, y = t["A"], t["B"], t["C"]
    M, N, K = spec["M"], spec["N"], spec["K"]
    bm, bn = spec["tile"]
    b = w.T
    grid_mn = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    assert grid_mn == GRID, grid_mn
    iters, kind, gcus = spec["iters"], spec["read"], spec.get("gemm_cus", GEMM_CUS)
    region = HOT_ITERS if kind == "l2" else iters
    off = (j % REGIONS) * 128 * MAX_ITERS * R_BLOCK if kind == "hbm" else 0
    args = (x, b, y, None, buf, rout, off, iters, region, M, N, K, x.stride(0), x.stride(1), b.stride(0),
            b.stride(1), y.stride(0), y.stride(1))
    kw = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=g.BLOCK_K, GRID_MN=grid_mn, NUM_XCDS=g.NUM_XCDS,
              GROUP_SIZE_M=g.GROUP_SIZE_M, XCD_MASK=GEMM_MASK, GEMM_CUS=gcus, READ_MASK=READ_MASK,
              READ_CUS=spec["read_cus"] if kind != "none" else 0, READ_KIND=dict(mfma=1, mfmar=2).get(kind, 0), R_BLOCK=R_BLOCK,
              ADD_BIAS=False,
              EVEN_M=M % bm == 0, EVEN_N=N % bn == 0, EVEN_K=K % (2 * g.BLOCK_K) == 0, num_warps=g.NUM_WARPS,
              schedule_hint=g.schedule_hint())

    def launch():
        return g._gemm_a16w16_compute_bound_kernel[(grid_mn, 1)](*args, **kw)

    def check():
        y.fill_(float("nan"))
        launch()
        torch.cuda.synchronize()
        tiles = y.float().reshape(M // bm, bm, N // bn, bn).isfinite().all(dim=3).all(dim=1)
        want = gcus * len(xp.xcds_of(GEMM_MASK))
        assert int(tiles.sum()) == want, (int(tiles.sum()), want)
        if want:
            ref = x.float() @ w.float().T
            done = tiles.repeat_interleave(bm, 0).repeat_interleave(bn, 1)
            assert (y.float() - ref).abs()[done].max().item() <= 0.02 * ref.abs().max().item() + 0.5

    info = dict(kernel="skinny_aidload", grid=grid_mn, flops=2 * want_tiles(gcus) * bm * bn * K,
                bytes=(M * K + N * K + M * N) * 2, size=f"K{K}", tensors=(x, w, y))
    return launch, check, info


def want_tiles(gcus):
    return gcus * len(xp.xcds_of(GEMM_MASK))


def us_of(launch, n=40):
    import torch
    for _ in range(10):
        launch()
    a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        launch()
    z.record()
    z.synchronize()
    return a.elapsed_time(z) * 1e3 / n


def calibrate(kind, read_cus):
    """(iters, GEMM-alone us, read-alone us at iters): iters so the read alone lasts READ_FRAC of the GEMM
    (a straight line through two read lengths), then shortened until the fused launch is at most
    MAX_STRETCH x the GEMM alone (under the GEMM's traffic the read runs slower than alone)."""
    import torch
    shape = tp.spec_of(GRID)
    M, N, K = shape["M"], shape["N"], shape["K"]
    t = dict(A=torch.randn(M, K, device="cuda", dtype=torch.float16), B=torch.randn(N, K, device="cuda", dtype=torch.float16),
             C=torch.empty(M, N, device="cuda", dtype=torch.float16))
    base = dict(shape, read=kind, read_cus=read_cus)
    t_g = us_of(launch_of(dict(base, read="none", iters=1), t, 0)[0])
    if kind == "none":
        return 1, t_g, 0.0
    cap = MAX_ITERS if kind == "hbm" else HOT_MAX_ITERS
    read = lambda n: us_of(launch_of(dict(base, iters=n, gemm_cus=0), t, 0)[0])
    lo, hi = 32, min(cap, 256)
    t_lo, t_hi = read(lo), read(hi)
    slope = (t_hi - t_lo) / (hi - lo)
    iters = int(max(1, min(cap, round(lo + (READ_FRAC * t_g - t_lo) / slope))))
    for _ in range(4):
        fused = us_of(launch_of(dict(base, iters=iters), t, 0)[0])
        if fused <= MAX_STRETCH * t_g:
            break
        iters = max(1, int(iters * 0.97 * t_g / fused))
    return iters, t_g, read(iters)


def worker(spec):
    from timing_common import boundary, rotation
    out, tag = spec["out"], spec["tag"]
    iters, t_g, t_r = calibrate(spec["read"], spec["read_cus"])
    ks = dict(tp.spec_of(GRID), read=spec["read"], read_cus=spec["read_cus"], iters=iters)
    rotation.launch_of = launch_of
    launchers, info = rotation.build(ks, seed=spec["rep"])
    sc.flush_read()
    g, n, t = sc.graph(launchers)
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(IDLE_S)
        r = boundary.run(g, spec.get("run_s", RUN_S))
        time.sleep(IDLE_S)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    info = {k: v for k, v in info.items() if k != "data_ptrs"}
    ks.pop("_count", None)
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, kernel=ks, info=info, n=n, us_estimate=t, replays=r["replays"], iters=iters,
                      gemm_alone_us=t_g, read_alone_us=t_r, read_mib_per_wg=iters * R_BLOCK * 4 / 2 ** 20,
                      env=sc.environment()))


def describe(m):
    return (f"read {m['read']} on {m['read_cus']} CUs/XCD, {m['iters']} iters ({m['read_alone_us']:.0f} us alone "
            f"against the GEMM's {m['gemm_alone_us']:.0f}), {m['replays']} replays")


def specs(reps, run_s):
    out = []
    for rep in range(reps):
        block = [dict(tag=f"{k}{rc}_r{rep}", read=k, read_cus=rc, rep=rep, run_s=run_s) for k, rc in CONDS]
        random.Random(91 + rep).shuffle(block)
        out += block
    return out


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def row(m, r, p):
    a, b = STEADY
    if sc.duration(r) < b:
        a, b = sc.duration(r) / 2, sc.duration(r)
    s = (p["t"] >= a) & (p["t"] <= b)
    q = sc.pm_between(p, a + r["start_s"][0], b + r["start_s"][0])
    clk = p["clk_mhz"][s].mean(axis=0)
    gm = np.array(xp.xcds_of(GEMM_MASK))
    rm = np.array(xp.xcds_of(READ_MASK))
    return dict(read=m["read"], read_cus=m["read_cus"], rep=m["rep"], iters=m["iters"],
                read_alone_us=m["read_alone_us"], gemm_alone_us=m["gemm_alone_us"], us=sc.mean_between(r, a, b),
                clk_gemm=float(clk[gm].mean()), clk_gemm_min=float(clk[gm].min()), clk_read=float(clk[rm].mean()),
                clk_x=clk.tolist(), socket_w=q["socket_w"], xcd_w=q["xcd_w"], hbm_w=q["hbm_w"],
                aid_w=float(p["aid_w"][s].mean()), ppt=q["ppt"], socket_c=q["socket_c"], dram_gbps=q["dram_gbps"],
                ppt0=float(np.nanmean(p["ppt0_limit_mhz"][s])))


def background():
    """(AID W, clock) of the earlier runs with no idle-partner and no pair limit: xcd_pack full pairs
    below 32 CUs and tile_power below 256 tiles."""
    pts = []
    f = os.path.join(sc.RESULTS, "xcd_pack", "rows.json")
    if os.path.exists(f):
        for x in json.load(open(f)):
            if x["pairs_full"] == x["pairs_on"] and x["cus"] < 32:
                pts.append((x["aid_w"], x["clk_on"]))
    f = os.path.join(sc.RESULTS, "tile_power", "rows.json")
    if os.path.exists(f):
        pts += [(x["aid_w"], x["clk"]) for x in json.load(open(f)) if x["tiles"] < 256]
    return np.array(pts)


def summary(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tags = sorted(f[:-5] for f in os.listdir(out) if f.endswith(".json") and f != "rows.json")
    rows = [row(*tp.load(out, t)) for t in tags]
    json.dump(rows, open(os.path.join(out, "rows.json"), "w"), indent=1)
    groups = {}
    for x in rows:
        groups.setdefault((x["read"], x["read_cus"]), []).append(x)
    order = {k: i for i, k in enumerate(CONDS)}
    agg = []
    for k, xs in sorted(groups.items(), key=lambda kv: order.get(kv[0], 99)):
        d = {f: float(np.mean([x[f] for x in xs])) for f in xs[0] if isinstance(xs[0][f], (int, float))}
        d.update(read=k[0], read_cus=k[1], runs=len(xs), clk_x=np.mean([x["clk_x"] for x in xs], axis=0),
                 clk_range=float(np.ptp([x["clk_gemm"] for x in xs])))
        agg.append(d)
    kinds = dict(mfma="MFMA loop, constant operands", mfmar="MFMA loop, random operands", hbm="HBM read", l2="L2 read")
    lab = lambda d: "GEMM alone" if d["read"] == "none" else f"+ {kinds[d['read']]}, {d['read_cus']} CUs x 4 XCDs"

    L = ["# Memory traffic through the AIDs against the GEMM's clock (`aid_load.py`)", "",
         f"One launch: the GEMM on {GEMM_CUS} CUs of each of XCDs 0-3 (one 256x256x8192 tile each), and a read on "
         "XCDs 4-7, from HBM (rotating over 4 GiB) or re-reading 64 KiB per workgroup from L2 (the control). The "
         f"read is calibrated to {READ_FRAC:.0%} of the GEMM's time alone. Per run: rotating GEMM inputs, a 512 MiB "
         f"flush read, a graph of at least 4 ms replayed back to back for {RUN_S:.0f} s with an event after each, the "
         f"1 ms firmware sampler. Steady state: {STEADY[0]:.0f} to {STEADY[1]:.0f} s. Mean of {REPS} runs (shuffled).", ""]
    hdr = ["load", "read MiB per workgroup", "read alone / GEMM alone (us)", "us per dispatch",
           "GEMM XCDs MHz (slowest; range of runs)", "read XCDs MHz", "socket W", "XCD W", "AID W", "HBM W",
           "DRAM GB/s", "at PPT limit", "PPT clock limit MHz", "socket C"]
    L += sc.md_table(hdr, [[lab(d), f"{d['iters'] * R_BLOCK * 4 / 2 ** 20:.2f}" if d["read"] != "none" else "-",
                            f"{d['read_alone_us']:.0f} / {d['gemm_alone_us']:.0f}" if d["read"] != "none" else
                            f"- / {d['gemm_alone_us']:.0f}", f"{d['us']:.1f}",
                            f"{d['clk_gemm']:.0f} ({d['clk_gemm_min']:.0f}; {d['clk_range']:.0f})",
                            f"{d['clk_read']:.0f}", f"{d['socket_w']:.0f}", f"{d['xcd_w']:.0f}", f"{d['aid_w']:.0f}",
                            f"{d['hbm_w']:.0f}", f"{d['dram_gbps']:.0f}", f"{d['ppt']:.2f}", f"{d['ppt0']:.0f}",
                            f"{d['socket_c']:.1f}"] for d in agg])
    L += ["", "Clock per XCD (MHz):", ""]
    L += sc.md_table(["load"] + [f"XCD {i}" for i in range(8)],
                     [[lab(d)] + [f"{v:.0f}" for v in d["clk_x"]] for d in agg])
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    fig, axs = plt.subplots(1, 2, figsize=(15, 5.8))
    bg = background()
    styles = dict(none=("k", "*"), hbm=("C3", "o"), l2=("C0", "s"), mfma=("C2", "^"), mfmar=("C4", "v"))
    for a, xf, xl in [(axs[0], "aid_w", "AID power (W)"), (axs[1], "socket_w", "socket power (W)")]:
        if xf == "aid_w" and len(bg):
            a.plot(bg[:, 0], bg[:, 1], ".", color="0.6", ms=8, label="earlier runs (full pairs, no pair limit)")
        for d in agg:
            c, mk = styles[d["read"]]
            a.plot(d[xf], d["clk_gemm"], marker=mk, color=c, ms=10, ls="none")
            if d["read"] == "mfmar" and d["read_cus"] == 32:
                a.annotate("random MFMA, 32 CUs", (d[xf], d["clk_gemm"]), fontsize=8, xytext=(6, -4),
                           textcoords="offset points")
        a.axhline(2400, color="k", ls="--", lw=0.8)
        a.set_ylim(2080, 2420)
        a.set_xlabel(xl)
        a.set_ylabel("clock of the GEMM's XCDs 0-3 (MHz)")
        a.grid(alpha=0.3)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=m, ls="none", label=n) for n, (c, m) in
         dict(zip(["GEMM alone", "+ HBM read on XCDs 4-7", "+ L2 read on XCDs 4-7",
                   "+ MFMA loop (constant operands)", "+ MFMA loop (random operands)"], styles.values())).items()]
    axs[0].legend(handles=h + axs[0].get_legend_handles_labels()[0][:1], fontsize=8, loc="center right")
    axs[0].set_title("GEMM clock against AID power")
    axs[1].set_title("GEMM clock against socket power (limit 1,400 W)")
    fig.suptitle(f"GEMM fixed on {GEMM_CUS} CUs x XCDs 0-3; extra load on XCDs 4-7 in the same launch")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "aid_load.png"), dpi=110)
    plt.close(fig)


def main():
    w = sc.worker_spec()
    if w is not None:
        worker(w)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--run-s", type=float, default=RUN_S, help="seconds of replays per run (dry runs)")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if not a.summary:
        sc.run_specs(__file__, specs(a.reps, a.run_s), a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
