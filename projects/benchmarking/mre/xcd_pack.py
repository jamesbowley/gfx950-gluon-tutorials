"""Is the clock drop below the power limit per XCD or socket-wide? (follow-up to tile_power.py)

tile_power.py found the clock below 2,400 MHz at 64 and 128 tiles with the PPT limiter off. Here the
same kernel runs c CUs per XCD on only some XCDs: a copy of AITER's kernel (patched at import into
timing_common/_gen/) reads HW_REG_XCC_ID and returns at once unless its XCD is in XCD_MASK. The grid
is 8 c workgroups (round-robin, so c per XCD), and the shape is tile_power's for 8 c tiles; each
working workgroup computes one full 256 x 256 x 8192 tile, so only c x (XCDs in the mask) tiles of
the output are written. If the limit is per XCD, an active XCD's clock depends on c only; if it is
socket-wide, on the total number of active CUs.

Masks: XCD 0; XCDs 0-1 and 0,4; XCDs 0-3 and 0,1,4,5; all 8 (the firmware's 33 s cycle moves XCDs
0-3 against 4-7, so the split layouts test whether the two halves have their own limit).

Each run as in tile_power.py (rotation, flush read, graph of at least 4 ms, sampler, IDLE_S idle,
RUN_S of replays with an event after each, IDLE_S idle), specs shuffled within each repeat.

    HIP_VISIBLE_DEVICES=1 python3 xcd_pack.py             # ~13 min -> results/stop/xcd_pack/
    python3 xcd_pack.py --summary
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

import stop_common as sc
import tile_power as tp

OUT = os.path.join(sc.RESULTS, "xcd_pack")
CUS = (4, 8, 16, 32)  # per active XCD
MASKS = (0x01, 0x03, 0x11, 0x0F, 0x33, 0xFF)
REPS = 2
IDLE_S = 1.0
RUN_S = 10.0
STEADY = (5.0, 10.0)
XCDS = 8
PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7))
GUARD = ('    xcc = gl.inline_asm_elementwise("s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)", "=s", [], dtype=gl.int32,\n'
         '                                   is_pure=False, pack=1)\n'
         '    if ((XCD_MASK >> (xcc & 15)) & 1) == 0:\n'
         '        return\n')


def xcds_of(mask):
    return [i for i in range(XCDS) if mask >> i & 1]


def mask_label(mask):
    return "XCD " + ",".join(map(str, xcds_of(mask))) if mask != 0xFF else "all 8 XCDs"


def masked_kernel():
    """AITER's kernel with the XCD_MASK parameter and the early return on other XCDs."""
    import importlib.util
    from timing_common import hinted, kernels
    name = "aiter_gemm_a16w16_xcdmask"
    if name in sys.modules:
        return sys.modules[name]
    kernels._load_aiter_gemm()  # installs the stubs the file's aiter imports need
    src = open(kernels.AITER_GEMM).read()
    i = src.index("def _gemm_a16w16_compute_bound_kernel(")
    j = src.index("GROUP_SIZE_M: gl.constexpr,", i) + len("GROUP_SIZE_M: gl.constexpr,")
    src = src[:j] + " XCD_MASK: gl.constexpr," + src[j:]
    k = src.index("\n", src.index("pid_m, pid_n = _get_pids(", j)) + 1
    src = src[:k] + GUARD + src[k:]
    os.makedirs(hinted.GEN, exist_ok=True)
    path = os.path.join(hinted.GEN, "gemm_a16w16_xcdmask.py")
    if not os.path.exists(path) or open(path).read() != src:
        open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def launch_of(spec, t):
    """rotation.launch_of for the masked kernel. check(): exactly c x len(mask) tiles are written,
    and those match the reference."""
    import torch
    import triton
    g = masked_kernel()
    x, w, y = t["A"], t["B"], t["C"]
    M, N, K = spec["M"], spec["N"], spec["K"]
    bm, bn = spec["tile"]
    b = w.T
    grid_mn = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    kern = g._gemm_a16w16_compute_bound_kernel
    args = (x, b, y, None, M, N, K, x.stride(0), x.stride(1), b.stride(0), b.stride(1), y.stride(0), y.stride(1))
    kw = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=g.BLOCK_K, GRID_MN=grid_mn, NUM_XCDS=g.NUM_XCDS,
              GROUP_SIZE_M=g.GROUP_SIZE_M, XCD_MASK=spec["mask"], ADD_BIAS=False, EVEN_M=M % bm == 0,
              EVEN_N=N % bn == 0, EVEN_K=K % (2 * g.BLOCK_K) == 0, num_warps=g.NUM_WARPS,
              schedule_hint=g.schedule_hint())

    def launch():
        return kern[(grid_mn, 1)](*args, **kw)

    def check():
        y.fill_(float("nan"))
        launch()
        torch.cuda.synchronize()
        tiles = y.float().reshape(M // bm, bm, N // bn, bn).isfinite().all(dim=3).all(dim=1)
        want = grid_mn // XCDS * len(xcds_of(spec["mask"]))
        assert int(tiles.sum()) == want, (int(tiles.sum()), want)
        ref = x.float() @ w.float().T
        done = tiles.repeat_interleave(bm, 0).repeat_interleave(bn, 1)
        err = (y.float() - ref).abs()[done].max().item()
        assert err <= 0.02 * ref.abs().max().item() + 0.5, err

    info = dict(kernel="skinny_xcdmask", name="_gemm_a16w16_compute_bound_kernel", grid=grid_mn,
                tiles_written=grid_mn // XCDS * len(xcds_of(spec["mask"])), flops=2 * M * N * K,
                bytes=(M * K + N * K + M * N) * 2, size=f"K{K}", tensors=(x, w, y))
    return launch, check, info


def worker(spec):
    from timing_common import boundary, rotation
    rotation.launch_of = launch_of
    out, tag, c, mask = spec["out"], spec["tag"], spec["cus"], spec["mask"]
    ks = dict(tp.spec_of(XCDS * c), mask=mask)
    launchers, info = rotation.build(ks, seed=spec["rep"])
    sc.flush_read()
    g, n, t = sc.graph(launchers)
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(IDLE_S)
        r = boundary.run(g, spec.get("run_s", RUN_S))
        time.sleep(IDLE_S)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    info = {k: v for k, v in info.items() if k != "data_ptrs"}
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, kernel=ks, info=info, n=n, us_estimate=t, replays=r["replays"], env=sc.environment()))


def describe(m):
    return f"{m['cus']} CUs on {mask_label(m['mask'])}, {m['replays']} replays of {m['n']}"


def specs(reps, run_s, cus=CUS, masks=MASKS):
    out = []
    for rep in range(reps):
        block = [dict(tag=f"c{c}_m{mask:02x}_r{rep}", cus=c, mask=mask, rep=rep, run_s=run_s)
                 for c in cus for mask in masks]
        random.Random(57 + rep).shuffle(block)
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
    on = np.array([m["mask"] >> i & 1 for i in range(XCDS)], bool)
    clk_x = p["clk_mhz"][s].mean(axis=0)
    busy_x = p["busy_xcd"][s].astype(np.float64).mean(axis=0)
    idle = (p["t"] >= -IDLE_S + 0.1) & (p["t"] <= -0.1)
    xcd_idle = float(p["xcd_w"][idle].mean())
    consts = {k: float(np.ravel(p["const_" + k])[0]) / 1024 if "const_" + k in p else float("nan")
              for k in ("UclkFrequency", "FclkFrequency")}
    pairs_on = sum(bool(on[a_] or on[b_]) for a_, b_ in PAIRS)
    return dict(cus=m["cus"], mask=m["mask"], xcds=int(on.sum()), total=int(on.sum()) * m["cus"], rep=m["rep"],
                pairs_on=pairs_on, pairs_full=sum(bool(on[a_] and on[b_]) for a_, b_ in PAIRS),
                xcd_w_per_pair=(q["xcd_w"] - xcd_idle) / pairs_on,
                us=sc.mean_between(r, a, b), clk_on=float(clk_x[on].mean()), clk_on_min=float(clk_x[on].min()),
                clk_off=float(clk_x[~on].mean()) if (~on).any() else float("nan"), clk_x=clk_x.tolist(),
                busy_x=busy_x.tolist(), socket_w=q["socket_w"], xcd_w=q["xcd_w"], hbm_w=q["hbm_w"],
                aid_w=float(p["aid_w"][s].mean()), ppt=q["ppt"], socket_c=q["socket_c"],
                dram_gbps=q["dram_gbps"], xcd_w_per_cu=(q["xcd_w"] - xcd_idle) / (on.sum() * m["cus"]),
                uclk=consts["UclkFrequency"], fclk=consts["FclkFrequency"])


def summary(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tags = sorted(f[:-5] for f in os.listdir(out) if f.startswith("c") and f.endswith(".json"))
    rows = [row(*tp.load(out, t)) for t in tags]
    json.dump(rows, open(os.path.join(out, "rows.json"), "w"), indent=1)
    key = lambda x: (x["cus"], x["mask"])
    groups = {}
    for x in rows:
        groups.setdefault(key(x), []).append(x)
    agg = []
    for (c, mask), xs in sorted(groups.items(), key=lambda kv: (kv[0][0], len(xcds_of(kv[0][1])), kv[0][1])):
        d = {k: float(np.mean([x[k] for x in xs])) for k in xs[0] if isinstance(xs[0][k], (int, float))}
        d.update(cus=c, mask=mask, xcds=xs[0]["xcds"], total=xs[0]["total"], runs=len(xs),
                 pairs_on=xs[0]["pairs_on"], pairs_full=xs[0]["pairs_full"],
                 clk_x=np.mean([x["clk_x"] for x in xs], axis=0), busy_x=np.mean([x["busy_x"] for x in xs], axis=0),
                 us_range=float(np.ptp([x["us"] for x in xs])))
        agg.append(d)

    L = ["# Per-XCD or socket-wide: the clock with the work packed onto fewer XCDs (`xcd_pack.py`)", "",
         "gemm_pb's kernel with an early return on XCDs outside a mask (HW_REG_XCC_ID): c CUs busy on each "
         "XCD in the mask, one 256x256x8192 tile each, the other XCDs idle. Per run: rotating per-tensor copies, "
         f"a 512 MiB flush read, a graph of at least 4 ms replayed back to back for {RUN_S:.0f} s with an event "
         f"after each, the 1 ms firmware sampler throughout. Steady state: {STEADY[0]:.0f} to {STEADY[1]:.0f} s. "
         f"Mean of {REPS} runs (shuffled). Pairs: XCDs (0,1), (2,3), (4,5), (6,7); a pair is active when "
         "either of its XCDs is, full when both are.", ""]
    hdr = ["CUs per XCD", "active XCDs", "active CUs", "pairs active (full)", "us per dispatch",
           "clock of active XCDs MHz (slowest)", "clock of idle XCDs MHz", "socket W", "XCD W", "AID W", "HBM W",
           "at PPT limit", "DRAM GB/s", "XCD W above idle per active pair"]
    L += sc.md_table(hdr, [[d["cus"], mask_label(d["mask"]), d["total"], f"{d['pairs_on']} ({d['pairs_full']})",
                            f"{d['us']:.1f}", f"{d['clk_on']:.0f} ({d['clk_on_min']:.0f})",
                            sc.fmt(d["clk_off"], ".0f"), f"{d['socket_w']:.0f}", f"{d['xcd_w']:.0f}",
                            f"{d['aid_w']:.0f}", f"{d['hbm_w']:.0f}", f"{d['ppt']:.2f}", f"{d['dram_gbps']:.0f}",
                            f"{d['xcd_w_per_pair']:.0f}"] for d in agg])
    L += ["", "Clock per XCD (MHz; * = in the mask). The firmware's busy reads 100% on every XCD in every run, "
          "the idle ones included (it counts an XCD as busy while a dispatch is in flight), so it cannot show "
          "which XCDs work; the kernel's check (exactly c x XCDs tiles written) does.", ""]
    L += sc.md_table(["CUs per XCD", "mask"] + [f"XCD {i}" for i in range(XCDS)],
                     [[d["cus"], mask_label(d["mask"])] +
                      [f"{d['clk_x'][i]:.0f}{'*' if d['mask'] >> i & 1 else ''}" for i in range(XCDS)] for d in agg])
    uc = sorted({round(x["uclk"]) for x in rows if np.isfinite(x["uclk"])})
    fc = sorted({round(x["fclk"]) for x in rows if np.isfinite(x["fclk"])})
    varied = sum(not np.isfinite(x["uclk"]) or not np.isfinite(x["fclk"]) for x in rows)
    L += ["", f"Memory clock (UCLK) in every run: {uc} MHz; fabric clock (FCLK): {fc} MHz; runs where either "
          f"changed during the run: {varied}.", ""]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    def layout(d):
        if d["pairs_full"] == 0:
            return "one XCD per pair (partner idle)"
        if d["pairs_full"] <= 2:
            return "1 or 2 full pairs"
        return "3 full pairs" if d["pairs_full"] == 3 else "all 8 XCDs"
    styles = {"one XCD per pair (partner idle)": ("C0", "o"), "1 or 2 full pairs": ("C1", "s"),
              "3 full pairs": ("C2", "^"), "all 8 XCDs": ("C3", "*")}
    fig, axs = plt.subplots(1, 3, figsize=(19, 6))
    for d in agg:
        col, mk = styles[layout(d)]
        kw = dict(color=col, marker=mk, ms=12 if mk == "*" else 7, ls="none", alpha=0.8)
        jitter = 1 + 0.035 * (math.log2(d["pairs_on"]) - 1)
        axs[0].plot(d["cus"] * jitter, d["clk_on"], **kw)
        axs[1].plot(d["xcd_w_per_pair"], d["clk_on"], **kw)
        axs[2].plot(d["total"], d["socket_w"], **kw)
    for a in axs[:2]:
        a.axhline(2400, color="k", ls="--", lw=0.8)
        a.set_ylabel("clock, mean of the active XCDs (MHz)")
    axs[0].set_xscale("log", base=2)
    axs[0].set_xticks(CUS, [str(c) for c in CUS])
    axs[0].set_xlabel("CUs busy per active XCD (points spread by number of active pairs)")
    axs[0].set_title("clock against load per XCD")
    axs[1].set_xlabel("XCD power above idle per active pair (W)")
    axs[1].set_title("clock against power per pair")
    axs[2].set_xscale("log", base=2)
    axs[2].set_xticks([4, 8, 16, 32, 64, 128, 256], ["4", "8", "16", "32", "64", "128", "256"])
    axs[2].axhline(1400, color="k", ls="--", lw=0.8)
    axs[2].set_xlabel("active CUs, all XCDs")
    axs[2].set_ylabel("socket power (W)")
    axs[2].set_title("socket power (dashed: the 1,400 W limit)")
    for a in axs:
        a.grid(alpha=0.3)
    from matplotlib.lines import Line2D
    axs[0].legend(handles=[Line2D([], [], color=c, marker=m, ls="none", label=k) for k, (c, m) in styles.items()],
                  fontsize=9, loc="lower left")
    fig.suptitle("gemm_pb's kernel on chosen XCDs: XCD pairs (0,1), (2,3), (4,5), (6,7) share a limit")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "pack.png"), dpi=110)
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
    ap.add_argument("--cus", type=int, nargs="+", default=CUS)
    ap.add_argument("--masks", type=lambda s: int(s, 16), nargs="+", default=MASKS, help="hex, e.g. 0f 55")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if not a.summary:
        sc.run_specs(__file__, specs(a.reps, a.run_s, a.cus, a.masks), a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
