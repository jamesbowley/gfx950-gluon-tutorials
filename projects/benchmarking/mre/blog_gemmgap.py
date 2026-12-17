"""Blog sweep, follow-up of blog_gapspin.py: GEMMs after a GPU-side gap, timed by their own stamps.

blog_gapspin.py timed bursts of 4 GEMMs after a spin-kernel gap by subtraction (time per burst and gap, minus
the spin timed alone), which blog_readgap.py showed is biased after gaps of 5 ms or more. Here every GEMM
times itself, as blog_readgap.py's reads do: each workgroup stamps its start and end on the GPU's constant
100 MHz clock (s_memrealtime), and a dispatch's duration is the latest end minus the earliest start. No
subtraction, no host, no trace. The kernel is AITER's gfx950 a16w16 kernel with the two stamps added
(timing_common/_gen/gemm_a16w16_stamped.py).

One process per target (gemm_pb, gemm_lp). Each tensor has its own separately allocated copies, by the
rotation rule (timing_common.rotation.copies); dispatch j uses copy j % n of each, one period per graph
replay, then one 512 MiB read after initialisation. Conditions:
  b2b            the period's GEMMs back to back
  g<t>_b4        bursts of 4 GEMMs, each burst after a spin on one workgroup lasting t (10 us to 20 ms)
  plain          the unpatched kernel on the same tensors, back to back, timed by events (what the stamps cost)
A sample is the stamps of the last of K replays queued back to back (K covers at least MIN_SAMPLE_MS), so the
host's copy of the stamps never idles the GPU before the GEMMs it measures. Conditions are interleaved in
ROUNDS shuffled rounds of BLOCK_S blocks after WARM_S of b2b.

    HIP_VISIBLE_DEVICES=5 python3 blog_gemmgap.py --target gemm_pb   # about 6 min -> results/blog/gemmgap/
    HIP_VISIBLE_DEVICES=5 python3 blog_gemmgap.py --target gemm_lp
    python3 blog_gemmgap.py --summary
"""

import argparse
import collections
import importlib.util
import json
import math
import os
import random
import sys
import time

import numpy as np

import blog_common as bc
import stop_common as sc

OUT = os.path.join(bc.ROOT, "gemmgap")
TARGETS = ["gemm_pb", "gemm_lp", "gemm_pb_bf16", "gemm_lp_bf16"]
BURST = 4
GAPS_US = dict(g10us=10.0, g100us=100.0, g1ms=1000.0, g5ms=5000.0, g20ms=20000.0)
ROUNDS = 4
BLOCK_S = 5.0
WARM_S = 120.0
SKIP_S = 0.5
MIN_SAMPLE_MS = 50.0
TICK_US = 0.01
GEN_NAME = "gemm_a16w16_stamped.py"

STAMP_HELPER = '''
@gluon.jit
def _stamp():
    return gl.inline_asm_elementwise("s_memrealtime $0\\ns_waitcnt lgkmcnt(0)", "=s", [], dtype=gl.int64,
                                     is_pure=False, pack=1)


'''


def stamped_module():
    """AITER's kernel with a pointer parameter st_ptr after EVEN_K: each workgroup stores its start and end
    stamps at st_ptr[2 pid] and st_ptr[2 pid + 1]."""
    from timing_common import hinted, kernels
    kernels._load_aiter_gemm()   # installs the aiter stubs the file's imports need
    src = open(kernels.AITER_GEMM).read()
    head = "@gluon.jit\ndef _gemm_a16w16_compute_bound_kernel("
    i = src.index(head)
    sig_end = "    EVEN_K: gl.constexpr,\n):"
    j = src.index(sig_end, i)
    src = src[:j] + "    EVEN_K: gl.constexpr,\n    st_ptr,\n):" + src[j + len(sig_end):]
    k = src.index("    pid_m, pid_n = _get_pids(", j)
    src = src[:k] + "    t0 = _stamp()\n" + src[k:]
    e = src.index("\n\n\nMFMA_SCHEDULE_HINT", k)
    src = (src[:e] + "\n    t1 = _stamp()\n    pid = gl.program_id(0)\n    gl.store(st_ptr + 2 * pid, t0)\n"
           "    gl.store(st_ptr + 2 * pid + 1, t1)" + src[e:])
    src = src[:i] + STAMP_HELPER.lstrip("\n") + src[i:]
    os.makedirs(hinted.GEN, exist_ok=True)
    path = os.path.join(hinted.GEN, GEN_NAME)
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("gemm_a16w16_stamped", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_ring(target, mod):
    """(stamped launchers, plain launchers, stamps tensor [period, programs, 2], info)."""
    import torch
    import triton
    from timing_common import kernels, rotation
    spec = sc.KERNELS[target]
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
            t[name].append(rotation.fill(name, s, dt, "randn") if name != "C"
                           else torch.empty(s, device="cuda", dtype=dt))
    grid = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    stamps = torch.zeros((period, grid, 2), device="cuda", dtype=torch.int64)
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
        if j == 0:
            check()
        plain.append(launch)
    # the stamped kernel computes the same product
    y0 = t["C"][0]
    y0.zero_()
    stamped[0]()
    torch.cuda.synchronize()
    ref = t["A"][0].float() @ t["B"][0].float().T
    err = (y0.float() - ref).abs().max().item()
    assert err <= 0.02 * ref.abs().max().item() + 0.5, err
    st = stamps[0].cpu().numpy()
    assert (st[:, 1] > st[:, 0]).all() and (st[:, 0] > 0).all(), "stamps not written"
    sc.flush_read()
    info = dict(target=target, label=spec["label"], dtype=str(dt), copies=counts, period=period, grid=grid,
                tensor_bytes={k: math.prod(s) * 2 for k, s in shapes.items()})
    return stamped, plain, stamps, t, info


def conditions():
    c = {"b2b": dict(gap_us=0, burst=0, stamped=True), "plain": dict(gap_us=0, burst=0, stamped=False)}
    c.update({name: dict(gap_us=us, burst=BURST, stamped=True) for name, us in GAPS_US.items()})
    return c


def run(target, bdf):
    import torch
    from blog_neighbours import spin_launch
    why = bc.busy(bdf)
    if why:
        raise SystemExit(f"GPU not idle: {why}")
    mod = stamped_module()
    stamped, plain, stamps, keep, info = build_ring(target, mod)
    period = info["period"]
    conds = conditions()
    spins, graphs = {}, {}
    for name, c in conds.items():
        seq, pos = [], []
        ls = stamped if c["stamped"] else plain
        for j in range(period):
            if c["burst"] and j % c["burst"] == 0:
                if c["gap_us"] not in spins:
                    spins[c["gap_us"]] = spin_launch(c["gap_us"])
                seq.append(spins[c["gap_us"]])
            seq.append(ls[j])
            pos.append(j % c["burst"] if c["burst"] else -1)
        for f in seq:
            f()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s), torch.cuda.graph(g):
            for f in seq:
                f()
        torch.cuda.synchronize()
        a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(3):
            g.replay()
        z.record()
        z.synchronize()
        rep_ms = a.elapsed_time(z) / 3
        graphs[name] = dict(graph=g, pos=pos, k=max(2, int(np.ceil(MIN_SAMPLE_MS / rep_ms))), replay_ms=rep_ms)
    tag = target
    samples = collections.defaultdict(list)     # name -> [(block, stamps [period, 2])]
    events = collections.defaultdict(list)      # name -> [(block, us per dispatch from the events)]
    blocks = []
    rng = random.Random(0)
    with sc.Recording(OUT, tag, bdf) as rec:
        time.sleep(bc.IDLE_S)
        g = graphs["b2b"]
        t_end = time.monotonic() + WARM_S
        while time.monotonic() < t_end:
            for _ in range(g["k"]):
                g["graph"].replay()
            torch.cuda.synchronize()
        a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for r in range(ROUNDS):
            order = list(conds)
            rng.shuffle(order)
            for name in order:
                gi = graphs[name]
                b = len(blocks)
                t0 = time.monotonic_ns()
                t_end = time.monotonic() + BLOCK_S
                n = 0
                while time.monotonic() < t_end:
                    a.record()
                    for _ in range(gi["k"]):
                        gi["graph"].replay()
                    z.record()
                    z.synchronize()
                    if time.monotonic_ns() - t0 > SKIP_S * 1e9:
                        events[name].append((b, a.elapsed_time(z) * 1e3 / (gi["k"] * period)))
                        if conds[name]["stamped"]:
                            st = stamps.cpu().numpy()
                            samples[name].append((b, np.stack([st[..., 0].min(axis=1), st[..., 1].max(axis=1)], axis=-1)))
                        n += 1
                blocks.append(dict(cond=name, round=r, t0_s=(t0 - rec.t_ref_ns) / 1e9,
                                   t1_s=(time.monotonic_ns() - rec.t_ref_ns) / 1e9, samples=n))
        time.sleep(bc.IDLE_S)
    p = sc.load_pm(os.path.join(OUT, tag + "_pm.npz"))
    for b in blocks:
        b.update({k: v for k, v in bc.pm_window(p, b["t0_s"] + SKIP_S, b["t1_s"]).items()
                  if k in ("socket_w", "clk_mhz", "ppt", "socket_c", "dram_gbps")})
    raw = {}
    for name in conds:
        if samples[name]:
            raw[name + "_block"] = np.array([b for b, _ in samples[name]], dtype=np.int32)
            raw[name + "_stamps"] = np.stack([s for _, s in samples[name]]).astype(np.int64)
        raw[name + "_ev_block"] = np.array([b for b, _ in events[name]], dtype=np.int32)
        raw[name + "_ev_us"] = np.array([u for _, u in events[name]])
    np.savez_compressed(os.path.join(OUT, tag + "_stamps.npz"), **raw)
    meta = dict(gpu=bc.gpu_identity(bdf), git=bc.git_state(), env=sc.environment(), ring=info, burst=BURST,
                rounds=ROUNDS, block_s=BLOCK_S, warm_s=WARM_S, skip_s=SKIP_S, min_sample_ms=MIN_SAMPLE_MS,
                conds={n: dict(c, pos=graphs[n]["pos"], k=graphs[n]["k"], replay_ms=graphs[n]["replay_ms"])
                       for n, c in conds.items()},
                blocks=blocks)
    sc.save_json(os.path.join(OUT, tag + ".json"), meta)


def analyse(tag):
    m = json.load(open(os.path.join(OUT, tag + ".json")))
    z = np.load(os.path.join(OUT, tag + "_stamps.npz"))
    blocks = m["blocks"]
    res = {}
    per_block = {}     # (cond, round) -> mean duration us (stamped) or event us (plain)
    for name, c in m["conds"].items():
        d = dict(gap_us=c["gap_us"], burst=c["burst"])
        if c["stamped"]:
            a, bl = z[name + "_stamps"], z[name + "_block"]
            dur = (a[..., 1] - a[..., 0]) * TICK_US                  # samples x period
            gap = (a[:, :, 0] - np.roll(a[:, :, 1], 1, axis=1)) * TICK_US
            pos = np.array(c["pos"])
            d.update(samples=int(len(a)), dur_us=float(dur.mean()))
            if c["burst"]:
                d["by_pos"] = [float(dur[:, pos == k].mean()) for k in range(c["burst"])]
                d["gap_before_burst_us"] = float(gap[:, pos == 0][:, 1:].mean()) if (pos == 0).sum() > 1 else float("nan")
                d["gap_within_burst_us"] = float(gap[:, pos > 0].mean())
            else:
                d["gap_within_burst_us"] = float(gap[:, 1:].mean())
            for b in set(bl.tolist()):
                per_block[(name, blocks[b]["round"])] = float(dur[bl == b].mean())
        ev, evb = z[name + "_ev_us"], z[name + "_ev_block"]
        d["event_us"] = float(ev.mean()) if len(ev) else float("nan")
        if not c["stamped"]:
            for b in set(evb.tolist()):
                per_block[(name, blocks[b]["round"])] = float(ev[evb == b].mean())
        bs = [b for b in blocks if b["cond"] == name]
        for f in ("clk_mhz", "socket_w", "ppt"):
            d[f] = float(np.nanmean([b.get(f, np.nan) for b in bs]))
        res[name] = d
    for name, d in res.items():
        diffs = [100 * (per_block[(name, r)] / per_block[("b2b", r)] - 1) for r in range(m["rounds"])
                 if (name, r) in per_block and ("b2b", r) in per_block]
        d["vs_b2b_pct"], d["vs_b2b_ci"] = bc._tci(diffs)
    return m, res


def summary():
    L = ["# GEMMs after a GPU-side gap, timed by their own stamps (MI355X)", "", __doc__.split("\n\n")[1], "",
         __doc__.split("\n\n")[2], "",
         "A GEMM's own duration: the latest end minus the earliest start of its workgroups on the 100 MHz clock. "
         "'vs b2b' is the mean over rounds of the paired difference against b2b in the same round, with its 95% "
         "interval; 'plain' is the unpatched kernel timed by events, against the stamped b2b's stamps. 'gap before "
         "burst': from the previous GEMM's end to the burst's first GEMM's start (spin plus hand-offs). Clock, power "
         "and PPT are the blocks' firmware means (GEMMs and gaps together).", ""]
    gs = {}
    for tag in TARGETS:
        if not os.path.exists(os.path.join(OUT, tag + ".json")):
            continue
        m, res = analyse(tag)
        ring = m["ring"]
        L += [f"## {tag}", "", f"{ring['label']}. {ring['grid']} workgroups; copies {ring['copies']}, period "
              f"{ring['period']}. Run on {m['gpu']['bdf']} (amd-smi {m['gpu']['amd_smi_index']}), {m['warm_s']:.0f} s "
              f"warm-up, {m['rounds']} rounds of {m['block_s']:.0f} s blocks.", ""]
        rows = []
        for name, d in res.items():
            base = res["b2b"]["dur_us"]
            pos = ", ".join(f"{100 * (x / base - 1):+.1f}" for x in d.get("by_pos", []))
            own = d.get("dur_us", d["event_us"])
            rows.append([name, f"{d['gap_us']:g}", d["burst"] or "", d.get("samples", ""), f"{own:.3f}",
                         f"{d['vs_b2b_pct']:+.2f} ({d['vs_b2b_ci']:.2f})", pos,
                         sc.fmt(d.get("gap_before_burst_us"), ".1f"), sc.fmt(d.get("gap_within_burst_us"), ".2f"),
                         f"{d['event_us']:.3f}", f"{d['clk_mhz']:.0f}", f"{d['socket_w']:.0f}", f"{d['ppt']:.2f}"])
        L += sc.md_table(["condition", "gap us", "burst", "samples", "own us", "vs b2b % (95%)",
                          "by position vs b2b %", "gap before burst us", "gap within burst us", "event us per dispatch",
                          "clock MHz", "socket W", "PPT"], rows) + [""]
        gs[tag] = res
    old = os.path.join(bc.ROOT, "gapspin", "summary.md")
    if gs and os.path.exists(old):
        L += ["For comparison, blog_gapspin.py's 'minus spin' values (subtraction, quick mode, 9 Dec) are in "
              "results/blog/gapspin/summary.md.", ""]
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def smoke(target="gemm_pb"):
    """Build target's ring, check the stamped kernel, and print one replay of b2b and of g5ms by the stamps."""
    import torch
    from blog_neighbours import spin_launch
    mod = stamped_module()
    stamped, plain, stamps, keep, info = build_ring(target, mod)
    print(info)
    for f in stamped:
        f()
    torch.cuda.synchronize()
    st = stamps.cpu().numpy()
    dur = (st[..., 1].max(axis=1) - st[..., 0].min(axis=1)) * TICK_US
    print("b2b eager, us per GEMM:", np.round(dur, 1))
    sp = spin_launch(5000.0)
    for j, f in enumerate(stamped):
        if j % BURST == 0:
            sp()
        f()
    torch.cuda.synchronize()
    st = stamps.cpu().numpy()
    dur = (st[..., 1].max(axis=1) - st[..., 0].min(axis=1)) * TICK_US
    print("bursts after 5 ms, us per GEMM:", np.round(dur, 1))


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=TARGETS)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", help="results directory under results/blog (default gemmgap)")
    a = ap.parse_args()
    if a.out:
        OUT = os.path.join(bc.ROOT, a.out)
    os.makedirs(OUT, exist_ok=True)
    if a.smoke:
        smoke(a.target or "gemm_pb")
        return
    if a.target:
        run(a.target, sc.visible_bdf())
    summary()


if __name__ == "__main__":
    main()
