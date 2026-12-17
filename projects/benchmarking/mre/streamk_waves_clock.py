"""Is the shader clock constant within one dispatch? (streamk_waves.py, from inside the kernel)

streamk_waves.py found that a data-parallel GEMM's partial last wave costs less than a full wave when the
chip is power-bound, and that one clock per dispatch (set by the share of CUs busy averaged over the
dispatch) predicts the times to 1-4%. AITER's a16w16 cost model instead gives every wave its own clock:
the full waves at the power limit, the partial last wave faster. The 1 ms firmware sampler cannot tell
the two apart (one dispatch is 150-550 us), so here every workgroup of the same kernel reads s_memtime
(shader-clock cycles of its XCD) and s_memrealtime (the constant 100 MHz clock) and its XCD
(HW_REG_XCC_ID), as in blog_clock_accuracy.py:

  waves     start and end stamps per workgroup (no change to the K loop). The kernel runs one workgroup
            per CU, so the workgroups that start before the first one ends are the first wave, the rest
            the next wave starts as they end, and so on: the clock of the first, middle and last wave per
            XCD. Tiles 256-640, randn and zeros.
  trace     also a stamp every STAMP_EVERY iterations of the K loop (one iteration = 2 K-steps of 64):
            the clock over time within a dispatch and across dispatch boundaries, 5 us bins per XCD.
  overhead  plain kernel against the stamped kernel (STAMP_EVERY 0, 1, 2, 4, 8) on the same tensors,
            alternating blocks.
  probe     the clock controller's response: a 256-tile and a 16-tile dispatch alternating (alt), and
            blocks of about 4 ms of each (block).

Each run: rotating inputs (timing_common.rotation's per-tensor copies), a 512 MiB flush read, one graph
holding one period of the ring (every dispatch writes its own stamp slot), WARM_S of back-to-back replays,
then MEASURE_S with the 1 ms firmware sampler: batches of about BATCH_MS of replays, the stamps of each
batch's last replay copied to the host after it.

    HIP_VISIBLE_DEVICES=0 python3 streamk_waves_clock.py overhead          # ~6 min
    HIP_VISIBLE_DEVICES=0 python3 streamk_waves_clock.py waves             # ~12 min
    HIP_VISIBLE_DEVICES=0 python3 streamk_waves_clock.py trace --stamp-every 4
    HIP_VISIBLE_DEVICES=0 python3 streamk_waves_clock.py probe --stamp-every 4
    python3 streamk_waves_clock.py summary                                 # -> results/stop/streamk_waves_clock/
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

import blog_clock_accuracy as bca
import stop_common as sc

OUT = os.path.join(sc.RESULTS, "streamk_waves_clock")
GEN_NAME = "gemm_a16w16_waves_clock.py"
COST_MODEL = os.path.join(os.environ.get("AITER_REPO", os.path.join(sc.HERE, "../../../../aiter")),
                          "aiter/ops/triton/_gluon_kernels/gfx950/gemm/basic/gemm_a16w16_streamk_cost_model.py")
K = 8192
M = 4096
CUS = 256
BK = 64
ITERS = len(range(0, K // BK - 2, 2))  # iterations of the K loop (one K-pair each)
FILLS = ("randn", "zeros")
WAVE_TILES = (256, 272, 320, 384, 448, 512, 528, 640)
TRACE_TILES = (256, 272, 384, 528)
OVERHEAD_TILES = (256, 272)
OVERHEAD_EVERY = (0, 1, 2, 4, 8)
PROBE_SMALL = 16
PROBE = dict(alt=(1, 1, 16), block=(21, 28, 1))  # (256-tile dispatches, 16-tile dispatches, repeats) per replay
REPS = 2
WARM_S = 5.0
MEASURE_S = 5.0
IDLE_S = 1.0
BATCH_MS = 100.0
BIN = 500  # ticks of the 100 MHz clock: 5 us bins
HEAD = 6   # stamp words per workgroup before the loop stamps: memtime start, realtime start, end, end, xcc, unused

PAIR_HELPER = '''
@gluon.jit
def _clk_pair():
    return gl.inline_asm_elementwise("s_memtime $0\\ns_memrealtime $1\\ns_waitcnt lgkmcnt(0)", "=s,=s", [],
                                     dtype=(gl.int64, gl.int64), is_pure=False, pack=1)


'''

LOOP_HEAD = "    for k in range(0, iterMax - 2, 2):\n"
LOOP_STAMP = (
    "        if STAMP_EVERY > 0:\n"
    "            if (k // 2) % STAMP_EVERY == 0:\n"
    "                cl, rl = _clk_pair()\n"
    f"                sl = st_ptr + NW * gl.program_id(0) + {HEAD} + 2 * ((k // 2) // STAMP_EVERY)\n"
    "                gl.store(sl, cl)\n"
    "                gl.store(sl + 1, rl)\n"
)


def n_slots(every):
    return math.ceil(ITERS / every) if every else 0


# ---------------------------------------------------------------------------------------
# the stamped kernel
# ---------------------------------------------------------------------------------------
def stamped_module():
    """AITER's kernel with st_ptr, STAMP_EVERY and NW after EVEN_K. Workgroup pid writes NW int64 words at
    st_ptr[NW pid]: the HEAD words of blog_clock_accuracy, then (s_memtime, s_memrealtime) at the start of
    every STAMP_EVERY-th K-loop iteration."""
    from timing_common import hinted, kernels
    kernels._load_aiter_gemm()
    src = open(kernels.AITER_GEMM).read()
    head = "@gluon.jit\ndef _gemm_a16w16_compute_bound_kernel("
    i = src.index(head)
    sig_end = "    EVEN_K: gl.constexpr,\n):"
    j = src.index(sig_end, i)
    src = (src[:j] + "    EVEN_K: gl.constexpr,\n    st_ptr,\n    STAMP_EVERY: gl.constexpr,\n    NW: gl.constexpr,\n):"
           + src[j + len(sig_end):])
    k = src.index("    pid_m, pid_n = _get_pids(", j)
    src = src[:k] + "    c0 = _clk_start_memtime()\n    r0 = _clk_realtime()\n" + src[k:]
    lp = src.index(LOOP_HEAD, k) + len(LOOP_HEAD)
    src = src[:lp] + LOOP_STAMP + src[lp:]
    e = src.index("\n\n\nMFMA_SCHEDULE_HINT", lp)
    src = (src[:e] + "\n    c1 = _clk_end_memtime()\n    r1 = _clk_realtime()\n    xcc = _clk_xcc()\n"
           "    pid = gl.program_id(0)\n    gl.store(st_ptr + NW * pid, c0)\n    gl.store(st_ptr + NW * pid + 1, r0)\n"
           "    gl.store(st_ptr + NW * pid + 2, c1)\n    gl.store(st_ptr + NW * pid + 3, r1)\n"
           "    gl.store(st_ptr + NW * pid + 4, xcc.to(gl.int64))" + src[e:])
    src = src[:i] + bca.STAMP_HELPERS.lstrip("\n") + PAIR_HELPER + src[i:]
    os.makedirs(hinted.GEN, exist_ok=True)
    path = os.path.join(hinted.GEN, GEN_NAME)
    if not os.path.exists(path) or open(path).read() != src:
        with open(path, "w") as f:
            f.write(src)
    spec = importlib.util.spec_from_file_location("gemm_a16w16_waves_clock", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def build(tiles, fill, mod, everys, seed=0):
    """Rotating inputs of the T-tile GEMM (M = 4096, N = 16 T) and, on the same tensors, one period of
    launchers per STAMP_EVERY in everys and of the plain kernel. Returns dict(stamped={every: launchers},
    stamps={every: int64 [period, grid, NW]}, plain=launchers, period, grid, tensors)."""
    import torch
    from timing_common import kernels, ring_rule, rotation
    N = 16 * tiles
    shapes = rotation.tensors_of(dict(kind="gemm", M=M, N=N, K=K))
    counts = {k: rotation.copies(math.prod(s) * 2) for k, (s, _, _) in shapes.items()}
    made = {k: 0 for k in shapes}

    def alloc(name):
        shape, dtype, filled = shapes[name]
        torch.manual_seed(1_000_003 * seed + 1009 * list(shapes).index(name) + made[name])
        made[name] += 1
        return rotation.fill(name, shape, dtype, fill) if filled else torch.empty(shape, device="cuda", dtype=dtype)

    grid = (M // 256) * (N // 256)
    period = max(counts.values())
    stamps = {e: torch.zeros((period, grid, HEAD + 2 * n_slots(e)), device="cuda", dtype=torch.int64) for e in everys}
    kern = mod._gemm_a16w16_compute_bound_kernel
    kw = dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=mod.BLOCK_K, GRID_MN=grid, NUM_XCDS=mod.NUM_XCDS,
              GROUP_SIZE_M=mod.GROUP_SIZE_M, ADD_BIAS=False, EVEN_M=True, EVEN_N=True, EVEN_K=True,
              num_warps=mod.NUM_WARPS, schedule_hint=mod.schedule_hint())
    assert mod.BLOCK_K == BK
    stamped = {e: [] for e in everys}
    plain = []

    def make_launch(t):
        x, w, y = t["A"], t["B"], t["C"]
        b = w.T
        args = (x, b, y, None, M, N, K, x.stride(0), x.stride(1), b.stride(0), b.stride(1), y.stride(0), y.stride(1))
        j = len(plain)
        for e in everys:
            st = stamps[e][j]
            stamped[e].append(lambda args=args, st=st, e=e: kern[(grid, 1)](
                *args, st_ptr=st, STAMP_EVERY=e, NW=st.shape[1], **kw))
        launch, _, _ = kernels.make_skinny(K, M=M, N=N, tile=(256, 256), x=x, w=w, y=y)
        plain.append(launch)
        return None

    _, copies = ring_rule.build(counts, alloc, make_launch)
    x0, w0, y0 = copies["A"][0], copies["B"][0], copies["C"][0]
    ref = x0.float() @ w0.float().T
    for e in everys:
        y0.fill_(float("nan"))
        stamped[e][0]()
        torch.cuda.synchronize()
        err = (y0.float() - ref).abs().max().item()
        assert err <= 0.02 * ref.abs().max().item() + 0.5, (e, err)
        st = stamps[e][0].cpu().numpy()
        assert (st[:, 2] > st[:, 0]).all() and (st[:, 3] > st[:, 1]).all(), "stamps not written"
        assert set(np.unique(st[:, 4])) <= set(range(8)), np.unique(st[:, 4])
        if e:
            loop = st[:, HEAD:].reshape(grid, -1, 2)
            assert (np.diff(loop[:, :, 1], axis=1) > 0).all() and (loop[:, 0, 1] >= st[:, 1]).all() \
                and (loop[:, -1, 1] <= st[:, 3]).all(), "loop stamps out of order"
    return dict(stamped=stamped, stamps=stamps, plain=plain, period=period, grid=grid, tensors=copies)


# ---------------------------------------------------------------------------------------
# reductions of one dispatch's stamps [grid, NW]
# ---------------------------------------------------------------------------------------
def wave_of(st):
    """Wave index of every workgroup: wave k is the workgroups, of those not in an earlier wave, that start
    before the first of them ends (one workgroup per CU)."""
    wave = np.full(len(st), -1)
    k = 0
    while (wave < 0).any():
        rest = wave < 0
        wave[rest & (st[:, 1] < st[rest, 3].min())] = k
        k += 1
    return wave


def reduce_dispatch(st):
    """(start tick, end tick, cycles [3, 8], ticks [3, 8], workgroups [3, 8]) per XCD for the first wave,
    the middle waves (neither first nor last) and the last wave (empty for a single wave)."""
    dc = (st[:, 2] - st[:, 0]).astype(np.float64)
    dr = (st[:, 3] - st[:, 1]).astype(np.float64)
    wave = wave_of(st)
    last = wave.max()
    xcc = st[:, 4]
    cyc, tck, n = np.zeros((3, 8)), np.zeros((3, 8)), np.zeros((3, 8))
    groups = (wave == 0, (wave > 0) & (wave < last), (wave == last) & (last > 0))
    for w, m in enumerate(groups):
        cyc[w] = np.bincount(xcc[m], weights=dc[m], minlength=8)
        tck[w] = np.bincount(xcc[m], weights=dr[m], minlength=8)
        n[w] = np.bincount(xcc[m], minlength=8)
    return int(st[:, 1].min()), int(st[:, 3].max()), cyc, tck, n


def intervals(st):
    """The stamped intervals of every workgroup: (start tick, end tick, cycles, xcc), from its start
    stamp through its loop stamps to its end stamp."""
    c = np.concatenate([st[:, :1], st[:, HEAD::2], st[:, 2:3]], axis=1)
    r = np.concatenate([st[:, 1:2], st[:, HEAD + 1::2], st[:, 3:4]], axis=1)
    xcc = np.repeat(st[:, 4:5], c.shape[1] - 1, axis=1)
    return r[:, :-1].ravel(), r[:, 1:].ravel(), np.diff(c, axis=1).ravel().astype(np.float64), xcc.ravel()


def add_bins(cyc, tck, a, b, dc, xcc):
    """Spread each interval [a, b) (ticks, relative) over BIN-wide bins in proportion to its overlap."""
    nb = cyc.shape[0]
    rate = dc / np.maximum(b - a, 1)
    first = a // BIN
    span = int(((b - 1) // BIN - first).max()) + 1
    for k in range(span):
        i = first + k
        ov = np.minimum(b, (i + 1) * BIN) - np.maximum(a, i * BIN)
        m = (ov > 0) & (i >= 0) & (i < nb)
        np.add.at(tck, (i[m], xcc[m]), ov[m])
        np.add.at(cyc, (i[m], xcc[m]), rate[m] * ov[m])


# ---------------------------------------------------------------------------------------
# runs (one process each)
# ---------------------------------------------------------------------------------------
def spec_list(mode, reps, every):
    out = []
    for rep in range(reps):
        if mode == "waves":
            block = [dict(tag=f"waves_{f}_t{T}_r{rep}", mode=mode, tiles=T, fill=f, rep=rep, every=0)
                     for f in FILLS for T in WAVE_TILES]
        elif mode == "trace":
            block = [dict(tag=f"trace_{f}_t{T}_s{every}_r{rep}", mode=mode, tiles=T, fill=f, rep=rep, every=every)
                     for f in FILLS for T in TRACE_TILES]
        else:
            block = [dict(tag=f"probe_{f}_{p}_s{every}_r{rep}", mode=mode, pattern=p, fill=f, rep=rep, every=every)
                     for f in FILLS for p in PROBE]
        random.Random(613 + rep + 7 * len(mode)).shuffle(block)
        out += block
    return out


def worker(spec):
    import torch
    out, tag, e = spec["out"], spec["tag"], spec["every"]
    mod = stamped_module()
    if spec["mode"] == "probe":
        big = build(CUS, spec["fill"], mod, (e,), seed=spec["rep"])
        small = build(PROBE_SMALL, spec["fill"], mod, (e,), seed=spec["rep"] + 100)
        na, nb, rep = PROBE[spec["pattern"]]
        order = [(r, j * n + i) for j in range(rep) for r, n in ((0, na), (1, nb)) for i in range(n)]
        assert all(j < (big, small)[r]["period"] for r, j in order)
        rings = (big, small)
    else:
        big = build(spec["tiles"], spec["fill"], mod, (e,), seed=spec["rep"])
        rings = (big,)
        order = [(0, j) for j in range(big["period"])]
    seq = [rings[r]["stamped"][e][j] for r, j in order]
    sc.flush_read()
    g = bca.capture(seq)
    t0 = time.monotonic()
    g.replay()
    torch.cuda.synchronize()
    replay_ms = (time.monotonic() - t0) * 1e3
    batch = max(1, math.ceil(BATCH_MS / max(replay_ms, 0.1)))
    end = time.monotonic() + WARM_S
    while time.monotonic() < end:
        for _ in range(batch):
            g.replay()
        torch.cuda.synchronize()

    bufs = [[torch.empty(r["stamps"][e].shape, dtype=torch.int64, pin_memory=True) for r in rings] for _ in range(3)]
    D = len(order)
    rec = dict(r0=[], r1=[], cyc=[], tck=[], nwg=[], batch_us=[])
    fold_nb, cont_nb = 1, 1
    fold = cont = None
    samples = 0

    def take(bs, us):
        nonlocal fold, cont, fold_nb, cont_nb, samples
        sts = [bs[r][j].numpy() for r, j in order]
        red = [reduce_dispatch(st) for st in sts]
        rec["r0"].append([x[0] for x in red])
        rec["r1"].append([x[1] for x in red])
        rec["cyc"].append(np.stack([x[2] for x in red]))
        rec["tck"].append(np.stack([x[3] for x in red]))
        rec["nwg"].append(np.stack([x[4] for x in red]))
        rec["batch_us"].append(us)
        samples += 1
        if not e:
            return
        t_start = red[0][0]
        if fold is None:
            fold_nb = int(max(x[1] - x[0] for x in red) * 1.25 / BIN) + 2
            cont_nb = int((red[-1][1] - t_start) * 1.1 / BIN) + 2
            fold = (np.zeros((fold_nb, 8)), np.zeros((fold_nb, 8)))
            cont = (np.zeros((cont_nb, 8)), np.zeros((cont_nb, 8)))
        for st, x in zip(sts, red):
            a, b, dc, xcc = intervals(st)
            add_bins(*fold, a - x[0], b - x[0], dc, xcc)
            add_bins(*cont, a - t_start, b - t_start, dc, xcc)

    with sc.Recording(out, tag, spec["bdf"]) as rc:
        time.sleep(IDLE_S)
        for _ in range(batch):
            g.replay()
        torch.cuda.synchronize()
        t_meas0 = time.monotonic_ns()
        pending = collections.deque()
        k = 0
        end = time.monotonic() + MEASURE_S
        while time.monotonic() < end:
            a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(batch):
                g.replay()
            z.record()
            bs = bufs[k % 3]
            for r, buf in zip(rings, bs):
                buf.copy_(r["stamps"][e], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            pending.append((ev, a, z, bs))
            k += 1
            if len(pending) >= 2:
                ev0, a0, z0, bs0 = pending.popleft()
                ev0.synchronize()
                take(bs0, a0.elapsed_time(z0) * 1e3 / (batch * D))
        for ev0, a0, z0, bs0 in pending:
            ev0.synchronize()
            take(bs0, a0.elapsed_time(z0) * 1e3 / (batch * D))
        t_meas1 = time.monotonic_ns()
        time.sleep(IDLE_S)
    t_ref = rc.t_ref_ns
    arrays = {k_: np.asarray(v) for k_, v in rec.items()}
    if fold is not None:
        arrays.update(fold_cyc=fold[0], fold_tck=fold[1], cont_cyc=cont[0], cont_tck=cont[1])
    if e:
        raw = [bufs[(k - 1) % 3][r][j].numpy() for r, j in order[:8]]
        arrays.update(raw=np.concatenate(raw), raw_disp=np.repeat(np.arange(len(raw)), [len(x) for x in raw]))
    np.savez_compressed(os.path.join(out, tag + "_data.npz"), **arrays)
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, order=order, replay_ms=replay_ms, batch=batch, samples=samples, dispatches=D,
                      grid=[r["grid"] for r in rings], period=[r["period"] for r in rings], bin_ticks=BIN,
                      meas_s=[(t_meas0 - t_ref) / 1e9, (t_meas1 - t_ref) / 1e9], env=sc.environment()))


def describe(m):
    return f"{m['samples']} samples of {m['dispatches']} dispatches, batch {m['batch']}"


# ---------------------------------------------------------------------------------------
# overhead (one process)
# ---------------------------------------------------------------------------------------
def overhead(out, blocks=6, block_s=2.0, warm_s=20.0):
    """us per dispatch of the plain kernel and of the stamped kernel at each STAMP_EVERY, on the same
    tensors: graphs of one ring period, events per replay, blocks in rotating order."""
    import torch
    os.makedirs(out, exist_ok=True)
    mod = stamped_module()
    res = {}
    for T in OVERHEAD_TILES:
        r = build(T, "randn", mod, OVERHEAD_EVERY)
        sc.flush_read()
        graphs = dict(plain=bca.capture(r["plain"]), **{f"s{e}": bca.capture(r["stamped"][e]) for e in OVERHEAD_EVERY})
        names = list(graphs)
        end = time.monotonic() + warm_s
        while time.monotonic() < end:
            for g in graphs.values():
                g.replay()
        torch.cuda.synchronize()
        per = {n: [] for n in names}
        for b in range(blocks):
            for n in names[b % len(names):] + names[:b % len(names)]:
                us = []
                end = time.monotonic() + block_s
                while time.monotonic() < end:
                    a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    graphs[n].replay()
                    z.record()
                    z.synchronize()
                    us.append(a.elapsed_time(z) * 1e3 / r["period"])
                per[n].append(float(np.mean(us[3:])))
        p = np.array(per["plain"])
        res[T] = dict(plain_us=float(p.mean()), blocks=blocks, block_s=block_s)
        for e in OVERHEAD_EVERY:
            s = np.array(per[f"s{e}"])
            d = 100 * (s / p - 1)
            res[T][f"s{e}"] = dict(us=float(s.mean()), pct=float(d.mean()),
                                   pct_ci=float(1.96 * d.std(ddof=1) / math.sqrt(len(d))), slots=n_slots(e))
            print(f"overhead {T} tiles, STAMP_EVERY {e}: {s.mean():.2f} us against {p.mean():.2f} us, {d.mean():+.2f}%",
                  flush=True)
        del graphs, r
        torch.cuda.empty_cache()
    sc.save_json(os.path.join(out, "overhead.json"), dict(res=res, env=sc.environment()))


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def load(out, tag):
    m = json.load(open(os.path.join(out, tag + ".json")))
    z = dict(np.load(os.path.join(out, tag + "_data.npz")))
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    q = sc.pm_between(p, *m["meas_s"])
    q["clk_x"] = p["clk_mhz"][(p["t_s"] >= m["meas_s"][0]) & (p["t_s"] <= m["meas_s"][1])].mean(axis=0)
    return m, z, q


def mhz(cyc, tck):
    with np.errstate(all="ignore"):
        return cyc / tck * 100.0


def wave_row(m, z, q):
    """Clocks of one waves/trace run, summed over all sampled dispatches, per XCD and wave group (first, middle,
    last). time: the clock averaged over the dispatch's time rather than over its workgroups (each wave group
    weighted by its mean workgroup duration times its number of waves), comparable with the firmware's."""
    cyc, tck, n = (z[k].sum(axis=(0, 1)) for k in ("cyc", "tck", "nwg"))  # [3, 8]
    f = mhz(cyc, tck)
    waves = math.ceil(m["tiles"] / CUS)
    nw = np.array([1, max(waves - 2, 0), 1 if waves > 1 else 0])[:, None]
    with np.errstate(all="ignore"):
        per_c, per_t = np.nan_to_num(cyc / n) * nw, np.nan_to_num(tck / n) * nw
    time_f = mhz(per_c.sum(axis=0), per_t.sum(axis=0))
    has = tck[2].any()
    with np.errstate(all="ignore"):
        wg_cyc, wg_us = cyc.sum(axis=1) / n.sum(axis=1), tck.sum(axis=1) / n.sum(axis=1) * 0.01  # [3]
    ratio = f[2] / f[0]
    nan = float("nan")
    return dict(tiles=m["tiles"], fill=m["fill"], every=m["every"], rep=m["rep"], us=float(np.mean(z["batch_us"])),
                span_us=float((z["r1"] - z["r0"]).mean() * 0.01),
                first=float(np.nanmean(f[0])), first_slow=float(np.nanmin(f[0])),
                middle=float(np.nanmean(f[1])) if tck[1].any() else nan,
                last=float(np.nanmean(f[2])) if has else nan, last_slow=float(np.nanmin(f[2])) if has else nan,
                ratio=float(np.nanmean(ratio)) if has else nan, ratio_min=float(np.nanmin(ratio)) if has else nan,
                ratio_max=float(np.nanmax(ratio)) if has else nan,
                time=float(time_f.mean()), fw=float(q["clk_x"].mean()), fw_slow=float(q["clk_x"].min()),
                socket_w=q["socket_w"], ppt=q["ppt"], f_first_x=f[0].tolist(), f_last_x=f[2].tolist(),
                first_kcyc=float(wg_cyc[0] / 1e3), first_wg_us=float(wg_us[0]),
                last_kcyc=float(wg_cyc[2] / 1e3) if has else nan, last_wg_us=float(wg_us[2]) if has else nan)


def cost_model_phases(tiles):
    """AITER's cost model for this sweep's dp kernel: ((us, MHz) of a full wave, (us, MHz) of the last wave,
    predicted us per dispatch), or None without the cost model file."""
    try:
        s = importlib.util.spec_from_file_location("a16w16_cost_model", COST_MODEL)
        cm = importlib.util.module_from_spec(s)
        s.loader.exec_module(cm)
    except (OSError, FileNotFoundError):
        return None
    N = 16 * tiles
    pairs = K / 128.0

    def one(n):
        hbm = cm.hbm_bytes(n, M, N, K, 256, 256)
        cyc, f = cm.phase(pairs, 256, 256, 64, 0, n / CUS, hbm, CUS)
        return cm.k_loop_us(pairs, cyc, f, hbm) + cm.per_tile_us(cyc, f), f * 1e3

    tail = tiles % CUS if tiles >= CUS else tiles
    full = one(CUS)
    last = one(tail) if tail else full
    total = cm.predict_us(M, N, K, cm.Cand(kind="sk", bm=256, bn=256, policy="dp"))
    return full, last, total


def cost_model_clocks(tiles):
    """(full-wave, last-wave) clock in MHz of AITER's cost model for this sweep's dp kernel."""
    p = cost_model_phases(tiles)
    return (p[0][1], p[1][1]) if p else (float("nan"), float("nan"))


def fold_profile(z):
    """Clock (MHz, mean over XCDs weighted by ticks) and busy workgroups per 5 us bin from the dispatch start."""
    cyc, tck = z["fold_cyc"], z["fold_tck"]
    n = len(z["r0"]) * z["r0"].shape[1]
    t = (np.arange(len(cyc)) + 0.5) * BIN * 0.01
    with np.errstate(all="ignore"):
        f = cyc.sum(axis=1) / tck.sum(axis=1) * 100.0
    busy = tck.sum(axis=1) / BIN / n
    return t, f, busy, mhz(cyc, tck)


def phase_clocks(t, f, busy, tiles):
    """From a folded profile: the clock in the interior of the first wave (busy >= 0.95 x its peak, 10 us in
    from either edge), the settled last-wave clock (median over the second half of the bins where at most
    the last wave's workgroups are busy), and the time from the first of those bins until the clock has moved
    half of the way from the first-wave clock to the settled last-wave clock."""
    ok = np.isfinite(f) & (busy > 0.5)
    peak = busy[ok].max()
    full = ok & (busy >= 0.95 * peak)
    idx = np.where(full)[0]
    first_end = idx[0]
    while first_end + 1 < len(full) and full[first_end + 1]:
        first_end += 1
    sl = slice(idx[0] + 2, first_end - 1)
    f_first = float(np.average(f[sl], weights=busy[sl])) if first_end - idx[0] > 4 else float("nan")
    tail = tiles % CUS
    if tiles <= CUS or not tail:
        return f_first, float("nan"), float("nan")
    last = ok & (busy <= tail + 1) & (np.arange(len(f)) > first_end)
    li = np.where(last)[0]
    if len(li) < 5:
        return f_first, float("nan"), float("nan")
    li = li[:-2]
    f_last = float(np.median(f[li[len(li) // 2:]]))
    half = float("nan")
    if abs(f_last - f_first) > 5:
        above = np.where((f[li] - f_first) / (f_last - f_first) >= 0.5)[0]
        if len(above):
            half = float(t[li[above[0]]] - t[li[0]])
    return f_first, f_last, half


FINDINGS = """## Findings (runs of 2026-12-14, MI355X 0000:05:00.0)

**Takeaway:** the clock is **not** constant within a dispatch. It follows the number of busy CUs within one 5 us
bin, so AITER's cost model is right to give each wave its own clock. Its `dp` over-prediction comes from its
cycles, not its clock.

- **The clock changes at each wave.** With randn inputs, the first wave of a 272-tile dispatch runs at 1720 MHz
  and its 16-workgroup last wave at 2393 MHz (1.40x). At 384 tiles the step is 1722 to 2107 MHz. With two full
  waves (512 tiles) both waves run at about 1645 MHz (1.00x, the control).
- **The change is immediate.** The loop-stamp traces show the clock dropping to its full-wave value within the
  first 5 us of every dispatch and rising to the last-wave value within 5 us of the first wave draining.
  Consecutive dispatches make a square wave (trace_272.png).
- **The firmware's 1 ms clock is the time average of these per-wave clocks.** The stamps' time-weighted clock
  is within 1-2% of the firmware's, which is why the 1 ms sampler could not tell the two apart.
- **Two controllers set the clock.**
  - A fast limiter (microseconds) sets it from the busy CUs and how much the inputs toggle: about 1720 MHz with
    256 CUs busy on randn, 2260-2380 MHz on zeros, up to the 2.39-2.43 GHz cap with few CUs busy.
  - The 1400 W power controller (milliseconds) acts on the average power. In about 4 ms blocks of full waves it
    pulls the clock from 1720 down to about 1400 MHz within 1.5 ms. After the switch to 16-tile dispatches
    the clock jumps to about 1800 MHz at once and takes about 2 ms more to reach 2390 MHz (probe.png). Back-to-back
    256-tile dispatches settle at 1649 MHz with the power limit engaged; partial last waves keep the average power
    lower (at the limit 2-26% of the time at 272, 320 and 528 tiles), so mostly only the fast limiter acts.
- **The cost model's per-wave clocks are close; its cycles are not.**
  - Clock, randn: within 0-7% of measured for the full waves (1743-1772 against 1649-1726 MHz) and the last waves
    (2392 against 2393 MHz at 272 tiles, 2154 against 2107 MHz at 384). It is furthest off (7%) where the power
    limit is engaged (448 and 640 tiles), because it applies the limit per wave, not to the average power.
  - Cycles: the model's cycles per workgroup are 12-16% **higher** than measured in every wave (for example 337
    against 294 thousand). In a single wave that is mostly hidden: the model's clock is also 7% high, and the
    dispatch has about 10 us of workgroup skew the model does not have (186.9 us against a mean workgroup of 177.2
    us). With two or three waves the excess adds up: `dp` is predicted 7-8% long at 272-384 tiles.
- **Not modelled: power that depends on the data.** With zeros the full waves run at 2258-2380 MHz, against the
  model's 1743-1772 MHz (27-37% higher).

**For the cost model** (a separate change in aiter):
1. Keep the per-wave (per-phase) clock.
2. Apply the 1400 W limit to the average power over the dispatch, and the fast cap (the `h`, `load0` term) to
   each wave.
3. Look at the cycles (`c`, `s0`) and at a per-dispatch skew term, so that `dp`'s error stops growing with the
   number of waves.
4. Data-dependent power stays out of scope; the README should say the clock law assumes randn-like inputs.
"""


def summary(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tags = sorted(f[:-5] for f in os.listdir(out) if f.endswith(".json") and f[:-5].split("_")[0] in
                  ("waves", "trace", "probe"))
    runs = {t: load(out, t) for t in tags}
    L = ["# Is the clock constant within a dispatch? (`streamk_waves_clock.py`)", ""]
    L += ["AITER's gemm_pb kernel (256x256 tile, K = 8192) at M = 4096, N = 16 T, as in `streamk_waves.py`. Every "
          "workgroup reads s_memtime (its XCD's shader-clock cycles) and s_memrealtime (the 100 MHz clock) at its start "
          "and after its last stores, and its XCD (HW_REG_XCC_ID). A clock is cycles over 10 ns ticks, summed over the "
          "workgroups and sampled dispatches it covers. First wave: the workgroups that start before the first one ends "
          f"(one workgroup per CU). Per run: {WARM_S:.0f} s warm, then {MEASURE_S:.0f} s of back-to-back replays, the "
          f"stamps of the last replay of every ~{BATCH_MS:.0f} ms batch.", ""]
    L += FINDINGS.splitlines() + [""]

    ov_path = os.path.join(out, "overhead.json")
    if os.path.exists(ov_path):
        ov = json.load(open(ov_path))["res"]
        L += ["## What the stamps cost", "",
              "Stamped kernel against the plain kernel on the same tensors (randn), events per replay, blocks in rotating "
              "order; ± is a 95% interval over the blocks. STAMP_EVERY 0: start and end stamps only.", ""]
        rows = []
        for T, o in ov.items():
            for e in OVERHEAD_EVERY:
                s = o[f"s{e}"]
                rows.append([T, e, s["slots"], f"{o['plain_us']:.2f}", f"{s['us']:.2f}", f"{s['pct']:+.2f} ± {s['pct_ci']:.2f}"])
        L += sc.md_table(["tiles", "STAMP_EVERY", "loop stamps per workgroup", "plain us", "stamped us",
                          "stamped vs plain %"], rows) + [""]

    wr = [wave_row(*runs[t]) for t in tags if t.startswith("waves_")]
    if wr:
        agg = collections.defaultdict(list)
        for x in wr:
            agg[(x["fill"], x["tiles"])].append(x)
        mean = lambda f, T, k: float(np.mean([x[k] for x in agg[(f, T)]]))
        L += ["## The clock of each wave (start and end stamps)", "",
              "First / middle / last: the clock of the workgroups of the first wave, the middle wave (3 waves only) and "
              "the last wave, mean over the eight XCDs (slowest XCD in brackets). Last / first: the ratio per XCD, mean "
              "(range). Time-weighted: the clock averaged over the dispatch's time (each wave weighted by its duration), "
              "the quantity the firmware averages. Firmware: the 1 ms metrics table over the same seconds. Cost model: "
              "AITER's a16w16 cost model's clocks for the full waves and the last wave of this dp kernel (it gives each "
              f"phase its own clock). Mean of {REPS} runs.", ""]
        for f in FILLS:
            Ts = sorted(T for (ff, T) in agg if ff == f)
            if not Ts:
                continue
            rows = []
            for T in Ts:
                cmf, cml = cost_model_clocks(T)
                multi = T > CUS
                rows.append([T, math.ceil(T / CUS), f"{mean(f, T, 'us'):.1f}",
                             f"{mean(f, T, 'first'):.0f} ({mean(f, T, 'first_slow'):.0f})",
                             f"{mean(f, T, 'middle'):.0f}" if T > 2 * CUS else "-",
                             f"{mean(f, T, 'last'):.0f} ({mean(f, T, 'last_slow'):.0f})" if multi else "-",
                             f"{mean(f, T, 'ratio'):.3f} ({mean(f, T, 'ratio_min'):.3f}-{mean(f, T, 'ratio_max'):.3f})"
                             if multi else "-",
                             f"{mean(f, T, 'time'):.0f}", f"{mean(f, T, 'fw'):.0f}", f"{mean(f, T, 'ppt'):.2f}",
                             f"{cmf:.0f} / {cml:.0f}"])
            L += [f"### {f}", ""]
            L += sc.md_table(["tiles", "waves", "us per dispatch", "first-wave MHz", "middle-wave MHz", "last-wave MHz",
                              "last / first", "time-weighted MHz", "firmware MHz", "at PPT limit",
                              "cost model full / last MHz"], rows) + [""]

        L += ["## Clock against cycles: the cost model's dp prediction per wave", "",
              "Per workgroup of each wave: duration (us), shader-clock cycles (thousands) and clock, measured (mean over "
              "the wave's workgroups) against AITER's cost model for the same phase. Dispatch: measured us per dispatch "
              "against the cost model's prediction. A cycles ratio away from 1 with a clock ratio near 1 puts the error "
              "in the cycles, not the clock.", ""]
        rows = []
        for f in FILLS:
            for T in sorted(T for (ff, T) in agg if ff == f):
                p = cost_model_phases(T)
                if p is None:
                    continue
                (fu, ff_), (lu, lf), tot = p
                r = [f, T, f"{mean(f, T, 'us'):.1f} / {tot:.1f} ({mean(f, T, 'us') / tot:.3f})",
                     f"{mean(f, T, 'first_wg_us'):.1f} / {fu:.1f}",
                     f"{mean(f, T, 'first_kcyc'):.0f} / {fu * ff_ / 1e3:.0f} ({mean(f, T, 'first_kcyc') / (fu * ff_ / 1e3):.3f})",
                     f"{mean(f, T, 'first'):.0f} / {ff_:.0f} ({mean(f, T, 'first') / ff_:.3f})"]
                if T > CUS and T % CUS:
                    r += [f"{mean(f, T, 'last_wg_us'):.1f} / {lu:.1f}",
                          f"{mean(f, T, 'last_kcyc'):.0f} / {lu * lf / 1e3:.0f} ({mean(f, T, 'last_kcyc') / (lu * lf / 1e3):.3f})",
                          f"{mean(f, T, 'last'):.0f} / {lf:.0f} ({mean(f, T, 'last') / lf:.3f})"]
                else:
                    r += ["-", "-", "-"]
                rows.append(r)
        L += sc.md_table(["fill", "tiles", "dispatch us: measured / model", "first wave us: measured / model",
                          "first wave kcycles", "first wave MHz", "last wave us: measured / model", "last wave kcycles",
                          "last wave MHz"], rows) + [""]

        fig, axs = plt.subplots(1, 2, figsize=(14, 5))
        cols = dict(randn="C3", zeros="C0")
        for f in FILLS:
            Ts = np.array(sorted(T for (ff, T) in agg if ff == f))
            if not len(Ts):
                continue
            axs[0].plot(Ts, [mean(f, T, "first") for T in Ts], "o-", color=cols[f], label=f"{f}: first wave (stamps)")
            m2 = Ts > CUS
            axs[0].plot(Ts[m2], [mean(f, T, "last") for T in Ts[m2]], "s--", color=cols[f], label=f"{f}: last wave (stamps)")
            if f == "randn":
                cm_ = np.array([cost_model_clocks(T) for T in Ts])
                axs[0].plot(Ts, cm_[:, 0], "k:", lw=1, label="cost model: full waves")
                axs[0].plot(Ts[m2], cm_[m2, 1], "k-.", lw=1, label="cost model: last wave")
            axs[1].plot(Ts[m2], [mean(f, T, "ratio") for T in Ts[m2]], "o-", color=cols[f], label=f)
            axs[1].fill_between(Ts[m2], [mean(f, T, "ratio_min") for T in Ts[m2]],
                                [mean(f, T, "ratio_max") for T in Ts[m2]], color=cols[f], alpha=0.15)
        axs[0].set_ylabel("clock (MHz, mean of XCDs)")
        axs[0].set_title("clock of the first wave and of the last wave")
        axs[1].axhline(1, color="k", lw=0.8)
        axs[1].set_ylabel("last-wave clock / first-wave clock (per XCD; band: XCD range)")
        axs[1].set_title("1 = one clock for the whole dispatch")
        for a in axs:
            a.set_xlabel("tiles (256 CUs)")
            a.grid(alpha=0.3)
            a.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "waves.png"), dpi=110)
        plt.close(fig)
        L += ["![clock of each wave](waves.png)", ""]

    tr = [t for t in tags if t.startswith("trace_")]
    if tr:
        L += ["## The clock over a dispatch (loop stamps)", "",
              "Each workgroup's stamped intervals (start, every STAMP_EVERY-th K-loop iteration, end) spread over 5 us bins "
              "measured from the dispatch's first workgroup start, summed over every sampled dispatch: clock = cycles / "
              "ticks in the bin (mean over XCDs, weighted by ticks). Full waves: the interior of the bins where at least 95% "
              "of the peak workgroups are busy (the first wave, and the middle one at 528 tiles). Last wave: the median "
              "over the second half of the bins where at most the last wave's workgroups are busy. Half-way: time after the "
              "last wave starts until the clock has moved half of the way from the full-wave clock to the last-wave clock. "
              "Start/end clock: the same runs' first-wave clock from the start and end "
              "stamps; waves run: the waves run without loop stamps (instrumentation check).", ""]
        rows = []
        fig, axs = plt.subplots(2, len(TRACE_TILES), figsize=(4.6 * len(TRACE_TILES), 8), squeeze=False)
        for t in tr:
            m, z, q = runs[t]
            T, f = m["tiles"], m["fill"]
            tt, fc, busy, fx = fold_profile(z)
            f_first, f_last, half = phase_clocks(tt, fc, busy, T)
            w = wave_row(m, z, q)
            ref = [x for x in wr if x["fill"] == f and x["tiles"] == T]
            ref_first = float(np.mean([x["first"] for x in ref])) if ref else float("nan")
            rows.append([f, T, m["every"], f"{f_first:.0f}", "-" if not np.isfinite(f_last) else f"{f_last:.0f}",
                         "-" if not np.isfinite(f_last) else f"{f_last / f_first:.3f}",
                         "-" if not np.isfinite(half) else f"{half:.0f}", f"{w['first']:.0f}", f"{ref_first:.0f}",
                         f"{100 * (w['first'] / ref_first - 1):+.2f}" if ref else "-"])
            if T in TRACE_TILES:
                ax = axs[FILLS.index(f), TRACE_TILES.index(T)]
                ok = busy > 0.5
                ax.plot(tt[ok], fc[ok], color="C3" if f == "randn" else "C0", lw=1.4, label="clock, mean of XCDs")
                for x in range(8):
                    ax.plot(tt[ok], fx[ok, x], color="0.6", lw=0.5, alpha=0.6)
                b2 = ax.twinx()
                b2.fill_between(tt, busy, color="0.85", step="mid", zorder=0)
                b2.set_ylim(0, CUS * 1.6)
                b2.set_ylabel("busy workgroups", fontsize=8)
                ax.set_zorder(b2.get_zorder() + 1)
                ax.patch.set_visible(False)
                cmf, cml = cost_model_clocks(T)
                ax.axhline(cmf, color="k", ls=":", lw=0.8, label="cost model: full wave")
                if T % CUS:
                    ax.axhline(cml, color="k", ls="-.", lw=0.8, label="cost model: last wave")
                ax.set_title(f"{f}, {T} tiles", fontsize=10)
                ax.set_xlabel("us from the dispatch start")
                ax.set_ylabel("clock (MHz)")
                ax.grid(alpha=0.3)
                ax.legend(fontsize=7, loc="lower left")
        fig.suptitle("clock within a dispatch (grey: each XCD; shaded: busy workgroups)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "trace.png"), dpi=110)
        plt.close(fig)
        L += sc.md_table(["fill", "tiles", "STAMP_EVERY", "full-wave MHz", "last-wave MHz", "last / full",
                          "half-way us", "start/end clock MHz", "waves run MHz", "trace vs waves run %"],
                         sorted(rows, key=lambda r: (r[0], r[1]))) + ["", "![clock within a dispatch](trace.png)", ""]

        # one continuous stretch across dispatch boundaries
        ex = sorted(t for t in tr if "_t272_" in t)
        if ex:
            fig, axs = plt.subplots(len(ex), 1, figsize=(14, 3.2 * len(ex)), squeeze=False)
            for a, t in zip(axs[:, 0], ex):
                m, z, q = runs[t]
                raw = [z["raw"][z["raw_disp"] == d] for d in range(z["raw_disp"].max() + 1)]
                t0 = raw[0][:, 1].min()
                cyc = np.zeros((int((raw[-1][:, 3].max() - t0) / BIN) + 2, 8))
                tck = np.zeros_like(cyc)
                for st in raw:
                    a_, b_, dc, xcc = intervals(st)
                    add_bins(cyc, tck, a_ - t0, b_ - t0, dc, xcc)
                tt = (np.arange(len(cyc)) + 0.5) * BIN * 0.01
                with np.errstate(all="ignore"):
                    fc = cyc.sum(axis=1) / tck.sum(axis=1) * 100
                busy = tck.sum(axis=1) / BIN
                ok = busy > 0.5
                a.plot(tt[ok], fc[ok], color="C3" if m["fill"] == "randn" else "C0", lw=1.2)
                b2 = a.twinx()
                b2.fill_between(tt, busy, color="0.85", step="mid", zorder=0)
                b2.set_ylim(0, CUS * 1.6)
                a.set_zorder(b2.get_zorder() + 1)
                a.patch.set_visible(False)
                a.set_title(f"{m['fill']}, 272 tiles: {len(raw)} consecutive dispatches of one replay", fontsize=10)
                a.set_ylabel("clock (MHz)")
                a.grid(alpha=0.3)
            axs[-1, 0].set_xlabel("us")
            fig.tight_layout()
            fig.savefig(os.path.join(out, "trace_272.png"), dpi=110)
            plt.close(fig)
            L += ["Eight consecutive dispatches of one replay at 272 tiles (no averaging):", "",
                  "![272 tiles, consecutive dispatches](trace_272.png)", ""]

    pr = [t for t in tags if t.startswith("probe_")]
    if pr:
        L += ["## How fast the clock follows the busy CUs (probe)", "",
              f"A 256-tile and a {PROBE_SMALL}-tile dispatch of the same kernel: alt alternates them one by one; block runs "
              "about 4 ms of each. Per dispatch: the clock of all its workgroups (mean over XCDs), averaged over the sampled "
              "replays. Settled: the median clock over the last third of a block. 90%: time after the switch until a "
              "dispatch's clock has covered 90% of the step.", ""]
        rows = []
        fig, axs = plt.subplots(len(pr), 1, figsize=(14, 3.2 * len(pr)), squeeze=False)
        for a, t in zip(axs[:, 0], sorted(pr)):
            m, z, q = runs[t]
            fd = mhz(z["cyc"].sum(axis=2), z["tck"].sum(axis=2)).mean(axis=2)  # [samples, D] mean over XCDs
            f_d = np.nanmean(fd, axis=0)
            t_d = ((z["r0"] + z["r1"]) / 2 - z["r0"][:, :1]).mean(axis=0) * 0.01
            kind = np.array([r for r, _ in m["order"]])
            a.plot(t_d[kind == 0], f_d[kind == 0], "o", ms=3, color="C3", label="256-tile dispatch")
            a.plot(t_d[kind == 1], f_d[kind == 1], "s", ms=3, color="C0", label=f"{PROBE_SMALL}-tile dispatch")
            if "cont_cyc" in z:
                cc, ct = z["cont_cyc"], z["cont_tck"]
                tt = (np.arange(len(cc)) + 0.5) * BIN * 0.01
                with np.errstate(all="ignore"):
                    fc = cc.sum(axis=1) / ct.sum(axis=1) * 100
                ok = ct.sum(axis=1) > 0.5 * BIN * m["samples"]
                a.plot(tt[ok], fc[ok], color="0.4", lw=0.7, label="5 us bins (loop stamps)")
            settle = {}
            step90 = "-"
            if m["pattern"] == "block":
                na, nb, _ = PROBE[m["pattern"]]
                fa, fb = f_d[:na], f_d[na:na + nb]
                settle = dict(big=float(np.median(fa[-na // 3:])), small=float(np.median(fb[-nb // 3:])))
                rel = (fb - settle["big"]) / (settle["small"] - settle["big"])
                i90 = np.where(rel >= 0.9)[0]
                step90 = f"{t_d[na + i90[0]] - t_d[na - 1]:.0f}" if len(i90) else "-"
            else:
                settle = dict(big=float(np.median(f_d[kind == 0])), small=float(np.median(f_d[kind == 1])))
            rows.append([m["fill"], m["pattern"], f"{settle['big']:.0f}", f"{settle['small']:.0f}", step90,
                         f"{q['socket_w']:.0f}", f"{q['ppt']:.2f}"])
            a.set_title(f"{m['fill']}, {m['pattern']}", fontsize=10)
            a.set_ylabel("clock (MHz)")
            a.grid(alpha=0.3)
            a.legend(fontsize=7)
        axs[-1, 0].set_xlabel("us from the replay's first dispatch")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "probe.png"), dpi=110)
        plt.close(fig)
        L += sc.md_table(["fill", "pattern", "256-tile MHz", f"{PROBE_SMALL}-tile MHz", "90% of the step after (us)",
                          "socket W", "at PPT limit"], sorted(rows)) + ["", "![probe](probe.png)", ""]

    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(wr, open(os.path.join(out, "rows.json"), "w"), indent=1)
    print("\n".join(L))


def main():
    w = sc.worker_spec()
    if w is not None:
        worker(w)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("overhead", "waves", "trace", "probe", "summary"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--stamp-every", type=int, default=4)
    a = ap.parse_args()
    if a.stage == "summary":
        summary(a.out)
    elif a.stage == "overhead":
        overhead(a.out)
    else:
        reps = a.reps if a.reps is not None else (REPS if a.stage == "waves" else 1)
        sc.run_specs(__file__, spec_list(a.stage, reps, a.stamp_every), a.out, describe=describe)


if __name__ == "__main__":
    main()
