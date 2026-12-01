"""Do the level shifts depend on the number of input sets? One long cold run with a chosen ring size.

As stop_start.py --mode cold (the GPU idles until its socket temperature stops falling, then the
kernel's graph is replayed back to back for --seconds with an event after every replay and the
sampler running), except for the ring: --sets 0 builds stop_common's ring (max(8, ceil(512 MiB / D)
+ 1) sets); --sets N builds exactly N separately allocated sets with the same data (N below the
rule gives a warm cache: --sets 1 is one fixed buffer). Kernels: stop_common's, plus the reads in
EXTRA. The JSON has the fields stop_shifts.py and stop_story.py read.

    HIP_VISIBLE_DEVICES=4 python3 stop_longsets.py --kernel skinny64_nt --sets 63    # -> results/stop/longsets
    python3 stop_shifts.py longsets --out results/stop/shifts/longsets
"""

import argparse
import glob
import json
import os
import re
import time

import numpy as np
import triton
import triton.language as tl

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "longsets")
IDLE_S = 1.0
COOL_MAX_S = 300.0
EXTRA = {f"read{m}": dict(kind="read", nbytes=m * sc.MIB, label=f"{m} MiB read") for m in (8, 16, 32, 128, 256, 512)}
# reads with a chosen shape and load hint (stop_common's read: 4 programs per CU, 4096-element blocks, default loads;
# "tuned": the shape of opening.py / read_bw_sweep.py, 7.2 TB/s at 1 GiB with .cg loads)
STD = dict(ppc=4, block=4096, unroll=1)
TUNED = dict(ppc=16, block=2048, unroll=2)
EXTRA.update(
    read64nt=dict(kind="read_gen", nbytes=64 * sc.MIB, cache=".cg", **TUNED, label="64 MiB read, .cg, tuned shape"),
    read1gnt=dict(kind="read_gen", nbytes=2 ** 30, cache=".cg", **TUNED, label="1 GiB read, .cg, tuned shape"),
    read64cg_std=dict(kind="read_gen", nbytes=64 * sc.MIB, cache=".cg", **STD, label="64 MiB read, .cg, standard shape"),
    read64pl_std=dict(kind="read_gen", nbytes=64 * sc.MIB, cache="", **STD, label="64 MiB read, default loads, standard shape"),
    read64pl_tuned=dict(kind="read_gen", nbytes=64 * sc.MIB, cache="", **TUNED, label="64 MiB read, default loads, tuned shape"),
    read64pl_ppc1=dict(kind="read_gen", nbytes=64 * sc.MIB, cache="", ppc=1, block=4096, unroll=1,
                       label="64 MiB read, default loads, 1 program per CU (16 loads per program)"),
    read64pl_ppc16=dict(kind="read_gen", nbytes=64 * sc.MIB, cache="", ppc=16, block=4096, unroll=1,
                        label="64 MiB read, default loads, 16 programs per CU (1 load per program)"))


@triton.jit
def read_gen_kernel(x_ptr, out_ptr, n_elem, BLOCK: tl.constexpr, UNROLL: tl.constexpr, NPROG: tl.constexpr,
                    CACHE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid * UNROLL * BLOCK, n_elem, NPROG * UNROLL * BLOCK):
        for u in tl.static_range(UNROLL):
            acc += tl.load(x_ptr + start + u * BLOCK + offs, cache_modifier=CACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def make_read_gen(nbytes, ppc, block, unroll, cache, warps=4):
    import torch
    nprog = 256 * ppc
    n_elem = nbytes // 4
    n_elem -= n_elem % (block * unroll)
    x = torch.randn(n_elem, device="cuda", dtype=torch.float32)
    out = torch.empty(nprog, device="cuda", dtype=torch.float32)

    def launch():
        read_gen_kernel[(nprog,)](x, out, n_elem, BLOCK=block, UNROLL=unroll, NPROG=nprog, CACHE=cache, num_warps=warps)

    def check():
        launch()
        torch.cuda.synchronize()
        ref, got = x.double().sum().item(), out.double().sum().item()
        assert abs(got - ref) <= 1e-3 * max(1.0, abs(ref)) + 1e-2 * (n_elem ** 0.5), (got, ref)

    return launch, check, dict(bytes=n_elem * 4, tensors=(x, out), loads_per_program=n_elem / (nprog * block))


def build(kernel, sets):
    """sets separately allocated sets (0: the rule's count), set s with seed-s data; then the flush read."""
    import torch
    from timing_common import kernels
    spec = {**sc.KERNELS, **EXTRA}[kernel]
    launchers, ptrs, n, s = [], [], sets or None, 0
    while n is None or s < n:
        torch.manual_seed(s)
        if spec["kind"] == "gemm":
            launch, check, inf = kernels.make_skinny(spec["K"], M=spec["M"], N=spec["N"], tile=spec["tile"],
                                                     hints=spec.get("hints"))
        elif spec["kind"] == "read_gen":
            launch, check, inf = make_read_gen(spec["nbytes"], spec["ppc"], spec["block"], spec["unroll"], spec["cache"])
        else:
            launch, check, inf = kernels.make_read(spec["nbytes"])
        if s == 0:
            check()
            nbytes = inf["bytes"]
            n = n or sc.n_sets(nbytes)
        ptrs.append([int(t.data_ptr()) for t in inf["tensors"]])
        launchers.append(launch)
        s += 1
    torch.cuda.synchronize()
    sc.flush_read()
    return launchers, dict(sets=n, set_bytes=nbytes, bytes=nbytes, kernel_name=kernel, data_ptrs=ptrs,
                           rule_sets=sc.n_sets(nbytes))


def worker(spec):
    import torch
    from timing_common import boundary
    wall_proc = time.time()
    launchers, info = build(spec["kernel"], spec["sets"])
    g, n, t = sc.graph(launchers)
    torch.cuda.synchronize()
    out, tag = spec["out"], spec["tag"]
    if spec.get("sampler", True):
        with sc.Recording(out, tag, spec["bdf"]) as rec:
            time.sleep(IDLE_S)
            wall_start = time.time()
            r = boundary.run(g, spec["seconds"])
            wall_end = time.time()
            time.sleep(IDLE_S)
        t_ref = rec.t_ref_ns
    else:                       # --no-sampler: nothing reads the firmware's metrics table during the run
        t_ref = time.monotonic_ns()
        time.sleep(IDLE_S)
        wall_start = time.time()
        r = boundary.run(g, spec["seconds"])
        wall_end = time.time()
        time.sleep(IDLE_S)
    sc.save_replays(out, tag, r, t_ref)
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, info=info, n=n, replays=r["replays"], us_estimate=t, us=float(r["us"].mean() / n),
                      wall_proc=wall_proc, wall_start=wall_start, wall_end=wall_end, pid=os.getpid(), env=sc.environment()))


def describe(m):
    return (f"{m['kernel']}, {m['info']['sets']} sets: {m['replays']} replays of {m['n']} dispatches, {m['us']:.3f} us per dispatch, "
            f"cooled {m['cooling']['cool_s']:.0f} s to {m['cooling']['end_c']:.1f} C")


SLOW_PCT = 3.0     # a second this far above the 61 s running median is interference (another job starting)
GUARD_S = 40       # seconds dropped on each side of a slow second
MIN_CLEAN_S = 240


def summary(out):
    """Level shifts per run on the stretches free of interference -> <out>/summary.md."""
    from scipy.ndimage import median_filter
    import stop_shifts as sh
    rows, notes = [], []
    for p in sorted(glob.glob(os.path.join(out, "*_replays.npz"))):
        tag = os.path.basename(p)[:-12]
        m, r = sc.load_replays(out, tag)
        t = r["end_s"] - r["start_s"][0]
        T = int(t[-1])
        v1 = np.array([r["us"][(t >= i) & (t < i + 1)].mean() for i in range(T)]) if T < 400 else None
        if v1 is None:
            idx = np.minimum(t.astype(int), T - 1)
            v1 = np.bincount(idx, weights=r["us"], minlength=T)[:T] / np.maximum(1, np.bincount(idx, minlength=T)[:T])
        bad = np.where(100 * (v1 / median_filter(v1, size=61, mode="nearest") - 1) > SLOW_PCT)[0]
        mask = np.ones(T, bool)
        for b in bad:
            mask[max(0, b - GUARD_S):b + GUARD_S + 1] = False
        mask[:60] = False
        segs, i = [], 0
        while i < T:
            if mask[i]:
                j = i
                while j < T and mask[j]:
                    j += 1
                if j - i >= MIN_CLEAN_S:
                    segs.append((i, j))
                i = j
            else:
                i += 1
        steps, searched, q60 = [], 0, []
        for a, b in segs:
            sf, _ = sh.detect(v1[a:b])
            steps += [(a + s["t"], s["size"]) for s in sf if s["kind"] == "step"]
            searched += b - a - 2 * sh.HALF_S
            q = 100 * (v1[a:b] / v1[a:b].mean() - 1)
            q60.append(q[:len(q) // 60 * 60].reshape(-1, 60).mean(axis=1))
        clean_us = float(np.mean([v1[a:b].mean() for a, b in segs])) if segs else float("nan")
        sd60 = float(np.sqrt(np.mean([np.var(q, ddof=1) for q in q60 if len(q) > 1]))) if q60 else float("nan")
        info = m["info"]
        pmf = os.path.join(out, tag + "_pm.npz")
        if os.path.exists(pmf):
            pm = sc.load_pm(pmf)
            busy = (pm["busy_min"] > 50) & (pm["t_s"] > 300)
            fw = [f"{float(pm['dram_gbps'][busy].mean()) * clean_us * 1e-6 * 1e9 / info['set_bytes']:.4f}",
                  f"{float(pm['socket_w'][busy].mean()):.0f}", f"{float(np.nanmean(pm['hbm_max_c'][busy])):.0f}"]
        else:
            fw = ["no sampler", "", ""]
        rows.append([tag, m["kernel"], m["bdf"][5:7], info["sets"], f"{info['set_bytes'] / 2 ** 20:.0f}", f"{clean_us:.3f}",
                     f"{info['set_bytes'] / (clean_us * 1e-6) / 1e12:.2f}", *fw,
                     f"{searched / 60:.0f}", len(steps), f"{3600 * len(steps) / searched:.0f}" if searched else "",
                     f"{min(abs(z) for _, z in steps):.2f} to {max(abs(z) for _, z in steps):.2f}" if steps else "-",
                     f"{sd60:.3f}", len(bad)])
        if len(bad):
            notes.append(f"- {tag}: {len(bad)} slow seconds at {int(bad.min())} to {int(bad.max())} s, left out with {GUARD_S} s either side.")
    L = ["# Level shifts in long cold runs with chosen rings", "",
         f"Steps: stop_shifts.detect (at least 0.2% and 4 SE, each level at least 60 s) on the stretches of at least {MIN_CLEAN_S} s that are "
         f"more than {GUARD_S} s from any second over {SLOW_PCT:g}% slow (another job starting on the node), from 60 s on. "
         "HBM/D: firmware DRAM bytes per dispatch over the set's bytes (0: served from cache).", ""]
    L += sc.md_table(["run", "kernel", "GPU", "sets", "set MiB", "us", "TB/s", "HBM/D", "W", "HBM C", "searched min", "steps", "per hour",
                      "sizes %", "SD of 60 s means %", "slow seconds"], rows)
    L += [""] + notes
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    print(txt)


def steps_wall(out, tag):
    """(meta, [(wall-clock time, size %)]): the steps of one run as in summary(), each one's time refined to the best
    split of the 1 s means within 45 s of it."""
    from scipy.ndimage import median_filter
    import stop_shifts as sh
    m, r = sc.load_replays(out, tag)
    t = r["end_s"] - r["start_s"][0]
    T = int(t[-1])
    idx = np.minimum(t.astype(int), T - 1)
    v1 = np.bincount(idx, weights=r["us"], minlength=T)[:T] / np.maximum(1, np.bincount(idx, minlength=T)[:T])
    bad = np.where(100 * (v1 / median_filter(v1, size=61, mode="nearest") - 1) > SLOW_PCT)[0]
    mask = np.ones(T, bool)
    mask[:60] = False
    for b in bad:
        mask[max(0, b - GUARD_S):b + GUARD_S + 1] = False
    steps, i = [], 0
    while i < T:
        if mask[i]:
            j = i
            while j < T and mask[j]:
                j += 1
            if j - i >= MIN_CLEAN_S:
                sf, _ = sh.detect(v1[i:j])
                steps += [(i + s_["t"], s_["size"]) for s_ in sf if s_["kind"] == "step"]
            i = j
        else:
            i += 1
    res = []
    for ts, size in steps:
        a, b = max(0, ts - 45), min(T, ts + 45)
        seg = v1[a:b]
        best, bt = 0.0, ts
        for k in range(15, len(seg) - 15):
            d = abs(seg[k:].mean() - seg[:k].mean()) * np.sqrt(k * (len(seg) - k) / len(seg))
            if d > best:
                best, bt = d, a + k
        res.append((m["wall_start"] + bt, size))
    return m, res


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--sets", type=int, default=0, help="0: the standard ring; N: N separately allocated sets")
    ap.add_argument("--seconds", type=float, default=1800.0)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--no-sampler", action="store_true", help="do not run the firmware sampler during the run")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the cooling limit")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    assert a.kernel in sc.KERNELS or a.kernel in EXTRA, a.kernel
    bus = sc.visible_bdf().split(":")[1]
    # the set count sits between two fixed parts, so no tag is another tag's prefix (run_specs deletes <tag>_*)
    tag = f"{a.kernel}{'-nosampler' if a.no_sampler else ''}_s{a.sets}_b{bus}_p{a.rep}"
    sc.run_specs(__file__, [dict(tag=tag, kernel=a.kernel, sets=a.sets, mode="cold", round=a.rep, bus=bus, sampler=not a.no_sampler,
                                 seconds=a.seconds, cool=True)], a.out, cool_max_s=COOL_MAX_S * a.scale, describe=describe)


if __name__ == "__main__":
    main()
