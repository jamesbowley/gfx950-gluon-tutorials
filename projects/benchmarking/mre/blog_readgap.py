"""Blog sweep, follow-up of blog_gapspin.py: why does a 64 MiB read look faster after a gap of 5 ms or more?

blog_gapspin.py found bursts of 4 reads after a 5 or 20 ms GPU-side gap about 11% faster than back to back,
but only by subtraction (time per burst and gap, minus the spin alone). Here every read times itself: each of
its programs stamps its start and end on the GPU's constant 100 MHz clock (s_memrealtime), and the read's
duration is the latest end minus the earliest start. No subtraction, no host, no trace. Four checks:
  1 self-timed reads, per position in the burst (is the saving in the first read, or in all of them?)
  2 bursts of 8 against bursts of 4 after a 5 ms gap (4 x 64 MiB is the size of the last-level cache)
  3 non-temporal loads (.cg, which install nothing in the last-level cache) after 1 and 5 ms gaps
  4 gaps of 1, 2, 3, 4, 5 and 20 ms, to find where the step is

The ring is 32 separately allocated 64 MiB buffers (2 GiB, 1.9 GiB of other data between two uses of a
buffer), each read once per graph replay, followed after initialisation by one 512 MiB read. A gap is a spin
kernel on one workgroup (blog_neighbours.spin_launch). Conditions:
  b2b, b2b_nt        the 32 reads back to back (normal, .cg)
  g<t>_b4            bursts of 4 reads, each burst after a gap of t (1, 2, 3, 4, 5, 20 ms)
  g5ms_b8            bursts of 8 after 5 ms
  g1ms_b4_nt, g5ms_b4_nt   .cg bursts of 4 after 1 and 5 ms
A sample is the stamps of the last of K replays queued back to back (K covers at least 20 ms), so the host's
copy of the stamps never idles the GPU before the reads it measures. Conditions are interleaved in ROUNDS
shuffled rounds of BLOCK_S blocks after WARM_S of b2b.

    HIP_VISIBLE_DEVICES=7 python3 blog_readgap.py          # about 15 min -> results/blog/readgap/
    python3 blog_readgap.py --summary
"""

import argparse
import collections
import json
import os
import random
import time

import numpy as np
import triton
import triton.language as tl

import blog_common as bc
import stop_common as sc

OUT = os.path.join(bc.ROOT, "readgap")
NBYTES = 64 * sc.MIB
COPIES = 32
BLOCK = 4096
PROGS = 4
ROUNDS = 3
BLOCK_S = 4.0
WARM_S = 20.0
MIN_SAMPLE_MS = 20.0
TICK_US = 0.01
CONDS = {
    "b2b": dict(gap_ms=0, burst=0, cache=""), "b2b_nt": dict(gap_ms=0, burst=0, cache=".cg"),
    **{f"g{t}ms_b4": dict(gap_ms=t, burst=4, cache="") for t in (1, 2, 3, 4, 5, 20)},
    "g5ms_b8": dict(gap_ms=5, burst=8, cache=""),
    "g1ms_b4_nt": dict(gap_ms=1, burst=4, cache=".cg"), "g5ms_b4_nt": dict(gap_ms=5, burst=4, cache=".cg"),
}


@triton.jit
def _realtime():
    return tl.inline_asm_elementwise("s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s", [],
                                     dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def read_st_kernel(x_ptr, out_ptr, st_ptr, n_elem, BLOCK: tl.constexpr, NPROG: tl.constexpr, CACHE: tl.constexpr):
    t0 = _realtime()
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid * BLOCK, n_elem, NPROG * BLOCK):
        acc += tl.load(x_ptr + start + offs, cache_modifier=CACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))
    t1 = _realtime()
    tl.store(st_ptr + 2 * pid, t0)
    tl.store(st_ptr + 2 * pid + 1, t1)


def run(bdf):
    import torch
    from blog_neighbours import spin_launch
    from timing_common import kernels
    nprog = kernels.NUM_CUS * PROGS
    n_elem = NBYTES // 4 // BLOCK * BLOCK
    xs = []
    for i in range(COPIES):
        torch.manual_seed(91_000 + i)
        xs.append(torch.randn(n_elem, device="cuda", dtype=torch.float32))
    out = torch.empty(nprog, device="cuda", dtype=torch.float32)
    stamps = torch.zeros((COPIES, nprog, 2), device="cuda", dtype=torch.int64)
    sc.flush_read()

    def read(j, cache):
        return lambda: read_st_kernel[(nprog,)](xs[j], out, stamps[j], n_elem, BLOCK=BLOCK, NPROG=nprog, CACHE=cache,
                                                num_warps=4)

    spins = {}
    graphs = {}
    for name, c in CONDS.items():
        seq, pos = [], []
        for j in range(COPIES):
            if c["burst"] and j % c["burst"] == 0:
                if c["gap_ms"] not in spins:
                    spins[c["gap_ms"]] = spin_launch(c["gap_ms"] * 1e3)
                seq.append(spins[c["gap_ms"]])
            seq.append(read(j, c["cache"]))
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
    samples = collections.defaultdict(list)
    blocks = []
    rng = random.Random(0)
    with sc.Recording(OUT, "readgap", bdf) as rec:
        time.sleep(bc.IDLE_S)
        g = graphs["b2b"]["graph"]
        t_end = time.monotonic() + WARM_S
        while time.monotonic() < t_end:
            for _ in range(32):
                g.replay()
            torch.cuda.synchronize()
        for r in range(ROUNDS):
            order = list(CONDS)
            rng.shuffle(order)
            for name in order:
                gi = graphs[name]
                t0 = time.monotonic_ns()
                t_end = time.monotonic() + BLOCK_S
                n = 0
                while time.monotonic() < t_end:
                    for _ in range(gi["k"]):
                        gi["graph"].replay()
                    torch.cuda.synchronize()
                    st = stamps.cpu().numpy()
                    if time.monotonic_ns() - t0 > 0.5e9:
                        samples[name].append(np.stack([st[..., 0].min(axis=1), st[..., 1].max(axis=1)], axis=-1))
                        n += 1
                blocks.append(dict(cond=name, round=r, t0_s=(t0 - rec.t_ref_ns) / 1e9,
                                   t1_s=(time.monotonic_ns() - rec.t_ref_ns) / 1e9, samples=n))
        time.sleep(bc.IDLE_S)
    p = sc.load_pm(os.path.join(OUT, "readgap_pm.npz"))
    res = {}
    for name, c in CONDS.items():
        a = np.array(samples[name])                      # samples x copies x (earliest start, latest end)
        start, end = a[..., 0], a[..., 1]
        dur = (end - start) * TICK_US                    # samples x copies
        prev_end = np.roll(end, 1, axis=1)
        gap = (start - prev_end) * TICK_US               # the first read's gap wraps to the replay's last read
        pos = np.array(graphs[name]["pos"])
        d = dict(c, samples=int(len(a)), dur_mean=float(dur.mean()), dur_sd=float(dur.std()),
                 replay_ms=graphs[name]["replay_ms"], k=graphs[name]["k"])
        if c["burst"]:
            d["by_pos"] = [float(dur[:, pos == k].mean()) for k in range(c["burst"])]
            d["gap_before_burst_us"] = float(gap[:, pos == 0][:, 1:].mean())
            d["gap_within_burst_us"] = float(gap[:, pos > 0].mean())
        else:
            d["gap_within_burst_us"] = float(gap[:, 1:].mean())
        w = [bc.pm_window(p, b["t0_s"] + 0.5, b["t1_s"]) for b in blocks if b["cond"] == name]
        for f in ("socket_w", "clk_mhz", "hbm_w", "dram_gbps", "socket_c"):
            d[f] = float(np.mean([x[f] for x in w if f in x]))
        d["uclk_mhz"] = float(np.nanmean([x.get("uclk_mhz", np.nan) for x in w]))
        d["fclk_mhz"] = float(np.nanmean([x.get("fclk_mhz", np.nan) for x in w]))
        res[name] = d
    meta = dict(gpu=bc.gpu_identity(bdf), git=bc.git_state(), env=sc.environment(), nbytes=NBYTES, copies=COPIES,
                blocks=blocks, results=res)
    sc.save_json(os.path.join(OUT, "readgap.json"), meta)


def summary():
    m = json.load(open(os.path.join(OUT, "readgap.json")))
    r = m["results"]
    L = ["# Why does a 64 MiB read look faster after a long gap? (MI355X)", "", __doc__.split("\n\n")[1], "",
         __doc__.split("\n\n")[2], "",
         "Each read's own duration: the latest end minus the earliest start of its programs on the 100 MHz clock. "
         "'vs b2b' is against the back-to-back reads with the same loads. 'gap before burst': from the previous "
         "read's end to the burst's first read's start (spin plus hand-offs). Clock, power and memory traffic are the "
         "blocks' firmware means (reads and gaps together).", ""]
    rows = []
    for name, d in r.items():
        base = r["b2b_nt" if d["cache"] == ".cg" else "b2b"]["dur_mean"]
        pos = ", ".join(f"{100 * (x / base - 1):+.1f}" for x in d.get("by_pos", []))
        rows.append([name, d["gap_ms"], d["burst"] or "", d["cache"] or "default", d["samples"], f"{d['dur_mean']:.3f}",
                     f"{100 * (d['dur_mean'] / base - 1):+.2f}", pos, sc.fmt(d.get("gap_before_burst_us"), ".1f"),
                     f"{d['gap_within_burst_us']:.2f}", f"{d['clk_mhz']:.0f}", f"{d['uclk_mhz']:.0f}", f"{d['socket_w']:.0f}"])
    L += sc.md_table(["condition", "gap ms", "burst", "loads", "samples", "read us", "vs b2b %", "by position vs b2b %",
                      "gap before burst us", "gap within burst us", "clock MHz", "UCLK MHz", "socket W"], rows) + [""]
    gs = os.path.join(bc.ROOT, "gapspin", "read64.json")
    if os.path.exists(gs):
        q = json.load(open(gs))["quick"]
        tab = []
        for t, key in ((1, "1ms"), (5, "5ms"), (20, "20ms")):
            name = f"g{t}ms_b4"
            if name in r and f"spin{key}" in q:
                alone, here = q[f"spin{key}"], r[name]["gap_before_burst_us"]
                tab.append([f"{t} ms", f"{alone:.2f}", f"{here:.2f}", f"{alone - here:+.2f}", f"{(alone - here) / 4:+.2f}"])
        L += ["**Reading.** Timed by its own stamps, the read is not faster after any gap: every gap from 1 to 20 ms leaves "
              "it within about 0.6% of back to back, the first read of a burst about 2% slower and the rest unchanged, with "
              "bursts of 8 and with .cg loads alike. blog_gapspin.py's -11% after 5 and 20 ms was its subtraction: a spin "
              "timed alone (spin after spin) costs more per dispatch than the same spin between reads (from the previous "
              "read's end to the next read's start), and the difference grows above a few ms:", ""]
        L += sc.md_table(["gap", "spin alone, per dispatch us (gapspin)", "spin between reads us (here)", "difference us",
                          "per read in a burst of 4 us"], tab) + [""]
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if not a.summary:
        run(sc.visible_bdf())
    summary()


if __name__ == "__main__":
    main()
