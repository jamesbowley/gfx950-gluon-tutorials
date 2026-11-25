"""Which address property of a load instruction slows the CU's load path? Chosen address sets, not strides.

A Gluon read kernel whose loads have the GEMM's shape (one warp instruction = 8 rows x 128 B, 8 lanes x
16 B per row; 4 warps, 2 instructions per warp per step) but whose 8 row addresses per instruction come
from a table, so one property can be varied at a time:

  tagN     the 8 lines put N on the busiest TCP tag RAM (hash from tagram_model.py's external
           definition): 2 (even), 3, 4, 8;
           8 distinct L2 channels where possible, 8 distinct 4 KiB pages
  chanN    the 8 lines spread over N L2 channels (fitted hash): 8, 4, 2, 1; tag RAMs even (2 each)
  page1    the 8 lines inside one 4 KiB page (tag RAMs even); page8: 8 pages
  pair_*   both instructions of a warp put 4 lines on each of 2 tag RAMs: the same 2 (pair_same) or the
           other 2 (pair_comp); per-instruction maximum the same, warp window different
  stride_* the AITER 128x128 GEMM's own pattern for that row stride (rows 4 apart, column walk of 128 B)

Controlled sets step 2 MiB per step (tag-RAM bits 7-20 unchanged, L2 channel relabelled uniformly);
every program reads 128 KiB (> the 32 KiB TCP) of an L2-resident 1 MiB working set, 8 times.
Register loads (buffer_load), not the GEMM's buffer_load_to_shared; same TA/TCP path.

    HIP_VISIBLE_DEVICES=2 python gather_probe.py --out results/mi355x/gather_probe
"""

import argparse
import json
import os
import random
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tagram_model import channel_fn, tagram  # noqa: E402

LINE = 128
ROWS = 64          # rows per program per step: 4 warps x 2 instructions x 8 rows
STEPS = 16
REPS = 8
NSETS = 8          # distinct row tables (programs use pid % NSETS)
PROGRAMS = 2048
REGION = 2 << 20   # controlled sets live inside one 2 MiB block (+ step * 2 MiB)
STRIDES = [16384, 16512, 16640, 16896, 14336, 14464, 3072, 3200]


def kernel():
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl

    @gluon.jit
    def gather(x_ptr, offs_ptr, out_ptr, rep_e, STEP_E: gl.constexpr, STEPS: gl.constexpr, REPS: gl.constexpr,
               NSETS: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[8, 8],
                                                warps_per_cta=[4, 1], order=[1, 0])
        pid = gl.program_id(0)
        rows = gl.arange(0, 64, gl.SliceLayout(1, layout))
        cols = gl.arange(0, 64, gl.SliceLayout(0, layout))
        roff = gl.multiple_of(gl.load(offs_ptr + (pid % NSETS) * 64 + rows), 64)  # rows are 128 B aligned
        offs = roff[:, None] + cols[None, :]
        acc = gl.zeros([64, 64], gl.float32, layout)
        for rep in range(REPS):
            o = offs + rep * rep_e  # rep_e = 0 at run time: keeps the loads inside the loop
            for s in gl.static_range(STEPS):
                acc += gl.amd.cdna3.buffer_load(x_ptr, o + s * STEP_E).to(gl.float32)
        gl.store(out_ptr + pid, gl.sum(gl.sum(acc, 1), 0))

    return gather


def table_order(instrs):
    """instrs: 8 instructions of 8 line addresses, as (warp, reg) order -> 64 row offsets in table order.
    The blocked layout gives warp w rows 8w..8w+7 (first instruction) and 32+8w..32+8w+7 (second)."""
    t = [0] * 64
    for w in range(4):
        for r in range(2):
            for j, a in enumerate(instrs[2 * w + r]):
                t[32 * r + 8 * w + j] = a
    return t


def props(lines, chan):
    t = np.bincount([tagram(a) for a in lines], minlength=4)
    c = np.bincount([chan(a) for a in lines], minlength=16)
    return int(t.max()), int((c > 0).sum()), len({a >> 12 for a in lines}), t


def controlled_sets(seed=1):
    """Lines of the 2 MiB region indexed by (tag RAM, channel); each instruction is 8 (tag, channel)
    slots filled with distinct lines, distinct 4 KiB pages unless the set is about pages."""
    chan = channel_fn()
    rng = random.Random(seed)
    pool = {}
    for a in range(0, REGION, LINE):
        pool.setdefault((tagram(a), chan(a)), []).append(a)

    def fill(slots, same_page=None):
        for _ in range(1000):
            lines, pages = [], set()
            for tg, ch in slots:
                cand = [a for a in rng.sample(pool[(tg, ch)], min(64, len(pool[(tg, ch)])))
                        if a not in lines and (a >> 12) not in pages]
                if not cand:
                    break
                lines.append(cand[0])
                pages.add(cand[0] >> 12)
            if len(lines) == 8:
                return lines
        raise RuntimeError(f"cannot fill {slots}")

    def tag_slots(counts):
        tags = [t for t, n in enumerate(counts) for _ in range(n)]
        chans = rng.sample(range(16), 8)
        return list(zip(tags, chans))

    sets = {}
    for n, counts in ((2, [2, 2, 2, 2]), (3, [3, 2, 2, 1]), (4, [4, 2, 1, 1]), (8, [8, 0, 0, 0])):
        sets[f"tag{n}"] = [table_order([fill(tag_slots(counts)) for _ in range(8)]) for _ in range(NSETS)]
    for n in (8, 4, 2, 1):
        def chan_slots(n=n):
            chs = rng.sample(range(16), n)
            return [(t, chs[i % n]) for i, t in enumerate([0, 0, 1, 1, 2, 2, 3, 3])]
        sets[f"chan{n}"] = [table_order([fill(chan_slots()) for _ in range(8)]) for _ in range(NSETS)]
    sets["page8"] = sets["chan8"]

    def one_page():
        for _ in range(10000):
            page = 4096 * rng.randrange(REGION // 4096)
            lines = [page + LINE * x for x in range(32)]
            by_tag = {t: [a for a in lines if tagram(a) == t] for t in range(4)}
            if all(len(v) >= 2 for v in by_tag.values()):
                return sum((rng.sample(by_tag[t], 2) for t in range(4)), [])
        raise RuntimeError("page1")
    sets["page1"] = [table_order([one_page() for _ in range(8)]) for _ in range(NSETS)]

    def pair_slots(tags):
        chans = rng.sample(range(16), 8)
        return list(zip([tags[0]] * 4 + [tags[1]] * 4, chans))
    for name, second in (("pair_same", (0, 1)), ("pair_comp", (2, 3))):
        sets[name] = [table_order(sum([[fill(pair_slots((0, 1))), fill(pair_slots(second))] for _ in range(4)], []))
                      for _ in range(NSETS)]
    return sets


def stride_sets(stride):
    """AITER 128x128: instruction (warp w, reg r) covers half-tile rows w + 32 r + 4 j, j = 0..7. Tile row
    blocks of the first NSETS tiles in launch order."""
    tables = []
    for t in range(NSETS):
        instrs = [[(t * 128 + w + 32 * r + 4 * j) * stride for j in range(8)] for w in range(4) for r in range(2)]
        tables.append(table_order(instrs))
    return tables


def worker(spec):
    import torch
    from timing_common import graph_time
    p = json.loads(spec)
    k = kernel()
    x = torch.ones((1 << 30) // 2, dtype=torch.float16, device="cuda")     # 1 GiB
    out = torch.empty(PROGRAMS, device="cuda")
    res = []
    items = list(p["items"].items())
    random.Random(p["seed"]).shuffle(items)
    for name, (tables, step_b) in items:
        offs = torch.tensor(np.array(tables, dtype=np.int64).ravel() // 2, dtype=torch.int32, device="cuda")
        f = lambda: k[(PROGRAMS,)](x, offs, out, 0, STEP_E=step_b // 2, STEPS=STEPS, REPS=REPS, NSETS=NSETS,
                                   num_warps=4)
        f()
        torch.cuda.synchronize()
        r = graph_time.graph_time(f, warmup_ms=200.0, min_graph_ms=4.0, seconds=0.4)
        res.append(dict(name=name, us=r["us"]))
    print("JSON" + json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mi355x/gather_probe")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    chan = channel_fn()
    sets = controlled_sets()
    items = {n: (t, REGION) for n, t in sets.items()}
    items.update({f"stride_{s}": (stride_sets(s), LINE) for s in STRIDES})
    pr_rows = []
    for rnd in range(a.rounds):
        pr = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker",
                             json.dumps(dict(items=items, seed=rnd))], cwd=HERE, capture_output=True, text=True)
        if pr.returncode:
            print(pr.stderr[-3000:])
            raise SystemExit("worker failed")
        pr_rows += [dict(r, round=rnd) for r in
                    json.loads([l for l in pr.stdout.splitlines() if l.startswith("JSON")][-1][4:])]
        print(f"round {rnd} done", flush=True)
    json.dump(pr_rows, open(os.path.join(out, "rows.json"), "w"), indent=1)

    def stat(name):
        us = [r["us"] for r in pr_rows if r["name"] == name]
        return float(np.mean(us)), float(min(us)), float(max(us))

    def describe(tables):
        tg, ch, pg = [], [], []
        for t in tables:
            for w in range(4):
                for r in range(2):
                    L = [t[32 * r + 8 * w + j] for j in range(8)]
                    pt = props(L, chan)
                    tg.append(pt[0]); ch.append(pt[1]); pg.append(pt[2])
        return np.mean(tg), np.mean(ch), np.mean(pg)

    ref = stat("tag2")[0]
    L = ["# Chosen address sets through the GEMM's load shape (MI355X, L2-resident)", "",
         f"{PROGRAMS} programs x 4 warps; per step 8 warp instructions of 8 rows x 128 B; {STEPS} steps x {REPS} "
         f"reps; mean of {a.rounds} processes (min to max). tag max: lines on the busiest tag RAM per instruction; "
         "channels: distinct L2 channels per instruction; pages: distinct 4 KiB pages per instruction. "
         "Ratio to tag2 (the even set).", "",
         "| set | us | / tag2 | tag max | channels | pages |", "|---|---|---|---|---|---|"]
    order = (["tag2", "tag3", "tag4", "tag8", "chan8", "chan4", "chan2", "chan1", "page8", "page1", "pair_same",
              "pair_comp"] + [f"stride_{s}" for s in STRIDES])
    for n in order:
        m, lo, hi = stat(n)
        tg, ch, pg = describe(items[n][0])
        L.append(f"| {n} | {m:.1f} ({lo:.1f} to {hi:.1f}) | {m / ref:.3f} | {tg:.2f} | {ch:.2f} | {pg:.2f} |")
    s0 = stat("stride_16384")[0]
    L += ["", "Stride calibration against the GEMM (128x128, time / unpadded 16 KiB):", "",
          "| stride | probe / 16384 |", "|---|---|"]
    for s in STRIDES:
        L.append(f"| {s} | {stat(f'stride_{s}')[0] / s0:.3f} |")
    eff = {n: stat(n)[0] / ref - 1 for n in order[:12]}
    big = {n: v for n, v in eff.items() if abs(v) > 0.05}
    L += ["", "## Decision", "",
          "- Sets that move time by more than 5% against the even set: "
          + (", ".join(f"{n} {100 * v:+.1f}%" for n, v in big.items()) if big else "none") + ".",
          "- A property reproduces the GEMM's 10-30% padding cost only if its sets move time by that much."]
    text = "\n".join(L)
    open(os.path.join(out, "summary.md"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
