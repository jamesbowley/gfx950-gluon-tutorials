"""Which address property of a row stride predicts the AITER GEMM's padding cost? (no GPU)

Per load instruction of AITER's gfx950 Gluon a16w16 kernel (layout from compute_gload_layout,
BLOCK_K = 64 fp16 = one 128-byte line per row): one warp's buffer_load_to_shared covers 8 rows,
4 rows apart for the 128x128 tile (16 apart for 256x256), one line per row. Per instruction and per
warp K step (A top/bottom and B left/right, 8 instructions for 128x128, 16 for 256x256) this computes:

  tag      lines on the busiest of 4 TCP tag RAMs / 2 (1.00 = even), from a tag-RAM hash definition
           that is not part of this repo: a JSON file {"tag1_bits": [...], "tag0_bits": [...]} (each
           tag bit the XOR of those virtual-address bits), path in $TAGRAM_HASH, default
           ~/oracle_local/mi350_tagram_hash.json.
  chan     lines on the busiest L2 channel (fitted hash, results/mi350x/strided_read/map.json)
  page4k   distinct 4 KiB pages per instruction
  page64k  distinct 64 KiB pages per instruction

and correlates each with the measured time relative to the unpadded stride:
  results/mi355x/pad_any_k (4 K values x 5 pads x 2 tiles, MI355X)
  results/mi350x/pad_fine (K 8192, pads 0 to 4 KiB in 128 B steps, 128x128, MI350X)

    python tagram_model.py --out results/mi355x/tagram_model
"""

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = N = 4096
GROUP_SIZE_M = 4
NUM_XCDS = 8


def bit(a, b):
    return (a >> b) & 1


_HASH = None


def tagram(va):
    global _HASH
    if _HASH is None:
        path = os.environ.get("TAGRAM_HASH", os.path.expanduser("~/oracle_local/mi350_tagram_hash.json"))
        if not os.path.exists(path):
            raise SystemExit(f"tag-RAM hash definition not found ({path}); see the module docstring")
        _HASH = json.load(open(path))
    t1 = 0
    for b in _HASH["tag1_bits"]:
        t1 ^= bit(va, b)
    t0 = 0
    for b in _HASH["tag0_bits"]:
        t0 ^= bit(va, b)
    return 2 * t1 + t0


def channel_fn():
    m = json.load(open(os.path.join(HERE, "results/mi350x/strided_read/map.json")))
    ch = {r["offset"]: r["channel_per_xcd"][0] for r in m}
    c0 = ch[0]
    v = [(b, ch[1 << b] ^ c0) for b in range(7, 31) if (1 << b) in ch]

    def chan(a):
        c = c0
        for b, x in v:
            if a >> b & 1:
                c ^= x
        return c
    return chan


def instr_rows(bm):
    """Row offsets (within one operand half-tile) of every instruction of one warp, per warp."""
    half = bm // 2
    step = 4 if bm == 128 else 16          # lane bases [4,0],[8,0],[16,0] or [16,0],[32,0],[64,0]
    regs = [0, 32] if bm == 128 else [0, 4, 8, 12]
    out = []
    for w in range(4):
        out.append([[w + r + step * j for j in range(8)] for r in regs if w + r + step * 7 < half])
    return out


def pids(n_tiles_side, count):
    """First `count` (pid_m, pid_n) pairs in launch order (XCD remap + GROUP_SIZE_M), i.e. the tiles in
    flight together at the start of the kernel."""
    grid = n_tiles_side * n_tiles_side
    per = grid // NUM_XCDS
    res = []
    for p in range(count):
        xcd, local = p % NUM_XCDS, p // NUM_XCDS
        q = xcd * per + local
        grp = GROUP_SIZE_M * n_tiles_side
        first = (q // grp) * GROUP_SIZE_M
        res.append((first + (q % grp) % GROUP_SIZE_M, (q % grp) // GROUP_SIZE_M))
    return res


def features(stride, bm, chan, k_elems, n_tiles=32, k_steps=8):
    half = bm // 2
    rows = instr_rows(bm)
    a_base, b_base = 1 << 30, 3 << 30         # 2 MiB-aligned allocations (tag/channel bits below 2 MiB are 0)
    f = {k: [] for k in ("tag", "chan", "page4k", "page64k", "tag_win", "chan_win")}
    k_list = np.linspace(0, k_elems // 64 - 1, k_steps).astype(int)
    for pm, pn in pids(M // bm, n_tiles):
        for ks in k_list:
            col = ks * 128
            for w in range(4):
                win_tag, win_chan = np.zeros(4), np.zeros(16)
                for base, tile in ((a_base, pm), (b_base, pn)):
                    for h in (0, half):
                        for ins in rows[w]:
                            addrs = [base + (tile * bm + h + r) * stride + col for r in ins]
                            t = np.bincount([tagram(a) for a in addrs], minlength=4)
                            c = np.bincount([chan(a) for a in addrs], minlength=16)
                            f["tag"].append(t.max() / 2.0)
                            f["chan"].append(c.max() / 0.5)
                            f["page4k"].append(len({a >> 12 for a in addrs}))
                            f["page64k"].append(len({a >> 16 for a in addrs}))
                            win_tag += t
                            win_chan += c
                f["tag_win"].append(win_tag.max() / (win_tag.sum() / 4))
                f["chan_win"].append(win_chan.max() / (win_chan.sum() / 16))
    return {k: float(np.mean(v)) for k, v in f.items()}


def measured():
    pts = []
    d = json.load(open(os.path.join(HERE, "results/mi355x/pad_any_k/rows.json")))["time"]
    for k in sorted({r["k"] for r in d}):
        for tile in ("128x128", "256x256"):
            base = np.mean([r["us"] for r in d if r["k"] == k and r["pad"] == 0 and r["tile"] == tile])
            for pad in sorted({r["pad"] for r in d}):
                us = np.mean([r["us"] for r in d if r["k"] == k and r["pad"] == pad and r["tile"] == tile])
                pts.append(dict(src="mi355x", k=k, pad=pad, tile=tile, rel=us / base))
    f = json.load(open(os.path.join(HERE, "results/mi350x/pad_fine/summary.json")))
    base = [r["us"] for r in f if r["pad"] == 0][0]
    for r in f:
        pts.append(dict(src="mi350x", k=8192, pad=2 * r["pad"], tile=r["tile"], rel=r["us"] / base))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/mi355x/tagram_model")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    chan = channel_fn()
    pts = measured()
    cache = {}
    for p in pts:
        key = (p["k"], p["pad"], p["tile"])
        if key not in cache:
            cache[key] = features(2 * p["k"] + p["pad"], int(p["tile"].split("x")[0]), chan, p["k"])
        p.update(cache[key])
    json.dump(pts, open(os.path.join(out, "rows.json"), "w"), indent=1)
    names = ["tag", "tag_win", "chan", "chan_win", "page4k", "page64k"]
    L = ["# Address-hash model against measured padding cost (no GPU)", "",
         "Per load instruction of AITER's gfx950 Gluon a16w16 kernel (8 rows x one 128 B line). tag: lines on the "
         "busiest of the 4 TCP tag RAMs / 2 (external hash definition, not in this repo; 1.00 = even); tag_win: busiest "
         "tag RAM over one warp's K step / even share; chan, chan_win: the same for the 16 L2 channels (fitted "
         "hash); page4k, page64k: distinct pages per instruction. rel: time / unpadded time of the same K and tile.", ""]
    groups = [("MI355X, 128x128, 4 K values", lambda p: p["src"] == "mi355x" and p["tile"] == "128x128"),
              ("MI355X, 256x256, 4 K values", lambda p: p["src"] == "mi355x" and p["tile"] == "256x256"),
              ("MI350X, 128x128, K 8192, 33 pads", lambda p: p["src"] == "mi350x"),
              ("MI355X 128x128 excluding K 8192", lambda p: p["src"] == "mi355x" and p["tile"] == "128x128" and p["k"] != 8192)]
    L += ["## Correlation of each feature with rel (Pearson r; pads that are not a multiple of 128 B excluded)", "",
          "| points | n | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for lab, sel in groups:
        ps = [p for p in pts if sel(p) and p["pad"] % 128 == 0]
        y = np.array([p["rel"] for p in ps])
        cells = []
        for nme in names:
            x = np.array([p[nme] for p in ps])
            cells.append(f"{np.corrcoef(x, y)[0, 1]:+.2f}" if x.std() > 0 else "const")
        L.append(f"| {lab} | {len(ps)} | " + " | ".join(cells) + " |")
    L += ["", "## Two features together (least squares rel ~ a + b tag + c chan)", "",
          "| points | n | r (tag + chan) | r (tag_win + chan_win) |", "|---|---|---|---|"]
    fits = {}
    for lab, sel in groups:
        ps = [p for p in pts if sel(p) and p["pad"] % 128 == 0]
        y = np.array([p["rel"] for p in ps])
        rs = []
        for f1, f2 in (("tag", "chan"), ("tag_win", "chan_win")):
            X = np.column_stack([np.ones(len(ps)), [p[f1] for p in ps], [p[f2] for p in ps]])
            pred = X @ np.linalg.lstsq(X, y, rcond=None)[0]
            rs.append(float(np.corrcoef(pred, y)[0, 1]))
        fits[lab] = rs
        L.append(f"| {lab} | {len(ps)} | {rs[0]:.2f} | {rs[1]:.2f} |")
    only16 = all(p["tag"] > 1.3 for p in pts if not (p["k"] == 8192 and p["pad"] == 0))
    best = max(max(v) for v in fits.values())
    L += ["", "## Decision", "",
          f"- Only the 16 KiB unpadded stride spreads every instruction's 8 lines evenly over the 4 tag RAMs "
          f"(tag = 1.00; every other stride {'> 1.3' if only16 else 'mixed'}, unpadded K 7168, 4224 and 1536 included). "
          "That matches the one stride that is uniquely fast and the 2-3% floor every padded K 8192 stride pays.",
          f"- No single feature reaches r >= 0.9, and the best two-feature fit reaches r = {best:.2f}"
          + (": the address hashes explain the floor and some spikes, not the ranking of the other strides."
             if best < 0.9 else ": tag RAM plus L2 channel together explain the stride ranking."),
          "- S4 tests the tag-RAM and channel properties directly with chosen address sets."]
    L += ["", "## Per stride (MI355X)", "", "| K | pad (B) | tile | rel | " + " | ".join(names) + " |",
          "|---|---|---|---|" + "---|" * len(names)]
    for p in sorted([p for p in pts if p["src"] == "mi355x"], key=lambda p: (p["tile"], p["k"], p["pad"])):
        L.append(f"| {p['k']} | {p['pad']} | {p['tile']} | {p['rel']:.3f} | " + " | ".join(f"{p[n]:.2f}" for n in names) + " |")
    L += ["", "## Per stride (MI350X, K 8192, 128x128)", "", "| pad (B) | rel | " + " | ".join(names) + " |",
          "|---|---|" + "---|" * len(names)]
    for p in sorted([p for p in pts if p["src"] == "mi350x"], key=lambda p: p["pad"]):
        L.append(f"| {p['pad']} | {p['rel']:.3f} | " + " | ".join(f"{p[n]:.2f}" for n in names) + " |")
    text = "\n".join(L)
    open(os.path.join(out, "summary.md"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
