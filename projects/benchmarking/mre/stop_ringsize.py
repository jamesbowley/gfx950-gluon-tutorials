"""E4: does a larger ring (more separately allocated sets) average the allocation effect away?

One process per kernel builds RINGS rings of each size (gemm_pb: 8, 16, 32, 64 sets; gemm_short:
33, 66, 132, 264). Every set is its own allocation, set s of every ring holding the same seed-0
data (torch.manual_seed(s)), so rings differ only in where their sets sit. After PREHEAT_S of the
kernel itself (the first 8-set ring), every ring is replayed for BLOCK_S, in a shuffled order,
ROUNDS times, back to back (the same kernel throughout, so the power profile does not change).
A 512 MiB read flushes the caches after allocation.

If each set's placement effect is independent, the ring-to-ring SD falls as 1 / sqrt(sets):
halving from 8 to 32 sets.

    HIP_VISIBLE_DEVICES=4 python3 stop_ringsize.py --procs 2     # -> results/stop/ringsize/
    python3 stop_ringsize.py --summary
"""

import argparse
import glob
import json
import os
import random
import time
import zlib

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "ringsize")
# skinny64_nt: 1,033 MiB per set, so 2 sets already give a 512 MiB gap; 4 rings of 2 to 16 sets fit in 124 GB
SIZES = dict(gemm_pb=[8, 16, 32, 64], gemm_short=[33, 66, 132, 264], skinny64_nt=[2, 4, 8, 16])
RINGS = 4
BLOCK_S = 10.0
ROUNDS = 2
PREHEAT_S = 60.0
SKIP_S = 1.0


def build_ring(name, sets):
    """A ring of `sets` separately allocated sets; set s holds seed-s data in every ring."""
    import torch
    from timing_common import kernels
    spec = sc.KERNELS[name]
    launchers, ptrs = [], []
    for s in range(sets):
        torch.manual_seed(s)
        launch, check, inf = kernels.make_skinny(spec["K"], M=spec["M"], N=spec["N"], tile=spec["tile"],
                                                 hints=spec.get("hints"))
        if s == 0:
            check()
        ptrs.append([int(t.data_ptr()) for t in inf["tensors"]])
        launchers.append(launch)
    return launchers, ptrs


def worker(spec):
    import torch
    from timing_common import boundary
    out, tag, k = spec["out"], spec["tag"], spec["scale"]
    rings, keep, info = [], [], []
    for size in SIZES[spec["kernel"]]:
        for i in range(RINGS):
            launchers, ptrs = build_ring(spec["kernel"], size)
            g, n, _ = sc.graph(launchers)
            rings.append((g, n))
            keep.append(launchers)
            info.append(dict(size=size, ring=i, n=n, first_ptr=ptrs[0][0]))
    torch.cuda.synchronize()
    sc.flush_read()
    rng = random.Random(zlib.crc32(tag.encode()))
    order = []
    for _ in range(ROUNDS):
        o = list(range(len(rings)))
        rng.shuffle(o)
        order += o
    segs = [(rings[0][0], PREHEAT_S * k)] + [(rings[j][0], BLOCK_S * k) for j in order]
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(1.0)
        r = boundary.run_chain(segs)
        time.sleep(1.0)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, rings=info, order=order, replays=int(r["replays"]), env=sc.environment()))


def describe(m):
    return f"{m['kernel']} proc {m['proc']}: {len(m['rings'])} rings, {m['replays']} replays"


def ring_means(out, tag):
    """{ring index: [block means]} (us per dispatch, the first SKIP_S of each block dropped)."""
    m = json.load(open(os.path.join(out, tag + ".json")))
    z = np.load(os.path.join(out, tag + "_replays.npz"))
    res = {}
    for b, j in enumerate(m["order"]):
        s = z["seg"] == b + 1
        span, end = z["us"][s], z["end_s"][s]
        t = end - (end[0] - span[0] / 1e6)
        res.setdefault(j, []).append(float(span[t > SKIP_S * m["scale"]].mean() / m["rings"][j]["n"]))
    return m, res


def summary(out):
    L = ["# Ring size and the allocation effect (E4)", "",
         f"Per process: {RINGS} rings of each size, all set s holding the same data, interleaved in {BLOCK_S:g} s "
         f"blocks ({ROUNDS} per ring) after {PREHEAT_S:g} s of the kernel itself. Ring value: the mean of its blocks. "
         "Ring SD: SD of the ring values of one size within a process (as % of their mean), pooled over processes. "
         "Window part: the SD a ring value would have from block noise alone (SD of a ring's block-to-block "
         "differences / 2). If each set's placement effect were independent, the ring SD would fall as "
         "1 / sqrt(sets).", ""]
    res = {}
    for p in sorted(glob.glob(os.path.join(out, "*_p*.json"))):
        tag = os.path.basename(p)[:-5]
        m, rm = ring_means(out, tag)
        k = m["kernel"]
        for j, blocks in rm.items():
            size = m["rings"][j]["size"]
            res.setdefault((k, size), []).append((m["proc"], float(np.mean(blocks)), blocks))
    for k, sizes in SIZES.items():
        rows = []
        base = None
        for size in sizes:
            xs = res.get((k, size), [])
            if not xs:
                continue
            var, dfs, win = 0.0, 0, []
            for proc in sorted({x[0] for x in xs}):
                v = np.array([x[1] for x in xs if x[0] == proc])
                var += ((v / v.mean() - 1) ** 2).sum() * 1e4
                dfs += len(v) - 1
            for _, mean, blocks in xs:
                if len(blocks) > 1:
                    win.append(100 * (blocks[1] / blocks[0] - 1) / 2)
            sd = float(np.sqrt(var / dfs)) if dfs else float("nan")
            wsd = float(np.sqrt(np.mean(np.square(win)))) if win else float("nan")
            base = base or (size, sd)
            rows.append([size, len(xs), f"{sd:.3f}", f"{wsd:.3f}",
                         f"{base[1] * np.sqrt(base[0] / size):.3f}",
                         ", ".join(f"{x[1]:.3f}" for x in sorted(xs, key=lambda x: (x[0], x[1])))])
        L += [f"## {k}", ""]
        L += sc.md_table(["sets per ring", "rings", "ring SD %", "window part %", "expected if independent %",
                          "ring values (us)"], rows)
        L.append("")
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    print(txt)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--kernels", default=",".join(SIZES))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    bus = sc.visible_bdf().split(":")[1]
    specs = [dict(tag=f"{kk}_b{bus}_p{p}", kernel=kk, proc=p, scale=a.scale)
             for p in range(a.procs) for kk in a.kernels.split(",")]
    sc.run_specs(__file__, specs, a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
