"""Blog sweep: AITER's gfx950 Gluon compute-bound a16w16 kernel (a port of tutorial v9) at each large tile,
on every compute-heavy shape (>= 0.5 TFLOP per call) of AITER's tuned BF16 shape set
(experiments/aiter_lixun_shapes, listed in results/blog/gluon_tiles_shapes.json; mostly LM heads).

Each group is SHAPES_PER_GROUP shapes x TILES, in one process with the paired-block protocol of
blog_common. The three tiles of a shape share one set of rotating BF16 random-normal inputs. The clock
mode is whatever was set by hand; name runs with --suffix. Compare tiles within a shape only.

    HIP_VISIBLE_DEVICES=0 python3 blog_gluon_tiles.py --groups g00 --block-s 2 --rounds 3
    python3 blog_gluon_tiles.py --summary --out <dir>
"""

import json
import os

import blog_common as bc

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPE_FILE = os.environ.get("GLUON_TILES_SHAPES", os.path.join(HERE, "results", "blog", "gluon_tiles_shapes.json"))
TILES = [(256, 256), (256, 128), (128, 256)]
SHAPES_PER_GROUP = 6
MIN_COPIES = 4   # the LM-head weights and outputs are each larger than the caches


def shapes():
    s = json.load(open(SHAPE_FILE)) if os.path.exists(SHAPE_FILE) else []
    return sorted((tuple(x) for x in s), key=lambda x: (x[1], x[2], x[0]))


def cname(shape, tile):
    return f"{shape[0]}x{shape[1]}x{shape[2]}_{tile[0]}x{tile[1]}"


_S = shapes()
GROUPS = {f"g{i // SHAPES_PER_GROUP:02d}": dict(
    shapes=_S[i:i + SHAPES_PER_GROUP],
    conds=[cname(s, t) for s in _S[i:i + SHAPES_PER_GROUP] for t in TILES],
    baseline=cname(_S[i], TILES[0]),
    label="AITER Gluon a16w16, BF16, shapes " + ", ".join(f"{m}x{n}x{k}" for m, n, k in _S[i:i + SHAPES_PER_GROUP]) + ".")
    for i in range(0, len(_S), SHAPES_PER_GROUP)}


def build(spec):
    import torch

    from timing_common import kernels, rotation
    conds = []
    for M, N, K in GROUPS[spec["group"]]["shapes"]:
        sizes = dict(A=(M, K), B=(N, K), C=(M, N))
        nb = {k: v[0] * v[1] * 2 for k, v in sizes.items()}
        n = {k: rotation.copies(nb[k], MIN_COPIES) for k in sizes}
        torch.manual_seed(spec["seed"] * 1000 + M)
        t = {k: [rotation.fill(k, sizes[k], torch.bfloat16, "randn") if k != "C"
                 else torch.empty(sizes[k], device="cuda", dtype=torch.bfloat16) for _ in range(n[k])] for k in sizes}
        period = max(n.values())
        for tile in TILES:
            ls = []
            for j in range(period):
                launch, check, _ = kernels.make_skinny(K, M=M, N=N, tile=tile, dtype=torch.bfloat16,
                                                       x=t["A"][j % n["A"]], w=t["B"][j % n["B"]], y=t["C"][j % n["C"]])
                if j == 0:
                    check()
                ls.append(launch)
            conds.append(bc.graph_cond(cname((M, N, K), tile), ls, meta=dict(shape=(M, N, K), tile=tile, copies=n)))
    return conds, dict(shapes=GROUPS[spec["group"]]["shapes"], tiles=TILES)


def summary(outs, suffix=""):
    """Per shape: time, slowest-XCD clock and cycles of each tile; the time pick and the cycles pick."""
    rows = []
    for out in outs:
        for m in bc.runs(out):
            if m["tag"] != m["group"] + suffix:
                continue
            r = bc.block_rows(*bc.load(out, m["tag"]))
            res = bc.paired(r, m["conds"][0]["name"], [c["name"] for c in m["conds"]])
            for name, d in res.items():
                shape, tile = name.rsplit("_", 1)
                rows.append(dict(shape=shape, tile=tile, us=d["us"], clk=d["clk_slowest_mhz"], ppt=d["ppt"],
                                 cycles=d["us"] * d["clk_slowest_mhz"]))
    by = {}
    for d in rows:
        by.setdefault(d["shape"], {})[d["tile"]] = d
    return by


if __name__ == "__main__":
    bc.main(__file__, "gluon_tiles", GROUPS, build, "AITER Gluon a16w16: large tiles on AITER's compute-heavy shapes (MI355X)",
            intro=["Compare tiles within a shape. Each shape's three tiles share one set of rotating inputs."],
            label="shape and tile")
