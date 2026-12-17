"""Blog sweep: tile choice and padding fill together, on DeepSeek V4's LM head split two ways.

x (M, 4096) @ w.T with w (64640, 4096), BF16, at decode batches M in MS. AITER's gfx950 Gluon a16w16
kernel with each tile in TILES and each way of filling a ragged last M tile:
  clamp   as shipped: the padded rows load copies of the last real row
  mask    timing_common.masked: the padded rows are zero-filled by masked buffer loads
At M = 384 a 256-row tile computes 512 rows (a quarter padding) and a 128-row tile exactly 384, so
masking only changes the 256-row tile; at M = 320 both tiles pad. Every config of a shape shares one
set of rotating random-normal inputs; clamped and masked outputs are checked to be identical. One
process per shape with the paired-block protocol of blog_common (baseline 256x256 clamp). The clock
mode is whatever was set by hand; name runs with --suffix.

    HIP_VISIBLE_DEVICES=0 python3 blog_pad_tiles.py --groups m384
"""

import blog_common as bc

N, K = 64640, 4096
MS = (320, 352, 384)
TILES = [(256, 256), (128, 256)]
FILLS = ("clamp", "mask")
MIN_COPIES = 4
CONDS = [f"{bm}x{bn}_{f}" for bm, bn in TILES for f in FILLS]
GROUPS = {f"m{m}": dict(M=m, conds=CONDS, baseline=CONDS[0],
                        label=f"DeepSeek V4 LM head split two ways: M {m} x N {N} x K {K}, BF16, AITER Gluon a16w16.")
          for m in MS}


def build(spec):
    import torch

    from timing_common import kernels, rotation
    M = GROUPS[spec["group"]]["M"]
    sizes = dict(A=(M, K), B=(N, K), C=(M, N))
    n = {k: rotation.copies(v[0] * v[1] * 2, MIN_COPIES) for k, v in sizes.items()}
    torch.manual_seed(spec["seed"] * 1000 + M)
    t = {k: [rotation.fill(k, sizes[k], torch.bfloat16, "randn") if k != "C"
             else torch.empty(sizes[k], device="cuda", dtype=torch.bfloat16) for _ in range(n[k])] for k in sizes}
    period = max(n.values())
    conds, outs = [], {}
    for c in spec["conds"]:
        tile, fill = c.split("_")
        bm, bn = map(int, tile.split("x"))
        ls = []
        for j in range(period):
            launch, check, _ = kernels.make_skinny(K, M=M, N=N, tile=(bm, bn), dtype=torch.bfloat16, masked=fill == "mask",
                                                   x=t["A"][j % n["A"]], w=t["B"][j % n["B"]], y=t["C"][j % n["C"]])
            if j == 0:
                check()
                outs[c] = t["C"][0].clone()
            ls.append(launch)
        conds.append(bc.graph_cond(c, ls, meta=dict(tile=(bm, bn), fill=fill, copies=n)))
    identical = {f"{bm}x{bn}": torch.equal(outs[f"{bm}x{bn}_clamp"], outs[f"{bm}x{bn}_mask"])
                 for bm, bn in TILES if f"{bm}x{bn}_clamp" in outs and f"{bm}x{bn}_mask" in outs}
    assert all(identical.values()), f"masked and clamped outputs differ: {identical}"
    return conds, dict(M=M, N=N, K=K, outputs_identical=identical)


if __name__ == "__main__":
    bc.main(__file__, "pad_tiles", GROUPS, build, "Tile and padding fill on DeepSeek V4's split LM head (MI355X)",
            intro=["clamp: padded rows copy the last real row (as shipped); mask: padded rows are zero-filled. "
                   "Outputs are checked to be identical."],
            label="tile and fill")
