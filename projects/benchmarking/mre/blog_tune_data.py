"""Blog sweep, mistake 7, sixth follow-up: does the best tile for a shape depend on the data it is tuned with?

Nemotron-H's FFN down projections, x (M, FFN) @ w.T with w (hidden, FFN), whose input is the output of
a squared ReLU, at round prefill sizes. AITER's gfx950 a16w16 kernel with each tile in TILES, on:
  bf16_randn   BF16, both inputs normal (what a tuning sweep usually feeds)
  bf16_relu2   BF16, the activations after a squared ReLU with 90% zeros, the weights normal
  fp16_randn   FP16, both inputs normal
every combination with its own rotating ring, in one process with the paired-block protocol of
blog_common (baseline bf16_randn at 256x256). No clock cap. The question: for each data, which tile
is fastest, and does the answer change?

    HIP_VISIBLE_DEVICES=2 python3 blog_tune_data.py --groups nh56_down_m8192   # one group per GPU
    python3 blog_tune_data.py --summary --out <dir>
"""

import blog_common as bc

TILES = [(256, 256), (256, 128), (128, 256), (128, 128)]
DATA = dict(bf16_randn=("bfloat16", "randn"), bf16_relu2=("bfloat16", "relu2_90/randn"),
            fp16_randn=("float16", "randn"))
# min_copies: fewer copies of the 56B shape's 0.5 GiB tensors, so twelve rings fit in memory (each copy
# is already larger than the caches)
SHAPES = dict(nh56_down=dict(N=8192, K=32768, min_copies=4, label="Nemotron-H-56B down projection"),
              nh8_down=dict(N=4096, K=21504, min_copies=None, label="Nemotron-H-8B down projection"))
CONDS = [f"{d}_{bm}x{bn}" for d in DATA for bm, bn in TILES]
GROUPS = {
    f"{s}_m{m}": dict(M=m, shape=s, conds=CONDS, baseline="bf16_randn_256x256",
                      label=f"{v['label']}: M {m} x N {v['N']} x K {v['K']}, AITER a16w16.")
    for s, v in SHAPES.items() for m in (4096, 8192)
}


def build(spec):
    g = GROUPS[spec["group"]]
    sh = SHAPES[g["shape"]]
    conds = []
    for c in spec["conds"]:
        d, tile = c.rsplit("_", 1)
        bm, bn = map(int, tile.split("x"))
        dtype, fill = DATA[d]
        cond, _ = bc.kernel_cond(c, "gemm_pb", seed=spec["seed"] * 100 + list(DATA).index(d), min_copies=sh["min_copies"],
                                 M=g["M"], N=sh["N"], K=sh["K"], tile=(bm, bn), dtype=dtype, fill=fill)
        conds.append(cond)
    return conds, dict(M=g["M"], N=sh["N"], K=sh["K"], tiles=TILES, data=DATA)


if __name__ == "__main__":
    bc.main(__file__, "tune_data", GROUPS, build,
            "Tile choice against the data it is tuned with (MI355X)",
            intro=["Each data and tile has its own rotating ring. relu2: the activations only, 90% zeros, the "
                   "nonzero values squared; the weights stay normal."],
            label="data and tile")
