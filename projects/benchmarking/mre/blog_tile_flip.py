"""Blog sweep: shapes where a smaller tile may beat 256x256, and how much of that is clock.

Real LLM projections at round prefill sizes where AITER's tile cost model picks 256x128 by a few
percent: the 256x256 grid ends in a partial wave that the smaller tile fills. AITER's gfx950 a16w16
kernel with each tile in TILES on BF16 normal inputs, every tile with its own rotating ring, in one
process with the paired-block protocol of blog_common (baseline 256x256). No clock cap. If the
smaller tile wins partly through a higher clock, holding both tiles at one clock would favour 256x256.

    HIP_VISIBLE_DEVICES=2 python3 blog_tile_flip.py --groups llama70b_qkv_m2048   # one group per GPU
"""

import blog_common as bc

TILES = [(256, 256), (256, 128), (128, 256)]
SHAPES = {
    "llama70b_qkv_m2048": dict(M=2048, N=10240, K=8192, label="Llama-3-70B QKV projection"),
    "qwen3_32b_down_m4096": dict(M=4096, N=5120, K=25600, label="Qwen3-32B down projection"),
    "llama8b_qkv_m4096": dict(M=4096, N=6144, K=4096, label="Llama-3-8B QKV projection"),
    "llama405b_qkv_m1024": dict(M=1024, N=18432, K=16384, label="Llama-3-405B QKV projection"),
    "nemotronh8b_up_m1024": dict(M=1024, N=21504, K=4096, label="Nemotron-H-8B up projection"),
}
CONDS = [f"{bm}x{bn}" for bm, bn in TILES]
GROUPS = {g: dict(conds=CONDS, baseline="256x256",
                  label=f"{v['label']}: M {v['M']} x N {v['N']} x K {v['K']}, BF16, AITER a16w16.")
          for g, v in SHAPES.items()}


def build(spec):
    s = SHAPES[spec["group"]]
    conds = []
    for c in spec["conds"]:
        bm, bn = map(int, c.split("x"))
        cond, _ = bc.kernel_cond(c, "gemm_pb", seed=spec["seed"] * 100, M=s["M"], N=s["N"], K=s["K"],
                                 tile=(bm, bn), dtype="bfloat16", fill="randn")
        conds.append(cond)
    return conds, dict(shape=s, tiles=TILES)


if __name__ == "__main__":
    bc.main(__file__, "tile_flip", GROUPS, build, "Tiles near a partial last wave (MI355X)",
            intro=["Same random-normal BF16 data for every tile (same seed), each with its own rotating ring."],
            label="tile")
