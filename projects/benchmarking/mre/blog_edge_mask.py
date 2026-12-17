"""Blog sweep, mistake 7, fourth follow-up: a ragged M tile, clamped or masked, in one real LLM GEMM.

Qwen2.5-72B's MLP gate and up projections as one BF16 GEMM, x (M, 8192) @ w.T with w (59136, 8192),
for a 1,100-token prefill: M = 1100, which AITER's tile picker runs with 256x256 tiles, so the last
M tile holds 76 valid rows and 180 padding rows (14.1% of the computed rows). Two correct kernels:
  clamp    AITER's gfx950 a16w16 kernel as shipped: the padding rows load copies of the last row
  masked   the same kernel with a row mask on every load of A (timing_common.masked): the padding
           rows are zero-filled
both on the same random-normal data, each with its own rotating ring, in one process with the
paired-block protocol of blog_common (baseline clamp). No clock cap.

    HIP_VISIBLE_DEVICES=4 python3 blog_edge_mask.py          # -> results/blog/edge_mask/
    python3 blog_edge_mask.py --summary
"""

import blog_common as bc

SHAPE = dict(M=1100, N=59136, K=8192, tile=(256, 256), dtype="bfloat16")
GROUPS = {
    "qwen72_gateup_m1100": dict(kernel="gemm_pb", conds=["clamp", "masked"], baseline="clamp",
                                label="Qwen2.5-72B gate+up, M 1100 x N 59136 x K 8192, BF16, 256x256 tiles "
                                      "(AITER a16w16): 14.1% of the computed rows are padding."),
}


def build(spec):
    g = GROUPS[spec["group"]]
    conds = []
    for c in spec["conds"]:
        cond, _ = bc.kernel_cond(c, g["kernel"], seed=spec["seed"] * 100, masked=c == "masked", **SHAPE)
        conds.append(cond)
    return conds, dict(kernel=g["kernel"], shape=SHAPE)


if __name__ == "__main__":
    bc.main(__file__, "edge_mask", GROUPS, build, "A ragged M tile, clamped or masked (MI355X)",
            intro=["The same random-normal data for both kernels (same seed), each with its own rotating ring."],
            label="kernel")
