"""Blog sweep, mistake 7, second follow-up: input statistics that a real layer has.

The power-bound GEMM (x @ w.T, x the activations A, w the weights B) on (timing_common.rotation.fill):
  randn       both normal (the baseline)
  relu_both   both after a ReLU (about half zeros): the blog's first post-ReLU run
  relu_x      only the activations after a ReLU; the weights stay normal, as in a down projection
  relu90_x    the activations after a ReLU whose pre-activations sit below zero: 90% zeros (OPT-like)
  relu97_x    the same with 97% zeros (T5-Base-like)
  swiglu_x    the activations silu(gate) * up on normal pre-activations (DeepSeek V4, Kimi K3 class)
  pad25z_x    a ragged (MoE) GEMM's padding: the last 25% of every 256-row tile reads as zeros (masked loads)
  pad25r_x    the same rows repeat the tile's first rows instead (row index wrapped with % M)
  pad50z_x, pad50r_x   the same with half of every tile padding
each with its own rotating ring, in one process with the paired-block protocol of blog_common (baseline
randn). The clock mode is whatever was set by hand before the run; name it with --suffix.

    HIP_VISIBLE_DEVICES=3 python3 blog_fills_model.py                    # ~8 min -> results/blog/fills_model/
    HIP_VISIBLE_DEVICES=3 python3 blog_fills_model.py --suffix _sclk2080 # after amd-smi set -g 3 -L sclk max 2080
    python3 blog_fills_model.py --summary
"""

import blog_common as bc

FILL_OF = dict(randn="randn", relu_both="relu", relu_x="relu/randn", relu90_x="relu90/randn",
               relu97_x="relu97/randn", swiglu_x="swiglu/randn", pad25z_x="pad25z/randn",
               pad25r_x="pad25r/randn", pad50z_x="pad50z/randn", pad50r_x="pad50r/randn")
GROUPS = {
    "gemm_pb": dict(kernel="gemm_pb", conds=list(FILL_OF), baseline="randn",
                    label="GEMM 4096 x 4096 x 8192 (AITER a16w16), at the power limit."),
}


def build(spec):
    g = GROUPS[spec["group"]]
    conds = []
    for i, c in enumerate(spec["conds"]):
        cond, _ = bc.kernel_cond(c, g["kernel"], seed=spec["seed"] * 100 + i, fill=FILL_OF[c])
        conds.append(cond)
    return conds, dict(kernel=g["kernel"], fills=FILL_OF)


if __name__ == "__main__":
    bc.main(__file__, "fills_model", GROUPS, build, "Input statistics of real layers: time, clock and power (MI355X)",
            intro=["Each fill has its own rotating ring. The `_x` fills change only the activations (A); the weights "
                   "(B) stay normal. Baseline: randn for both. Padding rows are the last rows of every 256-row tile: "
                   "`z` reads them as zeros, `r` repeats the tile's first rows."],
            label="fill")
