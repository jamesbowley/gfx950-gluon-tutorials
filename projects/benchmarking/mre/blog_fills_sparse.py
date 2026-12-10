"""Blog sweep, mistake 7, follow-up: input data with many zeros that a real workload could have.

blog_fills.py showed all zeros and all ones draw far less power than normal data. Here the power-bound GEMM
also runs on (timing_common.rotation.fill):
  binary   each element 0 or 1 at random
  relu     normal data with the negatives set to zero, as after a ReLU (about half zeros)
next to randn, zeros and ones, each fill with its own rotating ring, in one process with the paired-block
protocol of blog_common (baseline randn). No clock cap.

    HIP_VISIBLE_DEVICES=2 python3 blog_fills_sparse.py          # ~6 min -> results/blog/fills_sparse/
    python3 blog_fills_sparse.py --summary
"""

import blog_common as bc

GROUPS = {
    "gemm_pb": dict(kernel="gemm_pb", conds=["randn", "zeros", "ones", "binary", "relu"], baseline="randn",
                    label="GEMM 4096 x 4096 x 8192 (AITER a16w16), at the power limit."),
}


def build(spec):
    g = GROUPS[spec["group"]]
    conds = []
    for i, c in enumerate(spec["conds"]):
        cond, _ = bc.kernel_cond(c, g["kernel"], seed=spec["seed"] * 100 + i, fill=c)
        conds.append(cond)
    return conds, dict(kernel=g["kernel"])


if __name__ == "__main__":
    bc.main(__file__, "fills_sparse", GROUPS, build, "Input data with many zeros: time, clock and power (MI355X)",
            intro=["Each fill has its own rotating ring (per tensor, 512 MiB between uses of a copy, then a 512 MiB "
                   "read). binary: each element 0 or 1 at random. relu: normal data with the negatives set to zero. "
                   "Baseline: randn. amdgpu 6.19.14 and the December 10 firmware: not comparable with fills/."],
            label="fill")
