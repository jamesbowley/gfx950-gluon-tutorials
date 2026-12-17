"""Blog sweep, mistake 7: what the input data does to time, clock and power.

Each kernel is timed on inputs initialised six ways (timing_common.rotation.FILLS: randn, zeros, ones,
trig as hipBLASLt's trig_float, uniform -1 to 1, hpl's uniform -0.5 to 0.5), each fill with its own rotating
ring, all in one process with the paired-block protocol of blog_common (baseline randn). gemm_pb also runs
randn in bf16; the _bf16 groups generate every fill in BF16 (A, B and C BF16). skinny64's rings use at least 8 copies per tensor instead of 32 (each fill's B ring is then
8 GiB, not 32), so its allocation average is over fewer placements.

    HIP_VISIBLE_DEVICES=6 python3 blog_fills.py                  # ~18 min -> results/blog/fills/
    HIP_VISIBLE_DEVICES=6 python3 blog_fills.py --groups gemm_pb --full
    python3 blog_fills.py --summary
"""

import blog_common as bc
from timing_common.rotation import FILLS

FILL_CONDS = list(FILLS)
GROUPS = {
    "gemm_pb": dict(kernel="gemm_pb", conds=FILL_CONDS + ["randn_bf16"], baseline="randn",
                    label="GEMM 4096 x 4096 x 8192 (AITER a16w16), at the power limit."),
    "gemm_short_pb": dict(kernel="gemm_short_pb", conds=FILL_CONDS, baseline="randn",
                          label="GEMM 4096 x 4096 x 1024, at the power limit most of the time."),
    "gemm_lp": dict(kernel="gemm_lp", conds=FILL_CONDS, baseline="randn",
                    label="GEMM 2048 x 2048 x 8192, below the power limit."),
    "skinny64": dict(kernel="skinny64", conds=FILL_CONDS, baseline="randn", min_copies=8,
                     label="GEMM M = 64, N = 65536, K = 8192, memory-bound."),
    "gemm_pb_bf16": dict(kernel="gemm_pb_bf16", conds=FILL_CONDS, baseline="randn",
                         label="GEMM 4096 x 4096 x 8192 (AITER a16w16), BF16, at the power limit."),
    "gemm_lp_bf16": dict(kernel="gemm_lp_bf16", conds=FILL_CONDS, baseline="randn",
                         label="GEMM 2048 x 2048 x 8192, BF16, below the power limit."),
    "skinny64_bf16": dict(kernel="skinny64_bf16", conds=FILL_CONDS, baseline="randn", min_copies=8,
                          label="GEMM M = 64, N = 65536, K = 8192, BF16, memory-bound."),
}


def build(spec):
    g = GROUPS[spec["group"]]
    conds = []
    for i, c in enumerate(spec["conds"]):
        kw = dict(fill="randn", dtype="bfloat16") if c == "randn_bf16" else dict(fill=c)
        cond, _ = bc.kernel_cond(c, g["kernel"], seed=spec["seed"] * 100 + i, min_copies=g.get("min_copies"), **kw)
        conds.append(cond)
    return conds, dict(kernel=g["kernel"])


if __name__ == "__main__":
    bc.main(__file__, "fills", GROUPS, build, "Input data: time, clock and power by fill (MI355X)",
            intro=["Each fill has its own rotating ring (per tensor, 512 MiB between uses of a copy, then a 512 MiB "
                   "read). The output C is never initialised. Baseline: randn (normal, the default everywhere else "
                   "in this study)."], label="fill")
