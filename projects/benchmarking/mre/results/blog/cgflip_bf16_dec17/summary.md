# Does do_bench's writing flush favour .cg loads? (MI355X)

do_bench's times are per kernel (one event pair each); the recipe's are the event span of a 4 ms graph replay divided by its dispatches. Every condition runs AITER's kernel with LOAD_CACHE set ('' for default, '.cg').

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## m512_bf16

GEMM 512x32768x8192, 256x256 tile, BF16.

--full runs (one process per condition and repeat):

| condition | runs | us | SD between runs % | vs recipe_def % (95%) | verdict |
|---|---|---|---|---|---|
| dobench_cg | 3 | 196.755 | 2.514 | -1.23 (-7.39 to +4.93) | undetermined |
| dobench_def | 3 | 229.740 | 0.190 | +15.33 (+14.84 to +15.81) | changed |
| readflush_cg | 3 | 202.152 | 0.674 | +1.48 (-0.19 to +3.15) | undetermined |
| readflush_def | 3 | 189.255 | 0.059 | -4.99 (-5.14 to -4.85) | changed |
| recipe_cg | 3 | 203.517 | 0.057 | +2.16 (+2.01 to +2.32) | changed |
| recipe_def | 3 | 199.204 | 0.072 |  |  |

