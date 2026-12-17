# do_bench and its cache flush against the recipe (MI355X)

do_bench's times are per kernel (one event pair each); the recipe's are the event span of a 4 ms graph replay divided by its dispatches.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## skinny64_bf16

GEMM M=64, N=65536, K=8192, 64x256 tile, BF16.

--full runs (one process per condition and repeat):

| condition | runs | us | SD between runs % | vs recipe % (95%) | verdict |
|---|---|---|---|---|---|
| cudagraph | 3 | 187.899 | 0.026 | -6.34 (-6.42 to -6.27) | changed |
| dobench_noflush | 3 | 203.130 | 0.062 | +1.25 (+1.12 to +1.38) | changed |
| dobench | 3 | 242.686 | 0.401 | +20.96 (+19.77 to +22.16) | changed |
| dobench_readflush | 3 | 202.438 | 0.058 | +0.90 (+0.78 to +1.02) | changed |
| recipe | 3 | 200.628 | 0.035 |  |  |

## gemm_pb_bf16

GEMM 4096x4096x8192, 256x256 tile (power-bound), BF16.

--full runs (one process per condition and repeat):

| condition | runs | us | SD between runs % | vs recipe % (95%) | verdict |
|---|---|---|---|---|---|
| cudagraph | 3 | 168.883 | 0.180 | -3.36 (-3.77 to -2.95) | changed |
| dobench_noflush | 3 | 169.088 | 0.134 | -3.24 (-3.54 to -2.94) | changed |
| dobench | 3 | 177.165 | 0.136 | +1.38 (+1.06 to +1.70) | changed |
| dobench_readflush | 3 | 169.558 | 0.141 | -2.97 (-3.29 to -2.66) | changed |
| recipe | 3 | 174.756 | 0.032 |  |  |

