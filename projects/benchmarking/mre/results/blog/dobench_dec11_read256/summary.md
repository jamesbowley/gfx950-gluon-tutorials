# do_bench and its cache flush against the recipe (MI355X)

do_bench's times are per kernel (one event pair each); the recipe's are the event span of a 4 ms graph replay divided by its dispatches.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## skinny64

GEMM M=64, N=65536, K=8192, 64x256 tile.

Run `skinny64` on 0000:95:00.0 (amd-smi 5): warm-up settled after 30 s (2 rounds, PPT 0.08), then 4 measured rounds of 5 s blocks.

| method | rounds | us per dispatch | vs dobench % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dobench | 4 | 243.638 | baseline | baseline | 2328 | 2289 | 1500 | 2000 | 1113 | 378 | 262 | 0.06 | 49.3 | 4842 |
| dobench_readflush | 4 | 203.224 | -16.59 (0.20) | -16.03 (0.10) | 2344 | 2303 | 1500 | 2000 | 1201 | 415 | 274 | 0.07 | 50.0 | 5300 |
| dobench_noflush | 4 | 204.045 | -16.25 (0.12) | -14.45 (0.08) | 2378 | 2366 | 1500 | 2000 | 1227 | 450 | 270 | 0.13 | 50.1 | 5129 |

![skinny64](fig_skinny64.png)

Per-call read flush: 256 MiB.

| method | us | rate | vs dobench % | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| dobench | 243.638 | 282 TFLOPS | baseline | 2328 | 1113 | 0.06 |
| dobench_readflush | 203.224 | 338 TFLOPS | -16.59 | 2344 | 1201 | 0.07 |
| dobench_noflush | 204.045 | 337 TFLOPS | -16.25 | 2378 | 1227 | 0.13 |

