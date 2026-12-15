# A warm cache against a rotating ring (MI355X)

one_set replays on the first set of buffers. Estimated HBM bytes per dispatch are the measured GPU-wide HBM bandwidth times the mean time per dispatch, not a per-kernel counter.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

Run `gemm_pb` on 0000:95:00.0 (amd-smi 5): warm-up settled after 80 s (8 rounds, PPT 0.99), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 184.472 | baseline | baseline | 1697 | 1620 | 1500 | 2000 | 1401 | 788 | 116 | 1.00 | 62.7 | 910 |
| one_set | 4 | 178.460 | -3.26 (0.13) | +0.04 (0.09) | 1755 | 1673 | 1500 | 2000 | 1400 | 848 | 58 | 0.99 | 64.2 | 155 |

![gemm_pb](fig_gemm_pb.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 184.472 | baseline | 1.000 | 1697 | 1401 | 1.00 |
| one_set | 178.460 | -3.26 | 0.165 | 1755 | 1400 | 0.99 |

## read64

64 MiB read.

Run `read64` on 0000:95:00.0 (amd-smi 5): warm-up settled after 20 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 11.770 | baseline | baseline | 2337 | 2298 | 1500 | 2000 | 1006 | 255 | 275 | 0.00 | 47.5 | 5704 |
| one_set | 4 | 10.585 | -10.07 (0.16) | -7.97 (0.22) | 2391 | 2383 | 1500 | 2000 | 721 | 280 | 49 | 0.00 | 47.3 | 3 |

![read64](fig_read64.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 11.770 | baseline | 1.000 | 2337 | 1006 | 0.00 |
| one_set | 10.585 | -10.07 | 0.000 | 2391 | 721 | 0.00 |

## glm5_m64

GLM-5 GEMM 64x4096x2048, BF16, AITER FlyDSL.

Run `glm5_m64` on 0000:95:00.0 (amd-smi 5): warm-up settled after 20 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 7.384 | baseline | baseline | 2392 | 2379 | 1500 | 2000 | 952 | 433 | 169 | 0.00 | 47.9 | 2341 |
| one_set | 4 | 5.859 | -20.65 (0.06) | -20.62 (0.07) | 2393 | 2381 | 1500 | 2000 | 819 | 515 | 53 | 0.00 | 48.4 | 87 |

![glm5_m64](fig_glm5_m64.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 7.384 | baseline | 0.984 | 2392 | 952 | 0.00 |
| one_set | 5.859 | -20.65 | 0.029 | 2393 | 819 | 0.00 |

## read1m

1 MiB read.

Run `read1m` on 0000:95:00.0 (amd-smi 5): warm-up settled after 20 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 2.285 | baseline | baseline | 2393 | 2387 | 1500 | 2000 | 414 | 125 | 71 | 0.00 | 42.2 | 473 |
| one_set | 4 | 1.983 | -13.24 (0.10) | -13.14 (0.03) | 2395 | 2389 | 1500 | 2000 | 363 | 129 | 48 | 0.00 | 42.0 | 17 |

![read1m](fig_read1m.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 2.285 | baseline | 1.031 | 2393 | 414 | 0.00 |
| one_set | 1.983 | -13.24 | 0.031 | 2395 | 363 | 0.00 |

