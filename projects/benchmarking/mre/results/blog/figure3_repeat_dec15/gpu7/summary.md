# A warm cache against a rotating ring (MI355X)

one_set replays the same graph on one set of buffers. HBM bytes per dispatch over the bytes the kernel moves: about 1 when every byte comes from HBM, lower when the caches serve it.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

Run `gemm_pb` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 120 s (12 rounds, PPT 0.90), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 189.197 | baseline | baseline | 1682 | 1591 | 1500 | 2000 | 1400 | 803 | 111 | 1.00 | 65.6 | 887 |
| one_set | 4 | 193.409 | +2.23 (0.04) | +6.38 (0.06) | 1751 | 1533 | 1500 | 2000 | 1391 | 862 | 57 | 0.84 | 67.0 | 151 |

![gemm_pb](fig_gemm_pb.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 189.197 | baseline | 1.000 | 1682 | 1400 | 1.00 |
| one_set | 193.409 | +2.23 | 0.174 | 1751 | 1391 | 0.84 |

## read64

64 MiB read.

Run `read64` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 20 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 11.803 | baseline | baseline | 2340 | 2267 | 1500 | 2000 | 1009 | 264 | 272 | 0.00 | 48.7 | 5689 |
| one_set | 4 | 10.596 | -10.22 (0.13) | -8.17 (0.14) | 2394 | 2388 | 1500 | 2000 | 726 | 289 | 48 | 0.00 | 48.5 | 3 |

![read64](fig_read64.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 11.803 | baseline | 1.000 | 2340 | 1009 | 0.00 |
| one_set | 10.596 | -10.22 | 0.000 | 2394 | 726 | 0.00 |

## glm5_m64

GLM-5 GEMM 64x4096x2048, BF16, AITER FlyDSL.

Run `glm5_m64` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 20 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 7.394 | baseline | baseline | 2391 | 2379 | 1500 | 2000 | 939 | 449 | 167 | 0.00 | 49.3 | 2338 |
| one_set | 4 | 5.856 | -20.79 (0.05) | -20.73 (0.02) | 2393 | 2385 | 1500 | 2000 | 842 | 536 | 52 | 0.00 | 49.9 | 87 |

![glm5_m64](fig_glm5_m64.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 7.394 | baseline | 0.984 | 2391 | 939 | 0.00 |
| one_set | 5.856 | -20.79 | 0.029 | 2393 | 842 | 0.00 |

