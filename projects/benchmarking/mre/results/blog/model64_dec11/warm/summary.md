# A warm cache against a rotating ring (MI355X)

one_set replays the same graph on one set of buffers. HBM bytes per dispatch over the bytes the kernel moves: about 1 when every byte comes from HBM, lower when the caches serve it.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

Run `gemm_pb` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 130 s (13 rounds, PPT 0.90), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 189.190 | baseline | baseline | 1683 | 1592 | 1500 | 2000 | 1400 | 803 | 111 | 1.00 | 64.8 | 887 |
| one_set | 4 | 192.910 | +1.97 (0.15) | +6.16 (0.31) | 1752 | 1536 | 1500 | 2000 | 1392 | 862 | 56 | 0.85 | 66.2 | 150 |

![gemm_pb](fig_gemm_pb.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 189.190 | baseline | 1.000 | 1683 | 1400 | 1.00 |
| one_set | 192.910 | +1.97 | 0.173 | 1752 | 1392 | 0.85 |

## read64

64 MiB read.

Run `read64` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 20 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 11.794 | baseline | baseline | 2343 | 2279 | 1500 | 2000 | 1007 | 264 | 271 | 0.00 | 48.2 | 5693 |
| one_set | 4 | 10.575 | -10.34 (0.08) | -8.39 (0.08) | 2394 | 2389 | 1500 | 2000 | 724 | 289 | 48 | 0.00 | 48.1 | 3 |

![read64](fig_read64.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 11.794 | baseline | 1.000 | 2343 | 1007 | 0.00 |
| one_set | 10.575 | -10.34 | 0.000 | 2394 | 724 | 0.00 |

## glm5_m64

GLM-5 GEMM 64x4096x2048, BF16, AITER FlyDSL.

Run `glm5_m64` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 20 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 7.363 | baseline | baseline | 2391 | 2378 | 1500 | 2000 | 912 | 446 | 167 | 0.00 | 48.9 | 2348 |
| one_set | 4 | 5.857 | -20.45 (0.09) | -20.35 (0.08) | 2394 | 2385 | 1500 | 2000 | 838 | 537 | 52 | 0.00 | 49.4 | 88 |

![glm5_m64](fig_glm5_m64.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 7.363 | baseline | 0.984 | 2391 | 912 | 0.00 |
| one_set | 5.857 | -20.45 | 0.029 | 2394 | 838 | 0.00 |

