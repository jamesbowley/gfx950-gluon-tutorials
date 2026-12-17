# A warm cache against a rotating ring (MI355X)

one_set replays on the first set of buffers. Estimated HBM bytes per dispatch are the measured GPU-wide HBM bandwidth times the mean time per dispatch, not a per-kernel counter.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb_bf16_split

GEMM 4096x4096x8192, 256x256 tile (power-bound), BF16. Only C, or only A and B, rotate.

Run `gemm_pb_bf16_split` on 0000:95:00.0 (amd-smi 5): warm-up settled after 80 s (4 rounds, PPT 0.96), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 175.076 | baseline | baseline | 1778 | 1712 | 1500 | 2000 | 1400 | 800 | 118 | 0.99 | 61.7 | 958 |
| one_set | 4 | 169.477 | -3.20 (0.07) | -0.43 (0.16) | 1828 | 1762 | 1500 | 2000 | 1398 | 860 | 58 | 0.96 | 63.1 | 159 |
| rot_C | 4 | 169.671 | -3.09 (0.03) | -0.74 (0.26) | 1821 | 1761 | 1500 | 2000 | 1399 | 860 | 60 | 0.96 | 63.2 | 198 |
| rot_AB | 4 | 174.730 | -0.20 (0.12) | -0.00 (0.07) | 1781 | 1716 | 1500 | 2000 | 1400 | 803 | 115 | 0.99 | 61.7 | 906 |

![gemm_pb_bf16_split](fig_gemm_pb_bf16_split.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | HBM MiB per dispatch | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|---|
| rotating | 175.076 | baseline | 1.000 | 160.003 | 1778 | 1400 | 0.99 |
| one_set | 169.477 | -3.20 | 0.161 | 25.741 | 1828 | 1398 | 0.96 |
| rot_C | 169.671 | -3.09 | 0.200 | 32.006 | 1821 | 1399 | 0.96 |
| rot_AB | 174.730 | -0.20 | 0.944 | 150.977 | 1781 | 1400 | 0.99 |

## glm5_m64_split

GLM-5 GEMM 64x4096x2048, BF16, AITER FlyDSL.. rotating: only B (the weights) rotates; rot_<T>: only the tensors T rotate, A and C over 2048 copies.

Run `glm5_m64_split` on 0000:95:00.0 (amd-smi 5): warm-up settled after 50 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 7.339 | baseline | baseline | 2390 | 2376 | 1500 | 2000 | 900 | 430 | 169 | 0.00 | 47.6 | 2356 |
| one_set | 4 | 5.865 | -20.09 (0.09) | -20.00 (0.07) | 2393 | 2382 | 1500 | 2000 | 814 | 516 | 54 | 0.00 | 48.0 | 87 |
| rot_C | 4 | 6.111 | -16.73 (0.09) | -16.60 (0.14) | 2394 | 2384 | 1500 | 2000 | 794 | 494 | 54 | 0.00 | 47.9 | 86 |
| rot_A | 4 | 6.372 | -13.18 (0.10) | -13.08 (0.11) | 2393 | 2380 | 1500 | 2000 | 751 | 476 | 59 | 0.00 | 47.6 | 117 |
| rot_ABC | 4 | 7.448 | +1.48 (0.06) | +1.53 (0.19) | 2391 | 2378 | 1500 | 2000 | 926 | 428 | 170 | 0.00 | 47.6 | 2358 |

![glm5_m64_split](fig_glm5_m64_split.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | HBM MiB per dispatch | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|---|
| rotating | 7.339 | baseline | 0.984 | 16.488 | 2390 | 900 | 0.00 |
| one_set | 5.865 | -20.09 | 0.029 | 0.487 | 2393 | 814 | 0.00 |
| rot_C | 6.111 | -16.73 | 0.030 | 0.500 | 2394 | 794 | 0.00 |
| rot_A | 6.372 | -13.18 | 0.042 | 0.711 | 2393 | 751 | 0.00 |
| rot_ABC | 7.448 | +1.48 | 1.000 | 16.750 | 2391 | 926 | 0.00 |

