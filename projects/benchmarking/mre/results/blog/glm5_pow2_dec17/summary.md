# GLM-5 one-set time at powers of two in K (MI355X)

All conditions in one process, interleaved in shuffled rounds of blocks after a warm-up on the mix.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## glm5_pow2

GLM-5 GEMM 64x4096xK, BF16, AITER FlyDSL, one set of inputs replayed.

Run `glm5_pow2` on 0000:75:00.0 (amd-smi 3): warm-up settled after 72 s (2 rounds, PPT 0.00), then 4 measured rounds of 4 s blocks.

| condition | rounds | us per dispatch | vs k2048 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k960 | 4 | 3.512 | -40.46 (0.10) | -40.50 (0.04) | 2391 | 2381 | 1500 | 2000 | 682 | 451 | 53 | 0.00 | 46.3 | 130 |
| k1024 | 4 | 3.591 | -39.11 (0.21) | -39.20 (0.05) | 2389 | 2377 | 1500 | 2000 | 703 | 469 | 53 | 0.00 | 47.1 | 130 |
| k1088 | 4 | 3.832 | -35.02 (0.12) | -35.05 (0.09) | 2392 | 2383 | 1500 | 2000 | 704 | 470 | 53 | 0.00 | 46.9 | 122 |
| k1984 | 4 | 5.388 | -8.65 (0.07) | -8.56 (0.02) | 2395 | 2388 | 1500 | 2000 | 851 | 592 | 51 | 0.00 | 50.6 | 85 |
| k2048 | 4 | 5.898 | baseline | baseline | 2393 | 2385 | 1500 | 2000 | 845 | 555 | 53 | 0.00 | 49.5 | 88 |
| k2112 | 4 | 5.643 | -4.33 (0.15) | -4.26 (0.07) | 2395 | 2389 | 1500 | 2000 | 852 | 599 | 51 | 0.00 | 51.3 | 86 |
| k4032 | 4 | 9.586 | +62.53 (0.14) | +62.66 (0.03) | 2395 | 2386 | 1500 | 2000 | 1002 | 662 | 50 | 0.00 | 54.2 | 54 |
| k4096 | 4 | 9.874 | +67.42 (0.12) | +67.34 (0.05) | 2392 | 2379 | 1500 | 2000 | 921 | 645 | 50 | 0.00 | 53.2 | 53 |
| k4160 | 4 | 9.822 | +66.53 (0.23) | +66.62 (0.07) | 2394 | 2386 | 1500 | 2000 | 945 | 665 | 50 | 0.01 | 54.3 | 53 |

![glm5_pow2](fig_glm5_pow2.png)

| power-of-two K | us at K - 64 | us at K | us at K + 64 | K against the straight line through its neighbours % | K - 64 against K % |
|---|---|---|---|---|---|
| 1024 | 3.512 | 3.591 | 3.832 | -2.20 | -2.22 |
| 2048 | 5.388 | 5.898 | 5.643 | +6.94 | -8.65 |
| 4096 | 9.586 | 9.874 | 9.822 | +1.75 | -2.92 |

