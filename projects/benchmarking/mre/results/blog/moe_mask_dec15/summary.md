# MoE padding rows, repeated or masked, in tokenspeed's BF16 prefill route GEMMs (MI355X)

Same inputs, weights and routing for both kernels; the outputs are checked to be identical before timing. Padding: the share of the rows the GEMMs compute that are padding, from the route counts of the local experts, averaged over the rotated routing sets.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## k3_t4096

Kimi K3 routed experts (latent 3584, hidden 3072, 896 experts, top-16, EP8: 112 local), 4096 tokens, BF16, tokenspeed route GEMMs.

Run `k3_t4096` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 80 s (8 rounds, PPT 0.59), then 4 measured rounds of 5 s blocks.

| kernel | rounds | us per dispatch | vs shipped % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 4 | 1535.127 | baseline | baseline | 2163 | 2107 | 1500 | 2000 | 1365 | 547 | 274 | 0.71 | 54.6 | 5332 |
| masked | 4 | 1534.883 | -0.02 (0.03) | +2.35 (0.44) | 2214 | 2164 | 1500 | 2000 | 1329 | 519 | 274 | 0.49 | 53.5 | 5332 |

![k3_t4096](fig_k3_t4096_k3_t4096.png)

Run `k3_t4096_sclk1800` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 20 s (2 rounds, PPT 0.08), then 4 measured rounds of 5 s blocks.

| kernel | rounds | us per dispatch | vs shipped % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 4 | 1574.990 | baseline | baseline | 1654 | 1609 | 1500 | 2000 | 1176 | 391 | 269 | 0.12 | 51.3 | 5197 |
| masked | 4 | 1573.039 | -0.12 (0.11) | +1.17 (0.69) | 1675 | 1639 | 1500 | 2000 | 1140 | 362 | 269 | 0.04 | 51.1 | 5203 |

![k3_t4096](fig_k3_t4096_k3_t4096_sclk1800.png)

Run `k3_t4096_sclk2080` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 20 s (2 rounds, PPT 0.19), then 4 measured rounds of 5 s blocks.

| kernel | rounds | us per dispatch | vs shipped % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 4 | 1549.430 | baseline | baseline | 1899 | 1844 | 1500 | 2000 | 1244 | 444 | 272 | 0.25 | 52.1 | 5284 |
| masked | 4 | 1550.941 | +0.10 (0.04) | +1.41 (0.03) | 1924 | 1874 | 1500 | 2000 | 1203 | 412 | 272 | 0.12 | 51.7 | 5278 |

![k3_t4096](fig_k3_t4096_k3_t4096_sclk2080.png)

## k3_t8192

Kimi K3 routed experts (latent 3584, hidden 3072, 896 experts, top-16, EP8: 112 local), 8192 tokens, BF16, tokenspeed route GEMMs.

Run `k3_t8192` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 80 s (8 rounds, PPT 0.97), then 4 measured rounds of 5 s blocks.

| kernel | rounds | us per dispatch | vs shipped % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 4 | 1858.277 | baseline | baseline | 1757 | 1677 | 1500 | 2000 | 1400 | 589 | 258 | 1.00 | 57.8 | 4836 |
| masked | 4 | 1818.840 | -2.12 (0.04) | +9.33 (0.11) | 1962 | 1889 | 1500 | 2000 | 1396 | 587 | 261 | 0.95 | 57.4 | 4941 |

![k3_t8192](fig_k3_t8192_k3_t8192.png)

Run `k3_t8192_sclk1800` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 20 s (2 rounds, PPT 0.32), then 4 measured rounds of 5 s blocks.

| kernel | rounds | us per dispatch | vs shipped % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 4 | 1944.427 | baseline | baseline | 1539 | 1469 | 1500 | 2000 | 1282 | 507 | 252 | 0.40 | 54.8 | 4621 |
| masked | 4 | 1912.012 | -1.67 (0.12) | +1.41 (0.32) | 1587 | 1524 | 1500 | 2000 | 1214 | 451 | 254 | 0.25 | 52.7 | 4699 |

![k3_t8192](fig_k3_t8192_k3_t8192_sclk1800.png)

Run `k3_t8192_sclk2080` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 80 s (8 rounds, PPT 0.72), then 4 measured rounds of 5 s blocks.

| kernel | rounds | us per dispatch | vs shipped % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 4 | 1853.323 | baseline | baseline | 1753 | 1669 | 1500 | 2000 | 1398 | 584 | 259 | 0.97 | 58.9 | 4849 |
| masked | 4 | 1837.814 | -0.84 (0.10) | +2.83 (0.08) | 1817 | 1745 | 1500 | 2000 | 1314 | 520 | 260 | 0.49 | 56.5 | 4890 |

![k3_t8192](fig_k3_t8192_k3_t8192_sclk2080.png)

## k3_t16384

Kimi K3 routed experts (latent 3584, hidden 3072, 896 experts, top-16, EP8: 112 local), 16384 tokens, BF16, tokenspeed route GEMMs.

Run `k3_t16384` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 80 s (8 rounds, PPT 0.82), then 4 measured rounds of 5 s blocks.

| kernel | rounds | us per dispatch | vs shipped % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 4 | 3587.093 | baseline | baseline | 1922 | 1845 | 1500 | 2000 | 1381 | 573 | 263 | 0.86 | 56.9 | 4984 |
| masked | 4 | 3574.098 | -0.36 (0.02) | +3.12 (0.08) | 1990 | 1912 | 1500 | 2000 | 1354 | 552 | 264 | 0.78 | 55.9 | 5003 |

![k3_t16384](fig_k3_t16384_k3_t16384.png)

Run `k3_t16384_sclk1800` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 20 s (2 rounds, PPT 0.45), then 4 measured rounds of 5 s blocks.

| kernel | rounds | us per dispatch | vs shipped % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 4 | 3670.393 | baseline | baseline | 1606 | 1529 | 1500 | 2000 | 1239 | 463 | 259 | 0.52 | 52.8 | 4872 |
| masked | 4 | 3667.062 | -0.09 (0.18) | +0.10 (0.43) | 1609 | 1544 | 1500 | 2000 | 1194 | 427 | 259 | 0.39 | 51.7 | 4876 |

![k3_t16384](fig_k3_t16384_k3_t16384_sclk1800.png)

Run `k3_t16384_sclk2080` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 80 s (8 rounds, PPT 0.65), then 4 measured rounds of 5 s blocks.

| kernel | rounds | us per dispatch | vs shipped % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shipped | 4 | 3584.645 | baseline | baseline | 1818 | 1737 | 1500 | 2000 | 1319 | 521 | 263 | 0.71 | 56.3 | 4988 |
| masked | 4 | 3583.435 | -0.03 (0.08) | +1.21 (0.26) | 1841 | 1768 | 1500 | 2000 | 1273 | 485 | 263 | 0.59 | 54.8 | 4990 |

![k3_t16384](fig_k3_t16384_k3_t16384_sclk2080.png)

