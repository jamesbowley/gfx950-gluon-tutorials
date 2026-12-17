# A ragged M tile, clamped or masked (MI355X)

The same random-normal data for both kernels (same seed), each with its own rotating ring.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## qwen72_gateup_m1100

Qwen2.5-72B gate+up, M 1100 x N 59136 x K 8192, BF16, 256x256 tiles (AITER a16w16): 14.1% of the computed rows are padding.

Run `qwen72_gateup_m1100` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 90 s (9 rounds, PPT 1.00), then 4 measured rounds of 5 s blocks.

| kernel | rounds | us per dispatch | vs clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clamp | 4 | 877.703 | baseline | baseline | 1741 | 1697 | 1500 | 2000 | 1400 | 730 | 177 | 1.00 | 62.5 | 2286 |
| masked | 4 | 859.141 | -2.11 (0.41) | +0.51 (0.29) | 1788 | 1728 | 1500 | 2000 | 1400 | 730 | 180 | 1.00 | 63.6 | 2334 |

![qwen72_gateup_m1100](fig_qwen72_gateup_m1100_qwen72_gateup_m1100.png)

Run `qwen72_gateup_m1100_sclk1800` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 301 s (30 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| kernel | rounds | us per dispatch | vs clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clamp | 4 | 1001.244 | baseline | baseline | 1537 | 1462 | 1500 | 2000 | 1178 | 584 | 165 | 0.00 | 57.0 | 1995 |
| masked | 4 | 978.226 | -2.28 (2.74) | +0.13 (1.28) | 1575 | 1509 | 1500 | 2000 | 1177 | 579 | 168 | 0.00 | 57.8 | 2042 |

![qwen72_gateup_m1100](fig_qwen72_gateup_m1100_qwen72_gateup_m1100_sclk1800.png)

Run `qwen72_gateup_m1100_sclk2080` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 30 s (3 rounds, PPT 0.20), then 4 measured rounds of 5 s blocks.

| kernel | rounds | us per dispatch | vs clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clamp | 4 | 902.352 | baseline | baseline | 1700 | 1624 | 1500 | 2000 | 1332 | 689 | 175 | 0.32 | 59.8 | 2222 |
| masked | 4 | 901.571 | -0.09 (0.32) | +1.69 (0.26) | 1731 | 1627 | 1500 | 2000 | 1298 | 663 | 176 | 0.16 | 59.9 | 2225 |

![qwen72_gateup_m1100](fig_qwen72_gateup_m1100_qwen72_gateup_m1100_sclk2080.png)

