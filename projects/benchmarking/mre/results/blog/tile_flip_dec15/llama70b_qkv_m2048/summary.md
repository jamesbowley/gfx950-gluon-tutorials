# Tiles near a partial last wave (MI355X)

Same random-normal BF16 data for every tile (same seed), each with its own rotating ring.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## llama70b_qkv_m2048

Llama-3-70B QKV projection: M 2048 x N 10240 x K 8192, BF16, AITER a16w16.

Run `llama70b_qkv_m2048` on 0000:75:00.0 (amd-smi 3): warm-up settled after 90 s (6 rounds, PPT 0.73), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 296.582 | baseline | baseline | 2075 | 1982 | 1500 | 2000 | 1308 | 776 | 109 | 0.27 | 63.1 | 821 |
| 256x128 | 4 | 296.022 | -0.19 (0.11) | -4.35 (0.38) | 1988 | 1921 | 1500 | 2000 | 1400 | 827 | 109 | 0.98 | 66.1 | 822 |
| 128x256 | 4 | 313.195 | +5.60 (0.22) | +7.80 (0.31) | 2118 | 2075 | 1500 | 2000 | 1400 | 833 | 109 | 0.99 | 66.7 | 777 |

![llama70b_qkv_m2048](fig_llama70b_qkv_m2048_llama70b_qkv_m2048.png)

Run `llama70b_qkv_m2048_sclk1800` on 0000:75:00.0 (amd-smi 3): warm-up settled after 30 s (2 rounds, PPT 0.01), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 333.012 | baseline | baseline | 1785 | 1770 | 1500 | 2000 | 1078 | 613 | 101 | 0.00 | 53.3 | 731 |
| 256x128 | 4 | 311.030 | -6.60 (0.05) | -6.52 (0.03) | 1787 | 1769 | 1500 | 2000 | 1246 | 723 | 106 | 0.06 | 58.1 | 782 |
| 128x256 | 4 | 332.194 | -0.25 (0.24) | -2.21 (0.54) | 1750 | 1711 | 1500 | 2000 | 1156 | 651 | 105 | 0.00 | 54.8 | 732 |

![llama70b_qkv_m2048](fig_llama70b_qkv_m2048_llama70b_qkv_m2048_sclk1800.png)

Run `llama70b_qkv_m2048_sclk2080` on 0000:75:00.0 (amd-smi 3): warm-up settled after 30 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 336.729 | baseline | baseline | 1811 | 1733 | 1500 | 2000 | 1026 | 573 | 101 | 0.00 | 51.9 | 723 |
| 256x128 | 4 | 316.042 | -6.14 (0.08) | -7.64 (0.15) | 1782 | 1724 | 1500 | 2000 | 1182 | 682 | 105 | 0.01 | 56.8 | 770 |
| 128x256 | 4 | 328.670 | -2.39 (0.24) | -3.56 (0.12) | 1789 | 1732 | 1500 | 2000 | 1165 | 658 | 106 | 0.00 | 55.8 | 740 |

![llama70b_qkv_m2048](fig_llama70b_qkv_m2048_llama70b_qkv_m2048_sclk2080.png)

