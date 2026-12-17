# Tiles near a partial last wave (MI355X)

Same random-normal BF16 data for every tile (same seed), each with its own rotating ring.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## llama405b_qkv_m1024

Llama-3-405B QKV projection: M 1024 x N 18432 x K 16384, BF16, AITER a16w16.

Run `llama405b_qkv_m1024` on 0000:15:00.0 (amd-smi 1): warm-up settled after 90 s (6 rounds, PPT 0.76), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 587.087 | baseline | baseline | 2115 | 2037 | 1500 | 2000 | 1254 | 704 | 128 | 0.34 | 68.5 | 1174 |
| 256x128 | 4 | 596.949 | +1.68 (0.11) | +4.88 (0.18) | 2182 | 2139 | 1500 | 2000 | 1399 | 815 | 126 | 0.98 | 74.8 | 1137 |
| 128x256 | 4 | 615.148 | +4.78 (0.16) | +9.92 (0.29) | 2219 | 2188 | 1500 | 2000 | 1399 | 808 | 127 | 0.97 | 75.0 | 1149 |

![llama405b_qkv_m1024](fig_llama405b_qkv_m1024_llama405b_qkv_m1024.png)

Run `llama405b_qkv_m1024_sclk1800` on 0000:15:00.0 (amd-smi 1): warm-up settled after 30 s (2 rounds, PPT 0.06), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 655.133 | baseline | baseline | 1782 | 1765 | 1500 | 2000 | 1052 | 558 | 121 | 0.08 | 58.5 | 1053 |
| 256x128 | 4 | 634.402 | -3.16 (0.15) | -3.30 (0.04) | 1779 | 1758 | 1500 | 2000 | 1170 | 643 | 122 | 0.08 | 62.5 | 1070 |
| 128x256 | 4 | 651.975 | -0.48 (0.19) | -0.80 (0.14) | 1776 | 1746 | 1500 | 2000 | 1146 | 618 | 124 | 0.03 | 61.4 | 1085 |

![llama405b_qkv_m1024](fig_llama405b_qkv_m1024_llama405b_qkv_m1024_sclk1800.png)

Run `llama405b_qkv_m1024_sclk2080` on 0000:15:00.0 (amd-smi 1): warm-up settled after 30 s (2 rounds, PPT 0.01), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 657.723 | baseline | baseline | 1827 | 1749 | 1500 | 2000 | 1000 | 517 | 121 | 0.01 | 57.8 | 1049 |
| 256x128 | 4 | 637.537 | -3.07 (0.11) | -4.14 (0.30) | 1807 | 1707 | 1500 | 2000 | 1117 | 600 | 122 | 0.01 | 62.4 | 1064 |
| 128x256 | 4 | 650.468 | -1.10 (0.06) | -2.03 (0.24) | 1810 | 1711 | 1500 | 2000 | 1107 | 587 | 124 | 0.00 | 61.7 | 1087 |

![llama405b_qkv_m1024](fig_llama405b_qkv_m1024_llama405b_qkv_m1024_sclk2080.png)

