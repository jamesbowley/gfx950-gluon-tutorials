# Tiles near a partial last wave (MI355X)

Same random-normal BF16 data for every tile (same seed), each with its own rotating ring.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## llama8b_qkv_m4096

Llama-3-8B QKV projection: M 4096 x N 6144 x K 4096, BF16, AITER a16w16.

Run `llama8b_qkv_m4096` on 0000:65:00.0 (amd-smi 2): warm-up settled after 105 s (7 rounds, PPT 0.98), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 159.106 | baseline | baseline | 2038 | 2005 | 1500 | 2000 | 1400 | 840 | 108 | 0.99 | 66.8 | 844 |
| 256x128 | 4 | 168.876 | +6.14 (0.21) | -4.53 (0.16) | 1833 | 1797 | 1500 | 2000 | 1399 | 822 | 109 | 0.98 | 66.7 | 795 |
| 128x256 | 4 | 172.529 | +8.44 (0.07) | -0.94 (0.15) | 1861 | 1828 | 1500 | 2000 | 1399 | 816 | 106 | 0.98 | 66.5 | 778 |

![llama8b_qkv_m4096](fig_llama8b_qkv_m4096_llama8b_qkv_m4096.png)

Run `llama8b_qkv_m4096_sclk1800` on 0000:65:00.0 (amd-smi 2): warm-up settled after 90 s (6 rounds, PPT 0.54), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 177.247 | baseline | baseline | 1786 | 1762 | 1500 | 2000 | 1191 | 698 | 101 | 0.06 | 61.4 | 757 |
| 256x128 | 4 | 169.991 | -4.09 (0.03) | -4.72 (0.06) | 1775 | 1749 | 1500 | 2000 | 1401 | 817 | 109 | 1.00 | 65.8 | 790 |
| 128x256 | 4 | 176.313 | -0.53 (0.07) | -0.75 (0.16) | 1782 | 1758 | 1500 | 2000 | 1363 | 789 | 104 | 0.57 | 64.7 | 761 |

![llama8b_qkv_m4096](fig_llama8b_qkv_m4096_llama8b_qkv_m4096_sclk1800.png)

Run `llama8b_qkv_m4096_sclk2080` on 0000:65:00.0 (amd-smi 2): warm-up settled after 30 s (2 rounds, PPT 0.02), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 183.529 | baseline | baseline | 1743 | 1710 | 1500 | 2000 | 1082 | 611 | 102 | 0.00 | 56.7 | 731 |
| 256x128 | 4 | 175.907 | -4.15 (0.18) | -6.40 (0.16) | 1702 | 1650 | 1500 | 2000 | 1247 | 716 | 107 | 0.02 | 61.0 | 763 |
| 128x256 | 4 | 180.204 | -1.81 (0.19) | -3.43 (0.28) | 1714 | 1668 | 1500 | 2000 | 1235 | 700 | 104 | 0.02 | 60.2 | 745 |

![llama8b_qkv_m4096](fig_llama8b_qkv_m4096_llama8b_qkv_m4096_sclk2080.png)

