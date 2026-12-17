# Tiles near a partial last wave (MI355X)

Same random-normal BF16 data for every tile (same seed), each with its own rotating ring.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## qwen3_32b_down_m4096

Qwen3-32B down projection: M 4096 x N 5120 x K 25600, BF16, AITER a16w16.

Run `qwen3_32b_down_m4096` on 0000:05:00.0 (amd-smi 0): warm-up settled after 90 s (6 rounds, PPT 0.65), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 928.400 | baseline | baseline | 2095 | 2052 | 1500 | 2000 | 1288 | 756 | 107 | 0.14 | 63.0 | 757 |
| 256x128 | 4 | 1008.521 | +8.63 (0.14) | +15.38 (0.07) | 2225 | 2143 | 1500 | 2000 | 1397 | 837 | 113 | 0.92 | 65.8 | 865 |
| 128x256 | 4 | 1013.974 | +9.22 (0.08) | +15.70 (0.21) | 2219 | 2130 | 1500 | 2000 | 1397 | 827 | 115 | 0.92 | 65.3 | 917 |

![qwen3_32b_down_m4096](fig_qwen3_32b_down_m4096_qwen3_32b_down_m4096.png)

Run `qwen3_32b_down_m4096_sclk1800` on 0000:05:00.0 (amd-smi 0): warm-up settled after 30 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 1009.173 | baseline | baseline | 1787 | 1770 | 1500 | 2000 | 1080 | 603 | 103 | 0.00 | 54.6 | 695 |
| 256x128 | 4 | 1064.352 | +5.47 (0.41) | +5.44 (0.04) | 1787 | 1762 | 1500 | 2000 | 1140 | 642 | 110 | 0.00 | 56.8 | 819 |
| 128x256 | 4 | 1072.702 | +6.30 (0.06) | +5.70 (0.27) | 1777 | 1740 | 1500 | 2000 | 1133 | 626 | 112 | 0.00 | 56.0 | 867 |

![qwen3_32b_down_m4096](fig_qwen3_32b_down_m4096_qwen3_32b_down_m4096_sclk1800.png)

Run `qwen3_32b_down_m4096_sclk2080` on 0000:05:00.0 (amd-smi 0): warm-up settled after 30 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 1012.037 | baseline | baseline | 1798 | 1757 | 1500 | 2000 | 1025 | 561 | 103 | 0.00 | 51.3 | 693 |
| 256x128 | 4 | 1066.299 | +5.36 (0.09) | +5.32 (0.10) | 1797 | 1753 | 1500 | 2000 | 1097 | 605 | 110 | 0.00 | 53.2 | 815 |
| 128x256 | 4 | 1069.684 | +5.70 (0.16) | +5.87 (0.11) | 1801 | 1759 | 1500 | 2000 | 1107 | 603 | 112 | 0.00 | 53.1 | 869 |

![qwen3_32b_down_m4096](fig_qwen3_32b_down_m4096_qwen3_32b_down_m4096_sclk2080.png)

