# Input statistics of real layers: time, clock and power (MI355X)

Each fill has its own rotating ring. The `_x` fills change only the activations (A); the weights (B) stay normal. Baseline: randn for both. Padding rows are the last rows of every 256-row tile: `z` reads them as zeros, `r` repeats the tile's first rows.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096 x 4096 x 8192 (AITER a16w16), at the power limit.

Run `gemm_pb` on 0000:15:00.0 (amd-smi 1): warm-up settled after 150 s (3 rounds, PPT 0.98), then 4 measured rounds of 5 s blocks.

| fill | rounds | us per dispatch | vs randn % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| randn | 4 | 192.698 | baseline | baseline | 1680 | 1545 | 1500 | 2000 | 1401 | 805 | 111 | 1.00 | 75.3 | 871 |
| relu_both | 4 | 167.724 | -12.96 (0.19) | -2.41 (0.10) | 1883 | 1798 | 1500 | 2000 | 1396 | 822 | 116 | 0.95 | 75.2 | 1001 |
| relu_x | 4 | 183.186 | -4.94 (0.09) | -1.27 (0.30) | 1745 | 1631 | 1500 | 2000 | 1400 | 807 | 112 | 1.00 | 75.1 | 916 |
| relu90_x | 4 | 168.708 | -12.45 (0.15) | -2.44 (0.33) | 1872 | 1783 | 1500 | 2000 | 1398 | 819 | 115 | 0.96 | 75.3 | 995 |
| relu97_x | 4 | 163.912 | -14.94 (0.12) | -3.04 (0.27) | 1915 | 1844 | 1500 | 2000 | 1398 | 818 | 118 | 0.95 | 74.9 | 1024 |
| swiglu_x | 4 | 192.829 | +0.07 (0.24) | -0.20 (0.21) | 1675 | 1544 | 1500 | 2000 | 1401 | 805 | 110 | 1.00 | 75.2 | 870 |
| pad25z_x | 4 | 182.186 | -5.46 (0.18) | -1.49 (0.20) | 1750 | 1640 | 1500 | 2000 | 1400 | 806 | 112 | 1.00 | 75.1 | 921 |
| pad25r_x | 4 | 192.536 | -0.08 (0.15) | +0.03 (0.23) | 1682 | 1547 | 1500 | 2000 | 1400 | 806 | 110 | 1.00 | 75.3 | 871 |
| pad50z_x | 4 | 170.874 | -11.33 (0.05) | -2.19 (0.22) | 1853 | 1752 | 1500 | 2000 | 1399 | 819 | 114 | 0.97 | 75.5 | 982 |
| pad50r_x | 4 | 192.421 | -0.14 (0.19) | -0.07 (0.34) | 1681 | 1547 | 1500 | 2000 | 1401 | 806 | 110 | 1.00 | 75.3 | 872 |

![gemm_pb](fig_gemm_pb_gemm_pb.png)

Run `gemm_pb_sclk1800` on 0000:15:00.0 (amd-smi 1): warm-up settled after 150 s (3 rounds, PPT 0.65), then 4 measured rounds of 5 s blocks.

| fill | rounds | us per dispatch | vs randn % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| randn | 4 | 190.559 | baseline | baseline | 1634 | 1570 | 1500 | 2000 | 1401 | 802 | 112 | 1.00 | 73.3 | 880 |
| relu_both | 4 | 179.427 | -5.84 (0.06) | -0.49 (0.16) | 1727 | 1669 | 1500 | 2000 | 1238 | 702 | 113 | 0.10 | 67.1 | 935 |
| relu_x | 4 | 181.315 | -4.85 (0.16) | -0.77 (0.06) | 1704 | 1646 | 1500 | 2000 | 1401 | 806 | 112 | 1.00 | 73.1 | 925 |
| relu90_x | 4 | 178.546 | -6.30 (0.26) | -0.77 (0.15) | 1730 | 1672 | 1500 | 2000 | 1259 | 716 | 112 | 0.19 | 68.7 | 940 |
| relu97_x | 4 | 180.912 | -5.06 (0.40) | -0.37 (0.12) | 1714 | 1651 | 1500 | 2000 | 1185 | 663 | 112 | 0.01 | 65.9 | 927 |
| swiglu_x | 4 | 191.202 | +0.34 (0.09) | +0.22 (0.13) | 1632 | 1568 | 1500 | 2000 | 1401 | 802 | 111 | 1.00 | 73.6 | 878 |
| pad25z_x | 4 | 181.064 | -4.98 (0.17) | -0.63 (0.22) | 1709 | 1649 | 1500 | 2000 | 1401 | 804 | 112 | 1.00 | 73.9 | 927 |
| pad25r_x | 4 | 190.461 | -0.05 (0.18) | +0.09 (0.26) | 1636 | 1572 | 1500 | 2000 | 1401 | 803 | 111 | 1.00 | 73.6 | 881 |
| pad50z_x | 4 | 180.758 | -5.14 (0.55) | -0.09 (0.25) | 1721 | 1653 | 1500 | 2000 | 1271 | 726 | 111 | 0.25 | 69.5 | 928 |
| pad50r_x | 4 | 190.678 | +0.06 (0.10) | +0.15 (0.20) | 1635 | 1572 | 1500 | 2000 | 1401 | 802 | 111 | 1.00 | 73.9 | 880 |

![gemm_pb](fig_gemm_pb_gemm_pb_sclk1800.png)

Run `gemm_pb_sclk2080` on 0000:15:00.0 (amd-smi 1): warm-up settled after 150 s (3 rounds, PPT 0.17), then 4 measured rounds of 5 s blocks.

| fill | rounds | us per dispatch | vs randn % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| randn | 4 | 197.410 | baseline | baseline | 1649 | 1506 | 1500 | 2000 | 1341 | 767 | 109 | 0.35 | 73.1 | 850 |
| relu_both | 4 | 183.331 | -7.13 (0.04) | -1.93 (0.34) | 1741 | 1624 | 1500 | 2000 | 1187 | 668 | 112 | 0.00 | 67.4 | 915 |
| relu_x | 4 | 192.042 | -2.72 (0.06) | -0.34 (0.25) | 1689 | 1548 | 1500 | 2000 | 1291 | 739 | 109 | 0.12 | 71.5 | 874 |
| relu90_x | 4 | 183.876 | -6.86 (0.07) | -1.82 (0.22) | 1738 | 1618 | 1500 | 2000 | 1200 | 674 | 112 | 0.00 | 68.4 | 912 |
| relu97_x | 4 | 181.428 | -8.10 (0.07) | -2.22 (0.55) | 1754 | 1641 | 1500 | 2000 | 1170 | 650 | 112 | 0.00 | 67.1 | 925 |
| swiglu_x | 4 | 197.680 | +0.14 (0.08) | +0.20 (0.31) | 1650 | 1504 | 1500 | 2000 | 1343 | 769 | 108 | 0.37 | 73.5 | 849 |
| pad25z_x | 4 | 191.202 | -3.14 (0.14) | -0.61 (0.41) | 1692 | 1555 | 1500 | 2000 | 1289 | 735 | 109 | 0.10 | 72.1 | 877 |
| pad25r_x | 4 | 197.478 | +0.03 (0.10) | +0.04 (0.34) | 1649 | 1506 | 1500 | 2000 | 1340 | 767 | 109 | 0.35 | 73.3 | 850 |
| pad50z_x | 4 | 184.992 | -6.29 (0.09) | -1.48 (0.16) | 1734 | 1610 | 1500 | 2000 | 1223 | 689 | 111 | 0.01 | 69.4 | 907 |
| pad50r_x | 4 | 197.332 | -0.04 (0.10) | +0.10 (0.31) | 1651 | 1506 | 1500 | 2000 | 1340 | 767 | 108 | 0.34 | 73.6 | 850 |

![gemm_pb](fig_gemm_pb_gemm_pb_sclk2080.png)

