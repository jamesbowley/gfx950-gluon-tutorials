# Does do_bench's writing flush favour .cg loads? (MI355X)

do_bench's times are per kernel (one event pair each); the recipe's are the event span of a 4 ms graph replay divided by its dispatches. Every condition runs AITER's kernel with LOAD_CACHE set ('' for default, '.cg').

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## pb

GEMM 4096x4096x8192, 256x256 tile.

Run `pb` on 0000:75:00.0 (amd-smi 3): warm-up settled after 152 s (5 rounds, PPT 0.97), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs recipe_def % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe_def | 4 | 187.530 | baseline | baseline | 1646 | 1586 | 1500 | 2000 | 1401 | 800 | 110 | 1.00 | 65.2 | 895 |
| recipe_cg | 4 | 199.580 | +6.43 (0.32) | +4.21 (0.47) | 1612 | 1543 | 1500 | 2000 | 1401 | 746 | 176 | 1.00 | 63.1 | 2236 |
| dobench_def | 4 | 188.077 | +0.29 (0.25) | +8.06 (0.33) | 1774 | 1656 | 1500 | 2000 | 1377 | 764 | 136 | 0.98 | 64.2 | 1583 |
| dobench_cg | 4 | 195.683 | +4.35 (0.21) | +11.61 (0.84) | 1761 | 1630 | 1500 | 2000 | 1374 | 719 | 183 | 0.97 | 62.4 | 2640 |
| readflush_def | 4 | 180.202 | -3.91 (0.09) | +12.15 (0.44) | 1921 | 1843 | 1500 | 2000 | 1379 | 729 | 156 | 0.96 | 62.9 | 2189 |
| readflush_cg | 4 | 187.992 | +0.25 (1.22) | +10.14 (3.76) | 1808 | 1761 | 1500 | 2000 | 1389 | 680 | 206 | 0.98 | 61.1 | 3264 |

![pb](fig_pb.png)

**.cg against default loads, by method.** HBM/D: HBM bytes per dispatch over the bytes the kernel touches (recipe only; under do_bench the flush's own traffic is in the counter).

| method | default us | .cg us | .cg vs default % | HBM/D default | HBM/D .cg | clock MHz default / .cg |
|---|---|---|---|---|---|---|
| recipe | 187.530 | 199.580 | +6.43 | 1.00 | 2.66 | 1646 / 1612 |
| dobench | 188.077 | 195.683 | +4.04 |  |  | 1774 / 1761 |
| readflush | 180.202 | 187.992 | +4.32 |  |  | 1921 / 1808 |

## sq6144

GEMM 4096x4096x6144, 256x256 tile.

Run `sq6144` on 0000:05:00.0 (amd-smi 0): warm-up settled after 151 s (5 rounds, PPT 0.90), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs recipe_def % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe_def | 4 | 145.024 | baseline | baseline | 1664 | 1579 | 1500 | 2000 | 1401 | 794 | 119 | 1.00 | 64.1 | 926 |
| recipe_cg | 4 | 152.704 | +5.30 (0.27) | +1.24 (0.55) | 1600 | 1536 | 1500 | 2000 | 1401 | 734 | 187 | 1.00 | 61.4 | 2369 |
| dobench_def | 4 | 145.066 | +0.03 (0.23) | +10.54 (0.68) | 1839 | 1684 | 1500 | 2000 | 1358 | 744 | 147 | 0.85 | 61.5 | 1796 |
| dobench_cg | 4 | 149.645 | +3.19 (0.25) | +12.33 (0.60) | 1811 | 1659 | 1500 | 2000 | 1367 | 703 | 195 | 0.90 | 59.7 | 2802 |
| readflush_def | 4 | 137.697 | -5.05 (0.25) | +13.21 (0.74) | 1984 | 1913 | 1500 | 2000 | 1358 | 694 | 172 | 0.82 | 60.2 | 2502 |
| readflush_cg | 4 | 147.280 | +1.56 (0.35) | +19.20 (0.91) | 1953 | 1889 | 1500 | 2000 | 1367 | 651 | 220 | 0.87 | 58.9 | 3489 |

![sq6144](fig_sq6144.png)

**.cg against default loads, by method.** HBM/D: HBM bytes per dispatch over the bytes the kernel touches (recipe only; under do_bench the flush's own traffic is in the counter).

| method | default us | .cg us | .cg vs default % | HBM/D default | HBM/D .cg | clock MHz default / .cg |
|---|---|---|---|---|---|---|
| recipe | 145.024 | 152.704 | +5.30 | 1.00 | 2.69 | 1664 / 1600 |
| dobench | 145.066 | 149.645 | +3.16 |  |  | 1839 / 1811 |
| readflush | 137.697 | 147.280 | +6.96 |  |  | 1984 / 1953 |

## sq2048

GEMM 4096x4096x2048, 256x256 tile.

Run `sq2048` on 0000:65:00.0 (amd-smi 2): warm-up settled after 61 s (2 rounds, PPT 0.50), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs recipe_def % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe_def | 4 | 54.766 | baseline | baseline | 1758 | 1675 | 1500 | 2000 | 1401 | 789 | 134 | 1.00 | 63.9 | 1225 |
| recipe_cg | 4 | 57.421 | +4.85 (0.16) | +1.88 (0.33) | 1708 | 1612 | 1500 | 2000 | 1401 | 746 | 181 | 1.00 | 61.9 | 2353 |
| dobench_def | 4 | 54.575 | -0.35 (0.07) | +11.01 (0.38) | 1959 | 1662 | 1500 | 2000 | 1119 | 575 | 150 | 0.18 | 54.7 | 2383 |
| dobench_cg | 4 | 56.385 | +2.96 (0.07) | +14.39 (0.60) | 1953 | 1733 | 1500 | 2000 | 1190 | 573 | 198 | 0.32 | 54.4 | 3161 |
| readflush_def | 4 | 54.485 | -0.51 (0.11) | +22.07 (0.24) | 2157 | 2109 | 1500 | 2000 | 1188 | 517 | 211 | 0.25 | 53.3 | 3611 |
| readflush_cg | 4 | 56.061 | +2.36 (0.07) | +24.34 (0.31) | 2136 | 2090 | 1500 | 2000 | 1201 | 505 | 234 | 0.27 | 52.6 | 4097 |

![sq2048](fig_sq2048.png)

**.cg against default loads, by method.** HBM/D: HBM bytes per dispatch over the bytes the kernel touches (recipe only; under do_bench the flush's own traffic is in the counter).

| method | default us | .cg us | .cg vs default % | HBM/D default | HBM/D .cg | clock MHz default / .cg |
|---|---|---|---|---|---|---|
| recipe | 54.766 | 57.421 | +4.85 | 1.00 | 2.01 | 1758 / 1708 |
| dobench | 54.575 | 56.385 | +3.32 |  |  | 1959 / 1953 |
| readflush | 54.485 | 56.061 | +2.89 |  |  | 2157 / 2136 |

## m1024

GEMM 1024x16384x8192, 256x256 tile.

Run `m1024` on 0000:15:00.0 (amd-smi 1): warm-up settled after 152 s (5 rounds, PPT 0.97), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs recipe_def % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe_def | 4 | 194.920 | baseline | baseline | 1571 | 1542 | 1500 | 2000 | 1401 | 762 | 151 | 1.00 | 72.9 | 1635 |
| recipe_cg | 4 | 203.336 | +4.32 (0.08) | +6.30 (0.16) | 1601 | 1506 | 1500 | 2000 | 1401 | 749 | 175 | 1.00 | 72.4 | 2212 |
| dobench_def | 4 | 202.175 | +3.72 (0.20) | +14.90 (0.38) | 1741 | 1637 | 1500 | 2000 | 1379 | 722 | 176 | 0.98 | 72.2 | 2263 |
| dobench_cg | 4 | 195.204 | +0.15 (0.17) | +11.06 (0.30) | 1742 | 1605 | 1500 | 2000 | 1374 | 727 | 183 | 0.93 | 71.8 | 2613 |
| readflush_def | 4 | 191.188 | -1.91 (0.31) | +16.31 (0.42) | 1863 | 1783 | 1500 | 2000 | 1379 | 692 | 188 | 0.94 | 70.8 | 2736 |
| readflush_cg | 4 | 193.681 | -0.64 (0.16) | +17.66 (0.37) | 1860 | 1784 | 1500 | 2000 | 1377 | 678 | 203 | 0.96 | 70.3 | 3153 |

![m1024](fig_m1024.png)

**.cg against default loads, by method.** HBM/D: HBM bytes per dispatch over the bytes the kernel touches (recipe only; under do_bench the flush's own traffic is in the counter).

| method | default us | .cg us | .cg vs default % | HBM/D default | HBM/D .cg | clock MHz default / .cg |
|---|---|---|---|---|---|---|
| recipe | 194.920 | 203.336 | +4.32 | 1.00 | 1.41 | 1571 / 1601 |
| dobench | 202.175 | 195.204 | -3.45 |  |  | 1741 / 1742 |
| readflush | 191.188 | 193.681 | +1.30 |  |  | 1863 / 1860 |

## m512

GEMM 512x32768x8192, 256x256 tile.

Run `m512` on 0000:85:00.0 (amd-smi 4): warm-up settled after 151 s (5 rounds, PPT 0.97), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs recipe_def % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe_def | 4 | 205.157 | baseline | baseline | 1569 | 1508 | 1500 | 2000 | 1401 | 691 | 200 | 1.00 | 66.1 | 2822 |
| recipe_cg | 4 | 211.762 | +3.22 (0.57) | +4.12 (0.99) | 1583 | 1508 | 1500 | 2000 | 1401 | 692 | 212 | 1.00 | 66.2 | 3201 |
| dobench_def | 4 | 219.286 | +6.89 (0.56) | +20.28 (1.06) | 1766 | 1697 | 1500 | 2000 | 1381 | 668 | 210 | 0.97 | 65.5 | 3178 |
| dobench_cg | 4 | 205.912 | +0.37 (0.58) | +12.92 (1.42) | 1766 | 1669 | 1500 | 2000 | 1373 | 675 | 212 | 0.94 | 64.9 | 3385 |
| readflush_def | 4 | 194.748 | -5.07 (0.52) | +9.80 (1.00) | 1815 | 1772 | 1500 | 2000 | 1384 | 639 | 223 | 0.98 | 64.6 | 3644 |
| readflush_cg | 4 | 204.714 | -0.22 (0.56) | +19.82 (1.17) | 1884 | 1843 | 1500 | 2000 | 1383 | 643 | 229 | 0.96 | 64.5 | 3855 |

![m512](fig_m512.png)

**.cg against default loads, by method.** HBM/D: HBM bytes per dispatch over the bytes the kernel touches (recipe only; under do_bench the flush's own traffic is in the counter).

| method | default us | .cg us | .cg vs default % | HBM/D default | HBM/D .cg | clock MHz default / .cg |
|---|---|---|---|---|---|---|
| recipe | 205.157 | 211.762 | +3.22 | 1.00 | 1.17 | 1569 / 1583 |
| dobench | 219.286 | 205.912 | -6.10 |  |  | 1766 / 1766 |
| readflush | 194.748 | 204.714 | +5.12 |  |  | 1815 / 1884 |

--full runs (one process per condition and repeat):

| condition | runs | us | SD between runs % | vs recipe_def % (95%) | verdict |
|---|---|---|---|---|---|
| dobench_cg | 3 | 204.879 | 2.241 | -0.05 (-5.60 to +5.51) | undetermined |
| dobench_def | 3 | 218.952 | 0.101 | +6.82 (+6.59 to +7.04) | changed |
| readflush_cg | 3 | 199.121 | 2.029 | -2.86 (-7.74 to +2.03) | undetermined |
| readflush_def | 3 | 194.361 | 0.095 | -5.18 (-5.37 to -4.99) | changed |
| recipe_cg | 3 | 211.544 | 0.035 | +3.20 (+3.03 to +3.37) | changed |
| recipe_def | 3 | 204.978 | 0.081 |  |  |

## m256

GEMM 256x32768x8192, 128x256 tile.

Run `m256` on 0000:e5:00.0 (amd-smi 6): warm-up settled after 121 s (4 rounds, PPT 0.68), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs recipe_def % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe_def | 4 | 148.804 | baseline | baseline | 1789 | 1754 | 1500 | 2000 | 1401 | 623 | 231 | 1.00 | 56.9 | 3749 |
| recipe_cg | 4 | 159.071 | +6.90 (0.14) | +8.83 (0.28) | 1821 | 1780 | 1500 | 2000 | 1401 | 601 | 258 | 1.00 | 55.8 | 4714 |
| dobench_def | 4 | 179.931 | +20.92 (0.13) | +40.28 (0.70) | 2075 | 2015 | 1500 | 2000 | 1296 | 576 | 228 | 0.44 | 54.7 | 3738 |
| dobench_cg | 4 | 178.493 | +19.95 (0.09) | +37.87 (0.40) | 2056 | 1989 | 1500 | 2000 | 1323 | 554 | 257 | 0.56 | 53.9 | 4847 |
| readflush_def | 4 | 143.035 | -3.88 (0.64) | +10.61 (0.67) | 2058 | 2017 | 1500 | 2000 | 1335 | 558 | 248 | 0.62 | 54.4 | 4428 |
| readflush_cg | 4 | 182.766 | +22.82 (0.68) | +48.69 (0.89) | 2165 | 2123 | 1500 | 2000 | 1319 | 519 | 268 | 0.50 | 53.4 | 5179 |

![m256](fig_m256.png)

**.cg against default loads, by method.** HBM/D: HBM bytes per dispatch over the bytes the kernel touches (recipe only; under do_bench the flush's own traffic is in the counter).

| method | default us | .cg us | .cg vs default % | HBM/D default | HBM/D .cg | clock MHz default / .cg |
|---|---|---|---|---|---|---|
| recipe | 148.804 | 159.071 | +6.90 | 1.00 | 1.34 | 1789 / 1821 |
| dobench | 179.931 | 178.493 | -0.80 |  |  | 2075 / 2056 |
| readflush | 143.035 | 182.766 | +27.78 |  |  | 2058 / 2165 |

## m128

GEMM 128x65536x8192, 64x256 tile.

Run `m128` on 0000:95:00.0 (amd-smi 5): warm-up settled after 121 s (4 rounds, PPT 0.69), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs recipe_def % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe_def | 4 | 222.858 | baseline | baseline | 2005 | 1949 | 1500 | 2000 | 1401 | 574 | 266 | 1.00 | 55.8 | 4912 |
| recipe_cg | 4 | 233.205 | +4.64 (0.15) | +8.35 (0.47) | 2076 | 2011 | 1500 | 2000 | 1401 | 576 | 276 | 0.99 | 55.2 | 5326 |
| dobench_def | 4 | 251.541 | +12.87 (0.45) | +21.66 (0.88) | 2161 | 2109 | 1500 | 2000 | 1323 | 540 | 258 | 0.51 | 54.0 | 4699 |
| dobench_cg | 4 | 235.805 | +5.81 (0.14) | +12.20 (0.55) | 2126 | 2066 | 1500 | 2000 | 1332 | 549 | 268 | 0.51 | 53.6 | 5131 |
| readflush_def | 4 | 220.853 | -0.90 (0.06) | +7.31 (0.64) | 2171 | 2119 | 1500 | 2000 | 1350 | 533 | 269 | 0.64 | 54.1 | 5109 |
| readflush_cg | 4 | 235.512 | +5.68 (0.15) | +16.35 (0.31) | 2208 | 2161 | 1500 | 2000 | 1335 | 525 | 276 | 0.46 | 53.5 | 5359 |

![m128](fig_m128.png)

**.cg against default loads, by method.** HBM/D: HBM bytes per dispatch over the bytes the kernel touches (recipe only; under do_bench the flush's own traffic is in the counter).

| method | default us | .cg us | .cg vs default % | HBM/D default | HBM/D .cg | clock MHz default / .cg |
|---|---|---|---|---|---|---|
| recipe | 222.858 | 233.205 | +4.64 | 1.00 | 1.14 | 2005 / 2076 |
| dobench | 251.541 | 235.805 | -6.26 |  |  | 2161 / 2126 |
| readflush | 220.853 | 235.512 | +6.64 |  |  | 2171 / 2208 |

