# MI355X: LDS reads and BF16 operand data

All timed variants retain global copies, MFMAs, waits and output stores. The main table uses mean-clock cycles.
seed_full keeps all reads; seed_zero/repeat keep the initial operand loads and skip the loop's 64 reads.
The _tail versions also skip 48 trailing operand reads. Only the periodic comparison holds the math fixed.
seed_nan forces quiet NaNs in 90 of 128 operand registers; seed_finite differs only in exponent bits.
Use the paired contrasts below the plot for comparisons within the periodic input family.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## operands

4096 × 4096 × 8192 BF16, 256×256 tile. Only compare within a given input family.

Run `operands_free` on 0000:65:00.0 (amd-smi 2): warm-up settled after 110 s (2 rounds, PPT 0.71), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs full % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 4 | 179.698 | baseline | baseline | 1736 | 1682 | 1500 | 2000 | 1400 | 822 | 115 | 1.00 | 66.5 | 934 |
| no_lds | 4 | 153.725 | -14.45 (0.76) | +7.10 (0.87) | 2174 | 2122 | 1500 | 2000 | 1159 | 660 | 119 | 0.00 | 56.6 | 1092 |
| loop_no_lds | 4 | 161.411 | -10.18 (0.27) | +2.10 (0.30) | 1974 | 1916 | 1500 | 2000 | 1394 | 829 | 118 | 0.86 | 66.1 | 1040 |
| seed_full | 4 | 179.832 | +0.07 (0.25) | +0.11 (0.29) | 1737 | 1683 | 1500 | 2000 | 1400 | 822 | 115 | 1.00 | 66.6 | 933 |
| seed_zero | 4 | 153.282 | -14.70 (0.09) | +9.66 (0.15) | 2232 | 2188 | 1500 | 2000 | 1037 | 561 | 119 | 0.00 | 54.3 | 1095 |
| seed_repeat | 4 | 172.152 | -4.20 (0.24) | -1.16 (0.27) | 1792 | 1745 | 1500 | 2000 | 1400 | 831 | 117 | 1.00 | 65.9 | 975 |
| seed_zero_tail | 4 | 152.370 | -15.21 (0.20) | +9.28 (0.19) | 2238 | 2192 | 1500 | 2000 | 1024 | 553 | 119 | 0.00 | 53.5 | 1101 |
| seed_repeat_tail | 4 | 171.872 | -4.36 (0.10) | -1.41 (0.12) | 1790 | 1745 | 1500 | 2000 | 1400 | 829 | 117 | 1.00 | 66.7 | 976 |
| periodic_full | 4 | 177.328 | -1.32 (0.16) | -0.08 (0.13) | 1758 | 1707 | 1500 | 2000 | 1401 | 828 | 116 | 1.00 | 65.6 | 946 |
| periodic_seed_full | 4 | 177.748 | -1.08 (0.20) | +0.18 (0.25) | 1759 | 1704 | 1500 | 2000 | 1400 | 823 | 115 | 1.00 | 66.9 | 944 |
| periodic_seed_repeat | 4 | 170.581 | -5.07 (0.13) | -0.90 (0.14) | 1813 | 1768 | 1500 | 2000 | 1399 | 832 | 117 | 0.99 | 66.5 | 984 |

![operands](fig_operands_operands_free.png)

### Paired contrasts

Mean ± 95% half-width across rounds. Clock is the slowest die's.

| Test | Reference | Clock Δ MHz | Power Δ W | Time Δ % |
|---|---|---|---|---|
| seed_full | full | +1.14 ± 6.02 | -0.03 ± 2.17 | +0.07 ± 0.25 |
| seed_zero | seed_repeat | +443.31 ± 4.39 | -362.42 ± 2.11 | -10.96 ± 0.25 |
| seed_zero_tail | seed_repeat_tail | +447.38 ± 5.34 | -375.76 ± 1.70 | -11.35 ± 0.23 |
| seed_repeat | seed_full | +61.77 ± 5.51 | -0.32 ± 0.99 | -4.27 ± 0.06 |
| periodic_seed_full | periodic_full | -3.14 ± 6.38 | -1.02 ± 2.22 | +0.24 ± 0.24 |
| periodic_seed_repeat | periodic_seed_full | +64.08 ± 7.15 | -0.41 ± 2.85 | -4.03 ± 0.24 |

Run `operands_special` on 0000:65:00.0 (amd-smi 2): warm-up settled after 120 s (4 rounds, PPT 0.54), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs full % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 4 | 179.634 | baseline | baseline | 1739 | 1681 | 1500 | 2000 | 1400 | 824 | 115 | 1.00 | 65.6 | 934 |
| no_lds | 4 | 154.628 | -13.92 (0.43) | +7.04 (0.12) | 2162 | 2111 | 1500 | 2000 | 1182 | 679 | 119 | 0.00 | 57.7 | 1085 |
| seed_zero | 4 | 153.542 | -14.53 (0.14) | +9.74 (0.07) | 2232 | 2188 | 1500 | 2000 | 1038 | 563 | 119 | 0.00 | 54.0 | 1093 |
| seed_repeat | 4 | 172.158 | -4.16 (0.13) | -1.21 (0.22) | 1792 | 1747 | 1500 | 2000 | 1400 | 833 | 116 | 1.00 | 65.5 | 975 |
| seed_finite | 4 | 171.806 | -4.36 (0.06) | -0.92 (0.14) | 1801 | 1758 | 1500 | 2000 | 1400 | 833 | 116 | 0.99 | 65.4 | 977 |
| seed_nan | 4 | 160.058 | -10.90 (0.15) | +4.20 (0.17) | 2033 | 1973 | 1500 | 2000 | 1342 | 798 | 118 | 0.27 | 63.5 | 1048 |

![operands](fig_operands_operands_special.png)

### Paired contrasts

Mean ± 95% half-width across rounds. Clock is the slowest die's.

| Test | Reference | Clock Δ MHz | Power Δ W | Time Δ % |
|---|---|---|---|---|
| seed_zero | seed_repeat | +441.08 ± 6.37 | -362.08 ± 2.58 | -10.81 ± 0.17 |
| seed_nan | seed_finite | +215.00 ± 3.74 | -58.39 ± 5.13 | -6.84 ± 0.17 |
| seed_finite | seed_repeat | +11.62 ± 10.85 | +0.11 ± 1.31 | -0.20 ± 0.17 |

