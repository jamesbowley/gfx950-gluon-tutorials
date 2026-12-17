# MI355X: LDS reads and BF16 operand data

All timed variants retain global copies, MFMAs, waits and output stores. The main table uses mean-clock cycles.
seed_full keeps all reads; seed_zero/repeat keep the initial operand loads and skip the loop's 64 reads.
The _tail versions also skip 48 trailing operand reads. Only the periodic comparison holds the math fixed.
seed_nan forces quiet NaNs in 90 of 128 operand registers; seed_finite differs only in exponent bits.
Use the paired contrasts below the plot for comparisons within the periodic input family.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## operands

4096 × 4096 × 8192 BF16, 256×256 tile. Only compare within a given input family.

Run `operands_sclk1800` on 0000:65:00.0 (amd-smi 2): warm-up settled after 110 s (2 rounds, PPT 0.44), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs full % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 4 | 180.493 | baseline | baseline | 1718 | 1659 | 1500 | 2000 | 1400 | 829 | 114 | 0.99 | 65.2 | 930 |
| no_lds | 4 | 178.243 | -1.25 (0.91) | -1.68 (0.22) | 1710 | 1662 | 1500 | 2000 | 888 | 444 | 113 | 0.00 | 48.0 | 941 |
| loop_no_lds | 4 | 179.325 | -0.65 (0.29) | -1.06 (0.06) | 1711 | 1648 | 1500 | 2000 | 1145 | 648 | 113 | 0.00 | 57.5 | 936 |
| seed_full | 4 | 180.920 | +0.24 (0.25) | +0.25 (0.08) | 1718 | 1660 | 1500 | 2000 | 1400 | 827 | 114 | 0.99 | 65.8 | 927 |
| seed_zero | 4 | 179.072 | -0.79 (0.19) | -1.70 (0.14) | 1702 | 1655 | 1500 | 2000 | 792 | 362 | 113 | 0.00 | 48.2 | 937 |
| seed_repeat | 4 | 178.682 | -1.00 (0.36) | -0.81 (0.22) | 1721 | 1659 | 1500 | 2000 | 1316 | 776 | 114 | 0.45 | 62.1 | 939 |
| seed_zero_tail | 4 | 178.334 | -1.20 (0.55) | -2.13 (0.19) | 1702 | 1657 | 1500 | 2000 | 782 | 355 | 113 | 0.00 | 47.7 | 941 |
| seed_repeat_tail | 4 | 178.408 | -1.16 (0.22) | -1.16 (0.19) | 1718 | 1656 | 1500 | 2000 | 1314 | 774 | 114 | 0.45 | 63.3 | 941 |
| periodic_full | 4 | 179.843 | -0.36 (0.30) | +0.26 (0.24) | 1729 | 1668 | 1500 | 2000 | 1382 | 821 | 114 | 0.84 | 63.5 | 933 |
| periodic_seed_full | 4 | 180.571 | +0.04 (0.19) | +0.36 (0.11) | 1723 | 1662 | 1500 | 2000 | 1380 | 813 | 114 | 0.82 | 65.2 | 929 |
| periodic_seed_repeat | 4 | 178.976 | -0.84 (0.13) | -0.77 (0.15) | 1719 | 1657 | 1500 | 2000 | 1285 | 755 | 114 | 0.31 | 61.9 | 938 |

![operands](fig_operands.png)

### Paired contrasts

Mean ± 95% half-width across rounds. Clock is the slowest die's.

| Test | Reference | Clock Δ MHz | Power Δ W | Time Δ % |
|---|---|---|---|---|
| seed_full | full | +1.56 ± 2.25 | -0.05 ± 2.56 | +0.24 ± 0.25 |
| seed_zero | seed_repeat | -3.84 ± 11.80 | -524.13 ± 6.55 | +0.22 ± 0.39 |
| seed_zero_tail | seed_repeat_tail | +1.81 ± 9.16 | -531.47 ± 6.71 | -0.04 ± 0.45 |
| seed_repeat | seed_full | -1.52 ± 11.92 | -84.43 ± 6.07 | -1.24 ± 0.16 |
| periodic_seed_full | periodic_full | -6.03 ± 6.45 | -2.45 ± 6.96 | +0.41 ± 0.16 |
| periodic_seed_repeat | periodic_seed_full | -4.21 ± 10.51 | -94.50 ± 6.77 | -0.88 ± 0.23 |

