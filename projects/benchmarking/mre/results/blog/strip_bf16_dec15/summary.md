# Kernels you won't run, at the real kernel's clock (MI355X)

Each clock mode set by hand before its run; the state found in sysfs is listed per run. Conditions interleaved in shuffled 5 s blocks after a warm-up on the same mix. Clocks are the slowest XCD's. 'vs ref': v9_no_global and v9_full_fill against v9_full, v9_no_global_rand against v9_full_fill (the real kernel with the same LDS fill, so the fill's cost cancels), each AITER variant against gemm_pb (random normal), paired within rounds of the same run.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## Runs

| run | label | GPU | perf level | OD_SCLK max MHz (start / end) | Setup read MiB |
|---|---|---|---|---|---|
| strip_free | free | 0000:65:00.0 | auto | 2400 / 2400 | 0 |
| strip_sclk1800 | sclk1800 | 0000:65:00.0 | manual | 1800 / 1800 | 0 |
| strip_sclk2080 | sclk2080 | 0000:65:00.0 | manual | 2080 / 2080 | 0 |
| strip_sclk2200 | sclk2200 | 0000:65:00.0 | manual | 2200 / 2200 | 0 |

## gemm_pb

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 179.398 |  | 1678 | 1734 | 1500 | 1401 | 1.00 | 301085 |
| sclk1800 | 180.088 |  | 1658 | 1714 | 1500 | 1400 | 0.99 | 298560 |
| sclk2080 | 184.448 |  | 1624 | 1691 | 1500 | 1324 | 0.29 | 299620 |
| sclk2200 | 178.643 |  | 1687 | 1741 | 1500 | 1397 | 0.95 | 301391 |

## gemm_pb_relu (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 164.414 | -8.35 (0.10) | 1850 | 1901 | 1500 | 1397 | 0.92 | 304127 |
| sclk1800 | 179.630 | -0.25 (0.36) | 1664 | 1722 | 1500 | 1199 | 0.02 | 298992 |
| sclk2080 | 179.345 | -2.77 (0.77) | 1681 | 1718 | 1500 | 1162 | 0.00 | 301489 |
| sclk2200 | 172.542 | -3.42 (0.18) | 1754 | 1791 | 1500 | 1246 | 0.01 | 302572 |

## gemm_pb_loop_no_global (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 160.362 | -10.61 (0.12) | 1845 | 1905 | 1500 | 1298 | 0.09 | 295809 |
| sclk1800 | 184.065 | +2.21 (1.04) | 1598 | 1661 | 1500 | 1018 | 0.00 | 294130 |
| sclk2080 | 179.972 | -2.43 (0.32) | 1652 | 1685 | 1500 | 1013 | 0.00 | 297262 |
| sclk2200 | 171.520 | -3.99 (0.23) | 1723 | 1759 | 1500 | 1091 | 0.00 | 295578 |

## gemm_pb_loop_no_lds (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 159.331 | -11.19 (0.11) | 1891 | 1952 | 1500 | 1398 | 0.94 | 301310 |
| sclk1800 | 177.340 | -1.53 (0.35) | 1663 | 1722 | 1500 | 1156 | 0.00 | 294978 |
| sclk2080 | 175.544 | -4.83 (0.47) | 1694 | 1734 | 1500 | 1138 | 0.00 | 297299 |
| sclk2200 | 169.071 | -5.36 (0.23) | 1765 | 1806 | 1500 | 1222 | 0.00 | 298340 |

## gemm_pb_no_lds (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 151.147 | -15.75 (0.15) | 2101 | 2151 | 1500 | 1196 | 0.00 | 317497 |
| sclk1800 | 177.795 | -1.27 (0.62) | 1656 | 1708 | 1500 | 907 | 0.00 | 294371 |
| sclk2080 | 166.109 | -9.94 (0.36) | 1792 | 1837 | 1500 | 959 | 0.00 | 297589 |
| sclk2200 | 159.925 | -10.48 (0.16) | 1882 | 1934 | 1500 | 1024 | 0.00 | 301017 |

## gemm_pb_reassembled (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 179.343 | -0.03 (0.18) | 1676 | 1736 | 1500 | 1401 | 1.00 | 300633 |
| sclk1800 | 179.965 | -0.07 (0.21) | 1659 | 1715 | 1500 | 1401 | 1.00 | 298492 |
| sclk2080 | 184.538 | +0.05 (0.62) | 1623 | 1691 | 1500 | 1324 | 0.28 | 299578 |
| sclk2200 | 178.736 | +0.05 (0.21) | 1690 | 1742 | 1500 | 1395 | 0.94 | 302066 |

## Each variant at its reference's default clock

The reference at the default clock (free run), the variant at its own default clock, and each capped or held run of the variant scaled to the reference's default clock: time x the variant's clock / the reference's clock.

| variant | run | slowest XCD MHz | us | us at the reference's default clock | vs the reference % | note |
|---|---|---|---|---|---|---|
| gemm_pb_relu | free | 1850 | 164.41 |  | -8.4 | ref gemm_pb: 179.40 us at 1678 MHz |
| gemm_pb_relu | sclk1800 | 1664 | 179.63 | 178.15 | -0.7 | clock -0.8% from the reference's |
| gemm_pb_relu | sclk2080 | 1681 | 179.34 | 179.64 | +0.1 | clock +0.2% from the reference's |
| gemm_pb_relu | sclk2200 | 1754 | 172.54 | 180.28 | +0.5 | clock +4.5% from the reference's |
| gemm_pb_loop_no_global | free | 1845 | 160.36 |  | -10.6 | ref gemm_pb: 179.40 us at 1678 MHz |
| gemm_pb_loop_no_global | sclk1800 | 1598 | 184.06 | 175.25 | -2.3 | clock -4.8% from the reference's |
| gemm_pb_loop_no_global | sclk2080 | 1652 | 179.97 | 177.12 | -1.3 | clock -1.6% from the reference's |
| gemm_pb_loop_no_global | sclk2200 | 1723 | 171.52 | 176.12 | -1.8 | clock +2.7% from the reference's |
| gemm_pb_loop_no_lds | free | 1891 | 159.33 |  | -11.2 | ref gemm_pb: 179.40 us at 1678 MHz |
| gemm_pb_loop_no_lds | sclk1800 | 1663 | 177.34 | 175.76 | -2.0 | clock -0.9% from the reference's |
| gemm_pb_loop_no_lds | sclk2080 | 1694 | 175.54 | 177.14 | -1.3 | clock +0.9% from the reference's |
| gemm_pb_loop_no_lds | sclk2200 | 1765 | 169.07 | 177.76 | -0.9 | clock +5.1% from the reference's |
| gemm_pb_no_lds | free | 2101 | 151.15 |  | -15.7 | ref gemm_pb: 179.40 us at 1678 MHz |
| gemm_pb_no_lds | sclk1800 | 1656 | 177.80 | 175.40 | -2.2 | clock -1.3% from the reference's |
| gemm_pb_no_lds | sclk2080 | 1792 | 166.11 | 177.31 | -1.2 | clock +6.7% from the reference's |
| gemm_pb_no_lds | sclk2200 | 1882 | 159.93 | 179.36 | -0.0 | clock +12.2% from the reference's |
| gemm_pb_reassembled | free | 1676 | 179.34 |  | -0.0 | ref gemm_pb: 179.40 us at 1678 MHz |
| gemm_pb_reassembled | sclk1800 | 1659 | 179.96 | 177.85 | -0.9 | clock -1.2% from the reference's |
| gemm_pb_reassembled | sclk2080 | 1623 | 184.54 | 178.50 | -0.5 | clock -3.3% from the reference's |
| gemm_pb_reassembled | sclk2200 | 1690 | 178.74 | 179.98 | +0.3 | clock +0.7% from the reference's |

## The stripped code objects

- loop_no_global: 32 lines deleted, 0 added; 32 buffer_load, 512 v_mfma, 160 ds_read, 32 ds_write; LDS 135040 bytes; ISA check passed
- loop_no_lds: 64 lines deleted, 0 added; 64 buffer_load, 512 v_mfma, 96 ds_read, 32 ds_write; LDS 135040 bytes; ISA check passed
- no_lds: 128 lines deleted, 0 added; 64 buffer_load, 512 v_mfma, 32 ds_read, 32 ds_write; LDS 135040 bytes; ISA check passed
- reassembled: 0 lines deleted, 0 added; 64 buffer_load, 512 v_mfma, 160 ds_read, 32 ds_write; LDS 135040 bytes; ISA check passed
