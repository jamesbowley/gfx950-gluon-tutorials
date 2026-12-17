# Kernels you won't run, at the real kernel's clock (MI355X)

Each clock mode set by hand before its run; the state found in sysfs is listed per run. Conditions interleaved in shuffled 5 s blocks after a warm-up on the same mix. Clocks are the slowest XCD's. 'vs ref': v9_no_global and v9_full_fill against v9_full, v9_no_global_rand against v9_full_fill (the real kernel with the same LDS fill, so the fill's cost cancels), each input against gemm_pb (random normal), paired within rounds of the same run.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## Runs

| run | label | GPU | perf level | OD_SCLK max MHz (start / end) |
|---|---|---|---|---|
| strip_free | free | 0000:65:00.0 | auto | 2400 / 2400 |
| strip_sclk1680 | sclk1680 | 0000:65:00.0 | manual | 1680 / 1680 |
| strip_sclk2000 | sclk2000 | 0000:65:00.0 | manual | 2000 / 2000 |
| strip_sclk2150 | sclk2150 | 0000:65:00.0 | manual | 2150 / 2150 |

## v9_full

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 189.095 |  | 1608 | 1669 | 1500 | 1401 | 1.00 | 304025 |
| sclk1680 | 233.216 |  | 1274 | 1329 | 1500 | 1012 | 0.00 | 297221 |
| sclk2000 | 202.081 |  | 1486 | 1543 | 1500 | 1237 | 0.02 | 300299 |
| sclk2150 | 188.221 |  | 1606 | 1670 | 1500 | 1401 | 1.00 | 302255 |

## gemm_pb

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 189.033 |  | 1592 | 1660 | 1500 | 1401 | 1.00 | 300899 |
| sclk1680 | 231.955 |  | 1276 | 1330 | 1500 | 1014 | 0.00 | 296016 |
| sclk2000 | 201.259 |  | 1485 | 1548 | 1500 | 1243 | 0.03 | 298843 |

## gemm_pb_relu (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 166.858 | -11.73 (0.63) | 1839 | 1884 | 1500 | 1397 | 0.92 | 306899 |
| sclk1680 | 217.262 | -6.33 (0.05) | 1364 | 1409 | 1500 | 910 | 0.00 | 296313 |
| sclk2000 | 189.726 | -5.73 (0.46) | 1570 | 1638 | 1500 | 1091 | 0.00 | 297941 |

## v9_loop_no_global (ref v9_full)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 165.182 | -12.65 (0.19) | 1797 | 1859 | 1500 | 1359 | 0.45 | 296767 |
| sclk1680 | 220.707 | -5.36 (0.15) | 1326 | 1368 | 1500 | 807 | 0.00 | 292610 |
| sclk2000 | 193.690 | -4.15 (0.17) | 1515 | 1585 | 1500 | 979 | 0.00 | 293528 |
| sclk2150 | 177.484 | -5.70 (0.17) | 1665 | 1722 | 1500 | 1145 | 0.00 | 295500 |

## Each variant at its reference's default clock

The reference at the default clock (free run), the variant at its own default clock, and each capped or held run of the variant scaled to the reference's default clock: time x the variant's clock / the reference's clock.

| variant | run | slowest XCD MHz | us | us at the reference's default clock | vs the reference % | note |
|---|---|---|---|---|---|---|
| gemm_pb_relu | free | 1839 | 166.86 |  | -11.7 | ref gemm_pb: 189.03 us at 1592 MHz |
| gemm_pb_relu | sclk1680 | 1364 | 217.26 | 186.15 | -1.5 | clock -14.3% from the reference's |
| gemm_pb_relu | sclk2000 | 1570 | 189.73 | 187.17 | -1.0 | clock -1.3% from the reference's |
| v9_loop_no_global | free | 1797 | 165.18 |  | -12.6 | ref v9_full: 189.09 us at 1608 MHz |
| v9_loop_no_global | sclk1680 | 1326 | 220.71 | 181.99 | -3.8 | clock -17.5% from the reference's |
| v9_loop_no_global | sclk2000 | 1515 | 193.69 | 182.57 | -3.5 | clock -5.7% from the reference's |
| v9_loop_no_global | sclk2150 | 1665 | 177.48 | 183.79 | -2.8 | clock +3.6% from the reference's |

## The stripped code objects

- loop_no_global: 32 lines deleted, 0 added; 32 buffer_load, 512 v_mfma, 160 ds_read, 32 ds_write; LDS 135040 bytes; ISA check passed
