# Kernels you won't run, at the real kernel's clock (MI355X)

Each clock mode set by hand before its run; the state found in sysfs is listed per run. Conditions interleaved in shuffled 5 s blocks after a warm-up on the same mix. Clocks are the slowest XCD's. 'vs ref': v9_no_global and v9_full_fill against v9_full, v9_no_global_rand against v9_full_fill (the real kernel with the same LDS fill, so the fill's cost cancels), each AITER variant against gemm_pb (random normal), paired within rounds of the same run.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## Runs

| run | label | GPU | perf level | OD_SCLK max MHz (start / end) | Setup read MiB |
|---|---|---|---|---|---|
| strip_free | free | 0000:65:00.0 | auto | 2400 / 2400 | 0 |
| strip_sclk1800 | sclk1800 | 0000:65:00.0 | manual | 1800 / 1800 | 0 |
| strip_sclk2080 | sclk2080 | 0000:65:00.0 | manual | 2080 / 2080 | 0 |

## gemm_pb

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 188.754 |  | 1598 | 1650 | 1500 | 1401 | 1.00 | 301568 |
| sclk1800 | 188.862 |  | 1594 | 1639 | 1500 | 1401 | 1.00 | 300964 |
| sclk2080 | 188.976 |  | 1593 | 1646 | 1500 | 1397 | 0.95 | 301050 |

## gemm_pb_loop_no_global (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 164.885 | -12.65 (0.19) | 1797 | 1858 | 1500 | 1358 | 0.44 | 296283 |
| sclk1800 | 187.100 | -0.93 (6.52) | 1571 | 1635 | 1500 | 1085 | 0.00 | 293999 |
| sclk2080 | 183.290 | -3.01 (0.62) | 1606 | 1660 | 1500 | 1073 | 0.00 | 294419 |

## gemm_pb_loop_no_lds (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 167.020 | -11.51 (0.20) | 1797 | 1834 | 1500 | 1400 | 0.99 | 300213 |
| sclk1800 | 176.196 | -6.71 (0.35) | 1673 | 1732 | 1500 | 1273 | 0.22 | 294767 |
| sclk2080 | 178.453 | -5.57 (0.54) | 1655 | 1705 | 1500 | 1210 | 0.04 | 295387 |

## gemm_pb_no_lds (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 151.467 | -19.75 (0.38) | 2082 | 2138 | 1500 | 1247 | 0.02 | 315324 |
| sclk1800 | 175.377 | -7.14 (0.37) | 1679 | 1726 | 1500 | 957 | 0.00 | 294386 |
| sclk2080 | 166.620 | -11.83 (0.60) | 1767 | 1819 | 1500 | 997 | 0.00 | 294397 |

## Each variant at its reference's default clock

The reference at the default clock (free run), the variant at its own default clock, and each capped or held run of the variant scaled to the reference's default clock: time x the variant's clock / the reference's clock.

| variant | run | slowest XCD MHz | us | us at the reference's default clock | vs the reference % | note |
|---|---|---|---|---|---|---|
| gemm_pb_loop_no_global | free | 1797 | 164.88 |  | -12.6 | ref gemm_pb: 188.75 us at 1598 MHz |
| gemm_pb_loop_no_global | sclk1800 | 1571 | 187.10 | 184.02 | -2.5 | clock -1.6% from the reference's |
| gemm_pb_loop_no_global | sclk2080 | 1606 | 183.29 | 184.28 | -2.4 | clock +0.5% from the reference's |
| gemm_pb_loop_no_lds | free | 1797 | 167.02 |  | -11.5 | ref gemm_pb: 188.75 us at 1598 MHz |
| gemm_pb_loop_no_lds | sclk1800 | 1673 | 176.20 | 184.50 | -2.3 | clock +4.7% from the reference's |
| gemm_pb_loop_no_lds | sclk2080 | 1655 | 178.45 | 184.89 | -2.0 | clock +3.6% from the reference's |
| gemm_pb_no_lds | free | 2082 | 151.47 |  | -19.8 | ref gemm_pb: 188.75 us at 1598 MHz |
| gemm_pb_no_lds | sclk1800 | 1679 | 175.38 | 184.26 | -2.4 | clock +5.1% from the reference's |
| gemm_pb_no_lds | sclk2080 | 1767 | 166.62 | 184.27 | -2.4 | clock +10.6% from the reference's |

## The stripped code objects

- loop_no_global: 32 lines deleted, 0 added; 32 buffer_load, 512 v_mfma, 160 ds_read, 32 ds_write; LDS 135040 bytes; ISA check passed
- loop_no_lds: 64 lines deleted, 0 added; 64 buffer_load, 512 v_mfma, 96 ds_read, 32 ds_write; LDS 135040 bytes; ISA check passed
- no_lds: 128 lines deleted, 0 added; 64 buffer_load, 512 v_mfma, 32 ds_read, 32 ds_write; LDS 135040 bytes; ISA check passed
