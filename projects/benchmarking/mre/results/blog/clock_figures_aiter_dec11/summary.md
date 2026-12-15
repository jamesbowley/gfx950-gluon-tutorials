# Kernels you won't run, at the real kernel's clock (MI355X)

Each clock mode set by hand before its run; the state found in sysfs is listed per run. Conditions interleaved in shuffled 5 s blocks after a warm-up on the same mix. Clocks are the slowest XCD's. 'vs ref': v9_no_global and v9_full_fill against v9_full, v9_no_global_rand against v9_full_fill (the real kernel with the same LDS fill, so the fill's cost cancels), each AITER variant against gemm_pb (random normal), paired within rounds of the same run.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## Runs

| run | label | GPU | perf level | OD_SCLK max MHz (start / end) |
|---|---|---|---|---|
| strip_free | free | 0000:65:00.0 | auto | 2400 / 2400 |
| strip_sclk2080 | sclk2080 | 0000:65:00.0 | manual | 2080 / 2080 |

## gemm_pb

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 188.460 |  | 1603 | 1662 | 1500 | 1401 | 1.00 | 302162 |
| sclk2080 | 189.060 |  | 1581 | 1649 | 1500 | 1400 | 0.99 | 298879 |

## gemm_pb_relu (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 166.618 | -11.59 (0.23) | 1838 | 1881 | 1500 | 1398 | 0.92 | 306236 |
| sclk2080 | 181.116 | -4.20 (0.51) | 1665 | 1708 | 1500 | 1177 | 0.00 | 301649 |

## gemm_pb_loop_no_global (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 164.869 | -12.52 (0.33) | 1794 | 1856 | 1500 | 1359 | 0.44 | 295774 |
| sclk2080 | 185.283 | -2.00 (0.82) | 1598 | 1650 | 1500 | 1058 | 0.00 | 296053 |

## Each variant at its reference's default clock

The reference at the default clock (free run), the variant at its own default clock, and each capped or held run of the variant scaled to the reference's default clock: time x the variant's clock / the reference's clock.

| variant | run | slowest XCD MHz | us | us at the reference's default clock | vs the reference % | note |
|---|---|---|---|---|---|---|
| gemm_pb_relu | free | 1838 | 166.62 |  | -11.6 | ref gemm_pb: 188.46 us at 1603 MHz |
| gemm_pb_relu | sclk2080 | 1665 | 181.12 | 188.14 | -0.2 | clock +3.9% from the reference's |
| gemm_pb_loop_no_global | free | 1794 | 164.87 |  | -12.5 | ref gemm_pb: 188.46 us at 1603 MHz |
| gemm_pb_loop_no_global | sclk2080 | 1598 | 185.28 | 184.65 | -2.0 | clock -0.3% from the reference's |

## The stripped code objects

- loop_no_global: 32 lines deleted, 0 added; 32 buffer_load, 512 v_mfma, 160 ds_read, 32 ds_write; LDS 135040 bytes; ISA check passed
