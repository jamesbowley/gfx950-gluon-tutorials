# Kernels you won't run, at the real kernel's clock (MI355X)

Each clock mode set by hand before its run; the state found in sysfs is listed per run. Conditions interleaved in shuffled 5 s blocks after a warm-up on the same mix. Clocks are the slowest XCD's. 'vs ref': v9_no_global and v9_full_fill against v9_full, v9_no_global_rand against v9_full_fill (the real kernel with the same LDS fill, so the fill's cost cancels), each input against gemm_pb (random normal), paired within rounds of the same run.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## Runs

| run | label | GPU | perf level | OD_SCLK max MHz (start / end) |
|---|---|---|---|---|
| strip_free | free | 0000:65:00.0 | auto | 2400 / 2400 |
| strip_sclk1500 | sclk1500 | 0000:65:00.0 | manual | 1500 / 1500 |
| strip_sclk1680 | sclk1680 | 0000:65:00.0 | manual | 1680 / 1680 |

## v9_full

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 221.553 |  | 1352 | 1444 | 1500 | 1366 | 0.52 | 299574 |
| sclk1500 | 256.778 |  | 1155 | 1199 | 1500 | 909 | 0.00 | 296602 |
| sclk1680 | 233.241 |  | 1274 | 1321 | 1500 | 1015 | 0.00 | 297126 |

## v9_no_global (ref v9_full)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 179.281 | -19.08 (11.91) | 1637 | 1759 | 1500 | 1193 | 0.01 | 293492 |
| sclk1500 | 241.479 | -5.96 (0.65) | 1197 | 1237 | 1500 | 716 | 0.00 | 288971 |
| sclk1680 | 219.549 | -5.87 (0.77) | 1318 | 1364 | 1500 | 806 | 0.00 | 289364 |

## v9_no_global_rand (ref v9_full_fill)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 181.137 | -18.78 (0.14) | 1625 | 1743 | 1500 | 1209 | 0.02 | 294297 |
| sclk1500 | 241.711 | -6.64 (0.10) | 1207 | 1246 | 1500 | 704 | 0.00 | 291731 |
| sclk1680 | 219.305 | -6.70 (0.12) | 1332 | 1375 | 1500 | 793 | 0.00 | 292086 |

## v9_full_fill (ref v9_full)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 223.032 | +0.67 (0.15) | 1355 | 1446 | 1500 | 1361 | 0.47 | 302234 |
| sclk1500 | 258.909 | +0.83 (0.09) | 1157 | 1201 | 1500 | 907 | 0.00 | 299453 |
| sclk1680 | 235.043 | +0.77 (0.10) | 1276 | 1322 | 1500 | 1013 | 0.00 | 299972 |

## gemm_pb

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 221.452 |  | 1348 | 1439 | 1500 | 1368 | 0.53 | 298462 |
| sclk1500 | 256.001 |  | 1154 | 1200 | 1500 | 908 | 0.00 | 295304 |
| sclk1680 | 232.302 |  | 1274 | 1323 | 1500 | 1018 | 0.00 | 295993 |

## gemm_pb_relu (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 174.454 | -21.22 (0.25) | 1725 | 1825 | 1500 | 1354 | 0.60 | 300996 |
| sclk1500 | 241.146 | -5.80 (0.10) | 1225 | 1269 | 1500 | 811 | 0.00 | 295285 |
| sclk1680 | 218.536 | -5.93 (0.11) | 1355 | 1402 | 1500 | 908 | 0.00 | 296022 |

## gemm_pb_binary (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 153.918 | -30.50 (0.26) | 2070 | 2124 | 1500 | 1185 | 0.00 | 318680 |
| sclk1500 | 225.287 | -12.00 (0.11) | 1311 | 1350 | 1500 | 687 | 0.00 | 295350 |
| sclk1680 | 203.470 | -12.41 (0.09) | 1456 | 1501 | 1500 | 761 | 0.00 | 296237 |

## Each variant at its reference's default clock

The reference at the default clock (free run), the variant at its own default clock, and each capped or held run of the variant scaled to the reference's default clock: time x the variant's clock / the reference's clock.

| variant | run | slowest XCD MHz | us | us at the reference's default clock | vs the reference % | note |
|---|---|---|---|---|---|---|
| gemm_pb_relu | free | 1725 | 174.45 |  | -21.2 | ref gemm_pb: 221.45 us at 1348 MHz |
| gemm_pb_relu | sclk1500 | 1225 | 241.15 | 219.09 | -1.1 | clock -9.1% from the reference's |
| gemm_pb_relu | sclk1680 | 1355 | 218.54 | 219.64 | -0.8 | clock +0.5% from the reference's |
| gemm_pb_binary | free | 2070 | 153.92 |  | -30.5 | ref gemm_pb: 221.45 us at 1348 MHz |
| gemm_pb_binary | sclk1500 | 1311 | 225.29 | 219.14 | -1.0 | clock -2.7% from the reference's |
| gemm_pb_binary | sclk1680 | 1456 | 203.47 | 219.80 | -0.7 | clock +8.0% from the reference's |
| v9_no_global | free | 1637 | 179.28 |  | -19.1 | ref v9_full: 221.55 us at 1352 MHz |
| v9_no_global | sclk1500 | 1197 | 241.48 | 213.71 | -3.5 | clock -11.5% from the reference's |
| v9_no_global | sclk1680 | 1318 | 219.55 | 214.00 | -3.4 | clock -2.5% from the reference's |
| v9_full_fill | free | 1355 | 223.03 |  | +0.7 | ref v9_full: 221.55 us at 1352 MHz |
| v9_full_fill | sclk1500 | 1157 | 258.91 | 221.46 | -0.0 | clock -14.5% from the reference's |
| v9_full_fill | sclk1680 | 1276 | 235.04 | 221.85 | +0.1 | clock -5.6% from the reference's |
| v9_no_global_rand | free | 1625 | 181.14 |  | -18.8 | ref v9_full_fill: 223.03 us at 1355 MHz |
| v9_no_global_rand | sclk1500 | 1207 | 241.71 | 215.28 | -3.5 | clock -10.9% from the reference's |
| v9_no_global_rand | sclk1680 | 1332 | 219.31 | 215.54 | -3.4 | clock -1.7% from the reference's |

## The stripped code objects

- no_global: 64 lines deleted, 0 added; 0 buffer_load, 512 v_mfma, 160 ds_read, 32 ds_write; LDS 135040 bytes; ISA check passed
- no_global_rand: 64 lines deleted, 57 added; 0 buffer_load, 512 v_mfma, 160 ds_read, 33 ds_write; LDS 135040 bytes; ISA check passed
- full_fill: 0 lines deleted, 57 added; 64 buffer_load, 512 v_mfma, 160 ds_read, 33 ds_write; LDS 135040 bytes; ISA check passed
