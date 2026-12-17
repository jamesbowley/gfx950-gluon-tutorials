# Kernels you won't run, at the real kernel's clock (MI355X)

Each clock mode set by hand before its run; the state found in sysfs is listed per run. Conditions interleaved in shuffled 5 s blocks after a warm-up on the same mix. Clocks are the slowest XCD's. 'vs ref': each stripped kernel against v9_full, each input against gemm_pb (random normal), paired within rounds of the same run.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## Runs

| run | label | GPU | perf level | OD_SCLK max MHz (start / end) |
|---|---|---|---|---|
| strip_free | free | 0000:65:00.0 | auto | 2400 / 2400 |
| strip_sclk1500 | sclk1500 | 0000:65:00.0 | manual | 1500 / 1500 |

## v9_full

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 221.736 |  | 1350 | 1441 | 1500 | 1365 | 0.50 | 299409 |
| sclk1500 | 256.667 |  | 1155 | 1200 | 1500 | 908 | 0.00 | 296497 |

## v9_no_global (ref v9_full)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 162.848 | -26.55 (19.65) | 1833 | 1926 | 1500 | 1081 | 0.00 | 298444 |
| sclk1500 | 231.758 | -9.71 (7.17) | 1249 | 1286 | 1500 | 647 | 0.00 | 289515 |

## v9_no_global_rand (ref v9_full)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 192.375 | -13.24 (0.37) | 1614 | 1771 | 1500 | 1167 | 0.00 | 310470 |
| sclk1500 | 252.874 | -1.48 (0.07) | 1220 | 1256 | 1500 | 687 | 0.00 | 308414 |

## gemm_pb

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 221.597 |  | 1346 | 1437 | 1500 | 1366 | 0.52 | 298329 |
| sclk1500 | 255.853 |  | 1155 | 1201 | 1500 | 908 | 0.00 | 295452 |

## gemm_pb_relu (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 175.021 | -21.02 (0.34) | 1719 | 1823 | 1500 | 1345 | 0.58 | 300836 |
| sclk1500 | 241.028 | -5.79 (0.06) | 1225 | 1269 | 1500 | 811 | 0.00 | 295372 |

## gemm_pb_binary (ref gemm_pb)

| label | us | vs ref % (95%) | slowest XCD MHz | mean MHz | FCLK MHz | socket W | PPT | cycles (slowest XCD) |
|---|---|---|---|---|---|---|---|---|
| free | 153.403 | -30.77 (0.22) | 2071 | 2125 | 1500 | 1186 | 0.00 | 317694 |
| sclk1500 | 225.012 | -12.05 (0.16) | 1313 | 1351 | 1500 | 689 | 0.00 | 295371 |

## Each variant at its reference's default clock

The reference at the default clock (free run), the variant at its own default clock, and each capped or held run of the variant scaled to the reference's default clock: time x the variant's clock / the reference's clock.

| variant | run | slowest XCD MHz | us | us at the reference's default clock | vs the reference % | note |
|---|---|---|---|---|---|---|
| gemm_pb_relu | free | 1719 | 175.02 |  | -21.0 | ref gemm_pb: 221.60 us at 1346 MHz |
| gemm_pb_relu | sclk1500 | 1225 | 241.03 | 219.40 | -1.0 | clock -9.0% from the reference's |
| gemm_pb_binary | free | 2071 | 153.40 |  | -30.8 | ref gemm_pb: 221.60 us at 1346 MHz |
| gemm_pb_binary | sclk1500 | 1313 | 225.01 | 219.40 | -1.0 | clock -2.5% from the reference's |
| v9_no_global | free | 1833 | 162.85 |  | -26.6 | ref v9_full: 221.74 us at 1350 MHz |
| v9_no_global | sclk1500 | 1249 | 231.76 | 214.41 | -3.3 | clock -7.5% from the reference's |
| v9_no_global_rand | free | 1614 | 192.37 |  | -13.2 | ref v9_full: 221.74 us at 1350 MHz |
| v9_no_global_rand | sclk1500 | 1220 | 252.87 | 228.40 | +3.0 | clock -9.7% from the reference's |

## The stripped code objects

- no_global: 64 lines deleted, 0 added; 0 buffer_load, 512 v_mfma, 160 ds_read, 32 ds_write; LDS 135040 bytes; ISA check passed
- no_global_rand: 64 lines deleted, 21 added; 0 buffer_load, 512 v_mfma, 160 ds_read, 33 ds_write; LDS 135040 bytes; ISA check passed
