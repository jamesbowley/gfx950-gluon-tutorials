# Timing with the clock capped (MI355X)

Each mode set by hand before its run; the state found in sysfs is listed per run. Conditions interleaved in shuffled 5 s blocks after a warm-up on the same mix. 'vs ref': gemm_pb_zeros against gemm_pb, each ablation variant against v9_full, paired within rounds of the same run. 'vs free': the same condition in the free run.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## Runs

| run | label | GPU | perf level | OD_SCLK max MHz (start / end) |
|---|---|---|---|---|
| lock_free | free | 0000:e5:00.0 | auto | 2400 / 2400 |

## gemm_pb

| label | us | vs free % | vs ref % (95%) | cycles vs ref % | clock MHz | slowest XCD MHz | FCLK MHz | socket W | PPT | cycles |
|---|---|---|---|---|---|---|---|---|---|---|
| free | 187.048 | +0.00 |  |  | 1670 | 1591 | 1500 | 1401 | 1.00 | 312333 |

## gemm_lp

| label | us | vs free % | vs ref % (95%) | cycles vs ref % | clock MHz | slowest XCD MHz | FCLK MHz | socket W | PPT | cycles |
|---|---|---|---|---|---|---|---|---|---|---|
| free | 139.086 | +0.00 |  |  | 2277 | 2238 | 1500 | 806 | 0.00 | 316713 |

## read64

| label | us | vs free % | vs ref % (95%) | cycles vs ref % | clock MHz | slowest XCD MHz | FCLK MHz | socket W | PPT | cycles |
|---|---|---|---|---|---|---|---|---|---|---|
| free | 11.825 | +0.00 |  |  | 2318 | 2266 | 1500 | 1020 | 0.00 | 27407 |

## gemm_pb_zeros (ref gemm_pb)

| label | us | vs free % | vs ref % (95%) | cycles vs ref % | clock MHz | slowest XCD MHz | FCLK MHz | socket W | PPT | cycles |
|---|---|---|---|---|---|---|---|---|---|---|
| free | 149.057 | +0.00 | -20.31 (0.21) | +6.24 | 2226 | 2183 | 1500 | 963 | 0.00 | 331830 |

## v9_full

| label | us | vs free % | vs ref % (95%) | cycles vs ref % | clock MHz | slowest XCD MHz | FCLK MHz | socket W | PPT | cycles |
|---|---|---|---|---|---|---|---|---|---|---|
| free | 187.253 | +0.00 |  |  | 1673 | 1594 | 1500 | 1401 | 1.00 | 313182 |

## v9_no_global (ref v9_full)

| label | us | vs free % | vs ref % (95%) | cycles vs ref % | clock MHz | slowest XCD MHz | FCLK MHz | socket W | PPT | cycles |
|---|---|---|---|---|---|---|---|---|---|---|
| free | 139.782 | +0.00 | -25.36 (12.53) | -4.78 | 2149 | 2102 | 1500 | 881 | 0.09 | 300345 |

## v9_no_lds (ref v9_full)

| label | us | vs free % | vs ref % (95%) | cycles vs ref % | clock MHz | slowest XCD MHz | FCLK MHz | socket W | PPT | cycles |
|---|---|---|---|---|---|---|---|---|---|---|
| free | 152.813 | +0.00 | -18.39 (0.10) | +4.00 | 2131 | 2076 | 1500 | 1215 | 0.01 | 325708 |

## v9_mfma_only (ref v9_full)

| label | us | vs free % | vs ref % (95%) | cycles vs ref % | clock MHz | slowest XCD MHz | FCLK MHz | socket W | PPT | cycles |
|---|---|---|---|---|---|---|---|---|---|---|
| free | 134.842 | +0.00 | -27.99 (1.58) | -7.09 | 2158 | 2117 | 1500 | 808 | 0.00 | 291016 |
