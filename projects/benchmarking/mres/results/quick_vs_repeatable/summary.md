# Quick, medium and repeatable: what each recipe buys (MI355X)

Offsets: each recipe's result against the run's own late level, over every recorded cold and hot start (mean / worst). SD: one result between runs (quick: measured over 30 min of fresh processes; medium and repeatable: estimated, SD_T^2 = SD_span^2 - w_2s^2 + w_33s^2). 'finds': the smallest change one comparison detects at 95%, 2.77 SD / sqrt(k) with k runs of each version. 'trusts': that or the worst offset from cold, whichever is larger (two versions that start in different states can differ by that much). GPU s: per comparison of two versions, k runs each, with about 2 s of build per run. For read64 and skinny64_nt the 33 s window's noise is mostly their level shifts, which also make up much of the quick SD, so the estimated SD of the longer recipes is an upper bound there; it needs measuring (several runs of each recipe).

## gemm_pb

Quick result's SD over 30 min: 0.083%; sigma calibrated within a minute (chain 12): 0.121%. Within-run noise of a 2 s / 33 s mean: 0.136 / 0.029%.

| recipe | rule | s per run | offset from cold, mean / worst % | offset from hot, mean / worst % | SD between runs % | k = 1: finds / trusts % (GPU s) | k = 3: finds / trusts % (GPU s) | k = 8: finds / trusts % (GPU s) |
|---|---|---|---|---|---|---|---|---|
| quick | fixed 0.5 s + 2 s | 2 | -1.15 / 1.40 | -0.15 / 0.90 | 0.083 | 0.23 / 1.40 (9 s) | 0.13 / 1.40 (27 s) | 0.08 / 1.40 (72 s) |
| medium | fixed 10 s + 30 s | 40 | -0.48 / 0.66 | -0.04 / 0.21 | 0.029 | 0.08 / 0.66 (84 s) | 0.05 / 0.66 (252 s) | 0.03 / 0.66 (672 s) |
| repeatable | windows of 10 s, or 33 s at the power limit | 74 | -0.22 / 0.34 | -0.01 / 0.15 | 0.029 | 0.08 / 0.34 (152 s) | 0.05 / 0.34 (456 s) | 0.03 / 0.34 (1216 s) |

A/A: of 66 pairs of quick results of the same kernel over 30 min, 0% are called 'changed' with chain 12's sigma, and 3% with the 30 min sigma.

## gemm_lp

Quick result's SD over 30 min: 0.079%; sigma calibrated within a minute (chain 12): None%. Within-run noise of a 2 s / 33 s mean: 0.106 / 0.019%.

| recipe | rule | s per run | offset from cold, mean / worst % | offset from hot, mean / worst % | SD between runs % | k = 1: finds / trusts % (GPU s) | k = 3: finds / trusts % (GPU s) | k = 8: finds / trusts % (GPU s) |
|---|---|---|---|---|---|---|---|---|
| quick | fixed 0.5 s + 2 s | 2 | -0.06 / 0.23 | +0.08 / 0.25 | 0.079 | 0.22 / 0.23 (9 s) | 0.13 / 0.23 (27 s) | 0.08 / 0.23 (72 s) |
| medium | fixed 10 s + 30 s | 40 | -0.00 / 0.14 | +0.05 / 0.10 | 0.019 | 0.05 / 0.14 (84 s) | 0.03 / 0.14 (252 s) | 0.02 / 0.14 (672 s) |
| repeatable | windows of 10 s, or 33 s at the power limit | 20 | -0.03 / 0.21 | +0.06 / 0.15 | 0.019 | 0.05 / 0.21 (44 s) | 0.03 / 0.21 (132 s) | 0.02 / 0.21 (352 s) |

## read64

Quick result's SD over 30 min: 0.220%; sigma calibrated within a minute (chain 12): 0.147%. Within-run noise of a 2 s / 33 s mean: 0.241 / 0.18%.

| recipe | rule | s per run | offset from cold, mean / worst % | offset from hot, mean / worst % | SD between runs % | k = 1: finds / trusts % (GPU s) | k = 3: finds / trusts % (GPU s) | k = 8: finds / trusts % (GPU s) |
|---|---|---|---|---|---|---|---|---|
| quick | fixed 0.5 s + 2 s | 2 | -0.51 / 1.15 | -0.15 / 1.00 | 0.220 | 0.61 / 1.15 (9 s) | 0.35 / 1.15 (27 s) | 0.22 / 1.15 (72 s) |
| medium | fixed 10 s + 30 s | 40 | -0.19 / 0.90 | -0.04 / 0.48 | 0.180 | 0.50 / 0.90 (84 s) | 0.29 / 0.90 (252 s) | 0.18 / 0.90 (672 s) |
| repeatable | windows of 10 s, or 33 s at the power limit | 20 | -0.25 / 1.02 | -0.06 / 0.56 | 0.180 | 0.50 / 1.02 (44 s) | 0.29 / 1.02 (132 s) | 0.18 / 1.02 (352 s) |

A/A: of 66 pairs of quick results of the same kernel over 30 min, 18% are called 'changed' with chain 12's sigma, and 8% with the 30 min sigma.

## skinny64_nt

Quick result's SD over 30 min: 0.111%; sigma calibrated within a minute (chain 12): 0.085%. Within-run noise of a 2 s / 33 s mean: 0.241 / 0.229%.

| recipe | rule | s per run | offset from cold, mean / worst % | offset from hot, mean / worst % | SD between runs % | k = 1: finds / trusts % (GPU s) | k = 3: finds / trusts % (GPU s) | k = 8: finds / trusts % (GPU s) |
|---|---|---|---|---|---|---|---|---|
| quick | fixed 0.5 s + 2 s | 2 | +0.12 / 0.93 | +0.12 / 0.75 | 0.111 | 0.31 / 0.93 (9 s) | 0.18 / 0.93 (27 s) | 0.11 / 0.93 (72 s) |
| medium | fixed 10 s + 30 s | 40 | +0.04 / 0.91 | +0.09 / 0.72 | 0.229 | 0.63 / 0.91 (84 s) | 0.37 / 0.91 (252 s) | 0.22 / 0.91 (672 s) |
| repeatable | windows of 10 s, or 33 s at the power limit | 66 | +0.02 / 0.78 | +0.09 / 0.73 | 0.229 | 0.63 / 0.78 (136 s) | 0.37 / 0.78 (408 s) | 0.22 / 0.78 (1088 s) |

A/A: of 66 pairs of quick results of the same kernel over 30 min, 14% are called 'changed' with chain 12's sigma, and 5% with the 30 min sigma.

