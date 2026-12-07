# How long to discard and measure when the starting state is not known

Runs: `startstate` (mre/stop_startstate.py). Each kernel from three starting states: **cold** (idle until the socket stops cooling), **hot0** (180 s of gemm_pb, the kernel queued straight behind it) and **hot60** (the same, then 60 s idle). Every setting "discard D s, then average T s" is scored against each run's own late level (the mean of its last 60 s).

- **Bias**: the largest |mean error| over the starting states (the part that repeats; only a longer discard reduces it), plus the starting state's reference shift where it is significant (below).
- **Noise**: the spread of the errors around each starting state's mean, pooled over the starting states, plus Phi, the SD of one result between runs (allocation, process), which no run can see against its own level. Phi is the spread of these runs' late levels within each starting state, pooled: each run is a new process with the per-tensor ring that the procedure uses.
- **Worst case**: bias + 2 SD. The cheapest setting is the least D + T with the worst case within the tolerance, at most 30 s, with a discard of at least 0.5 s: after idle the first ~50 ms run 5 to 25% slow, which in a window from 0 s can cancel a cold start's fast phase by chance.

## Runs

| kernel | cold | hot0 | hot60 | late level us | Phi % (df) | earlier Phi % (source) |
|---|---|---|---|---|---|---|
| gemm_pb | 3 | 3 | 3 | 188.974 | 0.083 (6) | 0.118 (recipe, 100 whole sets) |
| gemm_short | 2 | 2 | 2 | 12.999 | 0.428 (3) | 0.367 (recipe, 100 whole sets) |
| gemm_lp | 2 | 2 | 2 | 138.535 | 0.153 (3) | 0.374 (separate cold runs) |
| read1g | 2 | 2 | 2 | 174.098 | 0.149 (3) | 0.208 (separate cold runs) |
| read64 | 2 | 2 | 2 | 11.756 | 0.131 (3) | 0.144 (recipe, 100 whole sets) |

**The reference shift.** A run's own late level is the mean of its last minute, after 300 s (gemm_pb, read64) or 180 s of the kernel; a hot0 run had 180 s of gemm_pb before that. The mean late level of each starting state against hot0's, with its standard error from Phi; shifts that pass a two-sided t test at 5% are added to that state's bias.

| kernel | cold against hot0 % | hot60 against hot0 % |
|---|---|---|
| gemm_pb | -0.192 ± 0.068 (added) | -0.050 ± 0.068 |
| gemm_short | -0.141 ± 0.428 | -0.604 ± 0.428 |
| gemm_lp | -0.075 ± 0.153 | -0.326 ± 0.153 |
| read1g | -0.080 ± 0.149 | +0.104 ± 0.149 |
| read64 | -0.200 ± 0.131 | -0.121 ± 0.131 |

![Every run](ss_traces.png)

*Each run's 1 s means against its own late level (left) and its first 40 s with 0.25 s means (right). Blue: cold, red: hot0, orange: hot60. Dotted: ±1%.*

## The cheapest setting per tolerance

**gemm_pb**

| tolerance | cheapest within the cap | bias % | 2 SD % | worst case % | largest seen % | RMS % | with bias <= tol / 3 |
|---|---|---|---|---|---|---|---|
| 0.25% | none | - | - | - | - | - | none |
| 0.5% | none | - | - | - | - | - | none |
| 1% | 7.5 s + 15 s = 22.5 s | 0.80 | 0.20 | 0.99 | 0.66 | 0.49 | 60 s + 0.5 s = 60.5 s |
| 2% | 0.5 s + 0.5 s = 1 s | 1.17 | 0.35 | 1.52 | 1.30 | 0.86 | 25 s + 2 s = 27 s |

Bootstrap over runs at 1%: the cheapest D + T is 8.5 to 27 s (5 to 95%); 0% of resamples find nothing within the cap.

**gemm_short**

| tolerance | cheapest within the cap | bias % | 2 SD % | worst case % | largest seen % | RMS % | with bias <= tol / 3 |
|---|---|---|---|---|---|---|---|
| 0.25% | none | - | - | - | - | - | none |
| 0.5% | none | - | - | - | - | - | none |
| 1% | 3 s + 0.5 s = 3.5 s | 0.10 | 0.86 | 0.96 | 0.13 | 0.08 | none |
| 2% | 0.5 s + 0.5 s = 1 s | 0.18 | 0.88 | 1.06 | 0.24 | 0.12 | 0.5 s + 0.5 s = 1 s |

Bootstrap over runs at 1%: the cheapest D + T is 1 to 3.5 s (5 to 95%); 0% of resamples find nothing within the cap.

**gemm_lp**

| tolerance | cheapest within the cap | bias % | 2 SD % | worst case % | largest seen % | RMS % | with bias <= tol / 3 |
|---|---|---|---|---|---|---|---|
| 0.25% | none | - | - | - | - | - | none |
| 0.5% | 3 s + 0.5 s = 3.5 s | 0.13 | 0.32 | 0.45 | 0.19 | 0.11 | 3 s + 0.5 s = 3.5 s |
| 1% | 0.5 s + 0.5 s = 1 s | 0.21 | 0.42 | 0.63 | 0.32 | 0.18 | 0.5 s + 0.5 s = 1 s |
| 2% | 0.5 s + 0.5 s = 1 s | 0.21 | 0.42 | 0.63 | 0.32 | 0.18 | 0.5 s + 0.5 s = 1 s |

Bootstrap over runs at 1%: the cheapest D + T is 1 to 1 s (5 to 95%); 0% of resamples find nothing within the cap.

**read1g**

| tolerance | cheapest within the cap | bias % | 2 SD % | worst case % | largest seen % | RMS % | with bias <= tol / 3 |
|---|---|---|---|---|---|---|---|
| 0.25% | none | - | - | - | - | - | none |
| 0.5% | none | - | - | - | - | - | 90 s + 0.5 s = 90.5 s |
| 1% | 0.5 s + 0.5 s = 1 s | 0.36 | 0.47 | 0.83 | 0.46 | 0.25 | 1 s + 0.5 s = 1.5 s |
| 2% | 0.5 s + 0.5 s = 1 s | 0.36 | 0.47 | 0.83 | 0.46 | 0.25 | 0.5 s + 0.5 s = 1 s |

Bootstrap over runs at 1%: the cheapest D + T is 1 to 1 s (5 to 95%); 0% of resamples find nothing within the cap.

**read64**

| tolerance | cheapest within the cap | bias % | 2 SD % | worst case % | largest seen % | RMS % | with bias <= tol / 3 |
|---|---|---|---|---|---|---|---|
| 0.25% | none | - | - | - | - | - | none |
| 0.5% | 15 s + 0.5 s = 15.5 s | 0.04 | 0.34 | 0.38 | 0.13 | 0.08 | none |
| 1% | 1 s + 1 s = 2 s | 0.32 | 0.62 | 0.95 | 0.61 | 0.32 | 1 s + 1 s = 2 s |
| 2% | 0.5 s + 0.5 s = 1 s | 0.15 | 1.05 | 1.20 | 0.51 | 0.37 | 0.5 s + 0.5 s = 1 s |

Bootstrap over runs at 1%: the cheapest D + T is 1 to 3.5 s (5 to 95%); 0% of resamples find nothing within the cap.

## One setting for each kind of kernel

The firmware check decides the kind: power-bound when the kernel is at the power limit for more than half the firmware ticks over 2 to 10 s. A setting for a group must hold for every kernel in it (the worst case is the largest over the kernels).

| kind | tolerance | cheapest setting | worst case % (or the best within the cap) |
|---|---|---|---|
| power-bound | 0.25% | none within the cap | 0.87 |
| power-bound | 0.5% | none within the cap | 0.87 |
| power-bound | 1% | 7.5 s + 15 s = 22.5 s | 0.99 |
| power-bound | 2% | 0.5 s + 0.5 s = 1 s | 1.52 |
| not power-bound | 0.25% | none within the cap | 0.91 |
| not power-bound | 0.5% | none within the cap | 0.91 |
| not power-bound | 1% | 3 s + 0.5 s = 3.5 s | 0.96 |
| not power-bound | 2% | 0.5 s + 0.5 s = 1 s | 1.20 |
| not power-bound, without read64 | 0.25% | none within the cap | 0.91 |
| not power-bound, without read64 | 0.5% | none within the cap | 0.91 |
| not power-bound, without read64 | 1% | 3 s + 0.5 s = 3.5 s | 0.96 |
| not power-bound, without read64 | 2% | 0.5 s + 0.5 s = 1 s | 1.06 |

![Grids](ss_grids.png)

*Per kernel: the bias, the noise (2 SD, with Phi), the worst case with contours at each tolerance and the cheapest setting on each (x: cells whose bootstrap interval crosses 1%), and the largest error seen against each run's own late level.*

![Each starting state](ss_conditions.png)

*The mean error of each starting state (signed: negative is faster than the late level).*

![Cost](ss_cost.png)

## When one run is not enough: repeats

k runs of the same setting (each a new process) divide the noise variance, Phi included, by k, but not the bias. The variance x cost of one run is the same for any k, so the best run to repeat minimises (noise var + Phi) x (D + T); with independent noise of SD s per 1 s and floor Phi, T = s sqrt(D / Phi). The original rule, least MSE x T, is shown next to it.

| kernel | D (cheapest at 1%) | T per repeat, measured | T = s sqrt(D / Phi) | least MSE x T | least MSE x (D + T) | runs of that setting for 0.25 / 0.5% |
|---|---|---|---|---|---|---|
| gemm_pb | 7.5 s | 3 s | 6.1 s (s = 0.18%) | 60 + 0.5 s, worst 0.68% | 0 + 0.5 s, worst 1.21% | bias over / bias over |
| gemm_short | 3 s | 0.5 s | 0.2 s (s = 0.04%) | 90 + 0.5 s, worst 0.91% | 40 + 33 s, worst 0.86% | 33 / 5 |
| gemm_lp | 0.5 s | 0.5 s | 0.6 s (s = 0.12%) | 10 + 0.5 s, worst 0.44% | 0 + 0.5 s, worst 0.77% | 100 / 3 |
| read1g | 0.5 s | 0.5 s | 0.7 s (s = 0.14%) | 90 + 0.5 s, worst 0.39% | 0 + 0.5 s, worst 0.74% | bias over / 12 |
| read64 | 1 s | 1 s | 2.1 s (s = 0.28%) | 15 + 0.5 s, worst 0.38% | 0 + 0.5 s, worst 0.70% | bias over / 13 |

![Efficiency](ss_efficiency.png)

![RMS against T](ss_rms_T.png)

## Does the firmware check pick the right kernels?

Per run: the error of the short setting (2 s + 10 s), the share of firmware ticks at the power limit over 2 to 10 s and in the late window, and the socket and hottest HBM stack temperatures over the first second and the late window.

| run | error % | PPT 2-10 s | PPT late | check says | socket C start / late | HBM C start / late |
|---|---|---|---|---|---|---|
| gemm_lp_cold_r0 | -0.02 | 0.00 | 0.00 | not | 41.8 / 47.3 | 32.6 / 37.0 |
| gemm_lp_cold_r1 | -0.13 | 0.00 | 0.00 | not | 41.5 / 47.3 | 32.1 / 37.0 |
| gemm_lp_hot0_r0 | +0.04 | 0.00 | 0.00 | not | 58.8 / 47.5 | 43.1 / 37.0 |
| gemm_lp_hot0_r1 | +0.09 | 0.00 | 0.00 | not | 59.0 / 47.2 | 43.3 / 37.0 |
| gemm_lp_hot60_r0 | +0.14 | 0.00 | 0.00 | not | 41.5 / 47.5 | 32.8 / 37.2 |
| gemm_lp_hot60_r1 | +0.01 | 0.00 | 0.00 | not | 41.5 / 47.3 | 32.8 / 37.0 |
| gemm_pb_cold_r0 | -0.74 | 1.00 | 1.00 | power-bound | 44.7 / 62.8 | 34.4 / 46.0 |
| gemm_pb_cold_r1 | -0.78 | 1.00 | 1.00 | power-bound | 44.7 / 62.5 | 34.6 / 45.3 |
| gemm_pb_cold_r2 | -0.62 | 1.00 | 1.00 | power-bound | 44.8 / 62.3 | 34.8 / 45.3 |
| gemm_pb_hot0_r0 | -0.07 | 1.00 | 1.00 | power-bound | 63.0 / 63.2 | 45.8 / 46.0 |
| gemm_pb_hot0_r1 | +0.03 | 1.00 | 1.00 | power-bound | 62.5 / 62.7 | 46.0 / 46.0 |
| gemm_pb_hot0_r2 | -0.13 | 1.00 | 1.00 | power-bound | 62.7 / 62.3 | 45.9 / 45.8 |
| gemm_pb_hot60_r0 | -0.92 | 1.00 | 1.00 | power-bound | 44.5 / 62.6 | 34.8 / 45.8 |
| gemm_pb_hot60_r1 | -0.63 | 1.00 | 1.00 | power-bound | 44.3 / 62.4 | 34.6 / 45.5 |
| gemm_pb_hot60_r2 | -0.68 | 1.00 | 1.00 | power-bound | 44.3 / 62.7 | 34.6 / 46.0 |
| gemm_short_cold_r0 | -0.14 | 0.22 | 0.20 | not | 43.2 / 55.7 | 36.2 / 45.8 |
| gemm_short_cold_r1 | -0.06 | 0.24 | 0.23 | not | 42.5 / 55.6 | 35.6 / 45.4 |
| gemm_short_hot0_r0 | +0.02 | 0.19 | 0.19 | not | 60.9 / 56.0 | 47.2 / 46.0 |
| gemm_short_hot0_r1 | +0.06 | 0.22 | 0.21 | not | 61.0 / 56.0 | 47.7 / 46.0 |
| gemm_short_hot60_r0 | +0.01 | 0.24 | 0.24 | not | 42.7 / 56.0 | 36.4 / 46.0 |
| gemm_short_hot60_r1 | -0.02 | 0.25 | 0.26 | not | 42.5 / 55.8 | 36.2 / 45.8 |
| read1g_cold_r0 | +0.10 | 0.00 | 0.00 | not | 41.8 / 49.4 | 52.5 / 65.0 |
| read1g_cold_r1 | -0.08 | 0.00 | 0.00 | not | 41.9 / 49.2 | 52.9 / 64.8 |
| read1g_hot0_r0 | +0.28 | 0.00 | 0.00 | not | 58.8 / 49.4 | 63.4 / 65.0 |
| read1g_hot0_r1 | +0.37 | 0.00 | 0.00 | not | 58.7 / 49.3 | 63.1 / 65.0 |
| read1g_hot60_r0 | -0.03 | 0.00 | 0.00 | not | 41.3 / 49.3 | 52.5 / 64.3 |
| read1g_hot60_r1 | -0.09 | 0.00 | 0.00 | not | 40.9 / 48.9 | 52.3 / 64.1 |
| read64_cold_r0 | -0.00 | 0.00 | 0.00 | not | 41.4 / 48.9 | 49.5 / 60.9 |
| read64_cold_r1 | -0.39 | 0.00 | 0.00 | not | 41.0 / 48.2 | 48.9 / 60.0 |
| read64_hot0_r0 | -0.23 | 0.00 | 0.00 | not | 58.6 / 48.5 | 60.6 / 60.3 |
| read64_hot0_r1 | -0.13 | 0.00 | 0.00 | not | 58.9 / 48.2 | 60.3 / 60.0 |
| read64_hot60_r0 | -0.04 | 0.00 | 0.00 | not | 41.4 / 48.7 | 49.8 / 60.7 |
| read64_hot60_r1 | +0.20 | 0.00 | 0.00 | not | 40.9 / 48.3 | 49.9 / 60.9 |

Slope of the 1 s means against temperature, every run of a kernel together from 2 s on:

| kernel | %/C against socket (range C) | %/C against hottest HBM (range C) |
|---|---|---|
| gemm_pb | +0.150 (6.8) | +0.136 (7.6) |
| gemm_short | +0.014 (7.0) | +0.010 (7.9) |
| gemm_lp | +0.041 (6.0) | +0.027 (7.0) |
| read1g | +0.115 (5.9) | +0.059 (6.9) |
| read64 | -0.004 (6.3) | -0.032 (7.6) |

## Reproducing

From `projects/benchmarking/mres/`: `python3 start_state.py` (CPU only).
