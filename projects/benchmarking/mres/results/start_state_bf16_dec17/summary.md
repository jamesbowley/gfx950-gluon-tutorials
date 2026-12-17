# How long to discard and measure when the starting state is not known

Runs: `startstate_bf16_dec17` (mre/stop_startstate.py). Each kernel from three starting states: **cold** (idle until the socket stops cooling), **hot0** (180 s of gemm_pb, the kernel queued straight behind it) and **hot60** (the same, then 60 s idle). Every setting "discard D s, then average T s" is scored against each run's own late level (the mean of its last 60 s).

- **Bias**: the largest |mean error| over the starting states (the part that repeats; only a longer discard reduces it), plus the starting state's reference shift where it is significant (below).
- **Noise**: the spread of the errors around each starting state's mean, pooled over the starting states, plus Phi, the SD of one result between runs (allocation, process), which no run can see against its own level. Phi is the spread of these runs' late levels within each starting state, pooled: each run is a new process with the per-tensor ring that the procedure uses.
- **Worst case**: bias + 2 SD. The cheapest setting is the least D + T with the worst case within the tolerance, at most 30 s, with a discard of at least 0.5 s: after idle the first ~50 ms run 5 to 25% slow, which in a window from 0 s can cancel a cold start's fast phase by chance.

## Runs

| kernel | cold | hot0 | hot60 | late level us | Phi % (df) | earlier Phi % (source) |
|---|---|---|---|---|---|---|
| gemm_pb_bf16 | 3 | 3 | 3 | 174.830 | 0.092 (6) | n/a (none) |

**The reference shift.** A run's own late level is the mean of its last minute, after 300 s (gemm_pb, read64) or 180 s of the kernel; a hot0 run had 180 s of gemm_pb before that. The mean late level of each starting state against hot0's, with its standard error from Phi; shifts that pass a two-sided t test at 5% are added to that state's bias.

| kernel | cold against hot0 % | hot60 against hot0 % |
|---|---|---|
| gemm_pb_bf16 | -0.014 ± 0.075 | -0.088 ± 0.075 |

![Every run](ss_traces.png)

*Each run's 1 s means against its own late level (left) and its first 40 s with 0.25 s means (right). Blue: cold, red: hot0, orange: hot60. Dotted: ±1%.*

## The cheapest setting per tolerance

**gemm_pb_bf16**

| tolerance | cheapest within the cap | bias % | 2 SD % | worst case % | largest seen % | RMS % | with bias <= tol / 3 |
|---|---|---|---|---|---|---|---|
| 0.25% | none | - | - | - | - | - | none |
| 0.5% | none | - | - | - | - | - | 60 s + 7.5 s = 67.5 s |
| 1% | 10 s + 2 s = 12 s | 0.64 | 0.35 | 0.99 | 0.78 | 0.55 | 25 s + 0.5 s = 25.5 s |
| 2% | 0.5 s + 0.5 s = 1 s | 1.04 | 0.44 | 1.48 | 1.23 | 0.82 | 7.5 s + 0.5 s = 8 s |

Bootstrap over runs at 1%: the cheapest D + T is 3.5 to 15 s (5 to 95%); 0% of resamples find nothing within the cap.

## One setting for each kind of kernel

The firmware check decides the kind: power-bound when the kernel is at the power limit for more than half the firmware ticks over 2 to 10 s. A setting for a group must hold for every kernel in it (the worst case is the largest over the kernels).

| kind | tolerance | cheapest setting | worst case % (or the best within the cap) |
|---|---|---|---|
| power-bound | 0.25% | none within the cap | 0.59 |
| power-bound | 0.5% | none within the cap | 0.59 |
| power-bound | 1% | 10 s + 2 s = 12 s | 0.99 |
| power-bound | 2% | 0.5 s + 0.5 s = 1 s | 1.48 |

![Grids](ss_grids.png)

*Per kernel: the bias, the noise (2 SD, with Phi), the worst case with contours at each tolerance and the cheapest setting on each (x: cells whose bootstrap interval crosses 1%), and the largest error seen against each run's own late level.*

![Each starting state](ss_conditions.png)

*The mean error of each starting state (signed: negative is faster than the late level).*

![Cost](ss_cost.png)

## When one run is not enough: repeats

k runs of the same setting (each a new process) divide the noise variance, Phi included, by k, but not the bias. The variance x cost of one run is the same for any k, so the best run to repeat minimises (noise var + Phi) x (D + T); with independent noise of SD s per 1 s and floor Phi, T = s sqrt(D / Phi). The original rule, least MSE x T, is shown next to it.

| kernel | D (cheapest at 1%) | T per repeat, measured | T = s sqrt(D / Phi) | least MSE x T | least MSE x (D + T) | runs of that setting for 0.25 / 0.5% |
|---|---|---|---|---|---|---|
| gemm_pb_bf16 | 10 s | 5 s | 7.0 s (s = 0.21%) | 90 + 0.5 s, worst 0.63% | 0 + 0.5 s, worst 1.09% | bias over / bias over |

![Efficiency](ss_efficiency.png)

![RMS against T](ss_rms_T.png)

## Does the firmware check pick the right kernels?

Per run: the error of the short setting (2 s + 10 s), the share of firmware ticks at the power limit over 2 to 10 s and in the late window, and the socket and hottest HBM stack temperatures over the first second and the late window.

| run | error % | PPT 2-10 s | PPT late | check says | socket C start / late | HBM C start / late |
|---|---|---|---|---|---|---|
| gemm_pb_bf16_cold_r0 | -0.48 | 1.00 | 1.00 | power-bound | 48.0 / 69.2 | 35.8 / 49.0 |
| gemm_pb_bf16_cold_r1 | -0.79 | 1.00 | 1.00 | power-bound | 47.9 / 68.7 | 36.7 / 48.7 |
| gemm_pb_bf16_cold_r2 | -0.89 | 1.00 | 1.00 | power-bound | 48.1 / 68.4 | 37.1 / 48.5 |
| gemm_pb_bf16_hot0_r0 | -0.04 | 1.00 | 1.00 | power-bound | 69.4 / 69.5 | 49.0 / 49.0 |
| gemm_pb_bf16_hot0_r1 | +0.00 | 1.00 | 1.00 | power-bound | 69.0 / 68.9 | 49.0 / 49.0 |
| gemm_pb_bf16_hot0_r2 | +0.25 | 1.00 | 1.00 | power-bound | 68.5 / 68.3 | 48.6 / 48.0 |
| gemm_pb_bf16_hot60_r0 | -0.55 | 1.00 | 1.00 | power-bound | 48.5 / 69.0 | 37.5 / 49.0 |
| gemm_pb_bf16_hot60_r1 | -0.59 | 1.00 | 1.00 | power-bound | 47.7 / 68.5 | 37.1 / 48.4 |
| gemm_pb_bf16_hot60_r2 | -0.77 | 1.00 | 1.00 | power-bound | 47.7 / 68.3 | 36.8 / 48.1 |

Slope of the 1 s means against temperature, every run of a kernel together from 2 s on:

| kernel | %/C against socket (range C) | %/C against hottest HBM (range C) |
|---|---|---|
| gemm_pb_bf16 | +0.157 (6.7) | +0.125 (8.8) |

## Reproducing

From `projects/benchmarking/mres/`: `python3 start_state.py` (CPU only).
