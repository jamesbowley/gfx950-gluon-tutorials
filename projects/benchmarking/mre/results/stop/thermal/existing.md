# The wobble and the drift in the recorded runs

`stop_thermal.py --existing` (CPU only, recorded runs).

## 1. Six GPUs at once: is anything in step across GPUs?

`longsets5`: `read64` on GPUs 05, 15, 65, 75, e5, f5 at once for 1800 s (starts within 0.5 s), 1 s means from 100 to 1700 s. Coherence averaged over the band, mean over the 15 pairs; null: the same GPUs paired with 3 sampled GPUs of `longsets6` (another session), aligned by time since the start. The band means of unrelated series sit near the null column; at a single period the 95% level is about 0.39. Phase: at the strongest cross-spectral line in the band.

| signal | coherence 80-200 s, same session | other session | phase between GPUs (deg) | coherence 25-45 s, same session | other session |
|---|---|---|---|---|---|
| socket_c | 0.68 | 0.08 | -8 to +9 | 0.17 | 0.15 |
| clk | 0.14 | 0.13 | -162 to +86 | 0.12 | 0.15 |
| socket_w | 0.14 | 0.13 | -155 to +143 | 0.14 | 0.14 |
| time | 0.20 | 0.09 | -103 to +172 | 0.13 | 0.17 |

The common part of the six socket temperatures (mean of the detrended series): SD 0.207 C; each GPU's correlation with it 0.94 to 0.99 at zero lag; strongest periods 800 s (46%), 400 s (38%), 267 s (11%). Mean socket temperature trend over the run: -0.16 C per 1000 s.

## 2. The wobble, signal by signal

Steady part of each stage 1 run (`gemm_pb`: `repeat/`, from 300 s; `gemm_lp`: `long/`, from 120 s), 1 s means. At the period of the strongest line of the kernel's time in 25-45 s: each signal's amplitude, its phase against the time (0: in step, +-180: opposite) and coherence with it. Median over the runs (phase: circular mean).

**gemm_pb** (5 runs; mean 1401 W, at the power limit 100% of the time; clocks 1640 MHz on XCDs 0-3, 1677 MHz on XCDs 4-7): the time's line at 33 s, amplitude 0.067%.

| signal | amplitude | phase against the time (deg) | coherence |
|---|---|---|---|
| socket power (W) | 0.031 | +7 | 0.43 |
| XCD power (W) | 0.189 | +158 | 0.53 |
| AID power (W) | 0.076 | -158 | 0.97 |
| HBM power (W) | 0.051 | -128 | 0.86 |
| PPT clock limit (MHz) | 2.058 | -174 | 0.97 |
| clock, XCDs 0-3 (MHz) | 1.001 | -131 | 0.98 |
| clock, XCDs 4-7 (MHz) | 2.060 | +26 | 0.98 |
| socket temperature (C) | 0.031 | +141 | 0.72 |

**gemm_lp** (4 runs; mean 809 W, at the power limit 0% of the time; clocks 2272 MHz on XCDs 0-3, 2287 MHz on XCDs 4-7): the time's line at 30 s, amplitude 0.131%.

| signal | amplitude | phase against the time (deg) | coherence |
|---|---|---|---|
| socket power (W) | 1.426 | +178 | 0.98 |
| XCD power (W) | 1.240 | -179 | 0.99 |
| AID power (W) | 0.073 | -180 | 0.96 |
| HBM power (W) | 0.052 | -170 | 0.83 |
| PPT clock limit (MHz) | 0.000 | -11 | 0.37 |
| clock, XCDs 0-3 (MHz) | 1.543 | -72 | 0.96 |
| clock, XCDs 4-7 (MHz) | 7.018 | +177 | 0.98 |
| socket temperature (C) | 0.075 | +150 | 0.55 |

## 3. The slow wander of `gemm_pb`: time against socket temperature

30 s means of each `gemm_pb` repeat from 300 to 900 s: the range of the socket temperature and of the time, the slope of time on temperature and their correlation.

| run | socket C range | time range % | slope %/C | correlation |
|---|---|---|---|---|
| gemm_pb_p0_r0 | 0.63 | 0.087 | +0.056 | +0.39 |
| gemm_pb_p0_r1 | 0.57 | 0.130 | +0.037 | +0.12 |
| gemm_pb_p0_r2 | 0.43 | 0.077 | +0.055 | +0.40 |
| gemm_pb_p0_r3 | 0.63 | 0.090 | +0.032 | +0.25 |
| gemm_pb_p0_r4 | 0.49 | 0.100 | +0.066 | +0.34 |

Figures: `existing_1.png` (six GPUs), `existing_2.png` (the wobble's signals).

