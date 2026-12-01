# The wobble and the drift, measured with the coolant proxy

`stop_thermal.py --analyse`, run of 12:12:26 to 14:15:24 (`chain_thermal.sh`). GPUs under test: e5, f5. Coolant proxy: the mean socket temperature of GPUs 05, 15, 65, 75, 85, 95 (never under test), each corrected for its own power (slopes 0.000, 0.000, 0.031, 0.051, -0.025, 0.150 C/W, fitted over the idle phases from 120 s in). Host sensors: none (ipmi_log.sh did not run).

## Phases

| phase | start (UTC) | s | coolant proxy at start / end (C) |
|---|---|---|---|
| idle_base | 12:12:26 | 1800 | 40.24 / 40.80 |
| gemm_pb | 12:42:26 | 952 | 40.80 / 40.72 |
| gemm_lp | 12:58:18 | 970 | 40.72 / 40.83 |
| read1g | 13:14:28 | 642 | 40.83 / 41.10 |
| idle_mid | 13:25:10 | 300 | 41.10 / 40.94 |
| gemm_pb_pair | 13:30:10 | 914 | 40.94 / 41.21 |
| idle_tail | 13:45:24 | 1800 | 41.21 / 40.30 |

## 1. Idle: does anything cycle with no load?

Over the idle baseline from 120 s in: each signal's share of variance in the wobble band and the slow band, and its strongest period. Idle GPUs' common part: correlation of each idle GPU's corrected temperature with the mean of the others.

| signal | mean | SD (detrended) | share 25-45 s | share 80-200 s |
|---|---|---|---|---|
| coolant proxy | 40.64 | 0.311 | 0% (40 s) | 35% (180 s) |
| GPU 05 socket C | 40.34 | 0.323 | 1% (30 s) | 36% (180 s) |
| GPU 15 socket C | 46.70 | 0.367 | 1% (40 s) | 33% (180 s) |
| GPU 65 socket C | 38.63 | 0.310 | 0% (36 s) | 35% (180 s) |
| GPU 75 socket C | 37.43 | 0.319 | 0% (40 s) | 33% (180 s) |
| GPU 85 socket C | 41.15 | 0.314 | 0% (40 s) | 34% (180 s) |
| GPU 95 socket C | 39.76 | 0.339 | 0% (33 s) | 35% (180 s) |
| GPU e5 socket C | 39.17 | 0.309 | 0% (40 s) | 33% (180 s) |
| GPU f5 socket C | 39.98 | 0.353 | 0% (40 s) | 33% (180 s) |
| GPU 05 W | 223.27 | 0.332 | 19% (33 s) | 15% (180 s) |
| GPU 15 W | 227.43 | 0.202 | 2% (40 s) | 20% (180 s) |
| GPU 65 W | 213.95 | 0.154 | 3% (40 s) | 21% (180 s) |
| GPU 75 W | 219.62 | 0.213 | 1% (28 s) | 27% (180 s) |
| GPU 85 W | 219.15 | 0.696 | 8% (40 s) | 18% (180 s) |
| GPU 95 W | 225.10 | 0.924 | 6% (26 s) | 14% (180 s) |
| GPU e5 W | 217.62 | 2.200 | 19% (28 s) | 25% (180 s) |
| GPU f5 W | 226.62 | 0.813 | 12% (40 s) | 21% (180 s) |

Idle GPUs against the mean of the other idle GPUs (detrended, idle baseline): 05: +0.98, 15: +0.96, 65: +0.99, 75: +0.98, 85: +0.99, 95: +0.89.

## 2. Each run: the drift, split into the coolant and the GPU's own heating

Levels are means over windows of the run (s since its first replay): 0-10 s, 60-120 s, and the last 60 s (late). Time in % against the late level. Slope: 10 s means of the time against the GPU's own socket temperature from 10 s on (the warm-up gives the temperature range; after 60 s alone it moves too little against the wobble). Predicted: slope x the socket temperature's rise, from 0-10 s to 60-120 s and from 60-120 s to late; the later part split into the coolant (slope x the proxy's rise) and the GPU's own heating (the rest).

| run | kernel | s | socket C 0-10 / 60-120 / late | proxy C 0-10 / 60-120 / late | slope %/C | time change 0-10 s to 60-120 s, observed / predicted % | 60-120 s to late, observed / predicted % | of which coolant % | of which own heating % |
|---|---|---|---|---|---|---|---|---|---|
| gemm_lp_s0_bf5_p0 | gemm_lp | 900 | 45.7 / 47.7 / 47.5 | 40.55 / 40.51 / 40.71 | NaN | +0.10 / NaN | -0.120 / NaN | NaN | NaN |
| gemm_pb_s0_be5_p1 | gemm_pb | 900 | 58.4 / 63.6 / 64.3 | 41.07 / 41.73 / 41.38 | +0.256 | +0.77 / +1.33 | +0.184 / +0.177 | -0.091 | +0.268 |
| gemm_pb_s0_bf5_p0 | gemm_pb | 900 | 56.9 / 62.9 / 64.1 | 40.45 / 40.54 / 41.09 | +0.182 | +0.81 / +1.09 | +0.153 / +0.218 | +0.101 | +0.117 |
| gemm_pb_s0_bf5_p1 | gemm_pb | 900 | 59.3 / 64.0 / 64.2 | 41.07 / 41.73 / 41.38 | +0.202 | +0.89 / +0.94 | +0.136 / +0.035 | -0.072 | +0.107 |
| read1g_s0_bf5_p0 | read1g | 600 | 47.1 / 49.6 / 49.8 | 40.89 / 41.01 / 41.17 | NaN | +0.01 / NaN | +0.010 / NaN | NaN | NaN |

## 3. Each run: the wobble against the coolant, the firmware and the fans

Steady part (from 120 s): the time's strongest line in 25-45 s, its amplitude and share of variance; coherence with the time at that period (phase in degrees) of the coolant proxy, the GPU's PPT clock limit, the clock of XCDs 4-7, and the most coherent fan. Coherence below the last column is indistinguishable from none.

| run | period s | amplitude % | share | coolant proxy | PPT limit | clock XCDs 4-7 | best fan | 95% level |
|---|---|---|---|---|---|---|---|---|
| gemm_lp_s0_bf5_p0 | 33 | 0.107 | 66% | 0.14 (+132) | - | 1.00 (+164) | - | 0.78 |
| gemm_pb_s0_be5_p1 | 33 | 0.127 | 48% | 0.43 (+80) | 0.94 (+155) | 0.99 (+4) | - | 0.78 |
| gemm_pb_s0_bf5_p0 | 33 | 0.214 | 53% | 0.49 (+47) | 1.00 (+116) | 1.00 (+3) | - | 0.78 |
| gemm_pb_s0_bf5_p1 | 33 | 0.220 | 47% | 0.35 (+3) | 0.98 (+96) | 1.00 (+1) | - | 0.78 |
| read1g_s0_bf5_p0 | 30 | 0.010 | 6% | 0.09 (+171) | - | 0.04 (+159) | - | 0.78 |

## 4. `gemm_pb` on GPUs e5 and f5 at once: in step?

From 120 s in, 780 s. Coherence between the two GPUs, band mean (phase at the strongest line). 95% level for unrelated series: about 0.78.

| signal | 25-45 s | 80-200 s |
|---|---|---|
| time | 0.72 (+78) | 0.48 (+15) |
| PPT limit | 0.47 (+17) | 0.39 (-15) |
| clock XCDs 4-7 | 0.68 (+75) | 0.15 (-60) |
| socket C | 0.52 (-109) | 0.60 (+1) |

## 5. After the last load: the coolant proxy settling

Proxy at the start of the idle tail 41.14 C, at its end 40.26 C, idle baseline (its last part) 40.75 C. Exponential fit: time constant 71 s, step +0.70 C, level 40.64 C.


## 6. Is the cycle restarted when the load starts?

Each run's wobble fitted as a sinusoid (1 s means from 40 s to 400 s, or to 290 s for 300 s runs, band-passed to 20-50 s): its period, amplitude, and the time of its first peak after the start of timing. If the load started the cycle, that time would be the same in every run. Rayleigh test of the phases (p small: they cluster).

| run | period s | amplitude % | first peak, s after the start | phase (deg) |
|---|---|---|---|---|
| thermal/gemm_lp_s0_bf5_p0 | 33.49 | 0.097 | 22.9 | 246 |
| thermal/gemm_pb_s0_be5_p1 | 33.40 | 0.102 | 12.7 | 137 |
| thermal/gemm_pb_s0_bf5_p0 | 33.41 | 0.207 | 32.0 | 345 |
| thermal/gemm_pb_s0_bf5_p1 | 33.34 | 0.207 | 5.8 | 62 |
| repeat/gemm_pb_p0_r0 | 33.23 | 0.073 | 30.1 | 327 |
| repeat/gemm_pb_p0_r1 | 33.62 | 0.083 | 16.4 | 175 |
| repeat/gemm_pb_p0_r2 | 33.33 | 0.078 | 30.8 | 333 |
| repeat/gemm_pb_p0_r3 | 33.33 | 0.056 | 0.1 | 1 |
| repeat/gemm_pb_p0_r4 | 33.41 | 0.056 | 30.9 | 333 |
| long900/gemm_pb_r0 | 33.18 | 0.140 | 15.9 | 173 |
| long900/gemm_pb_r1 | 33.42 | 0.140 | 31.8 | 342 |
| long/gemm_pb_r0 | 33.75 | 0.066 | 8.7 | 93 |
| long/gemm_pb_r1 | 33.54 | 0.113 | 23.5 | 252 |
| long/gemm_pb_r2 | 33.26 | 0.098 | 17.6 | 190 |
| long/gemm_pb_r3 | 33.58 | 0.065 | 4.2 | 45 |
| long/gemm_lp_r0 | 33.75 | 0.106 | 0.8 | 8 |
| long/gemm_lp_r1 | 33.18 | 0.114 | 29.0 | 315 |
| long/gemm_lp_r2 | 33.47 | 0.140 | 24.1 | 259 |
| long/gemm_lp_r3 | 33.26 | 0.138 | 14.6 | 158 |

19 runs: periods 33.18 to 33.75 s (median 33.41); phases' mean resultant length 0.17, Rayleigh p = 0.57.


Figures: `timeline.png` (the whole run), `spectra.png` (idle and loaded spectra), `pair.png` (the two GPUs' wobble).

