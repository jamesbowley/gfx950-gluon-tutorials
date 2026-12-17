# Exact launch-count interleaving on MI355X

GPU `0000:65:00.0`. One process; 5 shuffled rounds of 3 s blocks. Warm-up: 189 s (settled: True).
One stream, rotating buffers. Both members timed in the same trace; each compared with its **own** solo trace in the same round. Values are mean paired changes in time per dispatch. ± gives a pointwise 95% Student-t half-width in percentage points, not a simultaneous band or run-to-run spread.
The ratio A:B repeats A consecutive power-bound GEMM launches then B consecutive partner launches. Percent GPU time is different from percent launches. This is not a measurement of model throughput.

## Solo times and repeatability

- power-bound GEMM alone: 179.327 µs, 1,401 W, 1,733 MHz (mean across the compute dies), 99.98% of the time at the power limit.
- Identical power-bound GEMM graph and buffers under a second label: -0.09% ±0.31 pp. Paired differences: -0.44% to +0.16%.
- GLM-5 skinny GEMM alone: 7.364 µs, 992 W, 2,388 MHz (mean across the compute dies), 0.89% of the time at the power limit.
- 64 MiB read alone: 11.694 µs, 1,012 W, 2,337 MHz (mean across the compute dies), 0.00% of the time at the power limit.

## Change from each kernel's solo baseline

The last three columns describe the whole schedule, not the individual dispatches. Firmware readings are averaged after the first second of each block, then across rounds.

| Partner | power-bound GEMM:partner launches | power-bound GEMM µs | power-bound GEMM change (%) ± pp | Partner µs | Partner change (%) ± pp | power-bound GEMM share of traced time | Socket W | Mean clock MHz | Time at power limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GLM-5 skinny GEMM | 3:1 | 178.897 | -0.24 ±0.48 | 8.491 | +15.30 ±1.08 | 98.4% | 1,401 | 1,742 | 99.97% |
| GLM-5 skinny GEMM | 2:1 | 178.577 | -0.42 ±0.40 | 7.907 | +7.37 ±0.53 | 97.8% | 1,400 | 1,744 | 99.94% |
| GLM-5 skinny GEMM | 1:1 | 177.569 | -0.98 ±0.37 | 8.849 | +20.17 ±1.11 | 95.2% | 1,401 | 1,763 | 99.96% |
| GLM-5 skinny GEMM | 1:2 | 177.319 | -1.12 ±0.29 | 7.555 | +2.59 ±0.51 | 92.0% | 1,400 | 1,775 | 99.85% |
| GLM-5 skinny GEMM | 1:3 | 175.818 | -1.96 ±0.30 | 7.555 | +2.59 ±0.58 | 88.5% | 1,401 | 1,808 | 99.66% |
| GLM-5 skinny GEMM | 1:4 | 174.903 | -2.47 ±0.21 | 7.527 | +2.22 ±0.47 | 85.2% | 1,400 | 1,834 | 98.30% |
| GLM-5 skinny GEMM | 1:8 | 170.516 | -4.91 ±0.42 | 7.622 | +3.51 ±0.43 | 73.6% | 1,397 | 1,947 | 94.01% |
| GLM-5 skinny GEMM | 1:16 | 168.518 | -6.03 ±0.97 | 7.490 | +1.72 ±0.45 | 58.4% | 1,372 | 2,077 | 71.90% |
| GLM-5 skinny GEMM | 1:26 | 169.187 | -5.65 ±0.15 | 7.440 | +1.04 ±0.38 | 46.6% | 1,325 | 2,147 | 46.94% |
| 64 MiB read | 3:1 | 177.885 | -0.80 ±0.32 | 14.491 | +23.92 ±0.20 | 97.3% | 1,401 | 1,751 | 99.99% |
| 64 MiB read | 2:1 | 179.025 | -0.17 ±0.32 | 12.209 | +4.41 ±0.92 | 96.6% | 1,401 | 1,742 | 99.95% |
| 64 MiB read | 1:1 | 177.344 | -1.11 ±0.25 | 11.778 | +0.72 ±0.22 | 93.6% | 1,401 | 1,772 | 100.00% |
| 64 MiB read | 1:2 | 175.573 | -2.09 ±0.43 | 12.940 | +10.66 ±0.21 | 87.0% | 1,401 | 1,823 | 99.36% |
| 64 MiB read | 1:3 | 174.971 | -2.43 ±0.51 | 12.504 | +6.93 ±0.18 | 82.2% | 1,396 | 1,860 | 92.63% |
| 64 MiB read | 1:4 | 173.629 | -3.18 ±0.36 | 12.466 | +6.60 ±0.20 | 77.6% | 1,399 | 1,901 | 95.88% |
| 64 MiB read | 1:8 | 171.473 | -4.38 ±0.28 | 12.066 | +3.18 ±0.22 | 63.9% | 1,373 | 2,007 | 68.44% |
| 64 MiB read | 1:16 | 170.851 | -4.73 ±0.14 | 11.851 | +1.35 ±0.29 | 47.4% | 1,297 | 2,109 | 30.57% |

[Per-round trace counts, means, solo baselines, duty shares and telemetry](rounds.csv). All measured blocks were matched by timestamp and checked dispatch by dispatch for the programmed order.
