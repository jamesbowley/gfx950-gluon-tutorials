# Exact launch-count interleaving on MI355X

GPU `0000:65:00.0`. One process; 5 shuffled rounds of 3 s blocks. Warm-up: 126 s (settled: True).
One stream, rotating buffers. Both members timed in the same trace; each compared with its **own** solo trace in the same round. Values are mean paired changes in time per dispatch. ± gives a pointwise 95% Student-t half-width in percentage points, not a simultaneous band or run-to-run spread.
The ratio A:B repeats A consecutive power-bound GEMM launches then B consecutive partner launches. Percent GPU time is different from percent launches. This is not a measurement of model throughput.

## Solo times and repeatability

- power-bound GEMM alone: 179.167 µs, 1,401 W, 1,736 MHz (mean across the compute dies), 99.93% of the time at the power limit.
- Identical power-bound GEMM graph and buffers under a second label: -0.03% ±0.23 pp. Paired differences: -0.21% to +0.20%.
- GLM-5 skinny GEMM alone: 7.381 µs, 997 W, 2,388 MHz (mean across the compute dies), 0.89% of the time at the power limit.
- 64 MiB read alone: 11.808 µs, 1,005 W, 2,336 MHz (mean across the compute dies), 0.00% of the time at the power limit.

## Change from each kernel's solo baseline

The last three columns describe the whole schedule, not the individual dispatches. Firmware readings are averaged after the first second of each block, then across rounds.

| Partner | power-bound GEMM:partner launches | power-bound GEMM µs | power-bound GEMM change (%) ± pp | Partner µs | Partner change (%) ± pp | power-bound GEMM share of traced time | Socket W | Mean clock MHz | Time at power limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GLM-5 skinny GEMM | 3:1 | 178.770 | -0.22 ±0.28 | 8.598 | +16.49 ±1.32 | 98.4% | 1,401 | 1,744 | 99.99% |
| GLM-5 skinny GEMM | 2:1 | 178.773 | -0.22 ±0.28 | 7.974 | +8.04 ±0.50 | 97.8% | 1,400 | 1,746 | 99.95% |
| GLM-5 skinny GEMM | 1:1 | 177.488 | -0.94 ±0.30 | 8.786 | +19.04 ±1.40 | 95.2% | 1,401 | 1,766 | 99.97% |
| GLM-5 skinny GEMM | 1:2 | 177.291 | -1.05 ±0.15 | 7.591 | +2.85 ±0.42 | 92.0% | 1,401 | 1,777 | 99.95% |
| GLM-5 skinny GEMM | 1:3 | 175.708 | -1.93 ±0.21 | 7.579 | +2.69 ±0.61 | 88.5% | 1,400 | 1,810 | 99.64% |
| GLM-5 skinny GEMM | 1:4 | 174.831 | -2.42 ±0.25 | 7.550 | +2.29 ±0.58 | 85.2% | 1,400 | 1,835 | 97.87% |
| GLM-5 skinny GEMM | 1:8 | 170.230 | -4.99 ±0.20 | 7.649 | +3.64 ±0.45 | 73.5% | 1,397 | 1,950 | 93.74% |
| GLM-5 skinny GEMM | 1:16 | 168.504 | -5.95 ±0.56 | 7.515 | +1.82 ±0.52 | 58.3% | 1,370 | 2,080 | 70.32% |
| GLM-5 skinny GEMM | 1:26 | 168.970 | -5.69 ±0.32 | 7.466 | +1.16 ±0.50 | 46.5% | 1,325 | 2,151 | 46.73% |
| 64 MiB read | 3:1 | 178.012 | -0.64 ±0.16 | 14.562 | +23.33 ±0.57 | 97.3% | 1,401 | 1,753 | 99.99% |
| 64 MiB read | 2:1 | 178.854 | -0.17 ±0.20 | 12.328 | +4.40 ±0.42 | 96.6% | 1,400 | 1,745 | 99.85% |
| 64 MiB read | 1:1 | 177.328 | -1.03 ±0.17 | 11.858 | +0.43 ±0.57 | 93.6% | 1,401 | 1,774 | 100.00% |
| 64 MiB read | 1:2 | 175.930 | -1.81 ±0.45 | 13.053 | +10.54 ±1.12 | 87.0% | 1,400 | 1,824 | 99.17% |
| 64 MiB read | 1:3 | 174.957 | -2.35 ±0.36 | 12.548 | +6.27 ±0.59 | 82.2% | 1,395 | 1,861 | 92.45% |
| 64 MiB read | 1:4 | 173.587 | -3.11 ±0.12 | 12.496 | +5.83 ±0.42 | 77.6% | 1,399 | 1,904 | 95.49% |
| 64 MiB read | 1:8 | 171.336 | -4.37 ±0.21 | 12.088 | +2.37 ±0.47 | 63.9% | 1,375 | 2,009 | 69.63% |
| 64 MiB read | 1:16 | 170.796 | -4.67 ±0.15 | 11.906 | +0.83 ±0.45 | 47.2% | 1,297 | 2,109 | 32.05% |

[Per-round trace counts, means, solo baselines, duty shares and telemetry](rounds.csv). All measured blocks were matched by timestamp and checked dispatch by dispatch for the programmed order.
