# Exact launch-count interleaving on MI355X

GPU `0000:65:00.0`. One process; 5 shuffled rounds of 3 s blocks. Warm-up: 162 s (settled: True).
One stream, rotating buffers. Both members timed in the same trace; each compared with its **own** solo trace in the same round. Values are mean paired changes in time per dispatch. ± gives a pointwise 95% Student-t half-width in percentage points, not a simultaneous band or run-to-run spread.
The ratio A:B repeats A consecutive power-bound GEMM launches then B consecutive partner launches. Percent GPU time is different from percent launches. This is not a measurement of model throughput.

## Solo times and repeatability

- power-bound GEMM alone: 189.125 µs, 1,401 W, 1,654 MHz (mean across the compute dies), 100.00% of the time at the power limit.
- Identical power-bound GEMM graph and buffers under a second label: -0.26% ±0.51 pp. Paired differences: -0.75% to +0.09%.
- GLM-5 skinny GEMM alone: 7.363 µs, 962 W, 2,389 MHz (mean across the compute dies), 0.12% of the time at the power limit.
- 64 MiB read alone: 11.714 µs, 1,009 W, 2,334 MHz (mean across the compute dies), 0.00% of the time at the power limit.

## Change from each kernel's solo baseline

The last three columns describe the whole schedule, not the individual dispatches. Firmware readings are averaged after the first second of each block, then across rounds.

| Partner | power-bound GEMM:partner launches | power-bound GEMM µs | power-bound GEMM change (%) ± pp | Partner µs | Partner change (%) ± pp | power-bound GEMM share of traced time | Socket W | Mean clock MHz | Time at power limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GLM-5 skinny GEMM | 3:1 | 187.704 | -0.75 ±0.81 | 8.678 | +17.85 ±4.08 | 98.5% | 1,401 | 1,669 | 100.00% |
| GLM-5 skinny GEMM | 2:1 | 187.029 | -1.11 ±0.64 | 8.311 | +12.87 ±4.42 | 97.8% | 1,401 | 1,672 | 100.00% |
| GLM-5 skinny GEMM | 1:1 | 185.430 | -1.95 ±0.68 | 9.136 | +24.07 ±8.13 | 95.2% | 1,401 | 1,686 | 100.00% |
| GLM-5 skinny GEMM | 1:2 | 185.768 | -1.77 ±0.69 | 7.655 | +3.96 ±0.08 | 92.3% | 1,401 | 1,711 | 100.00% |
| GLM-5 skinny GEMM | 1:3 | 182.484 | -3.51 ±0.82 | 7.952 | +8.00 ±6.58 | 88.4% | 1,401 | 1,725 | 100.00% |
| GLM-5 skinny GEMM | 1:4 | 181.572 | -3.99 ±0.72 | 7.762 | +5.41 ±5.18 | 85.3% | 1,401 | 1,762 | 99.98% |
| GLM-5 skinny GEMM | 1:8 | 181.104 | -4.24 ±0.62 | 7.671 | +4.18 ±0.42 | 74.6% | 1,397 | 1,862 | 94.11% |
| GLM-5 skinny GEMM | 1:16 | 180.723 | -4.44 ±0.65 | 7.550 | +2.54 ±0.14 | 59.9% | 1,347 | 1,989 | 60.84% |
| GLM-5 skinny GEMM | 1:26 | 180.542 | -4.53 ±1.06 | 7.476 | +1.52 ±0.29 | 48.1% | 1,305 | 2,076 | 39.05% |
| 64 MiB read | 3:1 | 187.109 | -1.06 ±0.71 | 14.721 | +25.67 ±1.54 | 97.4% | 1,401 | 1,670 | 100.00% |
| 64 MiB read | 2:1 | 187.405 | -0.91 ±0.71 | 12.208 | +4.22 ±2.18 | 96.8% | 1,401 | 1,673 | 100.00% |
| 64 MiB read | 1:1 | 185.503 | -1.91 ±0.66 | 12.003 | +2.47 ±1.26 | 93.8% | 1,401 | 1,695 | 100.00% |
| 64 MiB read | 1:2 | 184.143 | -2.63 ±0.75 | 12.887 | +10.02 ±0.40 | 87.6% | 1,401 | 1,755 | 99.80% |
| 64 MiB read | 1:3 | 183.468 | -2.99 ±0.54 | 12.543 | +7.08 ±0.20 | 82.9% | 1,401 | 1,778 | 99.86% |
| 64 MiB read | 1:4 | 182.136 | -3.69 ±0.72 | 12.600 | +7.56 ±0.44 | 78.2% | 1,400 | 1,821 | 99.23% |
| 64 MiB read | 1:8 | 181.481 | -4.04 ±0.83 | 12.193 | +4.09 ±0.27 | 65.0% | 1,380 | 1,950 | 75.44% |
| 64 MiB read | 1:16 | 182.374 | -3.57 ±0.77 | 11.953 | +2.04 ±0.16 | 48.8% | 1,311 | 2,070 | 34.64% |

[Per-round trace counts, means, solo baselines, duty shares and telemetry](rounds.csv). All measured blocks were matched by timestamp and checked dispatch by dispatch for the programmed order.
