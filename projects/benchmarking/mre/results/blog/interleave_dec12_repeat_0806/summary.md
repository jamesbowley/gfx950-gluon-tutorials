# Exact launch-count interleaving on MI355X

GPU `0000:65:00.0`. One process; 5 shuffled rounds of 3 s blocks. Warm-up: 162 s (settled: True).
One stream, rotating buffers. Both members timed in the same trace; each compared with its **own** solo trace in the same round. Values are mean paired changes in time per dispatch. ± gives a pointwise 95% Student-t half-width in percentage points, not a simultaneous band or run-to-run spread.
The ratio A:B repeats A consecutive power-bound GEMM launches then B consecutive partner launches. Percent GPU time is different from percent launches. This is not a measurement of model throughput.

## Solo times and repeatability

- power-bound GEMM alone: 188.563 µs, 1,401 W, 1,654 MHz (mean across the compute dies), 99.97% of the time at the power limit.
- Identical power-bound GEMM graph and buffers under a second label: +0.31% ±0.62 pp. Paired differences: -0.08% to +1.17%.
- GLM-5 skinny GEMM alone: 7.314 µs, 959 W, 2,389 MHz (mean across the compute dies), 0.02% of the time at the power limit.
- 64 MiB read alone: 11.660 µs, 1,017 W, 2,331 MHz (mean across the compute dies), 0.00% of the time at the power limit.

## Change from each kernel's solo baseline

The last three columns describe the whole schedule, not the individual dispatches. Firmware readings are averaged after the first second of each block, then across rounds.

| Partner | power-bound GEMM:partner launches | power-bound GEMM µs | power-bound GEMM change (%) ± pp | Partner µs | Partner change (%) ± pp | power-bound GEMM share of traced time | Socket W | Mean clock MHz | Time at power limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GLM-5 skinny GEMM | 3:1 | 187.751 | -0.43 ±0.59 | 8.796 | +20.27 ±5.15 | 98.4% | 1,401 | 1,665 | 100.00% |
| GLM-5 skinny GEMM | 2:1 | 187.470 | -0.58 ±0.47 | 8.507 | +16.30 ±5.49 | 97.7% | 1,401 | 1,665 | 100.00% |
| GLM-5 skinny GEMM | 1:1 | 185.429 | -1.66 ±0.50 | 9.258 | +26.56 ±7.38 | 95.2% | 1,400 | 1,678 | 99.93% |
| GLM-5 skinny GEMM | 1:2 | 185.713 | -1.51 ±0.45 | 7.631 | +4.33 ±0.34 | 92.3% | 1,401 | 1,711 | 100.00% |
| GLM-5 skinny GEMM | 1:3 | 182.972 | -2.96 ±0.49 | 7.792 | +6.52 ±5.27 | 88.6% | 1,401 | 1,736 | 99.99% |
| GLM-5 skinny GEMM | 1:4 | 181.916 | -3.53 ±0.71 | 7.755 | +6.04 ±5.81 | 85.3% | 1,401 | 1,760 | 99.94% |
| GLM-5 skinny GEMM | 1:8 | 180.783 | -4.13 ±0.20 | 7.651 | +4.60 ±0.34 | 74.6% | 1,398 | 1,859 | 94.62% |
| GLM-5 skinny GEMM | 1:16 | 180.635 | -4.20 ±0.63 | 7.516 | +2.76 ±0.37 | 60.0% | 1,352 | 1,986 | 62.90% |
| GLM-5 skinny GEMM | 1:26 | 180.582 | -4.23 ±0.43 | 7.446 | +1.80 ±0.33 | 48.2% | 1,308 | 2,074 | 40.04% |
| 64 MiB read | 3:1 | 187.201 | -0.72 ±0.50 | 14.330 | +22.90 ±2.28 | 97.5% | 1,401 | 1,669 | 100.00% |
| 64 MiB read | 2:1 | 187.691 | -0.46 ±0.37 | 12.231 | +4.90 ±0.87 | 96.8% | 1,400 | 1,676 | 99.97% |
| 64 MiB read | 1:1 | 185.818 | -1.45 ±0.64 | 11.917 | +2.20 ±0.24 | 93.8% | 1,401 | 1,707 | 100.00% |
| 64 MiB read | 1:2 | 184.289 | -2.27 ±0.47 | 12.747 | +9.32 ±0.46 | 87.7% | 1,400 | 1,751 | 99.86% |
| 64 MiB read | 1:3 | 183.819 | -2.52 ±0.42 | 12.425 | +6.56 ±0.12 | 83.0% | 1,400 | 1,773 | 99.80% |
| 64 MiB read | 1:4 | 182.313 | -3.31 ±0.38 | 12.293 | +5.43 ±0.10 | 78.7% | 1,400 | 1,812 | 99.52% |
| 64 MiB read | 1:8 | 181.311 | -3.84 ±0.54 | 11.996 | +2.88 ±0.15 | 65.3% | 1,385 | 1,935 | 81.77% |
| 64 MiB read | 1:16 | 182.259 | -3.34 ±0.47 | 11.856 | +1.68 ±0.10 | 49.0% | 1,315 | 2,066 | 35.78% |

[Per-round trace counts, means, solo baselines, duty shares and telemetry](rounds.csv). All measured blocks were matched by timestamp and checked dispatch by dispatch for the programmed order.
