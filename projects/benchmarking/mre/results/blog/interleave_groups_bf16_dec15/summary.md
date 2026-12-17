# Exact launch-count interleaving on MI355X

GPU `0000:65:00.0`. One process; 5 shuffled rounds of 3 s blocks. Warm-up: 72 s (settled: True).
One stream, rotating buffers. Both members timed in the same trace; each compared with its **own** solo trace in the same round. Values are mean paired changes in time per dispatch. ± gives a pointwise 95% Student-t half-width in percentage points, not a simultaneous band or run-to-run spread.
The ratio A:B repeats A consecutive power-bound GEMM launches then B consecutive partner launches. Percent GPU time is different from percent launches. This is not a measurement of model throughput.

## Solo times and repeatability

- power-bound GEMM alone: 179.274 µs, 1,401 W, 1,735 MHz (mean across the compute dies), 99.92% of the time at the power limit.
- Identical power-bound GEMM graph and buffers under a second label: -0.12% ±0.17 pp. Paired differences: -0.24% to +0.10%.
- GLM-5 skinny GEMM alone: 7.375 µs, 1,017 W, 2,389 MHz (mean across the compute dies), 1.54% of the time at the power limit.
- 64 MiB read alone: 11.763 µs, 1,010 W, 2,344 MHz (mean across the compute dies), 0.00% of the time at the power limit.

## Change from each kernel's solo baseline

The last three columns describe the whole schedule, not the individual dispatches. Firmware readings are averaged after the first second of each block, then across rounds.

| Partner | power-bound GEMM:partner launches | power-bound GEMM µs | power-bound GEMM change (%) ± pp | Partner µs | Partner change (%) ± pp | power-bound GEMM share of traced time | Socket W | Mean clock MHz | Time at power limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GLM-5 skinny GEMM | 1:1 | 177.918 | -0.76 ±0.23 | 8.598 | +16.58 ±0.93 | 95.3% | 1,401 | 1,764 | 99.98% |
| GLM-5 skinny GEMM | 2:2 | 177.124 | -1.20 ±0.18 | 8.936 | +21.16 ±0.70 | 95.1% | 1,401 | 1,766 | 99.96% |
| GLM-5 skinny GEMM | 3:3 | 177.400 | -1.05 ±0.20 | 8.194 | +11.11 ±0.21 | 95.6% | 1,401 | 1,766 | 99.91% |
| GLM-5 skinny GEMM | 4:4 | 177.402 | -1.04 ±0.38 | 7.698 | +4.38 ±0.38 | 95.8% | 1,401 | 1,764 | 99.78% |
| 64 MiB read | 1:1 | 177.376 | -1.06 ±0.20 | 11.833 | +0.59 ±0.25 | 93.6% | 1,401 | 1,774 | 100.00% |
| 64 MiB read | 2:2 | 177.329 | -1.08 ±0.19 | 12.090 | +2.78 ±0.49 | 93.5% | 1,401 | 1,773 | 99.91% |
| 64 MiB read | 3:3 | 177.421 | -1.03 ±0.16 | 13.643 | +15.98 ±0.40 | 92.8% | 1,400 | 1,780 | 98.65% |
| 64 MiB read | 4:4 | 177.413 | -1.04 ±0.24 | 13.216 | +12.35 ±0.21 | 92.9% | 1,400 | 1,777 | 99.41% |

## Does grouping itself matter?

Here both kernels have the same number of launches. Direct paired comparisons against 1:1, not against solo, isolate what changes when runs of each kernel get longer.

| Partner | Counts | power-bound GEMM change vs 1:1 (%) ± pp | Partner change vs 1:1 (%) ± pp |
|---|---:|---:|---:|
| GLM-5 skinny GEMM | 2:2 | -0.45 ±0.34 | +3.93 ±1.25 |
| GLM-5 skinny GEMM | 3:3 | -0.29 ±0.37 | -4.69 ±0.81 |
| GLM-5 skinny GEMM | 4:4 | -0.29 ±0.56 | -10.47 ±0.99 |
| 64 MiB read | 2:2 | -0.03 ±0.29 | +2.18 ±0.35 |
| 64 MiB read | 3:3 | +0.03 ±0.35 | +15.30 ±0.22 |
| 64 MiB read | 4:4 | +0.02 ±0.32 | +11.69 ±0.20 |

[Per-round trace counts, means, solo baselines, duty shares and telemetry](rounds.csv). All measured blocks were matched by timestamp and checked dispatch by dispatch for the programmed order.
