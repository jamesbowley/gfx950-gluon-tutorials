# Exact launch-count interleaving on MI355X

GPU `0000:65:00.0`. One process; 5 shuffled rounds of 3 s blocks. Warm-up: 72 s (settled: True).
One stream, rotating buffers. Both members timed in the same trace; each compared with its **own** solo trace in the same round. Values are mean paired changes in time per dispatch. ± gives a pointwise 95% Student-t half-width in percentage points, not a simultaneous band or run-to-run spread.
The ratio A:B repeats A consecutive power-bound GEMM launches then B consecutive partner launches. Percent GPU time is different from percent launches. This is not a measurement of model throughput.

## Solo times and repeatability

- power-bound GEMM alone: 179.070 µs, 1,401 W, 1,735 MHz (mean across the compute dies), 99.97% of the time at the power limit.
- Identical power-bound GEMM graph and buffers under a second label: +0.00% ±0.31 pp. Paired differences: -0.39% to +0.28%.
- GLM-5 skinny GEMM alone: 7.375 µs, 1,009 W, 2,389 MHz (mean across the compute dies), 1.60% of the time at the power limit.
- 64 MiB read alone: 11.752 µs, 1,009 W, 2,338 MHz (mean across the compute dies), 0.00% of the time at the power limit.

## Change from each kernel's solo baseline

The last three columns describe the whole schedule, not the individual dispatches. Firmware readings are averaged after the first second of each block, then across rounds.

| Partner | power-bound GEMM:partner launches | power-bound GEMM µs | power-bound GEMM change (%) ± pp | Partner µs | Partner change (%) ± pp | power-bound GEMM share of traced time | Socket W | Mean clock MHz | Time at power limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GLM-5 skinny GEMM | 1:1 | 177.578 | -0.83 ±0.16 | 8.937 | +21.19 ±1.13 | 95.1% | 1,401 | 1,765 | 99.97% |
| GLM-5 skinny GEMM | 2:2 | 177.256 | -1.01 ±0.33 | 9.070 | +22.99 ±0.71 | 95.1% | 1,400 | 1,765 | 99.94% |
| GLM-5 skinny GEMM | 3:3 | 177.997 | -0.60 ±0.54 | 8.223 | +11.51 ±0.55 | 95.6% | 1,400 | 1,764 | 99.88% |
| GLM-5 skinny GEMM | 4:4 | 177.454 | -0.90 ±0.31 | 7.693 | +4.31 ±0.22 | 95.8% | 1,401 | 1,765 | 99.75% |
| 64 MiB read | 1:1 | 177.295 | -0.99 ±0.12 | 11.852 | +0.85 ±0.45 | 93.6% | 1,401 | 1,773 | 100.00% |
| 64 MiB read | 2:2 | 177.276 | -1.00 ±0.09 | 11.839 | +0.74 ±0.53 | 93.6% | 1,401 | 1,772 | 99.88% |
| 64 MiB read | 3:3 | 177.698 | -0.77 ±0.21 | 13.432 | +14.29 ±0.61 | 92.9% | 1,400 | 1,777 | 98.83% |
| 64 MiB read | 4:4 | 177.201 | -1.04 ±0.21 | 13.199 | +12.31 ±0.52 | 92.9% | 1,400 | 1,775 | 99.49% |

## Does grouping itself matter?

Here both kernels have the same number of launches. Direct paired comparisons against 1:1, not against solo, isolate what changes when runs of each kernel get longer.

| Partner | Counts | power-bound GEMM change vs 1:1 (%) ± pp | Partner change vs 1:1 (%) ± pp |
|---|---:|---:|---:|
| GLM-5 skinny GEMM | 2:2 | -0.18 ±0.40 | +1.49 ±1.22 |
| GLM-5 skinny GEMM | 3:3 | +0.24 ±0.52 | -7.98 ±1.14 |
| GLM-5 skinny GEMM | 4:4 | -0.07 ±0.37 | -13.92 ±0.78 |
| 64 MiB read | 2:2 | -0.01 ±0.12 | -0.11 ±0.20 |
| 64 MiB read | 3:3 | +0.23 ±0.15 | +13.33 ±0.28 |
| 64 MiB read | 4:4 | -0.05 ±0.23 | +11.36 ±0.24 |

[Per-round trace counts, means, solo baselines, duty shares and telemetry](rounds.csv). All measured blocks were matched by timestamp and checked dispatch by dispatch for the programmed order.
