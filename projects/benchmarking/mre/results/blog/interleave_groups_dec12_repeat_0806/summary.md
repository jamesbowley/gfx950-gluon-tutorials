# Exact launch-count interleaving on MI355X

GPU `0000:65:00.0`. One process; 5 shuffled rounds of 3 s blocks. Warm-up: 102 s (settled: True).
One stream, rotating buffers. Both members timed in the same trace; each compared with its **own** solo trace in the same round. Values are mean paired changes in time per dispatch. ± gives a pointwise 95% Student-t half-width in percentage points, not a simultaneous band or run-to-run spread.
The ratio A:B repeats A consecutive power-bound GEMM launches then B consecutive partner launches. Percent GPU time is different from percent launches. This is not a measurement of model throughput.

## Solo times and repeatability

- power-bound GEMM alone: 188.981 µs, 1,401 W, 1,650 MHz (mean across the compute dies), 100.00% of the time at the power limit.
- Identical power-bound GEMM graph and buffers under a second label: +0.09% ±0.68 pp. Paired differences: -0.43% to +0.93%.
- GLM-5 skinny GEMM alone: 7.316 µs, 960 W, 2,387 MHz (mean across the compute dies), 0.12% of the time at the power limit.
- 64 MiB read alone: 11.626 µs, 1,013 W, 2,335 MHz (mean across the compute dies), 0.00% of the time at the power limit.

## Change from each kernel's solo baseline

The last three columns describe the whole schedule, not the individual dispatches. Firmware readings are averaged after the first second of each block, then across rounds.

| Partner | power-bound GEMM:partner launches | power-bound GEMM µs | power-bound GEMM change (%) ± pp | Partner µs | Partner change (%) ± pp | power-bound GEMM share of traced time | Socket W | Mean clock MHz | Time at power limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GLM-5 skinny GEMM | 1:1 | 186.015 | -1.57 ±0.55 | 8.721 | +19.19 ±6.49 | 95.5% | 1,401 | 1,683 | 100.00% |
| GLM-5 skinny GEMM | 2:2 | 185.161 | -2.02 ±0.57 | 9.182 | +25.50 ±7.80 | 95.2% | 1,401 | 1,678 | 100.00% |
| GLM-5 skinny GEMM | 3:3 | 185.714 | -1.73 ±0.68 | 8.870 | +21.23 ±0.75 | 95.4% | 1,401 | 1,659 | 100.00% |
| GLM-5 skinny GEMM | 4:4 | 185.804 | -1.68 ±0.61 | 8.511 | +16.33 ±0.40 | 95.5% | 1,401 | 1,657 | 100.00% |
| 64 MiB read | 1:1 | 185.275 | -1.96 ±0.63 | 12.056 | +3.70 ±1.75 | 93.8% | 1,401 | 1,681 | 100.00% |
| 64 MiB read | 2:2 | 187.061 | -1.01 ±0.32 | 12.241 | +5.29 ±0.28 | 93.7% | 1,401 | 1,698 | 99.97% |
| 64 MiB read | 3:3 | 186.305 | -1.41 ±0.56 | 13.641 | +17.34 ±0.23 | 93.1% | 1,401 | 1,707 | 100.00% |
| 64 MiB read | 4:4 | 186.397 | -1.37 ±0.55 | 13.237 | +13.86 ±0.32 | 93.2% | 1,401 | 1,702 | 100.00% |

## Does grouping itself matter?

Here both kernels have the same number of launches. Direct paired comparisons against 1:1, not against solo, isolate what changes when runs of each kernel get longer.

| Partner | Counts | power-bound GEMM change vs 1:1 (%) ± pp | Partner change vs 1:1 (%) ± pp |
|---|---:|---:|---:|
| GLM-5 skinny GEMM | 2:2 | -0.46 ±0.45 | +5.47 ±9.20 |
| GLM-5 skinny GEMM | 3:3 | -0.16 ±0.51 | +1.87 ±5.72 |
| GLM-5 skinny GEMM | 4:4 | -0.11 ±0.58 | -2.25 ±5.34 |
| 64 MiB read | 2:2 | +0.97 ±0.45 | +1.55 ±1.52 |
| 64 MiB read | 3:3 | +0.56 ±0.41 | +13.17 ±1.93 |
| 64 MiB read | 4:4 | +0.61 ±0.41 | +9.81 ±1.81 |

[Per-round trace counts, means, solo baselines, duty shares and telemetry](rounds.csv). All measured blocks were matched by timestamp and checked dispatch by dispatch for the programmed order.
