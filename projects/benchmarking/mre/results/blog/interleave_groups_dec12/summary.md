# Exact launch-count interleaving on MI355X

GPU `0000:65:00.0`. One process; 5 shuffled rounds of 3 s blocks. Warm-up: 153 s (settled: True).
One stream, rotating buffers. Both members timed in the same trace; each compared with its **own** solo trace in the same round. Values are mean paired changes in time per dispatch. ± gives a pointwise 95% Student-t half-width in percentage points, not a simultaneous band or run-to-run spread.
The ratio A:B repeats A consecutive power-bound GEMM launches then B consecutive partner launches. Percent GPU time is different from percent launches. This is not a measurement of model throughput.

## Solo times and repeatability

- power-bound GEMM alone: 188.931 µs, 1,401 W, 1,645 MHz (mean across the compute dies), 99.97% of the time at the power limit.
- Identical power-bound GEMM graph and buffers under a second label: -0.14% ±0.85 pp. Paired differences: -0.87% to +0.74%.
- GLM-5 skinny GEMM alone: 7.342 µs, 956 W, 2,389 MHz (mean across the compute dies), 0.12% of the time at the power limit.
- 64 MiB read alone: 11.652 µs, 1,012 W, 2,332 MHz (mean across the compute dies), 0.00% of the time at the power limit.

## Change from each kernel's solo baseline

The last three columns describe the whole schedule, not the individual dispatches. Firmware readings are averaged after the first second of each block, then across rounds.

| Partner | power-bound GEMM:partner launches | power-bound GEMM µs | power-bound GEMM change (%) ± pp | Partner µs | Partner change (%) ± pp | power-bound GEMM share of traced time | Socket W | Mean clock MHz | Time at power limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GLM-5 skinny GEMM | 1:1 | 184.745 | -2.22 ±0.41 | 9.425 | +28.36 ±7.41 | 95.1% | 1,400 | 1,670 | 99.95% |
| GLM-5 skinny GEMM | 2:2 | 185.957 | -1.57 ±0.25 | 8.877 | +20.90 ±5.44 | 95.4% | 1,401 | 1,692 | 100.00% |
| GLM-5 skinny GEMM | 3:3 | 186.225 | -1.43 ±0.56 | 8.751 | +19.18 ±4.92 | 95.5% | 1,400 | 1,667 | 99.96% |
| GLM-5 skinny GEMM | 4:4 | 186.066 | -1.52 ±0.53 | 8.269 | +12.62 ±6.56 | 95.7% | 1,400 | 1,669 | 99.97% |
| 64 MiB read | 1:1 | 185.523 | -1.80 ±0.62 | 12.088 | +3.74 ±1.92 | 93.7% | 1,400 | 1,681 | 99.94% |
| 64 MiB read | 2:2 | 186.828 | -1.11 ±0.25 | 12.219 | +4.86 ±0.40 | 93.7% | 1,400 | 1,699 | 99.95% |
| 64 MiB read | 3:3 | 186.677 | -1.19 ±0.98 | 13.646 | +17.11 ±0.85 | 93.1% | 1,400 | 1,708 | 99.93% |
| 64 MiB read | 4:4 | 186.215 | -1.44 ±0.28 | 13.221 | +13.47 ±0.19 | 93.2% | 1,400 | 1,701 | 99.97% |

## Does grouping itself matter?

Here both kernels have the same number of launches. Direct paired comparisons against 1:1, not against solo, isolate what changes when runs of each kernel get longer.

| Partner | Counts | power-bound GEMM change vs 1:1 (%) ± pp | Partner change vs 1:1 (%) ± pp |
|---|---:|---:|---:|
| GLM-5 skinny GEMM | 2:2 | +0.66 ±0.57 | -5.67 ±6.19 |
| GLM-5 skinny GEMM | 3:3 | +0.80 ±0.41 | -6.96 ±7.44 |
| GLM-5 skinny GEMM | 4:4 | +0.72 ±0.42 | -12.19 ±4.78 |
| 64 MiB read | 2:2 | +0.70 ±0.55 | +1.10 ±1.66 |
| 64 MiB read | 3:3 | +0.62 ±0.84 | +12.91 ±1.92 |
| 64 MiB read | 4:4 | +0.37 ±0.47 | +9.39 ±1.85 |

[Per-round trace counts, means, solo baselines, duty shares and telemetry](rounds.csv). All measured blocks were matched by timestamp and checked dispatch by dispatch for the programmed order.
