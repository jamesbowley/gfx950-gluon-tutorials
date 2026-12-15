# GLM-5 skinny GEMM and 64 MiB read on MI355X: no power-bound GEMM

GPU `0000:65:00.0`. One process; 5 shuffled rounds of 3 s blocks. Warm-up: 48 s (settled: True).
One stream, rotating buffers. Both members timed in the same trace; each compared with its **own** solo trace in the same round. Values are mean paired changes in time per dispatch. ± gives a pointwise 95% Student-t half-width in percentage points, not a simultaneous band or run-to-run spread.
The ratio A:B repeats A consecutive GLM-5 skinny GEMM launches then B consecutive partner launches. Percent GPU time is different from percent launches. This is not a measurement of model throughput.

## Solo times and repeatability

- GLM-5 skinny GEMM alone: 7.367 µs, 961 W, 2,387 MHz (mean across the compute dies), 0.08% of the time at the power limit.
- Identical GLM-5 skinny GEMM graph and buffers under a second label: +0.09% ±0.26 pp. Paired differences: -0.17% to +0.31%.
- 64 MiB read alone: 11.730 µs, 1,010 W, 2,347 MHz (mean across the compute dies), 0.00% of the time at the power limit.
- Identical 64 MiB read graph and buffers under a second label: +0.08% ±0.21 pp. Paired differences: -0.08% to +0.36%.

## Change from each kernel's solo baseline

The last three columns describe the whole schedule, not the individual dispatches. Firmware readings are averaged after the first second of each block, then across rounds.

| Partner | GLM-5 skinny GEMM:partner launches | GLM-5 skinny GEMM µs | GLM-5 skinny GEMM change (%) ± pp | Partner µs | Partner change (%) ± pp | GLM-5 skinny GEMM share of traced time | Socket W | Mean clock MHz | Time at power limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 MiB read | 1:1 | 7.437 | +0.95 ±0.17 | 11.729 | -0.01 ±0.27 | 38.7% | 933 | 2,344 | 1.27% |
| 64 MiB read | 2:1 | 7.430 | +0.86 ±0.29 | 11.728 | -0.02 ±0.23 | 55.8% | 977 | 2,342 | 0.60% |
| 64 MiB read | 1:2 | 7.443 | +1.03 ±0.08 | 11.714 | -0.13 ±0.19 | 24.1% | 983 | 2,348 | 0.00% |
| 64 MiB read | 4:4 | 7.435 | +0.92 ±0.17 | 11.705 | -0.21 ±0.29 | 38.8% | 1,014 | 2,340 | 0.48% |

[Per-round trace counts, means, solo baselines, duty shares and telemetry](rounds.csv). All measured blocks were matched by timestamp and checked dispatch by dispatch for the programmed order.
