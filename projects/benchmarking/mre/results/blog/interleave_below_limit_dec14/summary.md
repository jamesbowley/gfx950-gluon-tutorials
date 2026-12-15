# GLM-5 skinny GEMM and 64 MiB read on MI355X: no power-bound GEMM

GPU `0000:65:00.0`. One process; 5 shuffled rounds of 3 s blocks. Warm-up: 48 s (settled: True).
One stream, rotating buffers. Both members timed in the same trace; each compared with its **own** solo trace in the same round. Values are mean paired changes in time per dispatch. ± gives a pointwise 95% Student-t half-width in percentage points, not a simultaneous band or run-to-run spread.
The ratio A:B repeats A consecutive GLM-5 skinny GEMM launches then B consecutive partner launches. Percent GPU time is different from percent launches. This is not a measurement of model throughput.

## Solo times and repeatability

- GLM-5 skinny GEMM alone: 7.351 µs, 1,017 W, 2,390 MHz (mean across the compute dies), 1.40% of the time at the power limit.
- Identical GLM-5 skinny GEMM graph and buffers under a second label: -0.13% ±0.36 pp. Paired differences: -0.56% to +0.13%.
- 64 MiB read alone: 11.671 µs, 1,013 W, 2,354 MHz (mean across the compute dies), 0.00% of the time at the power limit.
- Identical 64 MiB read graph and buffers under a second label: -0.03% ±0.10 pp. Paired differences: -0.12% to +0.09%.

## Change from each kernel's solo baseline

The last three columns describe the whole schedule, not the individual dispatches. Firmware readings are averaged after the first second of each block, then across rounds.

| Partner | GLM-5 skinny GEMM:partner launches | GLM-5 skinny GEMM µs | GLM-5 skinny GEMM change (%) ± pp | Partner µs | Partner change (%) ± pp | GLM-5 skinny GEMM share of traced time | Socket W | Mean clock MHz | Time at power limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 MiB read | 1:1 | 7.427 | +1.03 ±0.23 | 11.703 | +0.28 ±0.20 | 38.8% | 921 | 2,348 | 1.34% |
| 64 MiB read | 2:1 | 7.416 | +0.88 ±0.16 | 11.679 | +0.07 ±0.08 | 55.8% | 979 | 2,345 | 0.68% |
| 64 MiB read | 1:2 | 7.431 | +1.08 ±0.28 | 11.663 | -0.06 ±0.09 | 24.1% | 983 | 2,352 | 0.00% |
| 64 MiB read | 4:4 | 7.422 | +0.97 ±0.38 | 11.658 | -0.11 ±0.09 | 38.8% | 1,018 | 2,345 | 2.23% |

[Per-round trace counts, means, solo baselines, duty shares and telemetry](rounds.csv). All measured blocks were matched by timestamp and checked dispatch by dispatch for the programmed order.
