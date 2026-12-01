# Sets in rotation, and time per set

One process per kernel; graphs over subsets of one ring, 3 s blocks, 4 rounds (shuffled, mirrored) after 20 s of the full ring. HBM/D: firmware DRAM bytes per dispatch over the set's bytes.

## gemm_pb (100 sets of 160 MiB)

| graph | sets | dispatches per graph | us per dispatch | vs the full ring % | SD over rounds % | HBM/D | W |
|---|---|---|---|---|---|---|---|
| r16 | 0 to 15 | 32 | 187.177 | -0.08 | 0.10 | 1.000 | 1401 |
| r32 | 0 to 31 | 32 | 187.108 | -0.11 | 0.03 | 1.000 | 1401 |
| r8a | 0 to 7 | 24 | 187.316 | -0.00 | 0.12 | 1.000 | 1401 |
| r8b | 8 to 15 | 24 | 187.220 | -0.05 | 0.10 | 1.000 | 1401 |
| r8c | 92 to 99 | 24 | 187.716 | +0.21 | 0.04 | 1.000 | 1401 |
| r8long | 0 to 7 | 104 | 187.274 | -0.02 | 0.07 | 1.000 | 1401 |
| rall | 0 to 99 | 100 | 187.318 | +0.00 | 0.09 | 1.000 | 1401 |

Per set (eager launches, an event after each; median of 298 laps): mean 188.87 us; SD between sets 0.337% (measurement part 0.186%, so about 0.280% real); range -0.91 to +0.69%; sets more than 3 robust SDs from the median: [34].
If the sets were independent, the mean of 100 sets would carry 0.028% of allocation noise, and the mean of 8 sets 0.099%.
The first 8 sets, timed in the full rotation: 189.32 us; in a rotation of only those 8: 189.02 us (-0.16%). Per set, 8-rotation vs full: -0.2, -0.2, -0.1, -0.1, -0.3, -0.2, -0.2, +0.1 %.

## skinny64 (63 sets of 1033 MiB)

| graph | sets | dispatches per graph | us per dispatch | vs the full ring % | SD over rounds % | HBM/D | W |
|---|---|---|---|---|---|---|---|
| r16 | 0 to 15 | 32 | 199.531 | -0.09 | 0.06 | 1.000 | 1322 |
| r32 | 0 to 31 | 32 | 199.510 | -0.10 | 0.05 | 1.000 | 1323 |
| r8a | 0 to 7 | 24 | 199.928 | +0.11 | 0.10 | 1.000 | 1319 |
| r8b | 8 to 15 | 24 | 199.096 | -0.31 | 0.10 | 1.000 | 1325 |
| r8c | 55 to 62 | 24 | 200.375 | +0.33 | 0.05 | 1.000 | 1317 |
| r8long | 0 to 7 | 64 | 199.805 | +0.05 | 0.07 | 1.000 | 1321 |
| rall | 0 to 62 | 63 | 199.709 | +0.00 | 0.02 | 1.000 | 1322 |

Per set (eager launches, an event after each; median of 298 laps): mean 201.63 us; SD between sets 0.583% (measurement part 0.230%, so about 0.536% real); range -1.50 to +0.76%; sets more than 3 robust SDs from the median: none.
If the sets were independent, the mean of 63 sets would carry 0.068% of allocation noise, and the mean of 8 sets 0.189%.
The first 8 sets, timed in the full rotation: 201.48 us; in a rotation of only those 8: 201.76 us (+0.14%). Per set, 8-rotation vs full: +0.5, +0.2, -0.1, +0.2, -0.1, +0.2, +0.1, +0.3 %.

## skinny64_nt (63 sets of 1033 MiB)

| graph | sets | dispatches per graph | us per dispatch | vs the full ring % | SD over rounds % | HBM/D | W |
|---|---|---|---|---|---|---|---|
| r16 | 0 to 15 | 32 | 179.364 | +1.88 | 0.16 | 0.998 | 1379 |
| r32 | 0 to 31 | 32 | 179.982 | +2.23 | 0.07 | 0.999 | 1378 |
| r8a | 0 to 7 | 24 | 179.358 | +1.88 | 0.03 | 0.998 | 1378 |
| r8b | 8 to 15 | 24 | 179.161 | +1.76 | 0.06 | 0.998 | 1379 |
| r8c | 55 to 62 | 24 | 179.618 | +2.02 | 0.07 | 0.998 | 1377 |
| r8long | 0 to 7 | 64 | 179.342 | +1.87 | 0.08 | 0.998 | 1379 |
| rall | 0 to 62 | 63 | 176.056 | +0.00 | 0.08 | 1.000 | 1381 |

Per set (eager launches, an event after each; median of 298 laps): mean 177.99 us; SD between sets 0.762% (measurement part 0.224%, so about 0.728% real); range -1.17 to +1.85%; sets more than 3 robust SDs from the median: none.
If the sets were independent, the mean of 63 sets would carry 0.092% of allocation noise, and the mean of 8 sets 0.257%.
The first 8 sets, timed in the full rotation: 177.60 us; in a rotation of only those 8: 181.26 us (+2.06%). Per set, 8-rotation vs full: +3.2, +0.9, +2.8, +2.0, +2.3, +2.0, +1.1, +2.3 %.

