# Level shifts in long cold runs with chosen rings

Steps: stop_shifts.detect (at least 0.2% and 4 SE, each level at least 60 s) on the stretches of at least 240 s that are more than 40 s from any second over 3% slow (another job starting on the node), from 60 s on. HBM/D: firmware DRAM bytes per dispatch over the set's bytes (0: served from cache).

| run | kernel | GPU | sets | set MiB | us | TB/s | HBM/D | W | HBM C | searched min | steps | per hour | sizes % | SD of 60 s means % | slow seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| read16_s0_b65_p0 | read16 | 65 | 33 | 16 | 4.482 | 3.74 | 1.0017 | 806 | 49 | 19 | 0 | 0 | - | 0.011 | 21 |
| read256_s0_b05_p0 | read256 | 05 | 8 | 256 | 43.972 | 6.10 | 0.9991 | 1077 | 59 | 19 | 4 | 12 | 0.20 to 0.34 | 0.119 | 16 |
| read64_s1_bf5_p0 | read64 | f5 | 1 | 64 | 10.543 | 6.37 | 0.0015 | 724 | 32 | 19 | 0 | 0 | - | 0.001 | 18 |
| skinny64_s0_be5_p0 | skinny64 | e5 | 8 | 1033 | 199.344 | 5.43 | 0.9996 | 1317 | 63 | 19 | 2 | 6 | 0.24 to 0.28 | 0.077 | 16 |

- read16_s0_b65_p0: 21 slow seconds at 1113 to 1378 s, left out with 40 s either side.
- read256_s0_b05_p0: 16 slow seconds at 1103 to 1366 s, left out with 40 s either side.
- read64_s1_bf5_p0: 18 slow seconds at 1113 to 1376 s, left out with 40 s either side.
- skinny64_s0_be5_p0: 16 slow seconds at 1112 to 1375 s, left out with 40 s either side.
