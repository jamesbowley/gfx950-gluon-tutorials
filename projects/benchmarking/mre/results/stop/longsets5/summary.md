# Level shifts in long cold runs with chosen rings

Steps: stop_shifts.detect (at least 0.2% and 4 SE, each level at least 60 s) on the stretches of at least 240 s that are more than 40 s from any second over 3% slow (another job starting on the node), from 60 s on. HBM/D: firmware DRAM bytes per dispatch over the set's bytes (0: served from cache).

| run | kernel | GPU | sets | set MiB | us | TB/s | HBM/D | W | HBM C | searched min | steps | per hour | sizes % | SD of 60 s means % | slow seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| read64_s0_b05_p0 | read64 | 05 | 9 | 64 | 11.756 | 5.71 | 1.0007 | 1024 | 60 | 27 | 3 | 7 | 0.27 to 0.40 | 0.144 | 0 |
| read64_s0_b15_p0 | read64 | 15 | 9 | 64 | 11.739 | 5.72 | 1.0002 | 1024 | 64 | 27 | 9 | 20 | 0.23 to 0.75 | 0.254 | 0 |
| read64_s0_b65_p0 | read64 | 65 | 9 | 64 | 11.750 | 5.71 | 1.0006 | 1010 | 62 | 27 | 6 | 13 | 0.34 to 0.57 | 0.193 | 0 |
| read64_s0_b75_p0 | read64 | 75 | 9 | 64 | 11.758 | 5.71 | 1.0004 | 1015 | 62 | 27 | 9 | 20 | 0.27 to 0.46 | 0.145 | 0 |
| read64_s0_be5_p0 | read64 | e5 | 9 | 64 | 11.767 | 5.70 | 1.0005 | 1012 | 61 | 27 | 6 | 13 | 0.24 to 0.35 | 0.156 | 0 |
| read64_s0_bf5_p0 | read64 | f5 | 9 | 64 | 11.757 | 5.71 | 1.0007 | 1010 | 60 | 27 | 3 | 7 | 0.31 to 0.45 | 0.127 | 0 |

