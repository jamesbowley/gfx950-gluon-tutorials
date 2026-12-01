# Level shifts in long cold runs with chosen rings

Steps: stop_shifts.detect (at least 0.2% and 4 SE, each level at least 60 s) on the stretches of at least 240 s that are more than 40 s from any second over 3% slow (another job starting on the node), from 60 s on. HBM/D: firmware DRAM bytes per dispatch over the set's bytes (0: served from cache).

| run | kernel | GPU | sets | set MiB | us | TB/s | HBM/D | W | HBM C | searched min | steps | per hour | sizes % | SD of 60 s means % | slow seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| read64-nosampler_s0_b05_p0 | read64 | 05 | 9 | 64 | 11.767 | 5.70 | no sampler |  |  | 27 | 7 | 16 | 0.25 to 0.37 | 0.130 | 0 |
| read64-nosampler_s0_b75_p0 | read64 | 75 | 9 | 64 | 11.749 | 5.71 | no sampler |  |  | 27 | 6 | 13 | 0.37 to 0.48 | 0.139 | 0 |
| read64-nosampler_s0_be5_p0 | read64 | e5 | 9 | 64 | 11.761 | 5.71 | no sampler |  |  | 27 | 9 | 20 | 0.25 to 0.52 | 0.156 | 0 |
| read64_s0_b15_p0 | read64 | 15 | 9 | 64 | 11.758 | 5.71 | 1.0005 | 1021 | 62 | 27 | 9 | 20 | 0.24 to 0.42 | 0.138 | 0 |
| read64_s0_b65_p0 | read64 | 65 | 9 | 64 | 11.732 | 5.72 | 1.0001 | 1012 | 62 | 27 | 9 | 20 | 0.32 to 0.87 | 0.266 | 0 |
| read64_s0_bf5_p0 | read64 | f5 | 9 | 64 | 11.760 | 5.71 | 1.0005 | 1010 | 60 | 27 | 6 | 13 | 0.22 to 0.44 | 0.164 | 0 |

