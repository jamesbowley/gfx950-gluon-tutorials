# Level shifts in long cold runs with chosen rings

Steps: stop_shifts.detect (at least 0.2% and 4 SE, each level at least 60 s) on the stretches of at least 240 s that are more than 40 s from any second over 3% slow (another job starting on the node), from 60 s on. HBM/D: firmware DRAM bytes per dispatch over the set's bytes (0: served from cache).

| run | kernel | GPU | sets | set MiB | us | TB/s | HBM/D | W | HBM C | searched min | steps | per hour | sizes % | SD of 60 s means % | slow seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| read64_s0_b65_p0 | read64 | 65 | 9 | 64 | 11.751 | 5.71 | 1.0006 | 1009 | 60 | 27 | 9 | 20 | 0.24 to 0.50 | 0.179 | 0 |
| read64_s100_b05_p0 | read64 | 05 | 100 | 64 | 11.761 | 5.71 | 1.0005 | 1024 | 58 | 27 | 7 | 16 | 0.23 to 0.49 | 0.191 | 0 |
| skinny64_nt_s0_be5_p0 | skinny64_nt | e5 | 8 | 1033 | 179.917 | 6.02 | 0.9986 | 1373 | 65 | 27 | 3 | 7 | 0.27 to 0.40 | 0.176 | 0 |
| skinny64_nt_s63_bf5_p0 | skinny64_nt | f5 | 63 | 1033 | 175.786 | 6.16 | 0.9998 | 1371 | 71 | 27 | 2 | 4 | 0.27 to 0.37 | 0.158 | 0 |

