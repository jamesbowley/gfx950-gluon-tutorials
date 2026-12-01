# Level shifts in long cold runs with chosen rings

Steps: stop_shifts.detect (at least 0.2% and 4 SE, each level at least 60 s) on the stretches of at least 240 s that are more than 40 s from any second over 3% slow (another job starting on the node), from 60 s on. HBM/D: firmware DRAM bytes per dispatch over the set's bytes (0: served from cache).

| run | kernel | GPU | sets | set MiB | us | TB/s | HBM/D | W | HBM C | searched min | steps | per hour | sizes % | SD of 60 s means % | slow seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| read64cg_std_s0_b75_p0 | read64cg_std | 75 | 9 | 64 | 11.031 | 6.08 | 0.9673 | 1003 | 68 | 27 | 11 | 24 | 0.29 to 0.50 | 0.231 | 0 |
| read64nt_s0_bf5_p0 | read64nt | f5 | 9 | 64 | 10.719 | 6.26 | 0.9692 | 1067 | 62 | 27 | 0 | 0 | - | 0.023 | 0 |
| read64pl_ppc16_s0_be5_p0 | read64pl_ppc16 | e5 | 9 | 64 | 11.505 | 5.83 | 1.0015 | 1049 | 61 | 27 | 7 | 16 | 0.29 to 0.38 | 0.262 | 0 |
| read64pl_ppc1_s0_b65_p0 | read64pl_ppc1 | 65 | 9 | 64 | 12.429 | 5.40 | 1.0004 | 979 | 59 | 27 | 0 | 0 | - | 0.089 | 0 |
| read64pl_std_s0_b15_p0 | read64pl_std | 15 | 9 | 64 | 11.774 | 5.70 | 1.0005 | 1017 | 61 | 27 | 5 | 11 | 0.25 to 0.40 | 0.165 | 0 |
| read64pl_tuned_s0_b05_p0 | read64pl_tuned | 05 | 9 | 64 | 11.454 | 5.86 | 1.0020 | 1074 | 61 | 27 | 2 | 4 | 0.24 to 0.28 | 0.127 | 0 |

