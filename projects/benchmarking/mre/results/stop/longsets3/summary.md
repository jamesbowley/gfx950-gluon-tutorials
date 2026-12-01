# Level shifts in long cold runs with chosen rings

Steps: stop_shifts.detect (at least 0.2% and 4 SE, each level at least 60 s) on the stretches of at least 240 s that are more than 40 s from any second over 3% slow (another job starting on the node), from 60 s on. HBM/D: firmware DRAM bytes per dispatch over the set's bytes (0: served from cache).

| run | kernel | GPU | sets | set MiB | us | TB/s | HBM/D | W | HBM C | searched min | steps | per hour | sizes % | SD of 60 s means % | slow seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| read128_s0_b05_p0 | read128 | 05 | 8 | 128 | 22.303 | 6.02 | 1.0005 | 1059 | 62 | 27 | 8 | 18 | 0.20 to 0.43 | 0.204 | 0 |
| read1gnt_s0_b15_p0 | read1gnt | 15 | 8 | 1024 | 152.955 | 7.02 | 0.9987 | 1167 | 67 | 27 | 0 | 0 | - | 0.066 | 0 |
| read32_s0_b65_p0 | read32 | 65 | 17 | 32 | 6.774 | 4.95 | 1.0012 | 1027 | 57 | 27 | 0 | 0 | - | 0.025 | 0 |
| read512_s0_bf5_p0 | read512 | f5 | 8 | 512 | 87.132 | 6.16 | 1.0005 | 1086 | 62 | 27 | 1 | 2 | 0.32 to 0.32 | 0.163 | 0 |
| read64nt_s0_be5_p0 | read64nt | e5 | 9 | 64 | 10.752 | 6.24 | 0.9688 | 1068 | 61 | 27 | 0 | 0 | - | 0.080 | 0 |
| read8_s0_b75_p0 | read8 | 75 | 65 | 8 | 3.334 | 2.52 | 1.0045 | 671 | 45 | 27 | 0 | 0 | - | 0.021 | 0 |

