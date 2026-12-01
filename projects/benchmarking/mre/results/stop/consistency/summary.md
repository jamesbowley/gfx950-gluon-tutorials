# Consistency between processes and GPUs

Every process: 30 s of gemm_pb, then the kernel back to back (no idle), a fresh allocation per process. GPUs: 0000:15:00.0, 0000:75:00.0, 0000:95:00.0, 0000:f5:00.0 (run at the same time). Steady: the mean over the kernel's last 60 s. Within GPU: (max - min) / mean over the processes on one GPU, averaged over GPUs (SD in brackets). Between GPUs: (max - min) / mean of the per-GPU means. Offset: the rule against the same process's steady value, mean over all processes (min to max).

| kernel | rule | within GPU % | between GPUs % | offset vs steady % |
|---|---|---|---|---|
| gemm_pb | steady (last 60 s) | 0.34 (0.15) | 2.18 | +0.00 (+0.00 to +0.00) |
| gemm_pb | fixed 0.25 s | 0.65 (0.28) | 2.24 | -0.25 (-0.61 to +0.07) |
| gemm_pb | warm 1 s + 2 s | 0.58 (0.26) | 2.37 | -0.23 (-0.81 to +0.06) |
| gemm_pb | warm 10 s + 30 s | 0.47 (0.21) | 2.26 | -0.14 (-0.45 to +0.03) |
| gemm_pb | drift 0.25% | 0.67 (0.30) | 2.42 | -0.15 (-0.83 to +0.44) |
| gemm_pb | nvbench stdrel | 0.54 (0.23) | 2.39 | -0.22 (-0.81 to -0.02) |
| gemm_pb | nvbench entropy | 0.54 (0.23) | 2.29 | -0.22 (-0.73 to -0.05) |
| gemm_lp | steady (last 60 s) | 0.38 (0.18) | 0.71 | +0.00 (+0.00 to +0.00) |
| gemm_lp | fixed 0.25 s | 0.31 (0.14) | 0.62 | +0.08 (-0.10 to +0.32) |
| gemm_lp | warm 1 s + 2 s | 0.35 (0.16) | 0.56 | +0.14 (-0.04 to +0.32) |
| gemm_lp | warm 10 s + 30 s | 0.34 (0.16) | 0.65 | +0.06 (-0.03 to +0.17) |
| gemm_lp | drift 0.25% | 0.40 (0.18) | 0.66 | +0.14 (-0.09 to +0.38) |
| gemm_lp | nvbench stdrel | 0.33 (0.15) | 0.67 | +0.08 (-0.10 to +0.32) |
| gemm_lp | nvbench entropy | 0.34 (0.15) | 0.66 | +0.10 (-0.07 to +0.28) |
| gemm_short | steady (last 60 s) | 0.93 (0.43) | 0.71 | +0.00 (+0.00 to +0.00) |
| gemm_short | fixed 0.25 s | 0.97 (0.44) | 0.71 | +0.04 (-0.09 to +0.21) |
| gemm_short | warm 1 s + 2 s | 0.92 (0.42) | 0.59 | +0.00 (-0.15 to +0.22) |
| gemm_short | warm 10 s + 30 s | 0.92 (0.42) | 0.73 | +0.00 (-0.04 to +0.13) |
| gemm_short | drift 0.25% | 1.00 (0.46) | 0.63 | -0.03 (-0.25 to +0.22) |
| gemm_short | nvbench stdrel | 0.94 (0.43) | 0.68 | -0.02 (-0.20 to +0.13) |
| gemm_short | nvbench entropy | 0.90 (0.40) | 0.69 | -0.00 (-0.13 to +0.11) |
| skinny64 | steady (last 60 s) | 0.38 (0.17) | 0.53 | +0.00 (+0.00 to +0.00) |
| skinny64 | fixed 0.25 s | 0.53 (0.23) | 0.72 | +0.03 (-0.32 to +0.64) |
| skinny64 | warm 1 s + 2 s | 0.32 (0.15) | 0.40 | +0.01 (-0.27 to +0.26) |
| skinny64 | warm 10 s + 30 s | 0.26 (0.12) | 0.47 | -0.02 (-0.19 to +0.20) |
| skinny64 | drift 0.25% | 0.44 (0.19) | 0.61 | -0.02 (-0.33 to +0.24) |
| skinny64 | nvbench stdrel | 0.29 (0.13) | 0.45 | +0.02 (-0.23 to +0.25) |
| skinny64 | nvbench entropy | 0.31 (0.15) | 0.42 | +0.01 (-0.24 to +0.23) |
| gemm_short_pb | steady (last 60 s) | 0.43 (0.20) | 2.46 | +0.00 (+0.00 to +0.00) |
| gemm_short_pb | fixed 0.25 s | 0.71 (0.33) | 2.22 | +0.26 (-0.13 to +0.87) |
| gemm_short_pb | warm 1 s + 2 s | 0.48 (0.23) | 2.36 | -0.11 (-0.49 to +0.14) |
| gemm_short_pb | warm 10 s + 30 s | 0.51 (0.24) | 2.43 | -0.07 (-0.38 to +0.05) |
| gemm_short_pb | drift 0.25% | 0.60 (0.28) | 2.47 | -0.01 (-0.23 to +0.43) |
| gemm_short_pb | nvbench stdrel | 0.55 (0.25) | 2.39 | -0.08 (-0.43 to +0.08) |
| gemm_short_pb | nvbench entropy | 0.56 (0.26) | 2.40 | -0.09 (-0.45 to +0.06) |
| skinny64_nt | steady (last 60 s) | 0.50 (0.22) | 0.49 | +0.00 (+0.00 to +0.00) |
| skinny64_nt | fixed 0.25 s | 0.59 (0.26) | 0.38 | -0.05 (-0.40 to +0.26) |
| skinny64_nt | warm 1 s + 2 s | 0.56 (0.25) | 0.35 | -0.03 (-0.27 to +0.29) |
| skinny64_nt | warm 10 s + 30 s | 0.53 (0.23) | 0.30 | -0.05 (-0.33 to +0.19) |
| skinny64_nt | drift 0.25% | 0.60 (0.26) | 0.32 | -0.10 (-0.35 to +0.24) |
| skinny64_nt | nvbench stdrel | 0.58 (0.25) | 0.34 | -0.06 (-0.27 to +0.32) |
| skinny64_nt | nvbench entropy | 0.58 (0.25) | 0.41 | -0.05 (-0.23 to +0.27) |
| read1g | steady (last 60 s) | 0.56 (0.25) | 0.45 | +0.00 (+0.00 to +0.00) |
| read1g | fixed 0.25 s | 0.55 (0.26) | 0.36 | +0.09 (-0.15 to +0.33) |
| read1g | warm 1 s + 2 s | 0.52 (0.24) | 0.36 | +0.07 (-0.13 to +0.28) |
| read1g | warm 10 s + 30 s | 0.58 (0.26) | 0.39 | +0.03 (-0.05 to +0.22) |
| read1g | drift 0.25% | 0.63 (0.28) | 0.35 | +0.05 (-0.18 to +0.34) |
| read1g | nvbench stdrel | 0.59 (0.27) | 0.36 | +0.07 (-0.17 to +0.32) |
| read1g | nvbench entropy | 0.56 (0.25) | 0.37 | +0.07 (-0.11 to +0.25) |
| read64 | steady (last 60 s) | 0.52 (0.23) | 0.45 | +0.00 (+0.00 to +0.00) |
| read64 | fixed 0.25 s | 0.45 (0.21) | 0.58 | -0.27 (-0.73 to +0.23) |
| read64 | warm 1 s + 2 s | 0.61 (0.28) | 0.51 | -0.27 (-0.80 to +0.28) |
| read64 | warm 10 s + 30 s | 0.35 (0.16) | 0.44 | -0.07 (-0.65 to +0.21) |
| read64 | drift 0.25% | 0.54 (0.26) | 0.60 | -0.29 (-0.81 to +0.38) |
| read64 | nvbench stdrel | 0.48 (0.23) | 0.59 | -0.29 (-0.74 to +0.29) |
| read64 | nvbench entropy | 0.62 (0.28) | 0.52 | -0.24 (-0.79 to +0.38) |

## Steady time per GPU (us per dispatch; mean, and range over processes)

| kernel | 0000:15:00.0 | 0000:75:00.0 | 0000:95:00.0 | 0000:f5:00.0 | PPT |
|---|---|---|---|---|---|
| gemm_pb | 189.601 (189.253-190.028) | 187.381 (187.133-187.646) | 186.024 (185.705-186.629) | 190.125 (189.926-190.250) | 1.00 |
| gemm_lp | 139.257 (138.928-139.389) | 139.168 (138.569-139.423) | 138.658 (138.410-138.869) | 139.651 (139.496-139.847) | 0.00 |
| gemm_short | 13.058 (12.988-13.144) | 12.966 (12.917-12.992) | 12.993 (12.941-13.074) | 13.013 (12.952-13.071) | 0.23 |
| skinny64 | 200.261 (199.687-200.697) | 199.427 (199.177-199.524) | 200.423 (199.949-200.932) | 199.371 (198.995-199.716) | 0.24 |
| gemm_short_pb | 32.721 (32.610-32.770) | 32.375 (32.303-32.421) | 31.925 (31.847-32.078) | 32.568 (32.539-32.584) | 0.85 |
| skinny64_nt | 180.377 (179.753-180.840) | 180.214 (179.362-180.904) | 180.859 (180.656-181.009) | 179.981 (179.573-180.188) | 0.64 |
| read1g | 173.749 (173.527-173.999) | 174.234 (173.745-174.819) | 174.153 (173.520-175.117) | 174.530 (174.144-174.907) | 0.00 |
| read64 | 11.734 (11.691-11.776) | 11.772 (11.744-11.808) | 11.762 (11.732-11.801) | 11.788 (11.774-11.803) | 0.00 |
