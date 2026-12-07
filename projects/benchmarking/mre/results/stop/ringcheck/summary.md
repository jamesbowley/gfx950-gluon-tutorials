# Per-tensor ring against stop_recipe's whole-set ring

Per kernel, one process, both rings built side by side. HBM / D: HBM bytes per dispatch (firmware DRAM bandwidth x time per dispatch, windows with every XCD at least 95% busy) over the bytes a dispatch moves, after a 512 MiB flush and 1 s of warm-up, over 3 s. Time: after 60 s of the per-tensor ring, 20 pairs of 3 s blocks (per tensor, then whole sets); whole sets against per tensor, the mean of the pair differences with its 95% interval.

| kernel | copies per tensor | period | ring GiB | whole sets | HBM / D, per tensor | HBM / D, whole sets | us per tensor | us whole sets | whole - per tensor % |
|---|---|---|---|---|---|---|---|---|---|
| gemm_lp | A 32, B 32, C 128 | 128 | 3.0 | 100 | 1.0005 | 1.0005 | 138.053 | 138.590 | +0.389 ± 0.057 |
| gemm_pb | A 32, B 32, C 32 | 32 | 5.0 | 100 | 1.0000 | 0.9998 | 188.210 | 188.660 | +0.239 ± 0.049 |
| gemm_short | A 256, B 256, C 128 | 256 | 3.0 | 100 | 1.0004 | 1.0005 | 12.925 | 13.053 | +0.991 ± 0.024 |
| read1g | x 32, out 1 | 32 | 32.0 | 64 | 1.0001 | 1.0000 | 173.339 | 173.285 | -0.031 ± 0.013 |
| read64 | x 32, out 1 | 32 | 2.0 | 100 | 1.0005 | 1.0006 | 11.784 | 11.799 | +0.130 ± 0.048 |
| skinny64_nt | A 1024, B 32, C 128 | 1024 | 34.0 | 63 | 1.0000 | 1.0002 | 176.107 | 176.150 | +0.025 ± 0.017 |
