# Ring size and the allocation effect (E4)

Per process: 4 rings of each size, all set s holding the same data, interleaved in 10 s blocks (2 per ring) after 60 s of the kernel itself. Ring value: the mean of its blocks. Ring SD: SD of the ring values of one size within a process (as % of their mean), pooled over processes. Window part: the SD a ring value would have from block noise alone (SD of a ring's block-to-block differences / 2). If each set's placement effect were independent, the ring SD would fall as 1 / sqrt(sets).

## gemm_pb

| sets per ring | rings | ring SD % | window part % | expected if independent % | ring values (us) |
|---|---|---|---|---|---|
| 8 | 8 | 0.131 | 0.054 | 0.131 | 189.162, 189.215, 189.541, 189.793, 188.911, 189.027, 189.247, 189.320 |
| 16 | 8 | 0.101 | 0.128 | 0.093 | 188.911, 189.073, 189.350, 189.497, 189.004, 189.079, 189.080, 189.121 |
| 32 | 8 | 0.089 | 0.068 | 0.066 | 188.743, 188.825, 189.017, 189.260, 189.145, 189.260, 189.265, 189.279 |
| 64 | 8 | 0.072 | 0.120 | 0.046 | 188.776, 188.826, 188.830, 188.902, 188.910, 188.928, 188.929, 189.293 |

## gemm_short

| sets per ring | rings | ring SD % | window part % | expected if independent % | ring values (us) |
|---|---|---|---|---|---|
| 33 | 8 | 0.260 | 0.029 | 0.260 | 12.877, 12.913, 12.944, 12.965, 12.904, 12.907, 12.946, 12.961 |
| 66 | 8 | 0.157 | 0.034 | 0.184 | 12.890, 12.899, 12.917, 12.921, 12.941, 12.948, 12.949, 12.995 |
| 132 | 8 | 0.189 | 0.035 | 0.130 | 12.863, 12.888, 12.898, 12.904, 12.907, 12.918, 12.940, 12.975 |
| 264 | 8 | 0.121 | 0.025 | 0.092 | 12.891, 12.893, 12.897, 12.922, 12.893, 12.893, 12.914, 12.927 |

