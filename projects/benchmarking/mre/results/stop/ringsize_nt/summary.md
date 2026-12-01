# Ring size and the allocation effect (E4)

Per process: 4 rings of each size, all set s holding the same data, interleaved in 10 s blocks (2 per ring) after 60 s of the kernel itself. Ring value: the mean of its blocks. Ring SD: SD of the ring values of one size within a process (as % of their mean), pooled over processes. Window part: the SD a ring value would have from block noise alone (SD of a ring's block-to-block differences / 2). If each set's placement effect were independent, the ring SD would fall as 1 / sqrt(sets).

## gemm_pb

| sets per ring | rings | ring SD % | window part % | expected if independent % | ring values (us) |
|---|---|---|---|---|---|

## gemm_short

| sets per ring | rings | ring SD % | window part % | expected if independent % | ring values (us) |
|---|---|---|---|---|---|

## skinny64_nt

| sets per ring | rings | ring SD % | window part % | expected if independent % | ring values (us) |
|---|---|---|---|---|---|
| 2 | 8 | 0.182 | 0.023 | 0.182 | 179.949, 180.006, 180.305, 180.665, 179.871, 179.908, 180.262, 180.562 |
| 4 | 8 | 0.353 | 0.023 | 0.128 | 179.040, 180.145, 180.460, 181.083, 179.539, 179.890, 180.046, 180.180 |
| 8 | 8 | 0.279 | 0.023 | 0.091 | 179.094, 179.989, 180.078, 180.266, 179.361, 180.011, 180.370, 180.394 |
| 16 | 8 | 0.129 | 0.016 | 0.064 | 179.396, 179.426, 179.768, 179.894, 179.272, 179.296, 179.561, 179.713 |

