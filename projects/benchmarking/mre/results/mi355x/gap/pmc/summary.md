L2 counters per probe launch under rocprofv3 --pmc (median of 10 repeats after one untimed). Lines = R / 128 B; a launch that reads each line once from beyond L2 has MISS / lines = 1 per pass.

| case | launch | lines | TCC_REQ | TCC_HIT | TCC_MISS | MISS / lines |
|---|---|---|---|---|---|---|
| 64 MiB, one pass | 1 | 524288 | 530224 | 5312 | 524912 | 1.00 |
| 64 MiB, two passes in one launch, re-read on another XCD | 1 | 524288 | 1054512 | 5304 | 1049208 | 2.00 |
| 64 MiB, two launches, second one chunk over | 1 | 524288 | 530224 | 5312 | 524912 | 1.00 |
| 64 MiB, two launches, second one chunk over | 2 | 524288 | 530224 | 5312 | 524912 | 1.00 |
| 8 MiB, two passes in one launch, re-read on another XCD | 1 | 65536 | 137008 | 5312 | 131696 | 2.01 |
| 8 MiB, two passes in one launch, re-read on the same XCD | 1 | 65536 | 137008 | 70848 | 66160 | 1.01 |
| 8 MiB, two launches, second one chunk over | 1 | 65536 | 71472 | 5312 | 66160 | 1.01 |
| 8 MiB, two launches, second one chunk over | 2 | 65536 | 71472 | 5312 | 66160 | 1.01 |
| 8 MiB, two launches, second eight chunks over | 1 | 65536 | 71472 | 5312 | 66160 | 1.01 |
| 8 MiB, two launches, second eight chunks over | 2 | 65536 | 71472 | 5312 | 66160 | 1.01 |
| 8 MiB, two launches, second not shifted | 1 | 65536 | 71472 | 5312 | 66160 | 1.01 |
| 8 MiB, two launches, second not shifted | 2 | 65536 | 71472 | 5312 | 66160 | 1.01 |
