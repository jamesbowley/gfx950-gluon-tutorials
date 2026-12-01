L2 counters per probe dispatch under rocprofv3 --pmc (median of 10 dispatches after one untimed). Lines = R / 128 B.

| case | lines | TCC_REQ | TCC_HIT | TCC_MISS | MISS / lines |
|---|---|---|---|---|---|
| 64 MiB, read once | 524288 | 530224 | 5312 | 524912 | 1.00 |
| 64 MiB, twice, re-read by next program (other XCD) | 524288 | 1054512 | 5304 | 1049208 | 2.00 |
| 8 MiB, twice, re-read by next program (other XCD) | 65536 | 137008 | 5312 | 131696 | 2.01 |
| 8 MiB, twice, re-read by program + 8 (same XCD) | 65536 | 137008 | 70848 | 66160 | 1.01 |
