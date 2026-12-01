Miss fraction after a flush: median over the 3 processes that measured each gap (of t0, t1, t2), range in brackets when it is wider than 0.01.

| gap (MiB) | read twice in one launch | read twice in one launch, re-read at once | read by two launches | read by two launches, second not shifted |
|---|---|---|---|---|
| 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| 264 | 0.002 | 0.000 | 0.000 | 0.000 |
| 288 | 0.000 | 0.000 | 0.000 | 0.000 |
| 320 | 0.000 | 0.000 | 0.000 | 0.000 |
| 336 | 0.000 | 0.000 | 0.000 | 0.000 |
| 344 | 0.000 | 0.000 | 0.000 | 0.000 |
| 352 | 0.001 (0.00-0.04) | 0.000 | 0.000 | 0.000 |
| 360 | 0.441 | 0.627 (0.61-0.64) | 0.183 | 0.183 |
| 368 | 0.641 (0.64-0.65) | 0.875 | 0.253 | 0.253 |
| 376 | 0.795 | 0.926 | 0.389 | 0.389 |
| 384 | 1.000 | 1.000 | 1.000 | 1.000 |
| 392 | 0.816 | 0.908 | 0.366 (0.37-0.38) | 0.371 |
| 400 | 0.795 | 0.953 | 0.754 | 0.754 |
| 408 | 0.917 | 0.986 | 0.513 (0.51-0.52) | 0.519 (0.51-0.54) |
| 416 | 1.000 | 1.000 | 1.000 | 1.000 |
| 424 | 0.962 | 0.990 | 0.875 | 0.875 |
| 432 | 0.950 | 0.989 | 0.833 | 0.833 |
| 440 | 0.963 | 0.990 | 0.898 | 0.898 |
| 448 | 1.000 | 1.000 | 0.999 | 0.999 |
| 456 | 0.820 | 0.879 | 0.589 | 0.584 |
| 464 | 0.709 | 0.829 | 0.312 | 0.312 |
| 472 | 0.882 | 0.938 | 0.496 | 0.496 |
| 480 | 0.966 | 0.989 | 0.524 | 0.524 |
| 488 | 0.953 | 0.990 | 0.730 | 0.730 |
| 496 | 0.813 | 0.968 | 0.760 | 0.761 |
| 504 | 0.992 | 0.998 | 0.971 | 0.974 |
| 512 | 1.000 | 1.000 | 1.000 | 1.000 |
| 520 | 1.000 | 1.000 | 1.000 | 1.000 |
| 528 | 1.000 | 1.000 | 1.000 | 1.000 |
| 544 | 1.000 | 1.000 | 1.000 | 1.000 |
| 576 | 1.000 | 1.000 | 1.000 | 1.000 |

Edges (every process): fully cached up to, fully gone from, and the largest gap at which anything was still cached.

| variant | fully cached up to | fully gone from | longest gap with data cached |
|---|---|---|---|
| read twice in one launch | 344 | 512 | 504 |
| read twice in one launch, re-read at once | 352 | 504 | 496 |
| read by two launches | 352 | 512 | 504 |
| read by two launches, second not shifted | 352 | 512 | 504 |

Calibration per process: filler HBM = a W + b, and each variant's floor (HBM per visit where the data fits).

| process | GPU | a | b (MiB) | floor read twice in one launch (MiB) | floor read twice in one launch, re-read at once (MiB) | floor read by two launches (MiB) | floor read by two launches, second not shifted (MiB) |
|---|---|---|---|---|---|---|---|
| t0 | 0000:75:00.0 | 1.0000 | 0.056 | 0.064 | 0.065 | 0.125 | 0.125 |
| t1 | 0000:05:00.0 | 1.0000 | 0.055 | 0.065 | 0.065 | 0.126 | 0.125 |
| t2 | 0000:75:00.0 | 1.0000 | 0.056 | 0.064 | 0.065 | 0.126 | 0.125 |

Points: 393. Replays flagged as stalls: 0.
