Miss fraction after a flush: median over the 3 processes that measured each gap (of l0, l1, l2), range in brackets when it is wider than 0.01.

| gap (MiB) | read once, filler at random offsets | read twice in one launch | read twice in one launch, filler at random offsets | read by two launches, filler at random offsets |
|---|---|---|---|---|
| 256 | 0.000 | 0.000 | 0.001 | 0.000 |
| 264 | 0.001 | 0.001 | 0.000 | 0.000 |
| 272 | 0.058 (0.00-0.06) | 0.001 | 0.000 | 0.001 |
| 280 | 0.625 (0.60-0.63) | 0.001 | 0.000 | 0.000 |
| 288 | 0.627 (0.61-0.67) | 0.000 | 0.000 | 0.000 |
| 296 | 0.750 (0.75-0.83) | 0.000 | 0.000 | 0.000 |
| 304 | 0.997 | 0.009 (-0.00-0.01) | 0.000 | 0.000 |
| 312 | 0.999 | 0.000 | 0.000 | 0.000 |
| 320 | 1.000 | 0.000 | 0.000 | 0.000 |
| 336 | 1.000 | 0.000 | 0.000 | 0.000 |
| 352 | 1.000 | 0.001 | 0.081 (0.07-0.09) | 0.066 (0.06-0.07) |
| 360 | 1.000 | 0.467 (0.46-0.47) | 0.472 | 0.202 |
| 368 | 1.000 | 0.642 (0.64-0.65) | 0.710 (0.68-0.72) | 0.368 (0.34-0.38) |
| 376 | 1.000 | 0.792 (0.79-0.80) | 0.828 (0.82-0.83) | 0.554 (0.55-0.59) |
| 384 | 1.000 | 1.000 | 0.839 (0.82-0.85) | 0.626 (0.61-0.65) |
| 392 | 1.000 | 0.818 | 0.839 (0.82-0.85) | 0.473 (0.45-0.48) |
| 400 | 1.000 | 0.797 | 0.889 (0.89-0.91) | 0.631 (0.61-0.68) |
| 408 | 1.000 | 0.917 | 0.917 | 0.613 (0.56-0.68) |
| 416 | 1.000 | 1.000 | 0.962 (0.95-0.97) | 0.939 (0.94-0.95) |
| 424 | 1.000 | 0.963 | 0.962 | 0.882 |
| 432 | 1.000 | 0.949 | 0.959 | 0.872 (0.87-0.89) |
| 440 | 1.000 | 0.964 | 0.969 | 0.930 |
| 448 | 1.000 | 1.000 | 0.953 (0.95-0.96) | 0.863 (0.85-0.86) |
| 456 | 1.000 | 0.817 | 0.839 | 0.649 (0.64-0.66) |
| 464 | 1.000 | 0.708 | 0.810 (0.80-0.82) | 0.698 (0.69-0.70) |
| 472 | 1.000 | 0.882 | 0.882 | 0.525 (0.51-0.55) |
| 480 | 1.000 | 0.966 | 0.930 (0.93-0.94) | 0.664 (0.65-0.68) |
| 488 | 1.000 | 0.957 | 0.944 | 0.739 |
| 496 | 1.000 | 0.814 | 0.954 | 0.862 (0.85-0.86) |
| 504 | 1.000 | 0.990 | 0.974 | 0.949 |
| 512 | 1.000 | 1.000 | 0.998 | 0.998 |
| 520 | 1.000 | 1.000 | 1.000 | 1.000 |
| 528 | 1.000 | 1.000 | 1.000 | 1.000 |
| 544 | 1.000 | 1.000 | 1.000 | 1.000 |
| 560 | 1.000 | 1.000 | 1.000 | 1.000 |
| 576 | 1.000 | 1.000 | 1.000 (1.00-1.01) | 1.000 |
| 608 | 1.000 | 1.000 | 1.000 | 1.000 |
| 640 | 1.000 | 1.000 | 1.000 | 1.000 |

Edges (every process): fully cached up to, fully gone from, and the largest gap at which anything was still cached.

| variant | fully cached up to | fully gone from | longest gap with data cached |
|---|---|---|---|
| read once, filler at random offsets | 264 | 304 | 296 |
| read twice in one launch | 296 | 512 | 504 |
| read twice in one launch, filler at random offsets | 336 | 512 | 504 |
| read by two launches, filler at random offsets | 336 | 512 | 504 |

Calibration per process: filler HBM = a W + b, and each variant's floor (HBM per visit where the data fits).

| process | GPU | a | b (MiB) | floor read once, filler at random offsets (MiB) | floor read twice in one launch (MiB) | floor read twice in one launch, filler at random offsets (MiB) | floor read by two launches, filler at random offsets (MiB) |
|---|---|---|---|---|---|---|---|
| l0 | 0000:75:00.0 | 1.0000 | 0.058 | 0.063 | 0.064 | 0.064 | 0.126 |
| l1 | 0000:05:00.0 | 1.0000 | 0.061 | 0.063 | 0.065 | 0.065 | 0.126 |
| l2 | 0000:75:00.0 | 0.9999 | 0.069 | 0.063 | 0.065 | 0.065 | 0.126 |

Points: 486. Replays flagged as stalls: 2.
