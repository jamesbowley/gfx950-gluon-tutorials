Warm-up test: the same points with each warm-up, one process, after a flush.

| case | gap (MiB) | warm-up 0 s | warm-up 0.5 s | difference |
|---|---|---|---|---|
| p1fs (probe read once) | 264 | -0.000 | 0.001 | 0.001 |
| p1fs (probe read once) | 272 | 0.649 | 0.620 | 0.029 |
| p1fs (probe read once) | 360 | 0.998 | 1.000 | 0.002 |
| p1fs (probe read once) | 464 | 1.000 | 1.000 | 0.000 |
| p1fs (probe read once) | 512 | 1.000 | 1.000 | 0.000 |
| p2fs (probe read twice) | 264 | 0.000 | 0.001 | 0.000 |
| p2fs (probe read twice) | 272 | -0.002 | 0.011 | 0.013 |
| p2fs (probe read twice) | 360 | 0.184 | 0.184 | 0.000 |
| p2fs (probe read twice) | 464 | 0.310 | 0.313 | 0.003 |
| p2fs (probe read twice) | 512 | 0.999 | 1.001 | 0.001 |
| p3f2 (probe 3, filler 2) | 264 | 0.247 | 0.247 | 0.000 |
| p3f2 (probe 3, filler 2) | 272 | 0.475 | 0.477 | 0.002 |
| p3f2 (probe 3, filler 2) | 360 | 0.942 | 0.962 | 0.021 |
| p3f2 (probe 3, filler 2) | 464 | 0.960 | 0.960 | 0.000 |
| p3f2 (probe 3, filler 2) | 512 | 1.002 | 1.002 | 0.000 |

Largest difference: 0.029. Halves: largest difference 0.0303.
