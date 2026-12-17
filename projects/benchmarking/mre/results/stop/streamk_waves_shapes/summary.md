# Zeros: the same tile count as different shapes (`streamk_waves.py --shapes`)

Does the clock dip below the power limit follow the tile count or the shape? Mean of the runs.

| tiles | M x N | runs | us per dispatch | clock MHz | kcycles | socket W | at PPT limit |
|---|---|---|---|---|---|---|---|
| 240 | 3840 x 4096 | 2 | 143.6 | 2388 | 343 | 1032 | 0.00 |
| 240 | 4096 x 3840 | 2 | 143.3 | 2389 | 342 | 1027 | 0.00 |
| 256 | 1024 x 16384 | 2 | 148.6 | 2342 | 348 | 1087 | 0.00 |
| 256 | 2048 x 8192 | 2 | 148.5 | 2388 | 355 | 1062 | 0.00 |
| 256 | 4096 x 4096 | 2 | 149.6 | 2260 | 338 | 975 | 0.00 |
| 256 | 8192 x 2048 | 2 | 148.9 | 2253 | 335 | 999 | 0.00 |
| 768 | 4096 x 12288 | 2 | 412.0 | 2390 | 985 | 1073 | 0.00 |
| 768 | 12288 x 4096 | 2 | 405.5 | 2390 | 969 | 1105 | 0.00 |
