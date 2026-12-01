Miss fraction after a flush: median over the 3 processes that measured each gap (of u0, u1, u2), range in brackets when it is wider than 0.01.

| gap (MiB) | read once | uniform ring, read once | uniform ring, read twice |
|---|---|---|---|
| 128 | 0.000 | 0.000 | 0.000 |
| 192 | 0.000 | 0.000 | 0.000 |
| 224 | 0.000 | 0.000 | 0.000 |
| 240 | 0.000 | 0.000 | 0.000 |
| 248 | 0.000 | 0.000 | 0.000 |
| 252 | 0.000 | 0.000 | 0.000 |
| 254 | 0.000 | 0.000 | 0.000 |
| 256 | 0.000 | 0.000 | 0.000 |
| 258 | 0.001 | 0.039 | 0.080 |
| 260 | 0.003 | 0.078 | 0.154 |
| 262 | 0.004 | 0.116 | 0.219 |
| 264 | 0.006 (0.00-0.01) | 0.153 | 0.275 (0.27-0.28) |
| 266 | 0.003 | 0.190 | 0.319 |
| 268 | 0.001 | 0.227 | 0.350 |
| 272 | 0.614 (0.59-0.62) | 0.298 | 0.642 |
| 276 | 0.136 (0.13-0.17) | 0.357 | 0.545 |
| 280 | 0.615 (0.60-0.62) | 0.427 | 0.602 (0.59-0.61) |
| 288 | 0.973 (0.96-0.97) | 0.636 | 0.874 |
| 296 | 0.997 (0.98-1.00) | 0.784 (0.76-0.79) | 0.849 |
| 304 | 1.000 | 0.998 | 1.000 |
| 312 | 1.000 | 0.988 (0.98-0.99) | 0.920 |
| 320 | 1.000 | 1.000 | 1.000 |
| 336 | 1.000 | 1.000 | 1.000 |
| 352 | 1.000 | 1.000 | 1.000 |
| 384 | 1.000 | 1.000 | 1.000 |

Edges (every process): fully cached up to, fully gone from, and the largest gap at which anything was still cached.

| variant | fully cached up to | fully gone from | longest gap with data cached |
|---|---|---|---|
| read once | 262 | 304 | 296 |
| uniform ring, read once | 256 | 320 | 312 |
| uniform ring, read twice | 256 | 320 | 312 |

Calibration per process: filler HBM = a W + b, and each variant's floor (HBM per visit where the data fits).

| process | GPU | a | b (MiB) | floor read once (MiB) | floor uniform ring, read once (MiB) | floor uniform ring, read twice (MiB) |
|---|---|---|---|---|---|---|
| u0 | 0000:75:00.0 | 1.0000 | 0.063 | 0.063 | 0.063 | 0.064 |
| u1 | 0000:05:00.0 | 1.0000 | 0.060 | 0.063 | 0.063 | 0.064 |
| u2 | 0000:75:00.0 | 1.0000 | 0.052 | 0.063 | 0.063 | 0.065 |

Points: 243. Replays flagged as stalls: 0.
