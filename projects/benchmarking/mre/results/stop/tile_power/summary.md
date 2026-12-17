# Clock and power against the number of tiles (`tile_power.py`)

gemm_pb's kernel (AITER, 256x256 tile, K = 8192) with M and N shrunk so the grid is 8 to 256 tiles, one per CU, round-robin over the 8 XCDs. Per run: rotating per-tensor copies, a 512 MiB flush read, a graph of at least 4 ms replayed back to back for 20 s with an event after each replay, the 1 ms firmware sampler throughout. Steady state: 10 to 20 s of timing. Mean of 3 runs per point (shuffled); +- is the range between runs.

| tiles (M x N) | CUs per XCD | us per dispatch | TFLOPS | clock MHz (slowest to fastest XCD) | PPT clock limit MHz | socket W | XCD W | HBM W | AID W | at PPT limit | socket C | kcycles per dispatch | XCD W above idle per CU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 (1024 x 512) | 1 | 136.7 +- 0.1 | 63 | 2397 (2391 to 2401) | 2400 | 417 | 127 | 67 | 129 | 0.00 | 43.2 | 328 | 9.41 |
| 16 (1024 x 1024) | 2 | 135.7 +- 0.2 | 127 | 2394 (2389 to 2398) | 2400 | 484 | 178 | 72 | 140 | 0.00 | 43.8 | 325 | 7.92 |
| 32 (2048 x 1024) | 4 | 135.2 +- 0.2 | 254 | 2393 (2389 to 2396) | 2400 | 620 | 280 | 79 | 158 | 0.00 | 45.2 | 324 | 7.14 |
| 64 (2048 x 2048) | 8 | 138.0 +- 0.1 | 498 | 2315 (2273 to 2346) | 2400 | 816 | 435 | 86 | 169 | 0.00 | 47.4 | 320 | 5.98 |
| 128 (4096 x 2048) | 16 | 148.1 +- 0.1 | 928 | 2125 (2081 to 2184) | 2400 | 1157 | 684 | 102 | 185 | 0.00 | 54.5 | 315 | 4.94 |
| 256 (4096 x 4096) | 32 | 186.5 +- 0.1 | 1474 | 1663 (1600 to 1738) | 2140 | 1401 | 817 | 112 | 198 | 1.00 | 61.1 | 310 | 2.99 |

Idle, the second before each run: socket 285 W, XCDs 52 W.

First second against steady state (us per dispatch, 50 ms to 1 s of timing):

| tiles | 50 ms to 1 s | steady | difference |
|---|---|---|---|
| 8 | 136.6 | 136.7 | -0.1% |
| 16 | 135.7 | 135.7 | +0.0% |
| 32 | 135.2 | 135.2 | -0.1% |
| 64 | 137.9 | 138.0 | -0.1% |
| 128 | 147.8 | 148.1 | -0.2% |
| 256 | 185.8 | 186.5 | -0.4% |

Clock per XCD (MHz, steady state, mean of runs):

| tiles | XCD 0 | XCD 1 | XCD 2 | XCD 3 | XCD 4 | XCD 5 | XCD 6 | XCD 7 |
|---|---|---|---|---|---|---|---|---|
| 8 | 2395 | 2400 | 2395 | 2401 | 2398 | 2391 | 2398 | 2397 |
| 16 | 2394 | 2393 | 2391 | 2398 | 2392 | 2395 | 2392 | 2393 |
| 32 | 2396 | 2394 | 2393 | 2396 | 2394 | 2393 | 2393 | 2389 |
| 64 | 2327 | 2316 | 2289 | 2273 | 2346 | 2319 | 2335 | 2318 |
| 128 | 2130 | 2110 | 2110 | 2081 | 2184 | 2126 | 2135 | 2122 |
| 256 | 1699 | 1651 | 1652 | 1600 | 1738 | 1637 | 1677 | 1654 |

The firmware's GfxclkBelowHostLimit{Ppt,Thm,Total}Acc and GfxclkLowUtilizationAcc did not change in any run (always 0), so they say nothing about which limit holds the clock.

