# The timing methods: 8-9 Dec, PMFW 04.86.11.02 against 11 Dec, PMFW 04.86.18.00, changed settings

`results/blog/tools` against `results/blog/tools_dec11`. Quick mode, each method's own time; change: + is slower.

## read1m: graph replay +2.04%

| method | us before | us now | change % | clock MHz before / now | socket W before / now | PPT before / now |
|---|---|---|---|---|---|---|
| graph replay (reference) | 2.220 | 2.266 | +2.04 | 2387 / 2391 | 421 / 415 | 0.00 / 0.00 |
| do_bench | 6.535 | 6.679 | +2.21 | 2348 / 2357 | 665 / 672 | 0.00 / 0.00 |
| do_bench_cudagraph | 1.887 | 1.987 | +5.31 | 2382 / 2390 | 338 / 338 | 0.00 / 0.00 |
| do_bench_proton | 3.479 | 3.554 | +2.17 | 2367 / 2378 | 545 / 544 | 0.00 / 0.00 |
| event pair per kernel | 14.546 | 13.018 | -10.50 | 2383 / 2394 | 305 / 305 | 0.00 / 0.00 |
| one event pair, plain loop | 9.381 | 9.103 | -2.97 | 2381 / 2392 | 314 / 312 | 0.00 / 0.00 |
| rocprofv3 kernel trace | 2.150 | 1.999 | -7.03 | 2380 / 2390 | 306 / 307 | 0.00 / 0.00 |

## read64: graph replay +0.03%

| method | us before | us now | change % | clock MHz before / now | socket W before / now | PPT before / now |
|---|---|---|---|---|---|---|
| graph replay (reference) | 11.790 | 11.794 | +0.03 | 2311 / 2334 | 1012 / 1000 | 0.00 / 0.00 |
| do_bench | 14.785 | 14.369 | -2.81 | 2183 / 2195 | 752 / 756 | 0.00 / 0.00 |
| do_bench_cudagraph | 10.565 | 10.604 | +0.37 | 2391 / 2392 | 684 / 677 | 0.00 / 0.00 |
| do_bench_proton | 11.108 | 11.219 | +1.00 | 2234 / 2239 | 657 / 671 | 0.00 / 0.00 |
| event pair per kernel | 12.466 | 12.472 | +0.04 | 2390 / 2390 | 543 / 560 | 0.00 / 0.00 |
| one event pair, plain loop | 10.594 | 10.598 | +0.03 | 2390 / 2392 | 721 / 716 | 0.00 / 0.00 |
| rocprofv3 kernel trace | 10.813 | 10.453 | -3.34 | 2389 / 2389 | 579 / 595 | 0.00 / 0.00 |

## skinny64: graph replay -0.14%

| method | us before | us now | change % | clock MHz before / now | socket W before / now | PPT before / now |
|---|---|---|---|---|---|---|
| graph replay (reference) | 185.320 | 185.065 | -0.14 | 2357 / 2367 | 1381 / 1366 | 0.66 / 0.48 |
| do_bench | 224.173 | 224.454 | +0.13 | 2266 / 2290 | 1174 / 1165 | 0.13 / 0.12 |
| do_bench_cudagraph | 184.152 | 184.552 | +0.22 | 2343 / 2355 | 1366 / 1351 | 0.70 / 0.52 |
| do_bench_proton | 235.463 | 238.082 | +1.11 | 2250 / 2286 | 1108 / 1106 | 0.13 / 0.12 |
| event pair per kernel | 185.058 | 185.535 | +0.26 | 2361 / 2365 | 1338 / 1316 | 0.47 / 0.34 |
| one event pair, plain loop | 183.253 | 183.532 | +0.15 | 2351 / 2363 | 1383 / 1369 | 0.69 / 0.53 |
| rocprofv3 kernel trace | 197.496 | 197.840 | +0.17 | 2380 / 2382 | 1322 / 1305 | 0.26 / 0.18 |

## gemm_pb: graph replay -0.82%

| method | us before | us now | change % | clock MHz before / now | socket W before / now | PPT before / now |
|---|---|---|---|---|---|---|
| graph replay (reference) | 187.815 | 186.277 | -0.82 | 1662 / 1691 | 1401 / 1401 | 1.00 / 1.00 |
| do_bench | 185.360 | 184.091 | -0.68 | 1798 / 1815 | 1373 / 1363 | 0.94 / 0.92 |
| do_bench_cudagraph | 177.938 | 179.086 | +0.65 | 1698 / 1743 | 1391 / 1386 | 0.99 / 0.98 |
| do_bench_proton | 184.041 | 185.294 | +0.68 | 1781 / 1819 | 1306 / 1298 | 0.93 / 0.89 |
| event pair per kernel | 177.141 | 179.175 | +1.15 | 1723 / 1781 | 1392 / 1373 | 0.99 / 0.98 |
| one event pair, plain loop | 177.778 | 178.627 | +0.48 | 1695 / 1742 | 1401 / 1401 | 1.00 / 1.00 |
| rocprofv3 kernel trace | 177.310 | 179.061 | +0.99 | 1697 / 1740 | 1401 / 1395 | 1.00 / 0.99 |

