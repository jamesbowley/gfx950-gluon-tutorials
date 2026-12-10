# Cycles against clock (MI355X, from recorded runs)

Time = cycles / clock. Cycles here are time x the 1 ms firmware clock, for two clocks: the mean of the eight XCDs and the slowest XCD (these GEMMs' dispatches end when their slowest XCD finishes). Sources: `lock/summary.json` (clock caps), `fills/summary.json`, `ablation/summary.json`.

## Cycles against clock, per kernel

| kernel | run | clock MHz (mean / slowest XCD) | us | cycles, mean clock | cycles, slowest XCD |
|---|---|---|---|---|---|
| gemm_pb | cap 1,400 | 1125 / 1102 | 267.860 | 301,445 | 295,248 |
| gemm_pb | cap 1,670 (r1) | 1388 / 1346 | 221.880 | 307,950 | 298,543 |
| gemm_pb | cap 1,670 (r2) | 1388 / 1344 | 222.054 | 308,206 | 298,446 |
| gemm_pb | cap 1,670 | 1395 / 1345 | 221.802 | 309,462 | 298,399 |
| gemm_pb | cap 1,700 (r1) | 1552 / 1498 | 199.800 | 310,002 | 299,363 |
| gemm_pb | cap 1,700 (r2) | 1554 / 1500 | 199.539 | 310,091 | 299,383 |
| gemm_pb | cap 1,700 | 1621 / 1565 | 190.298 | 308,538 | 297,759 |
| gemm_pb | determinism 1,700 | 1625 / 1569 | 189.934 | 308,651 | 298,039 |
| gemm_pb | uncapped | 1670 / 1591 | 187.048 | 312,333 | 297,529 |
| gemm_pb | cap 2,000 | 1671 / 1597 | 186.287 | 311,348 | 297,429 |
| gemm_pb_zeros | cap 1,400 | 1301 / 1287 | 230.333 | 299,688 | 296,495 |
| gemm_pb_zeros | cap 1,670 (r1) | 1553 / 1523 | 194.845 | 302,653 | 296,769 |
| gemm_pb_zeros | cap 1,670 (r2) | 1555 / 1524 | 194.871 | 302,975 | 296,947 |
| gemm_pb_zeros | cap 1,670 | 1556 / 1531 | 194.726 | 302,988 | 298,101 |
| gemm_pb_zeros | cap 1,700 (r1) | 1597 / 1569 | 190.970 | 305,033 | 299,672 |
| gemm_pb_zeros | determinism 1,700 | 1600 / 1574 | 190.640 | 305,006 | 300,084 |
| gemm_pb_zeros | cap 1,700 | 1603 / 1579 | 190.360 | 305,087 | 300,521 |
| gemm_pb_zeros | cap 1,700 (r2) | 1605 / 1574 | 190.251 | 305,377 | 299,417 |
| gemm_pb_zeros | cap 2,000 | 1835 / 1805 | 167.441 | 307,293 | 302,229 |
| gemm_pb_zeros | uncapped | 2226 / 2183 | 149.057 | 331,830 | 325,427 |
| gemm_lp | cap 1,400 | 1334 / 1319 | 222.971 | 297,361 | 294,055 |
| gemm_lp | cap 1,670 (r1) | 1598 / 1569 | 188.052 | 300,519 | 295,062 |
| gemm_lp | cap 1,670 (r2) | 1599 / 1569 | 188.236 | 300,906 | 295,400 |
| gemm_lp | cap 1,670 | 1627 / 1600 | 185.341 | 301,544 | 296,462 |
| gemm_lp | cap 1,700 (r1) | 1633 / 1606 | 184.605 | 301,486 | 296,468 |
| gemm_lp | cap 1,700 (r2) | 1634 / 1603 | 185.005 | 302,358 | 296,648 |
| gemm_lp | determinism 1,700 | 1645 / 1620 | 183.233 | 301,446 | 296,908 |
| gemm_lp | cap 1,700 | 1653 / 1629 | 182.452 | 301,625 | 297,187 |
| gemm_lp | cap 2,000 | 1884 / 1855 | 160.506 | 302,327 | 297,789 |
| gemm_lp | uncapped | 2277 / 2238 | 139.086 | 316,713 | 311,247 |
| read64 | cap 1,400 | 1345 / 1293 | 13.333 | 17,932 | 17,241 |
| read64 | cap 1,670 | 1606 / 1569 | 12.540 | 20,143 | 19,672 |
| read64 | cap 1,670 (r1) | 1607 / 1561 | 12.554 | 20,176 | 19,597 |
| read64 | cap 1,670 (r2) | 1608 / 1569 | 12.528 | 20,150 | 19,653 |
| read64 | determinism 1,700 | 1635 / 1602 | 12.471 | 20,391 | 19,978 |
| read64 | cap 1,700 (r2) | 1636 / 1604 | 12.442 | 20,354 | 19,953 |
| read64 | cap 1,700 | 1636 / 1605 | 12.452 | 20,376 | 19,985 |
| read64 | cap 1,700 (r1) | 1637 / 1604 | 12.476 | 20,426 | 20,011 |
| read64 | cap 2,000 | 1939 / 1902 | 12.021 | 23,303 | 22,860 |
| read64 | uncapped | 2318 / 2266 | 11.825 | 27,407 | 26,792 |
| v9_full | cap 1,400 | 1124 / 1102 | 268.989 | 302,450 | 296,385 |
| v9_full | cap 1,670 (r1) | 1313 / 1276 | 232.926 | 305,892 | 297,175 |
| v9_full | cap 1,670 (r2) | 1314 / 1275 | 233.087 | 306,340 | 297,215 |
| v9_full | cap 1,670 | 1320 / 1277 | 232.720 | 307,230 | 297,211 |
| v9_full | cap 1,700 (r2) | 1410 / 1364 | 219.836 | 309,868 | 299,808 |
| v9_full | cap 1,700 | 1563 / 1515 | 198.710 | 310,620 | 300,957 |
| v9_full | cap 1,700 (r1) | 1634 / 1580 | 189.342 | 309,319 | 299,225 |
| v9_full | determinism 1,700 | 1641 / 1587 | 188.438 | 309,163 | 298,998 |
| v9_full | uncapped | 1673 / 1594 | 187.253 | 313,182 | 298,528 |
| v9_full | cap 2,000 | 1674 / 1603 | 186.278 | 311,854 | 298,537 |
| v9_no_global | cap 1,400 | 1289 / 1265 | 229.257 | 295,425 | 289,992 |
| v9_no_global | cap 1,700 (r1) | 1431 / 1380 | 210.930 | 301,827 | 291,152 |
| v9_no_global | cap 1,670 | 1544 / 1509 | 193.067 | 298,081 | 291,307 |
| v9_no_global | cap 1,670 (r1) | 1546 / 1509 | 193.069 | 298,410 | 291,286 |
| v9_no_global | cap 1,670 (r2) | 1547 / 1510 | 192.780 | 298,161 | 291,194 |
| v9_no_global | cap 1,700 (r2) | 1575 / 1545 | 188.840 | 297,452 | 291,721 |
| v9_no_global | cap 1,700 | 1579 / 1548 | 188.324 | 297,441 | 291,519 |
| v9_no_global | determinism 1,700 | 1580 / 1547 | 188.497 | 297,746 | 291,550 |
| v9_no_global | cap 2,000 | 1820 / 1781 | 163.882 | 298,249 | 291,905 |
| v9_no_global | uncapped | 2149 / 2102 | 139.782 | 300,345 | 293,830 |

## Below and above 1.9 GHz

| kernel | slowest-XCD clock below 1.9 GHz | cycles there (slowest XCD) | cycles there (mean XCD) | top clock | cycles at the top (slowest XCD) | top vs below, slowest XCD |
|---|---|---|---|---|---|---|
| gemm_pb | 1102 to 1597 | 295,248 to 299,383 | 301,445 to 312,333 | 1597 | 297,429 | -0.3% |
| gemm_pb_zeros | 1287 to 1805 | 296,495 to 302,229 | 299,688 to 307,293 | 2183 | 325,427 | +8.7% |
| gemm_lp | 1319 to 1855 | 294,055 to 297,789 | 297,361 to 302,358 | 2238 | 311,247 | +5.0% |
| read64 | 1293 to 1605 | 17,241 to 20,011 | 17,932 to 20,426 | 2266 | 26,792 | +35.2% |

## Matched clocks: zeros against random normal, power-bound GEMM

`gemm_pb_zeros` against `gemm_pb` in the same run (same cap). Cycles change at the two runs' own clocks, which under a cap can still differ.

| run | clock MHz var / ref (mean) | slowest XCD var / ref | time % | cycles % (mean) | cycles % (slowest) |
|---|---|---|---|---|---|
| cap 1,400 | 1301 / 1125 | 1287 / 1102 | -14.01 | -0.58 | +0.42 |
| cap 1,670 (r1) | 1553 / 1388 | 1523 / 1346 | -12.18 | -1.72 | -0.59 |
| cap 1,670 (r2) | 1555 / 1388 | 1524 / 1344 | -12.24 | -1.70 | -0.50 |
| cap 1,670 | 1556 / 1395 | 1531 / 1345 | -12.21 | -2.09 | -0.10 |
| cap 1,700 (r1) | 1597 / 1552 | 1569 / 1498 | -4.42 | -1.60 | +0.10 |
| cap 1,700 (r2) | 1605 / 1554 | 1574 / 1500 | -4.65 | -1.52 | +0.01 |
| cap 1,700 | 1603 / 1621 | 1579 / 1565 | +0.03 | -1.12 | +0.93 |
| determinism 1,700 | 1600 / 1625 | 1574 / 1569 | +0.37 | -1.18 | +0.69 |
| uncapped | 2226 / 1670 | 2183 / 1591 | -20.31 | +6.24 | +9.38 |
| cap 2,000 | 1835 / 1671 | 1805 / 1597 | -10.12 | -1.30 | +1.61 |

Under every cap: cycles -2.09 to -0.58% (mean XCD clock), -0.59 to +1.61% (slowest XCD).
Runs whose two clocks are within 30 MHz (lock_sclk1700, lock_det1700): -1.18 to -1.12% (mean), +0.69 to +0.93% (slowest).

## Matched clocks: all global loads deleted against full v9, 4096 x 4096 x 8192

`v9_no_global` against `v9_full` in the same run (same cap). Cycles change at the two runs' own clocks, which under a cap can still differ.

| run | clock MHz var / ref (mean) | slowest XCD var / ref | time % | cycles % (mean) | cycles % (slowest) |
|---|---|---|---|---|---|
| cap 1,400 | 1289 / 1124 | 1265 / 1102 | -14.77 | -2.32 | -2.16 |
| cap 1,670 (r1) | 1546 / 1313 | 1509 / 1276 | -17.11 | -2.45 | -1.98 |
| cap 1,670 (r2) | 1547 / 1314 | 1510 / 1275 | -17.29 | -2.67 | -2.03 |
| cap 1,670 | 1544 / 1320 | 1509 / 1277 | -17.04 | -2.98 | -1.99 |
| cap 1,700 (r2) | 1575 / 1410 | 1545 / 1364 | -14.10 | -4.01 | -2.70 |
| cap 1,700 | 1579 / 1563 | 1548 / 1515 | -5.23 | -4.24 | -3.14 |
| cap 1,700 (r1) | 1431 / 1634 | 1380 / 1580 | +11.40 | -2.42 | -2.70 |
| determinism 1,700 | 1580 / 1641 | 1547 / 1587 | +0.03 | -3.69 | -2.49 |
| uncapped | 2149 / 1673 | 2102 / 1594 | -25.35 | -4.10 | -1.57 |
| cap 2,000 | 1820 / 1674 | 1781 / 1603 | -12.02 | -4.36 | -2.22 |

Under every cap: cycles -4.36 to -2.32% (mean XCD clock), -3.14 to -1.98% (slowest XCD).
Runs whose two clocks are within 30 MHz (lock_sclk1700): -4.24 to -4.24% (mean), -3.14 to -3.14% (slowest).

## Predicting the random-data time from a zeros run

The clock comes from a random-data run; the cycles from zeros, either its own uncapped cycles or its cycles under a cap near the random-data clock.

| clock used | random normal, measured us | zeros uncapped us | zeros' own cycles at the random-data clock | zeros' capped cycles at the random-data clock |
|---|---|---|---|---|
| mean XCD (1666 MHz) | 187.21 | 149.23 | 199.4 | 183.0 (det1700), 183.1 (sclk1700) |
| slowest XCD (1589 MHz) | 187.21 | 149.23 | 204.9 | 188.8 (det1700), 189.1 (sclk1700) |

## A stripped kernel at the real kernel's clock

Full v9 uncapped: 187.25 us. Deleting every global load: -25.4% time uncapped. Under the caps: cycles -4.36 to -2.32% (mean XCD), -3.14 to -1.98% (slowest XCD). Applied to the full kernel's own time: 181.4 to 183.5 us.

## Uncapped fills and ablation (for reference)

| run | condition | clock MHz (mean / slowest) | us | cycles (mean) | cycles (slowest) |
|---|---|---|---|---|---|
| gemm_pb | randn | 1666 / 1589 | 187.207 | 311,935 | 297,519 |
| gemm_pb | zeros | 2227 / 2182 | 149.231 | 332,294 | 325,638 |
| gemm_pb | ones | 2180 / 2130 | 150.729 | 328,561 | 321,052 |
| gemm_pb | trig | 1684 / 1604 | 185.580 | 312,577 | 297,736 |
| gemm_pb | uniform | 1675 / 1601 | 186.045 | 311,706 | 297,931 |
| gemm_pb | hpl | 1673 / 1600 | 186.245 | 311,554 | 298,010 |
| gemm_pb | randn_bf16 | 1771 / 1704 | 175.974 | 311,600 | 299,777 |
| gemm_lp | randn | 2273 / 2237 | 139.403 | 316,869 | 311,793 |
| gemm_lp | zeros | 2379 / 2358 | 135.035 | 321,257 | 318,443 |
| gemm_lp | ones | 2362 / 2337 | 135.774 | 320,638 | 317,311 |
| gemm_lp | trig | 2277 / 2242 | 138.899 | 316,221 | 311,344 |
| gemm_lp | uniform | 2276 / 2240 | 138.942 | 316,182 | 311,176 |
| gemm_lp | hpl | 2273 / 2237 | 138.632 | 315,139 | 310,098 |
| square_pb | full | 1668 / 1600 | 186.666 | 311,363 | 298,589 |
| square_pb | reassembled | 1668 / 1598 | 186.807 | 311,520 | 298,464 |
| square_pb | no_global | 1874 / 1802 | 162.047 | 303,728 | 292,088 |
| square_pb | no_lds | 2131 / 2075 | 152.522 | 324,980 | 316,444 |
| square_pb | mfma_only | 2149 / 2107 | 135.445 | 291,067 | 285,431 |
| square_pb_loop | full | 1709 / 1629 | 184.598 | 315,531 | 300,764 |
| square_pb_loop | loop_no_global | 1916 / 1845 | 160.931 | 308,417 | 296,918 |
| square_pb_loop | loop_mfma_only | 2029 / 1974 | 147.995 | 300,341 | 292,088 |
| square_pb_loop | no_global | 1897 / 1831 | 159.736 | 303,007 | 292,528 |
| square_pb_loop | mfma_only | 2178 / 2137 | 134.051 | 292,016 | 286,511 |
