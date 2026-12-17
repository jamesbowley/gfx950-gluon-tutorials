# The power limit from cold and after an idle gap (gemm_pb, `power_limit.py`)

Power: 1 ms windows of the firmware's socket energy counter; smoothed: its `SocketPower` (a 0.99/0.01 per-tick average, ~100 ms); limiter: the fraction of firmware ticks at the PPT limit (`PptResidencyAcc`). Throughput: 275 GFLOP per dispatch over the time per dispatch, against the reference of the same graph size (cold: the fine graphs at the end of the run and the full graph's last 60 s; gap: the fine graphs in the last second before the gap and the full graph's last 5 s before them), as % faster. Time lost: the dispatches' time over the reference, summed (the idle gap itself is not counted).

## After an idle gap

Mean over the runs of each gap (min to max in brackets for the time lost). Measured idle: the GPU's time between the last heating replay's end event and the event after the sleep. Limiter off: 1 ms windows inside the gap with no tick at the limit.

| gap | measured idle (ms) | limiter off (ms) | socket C | idle clock, each run (MHz) | limiter on after (ms) | clock start / lowest (MHz) | lowest at (ms) | first replay us/dispatch | 0-5 ms % | 5-20 ms % | 20-100 ms % | 100-1000 ms % | time lost, first 100 ms (ms) | time lost, first 1 s (ms) | runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 ms | 1.08 | 1 | 65.3 | NaN, NaN, NaN | 1.8 (3 of 3 on at the start) | 1851 / 1569 | 11 | 185.4 | +0.0 | -0.3 | -0.2 | -0.0 | +0.22 (-0.62 to +0.85) | +0.63 (-1.26 to +1.97) | 3 |
| 60 s | 60000.21 | 59997 | 39.3 | 1411, 1411, 1411 | 2.0 | 1640 / 1190 | 5 | 262.5 | -19.3 | -10.3 | +0.6 | +1.4 | +2.02 (+1.60 to +2.31) | -10.77 (-12.94 to -7.99) | 3 |

## What predicts the slowdown

R^2 of a straight line through every run (idle gaps of up to 1 s, filled gaps, cold starts), for each predictor: the mean power over the last 5, 10 or 20 ms before the restart, and the clock just before it (the idle clock, the fill's clock, or the steady clock with no gap).

| predictor | 0-5 ms % | 5-20 ms % | time lost, first 100 ms |
|---|---|---|---|
| mean power, last 5 ms | 0.20 | 0.04 | 0.53 |
| mean power, last 10 ms | 0.12 | 0.01 | 0.43 |
| mean power, last 20 ms | 0.31 | 0.11 | 0.65 |
| clock just before | 0.20 | 0.42 | 0.01 |

## Above the limit?

Per phase (s since the first measured dispatch; gap runs: since the probe's): mean of the 1 ms windows, the largest 1 ms window, the share of windows above the limit, the largest 28 ms and 100 ms rolling means, the largest smoothed value, and the fraction of ticks at the limit.

| run | phase | limit W | mean W | max 1 ms W | 1 ms windows above % | max 28 ms W | max 100 ms W | max smoothed W | limiter |
|---|---|---|---|---|---|---|---|---|---|
| gap0.001_r0 | heat, last 10 s | 1400 | 1401 | 1601 | 53.2 | 1414 | 1405 | 1402 | 1.00 |
| gap0.001_r0 | 0-20 ms | 1400 | 1337 | 1496 | 40.0 | 1374 | 1394 | 1392 | 0.90 |
| gap0.001_r0 | 20-100 ms | 1400 | 1400 | 1554 | 56.2 | 1412 | 1390 | 1395 | 1.00 |
| gap0.001_r0 | 0.1-1 s | 1400 | 1401 | 1564 | 52.9 | 1411 | 1404 | 1402 | 1.00 |
| gap0.001_r0 | 1 s-end | 1400 | 1401 | 1606 | 52.6 | 1413 | 1404 | 1402 | 1.00 |
| gap0.001_r1 | heat, last 10 s | 1400 | 1401 | 1615 | 54.2 | 1414 | 1405 | 1402 | 1.00 |
| gap0.001_r1 | 0-20 ms | 1400 | 1371 | 1613 | 60.0 | 1383 | 1395 | 1395 | 0.95 |
| gap0.001_r1 | 20-100 ms | 1400 | 1399 | 1572 | 48.8 | 1414 | 1396 | 1399 | 1.00 |
| gap0.001_r1 | 0.1-1 s | 1400 | 1401 | 1575 | 53.4 | 1411 | 1404 | 1402 | 1.00 |
| gap0.001_r1 | 1 s-end | 1400 | 1401 | 1602 | 53.7 | 1413 | 1405 | 1402 | 1.00 |
| gap0.001_r2 | heat, last 10 s | 1400 | 1401 | 1591 | 54.0 | 1428 | 1410 | 1407 | 1.00 |
| gap0.001_r2 | 0-20 ms | 1400 | 1382 | 1703 | 40.0 | 1376 | 1395 | 1395 | 0.95 |
| gap0.001_r2 | 20-100 ms | 1400 | 1401 | 1567 | 51.2 | 1408 | 1397 | 1397 | 1.00 |
| gap0.001_r2 | 0.1-1 s | 1400 | 1401 | 1562 | 52.3 | 1412 | 1404 | 1402 | 1.00 |
| gap0.001_r2 | 1 s-end | 1400 | 1401 | 1585 | 53.0 | 1412 | 1404 | 1402 | 1.00 |
| gap60_r0 | heat, last 10 s | 1400 | 1401 | 1586 | 53.7 | 1416 | 1405 | 1402 | 1.00 |
| gap60_r0 | 0-20 ms | 1400 | 1118 | 1381 | 0.0 | 865 | 409 | 393 | 0.95 |
| gap60_r0 | 20-100 ms | 1400 | 1382 | 1563 | 46.2 | 1406 | 1329 | 942 | 1.00 |
| gap60_r0 | 0.1-1 s | 1400 | 1401 | 1575 | 55.6 | 1411 | 1404 | 1401 | 1.00 |
| gap60_r0 | 1 s-end | 1400 | 1401 | 1565 | 52.6 | 1415 | 1404 | 1402 | 1.00 |
| gap60_r1 | heat, last 10 s | 1400 | 1401 | 1594 | 54.1 | 1418 | 1405 | 1402 | 1.00 |
| gap60_r1 | 0-20 ms | 1400 | 1121 | 1383 | 0.0 | 866 | 410 | 395 | 0.95 |
| gap60_r1 | 20-100 ms | 1400 | 1389 | 1508 | 48.8 | 1406 | 1335 | 946 | 1.00 |
| gap60_r1 | 0.1-1 s | 1400 | 1401 | 1542 | 55.6 | 1410 | 1403 | 1401 | 1.00 |
| gap60_r1 | 1 s-end | 1400 | 1401 | 1574 | 55.3 | 1415 | 1404 | 1402 | 1.00 |
| gap60_r2 | heat, last 10 s | 1400 | 1401 | 1596 | 54.6 | 1418 | 1405 | 1402 | 1.00 |
| gap60_r2 | 0-20 ms | 1400 | 1094 | 1394 | 0.0 | 847 | 404 | 389 | 0.90 |
| gap60_r2 | 20-100 ms | 1400 | 1379 | 1535 | 46.2 | 1405 | 1322 | 939 | 1.00 |
| gap60_r2 | 0.1-1 s | 1400 | 1401 | 1554 | 54.7 | 1410 | 1404 | 1401 | 1.00 |
| gap60_r2 | 1 s-end | 1400 | 1401 | 1567 | 53.5 | 1413 | 1404 | 1402 | 1.00 |
