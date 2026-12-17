# The same kernel, timed the ways people do it (MI355X)

Every method but graph times one set of inputs, the way it ships. Quick mode: three processes per kernel (main, proton, trace), each with graph replay as a paired baseline. 'us' is each method's own time; 'graph in its process' is that process's graph time. 'common us', which the quick figure uses, is the main process's graph time times the method's paired ratio in its own process, because each quick process's mix sets its own state (the skinny GEMM's graph reads 7% slower in its two-condition processes). The exception is do_bench_proton, shown at its own time ('own'): a configured Proton slows every dispatch of its process, the graph's included, so its ratio is not usable. The --full runs, one process per method, are the clean comparison. trace: the kernel trace's mean duration of the traced dispatches; its event time (the loop's events) is listed too. 'whole run': for events_each, the loop's outer event pair divided by its launches, against the mean of the per-kernel pairs.

Proton on HIP (Triton bbe38e5742, ROCm 7.14) needs ROCR_VISIBLE_DEVICES instead of HIP_VISIBLE_DEVICES, and a Proton session started before the first GPU call; otherwise rocprofiler_force_configure fails (error 16).

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## read1m

1 MiB read (launch-bound).

Spread between methods: 555.1% (median 3.554 us).

| method | process | loop launches | us | graph in its process us | vs that graph % (95%) | common us | vs median % | clock MHz | socket W | PPT | whole run vs per kernel % | trace gap us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| graph replay (reference) | main |  | 2.266 | 2.266 | baseline | 2.266 | -36.3 | 2391 | 415 | 0.00 |  |  |
| do_bench | main |  | 6.679 | 2.266 | +194.82 (0.40) | 6.679 | +87.9 | 2357 | 672 | 0.00 |  |  |
| do_bench_cudagraph | main |  | 1.987 | 2.266 | -12.29 (0.05) | 1.987 | -44.1 | 2390 | 338 | 0.00 |  |  |
| do_bench_proton | proton |  | 3.554 | 16.633 | -78.63 (0.34) | 3.554 (own) | +0.0 | 2378 | 544 | 0.00 |  |  |
| event pair per kernel | main | 44237 | 13.018 | 2.266 | +474.58 (3.48) | 13.018 | +266.3 | 2394 | 305 | 0.00 | +37.5 |  |
| one event pair, plain loop | main | 44237 | 9.103 | 2.266 | +301.77 (4.00) | 9.103 | +156.1 | 2392 | 312 | 0.00 |  |  |
| rocprofv3 kernel trace | trace | 43869 | 1.999 (events 14.438) | 2.275 | -12.15 (NaN) | 1.990 | -44.0 | 2390 | 307 | 0.00 |  | 11.2 |

## read64

64 MiB read.

Spread between methods: 37.2% (median 11.219 us).

| method | process | loop launches | us | graph in its process us | vs that graph % (95%) | common us | vs median % | clock MHz | socket W | PPT | whole run vs per kernel % | trace gap us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| graph replay (reference) | main |  | 11.794 | 11.794 | baseline | 11.794 | +5.1 | 2334 | 1000 | 0.00 |  |  |
| do_bench | main |  | 14.369 | 11.794 | +21.84 (0.83) | 14.369 | +28.1 | 2195 | 756 | 0.00 |  |  |
| do_bench_cudagraph | main |  | 10.604 | 11.794 | -10.09 (0.16) | 10.604 | -5.5 | 2392 | 677 | 0.00 |  |  |
| do_bench_proton | proton |  | 11.219 | 17.502 | -35.90 (0.09) | 11.219 (own) | +0.0 | 2239 | 671 | 0.00 |  |  |
| event pair per kernel | main | 8455 | 12.472 | 11.794 | +5.75 (0.21) | 12.472 | +11.2 | 2390 | 560 | 0.00 | +44.3 |  |
| one event pair, plain loop | main | 8455 | 10.598 | 11.794 | -10.14 (0.28) | 10.598 | -5.5 | 2392 | 716 | 0.00 |  |  |
| rocprofv3 kernel trace | trace | 8483 | 10.453 (events 14.945) | 11.773 | -11.21 (NaN) | 10.472 | -6.7 | 2389 | 595 | 0.00 |  | 3.9 |

## skinny64

GEMM M=64, N=65536, K=8192, 64x256 tile.

Spread between methods: 29.8% (median 185.065 us).

| method | process | loop launches | us | graph in its process us | vs that graph % (95%) | common us | vs median % | clock MHz | socket W | PPT | whole run vs per kernel % | trace gap us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| graph replay (reference) | main |  | 185.065 | 185.065 | baseline | 185.065 | +0.0 | 2367 | 1366 | 0.48 |  |  |
| do_bench | main |  | 224.454 | 185.065 | +21.28 (0.06) | 224.454 | +21.3 | 2290 | 1165 | 0.12 |  |  |
| do_bench_cudagraph | main |  | 184.552 | 185.065 | -0.28 (0.04) | 184.552 | -0.3 | 2355 | 1351 | 0.52 |  |  |
| do_bench_proton | proton |  | 238.082 | 199.320 | +19.45 (0.21) | 238.082 (own) | +28.6 | 2286 | 1106 | 0.12 |  |  |
| event pair per kernel | main | 501 | 185.535 | 185.065 | +0.25 (0.02) | 185.535 | +0.3 | 2365 | 1316 | 0.34 | +2.9 |  |
| one event pair, plain loop | main | 501 | 183.532 | 185.065 | -0.83 (0.06) | 183.532 | -0.8 | 2363 | 1369 | 0.53 |  |  |
| rocprofv3 kernel trace | trace | 501 | 197.840 (events 198.397) | 199.556 | -0.86 (NaN) | 183.473 | -0.9 | 2382 | 1305 | 0.18 |  | 0.0 |

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

Spread between methods: 4.3% (median 179.203 us).

| method | process | loop launches | us | graph in its process us | vs that graph % (95%) | common us | vs median % | clock MHz | socket W | PPT | whole run vs per kernel % | trace gap us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| graph replay (reference) | main |  | 186.277 | 186.277 | baseline | 186.277 | +3.9 | 1691 | 1401 | 1.00 |  |  |
| do_bench | main |  | 184.091 | 186.277 | -1.17 (0.15) | 184.091 | +2.7 | 1815 | 1363 | 0.92 |  |  |
| do_bench_cudagraph | main |  | 179.086 | 186.277 | -3.86 (0.14) | 179.086 | -0.1 | 1743 | 1386 | 0.98 |  |  |
| do_bench_proton | proton |  | 185.294 | 186.094 | -0.43 (0.34) | 185.294 (own) | +3.4 | 1819 | 1298 | 0.89 |  |  |
| event pair per kernel | main | 527 | 179.175 | 186.277 | -3.81 (0.03) | 179.175 | -0.0 | 1781 | 1373 | 0.98 | +3.1 |  |
| one event pair, plain loop | main | 527 | 178.627 | 186.277 | -4.11 (0.14) | 178.627 | -0.3 | 1742 | 1401 | 1.00 |  |  |
| rocprofv3 kernel trace | trace | 532 | 179.061 (events 179.852) | 186.129 | -3.80 (NaN) | 179.203 | +0.0 | 1740 | 1395 | 0.99 |  | 0.0 |

![tools](fig_tools.png)

