# The same kernel, timed the ways people do it (MI355X)

Every method but graph times one set of inputs, the way it ships. Quick mode: three processes per kernel (main, proton, trace), each with graph replay as a paired baseline. 'us' is each method's own time; 'graph in its process' is that process's graph time. 'common us', which the quick figure uses, is the main process's graph time times the method's paired ratio in its own process, because each quick process's mix sets its own state (the skinny GEMM's graph reads 7% slower in its two-condition processes). The exception is do_bench_proton, shown at its own time ('own'): a configured Proton slows every dispatch of its process, the graph's included, so its ratio is not usable. The --full runs, one process per method, are the clean comparison. trace: the kernel trace's mean duration of the traced dispatches; its event time (the loop's events) is listed too. 'whole run': for events_each, the loop's outer event pair divided by its launches, against the mean of the per-kernel pairs.

Proton on HIP (Triton bbe38e5742, ROCm 7.14) needs ROCR_VISIBLE_DEVICES instead of HIP_VISIBLE_DEVICES, and a Proton session started before the first GPU call; otherwise rocprofiler_force_configure fails (error 16).

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## read1m

1 MiB read (launch-bound).

Spread between methods: 670.9% (median 3.479 us).

| method | process | loop launches | us | graph in its process us | vs that graph % (95%) | common us | vs median % | clock MHz | socket W | PPT | whole run vs per kernel % | trace gap us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| graph replay (reference) | main |  | 2.220 | 2.220 | baseline | 2.220 | -36.2 | 2387 | 421 | 0.00 |  |  |
| do_bench | main |  | 6.535 | 2.220 | +194.36 (1.07) | 6.535 | +87.9 | 2348 | 665 | 0.00 |  |  |
| do_bench_cudagraph | main |  | 1.887 | 2.220 | -15.02 (0.28) | 1.887 | -45.8 | 2382 | 338 | 0.00 |  |  |
| do_bench_proton | proton |  | 3.479 | 16.640 | -79.09 (0.12) | 3.479 (own) | +0.0 | 2367 | 545 | 0.00 |  |  |
| event pair per kernel | main | 44913 | 14.546 | 2.220 | +555.14 (23.33) | 14.546 | +318.1 | 2383 | 305 | 0.00 | +33.7 |  |
| one event pair, plain loop | main | 44913 | 9.381 | 2.220 | +322.52 (17.81) | 9.381 | +169.7 | 2381 | 314 | 0.00 |  |  |
| rocprofv3 kernel trace | trace | 44633 | 2.150 (events 16.526) | 2.236 | -3.83 (NaN) | 2.135 | -38.6 | 2380 | 306 | 0.00 |  | 11.6 |

## read64

64 MiB read.

Spread between methods: 39.9% (median 11.108 us).

| method | process | loop launches | us | graph in its process us | vs that graph % (95%) | common us | vs median % | clock MHz | socket W | PPT | whole run vs per kernel % | trace gap us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| graph replay (reference) | main |  | 11.790 | 11.790 | baseline | 11.790 | +6.1 | 2311 | 1012 | 0.00 |  |  |
| do_bench | main |  | 14.785 | 11.790 | +25.40 (0.50) | 14.785 | +33.1 | 2183 | 752 | 0.00 |  |  |
| do_bench_cudagraph | main |  | 10.565 | 11.790 | -10.39 (0.26) | 10.565 | -4.9 | 2391 | 684 | 0.00 |  |  |
| do_bench_proton | proton |  | 11.108 | 19.820 | -43.96 (0.20) | 11.108 (own) | +0.0 | 2234 | 657 | 0.00 |  |  |
| event pair per kernel | main | 8486 | 12.466 | 11.790 | +5.74 (0.72) | 12.466 | +12.2 | 2390 | 543 | 0.00 | +43.0 |  |
| one event pair, plain loop | main | 8486 | 10.594 | 11.790 | -10.14 (0.46) | 10.594 | -4.6 | 2390 | 721 | 0.00 |  |  |
| rocprofv3 kernel trace | trace | 8507 | 10.813 (events 15.975) | 11.742 | -7.91 (NaN) | 10.857 | -2.3 | 2389 | 579 | 0.00 |  | 3.7 |

## skinny64

GEMM M=64, N=65536, K=8192, 64x256 tile.

Spread between methods: 28.5% (median 185.058 us).

| method | process | loop launches | us | graph in its process us | vs that graph % (95%) | common us | vs median % | clock MHz | socket W | PPT | whole run vs per kernel % | trace gap us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| graph replay (reference) | main |  | 185.320 | 185.320 | baseline | 185.320 | +0.1 | 2357 | 1381 | 0.66 |  |  |
| do_bench | main |  | 224.173 | 185.320 | +20.97 (0.05) | 224.173 | +21.1 | 2266 | 1174 | 0.13 |  |  |
| do_bench_cudagraph | main |  | 184.152 | 185.320 | -0.63 (0.02) | 184.152 | -0.5 | 2343 | 1366 | 0.70 |  |  |
| do_bench_proton | proton |  | 235.463 | 198.686 | +18.51 (0.11) | 235.463 (own) | +27.2 | 2250 | 1108 | 0.13 |  |  |
| event pair per kernel | main | 501 | 185.058 | 185.320 | -0.14 (0.05) | 185.058 | +0.0 | 2361 | 1338 | 0.47 | +2.9 |  |
| one event pair, plain loop | main | 501 | 183.253 | 185.320 | -1.12 (0.07) | 183.253 | -1.0 | 2351 | 1383 | 0.69 |  |  |
| rocprofv3 kernel trace | trace | 502 | 197.496 (events 198.254) | 199.346 | -0.93 (NaN) | 183.600 | -0.8 | 2380 | 1322 | 0.26 |  | 0.0 |

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

Spread between methods: 6.0% (median 177.938 us).

| method | process | loop launches | us | graph in its process us | vs that graph % (95%) | common us | vs median % | clock MHz | socket W | PPT | whole run vs per kernel % | trace gap us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| graph replay (reference) | main |  | 187.815 | 187.815 | baseline | 187.815 | +5.6 | 1662 | 1401 | 1.00 |  |  |
| do_bench | main |  | 185.360 | 187.815 | -1.31 (0.25) | 185.360 | +4.2 | 1798 | 1373 | 0.94 |  |  |
| do_bench_cudagraph | main |  | 177.938 | 187.815 | -5.26 (0.10) | 177.938 | +0.0 | 1698 | 1391 | 0.99 |  |  |
| do_bench_proton | proton |  | 184.041 | 187.685 | -1.94 (0.21) | 184.041 (own) | +3.4 | 1781 | 1306 | 0.93 |  |  |
| event pair per kernel | main | 537 | 177.141 | 187.815 | -5.68 (0.09) | 177.141 | -0.4 | 1723 | 1392 | 0.99 | +3.4 |  |
| one event pair, plain loop | main | 537 | 177.778 | 187.815 | -5.34 (0.13) | 177.778 | -0.1 | 1695 | 1401 | 1.00 |  |  |
| rocprofv3 kernel trace | trace | 540 | 177.310 (events 178.156) | 187.637 | -5.50 (NaN) | 177.479 | -0.3 | 1697 | 1401 | 1.00 |  | 0.0 |

![tools](fig_tools.png)

## read1m, --full (one process per method and repeat)

| method | runs | us | SD between runs % | vs graph % (95%) | verdict |
|---|---|---|---|---|---|
| graph replay (reference) | 3 | 2.230 | 0.498 | baseline |  |
| do_bench | 3 | 6.604 | 1.138 | +196.14 (+188.01 to +204.27) | changed |
| do_bench_cudagraph | 3 | 1.921 | 1.210 | -13.87 (-16.05 to -11.69) | changed |
| do_bench_proton | 3 | 3.413 | 2.022 | +53.05 (+45.62 to +60.48) | changed |
| event pair per kernel | 3 | 12.756 | 0.798 | +472.00 (+460.84 to +483.16) | changed |
| one event pair, plain loop | 3 | 8.927 | 0.305 | +300.32 (+297.70 to +302.94) | changed |
| rocprofv3 kernel trace | 3 | 2.650 | 1.853 | +18.83 (+13.69 to +23.98) | changed |

Event pair per kernel, whole loop against the per-kernel times: +38.6% (mean of 3 runs).

## read64, --full (one process per method and repeat)

| method | runs | us | SD between runs % | vs graph % (95%) | verdict |
|---|---|---|---|---|---|
| graph replay (reference) | 3 | 11.746 | 0.080 | baseline |  |
| do_bench | 3 | 14.434 | 0.617 | +22.89 (+21.03 to +24.74) | changed |
| do_bench_cudagraph | 3 | 10.555 | 0.204 | -10.14 (-10.53 to -9.75) | changed |
| do_bench_proton | 3 | 11.293 | 0.681 | -3.86 (-5.45 to -2.27) | changed |
| event pair per kernel | 3 | 12.518 | 0.662 | +6.58 (+4.86 to +8.30) | changed |
| one event pair, plain loop | 3 | 10.567 | 0.100 | -10.04 (-10.23 to -9.85) | changed |
| rocprofv3 kernel trace | 3 | 11.529 | 1.548 | -1.84 (-5.60 to +1.91) | undetermined |

Event pair per kernel, whole loop against the per-kernel times: +43.2% (mean of 3 runs).

## skinny64, --full (one process per method and repeat)

| method | runs | us | SD between runs % | vs graph % (95%) | verdict |
|---|---|---|---|---|---|
| graph replay (reference) | 3 | 200.371 | 0.248 | baseline |  |
| do_bench | 3 | 241.831 | 0.149 | +20.69 (+20.18 to +21.20) | changed |
| do_bench_cudagraph | 3 | 187.057 | 0.331 | -6.64 (-7.29 to -6.00) | changed |
| do_bench_proton | 3 | 239.005 | 0.344 | +19.28 (+18.44 to +20.12) | changed |
| event pair per kernel | 3 | 202.246 | 0.077 | +0.94 (+0.38 to +1.49) | changed |
| one event pair, plain loop | 3 | 199.882 | 0.189 | -0.24 (-0.76 to +0.27) | undetermined |
| rocprofv3 kernel trace | 3 | 199.944 | 0.206 | -0.21 (-0.74 to +0.31) | undetermined |

Event pair per kernel, whole loop against the per-kernel times: +2.7% (mean of 3 runs).

## gemm_pb, --full (one process per method and repeat)

| method | runs | us | SD between runs % | vs graph % (95%) | verdict |
|---|---|---|---|---|---|
| graph replay (reference) | 3 | 185.046 | 0.060 | baseline |  |
| do_bench | 3 | 182.595 | 0.241 | -1.32 (-1.87 to -0.78) | changed |
| do_bench_cudagraph | 3 | 175.237 | 0.089 | -5.30 (-5.47 to -5.13) | changed |
| do_bench_proton | 3 | 181.487 | 0.071 | -1.92 (-2.07 to -1.77) | changed |
| event pair per kernel | 3 | 176.867 | 0.053 | -4.42 (-4.55 to -4.29) | changed |
| one event pair, plain loop | 3 | 175.423 | 0.405 | -5.20 (-6.12 to -4.28) | changed |
| rocprofv3 kernel trace | 3 | 175.823 | 0.246 | -4.98 (-5.52 to -4.45) | changed |

Event pair per kernel, whole loop against the per-kernel times: +3.1% (mean of 3 runs).

![tools, full mode](fig_tools_full.png)

