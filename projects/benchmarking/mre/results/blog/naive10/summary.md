# Figure 1, naive use (MI355X)

One fresh process per method, kernel and repeat, each after 60 s of idle. The Triton helpers are called once as shipped; the event loops and the trace time one loop of N launches after one untimed launch; graph replay over rotating copies discards 25 s and reports the next 5 s. Each value: the mean of the repeats. CV = sample SD of the process means divided by their mean.

GLM-5: BF16 64×4096×2048, compiled FlyDSL dispatch bound once before timing; the rotating graph captures the wrapper outside the timed replays.

## read1m

Spread 538.1%.

| method | runs | mean us | min us | max us | range % of mean | CV % | slowest XCD MHz |
|---|---|---|---|---|---|---|---|
| graph replay (reference) | 10 | 2.258 | 2.237 | 2.280 | 1.88 | 0.62 | 2390 |
| do_bench | 10 | 6.732 | 6.636 | 6.926 | 4.30 | 1.33 | 2383 |
| do_bench_cudagraph | 10 | 1.958 | 1.913 | 1.994 | 4.12 | 1.71 | 2389 |
| do_bench_proton | 10 | 4.379 | 4.258 | 4.494 | 5.40 | 2.02 | 2380 |
| event pair per kernel | 10 | 12.497 | 12.287 | 12.640 | 2.83 | 0.92 | 2395 |
| one event pair, plain loop | 10 | 8.461 | 8.380 | 8.520 | 1.65 | 0.46 | 2395 |
| rocprofv3 kernel trace | 10 | 2.117 | 1.977 | 2.751 | 36.55 | 10.80 | 2394 |

## read64

Spread 35.7%.

| method | runs | mean us | min us | max us | range % of mean | CV % | slowest XCD MHz |
|---|---|---|---|---|---|---|---|
| graph replay (reference) | 10 | 11.780 | 11.740 | 11.814 | 0.62 | 0.19 | 2288 |
| do_bench | 10 | 14.364 | 13.754 | 14.647 | 6.22 | 1.99 | 2371 |
| do_bench_cudagraph | 10 | 10.583 | 10.552 | 10.603 | 0.47 | 0.14 | 2381 |
| do_bench_proton | 10 | 11.620 | 11.113 | 12.336 | 10.53 | 3.39 | 2371 |
| event pair per kernel | 10 | 12.932 | 12.417 | 14.361 | 15.03 | 5.08 | 2378 |
| one event pair, plain loop | 10 | 10.617 | 10.583 | 10.745 | 1.52 | 0.47 | 2379 |
| rocprofv3 kernel trace | 10 | 10.665 | 10.285 | 11.456 | 10.98 | 3.95 | 2379 |

## gemm_pb

Spread 7.8%.

| method | runs | mean us | min us | max us | range % of mean | CV % | slowest XCD MHz |
|---|---|---|---|---|---|---|---|
| graph replay (reference) | 10 | 183.623 | 183.311 | 183.811 | 0.27 | 0.08 | 1632 |
| do_bench | 10 | 197.875 | 196.331 | 199.367 | 1.53 | 0.59 | 2316 |
| do_bench_cudagraph | 10 | 183.588 | 182.432 | 185.480 | 1.66 | 0.43 | 2049 |
| do_bench_proton | 10 | 196.551 | 193.278 | 199.775 | 3.31 | 1.17 | 2319 |
| event pair per kernel | 10 | 187.417 | 186.604 | 187.856 | 0.67 | 0.21 | 1655 |
| one event pair, plain loop | 10 | 184.810 | 184.002 | 185.393 | 0.75 | 0.23 | 1618 |
| rocprofv3 kernel trace | 10 | 184.710 | 184.198 | 185.510 | 0.71 | 0.22 | 1630 |

## glm5_direct

Spread 105.9%.

| method | runs | mean us | min us | max us | range % of mean | CV % | slowest XCD MHz |
|---|---|---|---|---|---|---|---|
| graph replay (reference) | 10 | 7.390 | 7.382 | 7.396 | 0.19 | 0.06 | 2379 |
| do_bench | 10 | 12.157 | 11.995 | 12.379 | 3.17 | 1.20 | 1877 |
| do_bench_cudagraph | 10 | 5.905 | 5.899 | 5.916 | 0.28 | 0.10 | 2362 |
| do_bench_proton | 10 | 9.266 | 9.074 | 9.425 | 3.79 | 1.64 | 1936 |
| event pair per kernel | 10 | 10.062 | 9.814 | 10.258 | 4.41 | 1.62 | 2371 |
| one event pair, plain loop | 10 | 6.020 | 5.989 | 6.248 | 4.30 | 1.33 | 2373 |
| rocprofv3 kernel trace | 10 | 6.301 | 6.102 | 6.487 | 6.10 | 2.17 | 2372 |

