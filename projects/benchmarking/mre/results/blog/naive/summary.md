# Figure 1, naive use (MI355X)

One fresh process per method, kernel and repeat, each after 60 s of idle. The Triton helpers are called once as shipped; the event loops and the trace time one loop of N launches after one untimed launch; graph replay over rotating copies discards 25 s and reports the next 5 s. Each value: the mean of the repeats, with their range.

## read1m

Spread 561.3%.

| method | runs | mean us | min us | max us | range % of mean | slowest XCD MHz |
|---|---|---|---|---|---|---|
| graph replay (reference) | 3 | 2.267 | 2.258 | 2.278 | 0.87 | 2390 |
| do_bench | 3 | 6.516 | 6.445 | 6.577 | 2.02 | 2381 |
| do_bench_cudagraph | 3 | 1.938 | 1.913 | 1.980 | 3.48 | 2388 |
| do_bench_proton | 3 | 4.232 | 4.184 | 4.296 | 2.63 | 2380 |
| event pair per kernel | 3 | 12.818 | 12.780 | 12.864 | 0.65 | 2396 |
| one event pair, plain loop | 3 | 8.712 | 8.692 | 8.736 | 0.50 | 2396 |
| rocprofv3 kernel trace | 3 | 2.599 | 2.537 | 2.675 | 5.31 | 2396 |

## read64

Spread 43.7%.

| method | runs | mean us | min us | max us | range % of mean | slowest XCD MHz |
|---|---|---|---|---|---|---|
| graph replay (reference) | 3 | 11.762 | 11.744 | 11.778 | 0.28 | 2279 |
| do_bench | 3 | 15.198 | 14.101 | 17.342 | 21.33 | 2370 |
| do_bench_cudagraph | 3 | 10.632 | 10.597 | 10.681 | 0.79 | 2380 |
| do_bench_proton | 3 | 11.656 | 10.985 | 12.771 | 15.32 | 2369 |
| event pair per kernel | 3 | 12.963 | 12.869 | 13.023 | 1.19 | 2377 |
| one event pair, plain loop | 3 | 10.575 | 10.560 | 10.591 | 0.29 | 2381 |
| rocprofv3 kernel trace | 3 | 11.557 | 11.497 | 11.626 | 1.11 | 2380 |

## gemm_pb

Spread 7.4%.

| method | runs | mean us | min us | max us | range % of mean | slowest XCD MHz |
|---|---|---|---|---|---|---|
| graph replay (reference) | 3 | 183.798 | 183.501 | 183.992 | 0.27 | 1632 |
| do_bench | 3 | 196.346 | 195.684 | 197.144 | 0.74 | 2314 |
| do_bench_cudagraph | 3 | 183.219 | 182.829 | 183.444 | 0.34 | 2047 |
| do_bench_proton | 3 | 196.690 | 195.788 | 197.713 | 0.98 | 2316 |
| event pair per kernel | 3 | 187.506 | 187.093 | 188.316 | 0.65 | 1652 |
| one event pair, plain loop | 3 | 185.421 | 184.863 | 185.850 | 0.53 | 1612 |
| rocprofv3 kernel trace | 3 | 185.712 | 183.981 | 188.867 | 2.63 | 1628 |

