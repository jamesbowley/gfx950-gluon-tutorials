# Figure 1, naive use (MI355X)

One fresh process per method, kernel and repeat, each after 60 s of idle. The Triton helpers are called once as shipped; the event loops and the trace time one loop of N launches after one untimed launch; graph replay over rotating copies discards 25 s and reports the next 5 s. Each value: the mean of the repeats. CV = sample SD of the process means divided by their mean.

## skinny64_bf16

Spread 22.4%.

| method | runs | mean us | min us | max us | range % of mean | CV % | slowest XCD MHz |
|---|---|---|---|---|---|---|---|
| graph replay (reference) | 10 | 200.281 | 200.114 | 200.417 | 0.15 | 0.06 | 2376 |
| do_bench | 10 | 227.849 | 226.797 | 228.501 | 0.75 | 0.23 | 2359 |
| do_bench_cudagraph | 10 | 200.157 | 199.059 | 200.922 | 0.93 | 0.26 | 2363 |
| do_bench_proton | 10 | 224.778 | 223.829 | 226.514 | 1.19 | 0.34 | 2357 |
| event pair per kernel | 10 | 188.097 | 187.681 | 188.940 | 0.67 | 0.21 | 2287 |
| one event pair, plain loop | 10 | 186.308 | 185.867 | 187.345 | 0.79 | 0.23 | 2259 |
| rocprofv3 kernel trace | 10 | 186.174 | 185.723 | 187.666 | 1.04 | 0.32 | 2264 |

