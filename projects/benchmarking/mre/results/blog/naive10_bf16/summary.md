# Figure 1, naive use (MI355X)

One fresh process per method, kernel and repeat, each after 60 s of idle. The Triton helpers are called once as shipped; the event loops and the trace time one loop of N launches after one untimed launch; graph replay over rotating copies discards 25 s and reports the next 5 s. Each value: the mean of the repeats. CV = sample SD of the process means divided by their mean.

## gemm_pb_bf16

Spread 9.6%.

| method | runs | mean us | min us | max us | range % of mean | CV % | slowest XCD MHz |
|---|---|---|---|---|---|---|---|
| graph replay (reference) | 10 | 174.483 | 174.339 | 174.599 | 0.15 | 0.05 | 1728 |
| do_bench | 10 | 189.359 | 187.885 | 191.501 | 1.91 | 0.58 | 2322 |
| do_bench_cudagraph | 10 | 172.699 | 172.304 | 173.299 | 0.58 | 0.16 | 2090 |
| do_bench_proton | 10 | 188.829 | 186.033 | 193.663 | 4.04 | 1.36 | 2324 |
| event pair per kernel | 10 | 176.272 | 175.705 | 176.838 | 0.64 | 0.21 | 1758 |
| one event pair, plain loop | 10 | 174.679 | 174.228 | 175.172 | 0.54 | 0.17 | 1711 |
| rocprofv3 kernel trace | 10 | 174.420 | 173.986 | 174.803 | 0.47 | 0.15 | 1723 |

