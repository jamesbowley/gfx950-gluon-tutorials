# The known-change test (MI355X)

Each method timed each kernel and a version with 31/32 of its work (same kernel, code path and grid), in alternating fresh processes, each after the Figure 1 idle. The 1 MiB read's partner is the same kernel: the control. Change: partner mean / base mean - 1; interval: Welch t on the process means. Right way: the share of same-repeat pairs in which the partner reports less time.

## read1m against read1m_same (expected +0.000%)

| method | pairs | base us | partner us | change % ± 95% pp | partner faster |
|---|---|---|---|---|---|
| graph replay (reference) | 10 | 2.260 | 2.267 | +0.33 ±0.70 | 40% |
| do_bench | 10 | 6.738 | 6.755 | +0.26 ±1.30 | 40% |
| do_bench_cudagraph | 10 | 1.960 | 1.960 | +0.04 ±1.41 | 40% |
| do_bench_proton | 10 | 4.413 | 4.420 | +0.16 ±1.24 | 60% |
| event pair per kernel | 10 | 12.531 | 12.383 | -1.18 ±2.87 | 40% |
| one event pair, plain loop | 10 | 8.530 | 8.542 | +0.14 ±1.24 | 70% |
| rocprofv3 kernel trace | 10 | 2.028 | 2.087 | +2.93 ±7.31 | 60% |

## read64 against read64_less (expected -3.125%)

| method | pairs | base us | partner us | change % ± 95% pp | partner faster |
|---|---|---|---|---|---|
| graph replay (reference) | 10 | 11.742 | 11.582 | -1.36 ±0.27 | 100% |
| do_bench | 10 | 14.402 | 16.641 | +15.54 ±12.88 | 30% |
| do_bench_cudagraph | 10 | 10.574 | 10.275 | -2.83 ±0.44 | 100% |
| do_bench_proton | 10 | 11.466 | 14.542 | +26.83 ±17.92 | 20% |
| event pair per kernel | 10 | 12.720 | 12.546 | -1.37 ±1.19 | 80% |
| one event pair, plain loop | 10 | 10.598 | 10.308 | -2.74 ±0.39 | 100% |
| rocprofv3 kernel trace | 10 | 10.769 | 9.875 | -8.31 ±4.01 | 100% |

## glm5_direct against glm5_direct_less (expected -3.125%)

| method | pairs | base us | partner us | change % ± 95% pp | partner faster |
|---|---|---|---|---|---|
| graph replay (reference) | 10 | 7.374 | 7.160 | -2.90 ±0.14 | 100% |
| do_bench | 10 | 12.220 | 11.783 | -3.58 ±0.95 | 100% |
| do_bench_cudagraph | 10 | 5.904 | 5.457 | -7.57 ±0.09 | 100% |
| do_bench_proton | 10 | 9.142 | 8.870 | -2.98 ±0.82 | 100% |
| event pair per kernel | 10 | 10.097 | 10.060 | -0.37 ±2.11 | 60% |
| one event pair, plain loop | 10 | 5.994 | 5.892 | -1.70 ±0.82 | 100% |
| rocprofv3 kernel trace | 10 | 6.382 | 6.047 | -5.25 ±3.23 | 90% |

## gemm_pb_bf16 against gemm_pb_bf16_less (expected -3.125%)

| method | pairs | base us | partner us | change % ± 95% pp | partner faster |
|---|---|---|---|---|---|
| graph replay (reference) | 10 | 174.438 | 170.042 | -2.52 ±0.07 | 100% |
| do_bench | 10 | 189.699 | 188.101 | -0.84 ±1.02 | 60% |
| do_bench_cudagraph | 10 | 172.804 | 168.046 | -2.75 ±0.15 | 100% |
| do_bench_proton | 10 | 188.540 | 187.546 | -0.53 ±0.91 | 80% |
| event pair per kernel | 10 | 176.302 | 171.705 | -2.61 ±0.14 | 100% |
| one event pair, plain loop | 10 | 174.682 | 169.650 | -2.88 ±0.19 | 100% |
| rocprofv3 kernel trace | 10 | 175.116 | 169.748 | -3.07 ±0.53 | 100% |

