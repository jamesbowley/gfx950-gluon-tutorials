# The same kernel, timed the ways people do it (MI355X)

Every method but graph times one set of inputs, the way it ships. Quick mode: three processes per kernel (main, proton, trace), each with graph replay as a paired baseline. 'us' is each method's own time; 'graph in its process' is that process's graph time. 'common us', which the quick figure uses, is the main process's graph time times the method's paired ratio in its own process, because each quick process's mix sets its own state (the skinny GEMM's graph reads 7% slower in its two-condition processes). The exception is do_bench_proton, shown at its own time ('own'): a configured Proton slows every dispatch of its process, the graph's included, so its ratio is not usable. The --full runs, one process per method, are the clean comparison. trace: the kernel trace's mean duration of the traced dispatches; its event time (the loop's events) is listed too. 'whole run': for events_each, the loop's outer event pair divided by its launches, against the mean of the per-kernel pairs.

Proton on HIP (Triton bbe38e5742, ROCm 7.14) needs ROCR_VISIBLE_DEVICES instead of HIP_VISIBLE_DEVICES, and a Proton session started before the first GPU call; otherwise rocprofiler_force_configure fails (error 16).

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## glm5_direct, --full (one process per method and repeat)

| method | runs | us | SD between runs % | vs graph % (95%) | verdict |
|---|---|---|---|---|---|
| graph replay (reference) | 3 | 7.389 | 0.212 | baseline |  |
| do_bench | 3 | 9.621 | 0.346 | +30.21 (+29.27 to +31.16) | changed |
| do_bench_cudagraph | 3 | 5.898 | 0.096 | -20.17 (-20.64 to -19.71) | changed |
| do_bench_proton | 3 | 6.524 | 1.562 | -11.70 (-15.02 to -8.38) | changed |
| event pair per kernel | 3 | 9.797 | 3.532 | +32.60 (+21.00 to +44.20) | changed |
| one event pair, plain loop | 3 | 6.037 | 1.622 | -18.29 (-21.48 to -15.11) | changed |
| rocprofv3 kernel trace | 3 | 6.665 | 3.502 | -9.80 (-17.59 to -2.00) | changed |

Event pair per kernel, whole loop against the per-kernel times: +54.6% (mean of 3 runs).

![tools, full mode](fig_tools_full.png)

