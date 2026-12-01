# The benchmarking recipe, tested

One run: one process, a ring of separately allocated input sets (up to 100, within a memory budget). fixed: a short untimed warm-up, then a fixed timed part. stop: replay until consecutive windows agree. Long-run value: the GPU's mean for the kernel from stop_nested (or the repeats of stop_repeat).

## Runs

| runs of | kernel | mode | timing | runs | sets | mean us | SD between runs % | max - min % | mean vs long-run value % | worst run vs long-run value % | build s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cal1_gemm_pb | gemm_pb | fixed | 0.5 s + 2 s | 12 | 100 | 186.304 | 0.107 | 0.331 | -0.604 (nested) | 0.788 | 2 |
| cal1_gemm_short | gemm_short | fixed | 0.5 s + 2 s | 12 | 100 | 12.915 | 0.367 | 1.157 | -0.475 (nested) | 1.021 | 2 |
| cal1_read64 | read64 | fixed | 0.5 s + 2 s | 12 | 100 | 11.686 | 0.168 | 0.499 | -0.676 (nested) | 0.967 | 1 |
| cal1_skinny64_nt | skinny64_nt | fixed | 0.5 s + 2 s | 12 | 63 | 177.081 | 0.085 | 0.310 | -1.701 (nested) | 1.879 | 2 |
| cal2_gemm_pb | gemm_pb | fixed | 0.5 s + 2 s | 4 | 100 | 186.048 | 0.184 | 0.430 | -0.740 (nested) | 0.912 | 2 |
| cal2_read64 | read64 | fixed | 0.5 s + 2 s | 4 | 100 | 11.726 | 0.089 | 0.204 | -0.331 (nested) | 0.459 | 1 |
| gemm_pb_n128x0 | gemm_pb | fixed | 0.5 s + 2 s | 4 | 100 | 185.866 | 0.090 | 0.189 |  |  | 1 |
| gemm_pb_n128x1 | gemm_pb +1/128 | fixed | 0.5 s + 2 s | 4 | 100 | 187.281 | 0.095 | 0.226 |  |  | 1 |
| read64_n342x0 | read64 | fixed | 0.5 s + 2 s | 4 | 100 | 11.680 | 0.101 | 0.227 |  |  | 1 |
| read64_n342x3 | read64 +3/342 | fixed | 0.5 s + 2 s | 4 | 100 | 11.802 | 0.128 | 0.298 |  |  | 1 |
| warmup | gemm_pb | fixed | 60 s + 2 s | 1 | 100 | 186.876 |  |  | -0.299 (nested) | 0.299 | 2 |

## Calibration: SD of one result between runs (pooled over groups of the same kernel and mode)

| kernel | mode | sigma % | one run each finds (2.8 sigma) | 4 runs each find (2.8 sigma / 2) |
|---|---|---|---|---|
| gemm_pb | fixed | 0.121 | 0.34% | 0.17% |
| gemm_short | fixed | 0.367 | 1.03% | 0.51% |
| read64 | fixed | 0.147 | 0.41% | 0.21% |
| skinny64_nt | fixed | 0.085 | 0.24% | 0.12% |

## Known changes

- gemm_pb_n128x1 (4 runs) against gemm_pb_n128x0 (4 runs), all runs: +0.761% (95% +0.601 to +0.921, Welch), true +0.781%: changed
  - one run each (4 pairs, sigma 0.121%): +0.57% changed, +0.99% changed, +0.77% changed, +0.72% changed
- read64_n342x3 (4 runs) against read64_n342x0 (4 runs), all runs: +1.045% (95% +0.841 to +1.248, Welch), true +0.877%: changed
  - one run each (4 pairs, sigma 0.147%): +0.88% changed, +1.01% changed, +1.14% changed, +1.14% changed
