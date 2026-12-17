# Start-state runs

Per run: steady = mean over the last 60 s; offsets = mean over 50 ms-1 s, 1-10 s, 10-60 s against it; settling = end of the last 1 s bin outside 0.5% (0.25%) of steady; socket C and PPT (fraction of firmware ticks at the power limit) over the first second, 2-10 s and the steady window.

| run | s | steady us | 50ms-1s % | 1-10s % | 10-60s % | settle 0.5% s | settle 0.25% s | idle s | socket C start / 2-10 s / steady | PPT 2-10 s / steady | W steady |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemm_pb_bf16_cold_r0 | 300 | 174.994 | -0.98 | -0.52 | -0.50 | 202 | 241 | NaN | 48.0 / 66.6 / 69.2 | 1.00 / 1.00 | 1401 |
| gemm_pb_bf16_cold_r1 | 300 | 174.770 | -1.18 | -0.84 | -0.30 | 227 | 236 | NaN | 47.9 / 66.0 / 68.7 | 1.00 / 1.00 | 1401 |
| gemm_pb_bf16_cold_r2 | 300 | 174.832 | -1.20 | -0.96 | -0.37 | 135 | 241 | NaN | 48.1 / 66.2 / 68.4 | 1.00 / 1.00 | 1401 |
| gemm_pb_bf16_hot0_r0 | 300 | 175.001 | -0.20 | -0.07 | +0.06 | 221 | 231 | NaN | 69.4 / 69.4 / 69.5 | 1.00 / 1.00 | 1401 |
| gemm_pb_bf16_hot0_r1 | 300 | 174.984 | -0.01 | -0.04 | +0.06 | 218 | 228 | NaN | 69.0 / 69.1 / 68.9 | 1.00 / 1.00 | 1401 |
| gemm_pb_bf16_hot0_r2 | 300 | 174.683 | -0.00 | +0.19 | -0.11 | 218 | 239 | NaN | 68.5 / 68.5 / 68.3 | 1.00 / 1.00 | 1401 |
| gemm_pb_bf16_hot60_r0 | 300 | 174.904 | -0.87 | -0.50 | -0.38 | 82 | 241 | 60.00 | 48.5 / 66.6 / 69.0 | 1.00 / 1.00 | 1401 |
| gemm_pb_bf16_hot60_r1 | 300 | 174.759 | -0.68 | -0.59 | -0.26 | 42 | 238 | 60.00 | 47.7 / 66.1 / 68.5 | 1.00 / 1.00 | 1401 |
| gemm_pb_bf16_hot60_r2 | 300 | 174.544 | -1.27 | -0.84 | -0.28 | 95 | 240 | 60.00 | 47.7 / 66.2 / 68.3 | 1.00 / 1.00 | 1401 |
