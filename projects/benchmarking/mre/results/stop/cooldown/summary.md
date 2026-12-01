# Hot GPU: re-entry after idle, cooling, kernel switches

## Re-entry after an idle gap

gemm_pb for 120 s, an idle gap, then gemm_pb for 60 s (durations x scale). Offsets: time per dispatch against the last 10 s before the gap. after 50 ms: the mean over 50 ms-1 s. Ramp: end of the last 1 s bin more than 0.25% slower than before the gap. Late: the second half of the re-entry. Mean over reps (each rep in brackets for the 50 ms column).

| gap s | measured idle s | first replay % | 0-50 ms % | after 50 ms % | 1-10 s % | late % | ramp s | runs |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.000 | +0.32 | +0.20 | +0.12 (+0.16, +0.08) | +0.06 | +0.02 | 36 | 2 |
| 0.05 | 0.052 | +19.36 | +4.65 | +0.01 (+0.05, -0.03) | -0.03 | -0.04 | 30 | 2 |
| 0.25 | 0.252 | +22.71 | +5.37 | +0.09 (+0.04, +0.14) | -0.01 | +0.02 | 58 | 2 |
| 1 | 1.002 | +24.62 | +5.72 | -0.28 (-0.25, -0.31) | -0.19 | -0.01 | 58 | 2 |
| 5 | 5.002 | +22.87 | +5.07 | -0.73 (-0.79, -0.67) | -0.24 | -0.03 | 20 | 2 |
| 15 | 15.002 | +26.62 | +5.42 | -0.75 (-0.90, -0.61) | -0.53 | -0.08 | 16 | 2 |
| 60 | 60.002 | +24.16 | +4.66 | -1.11 (-1.05, -1.18) | -0.73 | -0.18 | 0 | 2 |

## Cooling

After 120 s of gemm_pb, idle for 600 s (x scale). Start: the last 0.5 s of heating; end: the last 5 s. Fits to the 100 ms means of each sensor from the start of idle (hottest die where there are several): one exponential (tau), and two (fast, slow).

| run | sensor | start C | end C | tau s | fit floor C | fast tau s | slow tau s |
|---|---|---|---|---|---|---|---|
| cooling_r0 | socket | 62.7 | 39.5 | 2.8 | 39.6 | 1.7 | 40.5 |
| cooling_r0 | xcd | 60.4 | 23.5 | 14.0 | 23.6 | 0.8 | 37.8 |
| cooling_r0 | hbm | 44.0 | 27.5 | 26.8 | 27.5 | 3.4 | 68.2 |
| cooling_r0 | aid | 62.3 | 39.1 | 14.1 | 39.2 | 1.2 | 34.9 |
| cooling_r1 | socket | 62.2 | 38.8 | 2.9 | 39.4 | 1.9 | 131.8 |
| cooling_r1 | xcd | 60.2 | 22.9 | 47.9 | 23.4 | 1.4 | 115.3 |
| cooling_r1 | hbm | 43.9 | 27.0 | 37.1 | 27.3 | 5.0 | 123.7 |
| cooling_r1 | aid | 61.9 | 38.4 | 35.9 | 38.9 | 2.4 | 130.3 |

## Kernel switches

gemm_pb 120 s then read1g 60 s then gemm_pb 60 s (x scale), no idle between them. Offsets against the last 10 s of the same segment; vs before: that level against the same kernel's earlier segment.

| run | switch | level us | first replay % | 0-50 ms % | 50 ms-1 s % | 1-10 s % | vs before % |
|---|---|---|---|---|---|---|---|
| switch_r0 | gemm_pb -> read1g | 174.133 | +0.46 | -0.00 | +0.02 | +0.04 | NaN |
| switch_r0 | read1g -> gemm_pb | 188.940 | +1.51 | -0.39 | -0.54 | -0.52 | +0.04 |
| switch_r1 | gemm_pb -> read1g | 173.275 | +0.80 | +0.10 | +0.09 | +0.12 | NaN |
| switch_r1 | read1g -> gemm_pb | 188.728 | -0.93 | -0.58 | -0.47 | -0.40 | +0.04 |
