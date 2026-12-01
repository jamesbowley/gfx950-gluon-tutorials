# Tuning AITER GEMM configs with short measurements

Reference: after a preheat, two passes over the configs (each config: warm-up, then a longer window); the mean of the two. Per rule and condition: error (median and max |estimate / reference - 1| over configs), Kendall tau against the reference ranking, regret (reference time of the rule's pick against the best), cost (s of timed replays for the whole sweep). Means over reps (max regret over reps in brackets).

## square: M=4096, N=4096, K=8192, 36 configs

### Reference ranking

| rank | config | us | TFLOP/s | vs best % | spread over passes % |
|---|---|---|---|---|---|
| 1 | 256x256 g4 mfma | 188.381 | 1459 | +0.00 | 0.08 |
| 2 | 256x256 g1 mfma | 191.688 | 1434 | +1.76 | 0.70 |
| 3 | 256x256 g4 nosched | 216.309 | 1271 | +14.83 | 0.43 |
| 4 | 256x256 g1 nosched | 219.513 | 1252 | +16.53 | 0.40 |
| 5 | 256x128 g4 mfma | 221.462 | 1241 | +17.56 | 0.19 |
| 6 | 128x256 g4 mfma | 226.406 | 1214 | +20.18 | 0.33 |
| 7 | 128x256 g1 mfma | 241.485 | 1138 | +28.19 | 0.37 |
| 8 | 256x128 g4 nosched | 242.457 | 1134 | +28.71 | 0.14 |
| 9 | 128x128 g4 mfma | 243.285 | 1130 | +29.15 | 0.29 |
| 10 | 128x256 g4 nosched | 245.680 | 1119 | +30.42 | 0.48 |
| 11 | 128x128 g4 nosched | 248.427 | 1106 | +31.87 | 0.68 |
| 12 | 128x256 g1 nosched | 252.990 | 1087 | +34.30 | 1.89 |
| 13 | 256x128 g1 nosched | 281.287 | 977 | +49.32 | 0.28 |
| 14 | 256x128 g1 mfma | 284.983 | 965 | +51.28 | 0.24 |
| 15 | 256x64 g4 mfma | 304.625 | 902 | +61.71 | 0.08 |
| 16 | 128x128 g1 nosched | 307.919 | 893 | +63.46 | 0.18 |
| 17 | 128x128 g1 mfma | 308.831 | 890 | +63.94 | 0.25 |
| 18 | 256x64 g4 nosched | 316.772 | 868 | +68.15 | 0.14 |
| 19 | 128x64 g4 mfma | 325.131 | 845 | +72.59 | 0.04 |
| 20 | 64x256 g4 mfma | 326.222 | 843 | +73.17 | 0.19 |
| 21 | 128x64 g4 nosched | 328.525 | 837 | +74.39 | 0.45 |
| 22 | 256x64 g1 mfma | 332.854 | 826 | +76.69 | 0.25 |
| 23 | 64x256 g4 nosched | 333.776 | 824 | +77.18 | 0.17 |
| 24 | 256x64 g1 nosched | 337.414 | 815 | +79.11 | 0.08 |
| 25 | 64x128 g4 mfma | 343.852 | 799 | +82.53 | 0.24 |
| 26 | 64x128 g4 nosched | 347.223 | 792 | +84.32 | 0.27 |
| 27 | 128x64 g1 mfma | 357.215 | 770 | +89.62 | 0.12 |
| 28 | 64x256 g1 mfma | 357.479 | 769 | +89.76 | 0.35 |
| 29 | 128x64 g1 nosched | 359.283 | 765 | +90.72 | 0.39 |
| 30 | 64x256 g1 nosched | 359.503 | 765 | +90.84 | 0.13 |
| 31 | 64x64 g4 mfma | 416.678 | 660 | +121.19 | 0.43 |
| 32 | 64x64 g4 nosched | 421.420 | 652 | +123.71 | 0.23 |
| 33 | 64x128 g1 mfma | 577.647 | 476 | +206.64 | 0.12 |
| 34 | 64x128 g1 nosched | 577.840 | 476 | +206.74 | 0.17 |
| 35 | 64x64 g1 mfma | 579.280 | 475 | +207.50 | 0.09 |
| 36 | 64x64 g1 nosched | 580.326 | 474 | +208.06 | 0.07 |

Tau between passes (pass 1 of the first reference against pass 2 of each): 0.997, 0.994

### Rules

| condition | rule | error median % | error max % | tau | regret % | cost s | picks | runs |
|---|---|---|---|---|---|---|---|---|
| cold | fixed 0.05 s | 0.25 | 3.02 | 0.979 | 0.00 (0.00) | 1.7 | 256x256 g4 mfma | 2 |
| cold | fixed 0.1 s | 0.22 | 1.51 | 0.990 | 0.00 (0.00) | 3.5 | 256x256 g4 mfma | 2 |
| cold | fixed 0.25 s | 0.18 | 1.46 | 0.992 | 0.00 (0.00) | 8.9 | 256x256 g4 mfma | 2 |
| cold | fixed 0.5 s | 0.18 | 1.40 | 0.995 | 0.00 (0.00) | 17.9 | 256x256 g4 mfma | 2 |
| cold | fixed 1 s | 0.17 | 1.32 | 0.995 | 0.00 (0.00) | 35.9 | 256x256 g4 mfma | 2 |
| cold | fixed 2 s | 0.17 | 1.29 | 0.994 | 0.00 (0.00) | 71.9 | 256x256 g4 mfma | 2 |
| cold | drift 0.1% | 0.18 | 1.31 | 0.992 | 0.00 (0.00) | 13.7 | 256x256 g4 mfma | 2 |
| cold | drift 0.25% | 0.18 | 1.46 | 0.990 | 0.00 (0.00) | 8.5 | 256x256 g4 mfma | 2 |
| cold | drift 0.5% | 0.18 | 1.35 | 0.994 | 0.00 (0.00) | 7.6 | 256x256 g4 mfma | 2 |
| cold | drift 1% | 0.18 | 1.35 | 0.994 | 0.00 (0.00) | 7.3 | 256x256 g4 mfma | 2 |
| cold | two-stage | 0.22 | 1.51 | 0.990 | 0.00 (0.00) | 7.5 | 256x256 g4 mfma | 2 |
| preheat | fixed 0.05 s | 0.25 | 1.53 | 0.987 | 0.00 (0.00) | 1.7 | 256x256 g4 mfma | 2 |
| preheat | fixed 0.1 s | 0.17 | 1.21 | 0.995 | 0.00 (0.00) | 3.5 | 256x256 g4 mfma | 2 |
| preheat | fixed 0.25 s | 0.13 | 1.18 | 0.997 | 0.00 (0.00) | 8.9 | 256x256 g4 mfma | 2 |
| preheat | fixed 0.5 s | 0.12 | 1.14 | 0.998 | 0.00 (0.00) | 17.9 | 256x256 g4 mfma | 2 |
| preheat | fixed 1 s | 0.10 | 1.10 | 0.995 | 0.00 (0.00) | 35.9 | 256x256 g4 mfma | 2 |
| preheat | fixed 2 s | 0.11 | 1.11 | 0.995 | 0.00 (0.00) | 71.9 | 256x256 g4 mfma | 2 |
| preheat | drift 0.1% | 0.13 | 1.14 | 0.998 | 0.00 (0.00) | 12.4 | 256x256 g4 mfma | 2 |
| preheat | drift 0.25% | 0.12 | 1.14 | 0.998 | 0.00 (0.00) | 8.8 | 256x256 g4 mfma | 2 |
| preheat | drift 0.5% | 0.13 | 1.14 | 0.997 | 0.00 (0.00) | 7.5 | 256x256 g4 mfma | 2 |
| preheat | drift 1% | 0.14 | 1.30 | 0.997 | 0.00 (0.00) | 7.1 | 256x256 g4 mfma | 2 |
| preheat | two-stage | 0.16 | 1.21 | 0.995 | 0.00 (0.00) | 7.5 | 256x256 g4 mfma | 2 |

## m64: M=64, N=65536, K=8192, 18 configs

### Reference ranking

| rank | config | us | TFLOP/s | vs best % | spread over passes % |
|---|---|---|---|---|---|
| 1 | 64x128 g1 mfma | 190.559 | 361 | +0.00 | 0.03 |
| 2 | 64x128 g4 mfma | 190.649 | 360 | +0.05 | 0.06 |
| 3 | 64x128 g8 mfma | 190.684 | 360 | +0.07 | 0.04 |
| 4 | 64x128 g8 nosched | 190.718 | 360 | +0.08 | 0.13 |
| 5 | 64x128 g4 nosched | 190.729 | 360 | +0.09 | 0.03 |
| 6 | 64x128 g1 nosched | 190.758 | 360 | +0.10 | 0.08 |
| 7 | 64x64 g1 nosched | 193.363 | 355 | +1.47 | 0.06 |
| 8 | 64x64 g1 mfma | 193.455 | 355 | +1.52 | 0.04 |
| 9 | 64x64 g4 nosched | 193.530 | 355 | +1.56 | 0.04 |
| 10 | 64x64 g8 nosched | 193.562 | 355 | +1.58 | 0.05 |
| 11 | 64x64 g4 mfma | 193.725 | 355 | +1.66 | 0.04 |
| 12 | 64x64 g8 mfma | 193.751 | 355 | +1.68 | 0.09 |
| 13 | 64x256 g1 nosched | 199.355 | 345 | +4.62 | 0.27 |
| 14 | 64x256 g4 mfma | 199.366 | 345 | +4.62 | 0.35 |
| 15 | 64x256 g8 mfma | 199.517 | 344 | +4.70 | 0.34 |
| 16 | 64x256 g8 nosched | 199.526 | 344 | +4.71 | 0.35 |
| 17 | 64x256 g4 nosched | 199.558 | 344 | +4.72 | 0.19 |
| 18 | 64x256 g1 mfma | 199.735 | 344 | +4.82 | 0.42 |

Tau between passes (pass 1 of the first reference against pass 2 of each): 0.843, 0.843

### Rules

| condition | rule | error median % | error max % | tau | regret % | cost s | picks | runs |
|---|---|---|---|---|---|---|---|---|
| cold | fixed 0.05 s | 0.10 | 1.17 | 0.771 | 0.02 (0.05) | 0.8 | 64x128 g1 mfma, 64x128 g4 mfma | 2 |
| cold | fixed 0.1 s | 0.08 | 0.69 | 0.797 | 0.03 (0.07) | 1.7 | 64x128 g1 mfma, 64x128 g8 mfma | 2 |
| cold | fixed 0.25 s | 0.07 | 0.38 | 0.843 | 0.00 (0.00) | 4.5 | 64x128 g1 mfma | 2 |
| cold | fixed 0.5 s | 0.08 | 0.30 | 0.869 | 0.00 (0.00) | 9.0 | 64x128 g1 mfma | 2 |
| cold | fixed 1 s | 0.08 | 0.26 | 0.850 | 0.02 (0.05) | 18.0 | 64x128 g1 mfma, 64x128 g4 mfma | 2 |
| cold | fixed 2 s | 0.07 | 0.30 | 0.882 | 0.02 (0.05) | 36.0 | 64x128 g1 mfma, 64x128 g4 mfma | 2 |
| cold | drift 0.1% | 0.07 | 0.38 | 0.837 | 0.05 (0.05) | 5.2 | 64x128 g4 mfma | 2 |
| cold | drift 0.25% | 0.08 | 0.38 | 0.837 | 0.00 (0.00) | 3.9 | 64x128 g1 mfma | 2 |
| cold | drift 0.5% | 0.07 | 0.44 | 0.869 | 0.00 (0.00) | 3.6 | 64x128 g1 mfma | 2 |
| cold | drift 1% | 0.07 | 0.44 | 0.869 | 0.00 (0.00) | 3.6 | 64x128 g1 mfma | 2 |
| cold | two-stage | 0.06 | 0.69 | 0.824 | 0.02 (0.05) | 5.7 | 64x128 g1 mfma, 64x128 g4 mfma | 2 |
| preheat | fixed 0.05 s | 0.11 | 0.54 | 0.778 | 0.06 (0.07) | 0.8 | 64x128 g4 mfma, 64x128 g8 mfma | 2 |
| preheat | fixed 0.1 s | 0.09 | 0.30 | 0.804 | 0.06 (0.07) | 1.7 | 64x128 g4 mfma, 64x128 g8 mfma | 2 |
| preheat | fixed 0.25 s | 0.09 | 0.25 | 0.837 | 0.06 (0.07) | 4.5 | 64x128 g4 mfma, 64x128 g8 mfma | 2 |
| preheat | fixed 0.5 s | 0.07 | 0.23 | 0.824 | 0.06 (0.07) | 9.0 | 64x128 g4 mfma, 64x128 g8 mfma | 2 |
| preheat | fixed 1 s | 0.08 | 0.25 | 0.791 | 0.05 (0.05) | 18.0 | 64x128 g4 mfma | 2 |
| preheat | fixed 2 s | 0.07 | 0.27 | 0.810 | 0.05 (0.05) | 36.0 | 64x128 g4 mfma | 2 |
| preheat | drift 0.1% | 0.08 | 0.39 | 0.758 | 0.03 (0.07) | 5.2 | 64x128 g1 mfma, 64x128 g8 mfma | 2 |
| preheat | drift 0.25% | 0.10 | 0.39 | 0.804 | 0.00 (0.00) | 3.7 | 64x128 g1 mfma | 2 |
| preheat | drift 0.5% | 0.10 | 0.30 | 0.810 | 0.00 (0.00) | 3.5 | 64x128 g1 mfma | 2 |
| preheat | drift 1% | 0.10 | 0.30 | 0.810 | 0.00 (0.00) | 3.5 | 64x128 g1 mfma | 2 |
| preheat | two-stage | 0.09 | 0.30 | 0.771 | 0.08 (0.10) | 5.7 | 64x128 g1 nosched, 64x128 g8 mfma | 2 |

