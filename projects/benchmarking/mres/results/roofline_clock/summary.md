# Percent of peak at the boost clock against the clock the kernel ran at (MI355X)

Recorded cold 300 s runs (`mre/results/stop/long`), the last 60 s of each, means over the runs of each kernel. Compute peak: 1,048,576 dense FP16 FLOP per clock, 2,517 TFLOPS at 2400 MHz. Memory peak: 8 TB/s (bytes the kernel must move, against the published HBM bandwidth). 'boost / ran at': the ratio by which the boost-clock percentage understates the kernel's efficiency at its own clock. FCLK and UCLK are NaN where the runs predate keeping the raw firmware fields (before 29 Nov); every blog-sweep run records them (1,500 and 2,000 MHz throughout so far).

| kernel | runs | us | TFLOPS | % of peak at 2,400 MHz | % of peak at its mean clock | % at its slowest XCD's clock | mean / slowest XCD MHz | boost / ran at | FCLK / UCLK MHz | TB/s (bytes / time) | % of HBM peak | HBM GB/s (firmware) | socket W | PPT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemm_pb | 4 | 188.422 | 1459 | 58.0 | 83.7 | 87.9 | 1662 / 1583 | 1.444 | nan / nan | 0.89 | 11.1 | 890 | 1401 | 1.00 |
| gemm_short_pb | 4 | 32.451 | 1059 | 42.1 | 53.2 | 55.9 | 1898 / 1805 | 1.264 | nan / nan | 1.55 | 19.4 | 1551 | 1380 | 0.79 |
| gemm_lp | 4 | 139.233 | 494 | 19.6 | 20.6 | 21.0 | 2280 / 2240 | 1.053 | nan / nan | 0.54 | 6.8 | 542 | 809 | 0.00 |
| gemm_short | 4 | 12.975 | 662 | 26.3 | 29.5 | 30.4 | 2140 / 2076 | 1.121 | nan / nan | 1.29 | 16.2 | 1293 | 1259 | 0.20 |
| skinny64 | 4 | 198.858 | 346 | 13.7 | 13.8 | 13.9 | 2382 / 2367 | 1.008 | nan / nan | 5.45 | 68.1 | 5447 | 1322 | 0.22 |
| skinny64_nt | 4 | 179.451 | 383 | 15.2 | 15.7 | 15.8 | 2323 / 2306 | 1.033 | nan / nan | 6.04 | 75.5 | 6026 | 1369 | 0.61 |
| read64 | 4 | 11.739 | NaN | NaN | NaN | NaN | 2312 / 2244 | 1.038 | nan / nan | 5.72 | 71.5 | 5720 | 1015 | 0.00 |
| read1g | 4 | 174.024 | NaN | NaN | NaN | NaN | 2350 / 2321 | 1.021 | nan / nan | 6.17 | 77.1 | 6170 | 1091 | 0.00 |

Per run:

| run | GPU | us | mean / slowest XCD MHz | % of peak at 2,400 / mean / slowest | TB/s |
|---|---|---|---|---|---|
| gemm_lp_r0 | 0000:f5:00.0 | 138.834 | 2282 / 2241 | 19.7 / 20.7 / 21.1 | 0.54 |
| gemm_lp_r1 | 0000:f5:00.0 | 139.881 | 2279 / 2239 | 19.5 / 20.6 / 20.9 | 0.54 |
| gemm_lp_r2 | 0000:f5:00.0 | 139.225 | 2282 / 2241 | 19.6 / 20.6 / 21.0 | 0.54 |
| gemm_lp_r3 | 0000:e5:00.0 | 138.991 | 2276 / 2238 | 19.6 / 20.7 / 21.1 | 0.54 |
| gemm_pb_r0 | 0000:f5:00.0 | 188.877 | 1660 / 1581 | 57.8 / 83.6 / 87.8 | 0.89 |
| gemm_pb_r1 | 0000:f5:00.0 | 188.864 | 1661 / 1578 | 57.8 / 83.6 / 87.9 | 0.89 |
| gemm_pb_r2 | 0000:f5:00.0 | 189.020 | 1660 / 1578 | 57.8 / 83.6 / 87.9 | 0.89 |
| gemm_pb_r3 | 0000:e5:00.0 | 186.929 | 1669 / 1595 | 58.4 / 84.0 / 87.9 | 0.90 |
| gemm_short_pb_r0 | 0000:f5:00.0 | 32.416 | 1897 / 1805 | 42.1 / 53.3 / 56.0 | 1.55 |
| gemm_short_pb_r1 | 0000:f5:00.0 | 32.485 | 1895 / 1801 | 42.0 / 53.2 / 56.0 | 1.55 |
| gemm_short_pb_r2 | 0000:f5:00.0 | 32.596 | 1893 / 1798 | 41.9 / 53.1 / 55.9 | 1.54 |
| gemm_short_pb_r3 | 0000:e5:00.0 | 32.309 | 1908 / 1818 | 42.3 / 53.1 / 55.8 | 1.56 |
| gemm_short_r0 | 0000:f5:00.0 | 12.881 | 2129 / 2058 | 26.5 / 29.9 / 30.9 | 1.30 |
| gemm_short_r1 | 0000:f5:00.0 | 13.169 | 2151 / 2090 | 25.9 / 28.9 / 29.8 | 1.27 |
| gemm_short_r2 | 0000:f5:00.0 | 12.858 | 2129 / 2059 | 26.5 / 29.9 / 31.0 | 1.30 |
| gemm_short_r3 | 0000:e5:00.0 | 12.992 | 2152 / 2098 | 26.3 / 29.3 / 30.1 | 1.29 |
| read1g_r0 | 0000:f5:00.0 | 174.224 | 2350 / 2321 |  | 6.16 |
| read1g_r1 | 0000:f5:00.0 | 173.595 | 2349 / 2321 |  | 6.19 |
| read1g_r2 | 0000:f5:00.0 | 174.222 | 2350 / 2321 |  | 6.16 |
| read1g_r3 | 0000:e5:00.0 | 174.054 | 2350 / 2322 |  | 6.17 |
| read64_r0 | 0000:f5:00.0 | 11.754 | 2312 / 2238 |  | 5.71 |
| read64_r1 | 0000:f5:00.0 | 11.769 | 2313 / 2238 |  | 5.70 |
| read64_r2 | 0000:f5:00.0 | 11.714 | 2314 / 2237 |  | 5.73 |
| read64_r3 | 0000:e5:00.0 | 11.719 | 2308 / 2263 |  | 5.73 |
| skinny64_nt_r0 | 0000:f5:00.0 | 179.632 | 2317 / 2300 | 15.2 / 15.7 / 15.9 | 6.03 |
| skinny64_nt_r1 | 0000:f5:00.0 | 179.120 | 2313 / 2294 | 15.2 / 15.8 / 16.0 | 6.05 |
| skinny64_nt_r2 | 0000:f5:00.0 | 179.145 | 2313 / 2294 | 15.2 / 15.8 / 15.9 | 6.05 |
| skinny64_nt_r3 | 0000:e5:00.0 | 179.907 | 2349 / 2337 | 15.2 / 15.5 / 15.6 | 6.02 |
| skinny64_r0 | 0000:f5:00.0 | 198.077 | 2380 / 2364 | 13.8 / 13.9 / 14.0 | 5.47 |
| skinny64_r1 | 0000:f5:00.0 | 198.024 | 2379 / 2363 | 13.8 / 13.9 / 14.0 | 5.47 |
| skinny64_r2 | 0000:f5:00.0 | 199.283 | 2383 / 2368 | 13.7 / 13.8 / 13.9 | 5.44 |
| skinny64_r3 | 0000:e5:00.0 | 200.048 | 2385 / 2373 | 13.7 / 13.7 / 13.8 | 5.41 |
