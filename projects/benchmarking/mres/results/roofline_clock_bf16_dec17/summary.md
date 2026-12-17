# Percent of peak at the boost clock against the clock the kernel ran at (MI355X)

Recorded cold runs (`mre/results/stop/startstate_bf16_dec17`), the last 60 s of each, means over the runs of each kernel. Compute peak: 1,048,576 dense FP16 or BF16 FLOP per clock (the same published peak for both), 2,517 TFLOPS at 2400 MHz. Memory peak: 8 TB/s (bytes the kernel must move, against the published HBM bandwidth). 'boost / ran at': the ratio by which the boost-clock percentage understates the kernel's efficiency at its own clock. FCLK and UCLK are NaN where the runs predate keeping the raw firmware fields (before 29 Nov); every blog-sweep run records them (1,500 and 2,000 MHz throughout so far).

| kernel | runs | us | TFLOPS | % of peak at 2,400 MHz | % of peak at its mean clock | % at its slowest XCD's clock | mean / slowest XCD MHz | boost / ran at | FCLK / UCLK MHz | TB/s (bytes / time) | % of HBM peak | HBM GB/s (firmware) | socket W | PPT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemm_pb_bf16 | 3 | 174.865 | 1572 | 62.5 | 84.0 | 86.9 | 1784 / 1724 | 1.345 | 1500 / 2000 | 0.96 | 12.0 | 959 | 1401 | 1.00 |

Per run:

| run | GPU | us | mean / slowest XCD MHz | % of peak at 2,400 / mean / slowest | TB/s |
|---|---|---|---|---|---|
| gemm_pb_bf16_cold_r0 | 0000:85:00.0 | 174.994 | 1782 / 1726 | 62.4 / 84.0 / 86.8 | 0.96 |
| gemm_pb_bf16_cold_r1 | 0000:85:00.0 | 174.770 | 1785 / 1723 | 62.5 / 84.0 / 87.0 | 0.96 |
| gemm_pb_bf16_cold_r2 | 0000:85:00.0 | 174.832 | 1784 / 1724 | 62.5 / 84.1 / 87.0 | 0.96 |
