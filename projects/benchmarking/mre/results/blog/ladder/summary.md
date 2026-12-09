# The cumulative ladder (MI355X)

Each step keeps every fix of the steps before it. One process per (kernel, step, repeat), each started on a
GPU cooled until its socket temperature stops falling (stop_common.cool_down), so every step is timed from an
idle GPU, as a benchmark started by hand would be:
  0 naive     one set of buffers, zero-filled (the stand-in for torch.empty, whose fresh memory this script
              checks), 10 warm-up launches, then 100 launches with an event pair around each; the mean of
              the per-kernel times
  1 graph     the same buffers, replayed as a graph of at least 4 ms: one warm-up replay, then enough replays
              for 100 kernels (at least one), one event pair around them
  2 cold      the kernel's per-tensor rotating ring instead of one set (still zero-filled), one 512 MiB read
              after initialising it, timed as in step 1
  3 data      the same ring filled with random normal data
  4 settled   step 3 with a warm-up to the stopping test, then ROUNDS_4 measured blocks of 5 s (blog_common)
  5 repeat    not a run: step 4 over the processes (3 repeats, fresh allocations, one named GPU)

Each step's time is the mean over its processes; 'vs step 4' is against the mean of step 4. The clock is the firmware's mean over the timed window (steps 0 to 3: the window plus 1 ms either side; step 4: the measured blocks).

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound)

| step | runs | us | SD between runs % | range % | vs step 4 % | clock MHz |
|---|---|---|---|---|---|---|
| 0 naive loop | 3 | 135.616 | 1.22 | 2.29 | -27.50 | 2130 |
| 1 graph replay | 3 | 132.776 | 0.55 | 1.09 | -29.02 | 2021 |
| 2 cold data | 3 | 149.976 | 0.53 | 1.05 | -19.82 | 2000 |
| 3 random data | 3 | 195.052 | 0.84 | 1.64 | +4.28 | 1477 |
| 4 settled warm-up | 3 | 187.048 | 0.01 | 0.02 | +0.00 | NaN |
| 5 repeat | 3 | 187.048 | 0.01 | 0.02 | between processes | GPU 0000:e5:00.0 |

Step 0 detail: first timed kernel 139.067 us; the whole loop 141.039 us per kernel; fresh torch.empty memory was 100.0% zeros.

## read64

64 MiB read

| step | runs | us | SD between runs % | range % | vs step 4 % | clock MHz |
|---|---|---|---|---|---|---|
| 0 naive loop | 3 | 19.035 | 12.36 | 22.70 | +61.63 | 1157 |
| 1 graph replay | 3 | 10.574 | 0.10 | 0.18 | -10.21 | 2212 |
| 2 cold data | 3 | 11.709 | 0.09 | 0.17 | -0.57 | 1824 |
| 3 random data | 3 | 11.799 | 0.85 | 1.69 | +0.19 | 1558 |
| 4 settled warm-up | 3 | 11.777 | 0.18 | 0.34 | +0.00 | NaN |
| 5 repeat | 3 | 11.777 | 0.18 | 0.34 | between processes | GPU 0000:e5:00.0 |

Step 0 detail: first timed kernel 46.667 us; the whole loop 25.075 us per kernel; fresh torch.empty memory was 100.0% zeros.

## read1m

1 MiB read (launch-bound)

| step | runs | us | SD between runs % | range % | vs step 4 % | clock MHz |
|---|---|---|---|---|---|---|
| 0 naive loop | 3 | 17.944 | 17.77 | 31.18 | +698.93 | 1492 |
| 1 graph replay | 3 | 1.910 | 1.66 | 2.89 | -14.94 | 1819 |
| 2 cold data | 3 | 2.245 | 0.79 | 1.49 | -0.06 | 1895 |
| 3 random data | 3 | 2.244 | 0.56 | 1.11 | -0.08 | 2200 |
| 4 settled warm-up | 3 | 2.246 | 0.69 | 1.26 | +0.00 | NaN |
| 5 repeat | 3 | 2.246 | 0.69 | 1.26 | between processes | GPU 0000:e5:00.0 |

Step 0 detail: first timed kernel 39.973 us; the whole loop 24.315 us per kernel; fresh torch.empty memory was 100.0% zeros.

![ladder](fig_ladder.png)

