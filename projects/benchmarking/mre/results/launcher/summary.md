Plain loop of 2000 launches, mean of 3 processes. Untraced: host time per launch while enqueuing, time per kernel from one event pair. Traced (rocprofv3 --kernel-trace): median kernel duration, median gap between kernels, median start-to-start period.

| launcher | kernel | enqueue per launch (us) | one pair per kernel (us) | trace kernel (us) | gap (us) | start-to-start (us) |
|---|---|---|---|---|---|---|
| triton | empty | 7.17 | 7.15 | 1.88 | 10.52 | 12.35 |
| triton | read 1 MiB | 8.86 | 8.84 | 3.52 | 9.16 | 12.65 |
| direct | empty | 3.59 | 3.56 | 1.85 | 5.47 | 7.31 |
| direct | read 1 MiB | 3.67 | 3.64 | 3.37 | 4.17 | 7.57 |
| hip | empty | 2.51 | 2.50 | 1.84 | 4.80 | 6.64 |
| hip | read 1 MiB | 2.66 | 2.65 | 3.09 | 3.99 | 7.04 |
