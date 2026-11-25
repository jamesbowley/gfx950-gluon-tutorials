Plain loop of 2000 launches, mean of 3 processes. Untraced: host time per launch while enqueuing, time per kernel from one event pair. Traced (rocprofv3 --kernel-trace): median kernel duration, median gap between kernels, median start-to-start period.

| launcher | kernel | enqueue per launch (us) | one pair per kernel (us) | trace kernel (us) | gap (us) | start-to-start (us) |
|---|---|---|---|---|---|---|
| triton | empty | 9.34 | 9.31 | 1.80 | 12.25 | 14.05 |
| triton | read 1 MiB | 11.39 | 11.36 | 3.81 | 12.67 | 16.47 |
| direct | empty | 4.78 | 4.75 | 1.79 | 8.41 | 10.19 |
| direct | read 1 MiB | 4.67 | 4.65 | 3.48 | 6.12 | 9.60 |
| hip | empty | 2.56 | 2.56 | 1.81 | 6.69 | 8.49 |
| hip | read 1 MiB | 2.65 | 2.68 | 3.09 | 5.36 | 8.44 |
