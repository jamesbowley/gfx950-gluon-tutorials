# Recipe check

`timing_common.graph_time` (warm-up, estimate t, n = ceil(G / t), replay >= 1 s in one event pair), 3 processes per kernel after 2 s idle, against the best values of `graph_size.py` and `idle_ramp.py`.

| kernel | recipe, mean (range) us | n | replays | reference | ref (us) | recipe / ref - 1 |
|---|---|---|---|---|---|---|
| empty | 1.5478 (1.5462 to 1.5496) | 2576 | 250 | graph_size, blocked, n = 10000 | 1.5426 | +0.33% |
| 1 MiB read | 2.7159 (2.7069 to 2.7290) | 1474 | 250 | graph_size, blocked, n = 10000 | 2.7145 | +0.05% |
| 1 GiB read | 150.1784 (149.5688 to 151.2854) | 26 | 248 | graph_size, plain, n = 1000 | 150.2059 | -0.02% |
| 1 GiB read | 150.1784 (149.5688 to 151.2854) | 26 | 248 | idle_ramp, idle 0, dispatches >= 1000 | 150.4632 | -0.19% |
| gemm | 186.4051 (186.3552 to 186.4394) | 18 | 276 | idle_ramp, idle 0, dispatches >= 1000 | 186.3804 | +0.01% |

Warm-up 50 ms, minimum graph duration 4 ms.
