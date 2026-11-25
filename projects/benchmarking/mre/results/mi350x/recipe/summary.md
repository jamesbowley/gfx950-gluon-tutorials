# Recipe check

`timing_common.graph_time` (warm-up, estimate t, n = ceil(G / t), replay >= 1 s in one event pair), 3 processes per kernel after 2 s idle, against the best values of `graph_size.py` and `idle_ramp.py`.

| kernel | recipe, mean (range) us | n | replays | reference | ref (us) | recipe / ref - 1 |
|---|---|---|---|---|---|---|
| empty | 1.6731 (1.6679 to 1.6775) | 2388 | 250 | graph_size, blocked, n = 10000 | 1.6661 | +0.42% |
| 1 MiB read | 2.9039 (2.8955 to 2.9122) | 1377 | 250 | graph_size, blocked, n = 10000 | 2.9020 | +0.07% |
| 1 GiB read | 182.6412 (182.3185 to 183.2420) | 21 | 248 | graph_size, plain, n = 1000 | 182.2462 | +0.22% |

Warm-up 50 ms, minimum graph duration 4 ms.
