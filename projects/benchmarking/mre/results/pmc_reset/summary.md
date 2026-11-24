Counters of each of 20 back-to-back dispatches under rocprofv3 --pmc (dispatch 1, 2, 3 and the median of 4 to 20).

| kernel | counter | dispatch 1 | dispatch 2 | dispatch 3 | median 4 to 20 |
|---|---|---|---|---|---|
| straight 16 KB | SQC_ICACHE_REQ | 536320 | 536320 | 536320 | 536320 |
| straight 16 KB | SQC_ICACHE_HITS | 531256 | 531237 | 531310 | 531186 |
| straight 16 KB | SQC_ICACHE_MISSES | 720 | 720 | 720 | 720 |
| straight 16 KB | SQC_TC_INST_REQ | 40176 | 40176 | 40176 | 40176 |
| straight 64 KB | SQC_ICACHE_REQ | 2109184 | 2109184 | 2109184 | 2109184 |
| straight 64 KB | SQC_ICACHE_HITS | 2091756 | 2091770 | 2091772 | 2091854 |
| straight 64 KB | SQC_ICACHE_MISSES | 2448 | 2448 | 2448 | 2448 |
| straight 64 KB | SQC_TC_INST_REQ | 150768 | 150768 | 150768 | 150768 |
| 1 MiB read, 1 pass(es) | TCC_HIT_sum | 3408 | 3408 | 3408 | 3408 |
| 1 MiB read, 1 pass(es) | TCC_MISS_sum | 8368 | 8352 | 8352 | 8352 |
| 1 MiB read, 1 pass(es) | TCC_EA0_RDREQ_sum | 8392 | 8376 | 8376 | 8376 |
| 1 MiB read, 1 pass(es) | TCC_REQ_sum | 11776 | 11760 | 11760 | 11760 |
| 1 MiB read, 2 pass(es) | TCC_HIT_sum | 11880 | 11880 | 11880 | 11880 |
| 1 MiB read, 2 pass(es) | TCC_MISS_sum | 8360 | 8360 | 8360 | 8360 |
| 1 MiB read, 2 pass(es) | TCC_EA0_RDREQ_sum | 8392 | 8392 | 8392 | 8392 |
| 1 MiB read, 2 pass(es) | TCC_REQ_sum | 20240 | 20240 | 20240 | 20240 |
