# The HBM shortfall of the non-temporal 64 MiB read

Ring of 64 MiB .cg reads (tuned shape unless stated), graph replays for 6 s; HBM bytes from the firmware's DRAM counter between two reads around the timed part. Missing: bytes the kernel read that did not come from HBM.

| variant | sets | us per .cg dispatch | HBM / D | missing MiB per dispatch | missing MiB per lap |
|---|---|---|---|---|---|
| base | 9 | 10.798 | 0.9690 | 1.98 | 17.8 |
| flush2g | 9 | 10.769 | 0.9693 | 1.96 | 17.7 |
| noflush | 9 | 10.776 | 0.9688 | 1.99 | 17.9 |
| lateflush | 9 | 10.828 | 0.9700 | 1.92 | 17.3 |
| sets1 | 1 | 8.239 | 0.6383 | 23.15 | 23.2 |
| sets3 | 3 | 10.119 | 0.8954 | 6.69 | 20.1 |
| sets30 | 30 | 10.941 | 0.9930 | 0.45 | 13.5 |
| sets100 | 100 | 10.993 | 1.0000 | -0.00 | -0.2 |
| clear | 9 | 21.654 | 1.0027 | -0.17 | -1.5 |
| plain | 9 | 11.395 | 1.0025 | -0.16 | -1.4 |
| std_cg | 9 | 11.070 | 0.9675 | 2.08 | 18.7 |

## L2 counters under rocprofv3 --pmc (base variant, eager launches, median per dispatch)

| counter | per dispatch |
|---|---|
| TCC_BYPASS_REQ_sum | 0 |
| TCC_EA0_RDREQ_128B_sum | 524,288 |
| TCC_EA0_RDREQ_32B_sum | 0 |
| TCC_EA0_RDREQ_64B_sum | 200 |
| TCC_EA0_RDREQ_DRAM_sum | 524,488 |
| TCC_EA0_RDREQ_LEVEL_sum | 1,119,760,677 |
| TCC_EA0_RDREQ_sum | 524,488 |
| TCC_EA0_RD_UNCACHED_32B_sum | 0 |
| TCC_HIT_sum | 6,568 |
| TCC_MISS_sum | 525,416 |
| TCC_NC_REQ_sum | 0 |
| TCC_NORMAL_EVICT_sum | 263,288 |
| TCC_READ_sum | 527,888 |
| TCC_REQ_sum | 531,984 |
| TCC_STREAMING_REQ_sum | 524,288 |
| TCC_UC_REQ_sum | 0 |

- L2 hit fraction: 0.0123 (0.80 MiB at 128 B per line)
- bytes L2 requested from memory / D: 1.0002
- streaming requests / all requests: 0.9855
- memory read latency: 2135.0 cycles
- misses that evicted a line: 263,288 of 525,416; the others filled an empty slot, 32.0 MiB at 128 B per line
