# The HBM shortfall of the non-temporal 64 MiB read

Ring of 64 MiB .cg reads (tuned shape unless stated), graph replays for 6 s; HBM bytes from the firmware's DRAM counter between two reads around the timed part. Missing: bytes the kernel read that did not come from HBM.

| variant | sets | us per .cg dispatch | HBM / D | missing MiB per dispatch | missing MiB per lap |
|---|---|---|---|---|---|
| base | 9 | 10.807 | 0.9688 | 1.99 | 18.0 |
| sets1 | 1 | 8.281 | 0.6389 | 23.11 | 23.1 |
| plain | 9 | 11.426 | 1.0022 | -0.14 | -1.3 |
