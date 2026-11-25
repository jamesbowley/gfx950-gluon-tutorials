Dirty bytes left after a write loop, as a fraction of S: HBM bytes of a 512 MiB read-only flush after the write loop minus after a read loop (medians of the repeats). Gap traffic: HBM bytes during the idle gap.

| S (MiB) | gap (ms) | flush after write (MiB) | flush after read (MiB) | dirty / S | gap traffic after write / S |
|---|---|---|---|---|---|
| 64 | 5 | 543 | 512 | 0.482 | 0.000 |
| 64 | 100 | 543 | 512 | 0.479 | 0.013 |
| 64 | 1000 | 543 | 512 | 0.481 | 14.699 |
| 128 | 5 | 573 | 512 | 0.472 | 1.579 |
| 128 | 100 | 573 | 512 | 0.472 | 1.597 |
| 128 | 1000 | 573 | 512 | 0.471 | 0.066 |
| 200 | 5 | 607 | 512 | 0.472 | 3.707 |
| 200 | 100 | 606 | 512 | 0.470 | 0.004 |
| 200 | 1000 | 607 | 512 | 0.472 | 3.260 |
