# Level shifts against what else happened on the node

Runs in longsets5: 6, 1801 s. Times in s after the first run's start. Steps as in stop_longsets.py --summary, their time refined to the best split within 45 s.

## Steps per run

| run | steps | times (size %) |
|---|---|---|
| read64@05 | 3 | 328 (-0.27), 1429 (-0.40), 1570 (-0.33) |
| read64@15 | 9 | 121 (-0.23), 296 (+0.34), 394 (-0.49), 485 (+0.48), 681 (-0.48), 842 (+0.75), 1088 (-0.31), 1234 (+0.25), 1580 (+0.39) |
| read64@65 | 6 | 119 (+0.50), 592 (-0.41), 858 (-0.57), 929 (+0.37), 1282 (-0.34), 1457 (+0.42) |
| read64@75 | 9 | 147 (-0.27), 400 (-0.43), 480 (+0.27), 542 (+0.30), 634 (-0.46), 793 (+0.30), 983 (+0.32), 1169 (+0.35), 1617 (-0.31) |
| read64@e5 | 6 | 181 (-0.34), 655 (+0.35), 818 (-0.29), 913 (-0.24), 1103 (+0.25), 1665 (-0.30) |
| read64@f5 | 3 | 565 (+0.31), 801 (+0.45), 1428 (+0.31) |

## Steps on two GPUs within 4 s of each other: 2 (about 2.6 expected by chance)

- read64@05 at 1429 s (-0.40%) and read64@f5 at 1428 s (+0.31%)
- read64@15 at 121 s (-0.23%) and read64@65 at 119 s (+0.50%)

## Processes with a GPU context during the runs

- short-lived (under 3 s), holding no memory: 181; seconds past each 10 s at which they appeared: median 9.56, from 9.51 to 9.71
- others: 6 (ours among them: the runs' workers, and this watcher's parent shell has none)
  - pid 1475259: from -2 s to 1815 s, up to 1.2 GiB, 3 queues
  - pid 1475500: from -1 s to 1816 s, up to 1.2 GiB, 3 queues
  - pid 1475434: from -1 s to 1815 s, up to 1.2 GiB, 3 queues
  - pid 1475567: from -1 s to 1815 s, up to 1.2 GiB, 3 queues
  - pid 1475564: from -1 s to 1816 s, up to 1.2 GiB, 3 queues
  - pid 1475696: from -1 s to 1816 s, up to 1.2 GiB, 3 queues

## Each step: other processes arriving or leaving within 10 s, and host activity within 5 s

Host activity as z-scores against the whole run (processes started per s, context switches per s, processes running, CPU busy).

| run | step at s | size % | process events | forks z | ctxt z | running z | cpu z |
|---|---|---|---|---|---|---|---|
| read64@05 | 328 | -0.27 | none | +0.2 | -0.1 | -0.4 | -0.5 |
| read64@05 | 1429 | -0.40 | none | +0.2 | +0.1 | -0.6 | -0.7 |
| read64@05 | 1570 | -0.33 | none | -0.2 | -0.1 | -0.5 | -0.4 |
| read64@15 | 121 | -0.23 | none | -0.1 | -0.0 | -0.2 | +0.4 |
| read64@15 | 296 | +0.34 | none | +0.3 | -0.0 | +0.6 | +0.7 |
| read64@15 | 394 | -0.49 | none | -0.0 | +0.0 | +0.1 | -0.2 |
| read64@15 | 485 | +0.48 | none | +0.4 | +0.1 | +0.4 | +1.0 |
| read64@15 | 681 | -0.48 | none | -0.2 | -0.0 | -0.5 | -0.2 |
| read64@15 | 842 | +0.75 | none | -0.1 | -0.0 | -0.3 | +0.4 |
| read64@15 | 1088 | -0.31 | none | +0.3 | +0.2 | +0.0 | -0.6 |
| read64@15 | 1234 | +0.25 | none | -0.1 | -0.1 | -0.3 | +0.0 |
| read64@15 | 1580 | +0.39 | none | +0.3 | +0.1 | +0.5 | +0.2 |
| read64@65 | 119 | +0.50 | none | -0.2 | -0.1 | -0.4 | +0.2 |
| read64@65 | 592 | -0.41 | none | -0.2 | -0.0 | -0.2 | +0.4 |
| read64@65 | 858 | -0.57 | none | -0.1 | -0.0 | +0.1 | -0.0 |
| read64@65 | 929 | +0.37 | none | -0.1 | +0.0 | -0.1 | +0.7 |
| read64@65 | 1282 | -0.34 | none | -0.0 | +0.0 | +0.6 | +0.4 |
| read64@65 | 1457 | +0.42 | none | +0.4 | +0.2 | +0.5 | +0.5 |
| read64@75 | 147 | -0.27 | none | +0.2 | -0.1 | +0.4 | +0.3 |
| read64@75 | 400 | -0.43 | none | -0.2 | +0.0 | +0.4 | +0.7 |
| read64@75 | 480 | +0.27 | none | +0.5 | +0.2 | +0.6 | +0.3 |
| read64@75 | 542 | +0.30 | none | +0.2 | -0.1 | +0.2 | -0.2 |
| read64@75 | 634 | -0.46 | none | +0.2 | +0.0 | -0.3 | +0.5 |
| read64@75 | 793 | +0.30 | none | -0.1 | -0.1 | +0.6 | -0.5 |
| read64@75 | 983 | +0.32 | none | -0.0 | +0.2 | +0.1 | -0.4 |
| read64@75 | 1169 | +0.35 | none | -0.0 | +0.1 | +0.0 | -0.5 |
| read64@75 | 1617 | -0.31 | none | -0.1 | -0.0 | +0.3 | -0.1 |
| read64@e5 | 181 | -0.34 | none | -0.1 | +0.0 | -0.4 | -0.0 |
| read64@e5 | 655 | +0.35 | none | -0.0 | -0.0 | +0.0 | +1.0 |
| read64@e5 | 818 | -0.29 | none | +0.3 | +0.0 | -0.0 | +0.0 |
| read64@e5 | 913 | -0.24 | none | +0.2 | -0.0 | +0.1 | -0.1 |
| read64@e5 | 1103 | +0.25 | none | -0.2 | +0.1 | +0.5 | -0.2 |
| read64@e5 | 1665 | -0.30 | none | -0.1 | -0.0 | +0.1 | +1.0 |
| read64@f5 | 565 | +0.31 | none | -0.0 | +0.1 | +0.8 | +0.3 |
| read64@f5 | 801 | +0.45 | none | -0.1 | +0.0 | -0.3 | +0.8 |
| read64@f5 | 1428 | +0.31 | none | +0.2 | +0.1 | -0.5 | -0.5 |
