# Level shifts against what else happened on the node

Runs in longsets6: 6, 1801 s. Times in s after the first run's start. Steps as in stop_longsets.py --summary, their time refined to the best split within 45 s.

## Steps per run

| run | steps | times (size %) |
|---|---|---|
| read64@05 (no sampler) | 7 | 179 (+0.30), 549 (-0.25), 623 (+0.37), 815 (-0.28), 889 (+0.33), 1045 (-0.30), 1622 (-0.26) |
| read64@75 (no sampler) | 6 | 117 (-0.37), 182 (+0.38), 265 (-0.45), 317 (+0.40), 433 (-0.42), 488 (+0.48) |
| read64@e5 (no sampler) | 9 | 287 (+0.37), 465 (+0.25), 586 (-0.35), 652 (+0.33), 829 (-0.52), 899 (+0.44), 1186 (-0.38), 1240 (+0.33), 1457 (-0.39) |
| read64@15 | 9 | 223 (-0.27), 298 (+0.24), 615 (-0.35), 1100 (+0.25), 1247 (+0.30), 1313 (-0.42), 1442 (-0.33), 1511 (+0.32), 1726 (-0.26) |
| read64@65 | 9 | 182 (-0.48), 234 (+0.87), 371 (+0.40), 427 (-0.48), 513 (-0.47), 701 (-0.40), 1036 (+0.32), 1217 (-0.36), 1335 (+0.35) |
| read64@f5 | 6 | 174 (+0.24), 794 (+0.22), 1113 (+0.30), 1296 (-0.39), 1354 (+0.28), 1512 (+0.44) |

## Steps on two GPUs within 4 s of each other: 4 (about 4.4 expected by chance)

- read64@05 (no sampler) at 179 s (+0.30%) and read64@75 (no sampler) at 182 s (+0.38%)
- read64@05 (no sampler) at 179 s (+0.30%) and read64@65 at 182 s (-0.48%)
- read64@75 (no sampler) at 182 s (+0.38%) and read64@65 at 182 s (-0.48%)
- read64@15 at 1511 s (+0.32%) and read64@f5 at 1512 s (+0.44%)

## Processes with a GPU context during the runs

- short-lived (under 3 s), holding no memory: 1; seconds past each 10 s at which they appeared: median 5.99, from 5.99 to 5.99
- others: 6 (ours among them: the runs' workers, and this watcher's parent shell has none)
  - pid 1777495: from -2 s to 1814 s, up to 1.2 GiB, 3 queues
  - pid 1777654: from -1 s to 1802 s, up to 1.2 GiB, 3 queues
  - pid 1777719: from -1 s to 1816 s, up to 1.2 GiB, 3 queues
  - pid 1777783: from -1 s to 1802 s, up to 1.2 GiB, 3 queues
  - pid 1777847: from -1 s to 1802 s, up to 1.5 GiB, 3 queues
  - pid 1778348: from -0 s to 1815 s, up to 1.2 GiB, 3 queues

## Each step: other processes arriving or leaving within 10 s, and host activity within 5 s

Host activity as z-scores against the whole run (processes started per s, context switches per s, processes running, CPU busy).

| run | step at s | size % | process events | forks z | ctxt z | running z | cpu z |
|---|---|---|---|---|---|---|---|
| read64@05 (no sampler) | 179 | +0.30 | none | -0.2 | -0.0 | +0.1 | +0.4 |
| read64@05 (no sampler) | 549 | -0.25 | none | -0.1 | +0.0 | +0.3 | -0.4 |
| read64@05 (no sampler) | 623 | +0.37 | none | +0.3 | +0.0 | -0.1 | +0.3 |
| read64@05 (no sampler) | 815 | -0.28 | none | -0.2 | -0.1 | +0.3 | -0.5 |
| read64@05 (no sampler) | 889 | +0.33 | none | -0.1 | +0.0 | -0.3 | +0.3 |
| read64@05 (no sampler) | 1045 | -0.30 | none | +0.2 | -0.0 | -0.1 | -0.5 |
| read64@05 (no sampler) | 1622 | -0.26 | none | +0.2 | +0.1 | +0.2 | -0.7 |
| read64@75 (no sampler) | 117 | -0.37 | none | -0.1 | +0.1 | +0.1 | +0.3 |
| read64@75 (no sampler) | 182 | +0.38 | none | -0.2 | -0.1 | -0.1 | -0.1 |
| read64@75 (no sampler) | 265 | -0.45 | none | -0.2 | -0.1 | -0.1 | +0.1 |
| read64@75 (no sampler) | 317 | +0.40 | none | +0.2 | +0.1 | -0.1 | -0.5 |
| read64@75 (no sampler) | 433 | -0.42 | none | +0.4 | +0.0 | +0.1 | +1.0 |
| read64@75 (no sampler) | 488 | +0.48 | none | -0.1 | -0.1 | +0.2 | -0.1 |
| read64@e5 (no sampler) | 287 | +0.37 | none | +0.3 | -0.0 | +0.1 | +0.3 |
| read64@e5 (no sampler) | 465 | +0.25 | none | +0.2 | +0.1 | +0.3 | -0.3 |
| read64@e5 (no sampler) | 586 | -0.35 | none | +0.2 | -0.1 | +0.2 | -0.5 |
| read64@e5 (no sampler) | 652 | +0.33 | none | +0.3 | +0.1 | +0.3 | -0.2 |
| read64@e5 (no sampler) | 829 | -0.52 | none | +0.3 | -0.0 | +0.0 | +0.6 |
| read64@e5 (no sampler) | 899 | +0.44 | none | +0.1 | -0.0 | +0.4 | -0.5 |
| read64@e5 (no sampler) | 1186 | -0.38 | none | -0.2 | -0.0 | +0.0 | -0.1 |
| read64@e5 (no sampler) | 1240 | +0.33 | none | -0.1 | -0.0 | +0.1 | +0.2 |
| read64@e5 (no sampler) | 1457 | -0.39 | none | -0.1 | +0.1 | +0.1 | +0.4 |
| read64@15 | 223 | -0.27 | none | +0.2 | -0.0 | -0.1 | +0.2 |
| read64@15 | 298 | +0.24 | none | -0.1 | +0.0 | -0.0 | -0.2 |
| read64@15 | 615 | -0.35 | none | -0.0 | -0.0 | +0.4 | +0.5 |
| read64@15 | 1100 | +0.25 | none | -0.2 | -0.1 | +0.1 | +0.3 |
| read64@15 | 1247 | +0.30 | none | -0.0 | -0.0 | +0.3 | +0.8 |
| read64@15 | 1313 | -0.42 | none | -0.2 | -0.0 | -0.2 | -0.3 |
| read64@15 | 1442 | -0.33 | none | +0.2 | +0.1 | -0.5 | -0.2 |
| read64@15 | 1511 | +0.32 | none | +0.0 | +0.1 | +0.2 | +0.0 |
| read64@15 | 1726 | -0.26 | none | -0.2 | +0.1 | +0.1 | -0.4 |
| read64@65 | 182 | -0.48 | none | -0.2 | -0.1 | -0.1 | -0.2 |
| read64@65 | 234 | +0.87 | none | -0.2 | +0.0 | -0.1 | -0.4 |
| read64@65 | 371 | +0.40 | none | -0.2 | -0.1 | -0.4 | -0.1 |
| read64@65 | 427 | -0.48 | none | -0.1 | -0.1 | +0.2 | +0.2 |
| read64@65 | 513 | -0.47 | none | -0.1 | +0.0 | +0.1 | +0.5 |
| read64@65 | 701 | -0.40 | none | -0.1 | +0.0 | -0.4 | +0.4 |
| read64@65 | 1036 | +0.32 | none | -0.1 | +0.0 | -0.0 | +0.4 |
| read64@65 | 1217 | -0.36 | none | -0.2 | -0.1 | -0.2 | -0.4 |
| read64@65 | 1335 | +0.35 | none | -0.1 | -0.1 | -0.3 | -0.2 |
| read64@f5 | 174 | +0.24 | none | -0.1 | -0.1 | +0.3 | +0.2 |
| read64@f5 | 794 | +0.22 | none | +0.0 | -0.0 | +0.6 | +0.1 |
| read64@f5 | 1113 | +0.30 | none | -0.0 | +0.0 | -0.1 | +0.3 |
| read64@f5 | 1296 | -0.39 | none | -0.1 | +0.1 | -0.2 | -0.3 |
| read64@f5 | 1354 | +0.28 | none | +0.2 | +0.1 | -0.2 | -0.1 |
| read64@f5 | 1512 | +0.44 | none | -0.0 | +0.1 | +0.2 | -0.1 |
