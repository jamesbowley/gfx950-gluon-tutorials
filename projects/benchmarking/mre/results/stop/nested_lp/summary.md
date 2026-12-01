# Allocation and process (stage 3)

Per process and kernel: 8 rings (same data, separate allocations), one block each per round, 2 rounds (shuffled, then mirrored), after 60 s of the kernel. Components: nested analysis of variance on block means (% of the grand mean); intervals 95%.

| kernel | processes | rings | block s | mean us | block SD % | allocation SD % | process SD % | p (allocation = 0) | p (process = 0) | unit |
|---|---|---|---|---|---|---|---|---|---|---|
| gemm_lp | 6 | 8 | 10 | 137.965 | 0.047 (0.039 to 0.059) | 0.140 (0.102 to 0.191) | 0.037 (0.000 to 0.148) | 1.4e-18 | 0.2 | process |

- **gemm_lp:** process SD upper bound 0.148% >= half the allocation SD (0.140% / 2): the unit is a process
