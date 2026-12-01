# Allocation and process (stage 3)

Per process and kernel: 8 rings (same data, separate allocations), one block each per round, 2 rounds (shuffled, then mirrored), after 60 s of the kernel. Components: nested analysis of variance on block means (% of the grand mean); intervals 95%.

| kernel | processes | rings | block s | mean us | block SD % | allocation SD % | process SD % | p (allocation = 0) | p (process = 0) | unit |
|---|---|---|---|---|---|---|---|---|---|---|
| gemm_pb | 6 | 8 | 10 | 187.436 | 0.081 (0.067 to 0.101) | 0.177 (0.126 to 0.244) | 0.017 (0.000 to 0.155) | 1.3e-13 | 0.39 | process |
| gemm_short | 6 | 8 | 10 | 12.977 | 0.036 (0.030 to 0.045) | 0.615 (0.458 to 0.830) | 0.000 (0.000 to 0.417) | 1.8e-53 | 0.58 | process |
| read64 | 6 | 8 | 10 | 11.765 | 0.207 (0.172 to 0.258) | 0.000 (0.000 to 0.130) | 0.197 (0.108 to 0.503) | 0.51 | 1e-08 | process |
| skinny64_nt | 6 | 8 | 10 | 180.145 | 0.112 (0.093 to 0.140) | 0.260 (0.187 to 0.358) | 0.149 (0.041 to 0.430) | 1.4e-14 | 0.011 | process |

- **gemm_pb:** process SD upper bound 0.155% >= half the allocation SD (0.177% / 2): the unit is a process
- **gemm_short:** process SD upper bound 0.417% >= half the allocation SD (0.615% / 2): the unit is a process
- **read64:** process SD upper bound 0.503% >= half the allocation SD (0.000% / 2): the unit is a process
- **skinny64_nt:** process SD upper bound 0.430% >= half the allocation SD (0.260% / 2): the unit is a process
