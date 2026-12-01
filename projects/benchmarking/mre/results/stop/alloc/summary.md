# Process, allocation or data? (E2)

Per process: groups A (seed 0), B (seed 0, new allocation) and C (seed 1) of the same kernel, 10 s blocks in the order ABCCBAABCCBAABCCBA, after 30 s of gemm_pb; then 120 s idle and the same blocks again (pass 2). The first 1 s of each block is not used. B vs A and C vs A: mean of the paired differences within each ABC / CBA triple (+- standard error).

## gemm_pb

| process | A us | B us | C us | B vs A % | C vs A % | B vs A % (pass 2) | C vs A % (pass 2) | A pass 2 vs 1 % | A block SD % | first XCD A/B/C (pass 1) | (pass 2) | A set 0 x | B set 0 x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 188.474 | 189.397 | 188.858 | +0.490 +- 0.038 | +0.204 +- 0.036 | +0.531 | +0.294 | -0.133 | 0.141 | 7/7/7 | 7/7/7 | 0x7f7646e00000 | 0x7f759d800000 |
| 1 | 189.720 | 189.398 | 189.344 | -0.170 +- 0.063 | -0.198 +- 0.051 | -0.125 | -0.145 | -0.229 | 0.102 | 7/7/7 | 7/7/7 | 0x7ee136e00000 | 0x7ee092c00000 |
| 2 | 189.421 | 189.907 | 189.429 | +0.257 +- 0.077 | +0.004 +- 0.048 | +0.310 | +0.066 | -0.269 | 0.092 | 7/7/7 | 7/7/7 | 0x7f9682e00000 | 0x7f95da400000 |
| 3 | 189.485 | 189.514 | 189.764 | +0.015 +- 0.070 | +0.148 +- 0.069 | +0.041 | +0.159 | -0.159 | 0.080 | 7/7/7 | 7/7/7 | 0x7f6d22e00000 | 0x7f6c79800000 |

- A across processes (same seed, same arguments): 0.658% (max - min) / mean; all groups of all processes: 0.757%.
- Mean |B vs A| (allocation only): 0.233%; mean |C vs A|: 0.139%; mean |A pass 2 vs pass 1|: 0.198%.

## gemm_short

| process | A us | B us | C us | B vs A % | C vs A % | B vs A % (pass 2) | C vs A % (pass 2) | A pass 2 vs 1 % | A block SD % | first XCD A/B/C (pass 1) | (pass 2) | A set 0 x | B set 0 x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 12.970 | 13.017 | 13.038 | +0.364 +- 0.024 | +0.524 +- 0.032 | +0.381 | +0.531 | +0.023 | 0.039 | 7/7/7 | 7/7/7 | 0x7f7949200000 | 0x7f38d4a00000 |
| 1 | 12.935 | 12.934 | 13.017 | -0.009 +- 0.032 | +0.635 +- 0.041 | +0.007 | +0.640 | -0.224 | 0.074 | 7/7/7 | 7/7/7 | 0x7ef755400000 | 0x7ef6ea200000 |
| 2 | 12.910 | 12.931 | 12.913 | +0.163 +- 0.028 | +0.025 +- 0.035 | +0.159 | +0.010 | +0.057 | 0.040 | 7/7/7 | 7/7/7 | 0x7f3d75400000 | 0x7efd00c00000 |
| 3 | 12.984 | 13.020 | 13.075 | +0.278 +- 0.047 | +0.703 +- 0.045 | +0.347 | +0.808 | +0.030 | 0.095 | 7/7/7 | 7/7/7 | 0x7fba69400000 | 0x7f79f4e00000 |

- A across processes (same seed, same arguments): 0.570% (max - min) / mean; all groups of all processes: 1.273%.
- Mean |B vs A| (allocation only): 0.204%; mean |C vs A|: 0.472%; mean |A pass 2 vs pass 1|: 0.083%.

