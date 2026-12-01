# Allocation with fixed data, and zeroed inputs (E2b)

Groups: A seed 0, B seed 0 (new allocation), Y zeros, Z zeros (new allocation); 10 s blocks ABYZZYBAABYZZYBA after 30 s of gemm_pb, then 120 s idle and again (pass 2). Differences: mean over the ABYZ / ZYBA groups of the paired blocks (+- standard error).

## gemm_pb

| process | A us | B us | Y us | Z us | B vs A % | Z vs Y % | Y vs A % | B vs A % (pass 2) | Z vs Y % (pass 2) | A pass 2 vs 1 % | W (A / Y) | slowest XCD MHz (A / Y) | first XCD A/B/Y/Z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 188.888 | 189.073 | 153.122 | 154.445 | +0.098 +- 0.109 | +0.864 +- 0.085 | -18.93 | +0.201 | +0.642 | -0.211 | 1401 / 966 | 1581 / 2184 | 7/7/7/7 |
| 1 | 189.068 | 188.785 | 153.053 | 154.520 | -0.149 +- 0.091 | +0.959 +- 0.050 | -19.05 | -0.064 | +1.164 | -0.165 | 1401 / 965 | 1581 / 2185 | 7/7/7/7 |
| 2 | 189.463 | 188.825 | 152.479 | 154.321 | -0.337 +- 0.070 | +1.208 +- 0.048 | -19.52 | -0.264 | +1.112 | -0.241 | 1401 / 967 | 1576 / 2183 | 7/7/7/7 |
| 3 | 188.480 | 189.333 | 153.305 | 155.468 | +0.453 +- 0.097 | +1.411 +- 0.097 | -18.66 | +0.481 | +1.393 | -0.185 | 1401 / 965 | 1584 / 2187 | 7/7/7/7 |

- A across processes (same seed, same arguments): 0.520%; Y (zeros) across processes: 0.540%.
- Mean |B vs A|: 0.259%; mean |Z vs Y|: 1.111%.

## gemm_short

| process | A us | B us | Y us | Z us | B vs A % | Z vs Y % | Y vs A % | B vs A % (pass 2) | Z vs Y % (pass 2) | A pass 2 vs 1 % | W (A / Y) | slowest XCD MHz (A / Y) | first XCD A/B/Y/Z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 12.944 | 13.009 | 12.703 | 12.732 | +0.496 +- 0.052 | +0.226 +- 0.040 | -1.87 | +0.537 | +0.234 | +0.083 | 1263 / 795 | 2083 / 2289 | 7/7/7/7 |
| 1 | 12.973 | 12.982 | 12.698 | 12.703 | +0.074 +- 0.036 | +0.041 +- 0.022 | -2.12 | +0.113 | +0.061 | -0.320 | 1261 / 794 | 2086 / 2288 | 7/7/7/7 |
| 2 | 13.024 | 12.996 | 12.613 | 12.534 | -0.217 +- 0.036 | -0.627 +- 0.027 | -3.16 | -0.306 | -0.664 | +0.098 | 1259 / 798 | 2083 / 2292 | 7/7/7/7 |
| 3 | 12.964 | 12.932 | 12.580 | 12.568 | -0.247 +- 0.033 | -0.095 +- 0.013 | -2.96 | -0.273 | -0.131 | -0.183 | 1264 / 795 | 2088 / 2276 | 7/7/7/7 |

- A across processes (same seed, same arguments): 0.615%; Y (zeros) across processes: 0.972%.
- Mean |B vs A|: 0.258%; mean |Z vs Y|: 0.247%.

