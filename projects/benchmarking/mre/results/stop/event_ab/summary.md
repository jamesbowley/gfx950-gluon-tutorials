# An event after every replay against none

40 windows of about 1 s per kernel, alternately with an event after every replay (on) and without (off), ABBA order, after 2 s of warm-up. Difference: on minus off, paired within blocks; 95% CI over the pairs. us per event: the difference per replay.

| kernel | dispatches per replay | replays per window | off us | on us | on - off % | 95% CI % | us per event | window SD (off) % |
|---|---|---|---|---|---|---|---|---|
| gemm_pb | 24 | 211 | 188.5994 | 188.7158 | +0.062 | 0.052 | +2.79 | 0.256 |
| gemm_lp | 36 | 201 | 139.1533 | 139.2684 | +0.083 | 0.026 | +4.14 | 0.104 |
| gemm_short | 297 | 237 | 13.0366 | 13.0529 | +0.125 | 0.023 | +4.84 | 0.044 |
| skinny64 | 24 | 208 | 198.3347 | 198.4908 | +0.079 | 0.044 | +3.75 | 0.097 |
| gemm_short_pb | 132 | 214 | 32.4720 | 32.4968 | +0.076 | 0.037 | +3.27 | 0.084 |
| skinny64_nt | 24 | 231 | 179.1389 | 179.3353 | +0.110 | 0.046 | +4.71 | 0.071 |
| read1g | 24 | 238 | 174.1590 | 174.3434 | +0.106 | 0.019 | +4.43 | 0.033 |
| read64 | 333 | 254 | 11.7701 | 11.7789 | +0.074 | 0.065 | +2.92 | 0.226 |
