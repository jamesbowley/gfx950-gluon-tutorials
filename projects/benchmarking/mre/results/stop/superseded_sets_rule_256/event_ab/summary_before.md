# An event after every replay against none

40 windows of about 1 s per kernel, alternately with an event after every replay (on) and without (off), ABBA order, after 2 s of warm-up. Difference: on minus off, paired within blocks; 95% CI over the pairs. us per event: the difference per replay.

| kernel | dispatches per replay | replays per window | off us | on us | on - off % | 95% CI % | us per event | window SD (off) % |
|---|---|---|---|---|---|---|---|---|
| gemm_pb | 24 | 211 | 188.5994 | 188.7158 | +0.062 | 0.052 | +2.79 | 0.256 |
| gemm_lp | 32 | 226 | 139.1467 | 139.3124 | +0.119 | 0.044 | +5.30 | 0.123 |
| gemm_short | 324 | 240 | 12.0297 | 12.0415 | +0.098 | 0.021 | +3.83 | 0.042 |
| skinny64 | 24 | 208 | 198.3347 | 198.4908 | +0.079 | 0.044 | +3.75 | 0.097 |
| read1g | 24 | 238 | 174.1590 | 174.3434 | +0.106 | 0.019 | +4.43 | 0.033 |
| read64 | 344 | 247 | 11.7501 | 11.7517 | +0.014 | 0.118 | +0.55 | 0.257 |
