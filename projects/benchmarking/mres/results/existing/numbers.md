# Numbers behind the figures in results/existing

Written by `mres/existing_results.py` from `mre/results/stop` (MI355X). % against each run's late level (its last 60 s) unless stated.

## Part 1: cold long runs

| kernel | cold runs | 1-10 s mean % | 1-10 s range % | fit A % | fit tau s | PPT steady | sources |
|---|---|---|---|---|---|---|---|
| gemm_pb | 18 | -0.87 | -1.01 to -0.73 | -0.95 | 39 | 1.00 | long, long900, repeat, start/alone, thermal |
| gemm_lp | 9 | -0.09 | -0.20 to +0.07 | -0.14 | 8 | 0.00 | long, start/alone, thermal |
| read64 | 19 | -0.40 | -1.16 to +0.40 | -0.46 | 31 | 0.00 | long, long1800, long900, repeat, start/alone |
| skinny64_nt | 19 | +0.11 | -0.41 to +0.71 | +0.13 | 20 | 0.61 | long, long1800, long900, repeat, start/alone |
| gemm_short_pb | 15 | -0.45 | -0.60 to -0.26 | -0.45 | 50 | 0.80 | long, long900, repeat, start/alone |
| gemm_short | 13 | -0.05 | -0.15 to +0.03 | -0.05 | 79 | 0.21 | long, repeat, start/alone |
| skinny64 | 8 | +0.15 | +0.05 to +0.27 | +0.20 | 113 | 0.21 | long, start/alone |
| read1g | 16 | +0.10 | -0.03 to +0.66 | +0.17 | 300 | 0.00 | long, long1800, repeat, start/alone, thermal |

## Part 1: warm-up detectors on every start

err: result against the run's late level; hot: start/alone b2b, and cold runs of 600 s or more entered 300 s in.

| detector | kernel | start | starts | median stop s | max stop s | mean err % | worst abs err % |
|---|---|---|---|---|---|---|---|
| fixed 0.5 s + 2 s | gemm_pb | cold | 18 | 2 | 2 | -1.153 | 1.397 |
| fixed 0.5 s + 2 s | gemm_pb | hot | 14 | 2 | 2 | -0.153 | 0.898 |
| fixed 0.5 s + 2 s | gemm_lp | cold | 9 | 2 | 2 | -0.064 | 0.231 |
| fixed 0.5 s + 2 s | gemm_lp | hot | 5 | 2 | 2 | +0.078 | 0.253 |
| fixed 0.5 s + 2 s | read64 | cold | 19 | 2 | 2 | -0.507 | 1.154 |
| fixed 0.5 s + 2 s | read64 | hot | 15 | 2 | 2 | -0.150 | 0.997 |
| fixed 0.5 s + 2 s | skinny64_nt | cold | 19 | 2 | 2 | +0.119 | 0.925 |
| fixed 0.5 s + 2 s | skinny64_nt | hot | 15 | 2 | 2 | +0.123 | 0.754 |
| fixed 0.5 s + 2 s | gemm_short_pb | cold | 15 | 2 | 2 | -0.558 | 0.788 |
| fixed 0.5 s + 2 s | gemm_short_pb | hot | 11 | 2 | 2 | -0.054 | 0.317 |
| fixed 0.5 s + 2 s | gemm_short | cold | 13 | 2 | 2 | -0.054 | 0.138 |
| fixed 0.5 s + 2 s | gemm_short | hot | 9 | 2 | 2 | -0.004 | 0.119 |
| fixed 0.5 s + 2 s | skinny64 | cold | 8 | 2 | 2 | +0.127 | 0.284 |
| fixed 0.5 s + 2 s | skinny64 | hot | 4 | 2 | 2 | +0.083 | 0.188 |
| fixed 0.5 s + 2 s | read1g | cold | 16 | 2 | 2 | +0.101 | 0.656 |
| fixed 0.5 s + 2 s | read1g | hot | 12 | 2 | 2 | +0.109 | 0.367 |
| fixed 10 s + 30 s | gemm_pb | cold | 18 | 40 | 40 | -0.476 | 0.661 |
| fixed 10 s + 30 s | gemm_pb | hot | 14 | 40 | 40 | -0.036 | 0.206 |
| fixed 10 s + 30 s | gemm_lp | cold | 9 | 40 | 40 | -0.004 | 0.136 |
| fixed 10 s + 30 s | gemm_lp | hot | 5 | 40 | 40 | +0.049 | 0.100 |
| fixed 10 s + 30 s | read64 | cold | 19 | 40 | 40 | -0.192 | 0.904 |
| fixed 10 s + 30 s | read64 | hot | 15 | 40 | 40 | -0.044 | 0.483 |
| fixed 10 s + 30 s | skinny64_nt | cold | 19 | 40 | 40 | +0.040 | 0.906 |
| fixed 10 s + 30 s | skinny64_nt | hot | 15 | 40 | 40 | +0.086 | 0.725 |
| fixed 10 s + 30 s | gemm_short_pb | cold | 15 | 40 | 40 | -0.256 | 0.390 |
| fixed 10 s + 30 s | gemm_short_pb | hot | 11 | 40 | 40 | -0.039 | 0.177 |
| fixed 10 s + 30 s | gemm_short | cold | 13 | 40 | 40 | -0.039 | 0.172 |
| fixed 10 s + 30 s | gemm_short | hot | 9 | 40 | 40 | -0.015 | 0.066 |
| fixed 10 s + 30 s | skinny64 | cold | 8 | 40 | 40 | +0.137 | 0.299 |
| fixed 10 s + 30 s | skinny64 | hot | 4 | 40 | 40 | +0.083 | 0.146 |
| fixed 10 s + 30 s | read1g | cold | 16 | 40 | 40 | +0.089 | 0.588 |
| fixed 10 s + 30 s | read1g | hot | 12 | 40 | 40 | +0.113 | 0.348 |
| fixed 60 s + 33 s | gemm_pb | cold | 18 | 93 | 93 | -0.158 | 0.257 |
| fixed 60 s + 33 s | gemm_pb | hot | 14 | 93 | 93 | +0.000 | 0.096 |
| fixed 60 s + 33 s | gemm_lp | cold | 5 | 93 | 93 | +0.036 | 0.118 |
| fixed 60 s + 33 s | gemm_lp | hot | 1 | 93 | 93 | -0.011 | 0.011 |
| fixed 60 s + 33 s | read64 | cold | 19 | 93 | 93 | -0.096 | 0.816 |
| fixed 60 s + 33 s | read64 | hot | 15 | 93 | 93 | -0.015 | 0.505 |
| fixed 60 s + 33 s | skinny64_nt | cold | 19 | 93 | 93 | -0.024 | 0.576 |
| fixed 60 s + 33 s | skinny64_nt | hot | 15 | 93 | 93 | +0.094 | 0.712 |
| fixed 60 s + 33 s | gemm_short_pb | cold | 15 | 93 | 93 | -0.099 | 0.228 |
| fixed 60 s + 33 s | gemm_short_pb | hot | 11 | 93 | 93 | -0.028 | 0.151 |
| fixed 60 s + 33 s | gemm_short | cold | 9 | 93 | 93 | -0.026 | 0.132 |
| fixed 60 s + 33 s | gemm_short | hot | 5 | 93 | 93 | +0.004 | 0.023 |
| fixed 60 s + 33 s | skinny64 | cold | 8 | 93 | 93 | +0.145 | 0.287 |
| fixed 60 s + 33 s | skinny64 | hot | 4 | 93 | 93 | +0.092 | 0.158 |
| fixed 60 s + 33 s | read1g | cold | 12 | 93 | 93 | +0.094 | 0.542 |
| fixed 60 s + 33 s | read1g | hot | 8 | 93 | 93 | +0.101 | 0.289 |
| windows of 10 s agree within 0.25% | gemm_pb | cold | 18 | 21 | 31 | -0.566 | 1.045 |
| windows of 10 s agree within 0.25% | gemm_pb | hot | 14 | 20 | 24 | -0.088 | 0.382 |
| windows of 10 s agree within 0.25% | gemm_lp | cold | 9 | 20 | 20 | -0.029 | 0.215 |
| windows of 10 s agree within 0.25% | gemm_lp | hot | 5 | 20 | 20 | +0.064 | 0.147 |
| windows of 10 s agree within 0.25% | read64 | cold | 19 | 20 | 31 | -0.253 | 1.016 |
| windows of 10 s agree within 0.25% | read64 | hot | 15 | 20 | 26 | -0.056 | 0.559 |
| windows of 10 s agree within 0.25% | skinny64_nt | cold | 19 | 20 | 28 | +0.062 | 0.912 |
| windows of 10 s agree within 0.25% | skinny64_nt | hot | 15 | 20 | 20 | +0.087 | 0.736 |
| windows of 10 s agree within 0.25% | gemm_short_pb | cold | 15 | 20 | 20 | -0.316 | 0.461 |
| windows of 10 s agree within 0.25% | gemm_short_pb | hot | 11 | 20 | 20 | -0.032 | 0.221 |
| windows of 10 s agree within 0.25% | gemm_short | cold | 13 | 20 | 20 | -0.047 | 0.244 |
| windows of 10 s agree within 0.25% | gemm_short | hot | 9 | 20 | 20 | -0.020 | 0.084 |
| windows of 10 s agree within 0.25% | skinny64 | cold | 8 | 20 | 20 | +0.152 | 0.294 |
| windows of 10 s agree within 0.25% | skinny64 | hot | 4 | 20 | 20 | +0.062 | 0.126 |
| windows of 10 s agree within 0.25% | read1g | cold | 16 | 20 | 20 | +0.096 | 0.615 |
| windows of 10 s agree within 0.25% | read1g | hot | 12 | 20 | 20 | +0.116 | 0.338 |
| windows of 33 s agree within 0.25% | gemm_pb | cold | 18 | 74 | 89 | -0.219 | 0.339 |
| windows of 33 s agree within 0.25% | gemm_pb | hot | 14 | 66 | 66 | -0.011 | 0.153 |
| windows of 33 s agree within 0.25% | gemm_lp | cold | 5 | 66 | 66 | +0.041 | 0.138 |
| windows of 33 s agree within 0.25% | gemm_lp | hot | 1 | 66 | 66 | +0.013 | 0.013 |
| windows of 33 s agree within 0.25% | read64 | cold | 19 | 66 | 101 | -0.041 | 0.696 |
| windows of 33 s agree within 0.25% | read64 | hot | 15 | 66 | 75 | -0.017 | 0.465 |
| windows of 33 s agree within 0.25% | skinny64_nt | cold | 19 | 66 | 67 | +0.021 | 0.776 |
| windows of 33 s agree within 0.25% | skinny64_nt | hot | 15 | 66 | 66 | +0.094 | 0.727 |
| windows of 33 s agree within 0.25% | gemm_short_pb | cold | 15 | 66 | 70 | -0.155 | 0.293 |
| windows of 33 s agree within 0.25% | gemm_short_pb | hot | 11 | 66 | 66 | -0.032 | 0.156 |
| windows of 33 s agree within 0.25% | gemm_short | cold | 9 | 66 | 66 | -0.039 | 0.160 |
| windows of 33 s agree within 0.25% | gemm_short | hot | 5 | 66 | 66 | -0.017 | 0.045 |
| windows of 33 s agree within 0.25% | skinny64 | cold | 8 | 66 | 66 | +0.145 | 0.280 |
| windows of 33 s agree within 0.25% | skinny64 | hot | 4 | 66 | 66 | +0.106 | 0.195 |
| windows of 33 s agree within 0.25% | read1g | cold | 12 | 66 | 66 | +0.094 | 0.508 |
| windows of 33 s agree within 0.25% | read1g | hot | 8 | 66 | 66 | +0.117 | 0.351 |
| windows of 10 s, or 33 s at the power limit | gemm_pb | cold | 18 | 74 | 89 | -0.219 | 0.339 |
| windows of 10 s, or 33 s at the power limit | gemm_pb | hot | 14 | 66 | 66 | -0.011 | 0.153 |
| windows of 10 s, or 33 s at the power limit | gemm_lp | cold | 9 | 20 | 20 | -0.029 | 0.215 |
| windows of 10 s, or 33 s at the power limit | gemm_lp | hot | 5 | 20 | 20 | +0.064 | 0.147 |
| windows of 10 s, or 33 s at the power limit | read64 | cold | 19 | 20 | 31 | -0.253 | 1.016 |
| windows of 10 s, or 33 s at the power limit | read64 | hot | 15 | 20 | 26 | -0.056 | 0.559 |
| windows of 10 s, or 33 s at the power limit | skinny64_nt | cold | 19 | 66 | 67 | +0.021 | 0.776 |
| windows of 10 s, or 33 s at the power limit | skinny64_nt | hot | 15 | 66 | 66 | +0.094 | 0.727 |
| windows of 10 s, or 33 s at the power limit | gemm_short_pb | cold | 15 | 66 | 70 | -0.155 | 0.293 |
| windows of 10 s, or 33 s at the power limit | gemm_short_pb | hot | 11 | 66 | 66 | -0.032 | 0.156 |
| windows of 10 s, or 33 s at the power limit | gemm_short | cold | 13 | 20 | 20 | -0.047 | 0.244 |
| windows of 10 s, or 33 s at the power limit | gemm_short | hot | 9 | 20 | 20 | -0.020 | 0.084 |
| windows of 10 s, or 33 s at the power limit | skinny64 | cold | 8 | 20 | 20 | +0.152 | 0.294 |
| windows of 10 s, or 33 s at the power limit | skinny64 | hot | 4 | 20 | 20 | +0.062 | 0.126 |
| windows of 10 s, or 33 s at the power limit | read1g | cold | 16 | 20 | 20 | +0.096 | 0.615 |
| windows of 10 s, or 33 s at the power limit | read1g | hot | 12 | 20 | 20 | +0.116 | 0.338 |
| slope under 0.25% over 30 s | gemm_pb | cold | 18 | 44 | 58 | -0.420 | 0.672 |
| slope under 0.25% over 30 s | gemm_pb | hot | 14 | 30 | 42 | -0.055 | 0.313 |
| slope under 0.25% over 30 s | gemm_lp | cold | 9 | 30 | 37 | -0.021 | 0.115 |
| slope under 0.25% over 30 s | gemm_lp | hot | 5 | 30 | 36 | +0.063 | 0.100 |
| slope under 0.25% over 30 s | read64 | cold | 19 | 41 | 73 | -0.120 | 0.887 |
| slope under 0.25% over 30 s | read64 | hot | 15 | 31 | 51 | -0.046 | 0.595 |
| slope under 0.25% over 30 s | skinny64_nt | cold | 19 | 30 | 40 | +0.060 | 0.862 |
| slope under 0.25% over 30 s | skinny64_nt | hot | 15 | 30 | 30 | +0.094 | 0.695 |
| slope under 0.25% over 30 s | gemm_short_pb | cold | 15 | 35 | 50 | -0.282 | 0.409 |
| slope under 0.25% over 30 s | gemm_short_pb | hot | 11 | 30 | 30 | -0.044 | 0.206 |
| slope under 0.25% over 30 s | gemm_short | cold | 13 | 30 | 30 | -0.045 | 0.172 |
| slope under 0.25% over 30 s | gemm_short | hot | 9 | 30 | 30 | -0.013 | 0.074 |
| slope under 0.25% over 30 s | skinny64 | cold | 8 | 30 | 30 | +0.146 | 0.284 |
| slope under 0.25% over 30 s | skinny64 | hot | 4 | 30 | 30 | +0.078 | 0.140 |
| slope under 0.25% over 30 s | read1g | cold | 16 | 30 | 34 | +0.091 | 0.627 |
| slope under 0.25% over 30 s | read1g | hot | 12 | 30 | 30 | +0.118 | 0.358 |
| slope under 0.25% over 60 s | gemm_pb | cold | 18 | 85 | 99 | -0.245 | 0.420 |
| slope under 0.25% over 60 s | gemm_pb | hot | 14 | 60 | 81 | -0.017 | 0.186 |
| slope under 0.25% over 60 s | gemm_lp | cold | 9 | 60 | 60 | -0.009 | 0.121 |
| slope under 0.25% over 60 s | gemm_lp | hot | 5 | 60 | 60 | +0.052 | 0.106 |
| slope under 0.25% over 60 s | read64 | cold | 19 | 74 | 121 | -0.078 | 0.789 |
| slope under 0.25% over 60 s | read64 | hot | 15 | 67 | 111 | -0.042 | 0.435 |
| slope under 0.25% over 60 s | skinny64_nt | cold | 19 | 60 | 114 | +0.016 | 0.856 |
| slope under 0.25% over 60 s | skinny64_nt | hot | 15 | 60 | 60 | +0.094 | 0.711 |
| slope under 0.25% over 60 s | gemm_short_pb | cold | 15 | 68 | 83 | -0.199 | 0.327 |
| slope under 0.25% over 60 s | gemm_short_pb | hot | 11 | 60 | 60 | -0.038 | 0.168 |
| slope under 0.25% over 60 s | gemm_short | cold | 13 | 60 | 60 | -0.038 | 0.160 |
| slope under 0.25% over 60 s | gemm_short | hot | 9 | 60 | 60 | -0.010 | 0.059 |
| slope under 0.25% over 60 s | skinny64 | cold | 8 | 60 | 60 | +0.142 | 0.284 |
| slope under 0.25% over 60 s | skinny64 | hot | 4 | 60 | 68 | +0.097 | 0.138 |
| slope under 0.25% over 60 s | read1g | cold | 16 | 60 | 63 | +0.081 | 0.565 |
| slope under 0.25% over 60 s | read1g | hot | 12 | 60 | 60 | +0.107 | 0.357 |

## Part 2: Allan deviation of the steady part

| kernel | run | steady s | tau 1 s | tau 10 s | tau 33 s | tau about 150 s | floor |
|---|---|---|---|---|---|---|---|
| gemm_pb | repeat/gemm_pb_p0_r0 | 600 | 0.077 | 0.060 | 0.020 | 0.012 (at 150 s) | 0.012 at 122.2 s |
| gemm_pb | repeat/gemm_pb_p0_r1 | 600 | 0.078 | 0.055 | 0.019 | 0.033 (at 150 s) | 0.018 at 66.0 s |
| gemm_pb | repeat/gemm_pb_p0_r2 | 600 | 0.079 | 0.051 | 0.020 | 0.010 (at 150 s) | 0.010 at 99.5 s |
| gemm_pb | repeat/gemm_pb_p0_r3 | 600 | 0.079 | 0.053 | 0.017 | 0.009 (at 150 s) | 0.009 at 150.0 s |
| gemm_pb | repeat/gemm_pb_p0_r4 | 600 | 0.075 | 0.048 | 0.018 | 0.012 (at 150 s) | 0.012 at 150.0 s |
| gemm_pb | long900/gemm_pb_r0 | 600 | 0.103 | 0.121 | 0.021 | 0.024 (at 150 s) | 0.020 at 66.0 s |
| gemm_pb | long900/gemm_pb_r1 | 600 | 0.122 | 0.121 | 0.023 | 0.030 (at 150 s) | 0.020 at 66.0 s |
| gemm_pb | thermal/gemm_pb_s0_be5_p1 | 600 | 0.086 | 0.093 | 0.015 | 0.020 (at 150 s) | 0.014 at 66.0 s |
| gemm_pb | thermal/gemm_pb_s0_bf5_p0 | 600 | 0.109 | 0.166 | 0.017 | 0.019 (at 150 s) | 0.012 at 99.5 s |
| gemm_pb | thermal/gemm_pb_s0_bf5_p1 | 600 | 0.111 | 0.175 | 0.021 | 0.026 (at 150 s) | 0.018 at 66.0 s |
| gemm_lp | long/gemm_lp_r0 | 180 | 0.048 | 0.082 | 0.013 | 0.024 (at 45 s) | 0.013 at 31.7 s |
| gemm_lp | long/gemm_lp_r1 | 180 | 0.044 | 0.085 | 0.012 | 0.028 (at 45 s) | 0.012 at 31.7 s |
| gemm_lp | long/gemm_lp_r2 | 180 | 0.064 | 0.104 | 0.014 | 0.030 (at 45 s) | 0.014 at 31.7 s |
| gemm_lp | long/gemm_lp_r3 | 180 | 0.066 | 0.109 | 0.024 | 0.027 (at 45 s) | 0.021 at 37.8 s |
| gemm_lp | thermal/gemm_lp_s0_bf5_p0 | 600 | 0.044 | 0.078 | 0.013 | 0.014 (at 150 s) | 0.013 at 99.5 s |
| read64 | repeat/read64_p0_r0 | 600 | 0.145 | 0.100 | 0.090 | 0.153 (at 150 s) | 0.088 at 29.0 s |
| read64 | repeat/read64_p0_r1 | 600 | 0.124 | 0.102 | 0.130 | 0.144 (at 150 s) | 0.095 at 5.6 s |
| read64 | repeat/read64_p0_r2 | 600 | 0.130 | 0.119 | 0.116 | 0.099 (at 150 s) | 0.099 at 150.0 s |
| read64 | repeat/read64_p0_r3 | 600 | 0.132 | 0.108 | 0.134 | 0.167 (at 150 s) | 0.107 at 10.4 s |
| read64 | repeat/read64_p0_r4 | 600 | 0.131 | 0.129 | 0.167 | 0.106 (at 150 s) | 0.106 at 150.0 s |
| read64 | long900/read64_r0 | 600 | 0.132 | 0.112 | 0.106 | 0.038 (at 150 s) | 0.038 at 150.0 s |
| read64 | long900/read64_r1 | 600 | 0.133 | 0.117 | 0.091 | 0.086 (at 150 s) | 0.086 at 150.0 s |
| read64 | long1800/read64_cold_bf5_p0 | 1500 | 0.151 | 0.119 | 0.118 | 0.088 (at 150 s) | 0.078 at 237.3 s |
| read64 | long1800/read64_cold_bf5_p1 | 1500 | 0.152 | 0.126 | 0.155 | 0.093 (at 150 s) | 0.080 at 298.3 s |
| read64 | long1800/read64_cold_bf5_p2 | 1500 | 0.143 | 0.121 | 0.142 | 0.127 (at 150 s) | 0.066 at 375.0 s |
| read64 | long1800/read64_cold_bf5_p3 | 1500 | 0.127 | 0.108 | 0.124 | 0.117 (at 150 s) | 0.080 at 298.3 s |
| skinny64_nt | repeat/skinny64_nt_p0_r0 | 600 | 0.095 | 0.058 | 0.086 | 0.144 (at 150 s) | 0.058 at 8.5 s |
| skinny64_nt | repeat/skinny64_nt_p0_r1 | 600 | 0.091 | 0.037 | 0.047 | 0.076 (at 150 s) | 0.037 at 12.8 s |
| skinny64_nt | repeat/skinny64_nt_p0_r2 | 600 | 0.094 | 0.043 | 0.061 | 0.078 (at 150 s) | 0.043 at 12.8 s |
| skinny64_nt | repeat/skinny64_nt_p0_r3 | 600 | 0.090 | 0.053 | 0.058 | 0.053 (at 150 s) | 0.052 at 12.8 s |
| skinny64_nt | repeat/skinny64_nt_p0_r4 | 600 | 0.093 | 0.094 | 0.174 | 0.262 (at 150 s) | 0.074 at 3.7 s |
| skinny64_nt | long900/skinny64_nt_r0 | 600 | 0.082 | 0.049 | 0.065 | 0.140 (at 150 s) | 0.045 at 6.9 s |
| skinny64_nt | long900/skinny64_nt_r1 | 600 | 0.100 | 0.101 | 0.185 | 0.320 (at 150 s) | 0.077 at 2.5 s |
| skinny64_nt | long1800/skinny64_nt_cold_bf5_p0 | 1500 | 0.091 | 0.064 | 0.074 | 0.140 (at 150 s) | 0.060 at 6.1 s |
| skinny64_nt | long1800/skinny64_nt_cold_bf5_p1 | 1500 | 0.088 | 0.047 | 0.054 | 0.097 (at 150 s) | 0.047 at 12.1 s |
| skinny64_nt | long1800/skinny64_nt_cold_bf5_p2 | 1500 | 0.080 | 0.044 | 0.053 | 0.124 (at 150 s) | 0.044 at 9.6 s |
| skinny64_nt | long1800/skinny64_nt_cold_bf5_p3 | 1500 | 0.081 | 0.042 | 0.052 | 0.101 (at 150 s) | 0.041 at 12.1 s |

## Part 2: Separation SD of 33 s means (%)

| kernel | runs | 33 s apart | 100 s | 300 s | 600 s | 1200 s | between repeats, one allocation |
|---|---|---|---|---|---|---|---|
| gemm_pb | 10 | 0.019 | 0.023 | n/a | n/a | n/a | 0.064 (10 pairs, 33 min) |
| gemm_lp | 5 | 0.013 | 0.017 | n/a | n/a | n/a | n/a |
| read64 | 11 | 0.125 | 0.187 | 0.164 | 0.199 | n/a | 0.209 (10 pairs, 32 min) |
| skinny64_nt | 11 | 0.059 | 0.113 | 0.185 | 0.259 | n/a | 0.222 (10 pairs, 33 min) |

## Part 2: Time per set (sets/)

| kernel | sets | laps | SD between sets % | measurement part % | real % | range % | if independent: 8-set ring % | 32 sets % | 100 sets % |
|---|---|---|---|---|---|---|---|---|---|
| gemm_pb | 100 | 298 | 0.337 | 0.186 | 0.280 | -0.88 to +0.72 | 0.099 | 0.050 | 0.028 |
| skinny64 | 63 | 298 | 0.583 | 0.230 | 0.536 | -1.36 to +0.90 | 0.189 | 0.095 | 0.054 |
| skinny64_nt | 63 | 298 | 0.762 | 0.224 | 0.728 | -1.36 to +1.65 | 0.257 | 0.129 | 0.073 |

## Part 2: Ring SD against sets per ring (ringsize/)

| kernel | sets | rings | ring SD % (95%) | block noise part % | 1 / sqrt(N) from the smallest % |
|---|---|---|---|---|---|
| gemm_pb | 8 | 8 | 0.131 (0.085 to 0.289) | 0.054 | 0.131 |
| gemm_pb | 16 | 8 | 0.101 (0.065 to 0.222) | 0.128 | 0.093 |
| gemm_pb | 32 | 8 | 0.089 (0.057 to 0.196) | 0.068 | 0.066 |
| gemm_pb | 64 | 8 | 0.072 (0.047 to 0.159) | 0.120 | 0.046 |
| gemm_short | 33 | 8 | 0.260 (0.168 to 0.573) | 0.029 | 0.260 |
| gemm_short | 66 | 8 | 0.157 (0.101 to 0.346) | 0.034 | 0.184 |
| gemm_short | 132 | 8 | 0.189 (0.122 to 0.417) | 0.035 | 0.130 |
| gemm_short | 264 | 8 | 0.121 (0.078 to 0.267) | 0.025 | 0.092 |

## Part 2: Process, allocation and drift between runs (SD %, 95% interval)

| kernel | allocation: a new ring in the same process (nested) | process: a new process, beyond its rings (nested) | drift: the same allocation, repeats 20 to 30 min apart (repeat/) | one result between runs: new process, 100 sets, 0.5 s + 2 s (recipe/) | time between units |
|---|---|---|---|---|---|
| gemm_pb | 0.177 (0.126 to 0.244) | 0.017 (0.000 to 0.155) | 0.055 (0.033 to 0.159) | 0.118 (0.090 to 0.170) | nested 11 min, repeats 17 min |
| read64 | 0.000 (0.000 to 0.130) | 0.197 (0.108 to 0.503) | 0.127 (0.076 to 0.366) | 0.144 (0.110 to 0.208) | nested 11 min, repeats 16 min |
| skinny64_nt | 0.260 (0.187 to 0.358) | 0.149 (0.041 to 0.430) | 0.136 (0.082 to 0.392) | 0.085 (0.060 to 0.144) | nested 11 min, repeats 17 min |
| gemm_short_pb | n/a | n/a | 0.142 (0.085 to 0.409) | n/a | repeats 17 min |
| gemm_short | 0.615 (0.458 to 0.830) | 0.000 (0.000 to 0.417) | 0.105 (0.063 to 0.302) | 0.367 (0.260 to 0.623) | nested 11 min, repeats 16 min |
| read1g | n/a | n/a | 0.040 (0.024 to 0.116) | n/a | repeats 16 min |

## Part 2: Within one run: SD of the 1 s means by time scale (%)

| kernel | runs | fast noise, under 5 s | wobble, 5 to 99 s | wander and level shifts, over 99 s |
|---|---|---|---|---|
| gemm_pb | 10 | 0.084 | 0.113 | 0.023 |
| gemm_lp | 5 | 0.047 | 0.095 | 0.012 |
| read64 | 11 | 0.127 | 0.159 | 0.137 |
| skinny64_nt | 11 | 0.080 | 0.092 | 0.205 |
| gemm_short | 5 | 0.046 | 0.042 | 0.010 |

## Part 2: What moves one result (SD %)

| kernel | within one run: one 2 s mean | within one run: one 33 s mean | drift: two 33 s means 300 s apart | allocation (nested) | process (nested) | run to run (recipe) |
|---|---|---|---|---|---|---|
| gemm_pb | 0.136 | 0.029 | 0.034 | 0.177 | 0.017 | 0.118 |
| gemm_lp | 0.106 | 0.019 | 0.017 | n/a | n/a | n/a |
| read64 | 0.241 | 0.180 | 0.185 | 0.000 | 0.197 | 0.144 |
| skinny64_nt | 0.241 | 0.229 | 0.257 | 0.260 | 0.149 | 0.085 |
| gemm_short | 0.055 | 0.016 | 0.016 | 0.615 | 0.000 | 0.367 |

## Part 3: Regions of one long run

| kernel | run | s | warm-up (3 tau) s | discard for 0.25% (all cold runs) s | window test stops at | level shifts | sizes % |
|---|---|---|---|---|---|---|---|
| gemm_pb | long900/gemm_pb_r1 | 900 | 118 | 70 | 74 (-0.28%) | 0 | none |
| gemm_lp | thermal/gemm_lp_s0_bf5_p0 | 900 | 25 | 0 | 20 (+0.10%) | 0 | none |
| read64 | long1800/read64_cold_bf5_p2 | 1800 | 93 | 1680 | 20 (-0.58%) | 7 | -0.53, +0.55, -0.34, +0.40, -0.26, -0.62, +0.64 |
| skinny64_nt | long1800/skinny64_nt_cold_bf5_p2 | 1800 | 60 | 1400 | 66 (+0.14%) | 4 | -0.24, +0.21, -0.22, +0.26 |

## Part 3: Stop at t: worst |reported - late level| over cold runs (%), (runs long enough)

| kernel | rule | stop at 2.5 s | stop at 10 s | stop at 40 s | stop at 100 s | stop at 180 s | stop at 300 s | stop at 600 s | run-to-run SD % |
|---|---|---|---|---|---|---|---|---|---|
| gemm_pb | cumulative mean from the start | 1.29 (18) | 1.03 (18) | 0.75 (18) | 0.46 (18) | 0.29 (18) | 0.21 (10) | 0.12 (10) | 0.118 |
| gemm_pb | mean of the last 1 s | 1.41 (18) | 0.89 (18) | 0.51 (18) | 0.40 (18) | 0.56 (18) | 0.19 (10) | 0.27 (10) | 0.118 |
| gemm_pb | mean of the last 10 s | 1.29 (18) | 1.03 (18) | 0.49 (18) | 0.34 (18) | 0.14 (18) | 0.26 (10) | 0.19 (10) | 0.118 |
| gemm_pb | mean of the last 33 s | 1.29 (18) | 1.03 (18) | 0.67 (18) | 0.23 (18) | 0.09 (18) | 0.10 (10) | 0.09 (10) | 0.118 |
| gemm_pb | discard 60 s, then the mean to the stop | n/a | n/a | n/a | 0.29 (18) | 0.17 (18) | 0.13 (10) | 0.07 (10) | 0.118 |
| gemm_lp | cumulative mean from the start | 0.13 (5) | 0.17 (5) | 0.11 (5) | 0.12 (5) | 0.12 (5) | n/a | n/a | 0.374 |
| gemm_lp | mean of the last 1 s | 0.13 (5) | 0.26 (5) | 0.21 (5) | 0.25 (5) | 0.16 (5) | n/a | n/a | 0.374 |
| gemm_lp | mean of the last 10 s | 0.13 (5) | 0.17 (5) | 0.15 (5) | 0.16 (5) | 0.13 (5) | n/a | n/a | 0.374 |
| gemm_lp | mean of the last 33 s | 0.13 (5) | 0.17 (5) | 0.12 (5) | 0.12 (5) | 0.11 (5) | n/a | n/a | 0.374 |
| gemm_lp | discard 60 s, then the mean to the stop | n/a | n/a | n/a | 0.13 (5) | 0.12 (5) | n/a | n/a | 0.374 |
| read64 | cumulative mean from the start | 1.14 (19) | 1.15 (19) | 0.93 (19) | 0.84 (19) | 0.85 (19) | 0.83 (11) | 0.58 (11) | 0.144 |
| read64 | mean of the last 1 s | 1.22 (19) | 1.12 (19) | 0.92 (19) | 1.02 (19) | 0.64 (19) | 0.47 (11) | 0.67 (11) | 0.144 |
| read64 | mean of the last 10 s | 1.14 (19) | 1.15 (19) | 1.05 (19) | 1.07 (19) | 0.67 (19) | 0.45 (11) | 0.42 (11) | 0.144 |
| read64 | mean of the last 33 s | 1.14 (19) | 1.15 (19) | 0.91 (19) | 0.93 (19) | 0.77 (19) | 0.75 (11) | 0.37 (11) | 0.144 |
| read64 | discard 60 s, then the mean to the stop | n/a | n/a | n/a | 0.87 (19) | 0.86 (19) | 0.83 (11) | 0.55 (11) | 0.144 |
| skinny64_nt | cumulative mean from the start | 0.74 (19) | 0.69 (19) | 0.85 (19) | 0.63 (19) | 0.59 (19) | 0.45 (11) | 0.45 (11) | 0.085 |
| skinny64_nt | mean of the last 1 s | 0.94 (19) | 0.85 (19) | 0.90 (19) | 0.70 (19) | 0.55 (19) | 0.59 (11) | 0.62 (11) | 0.085 |
| skinny64_nt | mean of the last 10 s | 0.74 (19) | 0.69 (19) | 0.87 (19) | 0.61 (19) | 0.72 (19) | 0.67 (11) | 0.82 (11) | 0.085 |
| skinny64_nt | mean of the last 33 s | 0.74 (19) | 0.69 (19) | 0.89 (19) | 0.58 (19) | 0.71 (19) | 0.62 (11) | 0.93 (11) | 0.085 |
| skinny64_nt | discard 60 s, then the mean to the stop | n/a | n/a | n/a | 0.57 (19) | 0.64 (19) | 0.46 (11) | 0.45 (11) | 0.085 |

## Part 3: Discard and measure: worst error over cold runs (%)

| kernel | runs | cheapest within 0.25% | 0.5 s + 2 s | 10 s + 33 s | 60 s + 33 s | 120 s + 100 s |
|---|---|---|---|---|---|---|
| gemm_pb | 18 | 90 s + 20 s = 110 s (0.25%) | 1.40 | 0.63 | 0.26 | 0.10 |
| gemm_lp | 5 | 0 s + 0.5 s = 0.5 s (0.22%) | 0.14 | 0.13 | 0.12 | 0.11 |
| read64 | 19 | none within 0.25% | 1.15 | 0.89 | 0.82 | 0.82 |
| skinny64_nt | 19 | none within 0.25% | 0.93 | 0.90 | 0.58 | 0.56 |
