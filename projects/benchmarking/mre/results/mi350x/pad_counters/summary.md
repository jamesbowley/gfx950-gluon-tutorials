Per-dispatch counters (median of the last 8 of 12 dispatches) under rocprofv3 --pmc, as a ratio to the same tile unpadded; the pad-0 row gives the absolute value.

| counter | tile | pad 0 | pad 32 | pad 64 | pad 128 | pad 256 | pad 512 |
|---|---|---|---|---|---|---|---|
| kernel cycles | 128x128 | 3.368e+06 | 1.325 | 1.165 | 1.080 | 1.139 | 1.081 |
| kernel cycles | 256x256 | 2.65e+06 | 1.022 | 0.999 | 0.994 | 0.998 | 0.991 |
| MFMA busy / (SQ busy) | 128x128 | 20.850 | 0.747 | 0.854 | 0.927 | 0.873 | 0.923 |
| MFMA busy / (SQ busy) | 256x256 | 28.717 | 0.929 | 1.008 | 1.007 | 1.001 | 1.007 |
| TCP accesses | 128x128 | 6.763e+07 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| TCP accesses | 256x256 | 3.412e+07 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| TCP to L2 reads | 128x128 | 3.355e+07 | 1.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| TCP to L2 reads | 256x256 | 1.679e+07 | 1.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| TCP pending stall | 128x128 | 3.294e+07 | 2.235 | 1.618 | 1.399 | 1.530 | 1.330 |
| TCP pending stall | 256x256 | 3.526e+07 | 1.394 | 1.016 | 0.860 | 1.020 | 1.001 |
| TCR-TCP stall | 128x128 | 5.86e+04 | 8.059 | 150.425 | 1.018 | 1.051 | 1.148 |
| TCR-TCP stall | 256x256 | 4.008e+05 | 2.061 | 4.385 | 0.462 | 0.812 | 0.800 |
| TCP tag-conflict stall | 128x128 | 0 | - | - | - | - | - |
| TCP tag-conflict stall | 256x256 | 0 | - | - | - | - | - |
| UTCL1 misses | 128x128 | 142.5 | 1.028 | 1.207 | 1.207 | 1.211 | 1.481 |
| UTCL1 misses | 256x256 | 0 | - | - | - | - | - |
| TCP to L2 latency (cycles) | 128x128 | 388 | 0.899 | 0.951 | 0.916 | 0.930 | 0.922 |
| TCP to L2 latency (cycles) | 256x256 | 364.5 | 1.210 | 0.947 | 0.771 | 0.956 | 0.922 |
| TA busy | 128x128 | 9.871e+07 | 1.393 | 1.222 | 1.103 | 1.145 | 1.112 |
| TA busy | 256x256 | 4.065e+07 | 1.730 | 0.991 | 0.955 | 1.024 | 1.007 |
| TA addr stalled by TC | 128x128 | 2.17e+07 | 2.108 | 1.581 | 1.248 | 1.426 | 1.282 |
| TA addr stalled by TC | 256x256 | 2.861e+06 | 9.959 | 0.732 | 0.329 | 1.173 | 0.859 |
| TA data stalled by TC | 128x128 | 1.969e+05 | 2.063 | 1.257 | 1.025 | 1.232 | 1.130 |
| TA data stalled by TC | 256x256 | 1.708e+05 | 1.530 | 1.040 | 0.767 | 0.921 | 0.922 |
| TD stalled by TC | 128x128 | 3.68e+07 | 1.894 | 1.320 | 1.014 | 1.410 | 1.240 |
| TD stalled by TC | 256x256 | 3.576e+07 | 1.166 | 1.000 | 0.884 | 0.958 | 0.966 |
