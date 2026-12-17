# Tile choice against the data it is tuned with (MI355X)

Each data and tile has its own rotating ring. relu2: the activations only, 90% zeros, the nonzero values squared; the weights stay normal.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## nh56_down_m8192

Nemotron-H-56B down projection: M 8192 x N 8192 x K 32768, AITER a16w16.

Run `nh56_down_m8192` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 120 s (2 rounds, PPT 0.90), then 4 measured rounds of 5 s blocks.

| data and tile | rounds | us per dispatch | vs bf16_randn_256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16_randn_256x256 | 4 | 3000.850 | baseline | baseline | 1845 | 1783 | 1500 | 2000 | 1378 | 799 | 118 | 0.80 | 64.2 | 939 |
| bf16_randn_256x128 | 4 | 3679.923 | +22.63 (0.34) | +32.23 (0.84) | 1989 | 1942 | 1500 | 2000 | 1401 | 805 | 138 | 0.99 | 64.1 | 1349 |
| bf16_randn_128x256 | 4 | 3639.628 | +21.29 (0.32) | +30.23 (0.88) | 1981 | 1942 | 1500 | 2000 | 1400 | 813 | 116 | 0.97 | 64.3 | 922 |
| bf16_randn_128x128 | 4 | 4120.901 | +37.32 (0.40) | +40.21 (0.82) | 1883 | 1830 | 1500 | 2000 | 1401 | 783 | 127 | 1.00 | 63.1 | 1115 |
| bf16_relu2_256x256 | 4 | 2647.849 | -11.76 (0.16) | -2.84 (0.49) | 2031 | 1950 | 1500 | 2000 | 1387 | 817 | 123 | 0.75 | 63.9 | 1065 |
| bf16_relu2_256x128 | 4 | 3628.260 | +20.91 (0.33) | +53.20 (0.71) | 2337 | 2321 | 1500 | 2000 | 1385 | 821 | 138 | 0.71 | 64.1 | 1369 |
| bf16_relu2_128x256 | 4 | 3537.374 | +17.88 (0.33) | +45.52 (0.95) | 2277 | 2255 | 1500 | 2000 | 1384 | 820 | 118 | 0.72 | 64.0 | 948 |
| bf16_relu2_128x128 | 4 | 3964.691 | +32.12 (0.34) | +55.68 (0.88) | 2173 | 2142 | 1500 | 2000 | 1394 | 790 | 129 | 0.86 | 63.2 | 1172 |
| fp16_randn_256x256 | 4 | 2924.611 | -2.54 (0.23) | -14.14 (0.47) | 1625 | 1566 | 1500 | 2000 | 1401 | 789 | 119 | 1.00 | 64.4 | 964 |
| fp16_randn_256x128 | 4 | 3761.870 | +25.36 (0.37) | +25.46 (0.61) | 1846 | 1802 | 1500 | 2000 | 1401 | 794 | 139 | 1.00 | 64.0 | 1320 |
| fp16_randn_128x256 | 4 | 3695.216 | +23.14 (0.37) | +22.09 (0.69) | 1829 | 1782 | 1500 | 2000 | 1401 | 802 | 116 | 1.00 | 63.9 | 908 |
| fp16_randn_128x128 | 4 | 4189.518 | +39.61 (0.36) | +33.73 (0.72) | 1767 | 1723 | 1500 | 2000 | 1401 | 770 | 128 | 1.00 | 63.0 | 1106 |

![nh56_down_m8192](fig_nh56_down_m8192.png)

