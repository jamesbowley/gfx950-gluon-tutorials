# Tile choice against the data it is tuned with (MI355X)

Each data and tile has its own rotating ring. relu2: the activations only, 90% zeros, the nonzero values squared; the weights stay normal.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## nh8_down_m8192

Nemotron-H-8B down projection: M 8192 x N 4096 x K 21504, AITER a16w16.

Run `nh8_down_m8192` on 0000:65:00.0 (amd-smi 2): warm-up settled after 120 s (2 rounds, PPT 0.96), then 4 measured rounds of 5 s blocks.

| data and tile | rounds | us per dispatch | vs bf16_randn_256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16_randn_256x256 | 4 | 919.033 | baseline | baseline | 1704 | 1650 | 1500 | 2000 | 1401 | 816 | 123 | 1.00 | 67.2 | 1031 |
| bf16_randn_256x128 | 4 | 1177.511 | +28.13 (0.39) | +39.09 (2.40) | 1849 | 1807 | 1500 | 2000 | 1400 | 808 | 143 | 1.00 | 66.3 | 1403 |
| bf16_randn_128x256 | 4 | 1144.145 | +24.49 (0.30) | +33.66 (2.07) | 1829 | 1788 | 1500 | 2000 | 1401 | 819 | 117 | 0.99 | 66.5 | 930 |
| bf16_randn_128x128 | 4 | 1320.308 | +43.66 (0.38) | +55.82 (2.49) | 1848 | 1806 | 1500 | 2000 | 1400 | 823 | 111 | 1.00 | 65.6 | 771 |
| bf16_relu2_256x256 | 4 | 833.794 | -9.27 (0.23) | +0.81 (1.45) | 1893 | 1859 | 1500 | 2000 | 1400 | 828 | 128 | 0.97 | 67.0 | 1137 |
| bf16_relu2_256x128 | 4 | 1122.505 | +22.14 (0.39) | +59.26 (2.56) | 2221 | 2191 | 1500 | 2000 | 1401 | 829 | 145 | 0.99 | 66.2 | 1472 |
| bf16_relu2_128x256 | 4 | 1114.567 | +21.28 (0.24) | +47.61 (2.43) | 2073 | 2010 | 1500 | 2000 | 1368 | 807 | 117 | 0.52 | 65.1 | 957 |
| bf16_relu2_128x128 | 4 | 1259.479 | +37.04 (0.32) | +74.43 (2.97) | 2168 | 2124 | 1500 | 2000 | 1400 | 838 | 111 | 0.99 | 65.5 | 803 |
| fp16_randn_256x256 | 4 | 967.599 | +5.28 (0.28) | +0.26 (1.54) | 1622 | 1565 | 1500 | 2000 | 1401 | 812 | 121 | 1.00 | 67.1 | 980 |
| fp16_randn_256x128 | 4 | 1200.785 | +30.66 (0.97) | +32.88 (0.85) | 1732 | 1695 | 1500 | 2000 | 1401 | 797 | 141 | 1.00 | 66.2 | 1376 |
| fp16_randn_128x256 | 4 | 1172.685 | +27.60 (0.42) | +28.64 (2.22) | 1717 | 1659 | 1500 | 2000 | 1401 | 803 | 116 | 1.00 | 66.5 | 907 |
| fp16_randn_128x128 | 4 | 1350.041 | +46.90 (0.45) | +51.04 (2.41) | 1751 | 1710 | 1500 | 2000 | 1401 | 813 | 109 | 1.00 | 65.9 | 753 |

![nh8_down_m8192](fig_nh8_down_m8192.png)

