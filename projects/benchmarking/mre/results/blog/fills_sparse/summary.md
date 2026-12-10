# Input data with many zeros: time, clock and power (MI355X)

Each fill has its own rotating ring (per tensor, 512 MiB between uses of a copy, then a 512 MiB read). binary: each element 0 or 1 at random. relu: normal data with the negatives set to zero. Baseline: randn. amdgpu 6.19.14 and the December 10 firmware: not comparable with fills/.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096 x 4096 x 8192 (AITER a16w16), at the power limit.

Run `gemm_pb` on 0000:65:00.0 (amd-smi 2): warm-up settled after 100 s (4 rounds, PPT 0.18), then 4 measured rounds of 5 s blocks.

| fill | rounds | us per dispatch | vs randn % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| randn | 4 | 222.264 | baseline | baseline | 1432 | 1343 | 1500 | 2000 | 1360 | 835 | 106 | 0.47 | 64.5 | 755 |
| zeros | 4 | 149.059 | -32.94 (0.25) | +5.09 (0.21) | 2244 | 2201 | 1500 | 2000 | 984 | 551 | 119 | 0.00 | 52.0 | 1126 |
| ones | 4 | 151.946 | -31.64 (0.24) | +4.78 (0.16) | 2195 | 2147 | 1500 | 2000 | 1078 | 615 | 117 | 0.00 | 54.5 | 1104 |
| binary | 4 | 153.670 | -30.86 (0.24) | +2.74 (0.14) | 2128 | 2075 | 1500 | 2000 | 1181 | 700 | 117 | 0.00 | 57.8 | 1092 |
| relu | 4 | 177.924 | -19.95 (0.76) | +1.65 (0.91) | 1818 | 1686 | 1500 | 2000 | 1343 | 810 | 115 | 0.54 | 62.4 | 943 |

![gemm_pb](fig_gemm_pb.png)

