# A warm cache against a rotating ring (MI355X)

one_set replays the same graph on one set of buffers. HBM bytes per dispatch over the bytes the kernel moves: about 1 when every byte comes from HBM, lower when the caches serve it.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

Run `gemm_pb` on 0000:05:00.0 (amd-smi 0): warm-up settled after 90 s (9 rounds, PPT 1.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 187.633 | baseline | baseline | 1655 | 1590 | 1500 | 2000 | 1401 | 805 | 113 | 1.00 | 64.3 | 894 |
| one_set | 4 | 182.356 | -2.81 (0.16) | +0.50 (0.14) | 1711 | 1633 | 1500 | 2000 | 1400 | 860 | 55 | 1.00 | 65.7 | 150 |

![gemm_pb](fig_gemm_pb.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 187.633 | baseline | 1.000 | 1655 | 1401 | 1.00 |
| one_set | 182.356 | -2.81 | 0.163 | 1711 | 1400 | 1.00 |

