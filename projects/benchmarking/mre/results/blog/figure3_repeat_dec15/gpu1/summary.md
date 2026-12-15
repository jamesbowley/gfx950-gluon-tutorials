# A warm cache against a rotating ring (MI355X)

one_set replays the same graph on one set of buffers. HBM bytes per dispatch over the bytes the kernel moves: about 1 when every byte comes from HBM, lower when the caches serve it.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

Run `gemm_pb` on 0000:15:00.0 (amd-smi 1): warm-up settled after 100 s (10 rounds, PPT 0.96), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 193.301 | baseline | baseline | 1683 | 1540 | 1500 | 2000 | 1401 | 805 | 111 | 1.00 | 76.4 | 868 |
| one_set | 4 | 185.592 | -3.99 (0.48) | -1.91 (1.07) | 1720 | 1630 | 1500 | 2000 | 1397 | 853 | 57 | 0.96 | 74.4 | 152 |

![gemm_pb](fig_gemm_pb.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 193.301 | baseline | 1.000 | 1683 | 1401 | 1.00 |
| one_set | 185.592 | -3.99 | 0.169 | 1720 | 1397 | 0.96 |

