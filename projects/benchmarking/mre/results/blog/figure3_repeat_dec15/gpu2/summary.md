# A warm cache against a rotating ring (MI355X)

one_set replays the same graph on one set of buffers. HBM bytes per dispatch over the bytes the kernel moves: about 1 when every byte comes from HBM, lower when the caches serve it.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

Run `gemm_pb` on 0000:65:00.0 (amd-smi 2): warm-up settled after 80 s (8 rounds, PPT 1.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 189.427 | baseline | baseline | 1637 | 1588 | 1500 | 2000 | 1401 | 814 | 112 | 1.00 | 68.2 | 886 |
| one_set | 4 | 182.284 | -3.77 (0.20) | -1.93 (0.35) | 1668 | 1639 | 1500 | 2000 | 1401 | 862 | 56 | 1.00 | 69.7 | 144 |

![gemm_pb](fig_gemm_pb.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 189.427 | baseline | 1.000 | 1637 | 1401 | 1.00 |
| one_set | 182.284 | -3.77 | 0.156 | 1668 | 1401 | 1.00 |

