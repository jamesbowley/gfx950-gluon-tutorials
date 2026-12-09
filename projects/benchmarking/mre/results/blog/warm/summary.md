# A warm cache against a rotating ring (MI355X)

one_set replays the same graph on one set of buffers. HBM bytes per dispatch over the bytes the kernel moves: about 1 when every byte comes from HBM, lower when the caches serve it.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

Run `gemm_pb` on 0000:95:00.0 (amd-smi 5): warm-up settled after 100 s (10 rounds, PPT 1.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 184.859 | baseline | baseline | 1681 | 1609 | 1500 | 2000 | 1401 | 785 | 113 | 1.00 | 61.0 | 908 |
| one_set | 4 | 175.142 | -5.26 (0.09) | -3.19 (0.21) | 1718 | 1695 | 1500 | 2000 | 1401 | 848 | 56 | 1.00 | 62.2 | 139 |

![gemm_pb](fig_gemm_pb.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 184.859 | baseline | 1.000 | 1681 | 1401 | 1.00 |
| one_set | 175.142 | -5.26 | 0.145 | 1718 | 1401 | 1.00 |

## gemm_lp

GEMM 2048x2048x8192, 256x256 tile (64 tiles).

Run `gemm_lp` on 0000:95:00.0 (amd-smi 5): warm-up settled after 20 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 137.398 | baseline | baseline | 2302 | 2271 | 1500 | 2000 | 804 | 412 | 89 | 0.00 | 47.0 | 549 |
| one_set | 4 | 124.479 | -9.40 (0.23) | -5.92 (0.08) | 2390 | 2378 | 1500 | 2000 | 827 | 478 | 51 | 0.00 | 47.3 | 54 |

![gemm_lp](fig_gemm_lp.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 137.398 | baseline | 1.000 | 2302 | 804 | 0.00 |
| one_set | 124.479 | -9.40 | 0.090 | 2390 | 827 | 0.00 |

## read64

64 MiB read.

Run `read64` on 0000:95:00.0 (amd-smi 5): warm-up settled after 20 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 11.735 | baseline | baseline | 2328 | 2291 | 1500 | 2000 | 1009 | 253 | 274 | 0.00 | 46.9 | 5722 |
| one_set | 4 | 10.568 | -9.94 (0.30) | -7.51 (0.19) | 2391 | 2382 | 1500 | 2000 | 710 | 280 | 48 | 0.00 | 46.7 | 3 |

![read64](fig_read64.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 11.735 | baseline | 1.000 | 2328 | 1009 | 0.00 |
| one_set | 10.568 | -9.94 | 0.000 | 2391 | 710 | 0.00 |

