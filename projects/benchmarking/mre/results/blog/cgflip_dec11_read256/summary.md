# Does do_bench's writing flush favour .cg loads? (MI355X)

do_bench's times are per kernel (one event pair each); the recipe's are the event span of a 4 ms graph replay divided by its dispatches. Every condition runs AITER's kernel with LOAD_CACHE set ('' for default, '.cg').

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## m512

GEMM 512x32768x8192, 256x256 tile.

Run `m512` on 0000:85:00.0 (amd-smi 4): warm-up settled after 101 s (5 rounds, PPT 0.97), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs dobench_def % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dobench_def | 4 | 218.517 | baseline | baseline | 1775 | 1740 | 1500 | 2000 | 1380 | 670 | 211 | 0.95 | 62.8 | 3195 |
| dobench_cg | 4 | 197.887 | -9.44 (0.04) | -11.90 (0.26) | 1727 | 1635 | 1500 | 2000 | 1382 | 673 | 218 | 0.97 | 62.3 | 3509 |
| readflush_def | 4 | 198.032 | -9.37 (0.09) | -12.03 (0.41) | 1723 | 1676 | 1500 | 2000 | 1380 | 660 | 212 | 0.98 | 62.7 | 3272 |
| readflush_cg | 4 | 200.630 | -8.19 (0.06) | -10.99 (0.17) | 1721 | 1671 | 1500 | 2000 | 1384 | 666 | 217 | 0.98 | 62.7 | 3355 |

![m512](fig_m512.png)

Per-call read flush: 256 MiB.

**.cg against default loads, by method.** HBM/D: HBM bytes per dispatch over the bytes the kernel touches (recipe only; under do_bench the flush's own traffic is in the counter).

| method | default us | .cg us | .cg vs default % | HBM/D default | HBM/D .cg | clock MHz default / .cg |
|---|---|---|---|---|---|---|
| dobench | 218.517 | 197.887 | -9.44 |  |  | 1775 / 1727 |
| readflush | 198.032 | 200.630 | +1.31 |  |  | 1723 / 1721 |

