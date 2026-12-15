# A kernel's time next to other kernels (MI355X)

Target time per dispatch: from the kernel trace (graph conditions: the target's dispatches inside each measured block's traced 0.3 s) or the event pair around each dispatch (gap conditions). 'duty': the target's share of the traced time. Clock, power and PPT: the whole block (the mix of target and neighbour). Each block's trace is matched to it by what ran in it (the neighbour kernel, the spin's length and count, the gaps). In the first run, skinny64_nt's mixed replays (0.4 to 0.7 s) were longer than the 0.3 s region, so some of its blocks have no trace (fewer rounds below); later runs size the region to 3 replays.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

Run `gemm_pb` on 0000:65:00.0: warm-up settled after 80 s.

| condition | rounds | us per dispatch | vs none % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s | duty | eager gap us (measured) | gap: event pair us / vs none % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 4 | 189.142 | baseline | baseline | 1645 | 1571 | 1500 | 2000 | 1401 | 818 | 111 | 1.00 | 65.9 | 885 | 1.00 | NaN |  |
| read50 | 4 | 183.904 | -2.77 (0.73) | +22.25 (1.07) | 2068 | 2029 | 1500 | 2000 | 1303 | 639 | 197 | 0.32 | 58.0 | 3305 | 0.49 | NaN |  |
| v9_50 | 4 | 188.481 | -0.35 (1.12) | +0.03 (1.10) | 1651 | 1585 | 1500 | 2000 | 1401 | 820 | 112 | 1.00 | 65.7 | 886 | 0.50 | NaN |  |
| glm5_m64_50 | 4 | 181.547 | -4.02 (0.62) | +20.85 (0.68) | 2071 | 2040 | 1500 | 2000 | 1305 | 728 | 141 | 0.39 | 60.5 | 1643 | 0.48 | NaN |  |

![gemm_pb](fig_gemm_pb.png)

