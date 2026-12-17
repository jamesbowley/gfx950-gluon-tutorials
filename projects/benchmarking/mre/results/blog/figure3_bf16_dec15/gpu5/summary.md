# A warm cache against a rotating ring (MI355X)

one_set replays on the first set of buffers. Estimated HBM bytes per dispatch are the measured GPU-wide HBM bandwidth times the mean time per dispatch, not a per-kernel counter.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb_bf16

GEMM 4096x4096x8192, 256x256 tile (power-bound), BF16.

Run `gemm_pb_bf16` on 0000:95:00.0 (amd-smi 5): warm-up settled after 80 s (8 rounds, PPT 0.97), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs rotating % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rotating | 4 | 174.915 | baseline | baseline | 1781 | 1719 | 1500 | 2000 | 1400 | 803 | 117 | 0.99 | 62.3 | 959 |
| one_set | 4 | 169.073 | -3.34 (0.10) | -0.69 (0.18) | 1830 | 1762 | 1500 | 2000 | 1399 | 864 | 58 | 0.95 | 63.9 | 159 |

![gemm_pb_bf16](fig_gemm_pb_bf16.png)

| condition | us | vs rotating % | HBM bytes per dispatch / bytes it moves | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| rotating | 174.915 | baseline | 1.000 | 1781 | 1400 | 0.99 |
| one_set | 169.073 | -3.34 | 0.160 | 1830 | 1399 | 0.95 |

