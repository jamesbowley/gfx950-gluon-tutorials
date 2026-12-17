# Rotating GLM-5's small tensors (MI355X)

Both rings in one process, interleaved in shuffled rounds of paired blocks after a warm-up.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## glm5_m64

GLM-5 GEMM 64x4096x2048, BF16, AITER FlyDSL: only the weights rotate (weights) or every tensor rotates (all).

Run `glm5_m64` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 20 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs weights % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights | 4 | 7.369 | baseline | baseline | 2391 | 2378 | 1500 | 2000 | 932 | 449 | 165 | 0.00 | 49.4 | 2346 |
| all | 4 | 7.463 | +1.28 (0.05) | +1.27 (0.08) | 2391 | 2378 | 1500 | 2000 | 931 | 444 | 166 | 0.00 | 49.4 | 2353 |

![glm5_m64](fig_glm5_m64.png)

| condition | us | vs weights % (95%) | HBM GB/s | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| weights | 7.369 | baseline | 2346 | 2391 | 932 | 0.00 |
| all | 7.463 | +1.28 (0.05) | 2353 | 2391 | 931 | 0.00 |

Rings: {'weights': {'copies': {'A': 1, 'B': 64, 'C': 1}, 'period': 64, 'ring_bytes': 1074528256}, 'all': {'copies': {'A': 2048, 'B': 64, 'C': 2048}, 'period': 2048, 'ring_bytes': 2684354560}}

