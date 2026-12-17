# Rotating GLM-5's small tensors (MI355X)

Both rings in one process, interleaved in shuffled rounds of paired blocks after a warm-up.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## glm5_m64

GLM-5 GEMM 64x4096x2048, BF16, AITER FlyDSL: only the weights rotate (weights) or every tensor rotates (all).

Run `glm5_m64` on 0000:65:00.0 (amd-smi 2): warm-up settled after 20 s (2 rounds, PPT 0.00), then 8 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs weights % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights | 8 | 7.380 | baseline | baseline | 2389 | 2376 | 1500 | 2000 | 930 | 463 | 168 | 0.00 | 47.4 | 2343 |
| all | 8 | 7.467 | +1.19 (0.07) | +1.22 (0.10) | 2389 | 2377 | 1500 | 2000 | 947 | 461 | 169 | 0.00 | 47.5 | 2352 |

![glm5_m64](fig_glm5_m64.png)

| condition | us | vs weights % (95%) | HBM GB/s | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| weights | 7.380 | baseline | 2343 | 2389 | 930 | 0.00 |
| all | 7.467 | +1.19 (0.07) | 2352 | 2389 | 947 | 0.00 |

Rings: {'weights': {'copies': {'A': 1, 'B': 64, 'C': 1}, 'period': 64, 'ring_bytes': 1074528256}, 'all': {'copies': {'A': 2048, 'B': 64, 'C': 2048}, 'period': 2048, 'ring_bytes': 2684354560}}

