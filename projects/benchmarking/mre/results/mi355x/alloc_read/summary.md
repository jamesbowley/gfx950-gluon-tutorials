# Allocation placement experiment (memory reads, tile_read)

GPU: AMD Instinct MI355X. Strides: 16384 B (16 KiB, power of two (control)), 16512 B (16 KiB + 128 B (control, K 8192 padded)), 14336 B (K 7168), 3072 B (K 1536), 8448 B (K 4224), 71680 B (K 35840). Tolerance 0.5%. Laps 30 (first 5 dropped), 5 fresh placements per strategy.

Scope: a read-only kernel is more load-bound than any GEMM. "No" carries over to GEMMs; "yes" needs the GEMM rerun with the same harness.

## Rules

| question | answer | evidence |
|---|---|---|
| Can a view of a large buffer change the result? | Yes. A tensor whose storage is over 2 GiB makes Triton compile global loads instead of buffer loads, at the same addresses: 16384: -7.9%, +0.1%, +20.5%; 16512: -2.5%, +1.0%, +17.0%; 14336: -5.3%, +0.4%, +22.3%; 3072: -0.7%, -0.0%, +12.9%; 8448: -4.7%, -1.6%, +9.3%; 71680: -1.2%, +0.1%, +12.9% (variants 128x128x64w4, 256x256x64w8, 128x128x128w4). Never carve benchmark tensors from a buffer over 2 GiB; give every tensor a storage of the size production gives it. | F |
| What does the allocator do? | Each tensor starts on a 2 MiB boundary or coarser. Freeing and reallocating returns the same addresses; after empty_cache different addresses; a second process gets different addresses. Consecutive tensors are a power of two apart at strides none. | A |
| Does the address change the time? | Yes at 16384 (16 KiB, power of two (control)): B's offset from a 2 MiB boundary 1.24%, 2 MiB-aligned against random offsets 1.60%; 16512 (16 KiB + 128 B (control, K 8192 padded)): B's offset from a 2 MiB boundary 2.58%, the A-to-B distance 2.07%; 3072 (K 1536): which allocation 1.24%, the A-to-B distance 0.54%. No at 14336, 8448, 71680. | B |
| Which part of the address? | 16384: B 1280 B past a 2 MiB boundary is slowest, 512 B fastest; 2 MiB-aligned starts are 1.60% faster than random 256-byte starts. 16512: B 0 B past a 2 MiB boundary is slowest, 1792 B fastest; B 128 MiB past A (P2) is slowest. 3072: the 8 allocations differ at identical offsets (which memory, not which offset); B 48 MiB past A (back to back) is slowest. | B |
| Does it follow the virtual address? | Yes: the same offsets give the same pattern in a second process (r >= 0.8) at 16384, 16512, 3072. So the allocation layout decides it. | C |
| How should the ring be allocated? | As production allocates the tensors: one torch allocation per tensor and set, of the production shape (S1, what bench.py does). At the real strides fresh S1 rings agree within 0.41% (inside tolerance): one allocation is enough (controls: up to 1.03%); every other layout below is measured against S1. | D |
| Reusing memory the caching allocator kept (no empty_cache)? | OK at the real strides: rings carved from a freed 4 GiB block (S5) match S1 within 0.5% (largest 0.20%) (controls: 0.53% at 16384 (buffer loads), -1.44% at 16512 (buffer loads)). | D |
| Carving the ring from one buffer? | Do not: packed back to back (S2) -0.61% at 71680 (global loads) (controls: S2 1.08% at 16384 (buffer loads), -4.29% at 16512 (buffer loads); S3 -6.00% at 16384 (global loads), -6.48% at 16512 (global loads)). A buffer over 2 GiB also changes the compiled code (first rule): do not carve. | D, F |
| Random offsets (views at arbitrary offsets, S4)? | Within 0.5% of S1 at the real strides (largest 0.29%) (controls: 2.56% at 16384 (buffer loads), -2.26% at 16512 (buffer loads)). Add offsets only to model production tensors that are views at arbitrary offsets (slices of fused weights, pools). | B, D |
| Sets per ring | For placement, 2 set(s) of separate allocations keep the ring average within 0.5% of the placement mean at the real strides (95th percentile, 2 MiB-aligned pool) (controls: 16384: 1, 16512: > 8). So the cache rule ceil(256 MiB / D) + 2 sets decides the count. | B |
| Tuning | At the real strides one fixed allocation moves the comparison between two configurations by at most 1.04%, and a ring of 8 separate allocations by at most 0.33% (controls: 0.95%): time every configuration on the same ring and treat differences below 0.33% as ties. Storage over 2 GiB moves the variants by different amounts (up to 28.43% apart, F), so a ring carved from a big buffer can reorder configurations. | E, F |

## A. What the allocator does (torch allocations made as bench.py does)

| stride (B) | rows | tensor MiB | smallest alignment | alignment of the 16 tensors (bytes: count) | B - A distance of the 8 sets (MiB) |
|---|---|---|---|---|---|
| 16384 | 4096 | 64.0 | 2097152 | 2097152: 9, 4194304: 3, 8388608: 2, 16777216: 1, 33554432: 1 | -460, -66, -66, -66, -66, -66, -66, -66 |
| 16512 | 4096 | 64.5 | 4194304 | 4194304: 8, 8388608: 4, 16777216: 2, 33554432: 1, 67108864: 1 | -68, -68, -68, -68, -68, -68, -68, -68 |
| 14336 | 4096 | 56.0 | 2097152 | 2097152: 9, 4194304: 3, 8388608: 2, 16777216: 1, 33554432: 1 | -460, -58, -58, -58, -58, -58, -58, -58 |
| 3072 | 16384 | 48.0 | 2097152 | 2097152: 9, 4194304: 3, 8388608: 2, 16777216: 1, 67108864: 1 | -460, -50, -50, -50, -50, -50, -50, -50 |
| 8448 | 6144 | 49.5 | 4194304 | 4194304: 8, 8388608: 4, 16777216: 2, 33554432: 1, 1073741824: 1 | -460, -52, -52, -52, -52, -52, -52, -52 |
| 71680 | 4096 | 280.0 | 2097152 | 2097152: 8, 4194304: 4, 8388608: 2, 16777216: 1, 33554432: 1 | -282, -282, -282, -282, -282, -282, -282, -282 |

- Free, then allocate the same ring again: same addresses: **yes**.
- After `torch.cuda.empty_cache()`: same addresses: **no**.
- A 37 MiB spacer held first moves the ring: **yes**.
- A second process gets the same addresses: **no**.
- Each tensor is its own storage of its own size (largest here 280 MiB), so Triton compiles buffer loads for all of them.

## B, C. Does the address change the time, and why? (variant 128x128x64w4)

Per-dispatch kernel-trace time, median over the laps of each placement, process 1. A factor is the range of its level means over the median, with the Kruskal-Wallis p-value over the placements (the 2-MiB-aligned row: aligned mean minus random mean, Mann-Whitney p). Offset: B at 256 B x k past a 2 MiB boundary (latin square, 8 levels); buffer: which of the 8 per-set allocations (latin square); distance: B a set distance past A (8 levels, table below). A factor counts if its effect > tolerance and p < 0.001. Process 2 r: correlation of the 16 offset and distance level means between the two processes. CI: median 95% half-width of one placement's median. Every tensor here is a view of a storage under 2 GiB (buffer loads).

| stride | label | median us | CI | offset | buffer | distance | 2 MiB aligned - random | address matters | process 2 r |
|---|---|---|---|---|---|---|---|---|---|
| 16384 | 16 KiB, power of two (control) | 240.3 | 0.22% | 1.24% (p 1e-09) ** | 0.17% (p 1e+00) | 0.45% (p 3e-07) | -1.60% (p 4e-04) ** | **yes** | 0.96 |
| 16512 | 16 KiB + 128 B (control, K 8192 padded) | 316.5 | 0.48% | 2.58% (p 7e-08) ** | 1.13% (p 5e-01) | 2.07% (p 2e-04) ** | 1.77% (p 4e-03) | **yes** | 1.00 |
| 14336 | K 7168 | 212.6 | 0.18% | 0.31% (p 7e-04) | 0.28% (p 4e-02) | 0.36% (p 3e-04) | -0.02% (p 5e-01) | **no** | 0.87 |
| 3072 | K 1536 | 860.8 | 0.13% | 0.28% (p 9e-01) | 1.24% (p 1e-09) ** | 0.54% (p 2e-04) ** | -0.36% (p 2e-02) | **yes** | 0.95 |
| 8448 | K 4224 | 325.1 | 0.15% | 0.10% (p 7e-01) | 0.12% (p 1e-01) | 0.09% (p 4e-01) | 0.04% (p 3e-01) | **no** | 0.90 |
| 71680 | K 35840 | 1239.5 | 0.10% | 0.15% (p 1e-05) | 0.05% (p 1e+00) | 0.32% (p 6e-09) | 0.13% (p 9e-03) | **no** | 0.99 |

(** marks a factor that counts.)

Time at each A-to-B distance relative to the mean of the random placements (P2: the next power of two at or above the tensor size):

| stride | back to back | P2 | 2 P2 | P2 + 256 B | P2 + 2 MiB | size rounded to 2 MiB + 2 MiB | 1.5 P2 | 3 P2 |
|---|---|---|---|---|---|---|---|---|
| 16384 | 64 MiB (2^n): -1.48% | 64 MiB (2^n): -1.47% | 128 MiB (2^n): -1.72% | 64.0002 MiB: -1.39% | 66 MiB: -1.46% | 66 MiB: -1.40% | 96 MiB: -1.74% | 192 MiB: -1.83% |
| 16512 | 64.5 MiB: +3.82% | 128 MiB (2^n): +4.34% | 256 MiB (2^n): +3.61% | 128 MiB: +3.92% | 130 MiB: +3.08% | 68 MiB: +2.20% | 192 MiB: +4.13% | 384 MiB: +3.30% |
| 14336 | 56 MiB: -0.05% | 64 MiB (2^n): -0.23% | 128 MiB (2^n): -0.35% | 64.0002 MiB: -0.37% | 66 MiB: -0.27% | 58 MiB: -0.14% | 96 MiB: -0.09% | 192 MiB: -0.00% |
| 3072 | 48 MiB: +0.07% | 64 MiB (2^n): -0.02% | 128 MiB (2^n): -0.03% | 64.0002 MiB: +0.01% | 66 MiB: -0.46% | 50 MiB: -0.46% | 96 MiB: -0.08% | 192 MiB: -0.23% |
| 8448 | 49.5 MiB: -0.06% | 64 MiB (2^n): +0.00% | 128 MiB (2^n): -0.06% | 64.0002 MiB: -0.07% | 66 MiB: -0.03% | 52 MiB: -0.01% | 96 MiB: +0.01% | 192 MiB: +0.02% |
| 71680 | 280 MiB: -0.17% | 512 MiB (2^n): +0.13% | 1024 MiB (2^n): +0.07% | 512 MiB: +0.09% | 514 MiB: -0.05% | 282 MiB: -0.08% | 768 MiB: +0.03% | 1536 MiB: +0.15% |

Ring average error against the number of sets: 95th percentile of |mean of N placements drawn from the pool - pool mean| / pool mean. Aligned pool: every placement with A and B on 2 MiB boundaries (what separate torch allocations give); random pool: the 16 random 256-byte placements (views at arbitrary offsets).

| stride | pool (placements) | N = 1 | N = 2 | N = 4 | N = 8 |
|---|---|---|---|---|---|
| 16384 | aligned (72) | 0.35% | 0.26% | 0.18% | 0.12% |
| 16384 | random (16) | 2.55% | 1.54% | 0.95% | 0.56% |
| 16512 | aligned (64) | 1.90% | 1.47% | 1.04% | 0.72% |
| 16512 | random (16) | 2.63% | 1.65% | 1.05% | 0.62% |
| 14336 | aligned (72) | 0.40% | 0.31% | 0.20% | 0.14% |
| 14336 | random (16) | 0.96% | 0.47% | 0.26% | 0.14% |
| 3072 | aligned (72) | 0.62% | 0.47% | 0.33% | 0.23% |
| 3072 | random (16) | 0.55% | 0.33% | 0.22% | 0.13% |
| 8448 | aligned (64) | 0.24% | 0.15% | 0.10% | 0.07% |
| 8448 | random (16) | 0.17% | 0.11% | 0.07% | 0.04% |
| 71680 | aligned (72) | 0.25% | 0.17% | 0.12% | 0.08% |
| 71680 | random (16) | 0.32% | 0.18% | 0.11% | 0.06% |

## F. Same addresses, storage over 2 GiB: Triton switches buffer loads to global loads

The 8 placements of the first random ring, each set once in its own buffer under 2 GiB and once in a 2050 MiB buffer at the same offsets (same address bits below 2 MiB). Ratio: global-load time / buffer-load time per placement; median and range over the 8, both processes.

| stride | variant | process 1 median ratio (min to max) | process 2 median ratio |
|---|---|---|---|
| 16384 | 128x128x64w4 | 0.919 (0.895 to 0.937) | 0.923 |
| 16384 | 256x256x64w8 | 1.004 (1.001 to 1.006) | 0.997 |
| 16384 | 128x128x128w4 | 1.200 (1.181 to 1.244) | 1.209 |
| 16512 | 128x128x64w4 | 0.973 (0.960 to 1.002) | 0.978 |
| 16512 | 256x256x64w8 | 1.008 (1.000 to 1.021) | 1.014 |
| 16512 | 128x128x128w4 | 1.167 (1.142 to 1.208) | 1.170 |
| 14336 | 128x128x64w4 | 0.948 (0.931 to 0.952) | 0.947 |
| 14336 | 256x256x64w8 | 1.005 (0.991 to 1.009) | 1.003 |
| 14336 | 128x128x128w4 | 1.226 (1.214 to 1.235) | 1.222 |
| 3072 | 128x128x64w4 | 0.994 (0.986 to 1.003) | 0.993 |
| 3072 | 256x256x64w8 | 0.999 (0.994 to 1.006) | 1.000 |
| 3072 | 128x128x128w4 | 1.130 (1.124 to 1.135) | 1.128 |
| 8448 | 128x128x64w4 | 0.954 (0.952 to 0.956) | 0.953 |
| 8448 | 256x256x64w8 | 0.983 (0.976 to 0.986) | 0.984 |
| 8448 | 128x128x128w4 | 1.088 (1.086 to 1.092) | 1.097 |
| 71680 | 128x128x64w4 | 0.988 (0.986 to 0.993) | 0.988 |
| 71680 | 256x256x64w8 | 1.001 (1.000 to 1.003) | 1.001 |
| 71680 | 128x128x128w4 | 1.129 (1.123 to 1.131) | 1.129 |

## D. Building the ring: 5 fresh placements per strategy, 8 sets, graph_time (event pair)

S1 (the reference): separate torch allocations, as bench.py and a framework make standalone tensors; S5: S1 right after a 4 GiB tensor was freed; S2: one buffer, packed back to back; S3: one buffer, random 256-byte offsets; S4: separate allocations, each 2 MiB larger and viewed at a random 256-byte offset (tensors that are views at arbitrary offsets). Loads: what Triton compiles for the largest storage in the ring. Spread: (max - min) / mean over the fresh placements. Bias: strategy mean - S1 mean, with the 95% interval of the difference.

| stride | S1 us | S1 spread | S5 us | S5 loads | S5 spread | S5 bias | S2 us | S2 loads | S2 spread | S2 bias | S3 us | S3 loads | S3 spread | S3 bias | S4 us | S4 loads | S4 spread | S4 bias |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16384 | 239.3 | 0.42% | 240.6 | buffer | 0.38% | 0.53% +/- 0.21% | 241.9 | buffer | 1.31% | 1.08% +/- 0.59% | 225.0 | global | 0.90% | -6.00% +/- 0.36% | 245.5 | buffer | 1.40% | 2.56% +/- 0.48% |
| 16512 | 319.7 | 1.03% | 315.1 | buffer | 0.31% | -1.44% +/- 0.47% | 306.0 | buffer | 3.82% | -4.29% +/- 1.45% | 299.0 | global | 0.94% | -6.48% +/- 0.54% | 312.5 | buffer | 1.00% | -2.26% +/- 0.56% |
| 14336 | 213.3 | 0.20% | 213.0 | buffer | 0.10% | -0.14% +/- 0.09% | 212.8 | buffer | 0.15% | -0.20% +/- 0.10% | 213.1 | buffer | 0.28% | -0.07% +/- 0.13% | 213.9 | buffer | 0.42% | 0.29% +/- 0.19% |
| 3072 | 861.8 | 0.41% | 862.3 | buffer | 0.05% | 0.06% +/- 0.17% | 859.8 | buffer | 0.56% | -0.24% +/- 0.28% | 860.7 | buffer | 0.18% | -0.13% +/- 0.19% | 860.8 | buffer | 0.25% | -0.11% +/- 0.19% |
| 8448 | 324.9 | 0.06% | 324.9 | buffer | 0.08% | -0.01% +/- 0.04% | 324.9 | buffer | 0.19% | 0.01% +/- 0.08% | 325.3 | buffer | 0.20% | 0.12% +/- 0.09% | 325.3 | buffer | 0.09% | 0.12% +/- 0.04% |
| 71680 | 1241.1 | 0.08% | 1238.6 | buffer | 0.07% | -0.20% +/- 0.04% | 1233.5 | global | 0.70% | -0.61% +/- 0.25% | 1234.9 | global | 1.09% | -0.50% +/- 0.41% | 1239.8 | buffer | 0.18% | -0.10% +/- 0.07% |

S5: 14 to 16 of the 16 tensors were placed inside the freed 4 GiB block.

## E. Comparing kernel variants at the same placements (process 1)

Ratio of two variants' times at the same placement. One placement: 95th percentile over all 152 placements of |ratio / median ratio - 1|, how far one fixed allocation can move the comparison. 8-set ring: the same for the ratio of ring totals over 8 placements drawn from the 2 MiB-aligned pool, what a ring of 8 separate allocations leaves. Flips: placements where the faster variant is not the one faster on the median.

| stride | pair | median ratio | one placement | 8-set ring | flips |
|---|---|---|---|---|---|
| 16384 | 256x256x64w8 / 128x128x64w4 | 0.629 | 2.21% | 0.46% | 0 of 152 |
| 16384 | 128x128x128w4 / 128x128x64w4 | 1.115 | 2.49% | 0.16% | 0 of 152 |
| 16384 | 128x128x128w4 / 256x256x64w8 | 1.773 | 1.51% | 0.44% | 0 of 152 |
| 16512 | 256x256x64w8 / 128x128x64w4 | 0.540 | 2.46% | 0.80% | 0 of 152 |
| 16512 | 128x128x128w4 / 128x128x64w4 | 1.056 | 2.94% | 0.75% | 0 of 152 |
| 16512 | 128x128x128w4 / 256x256x64w8 | 1.954 | 2.65% | 0.95% | 0 of 152 |
| 14336 | 256x256x64w8 / 128x128x64w4 | 0.619 | 0.46% | 0.15% | 0 of 152 |
| 14336 | 128x128x128w4 / 128x128x64w4 | 1.107 | 0.79% | 0.27% | 0 of 152 |
| 14336 | 128x128x128w4 / 256x256x64w8 | 1.787 | 0.88% | 0.32% | 0 of 152 |
| 3072 | 256x256x64w8 / 128x128x64w4 | 0.511 | 1.04% | 0.30% | 0 of 152 |
| 3072 | 128x128x128w4 / 128x128x64w4 | 0.998 | 0.67% | 0.21% | 45 of 152 |
| 3072 | 128x128x128w4 / 256x256x64w8 | 1.951 | 0.89% | 0.23% | 0 of 152 |
| 8448 | 256x256x64w8 / 128x128x64w4 | 0.538 | 0.37% | 0.13% | 0 of 152 |
| 8448 | 128x128x128w4 / 128x128x64w4 | 1.032 | 0.32% | 0.11% | 0 of 152 |
| 8448 | 128x128x128w4 / 256x256x64w8 | 1.919 | 0.45% | 0.14% | 0 of 152 |
| 71680 | 256x256x64w8 / 128x128x64w4 | 0.525 | 0.33% | 0.11% | 0 of 152 |
| 71680 | 128x128x128w4 / 128x128x64w4 | 1.013 | 0.82% | 0.33% | 0 of 152 |
| 71680 | 128x128x128w4 / 256x256x64w8 | 1.929 | 0.82% | 0.31% | 0 of 152 |

