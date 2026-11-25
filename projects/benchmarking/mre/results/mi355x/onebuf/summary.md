# 8 sets carved from one buffer, time per set (MI355X)

Kernel-trace median per set over 45 laps. Spread: (slowest - fastest set) / median. CI: median 95% half-width of one set's median. r: per-set times of process 1 against process 2 (does the pattern follow the layout?). Shift effect: 'shift' ring mean minus 'same' ring mean.

| stride | kernel | layout | median us | spread p1 | spread p2 | CI | r p1 vs p2 |
|---|---|---|---|---|---|---|---|
| 16384 | tile_read | same | 240.6 | 0.88% | 0.85% | 0.18% | +0.84 |
| 16384 | tile_read | shift | 241.2 | 1.58% | 1.41% | 0.20% | +0.95 |
| 16384 | aiter | same | 215.5 | 1.17% | 1.41% | 0.19% | +0.95 |
| 16384 | aiter | shift | 216.9 | 1.57% | 1.51% | 0.18% | +0.90 |
| 16512 | tile_read | same | 308.9 | 5.04% | 5.39% | 0.33% | +0.97 |
| 16512 | tile_read | shift | 305.9 | 5.64% | 5.52% | 0.32% | +0.95 |
| 16512 | aiter | same | 253.1 | 1.98% | 2.12% | 0.17% | +0.85 |
| 16512 | aiter | shift | 252.6 | 2.94% | 3.45% | 0.17% | +0.88 |
| 14336 | tile_read | same | 214.1 | 0.71% | 0.69% | 0.19% | +0.91 |
| 14336 | tile_read | shift | 213.6 | 0.58% | 0.37% | 0.21% | +0.92 |
| 14336 | aiter | same | 215.9 | 1.06% | 0.80% | 0.25% | +0.70 |
| 14336 | aiter | shift | 215.1 | 1.43% | 0.99% | 0.22% | +0.79 |
| 3072 | tile_read | same | 860.9 | 1.45% | 0.96% | 0.11% | +0.77 |
| 3072 | tile_read | shift | 862.1 | 1.35% | 1.16% | 0.11% | +0.82 |
| 3072 | aiter | same | 661.1 | 0.36% | 0.52% | 0.10% | +0.85 |
| 3072 | aiter | shift | 652.6 | 1.49% | 1.62% | 0.09% | +1.00 |

## Decision

- 16384 tile_read: same offsets spread 0.88% (per-set effect that follows the layout); B shifted 256 B x set: spread 1.58%, r +0.95.
- 16384 aiter: same offsets spread 1.41% (per-set effect that follows the layout); B shifted 256 B x set: spread 1.57%, r +0.90.
- 16512 tile_read: same offsets spread 5.39% (per-set effect that follows the layout); B shifted 256 B x set: spread 5.64%, r +0.95.
- 16512 aiter: same offsets spread 2.12% (per-set effect that follows the layout); B shifted 256 B x set: spread 3.45%, r +0.88.
- 14336 tile_read: same offsets spread 0.71% (no per-set effect); B shifted 256 B x set: spread 0.58%, r +0.92.
- 14336 aiter: same offsets spread 1.06% (no per-set effect); B shifted 256 B x set: spread 1.43%, r +0.79.
- 3072 tile_read: same offsets spread 1.45% (per-set effect from physical pages (does not reproduce)); B shifted 256 B x set: spread 1.35%, r +0.82.
- 3072 aiter: same offsets spread 0.52% (per-set effect that follows the layout); B shifted 256 B x set: spread 1.62%, r +1.00.
