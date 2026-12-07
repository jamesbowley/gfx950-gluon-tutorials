# Deleting instructions from v9: time, clock and cycles (MI355X)

Variants of one compiled kernel, with instruction lines deleted from its AMDGCN. An MFMA whose operand read was deleted reads whatever its registers hold; one whose LDS tile was not refilled reads what is left in LDS. Only full produces correct results.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## square_pb

v9, 4096 x 4096 x 8192 (256 tiles, at the power limit).

Run `square_pb` on 0000:e5:00.0 (amd-smi 6): warm-up settled after 50 s (2 rounds, PPT 0.50), then 4 measured rounds of 5 s blocks.

| variant | rounds | us per dispatch | vs full % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 4 | 186.666 | baseline | baseline | 1668 | 1600 | 1500 | 2000 | 1401 | 798 | 114 | 1.00 | 60.5 | 899 |
| reassembled | 4 | 186.807 | +0.08 (0.31) | +0.05 (0.33) | 1668 | 1598 | 1500 | 2000 | 1401 | 797 | 114 | 1.00 | 59.8 | 898 |
| no_global | 4 | 162.047 | -13.19 (0.06) | -2.45 (0.64) | 1874 | 1802 | 1500 | 2000 | 1355 | 914 | 60 | 0.44 | 62.4 | 207 |
| no_lds | 4 | 152.522 | -18.29 (0.18) | +4.37 (0.20) | 2131 | 2075 | 1500 | 2000 | 1218 | 679 | 120 | 0.01 | 54.8 | 1100 |
| mfma_only | 4 | 135.445 | -27.44 (0.10) | -6.52 (0.29) | 2149 | 2107 | 1500 | 2000 | 843 | 542 | 59 | 0.00 | 49.1 | 248 |

![square_pb](fig_square_pb.png)

Time against full, split into cycles (time x mean XCD clock) and clock: t_v / t_f = (c_v / c_f) / (f_v / f_f).

| variant | time % | cycles % | clock % | time change from the clock alone % | clock MHz (variant / full) | socket W (variant / full) | PPT (variant / full) |
|---|---|---|---|---|---|---|---|
| reassembled | +0.08 | +0.05 | -0.02 | +0.02 | 1668 / 1668 | 1401 / 1401 | 1.00 / 1.00 |
| no_global | -13.19 | -2.45 | +12.37 | -11.01 | 1874 / 1668 | 1355 / 1401 | 0.44 / 1.00 |
| no_lds | -18.29 | +4.37 | +27.74 | -21.72 | 2131 / 1668 | 1218 / 1401 | 0.01 / 1.00 |
| mfma_only | -27.44 | -6.52 | +28.83 | -22.38 | 2149 / 1668 | 843 / 1401 | 0.00 / 1.00 |

Instructions in each code object (from its disassembly; the ISA check confirms each is the original minus exactly the deleted lines):

| variant | lines deleted | ISA check | total | v_mfma | buffer_load | ds_read | ds_write | buffer_store | s_waitcnt | s_barrier |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0 | yes | 2626 | 512 | 64 | 160 | 32 | 32 | 60 | 30 |
| reassembled | 0 | yes | 2626 | 512 | 64 | 160 | 32 | 32 | 60 | 30 |
| no_global | 64 | yes | 2562 | 512 | 0 | 160 | 32 | 32 | 60 | 30 |
| no_lds | 128 | yes | 2498 | 512 | 64 | 32 | 32 | 32 | 60 | 30 |
| mfma_only | 192 | yes | 2434 | 512 | 0 | 32 | 32 | 32 | 60 | 30 |

Edited sources, code objects and the deleted lines: `timing_common/_gen/ablate`.

## square_lp

v9, 2048 x 2048 x 8192 (64 tiles, below the power limit).

Run `square_lp` on 0000:e5:00.0 (amd-smi 6): warm-up settled after 50 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| variant | rounds | us per dispatch | vs full % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 4 | 139.176 | baseline | baseline | 2278 | 2245 | 1500 | 2000 | 806 | 420 | 90 | 0.00 | 45.2 | 542 |
| reassembled | 4 | 139.234 | +0.04 (0.19) | +0.01 (0.18) | 2278 | 2246 | 1500 | 2000 | 806 | 420 | 90 | 0.00 | 45.2 | 542 |
| no_global | 4 | 126.539 | -9.08 (0.22) | -7.55 (0.28) | 2317 | 2281 | 1500 | 2000 | 653 | 398 | 52 | 0.00 | 44.2 | 66 |
| no_lds | 4 | 134.982 | -3.01 (0.14) | +0.32 (0.11) | 2357 | 2332 | 1500 | 2000 | 639 | 274 | 90 | 0.00 | 44.3 | 559 |
| mfma_only | 4 | 120.417 | -13.48 (0.10) | -10.39 (0.12) | 2360 | 2332 | 1500 | 2000 | 464 | 225 | 51 | 0.00 | 43.2 | 70 |

![square_lp](fig_square_lp.png)

Time against full, split into cycles (time x mean XCD clock) and clock: t_v / t_f = (c_v / c_f) / (f_v / f_f).

| variant | time % | cycles % | clock % | time change from the clock alone % | clock MHz (variant / full) | socket W (variant / full) | PPT (variant / full) |
|---|---|---|---|---|---|---|---|
| reassembled | +0.04 | +0.01 | -0.03 | +0.03 | 2278 / 2278 | 806 / 806 | 0.00 / 0.00 |
| no_global | -9.08 | -7.55 | +1.69 | -1.66 | 2317 / 2278 | 653 / 806 | 0.00 / 0.00 |
| no_lds | -3.01 | +0.32 | +3.44 | -3.33 | 2357 / 2278 | 639 / 806 | 0.00 / 0.00 |
| mfma_only | -13.48 | -10.39 | +3.57 | -3.45 | 2360 / 2278 | 464 / 806 | 0.00 / 0.00 |

Instructions in each code object (from its disassembly; the ISA check confirms each is the original minus exactly the deleted lines):

| variant | lines deleted | ISA check | total | v_mfma | buffer_load | ds_read | ds_write | buffer_store | s_waitcnt | s_barrier |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 0 | yes | 2626 | 512 | 64 | 160 | 32 | 32 | 60 | 30 |
| reassembled | 0 | yes | 2626 | 512 | 64 | 160 | 32 | 32 | 60 | 30 |
| no_global | 64 | yes | 2562 | 512 | 0 | 160 | 32 | 32 | 60 | 30 |
| no_lds | 128 | yes | 2498 | 512 | 64 | 32 | 32 | 32 | 60 | 30 |
| mfma_only | 192 | yes | 2434 | 512 | 0 | 32 | 32 | 32 | 60 | 30 |

Edited sources, code objects and the deleted lines: `timing_common/_gen/ablate`.

