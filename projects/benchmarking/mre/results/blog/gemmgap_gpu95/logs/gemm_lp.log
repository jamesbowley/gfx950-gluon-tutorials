# GEMMs after a GPU-side gap, timed by their own stamps (MI355X)

blog_gapspin.py timed bursts of 4 GEMMs after a spin-kernel gap by subtraction (time per burst and gap, minus
the spin timed alone), which blog_readgap.py showed is biased after gaps of 5 ms or more. Here every GEMM
times itself, as blog_readgap.py's reads do: each workgroup stamps its start and end on the GPU's constant
100 MHz clock (s_memrealtime), and a dispatch's duration is the latest end minus the earliest start. No
subtraction, no host, no trace. The kernel is AITER's gfx950 a16w16 kernel with the two stamps added
(timing_common/_gen/gemm_a16w16_stamped.py).

One process per target (gemm_pb, gemm_lp). Each tensor has its own separately allocated copies, by the
rotation rule (timing_common.rotation.copies); dispatch j uses copy j % n of each, one period per graph
replay, then one 512 MiB read after initialisation. Conditions:
  b2b            the period's GEMMs back to back
  g<t>_b4        bursts of 4 GEMMs, each burst after a spin on one workgroup lasting t (10 us to 20 ms)
  plain          the unpatched kernel on the same tensors, back to back, timed by events (what the stamps cost)
A sample is the stamps of the last of K replays queued back to back (K covers at least MIN_SAMPLE_MS), so the
host's copy of the stamps never idles the GPU before the GEMMs it measures. Conditions are interleaved in
ROUNDS shuffled rounds of BLOCK_S blocks after WARM_S of b2b.

A GEMM's own duration: the latest end minus the earliest start of its workgroups on the 100 MHz clock. 'vs b2b' is the mean over rounds of the paired difference against b2b in the same round, with its 95% interval; 'plain' is the unpatched kernel timed by events, against the stamped b2b's stamps. 'gap before burst': from the previous GEMM's end to the burst's first GEMM's start (spin plus hand-offs). Clock, power and PPT are the blocks' firmware means (GEMMs and gaps together).

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound). 256 workgroups; copies {'A': 32, 'B': 32, 'C': 32}, period 32. Run on 0000:95:00.0 (amd-smi 5), 120 s warm-up, 4 rounds of 5 s blocks.

| condition | gap us | burst | samples | own us | vs b2b % (95%) | by position vs b2b % | gap before burst us | gap within burst us | event us per dispatch | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2b | 0 |  | 384 | 181.085 | +0.00 (0.00) |  | NaN | 3.68 | 184.690 | 1686 | 1401 | 1.00 |
| plain | 0 |  |  | 184.433 | +1.85 (0.23) |  | NaN | NaN | 184.433 | 1685 | 1401 | 1.00 |
| g10us | 10 | 4 | 340 | 179.557 | -0.84 (0.29) | -0.8, -0.8, -0.9, -0.9 | 14.7 | 3.50 | 185.801 | 1722 | 1401 | 1.00 |
| g100us | 100 | 4 | 357 | 170.996 | -5.57 (0.59) | -5.5, -5.3, -5.6, -5.9 | 104.3 | 3.24 | 199.530 | 1870 | 1396 | 0.94 |
| g1ms | 1000 | 4 | 338 | 166.649 | -7.97 (1.07) | -7.6, -7.8, -8.0, -8.5 | 1004.3 | 3.16 | 420.102 | 2178 | 856 | 0.31 |
| g5ms | 5000 | 4 | 200 | 173.070 | -4.43 (0.48) | -4.2, -4.3, -4.4, -4.7 | 5004.2 | 3.11 | 1426.600 | 2282 | 451 | 0.14 |
| g20ms | 20000 | 4 | 60 | 174.036 | -3.89 (0.21) | -3.7, -3.8, -3.9, -4.1 | 20004.1 | 3.11 | 5177.558 | 2357 | 346 | 0.04 |

## gemm_lp

GEMM 2048x2048x8192, 256x256 tile (64 tiles). 64 workgroups; copies {'A': 32, 'B': 32, 'C': 128}, period 128. Run on 0000:95:00.0 (amd-smi 5), 120 s warm-up, 4 rounds of 5 s blocks.

| condition | gap us | burst | samples | own us | vs b2b % (95%) | by position vs b2b % | gap before burst us | gap within burst us | event us per dispatch | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2b | 0 |  | 343 | 135.858 | +0.00 (0.00) |  | NaN | 2.46 | 138.322 | 2296 | 796 | 0.00 |
| plain | 0 |  |  | 137.741 | +1.39 (0.24) |  | NaN | NaN | 137.741 | 2299 | 799 | 0.00 |
| g10us | 10 | 4 | 336 | 135.687 | -0.13 (0.27) | -0.1, -0.0, -0.3, -0.1 | 13.3 | 2.46 | 140.882 | 2300 | 798 | 0.00 |
| g100us | 100 | 4 | 292 | 135.648 | -0.15 (0.14) | -0.0, -0.1, -0.4, -0.1 | 103.4 | 2.46 | 163.360 | 2317 | 726 | 0.00 |
| g1ms | 1000 | 4 | 184 | 135.610 | -0.18 (0.35) | -0.0, -0.1, -0.4, -0.2 | 1003.4 | 2.47 | 388.345 | 2376 | 485 | 0.00 |
| g5ms | 5000 | 4 | 56 | 138.107 | +1.65 (0.16) | +2.0, +1.5, +1.4, +1.8 | 5003.4 | 2.43 | 1390.820 | 2380 | 352 | 0.00 |
| g20ms | 20000 | 4 | 16 | 138.010 | +1.58 (0.30) | +1.9, +1.5, +1.3, +1.7 | 20003.6 | 2.42 | 5140.796 | 2386 | 316 | 0.00 |

For comparison, blog_gapspin.py's 'minus spin' values (subtraction, quick mode, 9 Dec) are in results/blog/gapspin/summary.md.

