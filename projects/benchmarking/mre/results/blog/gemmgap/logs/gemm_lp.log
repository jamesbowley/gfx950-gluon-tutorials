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

GEMM 4096x4096x8192, 256x256 tile (power-bound). 256 workgroups; copies {'A': 32, 'B': 32, 'C': 32}, period 32. Run on 0000:85:00.0 (amd-smi 4), 120 s warm-up, 4 rounds of 5 s blocks.

| condition | gap us | burst | samples | own us | vs b2b % (95%) | by position vs b2b % | gap before burst us | gap within burst us | event us per dispatch | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2b | 0 |  | 380 | 183.286 | +0.00 (0.00) |  | NaN | 3.64 | 186.796 | 1673 | 1401 | 1.00 |
| plain | 0 |  |  | 186.695 | +1.86 (0.18) |  | NaN | NaN | 186.695 | 1669 | 1401 | 1.00 |
| g10us | 10 | 4 | 335 | 181.519 | -0.96 (0.27) | -1.0, -0.9, -0.9, -1.1 | 15.0 | 3.62 | 188.219 | 1687 | 1400 | 1.00 |
| g100us | 100 | 4 | 354 | 172.015 | -6.15 (0.84) | -6.0, -5.8, -6.2, -6.5 | 104.5 | 3.30 | 200.842 | 1839 | 1398 | 0.97 |
| g1ms | 1000 | 4 | 336 | 168.195 | -8.23 (0.72) | -7.8, -8.0, -8.4, -8.8 | 1004.8 | 3.15 | 421.755 | 2170 | 867 | 0.32 |
| g5ms | 5000 | 4 | 200 | 177.087 | -3.38 (0.62) | -3.3, -3.4, -3.1, -3.7 | 5004.9 | 3.10 | 1430.738 | 2268 | 451 | 0.15 |
| g20ms | 20000 | 4 | 59 | 177.677 | -3.06 (0.65) | -2.1, -3.3, -3.3, -3.5 | 20004.1 | 3.10 | 5180.986 | 2348 | 342 | 0.04 |

## gemm_lp

GEMM 2048x2048x8192, 256x256 tile (64 tiles). 64 workgroups; copies {'A': 32, 'B': 32, 'C': 128}, period 128. Run on 0000:85:00.0 (amd-smi 4), 120 s warm-up, 4 rounds of 5 s blocks.

| condition | gap us | burst | samples | own us | vs b2b % (95%) | by position vs b2b % | gap before burst us | gap within burst us | event us per dispatch | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2b | 0 |  | 340 | 136.455 | +0.00 (0.00) |  | NaN | 2.45 | 138.919 | 2281 | 800 | 0.00 |
| plain | 0 |  |  | 138.565 | +1.55 (0.04) |  | NaN | NaN | 138.565 | 2281 | 801 | 0.00 |
| g10us | 10 | 4 | 332 | 136.469 | +0.01 (0.03) | +0.2, +0.5, -0.3, -0.3 | 13.3 | 2.46 | 141.655 | 2283 | 816 | 0.00 |
| g100us | 100 | 4 | 292 | 136.515 | +0.04 (0.14) | +0.3, +0.5, -0.3, -0.3 | 103.4 | 2.46 | 164.218 | 2301 | 723 | 0.00 |
| g1ms | 1000 | 4 | 183 | 136.637 | +0.13 (0.30) | +0.5, +0.5, -0.3, -0.2 | 1003.3 | 2.46 | 389.370 | 2362 | 481 | 0.00 |
| g5ms | 5000 | 4 | 56 | 138.099 | +1.21 (0.11) | +1.5, +1.6, +0.7, +1.0 | 5003.4 | 2.42 | 1390.803 | 2372 | 348 | 0.00 |
| g20ms | 20000 | 4 | 16 | 138.121 | +1.22 (0.12) | +1.5, +1.6, +0.8, +1.0 | 20003.4 | 2.42 | 5140.849 | 2380 | 312 | 0.00 |

For comparison, blog_gapspin.py's 'minus spin' values (subtraction, quick mode, 9 Dec) are in results/blog/gapspin/summary.md.

