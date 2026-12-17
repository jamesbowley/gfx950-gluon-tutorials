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

## gemm_pb_bf16

GEMM 4096x4096x8192, 256x256 tile (power-bound), BF16. 256 workgroups; copies {'A': 32, 'B': 32, 'C': 32}, period 32. Run on 0000:65:00.0 (amd-smi 2), 120 s warm-up, 4 rounds of 5 s blocks.

| condition | gap us | burst | samples | own us | vs b2b % (95%) | by position vs b2b % | gap before burst us | gap within burst us | event us per dispatch | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2b | 0 |  | 393 | 176.489 | +0.00 (0.00) |  | NaN | 3.68 | 180.081 | 1723 | 1397 | 1.00 |
| plain | 0 |  |  | 179.780 | +1.86 (0.17) |  | NaN | NaN | 179.780 | 1722 | 1401 | 1.00 |
| g10us | 10 | 4 | 349 | 174.443 | -1.16 (0.78) | -1.2, -1.2, -1.1, -1.1 | 14.8 | 3.56 | 180.937 | 1747 | 1401 | 1.00 |
| g100us | 100 | 4 | 361 | 169.162 | -4.15 (0.89) | -4.1, -4.2, -4.2, -4.1 | 104.2 | 3.22 | 197.599 | 1905 | 1384 | 0.83 |
| g1ms | 1000 | 4 | 333 | 171.117 | -3.04 (1.30) | -3.0, -3.1, -3.1, -3.0 | 1004.1 | 3.17 | 424.615 | 2196 | 829 | 0.28 |
| g5ms | 5000 | 4 | 200 | 174.988 | -0.85 (0.97) | -0.8, -0.9, -0.9, -0.9 | 5004.1 | 3.14 | 1428.528 | 2289 | 438 | 0.14 |
| g20ms | 20000 | 4 | 60 | 176.056 | -0.25 (0.62) | -0.1, -0.3, -0.3, -0.3 | 20004.2 | 3.14 | 5179.610 | 2361 | 335 | 0.04 |

## gemm_lp_bf16

GEMM 2048x2048x8192, 256x256 tile (64 tiles), BF16. 64 workgroups; copies {'A': 32, 'B': 32, 'C': 128}, period 128. Run on 0000:65:00.0 (amd-smi 2), 120 s warm-up, 4 rounds of 5 s blocks.

| condition | gap us | burst | samples | own us | vs b2b % (95%) | by position vs b2b % | gap before burst us | gap within burst us | event us per dispatch | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2b | 0 |  | 344 | 135.400 | +0.00 (0.00) |  | NaN | 2.47 | 137.868 | 2309 | 776 | 0.00 |
| plain | 0 |  |  | 137.456 | +1.52 (0.09) |  | NaN | NaN | 137.456 | 2310 | 778 | 0.00 |
| g10us | 10 | 4 | 336 | 135.302 | -0.07 (0.02) | -0.1, -0.2, -0.0, -0.0 | 13.4 | 2.47 | 140.537 | 2312 | 777 | 0.00 |
| g100us | 100 | 4 | 292 | 135.245 | -0.11 (0.09) | +0.0, -0.3, -0.0, -0.1 | 103.4 | 2.48 | 162.978 | 2329 | 705 | 0.00 |
| g1ms | 1000 | 4 | 184 | 135.544 | +0.11 (0.20) | +0.1, +0.0, +0.2, +0.1 | 1003.4 | 2.49 | 388.312 | 2377 | 468 | 0.00 |
| g5ms | 5000 | 4 | 56 | 137.421 | +1.49 (0.17) | +1.2, +1.3, +1.8, +1.6 | 5003.5 | 2.49 | 1390.204 | 2383 | 342 | 0.00 |
| g20ms | 20000 | 4 | 16 | 137.387 | +1.47 (0.06) | +1.2, +1.3, +1.8, +1.6 | 20003.5 | 2.48 | 5140.236 | 2390 | 308 | 0.00 |

For comparison, blog_gapspin.py's 'minus spin' values (subtraction, quick mode, 9 Dec) are in results/blog/gapspin/summary.md.

