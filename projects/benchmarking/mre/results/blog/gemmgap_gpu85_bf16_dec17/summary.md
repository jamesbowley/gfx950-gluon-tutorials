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

GEMM 4096x4096x8192, 256x256 tile (power-bound), BF16. 256 workgroups; copies {'A': 32, 'B': 32, 'C': 32}, period 32. Run on 0000:85:00.0 (amd-smi 4), 120 s warm-up, 4 rounds of 5 s blocks.

| condition | gap us | burst | samples | own us | vs b2b % (95%) | by position vs b2b % | gap before burst us | gap within burst us | event us per dispatch | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2b | 0 |  | 405 | 170.993 | +0.00 (0.00) |  | NaN | 3.34 | 174.294 | 1790 | 1401 | 1.00 |
| plain | 0 |  |  | 173.981 | +1.75 (0.43) |  | NaN | NaN | 173.981 | 1786 | 1401 | 1.00 |
| g10us | 10 | 4 | 359 | 170.329 | -0.39 (0.45) | -0.4, -0.4, -0.4, -0.4 | 14.5 | 3.32 | 176.470 | 1803 | 1401 | 1.00 |
| g100us | 100 | 4 | 366 | 164.507 | -3.79 (0.22) | -3.8, -3.8, -3.7, -3.8 | 104.4 | 3.23 | 193.129 | 1950 | 1389 | 0.91 |
| g1ms | 1000 | 4 | 339 | 166.068 | -2.88 (1.49) | -3.0, -3.1, -2.8, -2.6 | 1004.3 | 3.17 | 419.640 | 2226 | 841 | 0.30 |
| g5ms | 5000 | 4 | 200 | 171.807 | +0.48 (0.77) | +0.5, +0.5, +0.5, +0.5 | 5004.3 | 3.13 | 1425.368 | 2303 | 438 | 0.13 |
| g20ms | 20000 | 4 | 60 | 172.113 | +0.66 (0.63) | +0.6, +0.7, +0.7, +0.6 | 20004.3 | 3.12 | 5175.667 | 2371 | 339 | 0.04 |

For comparison, blog_gapspin.py's 'minus spin' values (subtraction, quick mode, 9 Dec) are in results/blog/gapspin/summary.md.

