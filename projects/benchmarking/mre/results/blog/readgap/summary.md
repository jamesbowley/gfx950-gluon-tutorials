# Why does a 64 MiB read look faster after a long gap? (MI355X)

blog_gapspin.py found bursts of 4 reads after a 5 or 20 ms GPU-side gap about 11% faster than back to back,
but only by subtraction (time per burst and gap, minus the spin alone). Here every read times itself: each of
its programs stamps its start and end on the GPU's constant 100 MHz clock (s_memrealtime), and the read's
duration is the latest end minus the earliest start. No subtraction, no host, no trace. Four checks:
  1 self-timed reads, per position in the burst (is the saving in the first read, or in all of them?)
  2 bursts of 8 against bursts of 4 after a 5 ms gap (4 x 64 MiB is the size of the last-level cache)
  3 non-temporal loads (.cg, which install nothing in the last-level cache) after 1 and 5 ms gaps
  4 gaps of 1, 2, 3, 4, 5 and 20 ms, to find where the step is

The ring is 32 separately allocated 64 MiB buffers (2 GiB, 1.9 GiB of other data between two uses of a
buffer), each read once per graph replay, followed after initialisation by one 512 MiB read. A gap is a spin
kernel on one workgroup (blog_neighbours.spin_launch). Conditions:
  b2b, b2b_nt        the 32 reads back to back (normal, .cg)
  g<t>_b4            bursts of 4 reads, each burst after a gap of t (1, 2, 3, 4, 5, 20 ms)
  g5ms_b8            bursts of 8 after 5 ms
  g1ms_b4_nt, g5ms_b4_nt   .cg bursts of 4 after 1 and 5 ms
A sample is the stamps of the last of K replays queued back to back (K covers at least 20 ms), so the host's
copy of the stamps never idles the GPU before the reads it measures. Conditions are interleaved in ROUNDS
shuffled rounds of BLOCK_S blocks after WARM_S of b2b.

Each read's own duration: the latest end minus the earliest start of its programs on the 100 MHz clock. 'vs b2b' is against the back-to-back reads with the same loads. 'gap before burst': from the previous read's end to the burst's first read's start (spin plus hand-offs). Clock, power and memory traffic are the blocks' firmware means (reads and gaps together).

| condition | gap ms | burst | loads | samples | read us | vs b2b % | by position vs b2b % | gap before burst us | gap within burst us | clock MHz | UCLK MHz | socket W |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2b | 0 |  | default | 531 | 10.855 | +0.00 |  | NaN | 0.98 | 2335 | 2000 | 999 |
| b2b_nt | 0 |  | .cg | 517 | 10.540 | +0.00 |  | NaN | 0.97 | 2329 | 2000 | 980 |
| g1ms_b4 | 1 | 4 | default | 420 | 10.911 | +0.51 | +2.8, +0.1, -0.3, -0.6 | 1002.0 | 1.00 | 2386 | 2000 | 336 |
| g2ms_b4 | 2 | 4 | default | 321 | 10.913 | +0.53 | +2.2, +0.2, -0.2, -0.2 | 2002.0 | 1.00 | 2388 | 2000 | 320 |
| g3ms_b4 | 3 | 4 | default | 216 | 10.911 | +0.51 | +2.1, +0.2, -0.2, -0.1 | 3001.9 | 1.00 | 2388 | 2000 | 314 |
| g4ms_b4 | 4 | 4 | default | 165 | 10.920 | +0.60 | +2.1, +0.2, +0.0, +0.1 | 4001.9 | 1.00 | 2388 | 2000 | 312 |
| g5ms_b4 | 5 | 4 | default | 132 | 10.919 | +0.59 | +2.3, +0.2, -0.1, -0.1 | 5001.9 | 1.00 | 2388 | 2000 | 310 |
| g20ms_b4 | 20 | 4 | default | 36 | 10.903 | +0.44 | +1.9, +0.4, -0.2, -0.3 | 20001.9 | 1.00 | 2388 | 2000 | 305 |
| g5ms_b8 | 5 | 8 | default | 258 | 10.873 | +0.16 | +2.1, +0.2, -0.0, -0.1, -0.2, -0.3, -0.3, -0.1 | 5001.9 | 0.99 | 2389 | 2000 | 317 |
| g1ms_b4_nt | 1 | 4 | .cg | 420 | 10.644 | +0.99 | +2.4, +1.0, +0.5, +0.1 | 1002.0 | 0.98 | 2386 | 2000 | 334 |
| g5ms_b4_nt | 5 | 4 | .cg | 132 | 10.659 | +1.13 | +2.5, +1.2, +0.5, +0.3 | 5002.3 | 0.98 | 2388 | 2000 | 310 |

**Reading.** Timed by its own stamps, the read is not faster after any gap: every gap from 1 to 20 ms leaves it within about 0.6% of back to back, the first read of a burst about 2% slower and the rest unchanged, with bursts of 8 and with .cg loads alike. blog_gapspin.py's -11% after 5 and 20 ms was its subtraction: a spin timed alone (spin after spin) costs more per dispatch than the same spin between reads (from the previous read's end to the next read's start), and the difference grows above a few ms:

| gap | spin alone, per dispatch us (gapspin) | spin between reads us (here) | difference us | per read in a burst of 4 us |
|---|---|---|---|---|
| 1 ms | 1002.37 | 1002.01 | +0.36 | +0.09 |
| 5 ms | 5007.02 | 5001.90 | +5.12 | +1.28 |
| 20 ms | 20008.84 | 20001.94 | +6.90 | +1.73 |

