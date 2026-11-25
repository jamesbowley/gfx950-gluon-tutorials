# How big the rotating buffer has to be

A kernel timed in a loop on the same inputs finds them in the cache from the second iteration
on. A rotating buffer avoids this. It keeps N copies (sets) of every tensor the kernel touches
and uses them in turn, so that each dispatch finds its data gone from the cache. This document
measures how many sets are needed on MI355X, with checks on MI350X (section "MI350X"). The
timing method is the one from
[kernel_timing.md](kernel_timing.md): a graph replay with one event pair around it.

Let D be the bytes of one set (inputs and outputs) and L = 256 MiB, the Infinity Cache, which is
the last cache level. The published rule is a total footprint of at least 2L (CUTLASS; AMD's
`hipblaslt-bench --rotating 512` uses the same 512 MB). How the data is reused gives two bounds:

- **Any access order:** the last line touched in one visit to a set can be the first touched in
  the next. Only the other N-1 sets pass through the cache in between, so N = ceil(L/D) + 1.
- **An order that repeats exactly:** every line's reuse distance is the whole footprint, so
  N = floor(L/D) + 1 is enough, and one set once D > L.

For D < L the 2L rule asks for more sets than either bound.

## The experiment

Three kernels:
- a streaming read over a ring of r x D bytes, in the same order every lap, and reversed on
  alternate laps (the worst case);
- AITER's skinny GEMM (M = 64, N = 65536);
- the tutorial's square GEMM (4096 x 4096).

Each point is a graph of at least 128 dispatches covering whole periods of the rotation. It is
warmed up for 0.5 s (1 s for the square GEMM), then timed over 1 s (2 s) of replays.

A run counts as **cold** when the firmware's HBM traffic per dispatch, divided by D, has reached
its plateau: "cold from" is the smallest r or N from which every larger point is within 0.5% of
the HBM/D at the largest r or N. The plateau is 1.00 for most kernels (0 means everything came
from cache). An earlier version of this page used HBM/D >= 0.95, which called points cold up to
1% short of the plateau (D = 100 MiB at r = 3.5 read 0.989; the plateau, 1.001, starts at
r = 3.75 to 4). Compare points within a curve: each job ran on one GPU, and GPUs differ.

## The read kernel needs the any-order rule's whole sets

![HBM traffic per dispatch, read kernel](mre/results/rotating/read/read_hbm_over_d.png)

| D (MiB) | 32 | 64 | 100 | 128 | 192 | 256 | 320 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| any-order rule, r = 1 + L/D | 9 | 5 | 3.56 | 3 | 2.33 | 2 | 1.8 | 1.5 | 1.25 |
| any-order rule, whole sets ceil(L/D) + 1 | 9 | 5 | 4 | 3 | 3 | 2 | 2 | 2 | 2 |
| 2L rule, r = 2L/D | 16 | 8 | 5.12 | 4 | 2.67 | 2 | 1.6 | 1 | 0.5 |
| cold from r, alternating order | 10 | 5.5 | 4 | 3 | 3 | 2 | 2 | 2 | 1.75 |
| cold from r, forward order | 12 | 5.5 | 3.75 | 2.75 | 2 | 1.75 | 2 | 1 | 1 |

- **In the worst order, the any-order rule's whole number of sets, ceil(L/D) + 1, is what is
  needed.** The extra sets of the 2L rule change nothing. When D divides L at small D (32 and
  64 MiB, where (N - 1) D = L exactly), a little more is needed: r = 10 and 5.5, consistent with
  L2 (32 MiB) adding to the 256 MiB. (The forward-order 32 MiB point at r = 12 is the 0.5%
  criterion catching a 0.995 at r = 10.)
- **In a repeated order, a footprint just above L is enough.** For D > L one set is already cold.
- **The step is sharp.** The Infinity Cache behaves like LRU: once the footprint is large
  enough, nothing is left to hit.
- **It matters.** A hot run is 9 to 12% faster (D = 64 to 256 MiB) and draws about 300 W less.

## The GEMMs mostly need no more than the read

![skinny GEMM](mre/results/rotating/skinny/skinny_m64_n65536.png)
![square GEMM](mre/results/rotating/square/square_m4096_n4096.png)

| GEMM | K | D (MiB) | cold from N | any-order N | 2L N | time with 1 set / cold |
|---|---|---|---|---|---|---|
| skinny | 256 | 40 | 8 (largest tested, 0.958) | 8 | 13 | 0.67 |
| skinny | 512 | 72 | 6 (5 sets: 0.986) | 5 | 8 | 0.74 |
| skinny | 1024 | 136 | 3 | 3 | 4 | 0.77 |
| skinny | 2048 | 264 | 2 | 2 | 2 | 0.66 |
| skinny | 3072 to 8192 | 392 to 1033 | 1 | 2 | 1 to 2 | 1.00 |
| square | 1024 | 48 | 8 (7 not tested) | 7 | 11 | 0.96 |
| square | 4096 | 96 | 4 | 4 | 6 | 1.01 |
| square | 8192 | 160 | 3 (2 sets: 0.98) | 3 | 4 | 1.02 |
| square | 16384 to 32768 | 288 to 544 | 1 to 2 | 2 | 1 to 2 | 0.98 to 1.00 |

- **Most shapes go cold at or below the any-order rule.** M = 16 to 256 and N = 32K to 128K for
  skinny, and M = N = 2048 to 8192 for square, behave the same
  (`mre/results/rotating/skinny_mn`, `square_mn`).
- **A few need one set more:** skinny K = 512 (6 against 5), square K = 1024 (8 against 7),
  square 2048 x 2048 at K = 15360 (D = 128 MiB: 4 against 3; 3 sets read 0.987), and AITER's
  256 x 128 tile on the 4096 x 4096 x 8192 GEMM (4 against 3, next section). In each case the
  rule's count leaves 1 to 4% of the data in the cache.
- **The memory-bound skinny GEMM is 23 to 34% faster hot.** That is the error from timing it
  without rotation.
- **The power-bound square GEMM barely moves in this sweep** (within 4% either way), but that was
  2 s windows with all 8 GPUs of the node busy. Measured cleanly over 5 minutes (3 rounds of 1
  against 3 sets, one GPU, `long_run.py --methods v9_1set,v9_3sets`, `mre/results/v9_hot/`), the
  v9 square GEMM at K = 8192 is **5.0% faster hot** (179.3 against 188.8 us, p = 0.001). Hot, HBM
  draws 57 W less and the I/O dies 9 W less; at the 1,400 W limit the compute dies get 860
  instead of 800 W, and the slowest die runs at 1,659 instead of 1,581 MHz. So even for a
  power-bound kernel, timing without rotation flatters it, here through power, not memory time.
  MI350X shows the same: 4.6% faster hot (227.3 against 238.3 us), HBM 53 against 107 W, clock
  1,370 against 1,318 MHz at its 1,000 W limit (`mre/results/mi350x/v9_hot/`).

## Tiles and row-stride padding (4096 x 4096 x 8192)

AITER's kernel with four tiles, at 1, 3, 4, 5 and 6 sets (D = 160 MiB; the rule says 3), with
the leading dimension K = 8192 (a 16 KiB row stride) and padded to K + 128 (the MI300/MI350
workload optimization guide warns that a stride that is a multiple of 512 bytes hotspots L2
channels). 3 repeats each, timed after 2 s idle and again after 1 s of replays
(`mre/tiles_pad.py`).

![Tiles: rotating sets and padding](mre/results/tiles_pad/tiles_pad.png)

| tile | 3 sets: us, HBM/D | 4 sets: us, HBM/D | padded, 4 sets: us | 1 set: us |
|---|---|---|---|---|
| 256x256 | 186.2, 0.999 | 186.0, 1.000 | 186.0 | 187.3 |
| 128x256 | 226.7, 1.006 | 226.7, 1.000 | 229.0 | 208.7 |
| 256x128 | 219.4, 0.965 | 222.3, 1.000 | 223.2 | 212.5 |
| 128x128 | 243.0, 0.997 | 242.9, 1.000 | 262.0 | 222.8 |

(warm window, mean of 3 repeats)

- **256 x 128 needs 4 sets.** With 3 it reads 0.965 D from HBM and is 1.3% fast. 4, 5 and 6
  sets agree. The other tiles are cold at 3.
- **Padding does not help this kernel.** 256 x 256 is unchanged; 128 x 256 and 256 x 128 are
  0.4 to 1% slower; 128 x 128 is 7.6% slower, with higher L2-to-memory latency (777 against 658
  cycles) and L1-to-L2 latency (421 against 376). The guide's recommendation is for its TN
  hipBLASLt case; for this kernel the unpadded stride is the better one.
- **Reusing one set flatters the smaller tiles** by 4 to 9%, and makes 256 x 256 0.7% slower, so
  it changes how the tiles compare.

### On MI350X, timed cleanly

`mre/pad_lock.py`: 4 sets, `graph_time` (1 s warm-up, graphs of at least 4 ms, 2 s timed), no
profiler, one process per run after 2 s idle, 3 to 5 runs per point (`mre/results/pad_lock/`).

- **The 128 x 128 penalty is real but smaller here:** padding by 128 elements makes it 2.1 to
  2.2% slower (300.8 against 307.3 us); the other three tiles change by 0.05 to 0.3%.
- **It does not depend on the clock.** The ratio is 1.022 free-running, 1.024 with the clock
  capped at 1,300 MHz, and 1.022 and 1.024 in performance-determinism mode at 1,200 and 1,300 MHz.
- **The padding amount matters more than whether to pad** (128 x 128, free-running):

| pad (elements) | row stride change | us | / unpadded | clock (MHz) | HBM/D |
|---|---|---|---|---|---|
| 0 | - | 300.4 | 1.000 | 1,308 | 1.005 |
| 32 | +64 B | 364.3 | 1.213 | 1,537 | 1.010 |
| 64 | +128 B | 324.3 | 1.080 | 1,424 | 1.010 |
| 128 | +256 B | 306.7 | 1.021 | 1,350 | 1.008 |
| 256 | +512 B | 318.7 | 1.061 | 1,407 | 1.007 |
| 512 | +1 KiB | 314.8 | 1.048 | 1,385 | 1.007 |

  HBM traffic is the same for every pad, so the cost is inside the GPU. A stride that leaves
  rows off a 128-byte line boundary (+64 B) is worst, but the order of the others (128 < 512 <
  256 B) is not explained by alignment alone.
- **What matters first is 128-byte alignment, the cache line size.** A finer sweep (128 x 128)
  ranks strides by the fraction of 128-byte row segments that straddle two lines:
  7/8 of them (+16 B) 1.37x, 3/4 (+32 B, +96 B) 1.32 and 1.35x, 1/2 (+64 B, +192 B) 1.21 and
  1.22x. Strides that are multiples of 128 B cost 2 to 8% with no 256-byte pattern: +128 B 1.08,
  +256 B 1.02, +384 B 1.02 (median), +512 B 1.06, +640 B 1.02, +768 B 1.03, +1 KiB 1.05,
  +2 KiB 1.03. HBM bytes stay at 1.01 D for all of them, so no extra data comes from memory.
  L2's requests to memory are all 128 B (`TCC_EA0_RDREQ_128B`, `open_checks.py`), and so are the
  TCP's requests to L2.
- **It is the stride, not the unused columns.** A contiguous GEMM with K = 8192 + pad, scaled
  to K = 8192, takes the same time as the padded one at every pad (128 x 128: 365.5, 325.7,
  307.4, 318.7 and 314.6 against 364.3, 324.3, 306.7, 318.7 and 314.8 us). So a model whose K is
  simply 8224 or 8448 pays the same.
- **The smaller the tile, the larger the cost.** The pad sweep on every tile (time / unpadded):

| tile | +64 B | +128 B | +256 B | +512 B | +1 KiB |
|---|---|---|---|---|---|
| 256x256 | 1.029 | 1.002 | 1.000 | 1.003 | 1.004 |
| 128x256 | 1.213 | 1.028 | 0.999 | 1.052 | 1.008 |
| 256x128 | 1.166 | 1.036 | 1.003 | 1.030 | 1.008 |
| 128x128 | 1.213 | 1.080 | 1.021 | 1.061 | 1.048 |

- **The counters point at the vector memory path** (`mre/pad_counters.py`, `--pmc`, so counts and
  cycles, not time; `mre/results/mi350x/pad_counters/`). 128 x 128 makes twice the TCP (vector
  L1) accesses of 256 x 256 per dispatch (6.8e7 against 3.4e7) for the same FLOPs. Unpadded, its
  address unit (TA) is already stalled by the TCP 7.6 times as much as 256 x 256's (2.2e7 against
  2.9e6 cycles), and its MFMA-busy share is 27% lower. Padding adds no TCP accesses and, beyond
  +64 B, no L2 requests (+64 B splits half the 128-byte row segments over two lines: 1.5x L2
  reads, for every tile), and the TCP-to-L2 latency does not rise. Yet for 128 x 128 the kernel
  cycles rise by 8 to 33%, the TCP pending-request stalls by 1.3 to 2.2x, the TA stalls by 1.25
  to 2.1x, and the MFMA-busy share falls by 7 to 25%. For 256 x 256 the same counters stay flat
  except at +64 B. So the small tile, with half the reuse, works close to the limit of
  requests the TCP can hold in flight, and a stride that changes how its requests arrive pushes it
  over; the large tile has room to absorb it. Which property of the stride matters (the
  128-byte split explains +64 B, not the order of the others) is for the ATT trace below.
- **Over a whole dispatch the L2 channels are balanced, but not over a short window at +128 B.**
  Requests and memory reads per (XCD, channel), all 128 pairs, are within 0.5% of each other for
  every pad over the full K = 8192 (`mre/pad_xcd_channels.py`, rocprofv3 `--pmc` with
  `select(TCC_REQ, [DIMENSION_XCC=[j], DIMENSION_INSTANCE=[k]])`). To approximate one moment of
  the GEMM, the same script runs a K = 1024 or 256 slice with the same row stride, since every
  workgroup walks K in the same order. There, the +128 B stride concentrates memory reads: in
  each XCD, half the channels take 1.32x the mean and the other half 0.68x (128 x 128,
  K = 1024), channels 8 to 15 for XCDs 0, 1, 4, 5 and 0 to 7 for XCDs 2, 3, 6, 7. The other
  strides stay within 1 to 3% (+512 B: 2.7% at K = 256). Summed over the XCDs the pattern
  cancels, which is why per-channel totals looked flat. 256 x 256 shows the same pattern at
  +128 B (requests 0.84 to 1.15) and loses only 0.2%, so the imbalance costs only the tile that
  is already short of request slots. This accounts for +128 B being the worst aligned stride
  (1.08); it does not explain +512 B and +1 KiB (1.05 to 1.06), which show no imbalance. HBM bank
  conflicts beyond L2, address translation and the order the tiles issue their loads in remain
  for those.

![per (XCD, channel), K = 1024 slice](mre/results/mi350x/pad_xcd_channels/heatmap_k1024_128x128.png)

- **The same in a plain strided read, and why** (`mre/strided_read.py`,
  `mre/results/mi350x/strided_read/`). The kernel reads a 1 GiB (65536, 8192 + pad) fp16 matrix
  the way the GEMM reads A: each program takes 128 rows and walks K, one 128-byte segment per row
  per step. Without any math, +128 B is 17.5% slower than unpadded, while +64 B and +256 B to
  +1 KiB are 2% faster (+16 B is 4x slower only because Triton does not vectorize a stride that
  is not a multiple of 16 elements). So +128 B is a memory-side cost, and +64 B's cost in the
  GEMM comes from its extra line requests in the TCP, not from memory.
- **The L2 channel hash.** Reading one line per dispatch (256 workgroups, 64 volatile loads
  each) under `--pmc` maps each address to its channel. The channel changes every 256 bytes and
  is a linear XOR hash of the address bits: bits 8, 9, 10 give 1, 2, 4; bit 11 gives 15; bits 12
  to 18 repeat 1, 2, 4, 1, 2, 4, 15; bits 22 to 25 give 1, 2, 4, 15 again. The fit reproduces all
  527 probed addresses. XCDs 2, 3, 6 and 7 use channel XOR 8, the other half from XCDs 0, 1, 4
  and 5, which is the checkerboard in the heatmap.
- **Why +128 B cancels.** Row i of a +128 B matrix starts at i x 2^14 + i x 2^7. The second term
  puts bits 1 to 3 of i at address bits 8 to 10 (hash 1, 2, 4); the first puts them at bits 15
  to 17, which hash to the same 1, 2, 4. XORed together they cancel, so 16 consecutive rows land
  on only 2 channels instead of 8 or 16. From the fitted hash, one K step of the walk should give
  1.97x the mean on the busiest (XCD, channel) and 0.31x on the idlest; the counters measured on
  the first step give 1.965 and 0.306. +384 B cancels partly (predicted 1.22/0.77, measured
  1.22/0.77) and costs nothing measurable; the other strides stay within 2%.
- **ATT: the waves are blocked issuing loads, not waiting for data** (`mre/att_pad.py`,
  `mre/results/mi350x/att_pad/summary.md`; one dispatch traced on each of CUs 0 to 7 of shader
  engine 0, mean over the 8). Instruction counts are identical for every pad. Per CU and the
  same FLOPs, 128 x 128 issues 2x the `buffer_load_dwordx4 ... lds` (16,384 against 8,192),
  2x the LDS reads and 4x the barriers of 256 x 256. Unpadded, its waves spend 29% of their
  cycles stalled issuing those loads (256 x 256: 9%) and reach 63.6% MFMA utilization (89.1%).
  Padding raises the load-issue share to 45% (+64 B), 38% (+128 B), 31% (+256 B) and 37%
  (+512 B), with the CU's time 1.33, 1.16, 1.04 and 1.15x unpadded (the `--pmc` cycle counts
  give 1.325, 1.165, 1.08 and 1.14). Waiting on `vmcnt` stays at 1 to 2% throughout, so the cost
  is the rate at which the vector memory path accepts load instructions, not their latency.
  Barrier time rises with it (waves wait for the one still issuing). 256 x 256 goes from 9 to
  15% at +64 B and is otherwise unchanged. A traced CU's span varies by about 15% between CUs,
  hence the 8-CU mean; ATT also exaggerates 256 x 256's +64 B cost (1.12x against 1.03x timed),
  so read the shares, not small span differences.
- **Why short windows matter.** The counters give one total per dispatch. As K advances, the
  step adds 128 s to every address, which moves the busy channels around, so over the whole
  walk every channel gets the same count (1.006/0.992 at +128 B) even though at each step half
  of each XCD's channels are idle and the other half queue twice the requests. Bandwidth depends
  on the requests in flight together, not on the totals, so the distribution has to be measured
  over a window short enough to see that: here, a dispatch that does only 1 or 16 steps. This is
  the kind of layout effect a benchmark should catch: a 2 to 21% change from the row stride alone.
- **Every aligned pad costs something; some cost more.** Sweeping 128 x 128 over +0 to +4 KiB in
  128 B steps (`pad_lock.py`, `results/mi350x/pad_fine/`), unpadded is uniquely the fastest and
  every other stride is 1.9 to 3% slower, with spikes at +128 B (1.078), +512 B (1.060), +1 KiB,
  +2,304 B and +4 KiB (1.047 to 1.049), +3,072 B and +3,712 B (1.038 to 1.039). The per-instruction
  L2 channel spread doesn't predict the spikes (+512 B spreads its rows over as many channels as
  +256 B). The counters across all 33 strides (`pad_counters.py`, `pad_counters_fine_a|b`) do place
  them: L2 requests, hits and misses are identical to 0.3%, L2 tag stalls are no higher and the
  TCP-to-L2 latency is 2 to 10% *lower*, while what tracks the time is inside the CU — TA stalled
  on the TCP (correlation 0.75 to 0.81), TD stalled on the TCP (0.76), TCP pending-request stalls
  (0.71) and, falling with it, MFMA busy (-0.81). UTCL1 misses rise 1.4 to 2.5x with any pad but
  don't follow the spikes.
- **A plain L2-resident read has the floor but different spikes.** 2,048 programs sharing 1,024
  rows, each reading 128 rows x 2 KiB eight times (`strided_read.py --l2`), so the TCP misses and
  L2 serves it all: unpadded 28.2 TB/s; every pad 1 to 4% slower; spikes at +128 B and +256 B
  (1.24 to 1.26), +2,176 B (1.18), +1,792 B and +384 B (1.06 to 1.07); +512 B is 1.016. So the
  floor is a property of the stride (the exact 2^14 stride suits the CU's load path best), but
  which strides spike depends on the kernel's access pattern: its load shape, and in the GEMM the
  relative placement of A and B.
- **Which set it lands on.** Timing each of 8 sets separately (`set_stride.py`), sets differ by at
  most 0.9% for pad 0, +512 B and +1 KiB, and by 1.6 to 3.1% for +128 B (which sets are slow
  changes between allocations). Pad 0 placed at 1, 3 or 7 MiB offsets is not slower. Shifting B
  against A by 256 B steps (`--layout wshift`) moves +128 B from 327.9 to 316.5 us (3.7%) and
  +512 B from 317.3 (no shift, the worst) to 311 to 315 us; pad 0 stays within 0.7%. A rotating
  ring of padded tensors can therefore vary by a few percent from set to set, and a padded
  benchmark can depend on where the allocator puts B relative to A. A controlled-placement read
  (`alloc_read.py`) confirms this for the 16 KiB and +128 B strides (1.2 to 2.6%, reproduced in a
  second process) but finds it under 0.5% at the tuned strides K 7168, 4224 and 35840 (1.2%
  between allocations at K 1536); see "The rule".
- **It's a load-path effect, not just low MFMA efficiency.** The 256 x 256 tile, which issues half
  the loads per FLOP and spends 9% of wave cycles issuing them, hides everything but +64 B; the
  128 x 128 tile (29%) exposes the spikes. That matches "padding hurts when the loads can't be
  hidden". But +128 B also costs 17.5% in an HBM-bound read (L2 channel pairing) and 24% in an
  L2-bound read, with no MFMA at all: any kernel that is load-bound — memory- or L1-throughput-
  bound — sees it.
- **Do not lock clocks to benchmark.** The slower, padded kernels run at a *higher* clock under the
  power limit (1,350 to 1,537 against 1,308 MHz), because they draw less power per cycle; time,
  not clock-normalized throughput, is what to compare. Capping the clock at 1,300 MHz made the
  actual clock settle at about 0.81 of the cap (1,043 to 1,050 MHz, with no limiter reported by
  the firmware) and the kernel 11% slower than free-running; a fixed clock also hides differences
  that come through power, like the 4.6% hot-cache gain above, so it can flatter or penalize one
  variant against another. Setting a minimum clock is not supported on this GPU.

## Run-to-run spread follows the slowest compute die

In the 25 five-minute runs of the 256 x 256 GEMM (5 methods x 5 rounds, one GPU), steady-state
time varies by 1.4% between runs. It correlates with the clock of the slowest of the 8 compute
dies (XCD 3 in every run: 1,573 to 1,596 MHz) at -0.99, and with compute-die power (+0.92,
797 to 802 W), not with HBM power (+0.10) or temperature at the start. The fastest dies run at
about 1,690 MHz; the GEMM, which spreads its work evenly over the dies, waits for the slowest.
The 4-set runs read 0.6% slower than the 3-set runs mostly because they landed at the low end of
that clock range (1,578 to 1,583 MHz); their HBM traffic was the same (1.000 D).

A same-memory check confirms it (`long_run.py --methods rot_ab`, `mre/results/rot_ab/`): 6
processes, each allocating 4 sets once and alternating eight 60 s windows over sets 0-2 and 0-3.

![Same memory, 3 against 4 sets](mre/results/rot_ab/rot_ab.png)

- **The spread is per process:** 188.5 +- 1.2 us with 3 sets and 188.9 +- 0.8 us with 4 sets
  between processes, while windows within one process and rotation differ by only 0.07%. The
  fast processes are the ones whose slowest die runs fast (1,592 against 1,574 to 1,580 MHz), for
  3 and 4 sets alike. The smaller spread of the earlier 4-set runs was chance.
- **On the same memory, 4 sets is 0.20% +- 0.08% slower than 3** (all 6 processes agree), with
  the slowest die 0 to 7 MHz lower and HBM/D 1.000 for both. Whether that is a residue of 3 sets
  below what the HBM counter resolves, or the 4-set graph costing slightly more power, is not
  settled; at 0.2% it does not change the rule.

## Other observations

- **Cache hints.** The bits Triton sets for buffer loads and stores on gfx950
  (`getCtrlBitsForCacheModifierOn_CDNA3_CDNA4` in
  `third_party/amd/lib/TritonAMDGPUToLLVM/Utility.cpp`; global loads and stores go through LLVM's
  volatile and nontemporal flags instead, not checked):

| modifier | load bits | store bits |
|---|---|---|
| default, `.ca` / `.wb` | none | none |
| `.cg` | `nt sc0` | none |
| `.cs` | `nt sc0` | `nt sc0` |
| `.cv` / `.wt` | `sc0 sc1` | `sc0 sc1` |

  - `.cv` loads and `.wt` stores behave like the defaults: the Infinity Cache keeps them (LRU).
  - **`.cg` loads are hit-evict in the Infinity Cache:** a miss does not install the line, and a
    hit is served and evicts it. On MI350X (`mre/cg_probe.py`, S = 32 to 128 MiB): two default
    reads leave S in the Infinity Cache; a 48 MiB read of another buffer then clears L2; the
    first `.cg` read of S takes 0% from HBM and the second 96 to 99%. A `.cg` read of data not in
    the cache leaves nothing there for the next one.
  - **In L2, `.cg` is hit-stream and miss-stream; the default is LRU.** A `.cg` miss puts the
    line at the eviction end, so `.cg` lines displace each other and not the lines other loads
    put there, and a `.cg` hit leaves the line in place. `cg_probe.py` shows both halves. After a
    `.cg` read of S = 32 MiB (which fits in L2), a default read of the same data finds 0.3% of
    it cached, and a second `.cg` read about 1 MiB. After two default reads, the same data
    survives one `.cg` read and then another: 31, 23 and 22 MiB of S = 32, 64 and 128 MiB are
    still served from L2, and a default read after them finds the same.
  - **That is the "about 21 MiB that stays cached" seen with `.cg` on MI355X** (22% of D at
    r = 1, 7% at r = 3, 2.8% at r = 8, D = 100 MiB): about 21 MiB of the ring sits in L2 from
    its default-hint initialization, the `.cg` ring's own misses never evict it, and each lap
    hits it once. 21 MiB / (r x 100 MiB) gives 21%, 7% and 2.6%. The earlier check that ruled L2
    out (`rot_cg_check.py`) used rocprofv3 `--pmc`, which resets L2 before every dispatch, so it
    could not see it. On MI350X the `.cg` ring sweep likewise plateaus at 0.975 to 0.997 D. The
    residue is an artefact of a benchmark where nothing but `.cg` loads touches L2 after
    initialization: a default-hint read of another buffer of at least L2's size (the 256 MiB
    flush read) removes it, as other kernels would in a model.
  - The same policy explains why `.cg` sends the GEMM's re-reads to HBM (next bullet): a tile
    that another workgroup will read again goes in at L2's eviction end, and the Infinity Cache
    did not keep it either.
  - `.cv` (`sc0 sc1`, system scope) bypasses L2 only for coherent memory. These buffers are
    ordinary device memory, so L2 and the Infinity Cache keep them with LRU, which is why `.cv`
    measured the same as the default.
  - In the square GEMM, `.cg` loads also send the kernel's own re-reads of A and B to HBM (2.6 to
    3.3 D), with no change in time.
- **Writes reach HBM even when the data fits.** With one set, a write-only kernel sends 56% of
  its bytes to HBM, and with `.cs` stores it sends 100%. Rotation only removes read traffic.
- **About half of what was written stays dirty, and nothing cleans it while idle.** On MI350X
  (`mre/write_dirty.py`), after 0.3 s of rewriting S MiB, a 512 MiB read finds 47 to 48% of S
  still dirty (it moves 0.47 to 0.48 S more HBM bytes than after the same loop of reads), for
  S = 64, 128 and 200 MiB, and the same after 5 ms, 100 ms or 1 s of idle.
- **Dirty lines are written back by whatever runs next.** After a kernel writes 512 MiB, a
  16 MiB read rotating over 17 sets is 1.45 to 1.86x slower, with 2.2 to 2.5x the L2-to-memory
  latency, on exactly its first 16 dispatches (256 MiB / 16 MiB); the 17th is normal
  (`rot_init.py --configs drain16`). On MI350X it is 14 dispatches (224 MiB, the capacity found
  in the section "MI350X"), and a read flush of R MiB in between removes exactly R MiB of it:

| flush after the 512 MiB write | slow dispatches (8.6 against 4.8 us) | (224 - R) / 16 |
|---|---|---|
| none | 14 | 14 |
| read 128 MiB | 6, then one partly slow | 6 |
| read 192 MiB | 2, then one partly slow | 2 |
| read 256, 320, 384 or 512 MiB | 0 | 0 |

  (3 trials each, all alike; `mre/results/mi350x/flush_size_dirty/`.) **A 256 MiB read is
  enough; 512 MiB adds nothing.** After initializing the sets on the GPU (`read100`), a 256 MiB
  read is likewise as good as 512 MiB. A first-dispatch cost of 1 to 9% remains whatever the
  flush size, so it is not the cache.
- **Initializing the sets on the GPU leaves them in the cache for one period.** Depending on the
  initialization order, the first visit to each set is up to 1.7x slower (draining the dirty
  lines of the last 256 MiB written) or up to 20% faster than steady state.
- **Data copied from the host is not cached, but the first dispatch after the copy is slow** (1.2
  to 1.6x). About 10 ms of arithmetic before it only partly helps (1.07 to 1.2x); a 512 MiB read
  removes most of it (1.02 to 1.09x). It is not a clock: the compute clock is already at 2.2 to
  2.4 GHz, and the fabric and memory clocks stay at 1,500 and 2,000 MHz through the copy and the
  first dispatch (`results/rotating/init3`). The first dispatch after GPU initialization plus a
  read is still 1.27x, so part of it is a first-dispatch cost unrelated to the copy. Cache
  maintenance after the copy, or address translation for pages the copy engine wrote, remain
  possible causes.
- **Graph size changes what a 32 MiB read keeps in the Infinity Cache.** In the graph-size runs
  (`mre/graph_size.py`), the same 10,000 kernels of a 32 MiB read (grid fitted to the data) read
  3.07 us per kernel in graphs of 100, 3.4 us in graphs of 1000 and 4.6 us in graphs of 10,000.
  The firmware's HBM traffic per dispatch is 1.3%, 6.7% and 45% of the 32 MiB (power 600 against
  859 W, clock the same). So for a footprint between the L2 and the Infinity Cache, how often the
  graph ends changes how much the Infinity Cache serves. Why a replay boundary keeps data cached
  is not known; a rotating buffer that is cold by the rule avoids the question.

## MI350X

The same scripts on an MI350X (1,000 W limit, compute clock up to 2,200 MHz; software in
[HANDOVER.md](HANDOVER.md)), results in `mre/results/mi350x/`.

- **The rule holds.** The read ring at D = 64, 100 and 256 MiB is cold from r = 5, 4 and 2 in
  alternating order and 5, 3.25 and 1.5 in forward order: at or below the MI355X values.
- **A single stream gets about 224 to 232 MiB of the Infinity Cache, not 256.** A forward-order
  ring, whose lines all have reuse distance F, swept in 8 MiB steps of F
  (`rotating/hit_curve/summary.md`): fully hot at F = 224 MiB, 12 to 54% from HBM at 232, and
  cold by 248 to 256 MiB for D = 16 and 32 MiB. The dirty-line drain above (14 dispatches of
  16 MiB) gives the same 224 MiB.
- **With a fractional number of sets the hit curve is a sawtooth for large D.** For D = 128 and
  256 MiB the ring is cold only when F is a multiple of 32 MiB (288, 320, 352, 384) and partly
  hot in between (still 0.89 at F = 400 MiB, D = 256). 32 MiB is one pass of the read kernel's
  2,048 programs, so the guess is that only then does each lap repeat the same order; it is not
  tested. Whole sets are not affected (every rule-sized run was cold), but a ring that wraps in
  the middle of a set can stay partly hot well above L.
- **The 1 GiB read is power-bound here:** 987 W at 5.9 TB/s (7.1 TB/s on MI355X, which drew
  1,152 W for it), so memory-bound times are longer than on MI355X even where the traffic is the
  same. Reading with fewer programs (`mre/bw_power.py`, `mre/results/mi350x/bw_power/`), power
  rises linearly with bandwidth, about 360 W plus 120 W per TB/s (0.93 TB/s: 470 W; 4.65 TB/s:
  918 W, limiter off, clocks at 2,199/1,500/1,900 MHz). That line reaches 1,000 W at about
  5.4 TB/s and predicts about 1,210 W for 7.1 TB/s. Every full-grid read sits at the limit
  (5.2 to 5.9 TB/s, PPT residency 0.7 to 0.95). Most of the extra power per TB/s is in the I/O
  dies and HBM, not the compute dies. The limiter's visible actions are small (compute clock
  2,000 to 2,150 MHz, fabric clock 1,390 to 1,490 against 1,500), so it presumably also
  throttles in ways the metrics table does not report. 8 TB/s is the HBM's peak rate; the
  spec sheet does not say it can be sustained within 1,000 W.

## The rule

- **Size:** for D < L, N = ceil(L/D) + 1 sets, plus one more to be safe (ceil(L/D) + 2). For
  D >= L, 2 sets.
  - Why the + 1: in the worst order the last lines a dispatch touches in one set are the first it
    touches on the next visit. Between those two touches only the other N - 1 sets pass through
    the cache, so they alone must fill it: (N - 1) D >= L. The alternating-order read shows it
    directly: D = 128 MiB is cold with 3 sets (256 MiB in between) but not with 2 (128 MiB), and
    D = 256 MiB is cold with 2. A repeated order needs less (forward order: 2.75 and 1.75).
  - Why the safety set: every case that needed more than the rule had D <= 160 MiB and
    (N - 1) D within a few percent of L (32 and 64 MiB reads, skinny K = 512, square K = 1024,
    square 2048 at K = 15360, the 256 x 128 tile). For D >= L every case was cold with 2 sets or
    fewer (reads at 256 to 1,024 MiB, GEMMs at 264 to 1,033 MiB), so a 512 MiB set needs 1 GiB in
    total, not 1.5 GiB. The 2L rule's 512 MB total is too little there and more than needed for
    small D.
  - D counts every tensor the kernel touches, outputs included.
- **Allocate as production does:** one torch allocation per tensor and set, of the production
  shape (what `bench.py` does). Do not carve the ring from one big buffer: a tensor whose storage
  is over 2 GiB makes Triton compile global instead of buffer loads, which moved a GEMM-like read
  by -7.9% to +22.3% depending on the tile at the same addresses. At the tuned strides (K 7168,
  1536, 4224, 35840) the placement of separate allocations, reuse of freed blocks and random
  offsets all stay within 0.5%, and fresh rings agree within 0.41%; on one ring of 8 sets,
  differences between configurations below 0.33% are ties (`mre/alloc_read.py`,
  `mre/results/mi355x/alloc_read/summary.md`; a read kernel, the GEMM rerun is still to do).
- **More sets than the minimum (recommended, not obligatory):** each separately allocated set runs
  at its own speed, by an amount larger than its own measurement noise, so a ring's average depends
  a little on which sets it got. Worst case measured: the AITER 128x128 GEMM at 8192 x 8192 x 7168,
  each set over 256 MiB, where the rule asks for only 2 sets. Its 32 sets spread by 1.7 to 2.8%; a
  2-set ring is within 0.8% (95th percentile), 8 sets within 0.4%. Elsewhere it is smaller (8 sets:
  0.1 to 0.3% at the tuned strides; 0.2 to 0.5% at the 16 KiB + 128 B stride). So use 8 sets when
  memory allows (`mre/per_set.py`, `mre/results/mi355x/per_set{,_large}/`).
- **Rotate every tensor,** including biases, scales and split-K workspaces. A fixed tensor stays
  hot across dispatches, which a kernel inside a model would not see, and it takes cache space
  that the rule above would then have to subtract from L. A small tensor costs little to copy N
  times.
  - **Outputs too.** A write that misses the MALL has to allocate the line, and evict a victim
    first (written back if dirty). Warm, a fixed C overwrites its own lines in place. v9 at
    4096x4096x1024, in kernel cycles (`warm_c.py`, W8, MALL state kept), against a warm C:
    - C rotated over 16 copies: +4.8%;
    - C rotated with the MALL full of clean lines: +3.6%;
    - C rotated with the MALL full of other dirty lines: +7.8%;
    - everything rotated: +2.7%.

    So allocating C costs about 3.6% at this small K even when the victims are clean, and dirty
    victims add 1 to 4%. The L2's traffic to memory is identical in every state: the cost is behind
    the L2. It shrinks as K grows, because C becomes a smaller share of the traffic.
  - **A fixed warm C is also allocation-dependent.** Each C allocation is consistently fast or slow
    by about 1%, and a new process reshuffles which. The slow ones take the same cycles at a clock
    about 25 MHz lower (r = -0.99 between time and clock over 16 allocations), with less PPT
    residency and 100% busy. It survives an L2 flush between launches and serialized launches,
    halves with streaming (`.cs`) C stores, and fades at K 2048 and 4096. The limiter behind the
    lower clock is not identified: the firmware's limiter-residency fields read 0. Rotation removes
    it, as do all the rotating benchmarks above (`mre/results/mi355x/warm_c/summary.md`).
- **Warm-up:** at least one full period before timing, or a single 256 MiB read after
  initializing or after anything that wrote. Use a read, not a write: a write leaves dirty lines
  that the timed kernel then writes back (about half of what was written, for as long as the GPU
  idles). Discard the first replay anyway: a 1 to 9% first-dispatch cost remains after any flush.
- **Check:** HBM bytes per dispatch / D at its plateau: about 1 for most kernels. A large-tile
  GEMM whose own re-reads do not fit can be above 1, for example 1.2 to 2.3 D for an 8192 x 8192
  GEMM at large K; `.cg` loads stay a little below 1 (what L2 keeps).
- **Do not lock the clock** (section "On MI350X, timed cleanly"): let the GPU run as it would in
  use, and compare times.

## Still to establish

- Why the rotation sweep showed the hot square GEMM 1 to 2% slower at K = 4096 to 8192, when the
  clean 5-minute runs show it 5% faster (the sweep's short windows on a busy node, or the
  hint-patched kernel copy it used, are the candidates).
- Why about half of written bytes go to HBM promptly and the other half stay dirty until
  evicted (the Infinity Cache's write policy).
- A direct check of the `.cg` residue mechanism: the MI355X `.cg` ring with one default-hint
  read of another buffer after initialization, which should take it to 1.00.
- Which property of the row stride pushes the small tiles over the TCP's limit (ATT trace).
- What makes the hit curve a sawtooth at large D (the 32 MiB pass hypothesis).
- Why the slowest compute die's clock settles 1.4% differently from one process to the next. It is
  fixed for the life of a process and the same for 3 and 4 sets.

## Reproducing

From `mre/`:

```bash
python rot_jobs.py --gpus 0,1,2,3,4,5,6,7     # every job, queued over 8 GPUs (~35 min)
python rot_read.py --kind read --d-mib 100     # one ring sweep (also --kind copy|write)
python rot_gemm.py --kernel skinny --k 1024 --hints none/none,.cg/.cs
python rot_init.py --configs read100           # initialization residue
python rot_init.py --configs drain16 --inits h2d --orders normal --flushes none,read512,write512,write512_read512
python rot_init.py --configs read100,read32 --inits h2d --orders normal --flushes none,alu10ms
python rot_cg_check.py                         # .cg: bandwidth sweep, HBM energy, L2 latency (~15 min)
python tiles_pad.py                            # four tiles x 1-6 sets x padded or not (~15 min)
python pad_lock.py --label free                # four tiles, padded or not, graph timing (~10 min)
python pad_lock.py --label sweep --tiles 128x128 --pads 0,32,64,128,256,512 --repeats 3
python pad_channels.py                         # per-channel L2 traffic under --pmc (~2 min)
python pad_lock.py --out results/mi350x/pad_fine --tiles 128x128 --pads 0,64,128,...,2048   # 128 B steps
python pad_counters.py --out results/mi350x/pad_counters_fine_a --tiles 128x128 --pads 0,128,...
python strided_read.py --l2 --out results/mi350x/strided_read   # L2-resident walk, 33 strides (~1 min)
python set_stride.py --out results/mi350x/set_stride --layouts separate,offsets   # time per set, 8-set ring
python set_stride.py --out results/mi350x/set_stride_wshift --layouts wshift --pads 0,128,512
python alloc_read.py --out results/mi355x/alloc_read   # allocation rules, controlled placements (~5 min)
python onebuf.py --out results/mi355x/onebuf           # 8 sets carved from one buffer, per-set times (~2 min)
python warm_c.py --out results/mi355x/warm_c           # warm C by allocation, MALL victims (~10 min; --pmc, --limits)
python cg_probe.py                             # .cg hit-evict (~2 min)
python write_dirty.py                          # dirty fraction after a write loop (~3 min)
python rot_init.py --out results/mi350x/flush_size_dirty --configs drain16 --inits h2d --orders normal --flushes write512,w512r128,w512r192,w512r256,w512r320,w512r384,w512r512,write512_read512 --modes trace --trials 3
python long_run.py --out results/long_run_repeats --repeats 5   # 5 methods x 5 rounds x 5 min (~2.5 h)
python long_run.py --out results/rot_ab --methods rot_ab --repeats 6   # same memory, 3 vs 4 sets (~1 h)
python rot_plot.py ring|gemm|pmc|init results/rotating/<dir>
```
