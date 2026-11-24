# How big the rotating buffer has to be

A kernel timed in a loop on the same inputs finds them in the cache from the second iteration
on. A rotating buffer avoids this. It keeps N copies (sets) of every tensor the kernel touches
and uses them in turn, so that each dispatch finds its data gone from the cache. This document
measures how many sets are needed on MI355X. The timing method is the one from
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

- **Cache hints:**
  - `.cv` loads and `.wt` stores behave like the defaults.
  - `.cg` loads are mostly not kept in the Infinity Cache: the read gets 72 to 99% of D from
    HBM even with one set. They never reach 1.00: about 21 MiB of the data stays cached whatever
    the footprint (22% of D at r = 1, 7% at r = 3, 2.8% at r = 8, D = 100 MiB). This is not the
    counter: it holds at every bandwidth from 5.7 to 7.9 TB/s (1 to 8 programs per CU), HBM
    energy per kernel byte is 2% lower to match, and L2 is not the source (every byte leaves
    L2; `rot_cg_check.py`). So rotation cannot make a `.cg` read fully cold.
  - In the square GEMM, `.cg` loads also send the kernel's own re-reads of A and B to HBM (2.6 to
    3.3 D), with no change in time.
- **Writes reach HBM even when the data fits.** With one set, a write-only kernel sends 56% of
  its bytes to HBM, and with `.cs` stores it sends 100%. Rotation only removes read traffic.
- **Dirty lines are written back by whatever runs next.** After a kernel writes 512 MiB, a
  16 MiB read rotating over 17 sets is 1.45 to 1.86x slower, with 2.2 to 2.5x the L2-to-memory
  latency, on exactly its first 16 dispatches (256 MiB / 16 MiB); the 17th is normal. A read of
  512 MiB in between removes it entirely (`rot_init.py --configs drain16`).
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

## The rule

- **Size:** at least N = ceil(L/D) + 1 sets, with D counting every rotated tensor, outputs
  included; add one set (ceil(L/D) + 2) to be safe. The extra set covered every case here that
  needed more than the rule (32 and 64 MiB reads, skinny K = 512, square K = 1024, square 2048 at
  K = 15360, the 256 x 128 tile). Once D >= L that is 2 or 3 sets. A tensor that is not rotated
  (a bias, a workspace) takes cache space, so subtract it from L.
- **Warm-up:** at least one full period (and at least 256 MiB of traffic) before timing, or a
  512 MiB read after initializing. Use a read, not a write: a write leaves dirty lines that the
  timed kernel then writes back.
- **Check:** HBM bytes per dispatch / D at its plateau: about 1 for most kernels. A large-tile
  GEMM whose own re-reads do not fit can be above 1, for example 1.2 to 2.3 D for an 8192 x 8192
  GEMM at large K; `.cg` loads stay a little below 1.

## Still to establish

- Why the rotation sweep showed the hot square GEMM 1 to 2% slower at K = 4096 to 8192, when the
  clean 5-minute runs show it 5% faster (the sweep's short windows on a busy node, or the
  hint-patched kernel copy it used, are the candidates).
- Why 50 to 70% of written bytes reach HBM in a hot run.
- Where the 21 MiB of `.cg` data is kept, and why it is not more.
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
python long_run.py --out results/long_run_repeats --repeats 5   # 5 methods x 5 rounds x 5 min (~2.5 h)
python long_run.py --out results/rot_ab --methods rot_ab --repeats 6   # same memory, 3 vs 4 sets (~1 h)
python rot_plot.py ring|gemm|pmc|init results/rotating/<dir>
```
