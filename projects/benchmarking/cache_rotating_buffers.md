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

A run counts as **cold** when the firmware's HBM traffic per dispatch, divided by D, is about 1
(0 means everything came from cache). "Cold from" is the smallest r or N from which every larger
point has HBM/D >= 0.95. Compare points within a curve: each job ran on one GPU, and GPUs differ.

## The read kernel needs exactly the any-order rule

![HBM traffic per dispatch, read kernel](mre/results/rotating/read/read_hbm_over_d.png)

| D (MiB) | 32 | 64 | 100 | 128 | 192 | 256 | 320 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| any-order rule, r = 1 + L/D | 9 | 5 | 3.56 | 3 | 2.33 | 2 | 1.8 | 1.5 | 1.25 |
| 2L rule, r = 2L/D | 16 | 8 | 5.12 | 4 | 2.67 | 2 | 1.6 | 1 | 0.5 |
| cold from r, alternating order | 10 | 5 | 3.5 | 3 | 2.25 | 2 | 1.75 | 1.75 | 1.5 |
| cold from r, forward order | 9 | 5 | 3.5 | 2.75 | 2 | 1.5 | 1.5 | 1 | 1 |

- **In the worst order, ceil(L/D) + 1 sets are needed, and they are enough.** The extra sets of
  the 2L rule change nothing.
- **In a repeated order, a footprint just above L is enough.** For D > L one set is already cold.
- **The step is sharp.** The Infinity Cache behaves like LRU: once the footprint is large
  enough, nothing is left to hit.
- **It matters.** A hot run is 9 to 12% faster (D = 64 to 256 MiB) and draws about 300 W less.

## The GEMMs need no more than the read

![skinny GEMM](mre/results/rotating/skinny/skinny_m64_n65536.png)
![square GEMM](mre/results/rotating/square/square_m4096_n4096.png)

| GEMM | K | D (MiB) | cold from N | any-order N | 2L N | time with 1 set / cold |
|---|---|---|---|---|---|---|
| skinny | 256 | 40 | 8 | 8 | 13 | 0.67 |
| skinny | 1024 | 136 | 3 | 3 | 4 | 0.77 |
| skinny | 2048 | 264 | 2 | 2 | 2 | 0.66 |
| skinny | 3072 to 8192 | 392 to 1033 | 1 | 2 | 1 to 2 | 1.00 |
| square | 1024 | 48 | 8 | 7 | 11 | 0.96 |
| square | 4096 | 96 | 4 | 4 | 6 | 1.01 |
| square | 8192 | 160 | 2 | 3 | 4 | 1.02 |
| square | 16384 to 32768 | 288 to 544 | 1 | 2 | 1 to 2 | 0.98 to 1.00 |

- **Both GEMMs go cold at or below the any-order rule.** Other shapes behave the same: M = 16 to
  256 and N = 32K to 128K for skinny, and M = N = 2048 to 8192 for square
  (`mre/results/rotating/skinny_mn`, `square_mn`). The one exception is the square GEMM at
  K = 1024, which needs 8 sets against the rule's 7.
- **The memory-bound skinny GEMM is 23 to 34% faster hot.** That is the error from timing it
  without rotation.
- **The power-bound square GEMM barely moves**: within 4% either way.

## Other observations

- **Cache hints:**
  - `.cv` loads and `.wt` stores behave like the defaults.
  - `.cg` loads are mostly not kept in the Infinity Cache: the read gets 70 to 99% of D from
    HBM even with one set.
  - In the square GEMM, `.cg` loads also send the kernel's own re-reads of A and B to HBM (2.6 to
    3.3 D), with no change in time.
- **Writes reach HBM even when the data fits.** With one set, a write-only kernel sends 56% of
  its bytes to HBM, and with `.cs` stores it sends 100%. Rotation only removes read traffic.
- **Initializing the sets on the GPU leaves them in the cache for one period.** Depending on the
  initialization order, the first visit to each set is up to 1.7x slower or up to 20% faster than
  steady state. Data copied from the host shows only a slow first dispatch, up to 1.6x. Either
  warming up for one full period or reading a separate 512 MiB buffer before timing removes it.

## The rule

- **Size:** N = ceil(L/D) + 1 sets, with D counting every rotated tensor, outputs included. Once
  D >= L that is 2 sets. A tensor that is not rotated (a bias, a workspace) takes cache space, so
  subtract it from L.
- **Warm-up:** at least one full period before timing, or a 512 MiB read after initializing.
- **Check:** HBM bytes per dispatch / D should be about 1. A large-tile GEMM whose own re-reads
  do not fit can be above 1, for example 1.2 to 2.3 D for an 8192 x 8192 GEMM at large K.

## Still to establish

- Why the square GEMM at K = 1024 needs one set more than the rule (8 against 7). The D = 32 MiB
  read needing r = 10 rather than 9 may be the same effect. L2 (4 MiB per XCD, 32 MiB in total)
  could add that much capacity.
- Why the hot square GEMM is 1 to 2% slower than cold at K = 4096 to 8192, at a higher clock.
- Why 50 to 70% of written bytes reach HBM in a hot run.

## Reproducing

From `mre/`:

```bash
python rot_jobs.py --gpus 0,1,2,3,4,5,6,7     # every job, queued over 8 GPUs (~35 min)
python rot_read.py --kind read --d-mib 100     # one ring sweep (also --kind copy|write)
python rot_gemm.py --kernel skinny --k 1024 --hints none/none,.cg/.cs
python rot_init.py --configs read100           # initialization residue
python rot_plot.py ring|gemm|pmc|init results/rotating/<dir>
```
