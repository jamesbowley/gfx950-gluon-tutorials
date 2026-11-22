# Measuring kernel time

Every performance claim starts from a kernel time: a speedup, a fraction of the roofline, a
comparison between two kernels. So the first question is how to measure it. The naive approach
is to put a pair of events around each launch and time every invocation. An obvious
alternative is to put one pair of events around many launches and divide by the count. And
`rocprofv3 --kernel-trace` reports each kernel's start and end as recorded on the GPU, with no
change to the code. Do these agree?

## The experiment

One kernel, launched 1000 times in a plain loop, timed four ways:

| Method | What is timed |
|---|---|
| events around each kernel | `start.record(); kernel(); stop.record()` every iteration |
| events around each kernel, under rocprofv3 | the same, run under `rocprofv3 --kernel-trace`, which also gives each kernel's trace duration |
| rocprofv3 kernel trace, no events | the loop with no events, under `rocprofv3 --kernel-trace` |
| one event pair around the whole loop | one `start`/`stop` pair around all 1000 launches, divided by 1000 |

The kernel is a streaming read of a 1 GiB buffer (Triton, non-temporal 16-byte loads), which
reaches about 7.1 TB/s, 89% of the MI355X's 8 TB/s HBM peak. Bandwidth (bytes / measured time) is
shown instead of time so that it can be compared with the roof directly. The kernel was chosen to
keep two other effects out of the picture, and checked in separate runs:

- Cold cache without rotating buffers: at 4x the 256 MB Infinity Cache, reading the buffer in
  order evicts every line before it is reused. The L2 hit rate is 0.08%, the L2 requests exactly
  the kernel's 1 GiB from memory per dispatch, and the firmware's HBM bandwidth equals bytes /
  time.
- Not power-bound: 1,152 W against the 1,400 W limit, the power limiter never active, the GFX
  clock steady at 2.36 GHz.

Each method runs in its own process, 3 processes per method in shuffled order, each starting
after 2 s of idle.

![The same kernel timed four ways](mre/results/opening/n1000/opening.png)

| Method | Mean per kernel | Bandwidth | Whole run (host) | Whole run as bandwidth |
|---|---|---|---|---|
| events around each kernel | 152.8 us (std 6.9) | 7.03 TB/s | 158.5 ms | 6.77 TB/s |
| events around each kernel, under rocprofv3 | 155.0 us (std 7.4) | 6.93 TB/s | 160.7 ms | 6.68 TB/s |
| rocprofv3 kernel trace, with events | 150.0 us (std 2.7) | 7.16 TB/s | 160.7 ms | 6.68 TB/s |
| rocprofv3 kernel trace, no events | 150.8 us (std 2.4) | 7.12 TB/s | 151.2 ms | 7.10 TB/s |
| one event pair around the whole loop | 150.9 us | 7.11 TB/s | 151.2 ms | 7.10 TB/s |

## What the figure shows

- **Five numbers for one kernel**, 6.93 to 7.16 TB/s (3.3%), while repeats of each method agree
  within 0.5%.
- **The event timing has a small overhead**: 152.8 us per kernel against the 150.0 us the trace
  records for the same loop with events (1.8%), and almost three times the noise (std 6.9 against
  2.7 us).
- **Events insert gaps between kernels**: each event is a packet the GPU processes between the
  kernels with no shader running. The run takes 158.5 ms instead of 151.2 ms, 7.4 us more per
  iteration (5%), an overhead no per-kernel number shows (diamonds). The gaps also change the
  workload: idle time moves the clock of a power-bound kernel, and each event flushes the caches
  the next kernel would see. This read kernel is affected by neither.
- **The rocprofv3 timing gets faster with events** (150.0 against 150.8 us): without events the
  trace records each kernel's start at the moment the previous kernel ends, so the work between
  kernels is counted in the kernel; with events that work falls into the event gap.
- **The event timing gets slower under rocprofv3** (155.0 against 152.8 us), and so does the run
  (160.7 against 158.5 ms). Likely the same work moving into the event interval, but this is not
  yet understood (open questions).
- **rocprofv3 without events shows no overhead**: its mean equals the one-event-pair number
  (150.8 against 150.9 us). Its timestamps come from the GPU, the host stays ahead of 150 us
  kernels, and because each start is the previous end its durations add up to the loop time.

![Events insert a gap between kernels](mre/results/opening/n1000/opening_gaps.png)

The trace shows a 10.0 us gap between kernels when events are recorded and none without. Kernel
plus gap matches the loop time in both runs (150.0 + 10.0 = 160.0 us against 160.7 us measured;
150.8 + 0 against 151.2 us). Events add 9.5 us per iteration under the trace; the gap is 0.5 us
larger because part of the kernel's duration moved into it.

## Open questions

- Why does rocprofv3 add overhead when combined with events (event timing +2.2 us, run +2.2 ms)
  when it shows none on its own?
- Why does the trace record a kernel's start just before its first wave when an event packet
  precedes it, but at the previous kernel's end when another kernel does?

## Seeing the gaps in a trace

Every rocprofv3 run of the experiment writes a `.pftrace` next to the CSV the numbers come from
(`mre/results/opening/n1000/traces/`). `mre/pftrace_gaps.py` appends a "GPU: idle between
kernels" track to each one, with one slice per gap ("gap 10.0 us") under rocprofv3's own kernel
track (`*_results_gaps.pftrace`, opens in ui.perfetto.dev):

- `events_trace_r0_results_gaps.pftrace`: events around each kernel, 999 gaps, mean 10.1 us
- `trace_r0_results_gaps.pftrace`: no events, no gaps

These are kernel traces only, as used for the measurements. For the host side (HIP launch and
event calls), `mre/results/opening/n1000/systrace/` has 200-iteration `--sys-trace` captures of
the same loop with the gap track added (`read1g_per_kernel_results_gaps.pftrace`,
`read1g_none_results_gaps.pftrace`); host API tracing adds its own overhead, so their timings
are not used for the numbers above.

## A short kernel: the same read at 1 MiB

The same experiment with a 1 MiB read, launched three ways: a plain loop, the loop queued behind
a blocking kernel, and the loop captured once as a graph and replayed. Events recorded inside a
captured graph cannot be timed on HIP, so the graph figure has only the trace and one event pair.

![1 MiB, plain loop](mre/results/opening/1mib_n1000/opening.png)

![1 MiB, queued behind a blocking kernel](mre/results/opening/1mib_n1000_blocked/opening.png)

![1 MiB, replayed as one graph](mre/results/opening/1mib_n1000_graph/opening.png)

## The floor of each method: reads from 64 KiB to 64 MiB

The same read over sizes from 64 KiB to 64 MiB, with the grid sized to the data so that a smaller
read is a shorter kernel, in each launch mode. The dotted line is the real back-to-back time per
kernel (one event pair around a blocked loop, divided by N).

![Each method over read size](mre/results/opening/sweep_n1000/sweep.png)

Below about 8 MiB the kernel itself does not get shorter: back to back it costs 1.8 to 2.0 us
whatever it reads. Every method has a floor above that. Back to back, rocprofv3 reads about 4.4 us
for anything up to 32 MiB (a 3.3 us kernel) and only matches the real time at 64 MiB (8 us).
Events read about 6.4 us behind a blocking kernel up to 32 MiB and still add 2.3 us at 64 MiB; in
a plain loop they read the host's launch rate, about 13.6 us, at every size. On isolated kernels
(plain loop) rocprofv3's floor is lower, about 1.6 to 2 us, but from 16 MiB it reads above the
back-to-back time: a kernel that starts after idle runs slower. Both clocks tick every 40 ns, so
the floors come from the methods, not the timestamp resolution.

## An empty kernel

One workgroup that does nothing: what each method reports for no work.

![Empty kernel, plain loop](mre/results/opening/empty_n1000/opening.png)

![Empty kernel, queued behind a blocking kernel](mre/results/opening/empty_n1000_blocked/opening.png)

![Empty kernel, replayed as one graph](mre/results/opening/empty_n1000_graph/opening.png)

Back to back, a kernel that does nothing still takes 1.70 us (1.73 us in a graph): the cost of a
dispatch, and the shortest time any kernel in a stream can take. rocprofv3 reads 1.9 us for an
isolated empty kernel and 4.1 us back to back. Events read 6.1 us behind a blocking kernel (the
event packets) and 10.8 us in a plain loop (the host). These are the floors of the read sweep.

## Two GEMMs: M=64 and M=256

AITER's gfx950 a16w16 GEMM with N=65536 and K=1024, with 64x256 tiles for M=64 and 256x256 tiles
for M=256: 256 workgroups, one per CU. They take about 21 and 34 us. The weights are reused every
iteration and fit in the Infinity Cache, so these are warm-cache times.

![GEMM M=64, plain loop](mre/results/opening/gemm64_k1024_n1000/opening.png)

![GEMM M=64, queued behind a blocking kernel](mre/results/opening/gemm64_k1024_n1000_blocked/opening.png)

![GEMM M=64, replayed as one graph](mre/results/opening/gemm64_k1024_n1000_graph/opening.png)

![GEMM M=256, plain loop](mre/results/opening/gemm256_k1024_n1000/opening.png)

![GEMM M=256, queued behind a blocking kernel](mre/results/opening/gemm256_k1024_n1000_blocked/opening.png)

![GEMM M=256, replayed as one graph](mre/results/opening/gemm256_k1024_n1000_graph/opening.png)

At 21 us the host stays ahead of the GPU, so the launch mode no longer matters: one event pair
around the run reads 21.3 to 21.8 us for M=64 and 34.1 us for M=256 in all three modes, and
rocprofv3 without events agrees (21.4 and 34.0 us). Events around each kernel add 1.5 to 2.6 us
(12% for M=64, 4% for M=256), and rocprofv3 with events reads about 1 us low because the dispatch
setup falls outside its interval, as on the 1 GiB read. The M=256 GEMM's own time moves between
about 31 and 38 us during a run in every mode; that is the kernel, not the timing method.

## Reproducing

```bash
cd mre
python opening.py --n 1000                    # the four methods, figures, traces with gap tracks (~1 min)
python open_checks.py                         # separate runs: power, clock, HBM and L2 counters
python pftrace_gaps.py results/opening/n1000/traces/events_trace_r0   # gap track (done by opening.py)
python opening.py --n 1000 --mib 1 [--launch blocked|graph]           # the 1 MiB read
python size_sweep.py --n 1000                                         # the read sweep, all modes (~25 min)
python opening.py --n 1000 --kernel empty|gemm64|gemm256 [--k 1024] [--launch blocked|graph]
python opening.py ... --systrace 200          # --sys-trace captures for Perfetto, in <run>/systrace/
```

Run on an idle GPU: a job from another user on the same GPU made the first read sweep unusable
(`results/opening/shared_gpu_f5/`).

MI355X (gfx950), 1,400 W, ROCm 7.14, torch 2.13, Triton 3.9.0, rocprofv3 1.3.2.

# How big the rotating buffer has to be

A rotating buffer is N copies (sets) of every tensor a kernel touches, used in turn so that a
dispatch never finds its data in a cache. Let D be the bytes of one set (inputs and outputs) and
L = 256 MiB, the Infinity Cache (MALL), the last cache level of MI355X. The published rule is a
total footprint of at least 2x the last-level cache (CUTLASS; AMD's `hipblaslt-bench --rotating
512` and `tune_gemm --rotating_tensor 512` use the same 512 MB). Two bounds follow from how the
data is reused:

- **Any access order:** a line touched last in one visit to its set can be the first one touched
  in the next, so only the other N-1 sets pass through the cache in between. It is evicted
  whatever the order when (N-1) D >= L, so **N = ceil(L/D) + 1**.
- **An order that repeats exactly:** every line's reuse distance is the whole footprint, and
  N D > L, i.e. N = floor(L/D) + 1, is enough (1 set once D > L).

The two give the same N when D divides L. The 2x rule asks for more whenever D < L.

## The experiment

Three kernels are used. The first is a streaming read over a ring buffer of S = r D bytes:
dispatch i starts at (i D) mod S and wraps, so r can be fractional. It runs in two orders: the
same order every dispatch, and reversed on alternate laps of the ring, which forces the worst
case. The other two are the GEMMs from above, AITER's skinny (M=64, N=65536) and the tutorial's
v9 square (4096x4096), with N whole sets of (A, B, C). Each kernel runs with every distinct
gfx950 cache hint. Loads: none (= `.ca`), `.cg` (= `.cs`, `sc0 nt`) and `.cv` (`sc0 sc1`).
Stores: none (= `.wb` = `.cg`), `.cs` (`sc0 nt`) and `.wt` (`sc0 sc1`). The bits were checked in
the ISA (`mre/results/rotating/isa.json`).

Each point is a graph of at least 128 dispatches covering whole periods. It is warmed up for
0.5 s (1 s for the square GEMM), then timed with one event pair around 1 s (2 s) of back-to-back
replays, under `rocprofv3 --kernel-trace`. The trace records the first replays of that window, so
each position in the period has its own duration. The trace median and the event time agree
within 0.5%. Whether a run was cold is judged from the firmware's DRAM traffic over the same
window, as HBM bytes per dispatch / D: 1 is cold, 0 means everything came from cache. This
counts writes as well as reads: a `.cs` store kernel reads exactly 1.00 D. "Cold from" below is
the smallest r or N from which every larger point has HBM/D >= 0.95. There are 3 repeats for the
read and the GEMMs' K sweep, and 2 for the rest. Each job ran on one GPU (8 GPUs, one node), so
compare points within a curve.

## The read kernel: the any-order rule, and nothing beyond it

![HBM traffic per dispatch, read kernel](mre/results/rotating/read/read_hbm_over_d.png)

The rows are forward order against footprint/L, forward order against (footprint - D)/L,
alternating order against footprint/L, and alternating order against (footprint - D)/L.

| D (MiB) | 32 | 64 | 100 | 128 | 192 | 256 | 320 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| any-order rule, r = 1 + L/D | 9 | 5 | 3.56 | 3 | 2.33 | 2 | 1.8 | 1.5 | 1.25 |
| 2L rule, r = 2L/D | 16 | 8 | 5.12 | 4 | 2.67 | 2 | 1.6 | 1 | 0.5 |
| cold from r, alternating order | 10 | 5 | 3.5 | 3 | 2.25 | 2 | 1.75 | 1.75 | 1.5 |
| cold from r, forward order | 9 | 5 | 3.5 | 2.75 | 2 | 1.5 | 1.5 | 1 | 1 |
| HBM/D at r = 1, alternating | 0.002 | 0.001 | 0.001 | 0 | 0 | 0 | 0.37 | 0.55 | 0.81 |

Default hint; r was swept in steps of 0.25 (0.5 above 4).

- **Worst-case order:** the curves collapse on (footprint - D)/L and step at 1. ceil(L/D) + 1 sets
  is what is needed, and it is enough. The 2x rule's extra sets change nothing.
- **Repeated order:** cold at a footprint just above L (between 1.0 and 1.25 L). For D > L one set
  is cold, as in the 1 GiB read above.
- **D > L in the worst order:** one set leaves about L/D of the data in the cache (HBM/D 0.55 at
  512 MiB, 0.81 at 1 GiB). It goes cold at r = 1.5 to 1.75: 2 whole sets.
- **The step is sharp.** With random replacement a footprint of 2L would still hit about 20% of the
  time (the dotted curve). The Infinity Cache thrashes like LRU, so the extra margin of the 2x rule
  buys nothing.
- **A hot run is 9 to 12% faster** (D = 64 to 256 MiB) and draws about 300 W less (about 750 W
  against about 1,070 W).

## The GEMMs: between the two bounds

![skinny GEMM](mre/results/rotating/skinny/skinny_m64_n65536.png)
![square GEMM](mre/results/rotating/square/square_m4096_n4096.png)

| GEMM | K | D (MiB) | cold from N | repeated-order N | any-order N | 2L N | 1 set: HBM/D | 1 set: time / cold |
|---|---|---|---|---|---|---|---|---|
| skinny | 256 | 40 | 8 | 7 | 8 | 13 | 0.12 | 0.67 |
| skinny | 512 | 72 | 5 | 4 | 5 | 8 | 0.07 | 0.74 |
| skinny | 1024 | 136 | 3 | 2 | 3 | 4 | 0.04 | 0.77 |
| skinny | 1536 | 200 | 2 | 2 | 3 | 3 | 0.03 | 0.71 |
| skinny | 2048 | 264 | 2 | 1 | 2 | 2 | 0.18 | 0.66 |
| skinny | 3072 to 8192 | 392 to 1033 | 1 | 1 | 2 | 1 to 2 | 1.00 | 1.00 |
| square | 1024 | 48 | 8 | 6 | 7 | 11 | 0.42 | 0.96 |
| square | 4096 | 96 | 4 | 3 | 4 | 6 | 0.28 | 1.01 |
| square | 8192 | 160 | 2 | 2 | 3 | 4 | 0.18 | 1.02 |
| square | 12288 | 224 | 2 | 2 | 3 | 3 | 0.13 | 1.00 |
| square | 16384 to 32768 | 288 to 544 | 1 | 1 | 2 | 1 to 2 | 0.96 to 1.00 | 0.98 to 1.00 |

- **Neither GEMM needs more than the any-order rule,** and most shapes need a little less. Their
  own order is close to repeating. Once D > L, one set is already cold for both. The any-order
  rule is the safe choice that does not depend on the kernel.
- **The same holds for every M and N tried** (`mre/results/rotating/skinny_mn`, `square_mn`). For
  skinny, M = 16, 64 and 256 and N = 32K, 64K and 128K, at D of about 0.5, 1 and 2 L. For square,
  M = N = 2048, 4096 and 8192. Cold always came at or below ceil(L/D) + 1 sets.
- **The memory-bound skinny GEMM is 23 to 34% faster when hot.** That is the error of timing it
  without rotation.
- **The power-bound square GEMM barely moves.** It is 4% faster hot at K = 1024 and 1 to 2% slower
  at K = 4096 to 8192, although it draws less power and clocks higher there (1,762 against
  1,713 MHz at K = 4096). Why the hot run is slower is not understood.
- **"Cold" is not "HBM = D" for large tiles.** The square GEMM at M = N = 8192 reads 1.2 D from HBM
  at K = 12288 and 2.3 D at K = 20480, because its own re-reads of A and B no longer fit. At
  4096x4096, K = 8192, L2 sends 2.4 D to the fabric and the Infinity Cache serves 1.4 D of it,
  even in a cold run.

## Cache hints

- **`.cv` loads and `.wt` stores behave like the defaults** in every kernel.
- **`.cg`/`.cs` loads are hardly kept in the Infinity Cache.** The read kernel gets 72 to 99% of D
  from HBM even at r = 1, so rotation barely matters with them. The opening kernel uses `.cg`, which
  is one more reason it reads cold without rotation.
- **`.cg` loads in the square GEMM send its own re-reads to HBM:** HBM traffic is 2.6 to 3.3 D at
  every N, against 1.0 D with the default hint. The time is the same within 1%, because the
  kernel is compute-bound.
- **Writes reach HBM even when the data fits.** A write-only kernel with the default hint sends
  56% of its bytes to HBM at r = 1, and a copy sends 67% of its stores. With `.cs` stores it is
  100% at any r. Rotation only removes the read side of the traffic. With `.cs` stores the
  write side is cold anyway.
- **The cold point of the copy kernel is the read kernel's** (r = 3.5 at D = 100 MiB, with D
  counting both the read and the written bytes).

## Does initializing the sets leave them in the cache?

Yes, for the first period after initialization. One process per trial
(`mre/rot_init.py`, 3 trials) runs these steps in order:

1. Read a separate 1 GiB buffer for 0.3 s.
2. Initialize every set's inputs, either on the GPU (`normal_`) or from pinned host memory, in
   set order or reversed (set 0 last).
3. Optionally read a separate 512 MiB buffer.
4. With no synchronize since step 2, replay three periods under the trace, then the same
   periods again after a 0.5 s warm-up.

Per-dispatch rocprofv3 `--pmc` in separate runs gives the latency of L2's reads from the fabric,
`TCC_EA0_RDREQ_LEVEL / TCC_EA0_RDREQ`. It is about 1,850 cycles when the Infinity Cache serves and
about 2,300 from HBM.

![first visit after initialization against steady state](mre/results/rotating/init/init.png)

- **Initialized on the GPU, in set order:** the first visits are slower, not faster. They take 1.3
  to 1.7x their steady time and have higher latency, because the dirty lines of the last sets
  written are written back while the first sets are read. The last sets themselves are warm.
- **Initialized on the GPU, set 0 last:** set 0 and the next ones read 4 to 20% faster, with lower
  latency (0.56 to 0.86x), and the sets after them are slower.
- **Copied from the host:** no residue in the latency. Only the very first dispatch is slower, by
  up to 1.6x for the 32 MiB read.
- **A 512 MiB read flush before timing** removes all of it.
- **The power-bound square GEMM shows the residue** in latency (0.64x) but not in time: every
  variant, flushed or not, reads 2 to 6% above steady state in its first period.

A harness that warms up for at least one period, as these sweeps do, is not affected. A harness
that times the first dispatches after allocating its sets measures this residue, in either
direction.

## The rule

- **Size:** N = ceil(L/D) + 1 sets, with D counting every rotated tensor, outputs included. That is
  2 sets once D >= L, and L + D bytes or more of footprint below that. It holds for any access
  order, and none of the kernels needed more. A non-rotated tensor (a bias, a workspace) takes cache
  capacity: subtract it from L.
- **Warm-up:** at least one full period before timing, or a 512 MiB read after initializing the
  sets.
- **Check:** HBM bytes per dispatch from the firmware log, divided by D, should be about 1. For a
  kernel whose re-reads do not fit, it should be what the largest rotation gives.
- **Hints:** non-temporal loads (`.cg`/`.cs`) make a kernel read mostly from HBM with or without
  rotation. In a kernel with re-reads (a GEMM) they send the re-reads to HBM as well.

Open: why the hot square GEMM is slower; why at D = 32 MiB the worst order needs r = 10 rather
than 9 (L2, 4 MiB per XCD, can add 32 MiB of capacity there); and whether the 50 to 70% of written
bytes that reach HBM in a hot run come from the Infinity Cache's write policy.

### Reproducing

```bash
cd mre
python rot_jobs.py --gpus 0,1,2,3,4,5,6,7          # every job below, queued over 8 GPUs (~35 min)
python rot_read.py --kind read --d-mib 100          # one ring sweep (also --kind copy|write)
python rot_gemm.py --kernel skinny --k 1024 --hints none/none,.cg/.cs
python rot_init.py --configs read100                # initialization residue
python rot_pmc.py                                   # L2 counters for representative points
python rot_isa.py                                   # the hint bits in the ISA
python rot_plot.py ring|gemm|pmc|init results/rotating/<dir>
```

`results/rotating/read_replay_events/` is the first read sweep, timed with an event pair around
each replay instead of rocprofv3. It has the same cold points.
