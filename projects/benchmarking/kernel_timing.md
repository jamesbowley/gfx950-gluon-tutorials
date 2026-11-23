# Measuring kernel time

Every performance claim starts from a kernel time, so the first question is how to measure it.
This document compares the common ways of timing a kernel on one MI355X, finds where each one
goes wrong, and ends with the method we use from here on. It deals only with *how* to time.
Cache state is in [cache_rotating_buffers.md](cache_rotating_buffers.md). Power and warm-up
come later.

## The kernel: a 1 GiB streaming read

We start with a kernel whose correct time we can check, and that has no power or cache effects
to get in the way:

- **It is not power-bound.** It draws 1,152 W against the 1,400 W limit, the power limiter is
  never active, and the clock stays at 2.36 GHz.
- **It always reads from HBM.** 1 GiB is 4x the 256 MiB Infinity Cache, and the loads are
  non-temporal (`.cg`). The L2 hit rate is 0.08%, L2 fetches exactly the kernel's 1 GiB from
  memory per dispatch, and the firmware's HBM bandwidth equals bytes / time.
- **We know what it should reach.** It runs at 7.1 TB/s, 89% of the 8 TB/s HBM peak, which is
  the best a sweep of its launch shape found (`mre/read_bw_sweep.py`).
- **It is long (150 us)**, so the cost of launching it from the host does not matter here.

The power and cache numbers come from separate runs (`mre/open_checks.py`).

## Five ways to time it

The kernel is launched 1000 times in a plain Python loop and timed five ways. Each method runs
in its own process, 3 processes per method, in shuffled order, each starting after 2 s idle.

| Method | What it records |
|---|---|
| events around each kernel | `start.record(); kernel(); stop.record()` every iteration |
| events around each kernel, under rocprofv3 | the same, under `rocprofv3 --kernel-trace` |
| rocprofv3 trace, with events | the trace's kernel durations from that same run |
| rocprofv3 trace, no events | the loop with no events, under `rocprofv3 --kernel-trace` |
| one event pair | one `start`/`stop` pair around all 1000 launches, divided by 1000 |

![The same 1 GiB read timed five ways](mre/results/opening/n1000/opening.png)

| Method | Per kernel (range over 3 runs) | Loop time (host) / 1000 |
|---|---|---|
| events around each kernel | 152.6 us (152.5 to 152.7) | 158.5 us |
| events around each kernel, under rocprofv3 | 155.0 us (154.6 to 155.6) | 160.7 us |
| rocprofv3 trace, with events | 150.0 us (149.9 to 151.0) | 160.7 us |
| rocprofv3 trace, no events | 150.8 us (150.6 to 150.9) | 151.2 us |
| one event pair | 150.9 us (150.9 to 152.0) | 151.2 us |

The first event pair of every run reads about 350 us, so it is excluded from the per-kernel
numbers. The figure's event mean and spread still include it.

What this shows:

- **Events around each kernel read high**, by 1.7 us (1.1%), or 4.1 us (2.7%) under rocprofv3.
  The other three methods agree within the spread between runs.
- **Events also slow the whole run.** The loop takes 7.4 us more per iteration with events, and
  9.5 us more under rocprofv3. The trace shows why: with events the GPU is idle for 10.0 us
  between kernels, and without them there is no gap (figure below). Timing every kernel changes
  the workload being timed.
- **The trace alone costs nothing here.** The loop runs at the same speed with and without
  rocprofv3 (151.2 us per iteration both ways). With no events, each kernel's recorded start equals the
  previous kernel's end, so the durations add up exactly to the loop time.
- **Noise is the same for every method** once the first iteration is dropped: the per-kernel
  standard deviation is 2.4 to 2.8 us, which is the kernel's own variation.

![Events insert a gap between kernels](mre/results/opening/n1000/opening_gaps.png)

**For a long, memory-bound kernel, then:** one event pair around the loop, or the rocprofv3
trace if we want the per-iteration times, both give the right answer. Events around each kernel
do not.

## Short kernels: the same read at 1 MiB

At 1 MiB the kernel takes about 3 us, and the picture falls apart.

![1 MiB read, plain loop](mre/results/opening/1mib_n1000/opening.png)

The one event pair now reads 9.8 us, three times the kernel. The cause is **launch overhead**.
Launching a kernel from Python through Triton costs the host about 10 us. When the kernel is
shorter than that, the GPU finishes and waits for the next launch, so the loop measures the
host, not the GPU. The trace shows this directly: 3 us kernels separated by 11 us gaps (median).
Events around each kernel are worse again (13.7 us, with a wide and drifting spread), because
each event adds host work to every iteration.

![The GPU is idle between short kernels](mre/results/opening/1mib_n1000/opening_gaps.png)

The fix is to take the host out of the loop with a **graph**. The 1000 launches are captured
once, and one replay call submits them all, so the GPU runs them back to back. Events cannot be
recorded inside a captured graph on HIP, so only the one event pair and the trace remain.

![1 MiB read, replayed as one graph](mre/results/opening/1mib_n1000_graph/opening.png)

The one event pair now reads 2.86 us per kernel, the real back-to-back time. The trace reads
4.40 us, 54% too high.

## The floor of each method

To see where the trace goes wrong, we time an empty kernel (one workgroup, no work) and then
the read at sizes from 64 KiB to 64 MiB, all as graphs.

![Empty kernel, replayed as one graph](mre/results/opening/empty_n1000_graph/opening.png)

Back to back, a kernel that does nothing takes 1.73 us. That is the cost of a dispatch, and the
shortest time any kernel in a stream can take. The trace reads 4.07 us for the same kernel.

```mermaid
xychart-beta
    title "Read kernel replayed as a graph: time per kernel against read size"
    x-axis "read size (MiB)" ["1/16", "1/8", "1/4", "1/2", "1", "2", "4", "8", "16", "32", "64"]
    y-axis "us per kernel" 0 --> 9
    line [1.78, 1.83, 1.85, 1.90, 1.93, 1.94, 1.93, 1.98, 2.23, 3.28, 8.52]
    line [4.32, 4.29, 4.34, 4.34, 4.33, 4.36, 4.43, 4.45, 4.45, 4.38, 8.46]
```

*Lower line: one event pair around the replay / N (the real time). Upper line: rocprofv3 trace,
mean duration. Each point is the mean of 3 processes (`mre/results/opening/sweep_n1000/sweep.csv`,
graph rows).*

- **Below about 8 MiB the kernel does not get shorter.** It costs 1.8 to 2.0 us whatever it
  reads, because the dispatch dominates.
- **The trace never reads below about 4.3 us when kernels run back to back.** It reads 4.4 us at
  32 MiB, where the kernel takes 3.3 us, and only agrees at 64 MiB (8.5 us).
- **This is not a timestamp resolution limit.** The clock ticks every 40 ns, and the same trace
  reads 1.6 to 2.2 us for reads up to 4 MiB when they run one at a time in a plain loop. Under the
  profiler, the replay itself runs slower: its host time is 4.7 us per kernel against 1.9 us
  without the profiler (empty kernel). The profiler adds work to each dispatch, which shows up
  as a floor once kernels are shorter than that work.

## Above the floor: two GEMMs

Two AITER GEMMs at 21 and 34 us (M = 64 and M = 256, N = 65536, K = 1024, warm cache) check
that the methods agree once a kernel is well above the floor.

![GEMM M=64, replayed as one graph](mre/results/opening/gemm64_k1024_n1000_graph/opening.png)

As graphs, the one event pair and the trace agree within 0.2%: 21.39 against 21.35 us, and 34.07
against 34.11 us. In a plain loop the one event pair reads 21.80 and 34.06 us. The host keeps up
with kernels this long, so the launch mode changes the result by 2% at most.

These GEMMs are power-bound, and 1000 iterations last only 21 to 34 ms. The tile runs in
[HANDOVER.md](HANDOVER.md) show the clock still coming down over the first 20 to 50 ms of a
power-bound run. So these numbers compare methods; they are not steady-state GEMM times.

## The method

- **Time kernels as a graph replay with one event pair around it**, divided by the number of
  kernels. It removes the host, adds nothing between kernels, and gives the real back-to-back
  time down to the 1.7 us dispatch cost. For long kernels the graph is not needed, but it costs
  nothing, so we use it everywhere.
- **Use the rocprofv3 trace for per-kernel detail**, for example how the time varies over a run,
  but only for kernels well above about 4.4 us. Below that it reports the profiler's floor.
- **Do not put events around each kernel.** They add a 7 to 10 us gap after every kernel and
  cannot be used inside a graph.

The time this gives is the time per kernel when kernels run back to back. A kernel launched on
its own, after the GPU has been idle, can take longer.

## Still to establish

The experiments for these are in [experiments_todo.md](experiments_todo.md).

- Exactly where the trace becomes accurate, between 3.3 and 8.5 us, and whether it is exact
  above that point or still slightly high.
- Whether the graph gives the same answer for the 1 GiB read as the plain loop (expected; not
  yet run).
- Whether the time per kernel depends on how many kernels are in the graph (for example 10,
  100 and 1000).
- Whether the 10 us launch overhead is specific to the Triton Python launcher.
- When to start timing a power-bound kernel (warm-up). This belongs with the power study.

## Reproducing

Measured on an MI355X (gfx950, 1,400 W) with ROCm 7.14, torch 2.13, Triton 3.9.0 (built from
`~/repos/triton`, commit `bbe38e5742`) and rocprofv3 1.3.2. The GEMMs load AITER's gfx950 kernel
by path from `$AITER_REPO` (default `~/repos/aiter`, commit `2273f00f72`).

All commands run from `mre/` with `HIP_VISIBLE_DEVICES=<gpu>`, on an idle GPU (`amd-smi process`).
HIP numbers devices differently from `rocm-smi`. Each `opening.py` run starts its own processes,
including the ones under rocprofv3, and writes `opening.csv`, figures and traces to
`results/opening/<run>/`. The full set takes about 40 minutes.

**On another gfx950 part (MI350X):** the scripts assume 256 CUs, a 256 MiB Infinity Cache and an
8 TB/s peak, which MI350X shares. Its power limit is lower (about 1,000 W), and the 1 GiB read drew
1,152 W here. So run step 1 first. If the power limiter is active (`ppt_frac` > 0 in
`checks.json`), the read is power-bound on that GPU, and the read results are no longer free of
power effects. Stop and decide how to proceed before running the rest.

| Step | Command | Time | Gives | Expected on MI355X |
|---|---|---|---|---|
| 1 | `python open_checks.py` | 1 min | power, clock, L2 and HBM checks (`checks/checks.json`) | 1,152 W, `ppt_frac` 0, L2 hit 0.08%, HBM 0.985x bytes / time |
| 2 | `python opening.py --n 1000` | 1 min | five methods on the 1 GiB read (`n1000/`) | one pair 150.9 us, events 152.6 us, 10 us gaps with events |
| 3 | `python opening.py --n 1000 --launch graph` | 1 min | the 1 GiB read as a graph (not yet run) | about 150.9 us for both methods |
| 4 | `python opening.py --n 1000 --mib 1` | 1 min | 1 MiB read, plain loop | one pair 9.8 us, trace 2.95 us |
| 5 | `python opening.py --n 1000 --mib 1 --launch graph` | 1 min | 1 MiB read, graph | one pair 2.86 us, trace 4.40 us |
| 6 | `python opening.py --n 1000 --kernel empty --launch graph` | 1 min | empty kernel, graph | one pair 1.73 us, trace 4.07 us |
| 7 | `python size_sweep.py --n 1000` | 25 min | read sizes 64 KiB to 64 MiB, all launch modes (`sweep_n1000/sweep.csv`) | graph values in the chart above |
| 8 | `python opening.py --n 1000 --kernel gemm64 --k 1024 [--launch graph]` | 2 min | GEMM M = 64, plain loop and graph | 21.8 and 21.4 us |
| 9 | `python opening.py --n 1000 --kernel gemm256 --k 1024 [--launch graph]` | 2 min | GEMM M = 256, plain loop and graph | 34.1 us in both |

Step 7 also runs the blocking-kernel mode used in [timing_notes.md](timing_notes.md). The new
experiments that answer "still to establish" are in [experiments_todo.md](experiments_todo.md).
On a new GPU, compare methods with each other within one run, not absolute times with the table:
[HANDOVER.md](HANDOVER.md) reports up to 17% between GPUs of the same model.
