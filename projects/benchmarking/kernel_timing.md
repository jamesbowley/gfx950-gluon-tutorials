# Measuring kernel time

Every performance claim starts from a kernel time, so the first question is how to measure it.
This document compares the common ways of timing a kernel on one MI355X, finds where each one
goes wrong, and ends with the method we use from here on. It deals only with *how* to time.
Cache state is in [cache_rotating_buffers.md](cache_rotating_buffers.md). Measurements that do
not change the argument are in [timing_notes.md](timing_notes.md).

The sections:
1. A 1 GiB read: five ways to time a long kernel.
2. A 1 MiB read: launch overhead, graphs, and the floor of the trace.
3. Graph overhead: what each replay costs, and the minimum graph duration.
4. Coming out of idle: what the first dispatches after idle cost, and the warm-up.
5. The method.

## 1. The 1 GiB read

We start with a kernel whose correct time we can check, and that has no power or cache effects
to get in the way:

- **It is not power-bound.** It draws 1,152 W against the 1,400 W limit, and the power limiter
  is never active.
- **It always reads from HBM.** 1 GiB is 4x the 256 MiB Infinity Cache, and the loads are
  non-temporal (`.cg`). The L2 hit rate is 0.08%, L2 fetches exactly the kernel's 1 GiB from
  memory per dispatch, and the firmware's HBM bandwidth equals bytes / time.
- **We know what it should reach.** It runs at 7.1 TB/s, 89% of the 8 TB/s HBM peak, which is
  the best a sweep of its launch shape found (`mre/read_bw_sweep.py`).
- **It is long (150 us)**, so the cost of launching it from the host does not matter here.

The power and cache numbers come from separate runs (`mre/open_checks.py`).

The kernel is launched in a plain Python loop and timed five ways. Each method runs in its own
process, 3 processes per method, in shuffled order, each starting after 2 s idle. Every method
runs 1001 kernels and drops the first: the first event pair of a run reads 340 to 370 us, which
is the first record, not the kernel.

| Method | What it records |
|---|---|
| events around each kernel | `start.record(); kernel(); stop.record()` every iteration |
| events around each kernel, under rocprofv3 | the same, under `rocprofv3 --kernel-trace` |
| rocprofv3 trace, with events | the trace's kernel durations from that same run |
| rocprofv3 trace, no events | the loop with no events, under `rocprofv3 --kernel-trace` |
| one event pair | one `start`/`stop` pair around the 1000 timed launches, divided by 1000 |

![The same 1 GiB read timed five ways](mre/results/opening/n1000/opening.png)

| Method | Per kernel, mean (range over 3 runs) | Loop time (host) / 1000 |
|---|---|---|
| events around each kernel | 153.3 us (152.8 to 154.1) | 159.2 us |
| events around each kernel, under rocprofv3 | 154.7 us (154.6 to 154.7) | 160.6 us |
| rocprofv3 trace, with events | 150.1 us (149.9 to 150.1) | 160.6 us |
| rocprofv3 trace, no events | 150.9 us (150.0 to 152.1) | 151.4 us |
| one event pair | 150.9 us (150.7 to 151.1) | 151.4 us |

Every row is the mean of the 3 runs (`opening.csv` also gives the median, minimum, maximum and
per-iteration spread).

- **Events around each kernel read high**, by 2.4 us (1.6%) against the trace without events,
  or 3.8 us (2.5%) under rocprofv3. The other three methods agree within the spread between runs.
- **Events also slow the whole run.** The loop takes 7.9 us more per iteration with events, and
  9.3 us more under rocprofv3. The trace shows why: with events the GPU is idle for 10.0 us
  between kernels, and without them there is no gap (figure below). Timing every kernel changes
  the workload being timed.
- **The trace alone costs nothing here.** The loop runs at the same speed with and without
  rocprofv3 (151.4 us per iteration both ways). With no events, each kernel's recorded start
  equals the previous kernel's end, so the durations add up exactly to the loop time.
- **Noise is the same for every method:** the per-kernel standard deviation is 2.6 to 2.8 us,
  which is the kernel's own variation.

![Events insert a gap between kernels](mre/results/opening/n1000/opening_gaps.png)

**For a long, memory-bound kernel, then:** one event pair around the loop, or the rocprofv3
trace if we want the per-iteration times, both give the right answer. Events around each kernel
do not.

## 2. The 1 MiB read, and graphs

At 1 MiB the kernel takes about 3 us, and the picture falls apart.

![1 MiB read, plain loop](mre/results/opening/1mib_n1000/opening.png)

The one event pair now reads 9.6 us, three times the kernel. The cause is **launch overhead**:
when the kernel is shorter than the host's time to launch the next one, the GPU finishes and
waits, so the loop measures the host, not the GPU. The trace shows this directly: 3 us kernels
separated by 11.5 us gaps (median). Events around each kernel are worse again (13.5 us, with a
wide and drifting spread), because each event adds host work to every iteration.

![The GPU is idle between short kernels](mre/results/opening/1mib_n1000/opening_gaps.png)

**Where the overhead comes from.** Host time per launch in a plain loop: 7.2 us (empty kernel)
and 8.9 us (1 MiB read) through Triton's `kernel[grid](...)`, 3.6 and 3.7 us when the compiled
kernel's `run()` is called directly, and 2.5 and 2.7 us from a C++ loop of `hipLaunchKernelGGL`.
So 3.5 to 5 us is Triton's Python launch path, about 1 us the remaining Python call, and 2.5 us
the HIP runtime; rocprofv3 adds 4 to 5 us per launch to all three (`mre/launcher_test.py`,
`mre/results/launcher/summary.md`).

**The fix is a graph.** The launches are captured once, and one replay call submits them all,
so the GPU runs them back to back. Events cannot be recorded inside a captured graph on HIP, so
only the one event pair and the trace remain. As with the plain loop, the first replay after
idle is not timed (section 4).

![1 MiB read, replayed as one graph](mre/results/opening/1mib_n1000_graph/opening.png)

The one event pair now reads 2.72 us per kernel, the real back-to-back time. The trace reads
4.28 us, 57% too high.

**The floor of each method.** To see where the trace goes wrong, we time an empty kernel (one
workgroup, no work) and the read at sizes from 64 KiB to 64 MiB, all as graphs.

![Empty kernel, replayed as one graph](mre/results/opening/empty_n1000_graph/opening.png)

Back to back, a kernel that does nothing takes 1.55 us. That is the cost of a dispatch, and the
shortest time any kernel in a stream can take. The trace reads 3.98 us for the same kernel.

![Read kernel replayed as a graph: real time against the trace](mre/results/opening/sweep_n1000/sweep_graph.png)

*Black: one event pair around the replay / N (the real time). Red: rocprofv3 trace, mean
duration, as a graph (solid) and in a plain loop (dotted). Each point is the mean of 3 processes,
bars the range (`mre/results/opening/sweep_n1000/sweep.csv`). The right panel adds reads of 36 to
60 MiB to find where the trace meets the real time.*

- **Below about 8 MiB the kernel does not get shorter.** It costs 1.7 to 1.9 us whatever it
  reads, because the dispatch dominates.
- **The trace reads max(real time, about 4.2 us) when kernels run back to back.** It reads
  4.27 us at 32 MiB, where the kernel takes 3.34 us. From 36 MiB (4.3 us) on it is within 1.4%
  of the real time: 4.92 against 4.89 us at 40 MiB, 7.77 against 7.75 us at 60 MiB. So the floor
  is all there is; above it, the trace can be used as it is.
- **This is not a timestamp resolution limit.** The clock ticks every 40 ns, and the same trace
  reads 1.6 to 2.3 us for reads up to 4 MiB when they run one at a time in a plain loop. Under the
  profiler the replay itself runs slower: its host time is 4.1 us per kernel against 1.7 us
  without the profiler (empty kernel). The profiler adds work to each dispatch, which shows up
  as a floor once kernels are shorter than that work.

## 3. Graph overhead

A graph removes the host from between kernels, but each replay has a cost of its own. To
measure it, the same total number of kernels (10,000; 1000 for the 1 GiB read) is captured as
graphs of n kernels and replayed 10,000 / n times inside one event pair, after 2 s idle and
0.5 s of untimed replays (`mre/graph_size.py`, `mre/results/graph_size/summary.md`). It is done
twice: with the host enqueueing the replays as the GPU runs them, and with all of them queued
behind a blocking kernel first, so the host is out of the way.

![Time per kernel against graph size](mre/results/graph_size/graph_size.png)

| Time per kernel | n = 1 | n = 10 | n = 100 | n = 1000 | n = 10,000 |
|---|---|---|---|---|---|
| empty kernel | 4.88 us | 1.88 us | 1.57 us | 1.55 us | 1.54 us |
| 1 MiB read | 5.10 us | 2.99 us | 2.74 us | 2.72 us | 2.71 us |
| 1 GiB read | 152.0 us | 149.9 us | 150.5 us | 150.2 us | |

(host enqueueing; behind the blocking kernel the short kernels agree within 0.03 us)

- **Each replay costs about 3.3 us, on the GPU.** Fitting time per kernel = t + c / n gives
  c = 3.3 us per replay for the empty kernel and 2.4 to 2.9 us for the 1 MiB read, the same with the
  host out of the way. The host's own cost per replay call is 2.5 us, and it runs ahead of the GPU.
- **For short kernels this is inferred from the event pair.** The trace cannot show it: their
  durations sit at its floor, and a queued kernel's recorded start is the previous kernel's end,
  so a gap is counted in the next kernel. **For the 1 GiB read it is visible**: under the trace
  there is a 3.9 us gap before the first kernel of every replay, and none inside a replay.
- **The cost is per replay, not per kernel**, so it matters only when a replay holds little
  work. A replay of one empty kernel takes 3 times the kernel; a graph of one 150 us kernel is
  about 1% slow (152.0 against 150.2 us); from 10 kernels of 150 us the difference is inside
  the spread between processes.
- **Minimum graph duration:** for the overhead to stay below 0.1%, a replay must hold at least
  c / 0.001 = 3.3 ms of work. We use **4 ms**: about 2,600 empty kernels, 1,500 kernels of the
  1 MiB read, or 26 of the 1 GiB read.

**Long kernels do not need a graph.** For the 1 GiB read, one event pair around the plain loop
reads 150.9 us, the graph 151.3 us (149.6 us in another run of 3 processes) and graphs of 1000
in the runs above 150.2 us, all within the spread between processes (up to 1.4%). Over
5-minute runs of a power-bound GEMM, a plain loop with one event pair and a graph agree within
0.11% ([timing_notes.md](timing_notes.md)). A graph is needed where the kernel is not much longer
than the host's launch time: with the host out of the way, a 21 us GEMM still reads 1.7% faster
than in a plain loop, a 34 us GEMM 0.5% (within the spread).

## 4. Coming out of idle

A GPU that has been idle does not run the next kernels at full speed straight away. To
measure this, each process runs 0.5 s of untimed replays, waits for the GPU to finish, sleeps
for an idle gap (0, 1 ms, 10 ms, 100 ms, 1 s or 5 s), then queues about 1 s of work (0.5 s for
the GEMM) with the 1 ms firmware sampler running (`mre/idle_ramp.py`,
`mre/results/idle_ramp/summary.md`). The timed work is a chain of graphs of 1, 9, 90 and 900
kernels and then larger ones, with an event between graphs, so without any profiler the event
pairs give the time of dispatch 0, dispatches 1 to 9, 10 to 99, and so on. Each is compared
with the same dispatches at idle gap 0. 3 processes per point.

Kernels:
- the 1 GiB read (150 us, at 89% of HBM peak);
- a 64 MiB read rotating over 6 buffers (384 MiB, so every dispatch reads from HBM; 10.6 us);
- the 1 MiB read with per-workgroup `s_memrealtime` stamps (2.2 us back to back);
- the AITER GEMM 4096 x 4096 x 8192 (256 x 256 tile, 3 rotating sets; 186 us, power-bound).

![Coming out of idle](mre/results/idle_ramp/idle_ramp.png)

**A one-time cost around the first dispatch.** It grows with the idle gap, to 23 to 48 us
after 5 s:

| Idle gap | 1 GiB read: dispatch 0 | 64 MiB read: dispatch 0 | 1 MiB read: dispatch 0 |
|---|---|---|---|
| 1 ms | +3.5 us | +1.1 us | +0.4 us |
| 10 ms | +3.0 us | +0.6 us | +0.4 us |
| 100 ms | +3.5 us | +9.9 us | +19.9 us |
| 1 s | +10.9 us | +39.7 us | +24.4 us |
| 5 s | +23.0 us | +47.7 us | +39.7 us |

(event pair around dispatch 0, against idle 0; the 64 MiB and 1 MiB intervals also hold a graph
boundary and an event, the same at every gap)

The stamps of the 1 MiB read show where the time goes. Dispatch 0's workgroups run for 1.4 to
1.8 us at every idle gap, so the kernel itself is not slower. What grows is the time from
dispatch 0's start to dispatch 1's start: 10 us at idle 0, 30 to 39 us after 100 ms or more.
From dispatch 1 on, everything matches idle 0. So the extra time falls between the first two
kernels, with no kernel running. What it is (the command processor, firmware, or a clock outside
the compute dies) is not known.

**Then a ramp, for kernels that depend on the clock.** After 10 ms or more of idle the clock
starts high (about 2.4 GHz), dips within about 5 ms as power rises (to 1.6 to 1.8 GHz for the
1 GiB read, 1.8 to 2.1 GHz for the 64 MiB read, 1.25 GHz for the GEMM), and settles by about
20 ms. This happens whether or not the
kernel is power-bound. What it costs depends on how much the kernel depends on the clock:

| Slowdown, after 10 ms to 5 s idle | 1 to 2 ms | 2 to 5 ms | 5 to 10 ms | 10 to 20 ms | after 20 ms |
|---|---|---|---|---|---|
| 1 GiB read | < 1% | < 1% | < 1% | < 1% | < 1% |
| 64 MiB read | < 0.2% | +1.1 to 2.0% | +0.9 to 1.0% | < 0.2% | < 0.4% |
| GEMM (power-bound) | +4 to 11% | +30 to 35% | +17 to 20% | +7 to 8% | < 1% |

(from the trace, against each run's own level over the second half of the window; the event
pairs agree: the 64 MiB read's first 1000 dispatches read 0.8 to 1.7% high, the GEMM's first
100 11 to 13% and first 1000 1.1 to 1.3%)

- **The 1 GiB read has no ramp:** it is limited by HBM, not the clock.
- **The 64 MiB read**, also not power-bound, loses 85 to 175 us over its first 1000 dispatches
  (about 10 ms), most of it after dispatch 100.
- **The GEMM** loses about 2.5 ms in total over its first 20 ms (90% of it within 14 to 24 ms).
  After only 1 ms of idle it still ramps a little (+7% at 2 to 5 ms).
- **This is why the GEMMs read differently in a plain loop.** 1000 iterations of a 21 to 34 us
  GEMM after 2 s idle last 21 to 34 ms, almost all inside the ramp. With one untimed replay first,
  the graph reads 21.1 and 32.9 us; the plain loop, which times the ramp, 21.6 and 34.4 us.

**Instruments.** The trace is not usable for the first dispatches after idle. Even with the
profiler started before the idle gap, it inflates the cost after the 64 MiB read's first
dispatch about tenfold (a 150 to 460 us gap against 9 us at idle 0), and it shows none of the 1 GiB
read's cost, which falls before dispatch 0 starts. After the first millisecond it agrees with the
event pairs, so the ramps above can be read from it.

**Warm up 50 ms, for every kernel.** The longest transition measured is about 20 ms (the GEMM),
and a kernel that is not power-bound can still ramp for 10 ms. 50 ms leaves a margin and costs
little. Count-based warm-ups (for example 10 iterations, 2 ms of this GEMM) are too short.

This is the transition out of idle only. The slower approach to the long-run steady state, a
0.75% rise in the GEMM's time over 60 to 100 s, is a separate question for the power study.

## 5. The method

`timing_common.graph_time(launch, warmup_ms=50, min_graph_ms=4)`:

1. **Estimate the time per kernel, t,** from a graph of 5 launches (refined once with the real graph).
2. **Capture a graph of n = ceil(4 ms / t) launches** (a multiple of the number of rotating input sets).
3. **Warm up:** replay it, untimed, for 50 ms, queued with no synchronize before the timed replays.
4. **Replay it for at least 1 s inside one event pair.** Time per kernel = event pair / (n x replays).
5. **Use the trace only for per-kernel detail above about 4.3 us**, never for the first dispatches
   after idle, and **never put events around each kernel.**

For kernels well above the launch time (from about 50 us), a plain loop with the same warm-up and
one event pair gives the same answer; a graph is optional there, but if used it must still hold
4 ms of work, not a few kernels.

Checked against the best values of sections 3 and 4 (3 processes per kernel, each after 2 s idle;
`mre/recipe_check.py`, `mre/results/recipe/summary.md`):

| Kernel | Recipe | Best value | Difference |
|---|---|---|---|
| empty | 1.548 us (n = 2,576) | 1.543 us | +0.33% |
| 1 MiB read | 2.716 us (n = 1,474) | 2.715 us | +0.05% |
| 1 GiB read | 150.18 us (n = 26) | 150.21 us | -0.02% |
| GEMM 4096 x 4096 x 8192 | 186.41 us (n = 18) | 186.38 us | +0.01% |

The time this gives is the time per kernel when kernels run back to back on a warm GPU. A kernel
launched on its own, or after idle, can take longer.

## Still to establish

The experiments for these are in [experiments_todo.md](experiments_todo.md).

- What the one-time cost after idle (up to 23 to 48 us after 5 s) is, and why it falls before the first kernel for the
  1 GiB read but between the first two for the shorter reads.
- Whether a compute-bound kernel below the power limit ramps like the 64 MiB read or like the
  GEMM, and whether a step from a lighter load to a power-bound one (not from idle) causes the
  same clock dip.
- When to stop timing a power-bound kernel (the long-run drift). This belongs with the power study.

## Reproducing

Measured on an MI355X (gfx950, 1,400 W) with ROCm 7.14, torch 2.13, Triton 3.9.0 (built from
`~/repos/triton`, commit `bbe38e5742`) and rocprofv3 1.3.2. The GEMMs load AITER's gfx950 kernel
by path from `$AITER_REPO` (default `~/repos/aiter`, commit `2273f00f72`).

All commands run from `mre/` with `HIP_VISIBLE_DEVICES=<gpu>`, on an idle GPU (`amd-smi process`).
HIP numbers devices differently from `rocm-smi`. Each script starts its own processes, including
the ones under rocprofv3, and writes its CSVs, figures and traces under `results/`.

**On another gfx950 part (MI350X):** the scripts assume 256 CUs, a 256 MiB Infinity Cache and an
8 TB/s peak, which MI350X shares. Its power limit is lower (about 1,000 W), and the 1 GiB read drew
1,152 W here. So run step 1 first. If the power limiter is active (`ppt_frac` > 0 in
`checks.json`), the read is power-bound on that GPU, and the read results are no longer free of
power effects. Stop and decide how to proceed before running the rest.

| Step | Command | Time | Gives | Expected on MI355X |
|---|---|---|---|---|
| 1 | `python open_checks.py` | 1 min | power, clock, L2 and HBM checks (`checks/checks.json`) | 1,152 W, `ppt_frac` 0, L2 hit 0.08%, HBM 0.985x bytes / time |
| 2 | `python opening.py --n 1000` | 1 min | five methods on the 1 GiB read (`n1000/`) | one pair 150.9 us, events 153.3 us, 10 us gaps with events |
| 3 | `python opening.py --n 1000 --launch graph` | 1 min | the 1 GiB read as a graph (`n1000_graph/`) | one pair 149.6 to 151.3 us, trace 150.7 us |
| 4 | `python opening.py --n 1000 --mib 1` | 1 min | 1 MiB read, plain loop | one pair 9.6 us, trace 2.98 us |
| 5 | `python opening.py --n 1000 --mib 1 --launch graph` | 1 min | 1 MiB read, graph | one pair 2.72 us, trace 4.28 us |
| 6 | `python opening.py --n 1000 --kernel empty --launch graph` | 1 min | empty kernel, graph | one pair 1.55 us, trace 3.98 us |
| 7 | `python size_sweep.py --n 1000` (`--force` to rerun existing points) | 25 min | read sizes 64 KiB to 64 MiB, all launch modes (`sweep_n1000/sweep.csv`, `sweep_graph.png`) | graph values in the figure above |
| 7b | `for m in 36 40 44 48 52 56 60; do python opening.py --n 1000 --mib $m --launch graph --grid-fit; done` then `python size_sweep.py --n 1000 --replot` | 10 min | the 36 to 60 MiB graph points | trace within 1.4% of the real time from 36 MiB |
| 8 | `python opening.py --n 1000 --kernel gemm64 --k 1024 [--launch graph]` | 2 min | GEMM M = 64, plain loop and graph | 21.6 and 21.1 us |
| 9 | `python opening.py --n 1000 --kernel gemm256 --k 1024 [--launch graph]` | 2 min | GEMM M = 256, plain loop and graph | 34.4 and 32.9 us |
| 10 | `python graph_size.py` | 15 min | graph sizes 1 to 10,000 (`graph_size/`) | 3.3 us per replay (empty) |
| 11 | `python idle_ramp.py`, then `python idle_ramp.py --kernels read64rot --variants none trace_early` and `--kernels read1g --variants trace_early` | 50 min | the transition out of idle (`idle_ramp/`) | the tables of section 4 |
| 12 | `python recipe_check.py --warmup-ms 50 --min-graph-ms 4` | 1 min | the recipe against the best values (`recipe/`) | within 0.33% |
| 13 | `python launcher_test.py` | 5 min | Triton, direct and C++ launchers (`launcher/summary.md`) | 7.2, 3.6, 2.5 us per launch (empty) |

Steps 7 and 2 to 9 also run the blocking-kernel and plain-loop modes used in
[timing_notes.md](timing_notes.md) (`--launch blocked`). On a new GPU, compare methods with each
other within one run, not absolute times with the table: [HANDOVER.md](HANDOVER.md) reports up to
17% between GPUs of the same model.
