# Measuring kernel time

Every performance claim starts from a kernel time, so the first question is how to measure it.
This document compares the common ways of timing a kernel on one MI355X, finds where each one
goes wrong, and ends with the method we use from here on.

The study has three parts, and this document is the first:
1. **How to time** (this document).
2. **Cache and memory:** how to initialize memory, rotating buffers, dirty lines, padding, TLB
   and instruction-cache effects ([cache_rotating_buffers.md](cache_rotating_buffers.md)).
3. **Power and clock:** warm-up, the transition out of idle, and the long-run steady state
   ([power_clock.md](power_clock.md)).

Measurements that do not change the argument are in [timing_notes.md](timing_notes.md).

## 1. The 1 GiB read: five ways to time a long kernel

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

The kernel is launched 1000 times in a plain Python loop and timed five ways. Each method runs
in its own process, 3 processes per method, in shuffled order, each starting after 2 s idle.

| Method | What it records |
|---|---|
| events around each kernel | `start.record(); kernel(); stop.record()` every iteration |
| events around each kernel, under rocprofv3 | the same, under `rocprofv3 --kernel-trace` |
| rocprofv3 trace, with events | the trace's kernel durations from that same run |
| rocprofv3 trace, no events | the loop with no events, under `rocprofv3 --kernel-trace` |
| one event pair | one `start`/`stop` pair around the whole loop, divided by 1000 |

![The same 1 GiB read timed five ways](mre/results/opening/n1000/opening.png)

*Left: each iteration, as a rolling median with its middle 50%; dashed lines are the means.
Right: the distribution of all 3,000 iterations (bar: middle 50%, dot: median, tick: mean). The
diamond is the whole run: one event pair around the whole loop, divided by 1000.*

| Method | Per kernel, mean (range over 3 runs) | Whole run / 1000 (one event pair) |
|---|---|---|
| events around each kernel | 153.7 us (153.6 to 153.8) | 159.1 us |
| events around each kernel, under rocprofv3 | 155.3 us (154.4 to 156.0) | 160.7 us |
| rocprofv3 trace, with events | 150.7 us (149.9 to 151.3) | 160.7 us |
| rocprofv3 trace, no events | 151.6 us (150.7 to 152.1) | 151.6 us |
| one event pair | 150.6 us (149.3 to 151.7) | 150.6 us |

As is common practice, the first iteration is launched but not timed: every method runs 1001
kernels and drops the first. Here it matters only for the events. Their first pair reads 339 to
415 us, while the trace shows that same first kernel taking 150 to 153 us, so it is the first
event record, not the kernel. Why first iterations can differ is investigated in the power study.

![The first 10 iterations of each method](mre/results/opening/n1000/opening_first10.png)

*Iteration 0 (grey) is launched but not timed. Only the event methods read it high.*

- **Events around each kernel read high**, by 2.1 us (1.4%) against the trace without events,
  or 3.7 us (2.5%) under rocprofv3.
- **The other three methods agree.** Their means lie within 1.0 us (0.7%) of each other, less
  than one method varies from process to process (one event pair: 149.3 to 151.7 us).
- **Events also slow the whole run.** The whole run takes 8.5 us more per iteration with events,
  and 9.1 us more under rocprofv3. The trace shows why: with events the GPU is idle for 10.0 us
  between kernels, and without them there is no gap (figure below). Timing every kernel changes
  the workload being timed.
- **The trace alone costs nothing here.** With no events, each kernel's recorded start equals
  the previous kernel's end, so the trace's mean equals the whole run's event pair / 1000
  (151.6 us both).

![Events insert a gap between kernels](mre/results/opening/n1000/opening_gaps.png)

**For a long kernel, then:** one event pair around the loop, or the rocprofv3 trace if we want
the per-iteration times, both give the right answer. Events around each kernel do not, so they
are left out from here on.

## 2. The 1 MiB read: launch overhead

At 1 MiB the kernel takes about 3 us, and the picture falls apart.

> **[Figure to add: rocprofv3 trace of the 1 GiB and the 1 MiB read in a plain loop, host
> launches against kernel execution, showing the gap between kernels when the launch takes
> longer than the kernel.]**

![1 MiB read, plain loop](mre/results/opening/1mib_n1000/opening.png)

The one event pair now reads 9.4 us per kernel, three times the kernel. The trace reads 2.95 us
per kernel, with 11.0 us gaps between kernels (median). Grey is a kernel that does nothing,
launched the same way: its trace reads 1.3 us and its one event pair 7.7 us. So an empty kernel
takes almost as long per iteration as the 1 MiB read, and the event pair measures neither
kernel. The cause is **launch overhead**: when the kernel is shorter than the host's time to
launch the next one, the GPU finishes and waits, so the loop measures the host, not the GPU.

![Host time per launch](mre/results/launcher/launch_latency.png)

To measure the launch cost, each launcher runs a plain loop of 2000 launches after 200
untimed ones, and the host's time to enqueue the 2000 (a wall clock around the loop, before any
synchronize) is divided by 2000; 3 processes each, with and without rocprofv3
(`mre/launcher_test.py`, `mre/results/launcher/summary.md`). Through Triton's `kernel[grid](...)`
a launch costs 7.2 us (empty kernel) and 8.9 us (1 MiB read); calling the compiled kernel's
`run()` directly, 3.6 and 3.7 us; from a C++ loop of `hipLaunchKernelGGL`, 2.5 and 2.7 us.
rocprofv3 adds 4.8 to 6.0 us per launch, which is why the traced plain loop of the 1 MiB read
takes 15.2 us per iteration. A kernel shorter than its launch cost cannot be timed in a plain
loop.

## 3. Graphs

A graph takes the host out of the loop. The launches are captured once, and one replay call
submits them all, so the GPU runs them back to back. Events cannot be recorded inside a captured
graph on HIP, so only the one event pair and the trace remain. As with the plain loop, the first
replay is not timed: it reads 2.85 to 2.89 us per kernel for the 1 MiB read against 2.72 us for
the timed replay (empty kernel: 1.72 to 1.74 against 1.55 us; the 1 GiB read shows no
difference).

![1 MiB read, replayed as one graph](mre/results/opening/1mib_n1000_graph/opening.png)

The one event pair now reads 2.72 us per kernel, the real back-to-back time. The trace reads
4.28 us, 57% too high, and for the empty kernel (grey) 4.03 us against 1.55 us (section 5).

For a long kernel the graph changes nothing: the 1 GiB read as a graph reads 149.9 us (149.1 to
151.1), against 150.6 us for one event pair around the plain loop, within the spread between
processes.

## 4. Graph overhead

Each replay of a graph has a cost of its own. To measure it, the same 10,000 kernels of the
1 MiB read are captured as graphs of n kernels and replayed 10,000 / n times inside one event
pair (`mre/graph_size.py`).

![Each graph replay costs about 2.4 us](mre/results/graph_size/graph_overhead_1mib.png)

- **Each replay costs about 2.4 us, shared by the n kernels in it.** Time per kernel falls from
  5.10 us in graphs of one kernel to 2.72 us in graphs of 1000, and fits
  time per kernel = 2.72 us + (2.4 us per replay) / n. It is a cost on the GPU: with all
  replays queued behind a blocking kernel, so the host is out of the way, the times are the same
  within 0.03 us.
- **So a graph needs enough work to hide it.** For the replay to add at most 0.1% (well below
  the 0.5 to 1% that processes differ by), a replay must hold at least 1000 times its cost:
  2.4 ms of work for the 1 MiB read, and 3.3 ms for the empty kernel, the largest replay cost we
  measured ([timing_notes.md](timing_notes.md)). We round that up to **4 ms** of work per graph:
  1,469 kernels of the 1 MiB read.

## 5. The floor: the shortest kernel, and the shortest trace

Back to back, a kernel that does nothing takes 1.55 us as a graph. That is the cost of a
dispatch, and the shortest time any kernel in a stream can take. The trace reads 4.03 us for the
same kernel. To see where the trace stops reading its own floor, the read is timed as a graph
at sizes from 64 KiB to 64 MiB.

![Read kernel replayed as a graph: real time against the trace](mre/results/opening/sweep_n1000/sweep_graph.png)

*One event pair around the replay / N (the real time) against the rocprofv3 trace's mean
duration. Each point is the mean of 3 processes, bars the range
(`mre/results/opening/sweep_n1000/sweep.csv`).*

- **Up to 8 MiB the kernel does not get shorter.** It costs 1.7 to 1.9 us whatever it reads,
  because the dispatch dominates.
- **Back to back, the trace reads max(real time, about 4.2 us).** It reads 4.27 us at 32 MiB,
  where the kernel takes 3.34 us. From 36 MiB (4.3 us) on it is within 1.4% of the real time:
  4.92 against 4.89 us at 40 MiB, 7.77 against 7.75 us at 60 MiB. Above the floor, the trace can
  be used as it is.
- **The floor comes from running back to back under the profiler.** The profiler adds work to
  each dispatch: the replay's host time is 4.1 us per kernel under it, against 1.7 us without
  it. With rocprofv3 1.3.2, kernels that run one at a time (a plain loop of reads up to 4 MiB)
  are traced at 1.6 to 2.3 us, so the floor is not a timestamp resolution limit. This is the
  tool's behaviour and may change with its version.

## 6. The method

`timing_common.graph_time(launch, min_graph_ms=4)`:

1. **Estimate the time per kernel, t,** from a graph of 5 launches (refined once with the real graph).
2. **Capture a graph of n = ceil(4 ms / t) launches**, at least one (a multiple of the number of
   rotating input sets). A kernel of 4 ms or more gets a graph of its own, where the replay adds
   under 0.1%; a graph of only a few kernels of 50 to 500 us is the one case where a graph is
   worse than a plain loop, and this rule never makes one.
3. **Replay it once, untimed**, then **replay it for at least 1 s inside one event pair**.
   Time per kernel = event pair / (n x replays).
4. **Use the trace only for per-kernel detail above about 4.3 us**, and **never put events
   around each kernel.**

The helper also has a warm-up (`warmup_ms`, 50 ms by default), which belongs to the power study.
Checked against the best values of section 4 and its notes (3 processes per kernel, each after
2 s idle; `mre/recipe_check.py`, `mre/results/recipe/summary.md`):

| Kernel | Recipe | Best value | Difference |
|---|---|---|---|
| empty | 1.548 us (n = 2,576) | 1.543 us | +0.33% |
| 1 MiB read | 2.716 us (n = 1,474) | 2.715 us | +0.05% |
| 1 GiB read | 150.18 us (n = 26) | 150.21 us | -0.02% |

The time this gives is the time per kernel when kernels run back to back. A kernel launched on
its own, or after the GPU has been idle, can take longer ([power_clock.md](power_clock.md)).

## Still to establish

- Why the first event record of a run takes about 350 us.
- Warm-up, first iterations after idle, and when to stop timing: [power_clock.md](power_clock.md).
- Cache state and memory initialization: [cache_rotating_buffers.md](cache_rotating_buffers.md).

## Reproducing

Measured on an MI355X (gfx950, 1,400 W) with ROCm 7.14, torch 2.13, Triton 3.9.0 (built from
`~/repos/triton`, commit `bbe38e5742`) and rocprofv3 1.3.2.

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
| 2 | `python opening.py --n 1000 --kernel empty --launch graph` and `python opening.py --n 1000 --kernel empty` | 2 min | empty kernel, graph and plain loop (also the reference lines of steps 4 and 5) | graph: one pair 1.55 us, trace 4.03 us; plain loop: 7.7 and 1.3 us |
| 3 | `python opening.py --n 1000` | 1 min | five methods on the 1 GiB read, first 10 iterations (`n1000/`) | one pair 150.6 us, events 153.7 us, 10 us gaps with events |
| 4 | `python opening.py --n 1000 --mib 1 --show trace,loop --ref-empty` | 1 min | 1 MiB read, plain loop | one pair 9.4 us, trace 2.95 us |
| 5 | `python opening.py --n 1000 --mib 1 --launch graph --ref-empty` | 1 min | 1 MiB read, graph | one pair 2.72 us, trace 4.28 us |
| 6 | `python opening.py --n 1000 --launch graph` | 1 min | the 1 GiB read as a graph | one pair 149.9 us, trace 150.2 us |
| 7 | `python launcher_test.py` (`--plot` redraws) | 5 min | host time per launch (`launcher/`) | 7.2, 3.6, 2.5 us per launch (empty) |
| 8 | `python graph_size.py --simple` | 15 min | graph sizes 1 to 10,000 (`graph_size/graph_overhead_1mib.png`) | 2.4 us per replay (1 MiB read) |
| 9 | `python size_sweep.py --n 1000` (`--force` reruns existing points) | 25 min | read sizes 64 KiB to 64 MiB (`sweep_n1000/`) | the figure of section 5 |
| 9b | `for m in 36 40 44 48 52 56 60; do python opening.py --n 1000 --mib $m --launch graph --grid-fit; done` then `python size_sweep.py --n 1000 --replot` | 10 min | the 36 to 60 MiB points | trace within 1.4% of the real time from 36 MiB |
| 10 | `python recipe_check.py --warmup-ms 50 --min-graph-ms 4` | 1 min | the recipe against the best values (`recipe/`) | within 0.33% |

On a new GPU, compare methods with each other within one run, not absolute times with the table:
[HANDOVER.md](HANDOVER.md) reports up to 17% between GPUs of the same model.
