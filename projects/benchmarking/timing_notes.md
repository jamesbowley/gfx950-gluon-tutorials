# Timing study: working notes

These are findings that are measured but not needed for the argument of
[kernel_timing.md](kernel_timing.md), and explanations not yet proven. They are kept here so that
the main document stays short. If one of them turns out to matter, it moves into the main
document.

## The blocking kernel against a graph

An alternative to a graph is to queue the whole plain loop behind a kernel that spins until the
host releases it. The host is then out of the way, but events can still be recorded around each
kernel. Back to back (1000 kernels, the first of 1001 dropped):

| Kernel | Blocked: one pair | Graph: one pair | Blocked: trace | Graph: trace |
|---|---|---|---|---|
| empty | 1.71 us | 1.55 us | 4.17 us | 3.98 us |
| 1 MiB read | 2.85 us | 2.72 us | 4.43 us | 4.28 us |

Before the graph got an untimed first replay, the two agreed within 0.03 us (1.70 against 1.73,
2.85 against 2.86). The difference now is the start-up after idle
([power_clock.md](power_clock.md)), which the graph's untimed replay takes out and the blocked loop, which
releases 1001 kernels after 2 s idle, still contains: about 0.15 us per kernel, 150 us in total.

We use the graph in the main document because it is the method we recommend. The blocking
kernel is still the only way to see per-kernel events on back-to-back short kernels:
- **Events have a floor of their own.** Events around each kernel read 6.3 to 6.5 us for any
  read up to 32 MiB, and 7.9 to 8.4 us under rocprofv3.
- **The trace shows a 9.7 to 10.0 us gap** after every kernel when events are recorded, as on
  the 1 GiB read.

## Two GEMMs above the floor

Two AITER GEMMs at 21 and 33 us (M = 64 and M = 256, N = 65536, K = 1024, warm cache), formerly
in `kernel_timing.md`, check that the methods agree once a kernel is well above the floor:

| | Graph: one pair | Graph: trace | Plain loop: one pair | Blocked: one pair |
|---|---|---|---|---|
| M = 64 | 21.14 us | 21.17 us | 21.64 us | 21.28 us |
| M = 256 | 32.88 us | 32.91 us | 34.39 us | 34.21 us |

As graphs, the one event pair and the trace agree within 0.15%. The plain loop and the blocked
loop read 1.7 to 4.6% higher. These GEMMs are power-bound, and 1000 iterations after 2 s idle
last 21 to 34 ms, inside the 20 ms ramp out of idle; the graph's untimed replay moves the timed
window past it. With the host out of the way (blocked) the M = 64 GEMM is still 1.7% faster than
in the plain loop, so at 21 us the host is not entirely hidden. Data:
`mre/results/opening/gemm*_k1024_n1000*/`.

Data: `mre/results/opening/*_blocked*/`.

## The first event pair of a run

In every plain-loop run, the first event pair reads 220 to 370 us (340 to 370 us for the 1 GiB
read, 220 to 250 us for the 1 MiB read), while the kernel takes 2 to 150 us. Behind a blocking
kernel it does not happen. In the 1 GiB run this single value raised the event standard
deviation from 2.6 to 6.9 us and the mean by 0.2 us. `opening.py` now launches 1001 kernels and
drops the first for every method. The older `timing.md` includes it. The likely cause is one-time
work on the first record, but this has not been checked.

## The trace reads a little faster when events are recorded

With events, the trace's kernel durations are shorter:

| Kernel | Trace, no events | Trace, with events |
|---|---|---|
| 1 MiB read, blocked | 4.43 us | 3.74 us |
| empty, blocked | 4.17 us | 3.42 us |
| 1 GiB read, plain loop | 150.0 to 152.1 us | 149.9 to 150.1 us |

For the short kernels the difference is 0.69 to 0.75 us and the same in every run. For the
1 GiB read it is within the run-to-run spread, so it is not established there.

Without events, each kernel's recorded start equals the previous kernel's end (for 98 to 99.9% of
kernels), so whatever happens between two kernels is counted in the second one. With an event in
between, the start is recorded later, and some of that work falls into the gap instead.

## Hypothesis: the profiler adds a fixed cost to every dispatch

One explanation fits four observations, but it has not been tested:
- Back to back, the trace never reads below about 4.2 us.
- Under the profiler the replay itself is slower: 4.1 against 1.7 us per kernel of host time
  (empty kernel, graph).
- On a long kernel the profiler costs nothing (151.4 us per iteration with and without it).
- With events, the profiler adds 1.4 us per iteration: events read 154.7 against 153.3 us, and
  the loop 160.6 against 159.2 us (2.2 to 2.4 us in the runs before the first iteration was
  dropped).

The explanation: rocprofv3 adds a few microseconds of work to each dispatch. Behind a running
kernel that work is hidden. After an event gap, or when the kernels are shorter than the work, it
is exposed. Experiment 2 in [experiments_todo.md](experiments_todo.md) tested one prediction,
that the trace reads max(real time, about 4.3 us), and it holds: from 36 MiB (4.3 us) on the trace
is within 1.4% of the real time (slightly low in the first runs, slightly high in the rerun).

## Five minutes, five methods, five rounds: the methods agree within run-to-run noise

The 4096 x 4096 x 8192 fp16 GEMM (AITER, 256 x 256 tile, 3 rotating sets), 5 minutes per run,
5 methods in shuffled order in each of 5 rounds on one GPU, 30 s idle before each run
(`mre/long_run.py --repeats 5`, `mre/results/long_run_repeats/`). Means per dispatch:

| Method | Whole run (5 runs) | Range |
|---|---|---|
| graph, event pair per replay of 999 | 187.54 +- 0.93 us | 186.67 to 189.06 |
| graph, rocprofv3 trace | 188.36 +- 1.18 us | 186.69 to 189.41 |
| eager loop, one event pair after the first 500 launches | 188.65 +- 0.40 us | 188.21 to 189.24 |
| eager loop, an event every 1000 launches | 188.07 +- 0.87 us | 186.77 to 188.84 |
| graph, event pair per replay, 4 sets | 188.62 +- 0.28 us | 188.22 to 188.89 |

![Per run](mre/results/long_run_repeats/per_run.png)

- **No difference between methods is significant.** Trace against graph with events: +0.44%
  (Welch p = 0.26); eager against graph: +0.59% (p = 0.054) with 5 rounds, and +0.11% (p = 0.60)
  after 5 more rounds of those two (188.34 +- 0.67 against 188.13 +- 1.06 us, 10 runs each);
  sparse events against one pair in the eager loop: -0.3% (p = 0.23). The 0.85% gap of the single
  earlier run was noise.
- **The means are consistent:** the trace's mean duration equals (last end - first start) /
  dispatches within 0.003%, and the mean of the per-replay event pairs equals the outer pair
  within 0.003%. Compare means with means: the trace's median is lower than its mean.
- **The run-to-run spread is the slowest compute die.** Steady time correlates with the clock of
  XCD 3, the slowest die in every run (1,573 to 1,596 MHz), at -0.99, and with compute-die power
  at +0.92; not with HBM power (+0.10). See
  [cache_rotating_buffers.md](cache_rotating_buffers.md), "Run-to-run spread".
- **Settling:** power reaches 1,400 W within about 50 ms; time per dispatch then rises about 0.75%
  over the first 60 to 100 s (1 to 10 s mean about 186.6 us, 60 s to the end about 188.2 us) and
  is flat after that (`timeseries.png`).

## Isolated against back-to-back

In a plain loop, short kernels run one at a time with about 10 us of idle between them. There the
trace reads close to the back-to-back time for small reads, but much higher for large ones:

| Read | Plain loop, trace | Graph, one pair |
|---|---|---|
| 64 KiB | 1.56 us | 1.72 us |
| 4 MiB | 2.15 us | 1.84 us |
| 16 MiB | 3.55 us | 2.19 us |
| 32 MiB | 5.35 us | 3.34 us |
| 64 MiB | 10.36 us | 8.34 us |

(means of 3 processes, 1000 kernels after the first is dropped)

Either a kernel that starts after idle runs slower (clock, cache or TLB state), or the trace's
start timestamp falls earlier for an isolated kernel. This matters for kernels that are launched
on their own in a real application, but not for the method. Deferred to the power study.

## Graph overhead: all kernels and variants

`kernel_timing.md` shows the graph overhead with the 1 MiB read only. The full run
(`mre/graph_size.py`, `mre/results/graph_size/summary.md`, `graph_size.png`): the same total
number of kernels (10,000; 1000 for the 1 GiB read) captured as graphs of n kernels and replayed
total / n times inside one event pair, after 2 s idle and 0.5 s of untimed replays, 3 processes
per point, shuffled. Two variants: the host enqueueing the replays as the GPU runs them (plain),
and all replays queued behind the blocking kernel first (blocked; at most 12,000 / (n + 1)
replays fit, so n = 1 has 6000).

| Time per kernel, plain | n = 1 | n = 10 | n = 100 | n = 1000 | n = 10,000 |
|---|---|---|---|---|---|
| empty kernel | 4.88 us | 1.88 us | 1.57 us | 1.55 us | 1.54 us |
| 1 MiB read | 5.10 us | 2.99 us | 2.74 us | 2.72 us | 2.71 us |
| 1 GiB read | 152.0 us | 149.9 us | 150.5 us | 150.2 us | |

- **Cost per replay (fit t + c / n):** 3.3 us for the empty kernel, 2.4 us for the 1 MiB read
  (2.7 to 2.9 us without n = 1). Blocked gives the same within 0.03 us, so it is on the GPU. The
  host's own cost per replay call is 2.5 us.
- **The 1 GiB read:** the fit cannot resolve it (process-to-process spread up to 1.4%); graphs of
  one kernel are about 1% slow (151.4 to 152.0 against 150.2 us). Under the trace the replay
  boundary is visible: a 3.9 us gap before the first kernel of every replay, and none inside a
  replay. Without the profiler, n = 1 suggests 1.1 to 1.8 us per replay, so part of the cost may
  overlap the end of the previous kernel.
- **Where the cost comes from** is not measured. A replay takes one packet more than its kernels
  (next section), so a barrier or completion packet that drains the GPU between replays is a
  candidate.
- **The 32 MiB read** does not follow t + c / n: how often the graph ends changes how much the
  Infinity Cache serves ([cache_rotating_buffers.md](cache_rotating_buffers.md), "Other
  observations").

## The queue behind the blocking kernel holds about 16K packets

A graph replay of n kernels takes n + 1 packets. Behind the blocking kernel, 8000 replays of one
kernel fit and 10,000 do not, and 1000 replays of 10 kernels fit and 2000 do not. When the queue
is full the host blocks inside the replay call, before it can release the blocker, and the
blocker's iteration cap ends it as a timeout. `graph_size.py` therefore queues at most
12,000 / (n + 1) replays behind it.

## Smaller observations

- **Plain-loop events drift over a run.** For the 1 MiB read, events around each kernel start at
  about 25 us, settle near 11 us after about 150 iterations, and spike around iterations 350 and
  680 (`mre/results/opening/1mib_n1000/opening.png`). This is host-side behaviour and was not
  pursued.
- **The M = 64 GEMM reads 2.4% high in a plain loop** (21.64 against 21.14 us in a graph). Most
  of it is the ramp out of idle, which the graph's untimed replay skips; 1.7% remains against the
  blocked loop, which has the same ramp ("Two GEMMs above the floor").
- **`mre/README.md` quotes an earlier run** of the 1 GiB experiment: 152.0 us for the trace and
  152.2 us for the one pair, against 150.8 and 150.9 us in `opening.csv`. Do not mix the two.
- **The original `timing.md` said no GEMM needed more sets than the any-order rule.** The square
  GEMM at K = 1024 needs 8 against the rule's 7 (`mre/results/rotating/square/summary.md`).
  [cache_rotating_buffers.md](cache_rotating_buffers.md) now says so, with the other cases found
  once "cold" was judged against the plateau.
- **`opening.csv` now reports means** (and the median, min and max over the 3 processes) for
  every method, with the first event pair of each run dropped. The numbers in `kernel_timing.md`
  are means; a few earlier quotes were medians (the 1 GiB one pair: 150.9 median, 151.3 mean).
