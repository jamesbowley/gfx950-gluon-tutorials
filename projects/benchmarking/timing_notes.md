# Timing study: working notes

These are findings that are measured but not needed for the argument of
[kernel_timing.md](kernel_timing.md), and explanations not yet proven. They are kept here so that
the main document stays short. If one of them turns out to matter, it moves into the main
document.

## The blocking kernel gives the same result as a graph

An alternative to a graph is to queue the whole plain loop behind a kernel that spins until the
host releases it. The host is then out of the way, but events can still be recorded around each
kernel. Back to back, the two give the same times:

| Kernel | Blocked: one pair | Graph: one pair | Blocked: trace | Graph: trace |
|---|---|---|---|---|
| empty | 1.70 us | 1.73 us | 4.06 us | 4.07 us |
| 1 MiB read | 2.85 us | 2.86 us | 4.41 us | 4.40 us |

We use the graph in the main document because it is the method we recommend. The blocking
kernel is still the only way to see per-kernel events on back-to-back short kernels:
- **Events have a floor of their own.** Events around each kernel read 6.1 to 6.5 us for any
  read up to 32 MiB, and 7.9 to 8.4 us under rocprofv3.
- **The trace shows a 9.7 to 10.0 us gap** after every kernel when events are recorded, as on
  the 1 GiB read.

Data: `mre/results/opening/*_blocked*/`.

## The first event pair of a run

In every plain-loop run, the first event pair reads 186 to 400 us, while the kernel takes 2 to
150 us. Behind a blocking kernel it does not happen. In the 1 GiB run this single value raises
the event standard deviation from 2.6 to 6.9 us and the mean by 0.2 us. The current `timing.md` and the 1 GiB figure include it. The likely cause is
one-time work on the first record, but this has not been checked.

## The trace reads a little faster when events are recorded

With events, the trace's kernel durations are shorter:

| Kernel | Trace, no events | Trace, with events |
|---|---|---|
| 1 MiB read, blocked | 4.41 us | 3.74 us |
| empty, blocked | 4.06 us | 3.37 us |
| 1 GiB read, plain loop | 150.6 to 150.9 us | 149.9 to 151.0 us |

For the short kernels the difference is 0.68 us and the same in every run. For the 1 GiB read it
is within the run-to-run spread, so it is not established there.

Without events, each kernel's recorded start equals the previous kernel's end (for 98 to 99.9% of
kernels), so whatever happens between two kernels is counted in the second one. With an event in
between, the start is recorded later, and some of that work falls into the gap instead.

## Hypothesis: the profiler adds a fixed cost to every dispatch

One explanation fits four observations, but it has not been tested:
- Back to back, the trace never reads below about 4.3 us.
- Under the profiler the replay itself is slower: 4.7 against 1.9 us per kernel of host time
  (empty kernel, graph).
- On a long kernel the profiler costs nothing (151.2 us per iteration with and without it).
- With events, the profiler adds 2.2 to 2.4 us per iteration: events read 155.0 against
  152.6 us, and the loop 160.7 against 158.5 us.

The explanation: rocprofv3 adds a few microseconds of work to each dispatch. Behind a running
kernel that work is hidden. After an event gap, or when the kernels are shorter than the work, it
is exposed. Experiment 2 in [experiments_todo.md](experiments_todo.md) tests one prediction:
if it holds, the trace reads max(real time, about 4.3 us).

## Isolated against back-to-back

In a plain loop, short kernels run one at a time with about 10 us of idle between them. There the
trace reads close to the back-to-back time for small reads, but much higher for large ones:

| Read | Plain loop, trace | Graph, one pair |
|---|---|---|
| 64 KiB | 1.60 us | 1.78 us |
| 4 MiB | 2.12 us | 1.93 us |
| 16 MiB | 3.92 us | 2.23 us |
| 32 MiB | 6.16 us | 3.28 us |
| 64 MiB | 10.0 us | 8.52 us |

Either a kernel that starts after idle runs slower (clock, cache or TLB state), or the trace's
start timestamp falls earlier for an isolated kernel. This matters for kernels that are launched
on their own in a real application, but not for the method. Deferred to the power study.

## Smaller observations

- **Plain-loop events drift over a run.** For the 1 MiB read, events around each kernel start at
  about 25 us, settle near 11 us after about 150 iterations, and spike around iterations 350 and
  680 (`mre/results/opening/1mib_n1000/opening.png`). This is host-side behaviour and was not
  pursued.
- **The M = 64 GEMM reads 2% high in a plain loop** (21.80 against 21.39 us in a graph), although
  the host should keep up with a 21 us kernel.
- **`mre/README.md` quotes an earlier run** of the 1 GiB experiment: 152.0 us for the trace and
  152.2 us for the one pair, against 150.8 and 150.9 us in `opening.csv`. Do not mix the two.
- **The original `timing.md` said no GEMM needed more sets than the any-order rule.** The square
  GEMM at K = 1024 needs 8 against the rule's 7 (`mre/results/rotating/square/summary.md`).
  [cache_rotating_buffers.md](cache_rotating_buffers.md) now says so.
