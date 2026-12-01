# Power and clock

The third part of the study, after [kernel_timing.md](kernel_timing.md) (how to time) and
[cache_rotating_buffers.md](cache_rotating_buffers.md) (cache and memory). It covers what the
GPU's power management does to a timing: the transition out of idle, how much warm-up is
needed, and the long-run steady state. So far it holds the idle experiment; the long-run results
are in [timing_notes.md](timing_notes.md) ("Five minutes, five methods, five rounds").

## Coming out of idle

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
20 ms. This happens whether or not the kernel is power-bound. What it costs depends on how much
the kernel depends on the clock:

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
  the graph reads 21.1 and 32.9 us; the plain loop, which times the ramp, 21.6 and 34.4 us
  ([timing_notes.md](timing_notes.md), "Two GEMMs above the floor").

**Instruments.** The trace is not usable for the first dispatches after idle. Even with the
profiler started before the idle gap, it inflates the cost after the 64 MiB read's first
dispatch about tenfold (a 150 to 460 us gap against 9 us at idle 0), and it shows none of the 1 GiB
read's cost, which falls before dispatch 0 starts. After the first millisecond it agrees with the
event pairs, so the ramps above can be read from it.

**Warm up 50 ms, for every kernel.** The longest transition measured is about 20 ms (the GEMM),
and a kernel that is not power-bound can still ramp for 10 ms. 50 ms leaves a margin and costs
little. Count-based warm-ups (for example 10 iterations, 2 ms of this GEMM) are too short.
`timing_common.graph_time` warms up for 50 ms by default; on the power-bound GEMM it gives
186.41 us (n = 18 kernels per graph) against 186.38 us for the post-transition level of the idle
experiment, +0.01% (`mre/recipe_check.py`).

This is the transition out of idle only. The slower approach to the long-run steady state, a
0.75% rise in the GEMM's time over 60 to 100 s, is the GPU heating itself (below).

## Do not lock the clock

On MI350X (`mre/pad_lock.py`, 4096 x 4096 x 8192 GEMM, 128 x 128 tile), capping the compute clock
at 1,300 MHz (`amd-smi set -L sclk max 1300`; a minimum is not supported) made it settle at about
0.81 of the cap, 1,043 to 1,050 MHz, with no limiter reported by the firmware, and the kernel 11%
slower than free-running at the 1,000 W limit; performance-determinism mode at 1,200 and
1,300 MHz gave 16% and 11%. Free-running, kernels that draw less power per cycle run faster
clocks (the padded variants at 1,350 to 1,537 against 1,308 MHz), and a hot cache saves HBM power
that goes to the compute dies (4.6% on the v9 GEMM). A locked clock removes those effects. The
padding ratio happened to survive it (1.022 to 1.024 in every mode), but a comparison that works
through power would not. Time at the clocks the GPU chooses. Details in
[cache_rotating_buffers.md](cache_rotating_buffers.md), "On MI350X, timed cleanly".

## The 33 s cycle and the slow drift (MI355X)

Long runs show two slow effects on top of the transition out of idle: a 33 s cycle in the clock
(the "wobble") and a drift of the power-bound GEMM's time over the first minutes. A run with every
GPU's firmware temperatures logged at 10 Hz (`mre/gpu_thermal_log.py`, the idle GPUs serving as
thermometers of the shared coolant) and a reanalysis of the recorded runs
(`mre/stop_thermal.py`, `mre/results/stop/thermal/`) explain both:

- **The 33 s cycle is the firmware's.** At constant socket power the PPT clock limit swings by
  about ±2 MHz and the two halves of the chip (XCDs 0 to 3 and 4 to 7) move their clocks in
  opposite directions. Below the power limit, one half swings by about ±7 MHz. The period is
  33.2 to 33.8 s on every GPU, kernel and load, and the phase is random from run to run. The
  coolant has no 33 s component, and the socket temperature's 0.03 C swing is too small to drive
  it. Its size is 0.06 to 0.21% of a power-bound GEMM's time, so a measurement should cover whole
  cycles.
- **The drift is the GPU heating itself, plus the coolant's wander.** `gemm_pb`'s socket rises by
  about 6 C in the first 60 s and its time by 0.8 to 0.9%, which the temperature predicts (0.18
  to 0.26% per degree). After that the coolant, which wanders by about ±0.5 C over minutes on all
  GPUs together whether loaded or not, adds up to about ±0.1%.

Details and figures: [stopping_method.md](stopping_method.md), stages 1 and 2.

## Still to establish

The experiments for these are in [experiments_todo.md](experiments_todo.md).

- What the one-time cost after idle (up to 23 to 48 us after 5 s) is, and why it falls before
  the first kernel for the 1 GiB read but between the first two for the shorter reads.
- Whether a compute-bound kernel below the power limit ramps like the 64 MiB read or like the
  GEMM, and whether a step from a lighter load to a power-bound one (not from idle) causes the
  same clock dip.
- What the firmware's 33 s cycle is for, and whether its amplitude (0.06 to 0.21% between
  sessions) can be predicted. When to stop timing a power-bound kernel is answered in
  [stopping_method.md](stopping_method.md).

## Reproducing

From `mre/` with `HIP_VISIBLE_DEVICES=<gpu>` on an idle GPU:

| Command | Time | Gives |
|---|---|---|
| `python idle_ramp.py` | 35 min | 1 GiB read, stamped 1 MiB read and GEMM, uninstrumented and traced (`results/idle_ramp/`) |
| `python idle_ramp.py --kernels read64rot --variants none trace_early` | 10 min | the 64 MiB read, and the trace started before the idle gap |
| `python idle_ramp.py --kernels read1g --variants trace_early` | 5 min | the 1 GiB read, trace started before the idle gap |
| `python recipe_check.py --warmup-ms 50 --min-graph-ms 4` | 1 min | the recipe on the GEMM (`results/recipe/`) |

The GEMMs load AITER's gfx950 kernel by path from `$AITER_REPO` (default `~/repos/aiter`, commit
`2273f00f72`).
