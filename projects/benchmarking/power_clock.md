# Power and clock

The third part of the study, after [kernel_timing.md](kernel_timing.md) (how to time) and
[cache_rotating_buffers.md](cache_rotating_buffers.md) (cache and memory). It covers what the
GPU's power management does to a timing: the transition out of idle, how much warm-up is
needed, the power limit from cold and after short gaps, and the long-run steady state. More
long-run results are in [timing_notes.md](timing_notes.md) ("Five minutes, five methods, five rounds").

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

## The power limit from cold and after short gaps (MI355X, against MI450X)

On MI450X a power-bound kernel that starts from low power runs above the limit for its first
tens of ms (TFLOPS +20 to 25%), and even a 1 ms gap brings that boost back. `mre/power_limit.py`
runs the same experiment here on `gemm_pb` (4096 x 4096 x 8192, 1,400 W limit):
- **cold:** runs of 300 s, each from a GPU cooled until its socket temperature stops falling,
  started from a known idle state (below): 3 from the deep state at about 500 MHz, 2 from the
  shallow state at 2,400 MHz.
- **gaps:** 30 s of `gemm_pb`, an idle gap of 0, 1, 2, 3, 4, 5, 6, 8, 10, 20, 50 or 100 ms, 1 s
  or 60 s, then 5 s more. 3 runs per gap, shuffled.
- **filled gaps:** the same, but the 50 ms gap is filled with a lighter load, the same kernel with
  32, 80 or 128 of its 256 tiles (650, 970 and 1,240 W). These keep the clock high (2,190 to
  2,400 MHz) while the power falls, which separates the two possible causes of the dip.

The 1 ms firmware sampler runs throughout. The GEMM is timed at 0.75 ms resolution, as graphs of 4
dispatches with an event after each (`results/stop/power_limit/summary.md`). The figures show:
- the 1 ms socket power (grey);
- the firmware's smoothed `SocketPower` (blue; a 0.99/0.01 per-tick average, about 100 ms, the
  value `amd-smi` shows);
- a 28 ms mean (red, to compare with the MI450X figure);
- the limit (dashed);
- black ticks where the firmware counts a tick at the PPT limit.

**Two idle states, and other processes wake the GPU.** With a process holding a context on the
GPU, the clock stays at 2,400 MHz for 5 s after the last work and then drops to 503 MHz (power
from about 280 to 216 W). `mre/idle_wake.py` (`results/stop/power_limit/wake/`) holds an idle GPU
in the deep state and tries each candidate cause on another GPU:
- **Wakes it:** a new process that initialises the GPU runtime, even with `HIP_VISIBLE_DEVICES`
  or `ROCR_VISIBLE_DEVICES` set to the other GPU (2 of 2 each, about 1.3 s after the process
  starts). A process with a GPU context exiting also wakes it.
- **Does not wake it:** importing torch, a GEMM running on the other GPU, and `amd-smi metric`
  on one or all GPUs (0 of 2 each).

After each wake the clock holds 2,400 MHz for 5 s again. So any job on the node that starts or
ends a process sets every GPU's idle state. That is why one of the first two cold runs began at
2,400 MHz: another job was starting a new process for each of its runs on another GPU. The
cold runs now wait inside the recording until the clock has read under 600 MHz for 1 s (deep),
or run an empty kernel 2 s before the start (shallow); the earlier two are in
`superseded_cold/`. With no process on the GPU, `amd-smi` reports 38 MHz. The November
`stop_cooldown.py` runs on another GPU read 1,407 MHz after 15 s of idle, so the states may
differ between GPUs or sessions.

![Cold starts from each idle state](mre/results/stop/power_limit/cold_zoom.png)

**The limiter engages within 1.4 to 2.2 ms of a cold start and stays on.** At that point the
smoothed power still reads 300 to 400 W, so the limiter acts on something close to the 1 ms
power, not on the 100 ms average. From then on every tick of the 300 s is at the limit.

**There is no boost; the start is slower instead.** From deep idle the first replay runs while the
clock climbs from 503 MHz, at 394 to 397 us per dispatch. After that both starts are the same:
the clock reaches 1.7 to 1.8 GHz, falls to 1,137 to 1,249 MHz at 4 to 6 ms, and climbs back to
about 1,650 MHz by 20 to 30 ms:

| From cold, against the steady state | 0 to 5 ms | 5 to 20 ms | 20 to 100 ms | 0.1 to 1 s | 1 to 10 s | 10 to 60 s | Time lost, first 100 ms |
|---|---|---|---|---|---|---|---|
| deep idle (3 runs) | -26 to -29% | -11 to -12% | +0.4 to +0.6% | +0.8 to +1.2% | +0.8% | +0.3% | 2.7 to 2.8 ms |
| shallow idle (2 runs) | -17 to -19% | -10 to -11% | +0.2 to +0.5% | +1.1% | +0.8% | +0.3% | 1.9 to 2.4 ms |

After 20 ms the cool GPU is faster than the hot steady state, and the difference closes over
minutes as the GPU heats (the drift, below).

**Over the limit only on a 1 ms scale.** In steady state about 52% of the 1 ms windows are above
1,400 W, the highest at 1,650 to 1,815 W. The means stay near the limit: the 28 ms mean reaches
at most 1,415 to 1,431 W (+1 to 2%), the 100 ms mean 1,409 W and the smoothed value 1,402 W. In the
first 20 ms from cold, single 1 ms windows reach at most 1,407 to 1,440 W. On MI450X the 28 ms
mean reached about 3,000 W against 2,500 W.

![The short gaps](mre/results/stop/power_limit/gap_zoom.png)

**After a gap: 1 ms is neutral, 2 ms or more costs time.** Mean of 3 runs, against the last
second before the gap:

| Gap | Clock at the start / lowest (MHz) | First replay (us per dispatch) | 0 to 5 ms | 5 to 20 ms | Time lost, first 100 ms |
|---|---|---|---|---|---|
| none | 1,671 / 1,561 | 189.6 | -0.5% | 0.0% | +0.08 ms |
| 1 ms | 1,852 / 1,530 | 172.7 | +1.9% | +0.4% | -0.14 ms |
| 2 ms | 2,003 / 1,434 | 172.4 | -0.9% | -1.4% | +0.36 ms |
| 3 ms | 2,032 / 1,405 | 172.4 | -3.3% | -4.0% | +1.03 ms |
| 4 ms | 1,873 / 1,324 | 172.4 | -4.1% | -4.2% | +0.88 ms |
| 5 ms | 1,986 / 1,319 | 171.7 | -7.4% | -5.7% | +1.44 ms |
| 6 ms | 1,967 / 1,251 | 171.8 | -8.7% | -8.0% | +1.88 ms |
| 8 ms | 1,964 / 1,163 | 171.9 | -13.5% | -9.0% | +2.36 ms |
| 10 ms | 1,861 / 1,139 | 171.8 | -13.9% | -8.6% | +2.33 ms |
| 20 ms | 2,005 / 1,105 | 178.7 | -17.4% | -10.7% | +2.74 ms |
| 50 ms to 1 s | 1,784 to 1,916 / 1,110 | 181 to 182 | -18 to -19% | -11% | +2.7 to +2.9 ms |
| 60 s (deep idle) | 1,662 / 1,147 | 349.4 | -26.0% | -11.2% | +2.86 ms |

- **1 ms:** the limiter stays on through the gap in 2 of 3 runs, and is off for one 1 ms window
  in the third. The clock rises to about 1,850 MHz, and the first replay (4 dispatches) is 7 to
  10% faster, with single 1 ms windows at up to 1,745 W. The 28 ms mean
  stays below the limit (at most 1,388 W), and by 3 ms the clock dips under its steady level.
  The net effect is within noise.
- **2 ms or more:** the boost lasts one replay. The firmware then pulls the clock down further
  the longer the gap, smoothly, with no step between 2 and 10 ms. It reaches about 1,100 MHz
  from 10 ms of idle on. The cost saturates at 20 ms of idle, at about what a cold start costs.
- **60 s:** the 100 ms cost is the same, but the cooler GPU then runs faster for seconds, so the
  first second gains about 5 ms overall.

**What sets the dip: the power over the last ~10 ms, not the clock.** The dip has two stages. In
the first 4 ms the limiter cuts its clock limit below the steady 1,680 MHz. From about 5 ms it
has raised the limit again (to 1,750 to 1,950 MHz), but the clock climbs back only about 25 MHz
per ms, with power 300 W under the limit. Both stages are deeper the lower the mean power was over
roughly the last 10 ms before the restart. They do not depend on the clock the restart starts at.

![The filled gaps](mre/results/stop/power_limit/fill_zoom.png)

The filled gaps separate the two causes. A 650 W load keeps the clock at 2,395 MHz, as high as
idle, yet the dip after it is about the size an idle gap of the same 10 ms mean power gives:

| Before the restart | Mean power, last 10 ms | Clock during the gap or fill | 0 to 5 ms | 5 to 20 ms | Time lost, first 100 ms |
|---|---|---|---|---|---|
| 50 ms of a 1,240 W load | 1,183 W | 2,191 MHz | -2.7% | -0.2% | +0.17 ms |
| 3 ms idle | 1,140 W | 1,903 MHz | -3.3% | -4.0% | +1.03 ms |
| 50 ms of a 970 W load | 966 W | 2,291 MHz | -4.6% | -3.3% | +0.65 ms |
| 5 ms idle | 961 W | 2,124 MHz | -7.4% | -5.7% | +1.44 ms |
| 50 ms of a 650 W load | 641 W | 2,395 MHz | -11.7% | -7.5% | +1.77 ms |
| 8 ms idle | 628 W | 2,255 MHz | -13.5% | -9.0% | +2.36 ms |
| 50 ms idle | 298 W | 2,380 MHz | -19.4% | -11.5% | +2.87 ms |

![What predicts the slowdown](mre/results/stop/power_limit/history.png)

Across all the runs (gaps up to 1 s, filled gaps, cold starts), a straight line in the mean power
over the last 10 ms explains 85 to 90% of the variance of each measure of the slowdown (R^2). The
last 5 ms explain 75 to 88%, the last 20 ms 68 to 83%, and the clock just before the restart 1 to
2%. At equal 10 ms means, a filled gap costs a little less than an idle one, which fits an average
that weights the most recent milliseconds more. The slowdown grows smoothly as that power falls,
about 1% over 5 to 20 ms per 100 W, with no sign of a threshold.

So the two machines behave in opposite ways. On MI450X a gap gives a boost of tens of ms above
the limit. On MI355X the limiter acts within about 2 ms, and a gap of 2 ms or more leaves the next
20 ms slower, by up to 26% after a long idle. For timing on MI355X, keep power-bound kernels back
to back (no host synchronisation between timed launches), or discard the first 20 ms after any
idle. [`mre/results/stop/power_limit/existing/`](mre/results/stop/power_limit/existing/) has the
same analysis of the earlier `stop_long.py` and `stop_cooldown.py` runs (4.5 ms graphs), which
agrees.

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
| `python power_limit.py` | 110 min | the power limit from cold (both idle states), after gaps and filled gaps (`results/stop/power_limit/`); `--calibrate` measures the light loads, `--summary` replots, `--existing` analyses the `stop_long` and `stop_cooldown` runs |
| `python idle_wake.py --ours 2 --other 7` | 2 min | what takes an idle GPU out of the deep idle state (`results/stop/power_limit/wake/`) |

The GEMMs load AITER's gfx950 kernel by path from `$AITER_REPO` (default `~/repos/aiter`, commit
`2273f00f72`).
