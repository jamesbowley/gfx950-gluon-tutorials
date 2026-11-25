# Measuring kernel time on MI350X

This is [kernel_timing.md](kernel_timing.md) run again on one MI350X (physical GPU 4), with the
same scripts and the same steps. Each section gives the MI350X result, with the MI355X value in
brackets where the two differ, and says where the conclusion changes. It does not. The method of
section 6 holds here within 0.42%.

What is different on this part:
- **The 1 GiB read is power-bound here.** At the 1,000 W limit it runs at 183 us (5.85 TB/s), against
  150 us (7.1 TB/s) on MI355X. Because of that, its time depends on how often the GPU idles: events
  around each kernel make each kernel faster (section 1).
- **Python launches cost more on this host,** for example 9.3 us per launch through Triton (7.2 us),
  while a C++ loop costs the same 2.6 us (2.5 us). So the plain loop of short kernels is slower still
  (section 2).
- **Short kernels take about 0.1 to 0.2 us longer back to back:** 1.67 us for the empty kernel
  (1.55 us), 2.91 us for the 1 MiB read (2.72 us). The cost of a graph replay is the same, 2.4 us.

Comparing absolute times between the two GPUs says little: [HANDOVER.md](HANDOVER.md) reports up
to 17% between GPUs of the same model. The comparisons that matter are between methods within one
run.

## 1. The 1 GiB read: five ways to time a long kernel

The same kernel as on MI355X, checked the same way (`mre/open_checks.py`,
`mre/results/mi350x/opening/checks/checks.json`):

- **It is power-bound.** It draws 982 W against the 1,000 W limit, and the power limiter is active
  in 59% of the 1 ms windows (`ppt_frac` 0.585). The compute clock averages 2,155 MHz (the slowest
  compute die 2,146 MHz), and the fabric clock 1,486 MHz against 1,500. An earlier run on another
  MI350X of this machine (amd-smi GPU 7) gave 987 W, `ppt_frac` 0.76. On MI355X the read drew
  1,152 W and the limiter was never active.
- **It always reads from HBM.** The L2 hit rate is 0.08%, L2 fetches exactly the kernel's 1 GiB
  from memory per dispatch, and the firmware's HBM bandwidth is 0.988 x bytes / time.
- **It reaches 5.85 TB/s, 73% of the 8 TB/s HBM peak** (7.1 TB/s, 89% on MI355X). A read with fewer
  programs stays under the limit up to about 4.65 TB/s (`mre/results/mi350x/bw_power/`;
  [cache_rotating_buffers.md](cache_rotating_buffers.md), section "MI350X").
- **It is long (183 us)**, so the cost of launching it from the host does not matter here.

The kernel is launched 1000 times in a plain Python loop and timed five ways. Each method runs
in its own process, 3 processes per method, in shuffled order, each starting after 2 s idle.

| Method | What it records |
|---|---|
| events around each kernel | `start.record(); kernel(); stop.record()` every iteration |
| events around each kernel, under rocprofv3 | the same, under `rocprofv3 --kernel-trace` |
| rocprofv3 trace, with events | the trace's kernel durations from that same run |
| rocprofv3 trace, no events | the loop with no events, under `rocprofv3 --kernel-trace` |
| one event pair | one `start`/`stop` pair around the whole loop, divided by 1000 |

![The same 1 GiB read timed five ways](mre/results/mi350x/opening/n1000/opening.png)

*Left: each iteration, as a rolling median with its middle 50%; dashed lines are the means.
Right: the distribution of all 3,000 iterations (bar: middle 50%, dot: median, tick: mean). The
diamond is the whole run: one event pair around the whole loop, divided by 1000.*

| Method | Per kernel, mean (range over 3 runs) | Whole run / 1000 (one event pair) |
|---|---|---|
| events around each kernel | 184.8 us (184.2 to 185.4) | 190.5 us |
| events around each kernel, under rocprofv3 | 186.8 us (186.7 to 186.9) | 192.4 us |
| rocprofv3 trace, with events | 182.0 us (181.9 to 182.2) | 192.4 us |
| rocprofv3 trace, no events | 184.0 us (183.6 to 184.4) | 184.0 us |
| one event pair | 183.4 us (183.3 to 183.6) | 183.4 us |

As on MI355X, the first iteration is launched but not timed. Its event pair reads 369 to 446 us,
while the trace shows that same first kernel taking 178 to 188 us (MI355X: 339 to 415 against 150
to 153 us). So it is again the first event record, not the kernel.

![The first 10 iterations of each method](mre/results/mi350x/opening/n1000/opening_first10.png)

*Iteration 0 (grey) is launched but not timed. Only the event methods read it high.*

- **Events around each kernel still read high, but by less:** 0.8 us (0.4%) against the trace
  without events and 1.4 us (0.8%) against the one event pair, or 2.7 us (1.5%) under rocprofv3
  (MI355X: 2.1 us, 1.4%, and 3.7 us, 2.5%).
- **The reason is that the kernel itself gets faster with events.** In the same traced run,
  the kernels last 182.0 us with events and 184.0 us without them. The events put a 10.0 us idle gap
  between kernels, so the GPU is idle about 5% of the time. A kernel at the power limit presumably
  runs faster after a short rest, which offsets part of what the events add. Power was not measured
  in these runs. On MI355X, which is not power-bound, the trace read the same with and without
  events (150.7 and 151.6 us).
- **So the other three methods agree less well here.** They span 2.0 us (1.1%), from 182.0 us
  (trace with events) to 184.0 us (trace without), which is more than one method varies between
  processes (0.3 to 0.8 us). The two methods that leave the GPU busy all the time agree with each
  other: the trace without events reads 184.0 us and the one event pair 183.4 us, 0.3% apart.
- **Events still slow the whole run,** by 7.1 us per iteration (190.5 against 183.4 us), and by
  8.4 us under rocprofv3 (MI355X: 8.5 and 9.1 us). The gap is 10.0 us per kernel with events and
  none without them, the same as on MI355X (figure below). Timing every kernel changes the workload
  being timed, and for a power-bound kernel it changes how fast the kernel runs.
- **The trace alone costs nothing.** With no events, each kernel's recorded start equals the
  previous kernel's end, and the trace's mean equals the whole run's event pair / 1000 (184.0 us
  both).
- **New on MI350X: a slowdown 10 to 25 ms into the loop.** In every method, iterations 50 to 150
  are 2 to 3% slower than iterations 300 to 1000 (trace without events: 188.5 to 189.4 against
  183.0 to 183.7 us). The slowest 25 iterations come 12 to 24 ms after the first kernel. This
  presumably shows the power limiter settling after the 2 s idle, which is a question for the
  power study ([power_clock.md](power_clock.md)). It is part of every mean above, and of the one
  event pair.

![Events insert a gap between kernels](mre/results/mi350x/opening/n1000/opening_gaps.png)

**For a long kernel, then,** the conclusion is the same as on MI355X: use one event pair around
the loop, or the rocprofv3 trace without events for per-iteration times. Events around each kernel
happen to come closer here, but only because the gaps they add make a power-bound kernel faster.
They are left out from here on.

## 2. The 1 MiB read: launch overhead

At 1 MiB the kernel takes about 3 us, and the picture falls apart, more than on MI355X.

![1 MiB read, plain loop](mre/results/mi350x/opening/1mib_n1000/opening.png)

The one event pair now reads 12.1 us per kernel, four times the kernel (MI355X: 9.4 us). The trace
reads 3.84 us per kernel, with 12.8 us gaps between kernels (median; MI355X: 2.95 and 11.0 us).
Grey is a kernel that does nothing, launched the same way: its trace reads 1.44 us and its one
event pair 9.2 us (MI355X: 1.3 and 7.7 us). As on MI355X, the event pair measures neither kernel.
The cause is **launch overhead**: when the kernel is shorter than the host's time to launch the
next one, the GPU finishes and waits, so the loop measures the host, not the GPU.

Kernels run one at a time are also slower here than back to back. The 1 MiB read traces at 3.84 us
in this loop, against 2.92 us back to back as a graph (section 3), 31% higher. On MI355X the
difference was 8% (2.95 against 2.72 us).

![Host time per launch](mre/results/mi350x/launcher/launch_latency.png)

The launch cost was measured the same way as on MI355X (`mre/launcher_test.py`,
`mre/results/mi350x/launcher/summary.md`). Each launcher runs a plain loop of 2000 launches after
200 untimed ones, 3 processes each, with and without rocprofv3.

| Launcher | Empty kernel | 1 MiB read | MI355X (empty, 1 MiB) |
|---|---|---|---|
| Triton `kernel[grid](...)` | 9.3 us | 11.4 us | 7.2, 8.9 us |
| the compiled kernel's `run()`, called directly | 4.8 us | 4.7 us | 3.6, 3.7 us |
| a C++ loop of `hipLaunchKernelGGL` | 2.6 us | 2.6 us | 2.5, 2.7 us |

The C++ loop costs the same on both machines. The Python launchers cost 27 to 33% more here
(empty kernel: 9.3 against 7.2 us, 4.8 against 3.6 us), so the difference is in the host
(2 x AMD EPYC 9965 here), not the GPU. rocprofv3 1.4.1 adds 5.6 to 7.7 us per launch (rocprofv3
1.3.2 on MI355X: 4.8 to 6.0 us), which is why the traced plain loop of the 1 MiB read takes 18.0 us
per iteration (MI355X: 15.2 us). A kernel shorter than its launch cost cannot be timed in a plain
loop.

## 3. Graphs

A graph takes the host out of the loop. The launches are captured once, and one replay call
submits them all, so the GPU runs them back to back. Events cannot be recorded inside a captured
graph on HIP, so only the one event pair and the trace remain. As with the plain loop, the first
replay is not timed. For the 1 MiB read it reads 3.08 to 3.11 us per kernel, against 2.92 us for
the timed replay. For the empty kernel it is 1.86 to 1.91 us against 1.67 us, and the 1 GiB read
shows no difference (182.8 to 183.4 us, against 181.9 to 182.9 us). MI355X shows the same pattern.

![1 MiB read, replayed as one graph](mre/results/mi350x/opening/1mib_n1000_graph/opening.png)

The one event pair now reads 2.92 us per kernel, the real back-to-back time (MI355X: 2.72 us). The
trace reads 4.32 us, 48% too high (MI355X: 4.28 us, 57%). For the empty kernel (grey) the trace
reads 4.11 us against 1.67 us (section 5).

For a long kernel the graph changes nothing that matters. The 1 GiB read as a graph reads
182.3 us (181.9 to 182.9), against 183.4 us (183.3 to 183.6) for one event pair around the plain
loop. That is 0.6% lower, slightly more than processes differ. `graph_size.py` gives 182.2 us for
the same graph (section 4), and the trace of the graph reads 182.7 us. Why the graph reads lower has
not been established. Launch cost does not matter at 183 us, so the difference is presumably in
the power state.

## 4. Graph overhead

Measured as on MI355X: the same 10,000 kernels of the 1 MiB read, captured as graphs of n kernels
and replayed 10,000 / n times inside one event pair (`mre/graph_size.py`,
`mre/results/mi350x/graph_size/summary.md`).

![Each graph replay costs about 2.4 us](mre/results/mi350x/graph_size/graph_overhead_1mib.png)

- **Each replay costs about 2.4 us, shared by the n kernels in it**, the same as on MI355X. Time
  per kernel falls from 5.30 us in graphs of one kernel to 2.91 us in graphs of 1000 and of
  10,000. It fits time per kernel = 2.91 us + (2.4 us per replay) / n. The cost is on the GPU:
  with all replays queued behind a blocking kernel, so the host is out of the way, the times are
  the same within 0.04 us.
- **The empty kernel's replay cost is 3.4 us** (blocked; MI355X 3.33 us). Its plain-loop fit gives
  4.65 us, but that number is wrong. With one kernel per graph, the host takes 6.3 us to enqueue
  each replay, longer than the 5.07 us the GPU needs for it. So that point measures the host (5.09
  to 6.94 us across processes).
- **So the 4 ms rule stands.** For the replay to add at most 0.1%, a graph needs 1000 times the
  largest replay cost measured: 3.4 ms, rounded up to **4 ms** of work per graph, which is 1,373
  kernels of the 1 MiB read (MI355X: 1,469).

## 5. The floor: the shortest kernel, and the shortest trace

Back to back, a kernel that does nothing takes 1.67 us as a graph (MI355X: 1.55 us). That is the
cost of a dispatch, and the shortest time any kernel in a stream can take. The trace reads 4.11 us
for the same kernel.

![Read kernel replayed as a graph: real time against the trace](mre/results/mi350x/opening/sweep_n1000/sweep_graph.png)

*One event pair around the replay / N (the real time) against the rocprofv3 trace's mean
duration. Each point is the mean of 3 processes, bars the range
(`mre/results/mi350x/opening/sweep_n1000/sweep.csv`).*

- **Up to 8 MiB the kernel does not get shorter.** It costs 1.8 to 2.0 us whatever it reads
  (MI355X: 1.7 to 1.9 us), because the dispatch dominates.
- **Back to back, the trace reads max(real time, about 4.3 to 4.5 us).** On MI355X it was about
  4.2 us. The trace reads 4.47 us at 32 MiB, where the kernel takes 3.84 us. From 36 MiB (4.5 us)
  on it is within 1.7% of the real time: 4.57 against 4.54 us at 36 MiB, 5.22 against 5.20 us at
  40 MiB, 9.03 against 8.98 us at 60 MiB. The largest difference is at 56 MiB (8.22 against
  8.08 us), where the real time itself ranged from 7.95 to 8.20 us between processes. Above the
  floor, the trace can be used as it is.
- **The floor comes from running back to back under the profiler.** The profiler adds work to each
  dispatch. The replay's host time is 4.3 us per kernel under it, against 1.8 us without it, for the
  empty kernel (1 MiB read: 4.5 against 3.1 us). With rocprofv3 1.4.1, kernels that run one at a
  time (a plain loop of reads up to 4 MiB) are traced at 2.0 to 3.0 us, so the floor is not a
  timestamp resolution limit. The floor depends on the tool and moved by a few tenths of a
  microsecond between rocprofv3 1.3.2 and 1.4.1.

## 6. The method

The method is the same as in [kernel_timing.md](kernel_timing.md):
`timing_common.graph_time(launch, min_graph_ms=4)`:

1. **Estimate the time per kernel, t,** from a graph of 5 launches (refined once with the real graph).
2. **Capture a graph of n = ceil(4 ms / t) launches**, at least one (a multiple of the number of
   rotating input sets).
3. **Replay it once, untimed**, then **replay it for at least 1 s inside one event pair**.
   Time per kernel = event pair / (n x replays).
4. **Use the trace only for per-kernel detail above about 4.6 us** on this part (4.3 us on MI355X),
   and **never put events around each kernel.**

Checked against the best values of section 4 (3 processes per kernel, each after 2 s idle, warm-up
50 ms; `mre/recipe_check.py`, `mre/results/mi350x/recipe/summary.md`):

| Kernel | Recipe | Best value | Difference | MI355X difference |
|---|---|---|---|---|
| empty | 1.673 us (n = 2,388) | 1.666 us | +0.42% | +0.33% |
| 1 MiB read | 2.904 us (n = 1,377) | 2.902 us | +0.07% | +0.05% |
| 1 GiB read | 182.64 us (n = 21) | 182.25 us | +0.22% | -0.02% |

The 1 GiB read's recipe value ranges from 182.3 to 183.2 us over the 3 processes, so +0.22% is
within the spread between processes. The recipe check also times the power-bound GEMM
(4096 x 4096 x 8192): 230.8 us (230.6 to 231.0), against 186.4 us on MI355X. It has no reference
here, because `idle_ramp.py` (the power study) has not been run on MI350X.

The time this gives is the time per kernel when kernels run back to back. A kernel launched on
its own, or after the GPU has been idle, can take longer ([power_clock.md](power_clock.md)). For
a power-bound kernel like this read, that difference is larger, as the gaps in section 1 show.

## Still to establish

- Why the first event record of a run takes about 370 to 450 us (350 to 415 us on MI355X).
- Whether the faster kernels with events (section 1) and the slowdown 10 to 25 ms into the loop
  come from the power limiter. Both need the firmware sampler running during the loop; this
  belongs to [power_clock.md](power_clock.md).
- Why the 1 GiB read reads 0.6% lower as a graph than in a plain loop (section 3).
- Why kernels run one at a time are 31% slower than back to back here (8% on MI355X; section 2).

## Reproducing

Measured on an MI350X (gfx950, 1,000 W limit), physical GPU 4 (amd-smi 4, PCI bus
`0000:86:00.0`), which is HIP device 5, on `gbt350-odcdh5-wbd2` (2 x AMD EPYC 9965, Linux
6.8.0-138). The software was Python 3.12.3, torch 2.14.0+rocm10.1.0 (HIP 7.16), Triton 3.9.0 (built
from `~/repos/triton`, commit `441eb1c63b`), rocprofv3 1.4.1, amd-smi 27.1.0, and amdgpu 6.16.6.

Setup that this machine needed:
- `pip3 install protobuf grpcio-tools scipy` (protobuf 7.36.2, scipy 1.18.1).
- Regenerate the Perfetto module, which is not committed: copy `perfetto_trace.proto` (here from
  `~/repos/rocm-systems/projects/rocprofiler-sdk/external/perfetto/protos/perfetto/trace/`) to
  `mre/timing_common/perfetto_proto/`, then run `python3 -m grpc_tools.protoc -I. --python_out=. perfetto_trace.proto`
  in that directory.

All commands run from `mre/` with `HIP_VISIBLE_DEVICES=5 MRE_RESULTS=$PWD/results/mi350x`, on an
idle GPU. `MRE_RESULTS` moves the output of `opening.py`, `size_sweep.py`, `graph_size.py` and
`recipe_check.py` from `results/` to `results/mi350x/`, so the MI355X results stay as they are.
The other two scripts take `--out`. Only `python3` is on the path here. Logs are in
`results/mi350x/logs/`.

| Step | Command | Time here | Result here |
|---|---|---|---|
| 1 | `python3 open_checks.py --out results/mi350x/opening/checks` | 15 s | 982 W, `ppt_frac` 0.585, L2 hit 0.08%, HBM 0.988x bytes / time |
| 2 | `python3 opening.py --n 1000 --kernel empty --launch graph` and `python3 opening.py --n 1000 --kernel empty` | 1.5 min | graph: one pair 1.67 us, trace 4.11 us; plain loop: 9.2 and 1.44 us |
| 3 | `python3 opening.py --n 1000` | 1 min | one pair 183.4 us, events 184.8 us, 10 us gaps with events |
| 4 | `python3 opening.py --n 1000 --mib 1 --show trace,loop --ref-empty` | 1 min | one pair 12.1 us, trace 3.84 us |
| 5 | `python3 opening.py --n 1000 --mib 1 --launch graph --ref-empty` | 0.5 min | one pair 2.92 us, trace 4.32 us |
| 6 | `python3 opening.py --n 1000 --launch graph` | 0.5 min | one pair 182.3 us, trace 182.7 us |
| 7 | `python3 launcher_test.py --out results/mi350x/launcher`, then the same with `--plot` for the figure | 1.5 min | 9.3, 4.8, 2.6 us per launch (empty) |
| 8 | `python3 graph_size.py --simple` | 10 min | 2.4 us per replay (1 MiB read) |
| 9 | `python3 size_sweep.py --n 1000` | 25 min | the figure of section 5 |
| 9b | `for m in 36 40 44 48 52 56 60; do python3 opening.py --n 1000 --mib $m --launch graph --grid-fit; done` then `python3 size_sweep.py --n 1000 --replot` | 3.5 min | trace within 1.7% of the real time from 36 MiB |
| 10 | `python3 recipe_check.py --warmup-ms 50 --min-graph-ms 4` | 1 min | within 0.42% |

The whole sequence took 45 minutes of GPU time. `launcher_test.py` draws `launch_latency.png` only
with `--plot`.
