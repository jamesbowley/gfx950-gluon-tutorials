---
blogpost: true
blog_title: "Ten Kernel Benchmarking Pitfalls on AMD Instinct GPUs: A Field Guide"
date: "DD Mon 2027"
author: "Author One, Author Two"
thumbnail: 'kernel-timing-thumbnail.png'
tags: "Performance, Benchmarking, Profiling, Optimization, Triton, Hardware"
category: "Software tools & optimizations"
target_audience: "GPU kernel developers, compiler engineers, and anyone writing or running a benchmark harness on AMD Instinct GPUs, including coding agents that tune kernels"
key_value_propositions: "Find the benchmarking pitfall behind a kernel timing that looks wrong, with what to change, how to check it, and the measured effect of each"
language: English
myst:
    html_meta:
        "author": "Author One, Author Two"
        "description lang=en": "Learn ten GPU kernel benchmarking pitfalls on AMD Instinct GPUs, how much each one changes a timing, and a check you can run for each."
        "keywords": "benchmarking, kernel timing, do_bench, do_bench_cudagraph, graph replay, rotating buffers, cache flush, power limit, clock, warm-up, rocprofv3, amd-smi, Triton, MI355X, MI450, ROCm"
        "vertical": "Developers, AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Inference, AI Training"
        "amd_blog_topic_categories": "Software & Ecosystem"
        "amd_blog_authors": "Author One, Author Two"
        "property=og:locale": "en_US"
---

<!---
Copyright (c) 2027 Advanced Micro Devices, Inc. (AMD)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
--->

# Ten Kernel Benchmarking Pitfalls on AMD Instinct GPUs: A Field Guide

<!-- Revised C, the field guide. IDs in comments are rows of outlines/claims_inventory.md. -->

On an AMD Instinct™ MI355X GPU, time one kernel with Triton's two timing functions and you get two
answers. `do_bench` reports **4% more time** than `do_bench_cudagraph` for a large matrix multiply
(GEMM), **29% more** for a GEMM with one short side, **37% more** for a 64 MiB memory read, and **244% more**, 3.4
times as long, for a 1 MiB read. The kernels, the GPU and the input data are the same in each pair
[[a]](#kt-c-endnote-a). Which time should you use? <!-- H10 -->

It depends on what you want to know. `do_bench` times each call on its own, after flushing the
cache. `do_bench_cudagraph` times many calls back to back, on inputs that are already in cache. A
benchmark does not measure "the" time of a kernel. It measures the kernel under the conditions the
benchmark creates.

This guide is for kernel developers, compiler engineers, and anyone who writes or runs a benchmark
harness, including coding agents that tune kernels. You need no hardware background. The GEMMs are
the kernels of
[From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html).
[Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
sets out the conditions for measuring the peak throughput of one GEMM; this guide varies the
conditions and measures what each one changes.

(kt-c-kernels-and-words)=

**The kernels.** Most results come from one of five kernels, named for what limits them. A GEMM is a
matrix multiply, written M×N×K; all of ours use FP16.

| Kernel | What it is | What limits it | Time per kernel on MI355X |
|---|---|---|---|
| 1 MiB read | reads 1 MiB from memory | *launch-bound*: it finishes before the host can launch the next kernel | about 2 µs |
| 64 MiB read | reads 64 MiB from memory | *memory-bound*: how fast memory delivers data | about 12 µs |
| Skinny GEMM | a 64×65536×8192 GEMM, one short side | *memory-bound*: its inputs are larger than the GPU's cache | about 200 µs |
| GEMM below the power limit | a 2048×2048×8192 GEMM | its own compute, with the GPU at its full clock | about 140 µs |
| Power-bound GEMM | a 4096×4096×8192 GEMM | *power-bound*: at full clock it would draw more than the GPU's power limit, so the GPU lowers its clock | 185 to 187 µs |

**Table 1. The five kernels, named for what limits them [[a]](#kt-c-endnote-a).**

**The words.**

- **Kernel, launch, host.** A kernel is a function that runs on the GPU; one run of it is a launch.
  The host is the CPU program that launches kernels.
- **Event pair.** Two timestamps that the host asks the GPU to record in its queue, one before the
  work and one after (`torch.cuda.Event`). The reported time is their difference.
- **Graph replay.** Record a sequence of launches once (`torch.cuda.CUDAGraph`), then submit the
  whole sequence with one host call, a replay. The GPU runs the launches back to back.
- **Rotating copies.** Several separately allocated copies of every input and output, used in turn,
  so a launch does not find its data in cache from the launch before.
- **Flush.** An extra kernel that reads or writes a large buffer to push other data out of the cache.
- **Clock.** How many cycles the GPU's compute logic runs each second, in MHz. The GPU changes it
  while it runs. The GPU has eight compute dies, each with its own clock; we quote the slowest
  die's unless we say "mean".
- **Power limit.** The most power the GPU may draw: 1,400 W on our MI355X system.
- **Cold, hot.** A cold GPU has been idle long enough to cool down; a hot one has been working.
- **Our reference.** Graph replay of at least 4 ms of launches, over rotating copies of random
  normal inputs, on a warmed-up GPU, timed by events around the replays and never around single
  launches. It is one chosen set of conditions, not the true time.

A method *reports* a time; a kernel *runs for* the interval between its own start and end
timestamps. Comparisons are written "X% less time than Y" or "X% more".


This guide lists ten ways those conditions go wrong on MI355X and MI450, each with what to do
instead, a check you can run, the reason, and what we measured. Figure 1 is the
map. It shows nine changes to a benchmark: the same change has a different size, and sometimes a
different sign, for each kind of kernel, and a power-bound kernel responds to eight of the nine.

```{figure} ./images/figure-1-effects-by-kernel.svg
:align: center
:alt: A grid of the change in measured time on MI355X for nine changes to a benchmark and four kinds of kernel. The launch-bound read changes by up to 300% with the timing method. The power-bound GEMM changes with nearly every condition, from 20% less time to 19% more.

**Figure 1. What changing one condition of a benchmark does to the measured time, by kind of kernel, with the pitfall that covers it. The launch-bound read changes most with the timer; the power-bound GEMM changes with nearly every condition [[a]](#kt-c-endnote-a).**
```

**Start with your symptom.**

| If you see this | Read |
|---|---|
| A short kernel reports several times its expected time | [1. Timing on the host](#kt-c-pitfall-1) |
| The time changes when you reuse buffers, or when you add or remove a cache flush | [2. One set of buffers](#kt-c-pitfall-2), [3. A flush before every call](#kt-c-pitfall-3) |
| The time changes with the input data, or between the first seconds and later | [4. Unrealistic inputs](#kt-c-pitfall-4), [5. Timing before the GPU has settled](#kt-c-pitfall-5) |
| The profiler and the benchmark disagree | [6. A profiler attached](#kt-c-pitfall-6) |
| The same benchmark gives another number on another GPU, or after a restart | [7. Another GPU or allocation](#kt-c-pitfall-7) |
| A clock cap, a peak-throughput figure, or a stripped-down kernel changes your conclusion | [8. Holding the clock](#kt-c-pitfall-8), [9. The peak at the maximum clock](#kt-c-pitfall-9), [10. A stripped kernel](#kt-c-pitfall-10) |
| Spacing out the launches changes the time | [The boost after idle time](#kt-c-boost) |
| The benchmark repeats, but the model behaves differently | [Repeatable or representative](#kt-c-choose) |

## Seven ways to time a kernel

Figure 2 sets Triton's two functions beside five other common methods, which Table
2 describes. For the 1 MiB read, the longest reported time is 564% above the shortest, 6.6
times as long. For the power-bound GEMM, the seven methods agree within 6% [[a]](#kt-c-endnote-a).

| Method | Where the timer starts and stops | What it does to the inputs |
|---|---|---|
| `do_bench` | around each call | one set of inputs; before every call, a separate kernel writes zeros over a 256 MiB buffer to flush the cache |
| `do_bench_cudagraph` | around each replay of a graph of *n* calls, divided by *n* | one set of inputs; no flush |
| `do_bench_proton` | each kernel's own start and end timestamps, read through Triton's profiler | the same as `do_bench` |
| Event pair per kernel | around each call | one set of inputs; no flush |
| Event pair per loop | around a plain loop of calls, divided by the number of calls | one set of inputs; no flush |
| `rocprofv3` kernel trace | each kernel's own start and end timestamps, recorded by the GPU, in a plain loop | one set of inputs; no flush |
| Graph replay over rotating copies (our reference) | around many replays of a graph of at least 4 ms, divided by the number of launches | rotating copies of every input and output; no flush |

**Table 2. The seven methods of Figure 2.**

Triton's autotuner times every configuration with `do_bench` unless you pass another function
through its `do_bench=` argument, so the timing method can change which configuration it selects.


```{figure} ./images/figure-2-methods.svg
:align: center
:alt: Bars of the time per kernel that seven timing methods report for four kernels on MI355X. The reported times differ by 564% for the 1 MiB read, 37% for the 64 MiB read, 29% for the skinny GEMM and 6% for the power-bound GEMM.

**Figure 2. Seven ways to time the same kernel. They agree within 6% on the 185 µs GEMM and differ by a factor of 6.6 on the 2 µs read [[a]](#kt-c-endnote-a).**
```
<!-- H10 -->

(kt-c-harness)=

The reference fits in a few lines of PyTorch. This is condensed from the harness behind the numbers
in this post; choosing `n` so that one replay spans at least 4 ms, and the warm-up, are left out.

```python
import torch

def build_graph(launchers, n):
    """Record n launches. `launchers` holds one callable per rotating copy."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(torch.cuda.Stream()), torch.cuda.graph(graph):
        for i in range(n):
            launchers[i % len(launchers)]()
    torch.cuda.synchronize()
    return graph

def time_per_kernel(graph, n, replays):
    """One event pair around all the replays. Returns microseconds per kernel."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1e3 / (replays * n)
```

Each entry of `launchers` is a function that launches the kernel on one copy of the inputs and
outputs, for example `lambda: gemm(a, b, c)`. The host makes one call per replay, and the two
events bracket everything.


## Why the clock keeps coming up

Six of the ten pitfalls act through the GPU's clock, so it is worth two minutes before the list.

A GPU does not run at one speed. Its compute logic runs at a clock that the GPU sets from moment to
moment, up to about 2,400 MHz on MI355X, so that the chip stays within its power limit and its
temperature limits [[a]](#kt-c-endnote-a). A kernel's time is the work it does, counted in clock cycles, divided by
that clock:

```text
time = cycles / clock          # for example, 300,000 cycles / 1,500 MHz = 200 µs
```

We don't count cycles directly. We compute them as the measured time multiplied by the measured
clock. The count is not quite fixed: at high clocks the same instructions need more cycles (9.5%
more at 2,182 MHz than at 1,589 MHz for one GEMM [[a]](#kt-c-endnote-a)), so a time can be converted from one clock to
another only when the two are a few percent apart. Three things change the clock:

- **The power limit.** A *power-bound* kernel would draw more than the limit at full clock, so the
  GPU lowers the clock until it fits. Anything that makes the kernel draw less raises its clock:
  input data in which fewer bits change, fewer instructions, a lighter neighbor, an idle gap. A
  kernel *below the power limit* is already near full clock: zero-filled inputs reduce its time by
  3.1%, against 20% for the power-bound GEMM [[a]](#kt-c-endnote-a). The limit is shared, too: on MI450, the GEMM
  below the power limit reports 2.8% more time straight after a power-bound GEMM, because together
  they reach it [[b]](#kt-c-endnote-b). <!-- N2, I1, I1b -->
- **Heat.** A hotter chip runs at a lower clock, even below the power limit. On MI450, a flush
  kernel before every launch heats the chip, and the GEMM below the power limit reports 3.6% more
  time [[b]](#kt-c-endnote-b). <!-- F2 -->
- **History.** What the GPU allows next depends on the power it drew a moment ago.
  [The boost after idle time](#kt-c-boost) covers this.


(kt-c-check-clock)=

**Check: report the clock.** While the kernel runs back to back for a few seconds, run
`amd-smi metric -g <gpu> --clock` a few times. It prints eight clocks, `gfx_0` to `gfx_7`, one for
each compute die. Use the lowest: a kernel with work on every die ends when its slowest die
finishes. Checked against counters read inside the kernel, the lowest reading is within 0.3% of the
kernel's own clock for a kernel below the power limit, and 1.5 to 2% too high for a kernel at it.
With idle gaps or another kernel in the sampling window, it is the clock of whatever ran, and read
35 to 44% too high [[c]](#kt-c-endnote-c). Report the clock with the time, and report both clocks when two versions
ran more than 1% apart.

```{note}
With amdgpu 6.19.14 and AMD SMI 26.5.0 [[c]](#kt-c-endnote-c), `amd-smi metric` did not disturb running work in 10 of
10 trials. With the older driver of [[a]](#kt-c-endnote-a) (amdgpu 6.16.6) it paused the work on every busy GPU of
the node, so there, read the clock in a separate run of the same kernel.
```

<!-- K4, C5, C6, O1 -->

## Part 1: Pitfalls in running the benchmark

(kt-c-pitfall-1)=

### 1. Timing on the host: a plain loop, or a timer around each call

**Symptom.** A short kernel reports several times the time it runs for.

**Do this.** Replay the kernels as a graph of at least 4 ms of work, inside one event pair
([the listing above](#kt-c-harness)).

(kt-c-check-empty)=

**Check: the empty kernel.** Time a kernel whose body is empty with your harness. The result should be
within 10% of the back-to-back floor, which is the smallest time per kernel you can reach by making
the graph longer: 1.55 µs on MI355X and 1.24 µs on MI450. Our graph replay reports 1.56 µs. A plain
loop reports 9.3 µs and fails [[a]](#kt-c-endnote-a), [[b]](#kt-c-endnote-b). <!-- K1, T4, T6 -->

**Why.** The host needs longer to launch a kernel than a short kernel needs to run: we measured
2.5 µs per launch from C++ and 7.2 µs through Triton [[a]](#kt-c-endnote-a). So the GPU finishes, waits for the next
launch, and a timer on the host counts the wait (Figure 3). A graph removes the wait,
because one host call launches the whole sequence. <!-- T2 -->

```{figure} ./images/figure-3-loop-vs-graph.svg
:align: center
:alt: Two timelines of the same 180 microseconds. In a plain loop each host call launches one short kernel, and the GPU is idle between kernels. In graph replay each host call launches sixteen kernels that run back to back.

**Figure 3. In a plain loop the GPU is idle most of the time, waiting for the host. In a graph, the kernels run back to back. These are `rocprofv3 --sys-trace` excerpts of the 1 MiB read; tracing stretches the host calls, to a kernel every 14.3 µs here against 8.93 µs untraced [[a]](#kt-c-endnote-a).**
```

**What we measured.**

- One event pair around a plain loop reports 8.93 µs per kernel for the 1 MiB read. By its own
  start and end timestamps, from a kernel trace of that loop, the kernel runs for 2.65 µs. Back to
  back, our reference reports 2.23 µs per kernel [[a]](#kt-c-endnote-a).
- A timer around each call adds more. On the same cached inputs, an event pair per kernel reports 12.52 µs
  for the 64 MiB read, and one event pair around the whole loop reports 10.57 µs: each timed call
  carries about 2 µs that is not the kernel. `do_bench`, which also times each call, reports 23%
  more time than our reference for this read, and 26% more with its flush replaced by a read [[a]](#kt-c-endnote-a).
- Per-kernel times also hide the gaps: with an event pair around every kernel, the whole loop runs
  for 3 to 43% longer than its per-kernel times add up to, most for the two reads [[a]](#kt-c-endnote-a).
- A graph replay adds 2.4 to 3.3 µs of GPU time, which is under 0.1% of 4 ms [[a]](#kt-c-endnote-a).
<!-- H10, F1b, T5, T8 -->

**On MI450.** A plain loop reports 9.67 µs per kernel for a 1 MiB read against 1.58 µs as a graph.
For kernels of 12 µs and longer, one event pair around a loop and one around a graph agree within
0.1% [[b]](#kt-c-endnote-b). <!-- T6 -->

(kt-c-pitfall-2)=

### 2. Reusing one set of buffers

**Symptom.** The kernel reports less time than it will in a workload, where its data is not already
in cache.

**Do this.** Rotate through several copies of every tensor, outputs included: enough that 512 MiB
of other data passes between two uses of the same copy on MI355X (384 MiB on MI450), and at least 8.
The 512 MiB is twice the size of the largest cache, because data that has been read more than once
stays cached through about that much other traffic.

```text
copies = max(8, ceil(512 MiB / tensor size) + 1)        # 9 copies of a 64 MiB tensor
```

On MI355X, also read 256 MiB once after filling the copies and before timing.

(kt-c-check-cached)=

**Check: a cached run.** For a kernel whose inputs fit in the cache, time it on one set of buffers
on purpose. It should report less time than your harness does. No public counter told a cached run
from an uncached one on MI355X, so this is a timing check. <!-- K2 -->

(kt-c-check-copies)=

**Check: twice the copies.** Double the number of copies and time again. The result should change by
less than 0.5%. <!-- K3 -->

**Why.** From the second launch on, one set of buffers is read from cache instead of memory
(Figure 4). A power-bound kernel gains in a second way: it reads less from memory, memory
draws less power, and more of the power limit is left for compute, so its clock rises.

```{figure} ./images/figure-4-cache-state.svg
:align: center
:alt: Bars of the change in reported time on MI355X. One set of buffers reports 5 to 10% less time than rotating copies. A writing flush before every call reports 21% more for the skinny GEMM. Loads with the .cg cache modifier report 3.2% more time with rotating copies and 6.4% less with do_bench.

**Figure 4. Reusing one set of buffers reports less time than rotating copies (pitfall 2). A writing flush before every call reports more, and it can turn a 3.2% loss into a 6.4% gain (pitfall 3) [[a]](#kt-c-endnote-a).**
```

**What we measured.**

- One set of buffers instead of rotating copies reduces the reported time by 9.9% for the 64 MiB
  read, 9.4% for the GEMM below the power limit and 5.3% for the power-bound GEMM [[a]](#kt-c-endnote-a).
- It only helps when the inputs fit in the cache. Skinny GEMMs with small inputs (K from 256 to
  2,048) report 23 to 34% less time on one set; the skinny GEMM of this guide, whose inputs are
  larger than the cache, reports the same time in a plain loop on one set as our reference does,
  within 0.3% [[a]](#kt-c-endnote-a).
- The power-bound GEMM needs the same cycles on one set, within 0.2%. Its memory power falls from
  113 to 56 W, and its clock rises from 1,609 to 1,695 MHz [[a]](#kt-c-endnote-a).
- Why at least 8: where each copy lands in memory changes the result, and we do not know why. Single
  sets of identical data report times up to 1.65% apart for a GEMM; 8 copies reduce that to about
  0.2% [[a]](#kt-c-endnote-a).
- Why the one read: data just written is written back to memory while the next kernels run, so the
  first 256 MiB of reads after filling the copies run for 1.5 to 1.9 times as long as later ones
  [[a]](#kt-c-endnote-a). On another GPU, check whether the first launches after filling run for longer.
<!-- R1, R1a, R3, R4, R5, A2 -->

(kt-c-pitfall-3)=

### 3. A flush before every call

**Symptom.** The kernel reports more time than with rotating copies, or a cache-related tuning
choice wins that should lose.

**Do this.** Rotate copies instead of flushing before each call. The same goes for the kernel's
code: to measure what it adds when the code is not already cached, time the kernel among its real
neighbors, not after a flush.

**Check.** The two checks of pitfall 2.

**Why.** A flush is a kernel too. A flush that writes leaves its written data waiting in the cache.
The timed kernel's own data then pushes it out, and the write-back to memory happens inside the
timed kernel, which is charged for work the flush started.

**What we measured.**

- `do_bench` writes 256 MiB of zeros before every call. For the skinny GEMM it reports 21% more
  time than our reference; with the flush replaced by a 512 MiB read, 0.9% more; with no flush,
  0.5% more. `do_bench_proton` uses the same flush and reports 19% more [[a]](#kt-c-endnote-a).
- It can reverse a tuning decision. Triton's `.cg` cache modifier marks loads that keep less of
  what they read in the cache, so they push out less of the flush's data. For a 512×32768×8192
  GEMM, `.cg` loads report 3.2% *more* time than default loads with rotating copies, and 6.4%
  *less* with `do_bench` (4.9 to 8.8% less in three processes) [[a]](#kt-c-endnote-a).
- Skipping the flush is not enough. `do_bench_cudagraph` has no flush but reuses one set of inputs,
  and reports 10% less time than our reference for the 64 MiB read [[a]](#kt-c-endnote-a).
<!-- F1a, H8, F7, F1c -->

**On MI450.** On the pre-release hardware we tested, data written a whole cache line at a time does
not stay in the cache as changed data, so after `do_bench`'s flush the inputs are still cached, as
with no flush [[b]](#kt-c-endnote-b). <!-- F5 -->

(kt-c-pitfall-4)=

### 4. Unrealistic input data

**Symptom.** A power-bound kernel reports less time on zeros, ones, or unfilled buffers than on
real data.

**Do this.** Use input data with the statistics of the real workload. Random normal is a reasonable
default for activations.

**Check.** [Report the clock](#kt-c-check-clock). On MI355X, the power-bound GEMM's lowest clock is
about 590 MHz higher with zeros than with random normal inputs [[a]](#kt-c-endnote-a).

**Why.** The instructions are identical. With zeros, fewer bits change from one operation to the
next, the kernel draws less power, and the GPU runs it at a higher clock (Figure 5).

```{figure} ./images/figure-5-clock-and-zeros.svg
:align: center
:alt: Time per kernel against the clock reached, for one power-bound GEMM on MI355X. Random normal inputs report 187.2 microseconds at 1,589 MHz and zeros 149.2 microseconds at 2,182 MHz. Under clock caps both inputs lie on one curve of equal work.

**Figure 5. Zeros do not remove any instructions. They let the GPU run at a higher clock. Where the two inputs reach the same clock they report the same time, but one clock cap does not bring them to the same clock (pitfall 8) [[a]](#kt-c-endnote-a).**
```

**What we measured.**

- With all-zero inputs, the power-bound GEMM reports 20% less time than with random normal inputs:
  149.2 µs at 2,182 MHz against 187.2 µs at 1,589 MHz. At the higher clock the same instructions
  need 9.5% more cycles, which is why the time falls by 20% and not by more [[a]](#kt-c-endnote-a).
- The skinny GEMM, which is memory-bound, changes by at most 0.41% with any fill. The GEMM below
  the power limit reports 3.1% less time with zeros [[a]](#kt-c-endnote-a).
- The `trig_float` pattern of the Max-FLOPs post reports a time within 0.83% of random normal for
  the power-bound GEMM [[a]](#kt-c-endnote-a).
<!-- I1, I1b -->

**On MI450.** Zeros reduce the power-bound GEMM's time by 33%. Weight-like data (random normal
scaled by 0.02) is within 0.8% of random normal, and uniform data between −3 and 3 reports 1.4%
more time [[b]](#kt-c-endnote-b). <!-- I2 -->

(kt-c-pitfall-5)=

### 5. Timing before the GPU has settled

**Symptom.** A short run and a long run of the same benchmark disagree, or the result depends on
what the GPU did just before.

**Do this.** Start every measurement from the same state. Discard a warm-up, then measure until two
consecutive windows agree.

(kt-c-check-settled)=

**Check: two windows.** Two consecutive measurement windows should agree within your accuracy
target, for example 0.25% for a reference number. <!-- K7 -->

**Why.** A GPU that has just started working is not in the state it will be in a minute later, and
Figure 6 shows two time scales. In the first 0.1 s the clock is still finding its
level. After that the kernel's time drifts toward its settled level over tens of seconds, as the
chip heats.

```{figure} ./images/figure-6-warmup-from-cold.svg
:align: center
:alt: Time per kernel against each run's settled level for a power-bound GEMM started on a cold GPU. In the first 0.1 s, MI355X runs up to 40% above its settled level and MI450 about 21% below. Both then approach their settled levels over tens of seconds.

**Figure 6. In the first 0.1 s the clock is still finding its level. After that the kernel's time approaches its settled level over tens of seconds as the GPU heats. A short measurement reports one point on this curve [[a]](#kt-c-endnote-a), [[b]](#kt-c-endnote-b).**
```

**What we measured.**

- The power-bound GEMM's time rises by 0.8 to 0.9% over the first 60 s as the chip heats, so a
  short run from a cold MI355X reports less time than the settled level, the mean of the run's last
  minute. After a 0.5 s warm-up, a 2 s measurement reports 1.15% less on average, and differs by up
  to 1.4% [[a]](#kt-c-endnote-a).
- The same measurement differs by up to 1.15% for the 64 MiB read and 0.23% for the GEMM below the
  power limit [[a]](#kt-c-endnote-a).
- The starting state matters as much as the length. With 2 s discarded and 10 s measured, a run
  queued straight behind other heavy work is within 0.13% of its settled level. After 60 s of idle
  it reports 0.6 to 0.9% less, as much as from cold [[a]](#kt-c-endnote-a).
- MI355X's clock cycles about every 33 s, which changes the power-bound GEMM's time by 0.06 to
  0.21% [[a]](#kt-c-endnote-a).
- Our reference uses windows of 10 s, or 33 s for a power-bound kernel so that each covers a whole
  cycle, and stops when two agree within 0.25%. From a cold start that is within 0.34% of the
  settled level, for 74 s of GPU time instead of 2 s [[a]](#kt-c-endnote-a).
<!-- S1, S2, S3, S6, W2 -->

**On MI450.** The same two time scales appear, with no slow cycle. In four cold starts, the
power-bound GEMM was within 0.25% of its settled level after 16 to 32 s. A 20 s warm-up and a 5 s
measurement reported 0.17 to 0.27% less time than the settled level in every start [[b]](#kt-c-endnote-b). Use the
same check, and measure the window lengths on your own GPU. <!-- S4, S5 -->

(kt-c-pitfall-6)=

### 6. Timing with a profiler attached

**Symptom.** The profiler's kernel time is shorter than the benchmark's, while the profiled run as
a whole is longer.

**Do this.** Take times from a run with no profiler attached. Use counters for counts, never for
time. Back to back, the kernel trace reports at least about 4.2 µs per kernel, so in a graph use it
only for kernels that run for longer than about 5 µs [[a]](#kt-c-endnote-a). <!-- T4 -->

(kt-c-check-tool)=

**Check: with and without the tool.** Measure the wall time of the timed region with the tool and
without it. The two should agree within 1%.

**Why.** `rocprofv3` can record each kernel's start and end (a kernel trace), read hardware counters
for each kernel (counter collection, `--pmc`), or record the instructions of a few launches (a
thread trace). Counter collection adds idle time of its own: 41 to 78 µs after every kernel on
MI355X. After idle time a power-bound kernel runs at a higher clock, so the tool times a different
run from the one you care about [[a]](#kt-c-endnote-a).

**What we measured.**

| Tool | GPU | Kernel | The tool's time, against no tool | The whole run, against no tool |
|---|---|---|---|---|
| Counter collection | MI355X | power-bound GEMM | 8.6 to 10.3% less | 1.14 to 1.29 times as long |
| Counter collection | MI355X | GEMM below the power limit | within 0.4% | 1.29 to 1.54 times as long |
| Counter collection | MI355X | 64 MiB read | 3.7 to 4.0% more | 4.6 to 7.6 times as long |
| Counter collection | MI450 | power-bound GEMM | 15 to 16% less | 1.9 to 3.0 times as long |
| Thread trace of three launches, with the kernel trace | MI450 | power-bound GEMM | 1.5% less | 1.01 times as long |

**Table 3. What a profiler does to the time it reports and to the run [[a]](#kt-c-endnote-a), [[b]](#kt-c-endnote-b).**
<!-- P1, P1b, P2 -->


```{note}
`do_bench_proton` reads each kernel's own timestamps, so it leaves out the launch gaps that `do_bench`
counts, but it keeps the flush. On AMD GPUs it needs `ROCR_VISIBLE_DEVICES` rather than
`HIP_VISIBLE_DEVICES`, and a Proton session started before the first GPU call. It lengthens other
short kernels in its process, so time nothing else there [[a]](#kt-c-endnote-a).
```
<!-- H8, H9 -->


(kt-c-pitfall-7)=

### 7. Comparing across GPUs, or on one fixed allocation

**Symptom.** Version 2 beats version 1 on one GPU and loses on another, or the ranking changes
after a restart.

**Do this.** Compare two versions on the same GPU, each over many separately allocated copies, and
name the GPU. Don't start other GPU processes on the node while you time.

**Check.** Record the GPU's PCI address with every result; both versions should have the same one.
Then run [twice the copies](#kt-c-check-copies).

**Why.** Each GPU has its own power and temperature, and where a buffer lands in memory changes the
time of the kernel that reads it.

**What we measured.** Another GPU of the same node changes the power-bound GEMM's time by 2.2%, and
a new allocation of the same data by up to 1.65%, against a standard deviation of 0.08 to 0.09% for
the same GPU and memory [[a]](#kt-c-endnote-a). [Table 6](#kt-c-choose) has the rest, for both GPUs.
<!-- A1, A2, X1 -->

```{admonition} Key takeaways, Part 1
- Replay a graph of at least 4 ms over rotating copies of every tensor, with realistic input data, from a settled GPU, with no profiler attached.
- Check the empty-kernel floor, the number of copies and two consecutive windows before you trust a small difference between two versions.
```

## Part 2: Pitfalls in reading the result

The three pitfalls of this part come down to one question: will this kernel, with this data, ever
run for real? If it will, the clock the GPU gives it is part of its performance, so leave the clock
alone. If it won't, the clock it gets is one the real kernel never will, so bring it to the real
kernel's clock before you compare.

The runs of pitfalls 8 and 10 used newer driver and firmware than the rest of the guide [[c]](#kt-c-endnote-c). On
that software the power-bound GEMM reports about 221 µs, not 185 to 187 µs, so compare those
numbers only with each other.

(kt-c-pitfall-8)=

### 8. Holding or capping the clock of a kernel you will run

**Symptom.** With the clock capped "for repeatability", the difference between two inputs or two
versions shrinks, or changes from run to run, and in use it is larger.

**Do this.** Time a kernel you will run at the default clock, with the data it will get, and report
the clock with the time.

**Check.** [Report the clock](#kt-c-check-clock), and record the clock the kernel reached, not the
cap.

**Why.** Holding the clock removes the part of a kernel's performance that comes from the power it
draws. A clock cap also only limits the clock: the kernel settles somewhere below it, by an amount
that depends on the kernel, and we have not found why.

**What we measured.**

| Input to the power-bound GEMM | Clock at the default setting | Time per kernel | Cycles (time × clock) |
|---|---|---|---|
| Random normal | 1,348 MHz | 221.5 µs | 298,500 |
| After a ReLU, which sets the negative half to zero | 1,725 MHz | 174.5 µs | 301,000 |
| 0 or 1 at random | 2,070 MHz | 153.9 µs | 318,700 |

**Table 4. One kernel, three inputs, at the default clock. Cycles are computed from unrounded values [[c]](#kt-c-endnote-c).**

- At their default clocks, post-ReLU data reports 21% less time than random normal. A model could
  produce both inputs, so the 21% is real: it is the time you get in use [[c]](#kt-c-endnote-c).
- At the same clock they report the same time. Under a 1,680 MHz cap the post-ReLU run reached
  1,355 MHz and reported 218.5 µs, within 1.3% of random normal's 221.5 µs at its default 1,348 MHz
  [[c]](#kt-c-endnote-c).
- One cap does not bring two inputs to the same clock. On the older software, zeros still report 10
  to 14% less time than random normal under caps of 1,400, 1,670 and 2,000 MHz, and 0 to 4% less
  under a 1,700 MHz cap [[a]](#kt-c-endnote-a).
- A time cannot be converted from one clock to another that is more than a few percent away. At
  2,070 MHz the 0-or-1 input needs 6.8% more cycles than random normal for the same instructions
  [[c]](#kt-c-endnote-c). A likely reason is memory, which speeds up less than the compute clock does; we have not
  confirmed it with a trace.
- A cap is not a lock. On the older software [[a]](#kt-c-endnote-a), where this GEMM's default clock is 1,591 MHz, a
  1,670 MHz cap brings it to 1,345 MHz and 18.6 to 18.7% more time. The GEMM below the power limit
  reports 33 to 35% more time under that cap, and the 64 MiB read 6% more [[a]](#kt-c-endnote-a).
<!-- C9, L1 -->

(kt-c-pitfall-9)=

### 9. Measuring against the peak at the maximum clock

**Symptom.** A kernel reaches a low share of the hardware's peak throughput.

**Do this.** Compute the peak, the most the GPU's arithmetic units can do, at the clock the kernel
ran at. The peak scales with the clock: peak at a clock = peak at the maximum clock × clock ÷
maximum clock.

**Check.** [Report the clock](#kt-c-check-clock), and use that clock for the peak.

**Why.** A power-bound kernel does not run at the GPU's maximum clock, so a peak computed there is
one the kernel cannot reach.

**What we measured.** The power-bound GEMM reaches 58% of the peak computed at the GPU's maximum
clock of 2,400 MHz, and 88% of the peak at the 1,583 MHz it ran at (58% × 2,400 ÷ 1,583) [[a]](#kt-c-endnote-a).
<!-- Q1 -->

(kt-c-pitfall-10)=

### 10. Trusting a stripped kernel at its own clock

**Symptom.** Deleting some instructions makes the kernel report less time, and you take the
difference as the time they account for, or the stripped kernel's throughput as a ceiling.

**Do this.** Run the stripped kernel under a clock cap (we set it with `amd-smi set -L`, see [[c]](#kt-c-endnote-c)),
chosen so that the kernel reaches within a few percent of the real kernel's clock. Read the clock it
reached, scale its time, and compare there:

```text
scaled time = time under the cap × clock reached ÷ real kernel's clock
```

**Check.** [Report the clock](#kt-c-check-clock) of both kernels. If the stripped kernel's is higher,
its time is not comparable yet.

**Why.** The stripped kernel computes wrong results, so it will never run for real. It also draws
less power, so the GPU runs it at a higher clock than the real kernel ever gets
(Figure 7).

```{figure} ./images/figure-7-stripped-kernel.svg
:align: center
:alt: Bars of time per kernel for a power-bound GEMM and two versions with every load deleted. At their own clocks the stripped kernels report 14 to 30% less time than the real kernel. Scaled to the real kernel's clock, both report 3.4% less.

**Figure 7. At its own clock a stripped kernel reports 19% less time than the real kernel, or 14 to 30% less when it is fed stale values. At the real kernel's clock both versions report about 3% less [[c]](#kt-c-endnote-c).**
```

**What we measured.**

- With every load from memory deleted and random values to multiply, the stripped kernel reports
  18.8% less time than the real kernel at its own clock (181.1 against 223.0 µs), and 3.4% less at
  the real kernel's clock (215.5 µs). The loads account for about 3% of the time; the rest was the
  clock [[c]](#kt-c-endnote-c).
- Fed whatever the previous kernel left behind, its time at its own clock depends on that kernel:
  190.5 µs after a GEMM on random normal data, 155.3 µs after one on post-ReLU data. At the real
  kernel's clock it also reports 3.4% less [[c]](#kt-c-endnote-c).
- Scaling is safe here because the capped clock and the real kernel's clock are about 2% apart. As
  a like-for-like check, under the same cap the stripped kernels need 2.6% fewer cycles [[c]](#kt-c-endnote-c).
- A ceiling needs the same step: 1,518 TFLOPS at the stripped kernel's own clock is 1,275 TFLOPS at
  the real kernel's, and the real kernel's 1,232 TFLOPS is 97% of that [[c]](#kt-c-endnote-c).
- On the older software, deleting only the main loop's loads reduces the measured time by 12.8% for
  the power-bound GEMM, mostly through the clock, and by 8.3% for the GEMM below the power limit,
  mostly through 6.9% fewer cycles [[a]](#kt-c-endnote-a).
<!-- C9, D1 -->

**On MI450.** Deleting the main loop's loads reduces the power-bound GEMM's time by 13.5%, of which
4.1% is less work and the rest a higher clock. Check what else a cap changes: a second clock, which
memory access depends on, was higher for the capped stripped kernel than for the real kernel at its
default clock (1,727 against 1,389 MHz) [[b]](#kt-c-endnote-b). <!-- D2 -->

```{admonition} Key takeaways, Part 2
- A kernel you will run: time it at the default clock, with real data, and report the clock.
- A kernel you won't run, such as a stripped one: bring it to the real kernel's clock before you compare, and compute any peak at the clock the kernel ran at.
```

(kt-c-boost)=

## The boost after idle time

After a pause, a power-bound kernel starts at a higher clock than it can sustain. We call that
temporary rise the *boost*. How long it lasts, and what follows it, differ between the two GPUs:
after the same 5 ms pause, the kernels of the next 20 ms run for less time on MI450 and for more
time on MI355X (Figure 8).

**Rule.** Say which idle pattern you measured. Launch back to back for a repeatable number, or
reproduce the workload's own gaps for a representative one.

(kt-c-check-idle)=

**Check: the idle share.** In a kernel trace of your harness (`rocprofv3 --kernel-trace`), add up the
kernels' durations and compare the sum with the wall time of the region. The idle share should be
what you meant to measure: it is under 1% for graph replay, and 86% for a plain loop of the 1 MiB
read [[a]](#kt-c-endnote-a).

**Why.** What the GPU allows next depends on the power it drew over the last few milliseconds. A
pause lowers that, so the next kernels start with room to spare. On MI450 they keep the higher clock
for about 20 ms. On MI355X only the first few launches use the room: the GPU then cuts the clock
below its steady level and lets it climb back over about 20 ms. The lower the mean power over the
10 ms before the restart, the larger that slowdown [[a]](#kt-c-endnote-a), [[b]](#kt-c-endnote-b).

| Pause before the kernels | MI355X | MI450 |
|---|---|---|
| 1 ms | 0.8% less time | 0.5 to 2.6% less time |
| 5 ms | 6.5% more time | about 6% less time |
| 20 ms | 14% more time | 15 to 16% less time |

**Table 5. Time per kernel over the 20 ms after a pause, against the steady level before it, for the power-bound GEMM [[a]](#kt-c-endnote-a), [[b]](#kt-c-endnote-b).**

```{figure} ./images/figure-8-boost-after-pause.svg
:align: center
:alt: Time per kernel of a power-bound GEMM against its level before a pause. After a 5 ms pause, MI355X runs a few shorter launches and then longer kernels for about 20 ms, while MI450 runs about 6% shorter kernels for about 20 ms. Averaged over the first 20 ms, the longer the pause, the more time MI355X reports and the less MI450 reports.

**Figure 8. After the same pause, MI450's kernels run for less time and MI355X's for more. The longer the pause, the larger both effects [[a]](#kt-c-endnote-a), [[b]](#kt-c-endnote-b).**
```

**An isolated burst gains, and a sustained run pays.** On MI355X the boost lasts about 0.75 ms,
which is four launches of this GEMM. So a burst of four GEMMs is all boost: after a gap of 100 µs
to 1 ms in which the GPU does almost nothing, each GEMM of the burst runs for 5.6 to 8.2% less time
than back to back, and for 3.1 to 4.4% less after a gap of 5 to 20 ms, each timed by its own
timestamps [[a]](#kt-c-endnote-a). A benchmark that times short, isolated bursts reports the boost, and one that
times a sustained run after the same gap reports the dip. The other kernels change less: after gaps
of 5 to 20 ms the GEMM below the power limit runs for 1.2 to 1.7% more time, and a 64 MiB read
stays within 0.6% [[a]](#kt-c-endnote-a).

**A timer around each call, with host gaps between calls, reports neither.** For the power-bound
GEMM it reports from 5.6% less to 15.6% more time than back to back, depending on the gap, because
it counts the gap and the GPU's wake-up as well as the kernel [[a]](#kt-c-endnote-a).

**A cold start is the longest pause.** MI450 boosts from cold, and for longer than after a short
pause: about 21% less time per kernel for the first 40 ms in the run of Figure 6
[[b]](#kt-c-endnote-b). On MI355X it depends on how deeply the GPU has idled. After 60 s of idle it has dropped to its
lowest idle clock, and the first replay, which includes waking from it, runs for 349 µs per kernel
against about 188 µs at the steady level [[a]](#kt-c-endnote-a).

Whether a scheduler, or a model's order of kernels, could place power-bound work after a light
phase to use MI450's boost is an open question. On MI355X the same placement increases the time of
the kernels that follow the first replay [[a]](#kt-c-endnote-a).


(kt-c-choose)=

## Repeatable or representative: choose what to reproduce

The checks in this post make a measurement repeat. They don't decide which conditions it should
reproduce. That is your choice, and it depends on the question you are asking.

### The reference repeats

Timed again in a new process, the power-bound GEMM's result repeats within about 0.2% on MI355X.
Over nine runs from cold, hot, and hot-then-idle starts, its standard deviation is 0.083% [[a]](#kt-c-endnote-a). On
MI450, a measurement from a cold GPU (20 s of warm-up, 5 s measured) differs from the same
measurement on a hot GPU by a median 0.17% [[b]](#kt-c-endnote-b).

The reference also ranks a known change the right way: on MI450, GEMMs with 3.1% less work reported
2.8 to 3.3% less time in 21 of 21 pairs. Single pairs scattered by about ±0.4%, so an improvement
of 0.5% needs several repeats of each version [[b]](#kt-c-endnote-b).

### A new allocation or another GPU changes it more

| What differs between two measurements | MI355X | MI450 |
|---|---|---|
| Nothing: same GPU and memory, measured again in the same run | standard deviation 0.08 to 0.09% | standard deviation 0.03 to 0.05% |
| The allocation: same GPU and data, new buffers | one set of buffers: up to 1.65% (a GEMM) and 1.4% (a read); eight rotating copies: about 0.2% (the GEMM) | eight rotating copies: 0.15% below the power limit, no difference when power-bound |
| The GPU: another GPU of the node, at the same time | 2.2% for the power-bound GEMM; 4.2% with `do_bench` | 1.5% for the power-bound GEMM; 3.6% below the power limit |

**Table 6. How much the same kernel's measured time changes with the memory, the allocation, or the GPU. The GPU row is the range over eight GPUs on MI355X and over four on MI450 [[a]](#kt-c-endnote-a), [[b]](#kt-c-endnote-b).**

**Rule.** Compare two versions on the same GPU, each over many separately allocated copies, and name
the GPU. Don't start other GPU processes on the node while you time: on MI355X, a process that
opens the GPU driver and exits pauses the running work on every busy GPU of the node for about
0.75 ms, and on MI450 we saw pauses of up to 0.4 ms [[a]](#kt-c-endnote-a), [[b]](#kt-c-endnote-b).

(kt-c-check-same-gpu)=

**Check: the same GPU.** Record the GPU's PCI address with every result. Both versions should have
the same one.

### What runs next to the kernel changes it most

Put other work around the power-bound GEMM and its measured time changes by up to 9%
(Figure 9). Here the GEMM shares the GPU half and half with a neighbor.
With a light kernel, one that keeps the GPU busy but draws little power, it reports about 9% less
time than alone. With a 64 MiB read it reports 6.5% less. With another power-bound GEMM there is no
measurable change (+0.1%, with a 95% interval of ±1.1 points) [[a]](#kt-c-endnote-a). The reason is the power limit:
the GEMM and a lighter neighbor together draw less than the GEMM alone, so the GPU runs at a higher
clock. The 64 MiB read and the GEMM below the power limit change by at most 0.84% and 0.6% with any
neighbor [[a]](#kt-c-endnote-a). On MI450, the power-bound GEMM reports 3.7% less time straight after a read [[b]](#kt-c-endnote-b).

```{figure} ./images/figure-9-repeatable-vs-realistic.svg
:align: center
:alt: Bars of the size of the change in a power-bound GEMM's measured time on MI355X. Repeating the measurement changes it by 0.19% in a new process and 2.2% on another GPU. Running it next to a 64 MiB read or a light kernel changes it by 6.5% and 9.0%.

**Figure 9. A repeatable number is not a representative one: a new process changes this kernel's measured time by 0.19%, and a light neighbor changes it by 9% [[a]](#kt-c-endnote-a).**
```

A real model puts the GPU in a different state from the isolated benchmark. Running Qwen3-30B-A3B on
MI355X:

| What ran | Clock (mean over the dies) | Share of time at the power limit |
|---|---|---|
| The model, decode | 2,340 to 2,390 MHz | 0 to 1.6% |
| The model, prefill | 1,790 to 2,310 MHz | 14 to 76% |
| The power-bound GEMM alone, back to back | 1,620 to 1,750 MHz | 96 to 100% |

**Table 7. The isolated GEMM is at the power limit 96 to 100% of the time. The model's decode phase is there 0 to 1.6% of the time [[a]](#kt-c-endnote-a).**

We did not time the same GEMM inside the model. Whether timing a kernel among its neighbors changes
which tile size or which optimizations win is an open question for a future post.

### Pick the measurement for your goal

| Goal | What to hold fixed | Cost of one measurement | Difference from the settled level, MI355X power-bound GEMM |
|---|---|---|---|
| A quick A/B: is version 2 faster? | graph replay, rotating copies, back to back, both versions alternating on one GPU | seconds | up to 1.4% from a cold start (0.5 s warm-up, 2 s measured) |
| A tuning sweep over many configurations | the same, and start every candidate from the same state | seconds each | within 0.13% queued behind the previous candidate; 0.6 to 0.9% after 60 s of idle |
| A reference number to publish | warm up until two windows agree, then measure | tens of seconds to minutes | 0.34% from a cold start |
| What the kernel does in the model | its real neighbors and the workload's own gaps | depends on the model | not comparable |

**Table 8. A measurement for each goal. On MI450, a 10 s warm-up and a 2 s measurement from cold differ from the hot result by a median 0.35%, and 20 s and 5 s by 0.17% [[a]](#kt-c-endnote-a), [[b]](#kt-c-endnote-b).**


(kt-c-checklist)=

## Check your own harness

Each rule in this post has a check that a person, a script, or a coding agent can run with public
tools. Run them on the kernel you tune most.

| Check | How | Pass |
|---|---|---|
| [The empty kernel](#kt-c-check-empty) | Time a kernel that does nothing with your harness | within 10% of the back-to-back floor: 1.55 µs on MI355X, 1.24 µs on MI450 |
| [With and without the tool](#kt-c-check-tool) | Compare the wall time of the timed region with the profiler on and off | within 1% |
| [A cached run](#kt-c-check-cached) | For a kernel whose inputs fit in the cache, time it on one set of buffers on purpose | the cached run reports less time than yours |
| [Twice the copies](#kt-c-check-copies) | Double the number of rotating copies and time again | the result changes by less than 0.5% |
| [The clock](#kt-c-check-clock) | Read the lowest of the eight clocks while the kernel runs back to back | reported with the time; both clocks given when two versions differ by more than 1% |
| [Two windows](#kt-c-check-settled) | Compare two consecutive measurement windows | they agree within your accuracy target, for example 0.25% |
| [The idle share](#kt-c-check-idle) | In a kernel trace, compare the sum of kernel durations with the wall time | the idle share is what you meant to measure |
| [The same GPU](#kt-c-check-same-gpu) | Record the GPU's PCI address with every result | both versions have the same address |

**Table 9. The eight checks [[a]](#kt-c-endnote-a), [[b]](#kt-c-endnote-b).**

### Try it

`[TRY-IT: NEEDS THE UPGRADED gfx950 TUTORIAL BENCHMARKS]` The benchmarks in
[`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials) will implement the
reference: graph replay of at least 4 ms, rotating copies, one read pass after filling them, a
warm-up, and the two-window stopping test.

```bash
git clone https://github.com/ROCm/gfx950-gluon-tutorials.git
cd gfx950-gluon-tutorials
# Placeholder: one command per pitfall, which reproduces it on purpose, with the expected output beside each.
```


## Limitations

These bound what the measurements above support:

- **Scope.** One node of each GPU. FP16 GEMMs and reads only: the five kernels of
  [Table 1](#kt-c-kernels-and-words), each at one shape, plus the few others named in the text.
- **One process for most effects.** Most MI355X effects were measured in one process on one GPU, with
  the conditions alternating in 5 s blocks over four rounds. Effects under about 0.5% from such runs
  would need one process per condition to confirm.
- **Two software sets on MI355X.** The numbers that cite [[c]](#kt-c-endnote-c) come from one GPU after a driver and
  firmware update, with one run per clock setting. On that software the power-bound GEMM reports about
  221 µs, where the rest of the post reports 185 to 187 µs. Compare them only with each other.
- **The model run** used a different software stack, and we did not time the GEMM inside it.
- **MI450** results come from one session per kernel on one GPU, on pre-release hardware and software,
  and may change. On MI450, reads run for 0.4 to 0.7% more time (up to 3.4% for a 512 MiB read) when
  the same data is spread over more separate allocations. We have not found why [[b]](#kt-c-endnote-b).


## Summary

Two standard Triton timers disagree by 4 to 244% on the same kernels. On MI355X, a timer around a
plain loop reports 8.93 µs for a kernel that runs for 2.65 µs; one set of buffers reports up to 9.9%
less time than rotating copies, and a writing flush 21% more; zero-filled inputs report 20% less
time for a power-bound GEMM, and a light neighbor 9% less [[a]](#kt-c-endnote-a). A 5 ms pause changes the next 20 ms
by about 6%, in opposite directions on MI355X and MI450 [[a]](#kt-c-endnote-a), [[b]](#kt-c-endnote-b).

Against our reference, the opening's disagreement comes apart into the pitfalls of this guide:

| Kernel | `do_bench` | `do_bench_cudagraph` | Pitfalls |
|---|---|---|---|
| 1 MiB read | 196% more | 14% less | [1](#kt-c-pitfall-1): `do_bench` counts the host's launch gaps; [2](#kt-c-pitfall-2): `do_bench_cudagraph` reads cached inputs |
| 64 MiB read | 23% more | 10% less | [1](#kt-c-pitfall-1): per-call timing; [2](#kt-c-pitfall-2): cached inputs |
| Skinny GEMM | 21% more | 7% less | [3](#kt-c-pitfall-3): the writing flush; we have not explained the 7% |
| Power-bound GEMM | 1.3% less | 5.3% less | gaps between calls raise the clock ([the boost](#kt-c-boost)); [2](#kt-c-pitfall-2): cached inputs leave more power for compute |

**Table 10. The two Triton timing functions against our reference, from the runs of Figure 2 [[a]](#kt-c-endnote-a).**
<!-- H10 -->

Start with the symptom, run the matching check, and report the clock with the time. Before you
compare two numbers, decide whether you need a repeatable one or a representative one. Then run
[the eight checks](#kt-c-checklist) on the kernel you tune most.

## Additional Resources

- [`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials)
- [From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html)
- [Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
- [Using statistical methods to reliably compare algorithm performance with JAX Profiler on AMD GPUs](https://rocm.blogs.amd.com/artificial-intelligence/jax-profiler/README.html)
- [AgentKernelArena: Benchmarking AI Coding Agents for GPU Kernel Optimization on AMD Instinct GPUs](https://rocm.blogs.amd.com/software-tools-optimization/agent-kernel-arena/README.html)
- [rocprofv3 documentation](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/)
- [AMD SMI documentation](https://rocm.docs.amd.com/projects/amdsmi/en/latest/)


## Endnotes

(kt-c-endnote-a)=

[a] Test Environment, MI355X

Testing conducted by AMD from November 20 to December 9, 2026, on one node of eight MI355X GPUs.

*Kernels.* The five of Table 1: a 1 MiB and a 64 MiB read, and FP16 GEMMs of 64×65536×8192
(skinny), 2048×2048×8192 (below the power limit) and 4096×4096×8192 (power-bound). Other kernels
behind single results: an empty kernel; a 16 MiB read (the first reads after filling the copies); a
512×32768×8192 GEMM (the cache-modifier comparison); a 4096×4096×7168 GEMM and a tiled read (the
allocation comparison); skinny GEMMs with K from 256 to 2,048; and a kernel that spins on one workgroup (the light kernel,
and the gaps in which the GPU does almost nothing). The GEMMs are AITER's gfx950 Gluon kernel
(commit `2273f00f72` for the November runs, `6350d6f0ca` for the December runs), a port of the
tutorial's v9 kernel; the tests that delete loads use the tutorial's v9 kernel itself. Throughput is
2·M·N·K floating-point operations per GEMM, and the peak is 1,048,576 FP16 operations per clock
cycle, which is 2,517 TFLOPS at 2,400 MHz. Inputs are random normal unless stated.

*Reference.* A graph of at least 4 ms of launches, replayed back to back over separately allocated
copies of every tensor (at least 32, and enough to pass 512 MiB between two uses of a copy), after
one 512 MiB read, with an event after every replay. The rules in the text give the minimum (8
copies, a 256 MiB read, one event pair); the reference used more.

*Protocols.* "Three fresh processes" means one process per condition and three processes for each:
the seven timing methods, the `do_bench` comparisons, and the cache-modifier comparison. Other comparisons ran in one process, with the conditions
alternating in shuffled rounds of 5 s blocks, four rounds, after a warm-up that stops when two windows
agree: one set of buffers against rotating copies, input data, neighbors, bursts after gaps, and
the deleted loads. Each clock cap is its own run of that kind, compared with a run with no cap. The
profiler comparison is one run per tool. The warm-up, starting-state and pause results come from
separate long runs, three or more per condition; the eight-GPU comparison ran two processes per
GPU, on all GPUs at once. Between three fresh processes, the reference's results differ by 0.02%
for the power-bound GEMM, 0.34% for the 64 MiB read and 1.3% for the 1 MiB read.

*Clocks and power* come from the GPU's 1 ms firmware metrics. Clocks are the slowest compute die's,
except where the text says the mean over the eight dies: the ladder's runs and the model run
recorded only the mean.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.

AMD system configuration:

- 8× AMD Instinct MI355X GPU, 288 GB HBM3E each, 1,400 W power cap
- CPU: 2× AMD EPYC™ 9575F 64-Core Processor
- Host OS: Ubuntu 24.04 (container), Linux kernel 5.15
- GPU driver: amdgpu 6.16.6
- Software: AMD ROCm™ software 7.14, PyTorch 2.13.0, Triton 3.9.0 (commit `bbe38e5742`), rocprofv3 1.3.2, AMD SMI 26.5.0
- The Qwen3-30B-A3B run: vLLM 0.32.1.dev0 on ROCm 10.2

(kt-c-endnote-b)=

[b] Test Environment, MI450

Testing conducted by AMD from December 2 to 10, 2026, on one node of four MI450 GPUs, pre-release
hardware and software.

*Kernels.* A 64 MiB read with non-temporal loads on 128 workgroups; a GEMM below the power limit
(2048×2048×8192, FP16), which runs on four of the eight compute dies; and a power-bound GEMM
(4096×4096×8192, FP16). Both GEMMs are our v8 Gluon kernel for gfx1250, not the AITER kernel of [a].
Other kernels are as stated in the text. Inputs are random normal unless stated.

*Reference.* That of [a], except that the rotation uses at least 8 copies and passes 384 MiB of other
data between two uses of a copy (1 GiB for tensors read with non-temporal loads), after one 384 MiB
read.

*Protocols.* Conditions compared within a process run as alternating 20 to 30 s blocks over two or
three rounds, after a 180 s warm-up. Cold starts are 900 s runs from a cooled GPU, four per kernel.
Clocks and power come from the GPU's 1 ms firmware metrics.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.

AMD system configuration:

- 4× AMD Instinct MI450 GPU `[MI450: PRODUCT NAME TO BE CONFIRMED]`, 432 GiB HBM4 each, 2,500 W power cap
- CPU: `[MI450: CPU TO BE CONFIRMED]`
- Host OS: Linux kernel 7.0.0
- GPU driver: amdgpu 7.1.0
- Software: ROCm 10.3.0 (pre-release build of October 26, 2026), PyTorch 2.15.0 (the ROCm 10.2 wheel), Triton 3.9.0 (commit `1910cac5e0`), rocprofv3 1.4.2, AMD SMI 27.2.0

(kt-c-endnote-c)=

[c] Test Environment, MI355X after a driver and firmware update

Testing conducted by AMD on December 10, 2026, on one MI355X GPU of the system in [a], after a driver
and firmware update: amdgpu 6.19.14, power management firmware 04.86.18.00, AMD SMI 26.5.0,
ROCm 7.14. On this software the power-bound GEMM runs at a lower clock than in [a] and reports about
221 µs, not 185 to 187 µs, so its times are not comparable with [a].

*Clock accuracy.* The power-bound GEMM and the GEMM below the power limit of [a], with every workgroup
reading the GPU's cycle and time counters (`s_memtime`, `s_memrealtime`) at its start and after its
last stores. Each condition ran for 60 s back to back after a warm-up, with the firmware metrics, the
`gpu_metrics` file every 1 ms, and `amd-smi metric` every 5 s. Whether a command disturbs running work
was tested with a single-thread cache probe on the same GPU, 10 trials per command.

*Inputs and stripped kernels.* The power-bound GEMM of [a] on random normal inputs, post-ReLU inputs
(random normal with the negatives set to zero) and inputs of 0 or 1 at random; and the tutorial's v9
kernel at the same shape with every load from memory deleted. Each ran at the default clock and under
clock caps of 1,500 and 1,680 MHz, set with `amd-smi set -L sclk max`, with the conditions alternating
in one process as in [a]. Clocks are the slowest die's, from the firmware's 1 ms metrics.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.


## Disclaimers

Results apply to the measured MI355X and MI450 kernels and workloads described here. Performance
varies with hardware configuration, ROCm and Triton versions, compiler settings, power and thermal
state, and workload. Results may change as the software evolves.

Third-party content is licensed to you directly by the third party that owns the content and is not
licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY
KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL
AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR
ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

The information presented in this document is for informational purposes only and may contain
technical inaccuracies, omissions, and typographical errors. The information contained herein is
subject to change and may be rendered inaccurate for many reasons, including but not limited to
product and roadmap changes, component and motherboard version changes, new model and/or product
releases, product differences between differing manufacturers, software changes, BIOS flashes,
firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that
cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise
correct or revise this information. However, AMD reserves the right to revise this information and
to make changes from time to time to the content hereof without obligation of AMD to notify any
person of such revisions or changes. THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO
REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR
ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY
DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR
PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR
OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS
EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, AMD Instinct, AMD
EPYC, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product
names used in this publication are for identification purposes only and may be trademarks of their
respective companies. © 2027 Advanced Micro Devices, Inc. All rights reserved.
