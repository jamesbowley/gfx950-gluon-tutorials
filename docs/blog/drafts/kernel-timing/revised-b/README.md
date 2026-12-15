---
blogpost: true
blog_title: "From a Naive Loop to a Repeatable Kernel Time on AMD Instinct GPUs"
date: "DD Mon 2027"
author: "Author One, Author Two"
thumbnail: 'kernel-timing-thumbnail.png'
tags: "Performance, Benchmarking, Profiling, Optimization, Triton, Hardware"
category: "Software tools & optimizations"
target_audience: "GPU kernel developers, compiler engineers, and anyone writing or running a benchmark harness on AMD Instinct GPUs, including coding agents that tune kernels"
key_value_propositions: "Follow four fixes from a naive timing loop to a repeatable kernel benchmark, with the measured effect of each fix on three kinds of kernel"
language: English
myst:
    html_meta:
        "author": "Author One, Author Two"
        "description lang=en": "Learn how four fixes turn a naive GPU timing loop into a repeatable benchmark on AMD Instinct GPUs, and what each fix changes for three kernels."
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

# From a Naive Loop to a Repeatable Kernel Time on AMD Instinct GPUs

<!-- Revised B, the ladder. IDs in comments are rows of outlines/claims_inventory.md. -->

On an AMD Instinct™ MI355X GPU, time one kernel with Triton's two timing functions and you get two
answers. `do_bench` reports **4% more time** than `do_bench_cudagraph` for a large matrix multiply
(GEMM), **37% more** for a 64 MiB memory read, and **244% more**, 3.4 times as long, for a 1 MiB
read. The kernels, the GPU and the input data are the same in each pair [[a]](#kt-b-endnote-a). Neither function is
wrong. `do_bench` times each call on its own, after flushing the cache; `do_bench_cudagraph` times
many calls back to back, on inputs that are already in cache. A benchmark does not measure "the"
time of a kernel. It measures the kernel under the conditions the benchmark creates. <!-- H10 -->

Even a benchmark that never changes can disagree with itself. Three runs of a naive timing loop,
each in a fresh process, ranged over 2.3% for the GEMM, 23% for the 64 MiB read and 31% for the
1 MiB read. After the four fixes in this post, the ranges were 0.02%, 0.34% and 1.3% [[a]](#kt-b-endnote-a).
<!-- LD0, LD5 -->

This post builds that harness one fix at a time, and measures what each fix changes for three
kernels (Figure 1). Each fix changes a different kernel's result. Graph replay, which launches
a recorded sequence of kernels with one call, fixes the 1 MiB read. Rotating copies, which give
every launch data that is not already in cache, fix the 64 MiB read. The GEMM is *power-bound*: it
draws enough power that the GPU lowers its clock, and its result does not settle until its inputs
are realistic and the GPU has warmed up.

```{figure} ./images/figure-1-ladder.svg
:align: center
:alt: Bars of the reported time against the finished harness at five steps, for three kernels on MI355X. The naive loop reports 27.5% less time for the power-bound GEMM, 61.6% more for the 64 MiB read and 699% more for the 1 MiB read. The reads are within 1% after step 2.

**Figure 1. Four fixes take a naive loop (step 0) to the finished harness (step 4). The reads are within 1% of it after step 2; the power-bound GEMM needs all four [[a]](#kt-b-endnote-a).**
```

| Step | What changes | Power-bound GEMM | 64 MiB read | 1 MiB read |
|---|---|---|---|---|
| [0. Naive loop](#kt-b-step-0) | a timer around every call | −27.5% (2.3%) | +61.6% (23%) | +699% (31%) |
| [1. Graph replay](#kt-b-step-1) | no host between kernels | −29.0% (1.1%) | −10.2% (0.2%) | −14.9% (2.9%) |
| [2. Rotating copies](#kt-b-step-2) | data comes from memory | −19.8% (1.1%) | −0.6% (0.2%) | −0.1% (1.5%) |
| [3. Random inputs](#kt-b-step-3) | realistic power draw | +4.3% (1.6%) | +0.2% (1.7%) | −0.1% (1.1%) |
| [4. Warm up, then measure](#kt-b-step-4) | the reference | 187.05 µs (0.02%) | 11.78 µs (0.34%) | 2.25 µs (1.3%) |

**Table 1. Reported time against step 4 as the fixes accumulate (− less time, + more). In brackets: the range between three fresh processes [[a]](#kt-b-endnote-a).**
<!-- LD0 to LD5 -->

A range over three processes is itself noisy, so read the brackets for their size, not their last
digit: the step that matters is from tens of percent to about 1%.

After the ladder, [The boost after idle time](#kt-b-boost) shows what a pause does to the next
kernels, [Detours](#kt-b-detours) covers three ways to misread a good measurement, and
[The top step is a choice](#kt-b-choose) helps you choose between a repeatable number and a
representative one.

This post is for kernel developers, compiler engineers, and anyone who writes or runs a benchmark
harness, including coding agents that tune kernels. You need no hardware background. The GEMMs are
the kernels of
[From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html).
[Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
sets out the conditions for measuring the peak throughput of one GEMM; here we change the benchmark
one step at a time and measure what each step does.

(kt-b-kernels-and-words)=

**The kernels.** Most results come from one of five kernels, named for what limits them. A GEMM is a
matrix multiply, written M×N×K; all of ours use FP16.

| Kernel | What it is | What limits it | Time per kernel on MI355X |
|---|---|---|---|
| 1 MiB read | reads 1 MiB from memory | *launch-bound*: it finishes before the host can launch the next kernel | about 2 µs |
| 64 MiB read | reads 64 MiB from memory | *memory-bound*: how fast memory delivers data | about 12 µs |
| Skinny GEMM | a 64×65536×8192 GEMM, one short side | *memory-bound*: its inputs are larger than the GPU's cache | about 200 µs |
| GEMM below the power limit | a 2048×2048×8192 GEMM | its own compute, with the GPU at its full clock | about 140 µs |
| Power-bound GEMM | a 4096×4096×8192 GEMM | *power-bound*: at full clock it would draw more than the GPU's power limit, so the GPU lowers its clock | 185 to 187 µs |

**Table 2. The five kernels, named for what limits them [[a]](#kt-b-endnote-a).**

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


The ladder follows the 1 MiB read, the 64 MiB read and the power-bound GEMM. The other two kernels
appear in the separate experiments.

## The ladder

Every step has the same parts. **What changes** is the fix, with its code. **Ladder result** is the
reported time with every fix so far, against step 4. **Why** is the mechanism. **On its own** is a
separate experiment that changes only this one thing, against its own baseline. Then a **Rule** and
a **Check**. The steps do not add up: the order matters, because host gaps can hide cache effects
for short kernels, and input data matters most once a kernel is power-bound. Step 4 is our
reference, not the true time.

(kt-b-step-0)=

### Step 0: the naive loop

**What it does.** Start from an idle GPU, warm up with 10 launches, then time 100 launches with an
event pair around each. Reuse one set of buffers, and never fill the inputs.

```python
import torch

a = torch.empty((4096, 8192), device="cuda", dtype=torch.float16)
b = torch.empty((8192, 4096), device="cuda", dtype=torch.float16)
c = torch.empty((4096, 4096), device="cuda", dtype=torch.float16)
start = [torch.cuda.Event(enable_timing=True) for _ in range(100)]
end = [torch.cuda.Event(enable_timing=True) for _ in range(100)]
for _ in range(10):                      # warm-up
    gemm(a, b, c)                        # the kernel under test, here a Gluon GEMM
for i in range(100):
    start[i].record()
    gemm(a, b, c)
    end[i].record()
torch.cuda.synchronize()
us = sum(s.elapsed_time(e) for s, e in zip(start, end)) * 1e3 / 100
```

**Ladder result.** Against step 4, this loop reports 27.5% less time for the power-bound GEMM, 61.6%
more for the 64 MiB read, and 699% more, 8 times as long, for the 1 MiB read [[a]](#kt-b-endnote-a).

**Why.** Several effects are mixed in one number, and they push in different directions. The timer
around each call counts the host's launch gaps, and the 100 timed launches of a read are over in
about 2 ms on a GPU that was idle a moment before: both lengthen the reads. The reused buffers keep
the data in cache, which shortens everything. The unfilled inputs and the idle start give the GEMM a
high clock (2,130 MHz, mean over the dies), which shortens the GEMM [[a]](#kt-b-endnote-a). Steps 1 to 4 take them
apart.

**About the inputs.** Fresh `torch.empty` memory was zero-filled in every step 0 process we checked,
so a benchmark that never fills its inputs may be timing zeros. Memory that PyTorch's allocator
reuses can hold older data instead. The measured ladder fills the inputs with zeros to stand for
this case [[a]](#kt-b-endnote-a).
`[STEP 0: NEEDS PUBLIC EXAMPLES of harnesses that time unfilled inputs, or switch step 0 to torch.randn]`
<!-- LD0 -->

**Before you change anything.** Repeat your own baseline in three fresh processes and write down
the range. It tells you whether a change to the harness improved repeatability.

```{note}
**Where Triton's functions sit.** `do_bench` has step 0's timer around every call, but it warms up
for 25 ms, measures for longer, and writes 256 MiB of zeros before each call to flush the cache.
`do_bench_cudagraph` takes step 1 but not step 2. `do_bench_proton` reads each kernel's own
timestamps, which removes the launch gaps, but it keeps the flush; on AMD GPUs it needs
`ROCR_VISIBLE_DEVICES` rather than `HIP_VISIBLE_DEVICES`, and a Proton session started before the
first GPU call [[a]](#kt-b-endnote-a). [Table 10](#kt-b-summary) puts numbers on the first two.
```
<!-- H8 -->

(kt-b-step-1)=

### Step 1: time the GPU, not the host

**What changes.** Record at least 4 ms of launches in a graph. Replay it once to warm up, then put
one event pair around enough replays for at least 100 launches.

```python
def build_graph(launchers, n):
    """Record n launches. `launchers` holds one callable per set of buffers."""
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

graph = build_graph([lambda: gemm(a, b, c)], n)      # step 1: still one set of buffers
```

This is condensed from the harness behind the numbers in this post; choosing `n` so that one replay
spans at least 4 ms is left out.

**Ladder result.** The 1 MiB read goes from 699% more time than step 4 to 14.9% less, and the
64 MiB read from 61.6% more to 10.2% less. They now report *less* than the reference, because they
still reuse one set of buffers. The GEMM, which was never launch-bound, changes from 27.5% less to
29.0% less [[a]](#kt-b-endnote-a). The graph changes more than the timer: its warm-up replay and its timed replays
each last at least 4 ms, so the reads are also no longer timed in the first 2 ms after idle.

**Why.** The host needs longer to launch a kernel than a short kernel needs to run: we measured
2.5 µs per launch from C++ and 7.2 µs through Triton [[a]](#kt-b-endnote-a). So the GPU finishes, waits for the next
launch, and a timer on the host counts the wait (Figure 2, panel A). A graph removes
the wait, because one host call launches the whole sequence (panel B). <!-- T2 -->

```{figure} ./images/figure-2-loop-vs-graph.svg
:align: center
:alt: Two timelines of the same 180 microseconds. In a plain loop each host call launches one short kernel, and the GPU is idle between kernels. In graph replay each host call launches sixteen kernels that run back to back.

**Figure 2. In a plain loop the GPU is idle most of the time, waiting for the host. In a graph, the kernels run back to back. These are `rocprofv3 --sys-trace` excerpts of the 1 MiB read; tracing stretches the host calls, to a kernel every 14.3 µs here against 8.93 µs untraced [[a]](#kt-b-endnote-a).**
```

**On its own.** In a process that is already warmed up:

| How the 1 MiB read is timed | Time per kernel |
|---|---|
| One event pair around a plain loop | 8.93 µs |
| The kernel's own start and end timestamps, from a kernel trace of that loop | 2.65 µs |
| Our reference: graph replay, back to back | 2.23 µs |

**Table 3. One kernel, three ways to time it [[a]](#kt-b-endnote-a).**

A timer around each call adds more. On the same cached inputs, an event pair per kernel reports
12.52 µs for the 64 MiB read, and one event pair around the whole loop reports 10.57 µs: each timed
call carries about 2 µs that is not the kernel [[a]](#kt-b-endnote-a). <!-- H10 -->

**Rule.** Replay the kernels as a graph of at least 4 ms of work, inside one event pair. Each replay
adds 2.4 to 3.3 µs of GPU time, which is under 0.1% of 4 ms [[a]](#kt-b-endnote-a). <!-- T5 -->

(kt-b-check-empty)=

**Check: the empty kernel.** Time a kernel that does nothing with your harness. The result should be
within 10% of the back-to-back floor, which is the smallest time per kernel you can reach by making
the graph longer: 1.55 µs on MI355X and 1.24 µs on MI450. Our graph replay reports 1.56 µs. A plain
loop reports 9.3 µs and fails [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b). <!-- K1, T4, T6 -->

(kt-b-step-2)=

### Step 2: give every launch cold data

**What changes.** Make several sets of the tensors, outputs included, and launch on each set in
turn. On MI355X, read 256 MiB once after filling them and before timing (256 MiB is enough; our
runs read 512 MiB).

```python
# Schematic: new_tensors(), launcher() and read_once() stand for your own code.
import math

copies = max(8, math.ceil(512 * 2**20 / bytes_per_set) + 1)   # MI355X: 512 MiB between two uses
tensor_sets = [new_tensors() for _ in range(copies)]           # one (a, b, c) per set
launchers = [launcher(a, b, c) for a, b, c in tensor_sets]
read_once(256 * 2**20)                                         # MI355X: after filling, before timing
graph = build_graph(launchers, n)
```

**Ladder result.** The 64 MiB read goes from 10.2% less time than step 4 to 0.6% less, and the
1 MiB read from 14.9% less to 0.1% less. Both reads are now within 1% of the reference. The GEMM
goes from 29.0% less to 19.8% less [[a]](#kt-b-endnote-a).

**Why.** A kernel that finds its inputs in cache does less work than one that fetches them from
memory. One set of buffers puts them there from the second launch on (Figure 3).

```{figure} ./images/figure-3-cache-state.svg
:align: center
:alt: Bars of the change in reported time on MI355X. One set of buffers reports 5 to 10% less time than rotating copies. A writing flush before every call reports 21% more for the skinny GEMM. Loads with the .cg cache modifier report 3.2% more time with rotating copies and 6.4% less with do_bench.

**Figure 3. Reusing one set of buffers reports less time than rotating copies. A writing flush before every call reports more, and it can turn a 3.2% loss into a 6.4% gain [[a]](#kt-b-endnote-a).**
```

**On its own.** Replaying one set of buffers instead of rotating copies reduces the reported time by
9.9% for the 64 MiB read, 9.4% for the GEMM below the power limit and 5.3% for the power-bound GEMM
[[a]](#kt-b-endnote-a). It only helps when the inputs fit in the cache: the skinny GEMM, whose inputs are larger than
the cache, reports the same time in a plain loop on one set as our reference does, within 0.3%. The
power-bound GEMM gains through its clock. It reads less from memory, memory draws less power (56
against 113 W), and more of the 1,400 W limit is left for compute, so its clock rises from 1,609 to
1,695 MHz [[a]](#kt-b-endnote-a). <!-- R1, H10 -->

**How many copies.** Enough that 512 MiB of other data passes between two uses of the same copy on
MI355X, or 384 MiB on MI450, and at least 8. The 512 MiB is twice the size of the largest cache,
because data that has been read more than once stays cached through about that much other traffic.
Where each copy lands in memory also changes the result, and we do not know why: single sets of
identical data report times up to 1.65% apart for a GEMM, and averaging over 8 copies reduces that
to about 0.2% [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b). <!-- R3, A2 -->

**Why the one read.** On MI355X, data just written waits in the cache and is written back to memory
while the next kernels run, so the first 256 MiB of reads after filling the copies run for 1.5 to
1.9 times as long as later ones. One read pass removes it [[a]](#kt-b-endnote-a). On another GPU, check whether the
first launches after filling run for longer than later ones. <!-- R4 -->

**Why not flush before every call?** Because a flush is a kernel too (the lower rows of Figure
3).

- **A writing flush adds its own work to the timed kernel.** `do_bench` writes 256 MiB of zeros
  before every call. For the skinny GEMM it reports 21% more time than our reference; with the flush
  replaced by a 512 MiB read, 0.9% more; with no flush, 0.5% more [[a]](#kt-b-endnote-a). The written data waits in the
  cache, the timed kernel's own data pushes it out, and the write-back happens inside the timed
  kernel. <!-- F1a -->
- **It can reverse a tuning decision.** Triton's `.cg` cache modifier marks loads that keep less of
  what they read in the cache. For a 512×32768×8192 GEMM, `.cg` loads report 3.2% *more* time than
  default loads when timed with rotating copies, and 6.4% *less* when timed with `do_bench` [[a]](#kt-b-endnote-a). Loads
  that keep less in cache push out less of the flush's data. <!-- F7 -->
- **It depends on the GPU, and skipping it is not enough.** On the pre-release MI450 we tested,
  `do_bench`'s flush leaves the inputs cached, as with no flush [[b]](#kt-b-endnote-b). And `do_bench_cudagraph`, which
  has no flush but reuses one set of inputs, reports 10% less time than our reference for the
  64 MiB read [[a]](#kt-b-endnote-a). <!-- F5, F1c -->

**Rule.** Rotate through copies of every tensor instead of flushing before each call.

(kt-b-check-cached)=

**Check: a cached run.** For a kernel whose inputs fit in the cache, time it on one set of buffers
on purpose. It should report less time than your harness does. No public counter told a cached run
from an uncached one on MI355X, so this is a timing check. <!-- K2 -->

(kt-b-check-copies)=

**Check: twice the copies.** Double the number of copies and time again. The result should change by
less than 0.5%. <!-- K3 -->

(kt-b-step-3)=

### Step 3: use realistic input data

**What changes.** Fill the inputs with random normal data instead of zeros.

```python
for a, b, _ in tensor_sets:       # before read_once() and before the graph is replayed
    a.normal_()
    b.normal_()
```

**Ladder result.** The GEMM goes from 19.8% less time than step 4 to 4.3% *more*. Its clock falls
from about 2,000 to 1,477 MHz (mean over the dies). The 4.3% is not the data: this short
measurement starts straight after idle, and on MI355X the clock dips below its steady level a
moment after a pause ([The boost after idle time](#kt-b-boost)). Step 4 removes it. The reads stay
within 1% of the reference [[a]](#kt-b-endnote-a).

**Why.** This is the first step that changes the clock on purpose.

A GPU does not run at one speed. Its compute logic runs at a clock that the GPU sets from moment to
moment, up to about 2,400 MHz on MI355X, so that the chip stays within its power limit and its
temperature limits [[a]](#kt-b-endnote-a). A kernel's time is the work it does, counted in clock cycles, divided by
that clock:

```text
time = cycles / clock          # for example, 300,000 cycles / 1,500 MHz = 200 µs
```

We don't count cycles directly. We compute them as the measured time multiplied by the measured
clock. The count is not quite fixed: at high clocks the same instructions need more cycles (9.5%
more at 2,182 MHz than at 1,589 MHz for one GEMM [[a]](#kt-b-endnote-a)), so a time can be converted from one clock to
another only when the two are a few percent apart. Three things change the clock:

- **The power limit.** A *power-bound* kernel would draw more than the limit at full clock, so the
  GPU lowers the clock until it fits. Anything that makes the kernel draw less raises its clock:
  input data in which fewer bits change, fewer instructions, a lighter neighbor, an idle gap. A
  kernel *below the power limit* is already near full clock: zero-filled inputs reduce its time by
  3.1%, against 20% for the power-bound GEMM [[a]](#kt-b-endnote-a). The limit is shared, too: on MI450, the GEMM
  below the power limit reports 2.8% more time straight after a power-bound GEMM, because together
  they reach it [[b]](#kt-b-endnote-b). <!-- N2, I1, I1b -->
- **Heat.** A hotter chip runs at a lower clock, even below the power limit. On MI450, a flush
  kernel before every launch heats the chip, and the GEMM below the power limit reports 3.6% more
  time [[b]](#kt-b-endnote-b). <!-- F2 -->
- **History.** What the GPU allows next depends on the power it drew a moment ago.
  [The boost after idle time](#kt-b-boost) covers this.


**On its own.** With all-zero inputs, the power-bound GEMM reports 20% less time than with random
normal inputs on MI355X, and 33% less on MI450. The instructions are identical. With zeros, fewer
bits change from one operation to the next, the kernel draws less power, and the GPU runs it at
2,182 MHz instead of 1,589 MHz (Figure 4). The skinny GEMM, which is memory-bound,
changes by at most 0.41% with any fill, and the GEMM below the power limit reports 3.1% less time
with zeros [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b). The hollow markers of the figure are runs under a clock cap, a setting that
limits the clock; [Detours](#kt-b-detours) comes back to it. <!-- I1, I1b, I2 -->

```{figure} ./images/figure-4-clock-and-zeros.svg
:align: center
:alt: Time per kernel against the clock reached, for one power-bound GEMM on MI355X. Random normal inputs report 187.2 microseconds at 1,589 MHz and zeros 149.2 microseconds at 2,182 MHz. Under clock caps both inputs lie on one curve of equal work.

**Figure 4. Zeros do not remove any instructions. They let the GPU run at a higher clock. Where the two inputs reach the same clock, under clock caps, they report the same time [[a]](#kt-b-endnote-a).**
```

**Rule.** Use input data with the statistics of the real workload. Random normal is a reasonable
default for activations. The `trig_float` pattern of the Max-FLOPs post reports a time within 0.83%
of it for the power-bound GEMM [[a]](#kt-b-endnote-a).

(kt-b-check-clock)=

**Check: report the clock.** While the kernel runs back to back for a few seconds, run
`amd-smi metric -g <gpu> --clock` a few times. It prints eight clocks, `gfx_0` to `gfx_7`, one for
each compute die. Use the lowest: a kernel with work on every die ends when its slowest die
finishes. Checked against counters read inside the kernel, the lowest reading is within 0.3% of the
kernel's own clock for a kernel below the power limit, and 1.5 to 2% too high for a kernel at it.
With idle gaps or another kernel in the sampling window, it is the clock of whatever ran, and read
35 to 44% too high [[c]](#kt-b-endnote-c). Report the clock with the time, and report both clocks when two versions
ran more than 1% apart.

```{note}
With amdgpu 6.19.14 and AMD SMI 26.5.0 [[c]](#kt-b-endnote-c), `amd-smi metric` did not disturb running work in 10 of
10 trials. With the older driver of [[a]](#kt-b-endnote-a) (amdgpu 6.16.6) it paused the work on every busy GPU of
the node, so there, read the clock in a separate run of the same kernel.
```

<!-- K4, C5, C6, O1 -->

(kt-b-step-4)=

### Step 4: warm up, then measure

**What changes.** Two things. Warm up until two consecutive windows agree, then measure eight blocks
of 5 s instead of about 100 launches. The stopping test is small:

```python
import numpy as np

def converged(us, rel_tol, window):
    """True when the mean of the last `window` values is within rel_tol of the `window` before."""
    if len(us) < 2 * window:
        return False
    before = float(np.mean(us[-2 * window:-window]))
    last = float(np.mean(us[-window:]))
    return abs(last / before - 1) < rel_tol

us = []                                    # one time per kernel for each window of replays
while not converged(us, rel_tol=0.0025, window=1):
    us.append(time_per_kernel(graph, n, replays))    # replays chosen so that a window lasts 10 s
```

**Ladder result.** This step is the reference: 187.05 µs per kernel for the power-bound GEMM,
11.78 µs for the 64 MiB read and 2.25 µs for the 1 MiB read. The GEMM's range between three
processes falls from 1.6% at step 3 to 0.02%. Both changes contribute: the GPU has settled, and the
measurement is more than 1,000 times longer [[a]](#kt-b-endnote-a).

**Why.** A GPU that has just started working is not in the state it will be in a minute later, and
Figure 5 shows two time scales. In the first 0.1 s the clock is still finding its
level. After that the kernel's time drifts toward its settled level over tens of seconds, as the
chip heats.

```{figure} ./images/figure-5-warmup-from-cold.svg
:align: center
:alt: Time per kernel against each run's settled level for a power-bound GEMM started on a cold GPU. In the first 0.1 s, MI355X runs up to 40% above its settled level and MI450 about 21% below. Both then approach their settled levels over tens of seconds.

**Figure 5. In the first 0.1 s the clock is still finding its level. After that the kernel's time approaches its settled level over tens of seconds as the GPU heats. A short measurement reports one point on this curve [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b).**
```

**On its own.** From a cold MI355X, the power-bound GEMM's time rises by 0.8 to 0.9% over the first
60 s as the chip heats, so a short measurement reports less time than the settled level, the mean
of the run's last minute: after a 0.5 s warm-up, a 2 s measurement differs from it by up to 1.4%.
The starting state matters as much as the length, and [Table 8](#kt-b-choose) has those
numbers. MI355X's clock also cycles about every 33 s, which changes the power-bound GEMM's time by
0.06 to 0.21% [[a]](#kt-b-endnote-a). <!-- S1, S2, S3 -->

**Rule.** Start every measurement from the same state. Warm up until two consecutive windows agree,
then measure. Our MI355X reference uses windows of 10 s, or 33 s for a power-bound kernel so that
each covers a whole slow cycle, and a tolerance of 0.25% [[a]](#kt-b-endnote-a). <!-- W2 -->

(kt-b-check-settled)=

**Check: two windows.** Two consecutive measurement windows should agree within your accuracy
target, for example 0.25% for a reference number. <!-- K7 -->

**On MI450** the same two time scales appear, with no slow cycle. In four cold starts, the
power-bound GEMM was within 0.25% of its settled level after 16 to 32 s. A 20 s warm-up and a 5 s
measurement reported 0.17 to 0.27% less time than the settled level in every start [[b]](#kt-b-endnote-b). The rule
has the same form on both GPUs, and its numbers have to be measured on each. <!-- S4, S5 -->

**Does it repeat?** That is the last column of the ladder. Across three fresh processes on one
GPU, the step 4 results range over 0.02% for the power-bound GEMM, 0.34% for the 64 MiB read and
1.3% for the 1 MiB read, where step 0's ranged over 2.3%, 23% and 31% [[a]](#kt-b-endnote-a). That is the spread of
the method on one GPU. Another GPU, or one fixed allocation, is a different matter, and
[The top step is a choice](#kt-b-choose) has those numbers. <!-- LD5 -->

```{admonition} Key takeaways, the ladder
- Graph replay removes the host from the measurement, and rotating copies remove the cache. After those two, both reads are within 1% of the reference.
- A power-bound kernel also needs realistic inputs and a settled GPU: zeros alone reduce its reported time by 20% on MI355X.
- The steps do not add up, and the finished harness is a reference, not the true time.
```

(kt-b-boost)=

## The boost after idle time

After a pause, a power-bound kernel starts at a higher clock than it can sustain. We call that
temporary rise the *boost*. How long it lasts, and what follows it, differ between the two GPUs:
after the same 5 ms pause, the kernels of the next 20 ms run for less time on MI450 and for more
time on MI355X (Figure 6).

**Rule.** Say which idle pattern you measured. Launch back to back for a repeatable number, or
reproduce the workload's own gaps for a representative one.

(kt-b-check-idle)=

**Check: the idle share.** In a kernel trace of your harness (`rocprofv3 --kernel-trace`), add up the
kernels' durations and compare the sum with the wall time of the region. The idle share should be
what you meant to measure: it is under 1% for graph replay, and 86% for a plain loop of the 1 MiB
read [[a]](#kt-b-endnote-a).

**Why.** What the GPU allows next depends on the power it drew over the last few milliseconds. A
pause lowers that, so the next kernels start with room to spare. On MI450 they keep the higher clock
for about 20 ms. On MI355X only the first few launches use the room: the GPU then cuts the clock
below its steady level and lets it climb back over about 20 ms. The lower the mean power over the
10 ms before the restart, the larger that slowdown [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b).

| Pause before the kernels | MI355X | MI450 |
|---|---|---|
| 1 ms | 0.8% less time | 0.5 to 2.6% less time |
| 5 ms | 6.5% more time | about 6% less time |
| 20 ms | 14% more time | 15 to 16% less time |

**Table 4. Time per kernel over the 20 ms after a pause, against the steady level before it, for the power-bound GEMM [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b).**

```{figure} ./images/figure-6-boost-after-pause.svg
:align: center
:alt: Time per kernel of a power-bound GEMM against its level before a pause. After a 5 ms pause, MI355X runs a few shorter launches and then longer kernels for about 20 ms, while MI450 runs about 6% shorter kernels for about 20 ms. Averaged over the first 20 ms, the longer the pause, the more time MI355X reports and the less MI450 reports.

**Figure 6. After the same pause, MI450's kernels run for less time and MI355X's for more. The longer the pause, the larger both effects [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b).**
```

**An isolated burst gains, and a sustained run pays.** On MI355X the boost lasts about 0.75 ms,
which is four launches of this GEMM. So a burst of four GEMMs is all boost: after a gap of 100 µs
to 1 ms in which the GPU does almost nothing, each GEMM of the burst runs for 5.6 to 8.2% less time
than back to back, and for 3.1 to 4.4% less after a gap of 5 to 20 ms, each timed by its own
timestamps [[a]](#kt-b-endnote-a). A benchmark that times short, isolated bursts reports the boost, and one that
times a sustained run after the same gap reports the dip. The other kernels change less: after gaps
of 5 to 20 ms the GEMM below the power limit runs for 1.2 to 1.7% more time, and a 64 MiB read
stays within 0.6% [[a]](#kt-b-endnote-a).

**A timer around each call, with host gaps between calls, reports neither.** For the power-bound
GEMM it reports from 5.6% less to 15.6% more time than back to back, depending on the gap, because
it counts the gap and the GPU's wake-up as well as the kernel [[a]](#kt-b-endnote-a).

**A cold start is the longest pause.** MI450 boosts from cold, and for longer than after a short
pause: about 21% less time per kernel for the first 40 ms in the run of Figure 5
[[b]](#kt-b-endnote-b). On MI355X it depends on how deeply the GPU has idled. After 60 s of idle it has dropped to its
lowest idle clock, and the first replay, which includes waking from it, runs for 349 µs per kernel
against about 188 µs at the steady level [[a]](#kt-b-endnote-a).

Whether a scheduler, or a model's order of kernels, could place power-bound work after a light
phase to use MI450's boost is an open question. On MI355X the same placement increases the time of
the kernels that follow the first replay [[a]](#kt-b-endnote-a).


(kt-b-detours)=

## Detours: three ways to misread a good measurement

The ladder gives you a repeatable number. These three habits can still lead to the wrong conclusion
from it.

### Timing with a profiler attached

`rocprofv3` can record each kernel's start and end (a kernel trace), read hardware counters for
each kernel (counter collection, `--pmc`), or record the instructions of a few launches (a thread
trace). With counter collection, the tool reports a *shorter* time for the power-bound GEMM while
the run as a whole gets longer:

| Tool | GPU | Kernel | The tool's time, against no tool | The whole run, against no tool |
|---|---|---|---|---|
| Counter collection | MI355X | power-bound GEMM | 8.6 to 10.3% less | 1.14 to 1.29 times as long |
| Counter collection | MI355X | GEMM below the power limit | within 0.4% | 1.29 to 1.54 times as long |
| Counter collection | MI355X | 64 MiB read | 3.7 to 4.0% more | 4.6 to 7.6 times as long |
| Counter collection | MI450 | power-bound GEMM | 15 to 16% less | 1.9 to 3.0 times as long |
| Thread trace of three launches, with the kernel trace | MI450 | power-bound GEMM | 1.5% less | 1.01 times as long |

**Table 5. What a profiler does to the time it reports and to the run [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b).**
<!-- P1, P1b, P2 -->


**Why.** Counter collection leaves 41 to 78 µs of idle time after every kernel on MI355X. After idle
time a power-bound kernel runs at a higher clock, so the tool times a different run from the one you
care about [[a]](#kt-b-endnote-a).

**Rule.** Take times from a run with no profiler attached. Use counters for counts, never for time.
Back to back, the kernel trace reports at least about 4.2 µs per kernel, so in a graph use it only
for kernels that run for longer than about 5 µs [[a]](#kt-b-endnote-a). <!-- T4 -->

(kt-b-check-tool)=

**Check: with and without the tool.** Measure the wall time of the timed region with the tool and
without it. The two should agree within 1%.

### Holding the clock of a kernel you will run

Holding or capping the clock is common advice for repeatable benchmarks. Whether it helps depends on
one question: will this kernel, with this data, ever run for real? If it will, leave the clock
alone, because the clock the GPU gives the kernel is part of its performance.

Take the power-bound GEMM on random normal data and on the same data after a ReLU, which sets the
negative half to zero. A model could produce both. These runs, and those of the next section, used
newer driver and firmware than the rest of the post [[c]](#kt-b-endnote-c). On that software this GEMM reports about
221 µs, not 187 µs, so compare the numbers of these two sections only with each other.

At their default clocks, the post-ReLU input reports 21% less time (174.5 against 221.5 µs), because
its zeros draw less power and the GPU runs it at 1,725 MHz instead of 1,348 MHz. Under a clock cap
that brought it to 1,355 MHz, it reports 218.5 µs, within 1.3% of random normal [[c]](#kt-b-endnote-c). Holding the
clock shows that the two inputs need the same work. It hides the time either one will run for.
<!-- C9 -->

A cap also limits the clock without setting it: under a 1,680 MHz cap, the GEMM on random normal
data reached 1,274 MHz and reported 5.3% more time than at its default clock [[c]](#kt-b-endnote-c).

**Rule.** Time a kernel you will run at the default clock, with the data it will get, and report the
clock with the time.

### Trusting a stripped kernel at its own clock

Deleting instructions from a kernel is a common way to ask how much time they account for, and a
kernel stripped to its arithmetic is a common stand-in for a ceiling. The stripped kernel will never
run for real. It also draws less power, so the GPU runs it at a higher clock than the real kernel
ever gets. That is the other answer to the question above: for a kernel you won't run, match the
real kernel's clock.

We deleted every load from memory from the power-bound GEMM. With the loads gone, the arithmetic
runs on whatever is in the kernel's scratch memory, so we made two versions: one fills it with
random values first, and one leaves whatever the previous kernel left behind. We ran each under a
cap, read the clock it reached, and scaled its time to the real kernel's clock (Figure
7). At its own clock, the version fed random values reports 18.8% less time than the
real kernel, and the version fed stale values 14 to 30% less, depending on the kernel that ran
before it. At the real kernel's clock both report 3.4% less: the loads account for about 3% of the
time, and the rest was the clock [[c]](#kt-b-endnote-c). <!-- C9 -->

```{figure} ./images/figure-7-stripped-kernel.svg
:align: center
:alt: Bars of time per kernel for a power-bound GEMM and two versions with every load deleted. At their own clocks the stripped kernels report 14 to 30% less time than the real kernel. Scaled to the real kernel's clock, both report 3.4% less.

**Figure 7. At its own clock a stripped kernel reports 19% less time than the real kernel, or 14 to 30% less when it is fed stale values. At the real kernel's clock both versions report about 3% less [[c]](#kt-b-endnote-c).**
```

The same holds for a ceiling. At its own clock the stripped kernel reports 1,518 TFLOPS (trillions
of floating-point operations per second); at the real kernel's clock, 1,275 TFLOPS, and the real
kernel's 1,232 TFLOPS is 97% of that [[c]](#kt-b-endnote-c). For the same reason, compare a kernel with the peak, the
most the GPU's arithmetic units can do, at the clock it ran at: the power-bound GEMM reaches 58% of
the peak at the GPU's maximum clock, and 88% of the peak at its own clock [[a]](#kt-b-endnote-a). <!-- Q1 -->

**Rule.** Don't quote a stripped kernel's time or throughput at its own clock. Cap it, read the
clock it reached, scale its time to the real kernel's clock, and compare there.

(kt-b-choose)=

## The top step is a choice

The ladder ends at a repeatable number for a kernel alone. What stands on top of it depends on what
you want to know.

The checks in this post make a measurement repeat. They don't decide which conditions it should
reproduce. That is your choice, and it depends on the question you are asking.

### The reference repeats

Timed again in a new process, the power-bound GEMM's result repeats within about 0.2% on MI355X.
Over nine runs from cold, hot, and hot-then-idle starts, its standard deviation is 0.083% [[a]](#kt-b-endnote-a). On
MI450, a measurement from a cold GPU (20 s of warm-up, 5 s measured) differs from the same
measurement on a hot GPU by a median 0.17% [[b]](#kt-b-endnote-b).

The reference also ranks a known change the right way: on MI450, GEMMs with 3.1% less work reported
2.8 to 3.3% less time in 21 of 21 pairs. Single pairs scattered by about ±0.4%, so an improvement
of 0.5% needs several repeats of each version [[b]](#kt-b-endnote-b).

### A new allocation or another GPU changes it more

| What differs between two measurements | MI355X | MI450 |
|---|---|---|
| Nothing: same GPU and memory, measured again in the same run | standard deviation 0.08 to 0.09% | standard deviation 0.03 to 0.05% |
| The allocation: same GPU and data, new buffers | one set of buffers: up to 1.65% (a GEMM) and 1.4% (a read); eight rotating copies: about 0.2% (the GEMM) | eight rotating copies: 0.15% below the power limit, no difference when power-bound |
| The GPU: another GPU of the node, at the same time | 2.2% for the power-bound GEMM; 4.2% with `do_bench` | 1.5% for the power-bound GEMM; 3.6% below the power limit |

**Table 6. How much the same kernel's measured time changes with the memory, the allocation, or the GPU. The GPU row is the range over eight GPUs on MI355X and over four on MI450 [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b).**

**Rule.** Compare two versions on the same GPU, each over many separately allocated copies, and name
the GPU. Don't start other GPU processes on the node while you time: on MI355X, a process that
opens the GPU driver and exits pauses the running work on every busy GPU of the node for about
0.75 ms, and on MI450 we saw pauses of up to 0.4 ms [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b).

(kt-b-check-same-gpu)=

**Check: the same GPU.** Record the GPU's PCI address with every result. Both versions should have
the same one.

### What runs next to the kernel changes it most

Put other work around the power-bound GEMM and its measured time changes by up to 9%
(Figure 8). Here the GEMM shares the GPU half and half with a neighbor.
With a light kernel, one that keeps the GPU busy but draws little power, it reports about 9% less
time than alone. With a 64 MiB read it reports 6.5% less. With another power-bound GEMM there is no
measurable change (+0.1%, with a 95% interval of ±1.1 points) [[a]](#kt-b-endnote-a). The reason is the power limit:
the GEMM and a lighter neighbor together draw less than the GEMM alone, so the GPU runs at a higher
clock. The 64 MiB read and the GEMM below the power limit change by at most 0.84% and 0.6% with any
neighbor [[a]](#kt-b-endnote-a). On MI450, the power-bound GEMM reports 3.7% less time straight after a read [[b]](#kt-b-endnote-b).

```{figure} ./images/figure-8-repeatable-vs-realistic.svg
:align: center
:alt: Bars of the size of the change in a power-bound GEMM's measured time on MI355X. Repeating the measurement changes it by 0.19% in a new process and 2.2% on another GPU. Running it next to a 64 MiB read or a light kernel changes it by 6.5% and 9.0%.

**Figure 8. A repeatable number is not a representative one: a new process changes this kernel's measured time by 0.19%, and a light neighbor changes it by 9% [[a]](#kt-b-endnote-a).**
```

A real model puts the GPU in a different state from the isolated benchmark. Running Qwen3-30B-A3B on
MI355X:

| What ran | Clock (mean over the dies) | Share of time at the power limit |
|---|---|---|
| The model, decode | 2,340 to 2,390 MHz | 0 to 1.6% |
| The model, prefill | 1,790 to 2,310 MHz | 14 to 76% |
| The power-bound GEMM alone, back to back | 1,620 to 1,750 MHz | 96 to 100% |

**Table 7. The isolated GEMM is at the power limit 96 to 100% of the time. The model's decode phase is there 0 to 1.6% of the time [[a]](#kt-b-endnote-a).**

We did not time the same GEMM inside the model. Whether timing a kernel among its neighbors changes
which tile size or which optimizations win is an open question for a future post.

### Pick the measurement for your goal

| Goal | What to hold fixed | Cost of one measurement | Difference from the settled level, MI355X power-bound GEMM |
|---|---|---|---|
| A quick A/B: is version 2 faster? | graph replay, rotating copies, back to back, both versions alternating on one GPU | seconds | up to 1.4% from a cold start (0.5 s warm-up, 2 s measured) |
| A tuning sweep over many configurations | the same, and start every candidate from the same state | seconds each | within 0.13% queued behind the previous candidate; 0.6 to 0.9% after 60 s of idle |
| A reference number to publish | warm up until two windows agree, then measure | tens of seconds to minutes | 0.34% from a cold start |
| What the kernel does in the model | its real neighbors and the workload's own gaps | depends on the model | not comparable |

**Table 8. A measurement for each goal. On MI450, a 10 s warm-up and a 2 s measurement from cold differ from the hot result by a median 0.35%, and 20 s and 5 s by 0.17% [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b).**


(kt-b-checklist)=

## Check your own harness

Each rule in this post has a check that a person, a script, or a coding agent can run with public
tools. Run them on the kernel you tune most.

| Check | How | Pass |
|---|---|---|
| [The empty kernel](#kt-b-check-empty) | Time a kernel that does nothing with your harness | within 10% of the back-to-back floor: 1.55 µs on MI355X, 1.24 µs on MI450 |
| [With and without the tool](#kt-b-check-tool) | Compare the wall time of the timed region with the profiler on and off | within 1% |
| [A cached run](#kt-b-check-cached) | For a kernel whose inputs fit in the cache, time it on one set of buffers on purpose | the cached run reports less time than yours |
| [Twice the copies](#kt-b-check-copies) | Double the number of rotating copies and time again | the result changes by less than 0.5% |
| [The clock](#kt-b-check-clock) | Read the lowest of the eight clocks while the kernel runs back to back | reported with the time; both clocks given when two versions differ by more than 1% |
| [Two windows](#kt-b-check-settled) | Compare two consecutive measurement windows | they agree within your accuracy target, for example 0.25% |
| [The idle share](#kt-b-check-idle) | In a kernel trace, compare the sum of kernel durations with the wall time | the idle share is what you meant to measure |
| [The same GPU](#kt-b-check-same-gpu) | Record the GPU's PCI address with every result | both versions have the same address |

**Table 9. The eight checks [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b).**

### Try it

`[TRY-IT: NEEDS THE UPGRADED gfx950 TUTORIAL BENCHMARKS]` The benchmarks in
[`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials) will implement the
reference: graph replay of at least 4 ms, rotating copies, one read pass after filling them, a
warm-up, and the two-window stopping test.

```bash
git clone https://github.com/ROCm/gfx950-gluon-tutorials.git
cd gfx950-gluon-tutorials
# Placeholder: the harness at each step of the ladder, one flag per step, with the expected output beside each.
```


## Limitations

These bound what the measurements above support:

- **Scope.** One node of each GPU. FP16 GEMMs and reads only: the five kernels of
  [Table 2](#kt-b-kernels-and-words), each at one shape, plus the few others named in the text.
- **One process for most effects.** Most MI355X effects were measured in one process on one GPU, with
  the conditions alternating in 5 s blocks over four rounds. Effects under about 0.5% from such runs
  would need one process per condition to confirm.
- **Two software sets on MI355X.** The numbers that cite [[c]](#kt-b-endnote-c) come from one GPU after a driver and
  firmware update, with one run per clock setting. On that software the power-bound GEMM reports about
  221 µs, where the rest of the post reports 185 to 187 µs. Compare them only with each other.
- **The model run** used a different software stack, and we did not time the GEMM inside it.
- **MI450** results come from one session per kernel on one GPU, on pre-release hardware and software,
  and may change. On MI450, reads run for 0.4 to 0.7% more time (up to 3.4% for a 512 MiB read) when
  the same data is spread over more separate allocations. We have not found why [[b]](#kt-b-endnote-b).


(kt-b-summary)=

## Summary

A naive timing loop reported 699% more time than the finished harness for a launch-bound read, and
27.5% less for a power-bound GEMM. Graph replay took the host out of the measurement, and rotating
copies took the cache out: after those two steps both reads were within 1% of the reference. The
GEMM needed two more: realistic inputs, which changed it from 19.8% below the reference to 4.3%
above, and a warm-up to a settled GPU. The finished harness repeats within 0.02 to 1.3% across three fresh
processes on one GPU [[a]](#kt-b-endnote-a).

**Back to the two Triton timers.** Against our reference, the opening's disagreement is the ladder
in miniature:

| Kernel | `do_bench` | `do_bench_cudagraph` | Why they differ |
|---|---|---|---|
| 1 MiB read | 196% more | 14% less | `do_bench` counts the host's launch gaps (step 1); `do_bench_cudagraph` reads cached inputs (step 2) |
| 64 MiB read | 23% more | 10% less | per-call timing (step 1); cached inputs (step 2) |
| Power-bound GEMM | 1.3% less | 5.3% less | gaps between calls raise the clock ([the boost](#kt-b-boost)); cached inputs leave more power for compute |

**Table 10. The two Triton timing functions against our reference, each in its own three processes [[a]](#kt-b-endnote-a).**
<!-- H10 -->

Repeatable is not the same as representative. A 5 ms pause changes the next 20 ms by about 6%, in
opposite directions on MI355X and MI450, and the same GEMM reports 9% less time next to a light
kernel than alone [[a]](#kt-b-endnote-a), [[b]](#kt-b-endnote-b). Run [the eight checks](#kt-b-checklist) on your own harness, report the
clock with the time, and choose the baseline that answers your question.

## Additional Resources

- [`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials)
- [From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html)
- [Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
- [Using statistical methods to reliably compare algorithm performance with JAX Profiler on AMD GPUs](https://rocm.blogs.amd.com/artificial-intelligence/jax-profiler/README.html)
- [AgentKernelArena: Benchmarking AI Coding Agents for GPU Kernel Optimization on AMD Instinct GPUs](https://rocm.blogs.amd.com/software-tools-optimization/agent-kernel-arena/README.html)
- [rocprofv3 documentation](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/)
- [AMD SMI documentation](https://rocm.docs.amd.com/projects/amdsmi/en/latest/)


## Endnotes

(kt-b-endnote-a)=

[a] Test Environment, MI355X

Testing conducted by AMD from November 20 to December 9, 2026, on one node of eight MI355X GPUs.

*Kernels.* The five of Table 2: a 1 MiB and a 64 MiB read, and FP16 GEMMs of 64×65536×8192
(skinny), 2048×2048×8192 (below the power limit) and 4096×4096×8192 (power-bound). Other kernels
behind single results: an empty kernel; a 16 MiB read (the first reads after filling the copies); a
512×32768×8192 GEMM (the cache-modifier comparison); a 4096×4096×7168 GEMM and a tiled read (the
allocation comparison); and a kernel that spins on one workgroup (the light kernel,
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
the ladder, the comparison of timing methods, the `do_bench` comparisons, and the cache-modifier comparison. Other comparisons ran in one process, with the conditions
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

(kt-b-endnote-b)=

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

(kt-b-endnote-c)=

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
