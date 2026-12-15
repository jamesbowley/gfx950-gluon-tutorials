---
blogpost: true
blog_title: "What Your Kernel Time Depends On: Benchmarking GPU Kernels on AMD Instinct GPUs"
date: "DD Mon 2027"
author: "Author One, Author Two"
thumbnail: 'kernel-timing-thumbnail.png'
tags: "Performance, Benchmarking, Profiling, Optimization, Triton, Hardware"
category: "Software tools & optimizations"
target_audience: "GPU kernel developers, compiler engineers, and anyone writing or running a benchmark harness on AMD Instinct GPUs, including coding agents that tune kernels"
key_value_propositions: "Learn which benchmarking conditions change a measured kernel time by tens of percent, why each one does, and a rule and a check for each"
language: English
myst:
    html_meta:
        "author": "Author One, Author Two"
        "description lang=en": "Learn why GPU kernel timings on AMD Instinct GPUs can differ by 3.4x for the same kernel, and how to check the timer, the cache and the clock."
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

# What Your Kernel Time Depends On: Benchmarking GPU Kernels on AMD Instinct GPUs

<!-- Revised A, the three questions. IDs in comments are rows of outlines/claims_inventory.md. -->

On an AMD Instinct™ MI355X GPU, time one kernel with Triton's two timing functions and you get two
answers. `do_bench` reports **4% more time** than `do_bench_cudagraph` for a large matrix multiply
(GEMM), but **3.4 times as much** for a 1 MiB read. The kernel, GPU and input data are the same in each pair
[[a]](#kt-a-endnote-a). Which time is right? <!-- H10 -->

Neither, and both. `do_bench` times each call on its own, after flushing the cache.
`do_bench_cudagraph` times many calls back to back, on inputs that are already in cache. A benchmark
does not measure "the" time of a kernel. It measures the kernel under the conditions the benchmark
creates.

Figure 1 widens the comparison to seven timing methods. [Table 2](#kt-a-methods-table) explains
what each method does.

```{figure} ./images/figure-1-methods.svg
:align: center
:alt: Seven timing methods on MI355X report a longest time 564% above the shortest for the 1 MiB read, compared with spreads of 37% for the 64 MiB read, 29% for the skinny GEMM and 6% for the power-bound GEMM.

**Figure 1. The longest reported time is 564% above the shortest for the 1 MiB read, but only 6% above it for the power-bound GEMM [[a]](#kt-a-endnote-a).**
```
<!-- H10 -->

To understand why the times differ, ask [what the timer counts](#kt-a-part-1),
[whether the data is already in cache](#kt-a-part-2), and
[what clock the GPU runs at](#kt-a-part-3). For each, we show what changes the result and how to check it.

After the three parts, [The boost after idle time](#kt-a-boost) shows why even a short pause changes
the next result, and [the last section](#kt-a-choose) helps you choose between a repeatable number
and a representative one.

This post is for kernel developers, compiler engineers, and anyone who writes or runs a benchmark
harness, including coding agents that tune kernels. You need no hardware background. The GEMMs are
the kernels of
[From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html).
[Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
sets out the conditions for measuring the peak throughput of one GEMM; here we vary the conditions
and measure what each one changes.

(kt-a-kernels-and-words)=

**The kernels.** Most results come from one of five kernels, named for what limits them. A GEMM is a
matrix multiply, written M×N×K; all of ours use FP16.

| Kernel | What it is | What limits it | Time per kernel on MI355X |
|---|---|---|---|
| 1 MiB read | reads 1 MiB from memory | *launch-bound*: it finishes before the host can launch the next kernel | about 2 µs |
| 64 MiB read | reads 64 MiB from memory | *memory-bound*: how fast memory delivers data | about 12 µs |
| Skinny GEMM | a 64×65536×8192 GEMM, one short side | *memory-bound*: its inputs are larger than the GPU's cache | about 200 µs |
| GEMM below the power limit | a 2048×2048×8192 GEMM | its own compute, with the GPU at its full clock | about 140 µs |
| Power-bound GEMM | a 4096×4096×8192 GEMM | *power-bound*: at full clock it would draw more than the GPU's power limit, so the GPU lowers its clock | 185 to 187 µs |

**Table 1. The five kernels, named for what limits them [[a]](#kt-a-endnote-a).**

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


(kt-a-part-1)=

## Part 1: What did you time?

A timer on the host can count time in which the kernel was not running. For a kernel that finishes
in a few microseconds, that can be most of the reported time.

(kt-a-methods-table)=

### Where each method puts the timer

| Method | Where the timer starts and stops | What it does to the inputs |
|---|---|---|
| `do_bench` | around each call | one set of inputs; before every call, a separate kernel writes zeros over a 256 MiB buffer to flush the cache |
| `do_bench_cudagraph` | around each replay of a graph of *n* calls, divided by *n* | one set of inputs; no flush |
| `do_bench_proton` | each kernel's own start and end timestamps, read through Triton's profiler | the same as `do_bench` |
| Event pair per kernel | around each call | one set of inputs; no flush |
| Event pair per loop | around a plain loop of calls, divided by the number of calls | one set of inputs; no flush |
| `rocprofv3` kernel trace | each kernel's own start and end timestamps, recorded by the GPU, in a plain loop | one set of inputs; no flush |
| Graph replay over rotating copies (our reference) | around many replays of a graph of at least 4 ms, divided by the number of launches | rotating copies of every input and output; no flush |

**Table 2. The seven methods of Figure 1.**

Triton's autotuner times every configuration with `do_bench` unless you pass another function
through its `do_bench=` argument, so the timing method can change which configuration it selects.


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


### A timer around a host loop counts the GPU's idle time

**What we saw.** One event pair around a plain loop reports 8.93 µs per kernel for the 1 MiB read.
By its own start and end timestamps, from a kernel trace of that loop, the kernel runs for 2.65 µs.
Back to back, our reference reports 2.23 µs per kernel [[a]](#kt-a-endnote-a). <!-- H10 -->

**Why.** The host needs longer to launch a kernel than this kernel needs to run: we measured 2.5 µs
per launch from C++ and 7.2 µs through Triton [[a]](#kt-a-endnote-a). So the GPU finishes, waits for the next launch,
and the timer around the loop counts the wait (Figure 2, panel A). A graph removes the
wait, because one host call launches the whole sequence (panel B). <!-- T2 -->

```{figure} ./images/figure-2-loop-vs-graph.svg
:align: center
:alt: Two timelines of the same 180 microseconds. In a plain loop each host call launches one short kernel, and the GPU is idle between kernels. In graph replay each host call launches sixteen kernels that run back to back.

**Figure 2. In a plain loop the GPU is idle most of the time, waiting for the host. In a graph, the kernels run back to back. These are `rocprofv3 --sys-trace` excerpts of the 1 MiB read; tracing stretches the host calls, to a kernel about every 14 µs here against 8.93 µs untraced [[a]](#kt-a-endnote-a).**
```

Longer kernels are affected too when each call is timed on its own. On the same cached inputs, an
event pair per kernel reports 12.52 µs for the 64 MiB read, and one event pair around the whole loop
reports 10.57 µs: each timed call carries about 2 µs that is not the kernel. `do_bench`, which also
times each call, reports 23% more time than our reference for this read, and 26% more when its flush
is replaced by a read, so the flush is not the cause [[a]](#kt-a-endnote-a). Per-kernel times also hide the gaps: with
an event pair around every kernel, the whole loop runs for 3 to 43% longer than its per-kernel
times add up to, most for the two reads [[a]](#kt-a-endnote-a). <!-- H10, F1b, T8 -->

**Rule.** Replay the kernels as a graph of at least 4 ms of work, inside one event pair. Each replay
adds 2.4 to 3.3 µs of GPU time, which is under 0.1% of 4 ms [[a]](#kt-a-endnote-a). <!-- T5 -->

(kt-a-check-empty)=

**Check: the empty kernel.** Time a kernel that does nothing with your harness. The result should be
within 10% of the back-to-back floor, which is the smallest time per kernel you can reach by making
the graph longer: 1.55 µs on MI355X and 1.24 µs on MI450. Our graph replay reports 1.56 µs. A plain
loop reports 9.3 µs and fails [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b). <!-- K1, T4, T6 -->

### A profiler changes the run it measures

`rocprofv3` can record each kernel's start and end (a kernel trace), read hardware counters for
each kernel (counter collection, `--pmc`), or record the instructions of a few launches (a thread
trace).

**What we saw.** With counter collection, the tool reports a *shorter* time for the power-bound GEMM
while the run as a whole gets longer:

| Tool | GPU | Kernel | The tool's time, against no tool | The whole run, against no tool |
|---|---|---|---|---|
| Counter collection | MI355X | power-bound GEMM | 8.6 to 10.3% less | 1.14 to 1.29 times as long |
| Counter collection | MI355X | GEMM below the power limit | within 0.4% | 1.29 to 1.54 times as long |
| Counter collection | MI355X | 64 MiB read | 3.7 to 4.0% more | 4.6 to 7.6 times as long |
| Counter collection | MI450 | power-bound GEMM | 15 to 16% less | 1.9 to 3.0 times as long |
| Thread trace of three launches, with the kernel trace | MI450 | power-bound GEMM | 1.5% less | 1.01 times as long |

**Table 3. What a profiler does to the time it reports and to the run [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b).**
<!-- P1, P1b, P2 -->


**Why.** Counter collection leaves 41 to 78 µs of idle time after every kernel on MI355X [[a]](#kt-a-endnote-a). After
idle time a power-bound kernel runs at a higher clock ([Part 3](#kt-a-part-3)), so the tool times a
different run from the one you care about. A kernel below the power limit has no clock to gain, so
its reported time is unchanged.

**Rule.** Take times from a run with no profiler attached. Use counters for counts, never for time.
Back to back, the kernel trace reports at least about 4.2 µs per kernel, so in a graph use it only
for kernels that run for longer than about 5 µs [[a]](#kt-a-endnote-a). <!-- T4 -->

(kt-a-check-tool)=

**Check: with and without the tool.** Measure the wall time of the timed region with the tool and
without it. The two should agree within 1%.

```{note}
`do_bench_proton` reads each kernel's own timestamps, so it leaves out the launch gaps that `do_bench`
counts, but it keeps the flush. On AMD GPUs it needs `ROCR_VISIBLE_DEVICES` rather than
`HIP_VISIBLE_DEVICES`, and a Proton session started before the first GPU call. It lengthens other
short kernels in its process, so time nothing else there [[a]](#kt-a-endnote-a).
```
<!-- H8, H9 -->


```{admonition} Key takeaways, Part 1
- A timer around a host loop, or around each call, counts the time the GPU waits for the host. Replay a graph of at least 4 ms inside one event pair.
- Anything that puts idle time between kernels changes the run. Take times with no profiler attached.
```

(kt-a-part-2)=

## Part 2: Where did the data come from?

A kernel that finds its inputs in cache does less work than one that fetches them from memory. A
harness can put them there by accident, by reusing buffers, or keep them out at a cost, by flushing
before every call. Figure 3 shows both: the first reports less time than our reference,
the second more.

```{figure} ./images/figure-3-cache-state.svg
:align: center
:alt: Bars of the change in reported time on MI355X. One set of buffers reports 5 to 10% less time than rotating copies. A writing flush before every call reports 21% more for the skinny GEMM. Loads with the .cg cache modifier report 3.2% more time with rotating copies and 6.4% less with do_bench.

**Figure 3. Reusing one set of buffers reports less time than rotating copies. A writing flush before every call reports more, and it can turn a 3.2% loss into a 6.4% gain [[a]](#kt-a-endnote-a).**
```

### One set of buffers keeps the data in cache

**What we saw.** Replaying one set of buffers instead of rotating copies reduces the reported time by
9.9% for the 64 MiB read, 9.4% for the GEMM below the power limit and 5.3% for the power-bound GEMM
[[a]](#kt-a-endnote-a). <!-- R1 -->

**Why.** From the second launch on, the inputs are read from cache instead of memory. That only
helps when they fit. Skinny GEMMs with small inputs (K from 256 to 2,048) report 23 to 34% less time
on one set of buffers. The skinny GEMM of this post has inputs larger than the cache, and in a
plain loop it reports the same time on one set as our reference does, within 0.3% [[a]](#kt-a-endnote-a).
<!-- R1a, H10 -->

The power-bound GEMM gains for a different reason. It needs the same cycles on one set of buffers,
within 0.2%. But it reads less from memory (139 against 908 GB/s), so memory draws less power (56
against 113 W), which leaves more of the 1,400 W limit for compute. Its clock rises from 1,609 to
1,695 MHz [[a]](#kt-a-endnote-a). <!-- R1 -->

**Rule.** Rotate through several copies of every tensor the kernel uses, outputs included.

### How many copies, and one read before timing

Use enough copies that 512 MiB of other data passes between two uses of the same copy. That is twice
the size of the largest cache on MI355X, because data that has been read more than once stays
cached through about that much other traffic. On MI450 the figure is 384 MiB. For a tensor of a
given size:

```text
copies = ceil(512 MiB / tensor size) + 1        # 9 copies of a 64 MiB tensor
```

Use at least 8 copies even of large tensors. Where each copy lands in memory changes the result, and
we do not know why. Single sets of identical data report times up to 1.65% apart for a GEMM;
averaging over 8 copies reduces that to about 0.2% [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b). <!-- R3, A2 -->

On MI355X, read 256 MiB once after filling the copies and before timing. The data just written waits
in the cache and is written back to memory while the next kernels run, so the first 256 MiB of reads
run for 1.5 to 1.9 times as long as later ones. One read pass removes it [[a]](#kt-a-endnote-a). On another GPU, check
whether the first launches after filling the copies run for longer than later ones. <!-- R4 -->

(kt-a-check-cached)=

**Check: a cached run.** For a kernel whose inputs fit in the cache, time it on one set of buffers
on purpose. It should report less time than your harness does. No public counter told a cached run
from an uncached one on MI355X, so this is a timing check. <!-- K2 -->

(kt-a-check-copies)=

**Check: twice the copies.** Double the number of copies and time again. The result should change by
less than 0.5%. <!-- K3 -->

### A flush before every call is a kernel too

**What we saw.** `do_bench` writes 256 MiB of zeros before every call. For the skinny GEMM it reports
21% more time than our reference. With that flush replaced by a 512 MiB read it reports 0.9% more,
and with no flush 0.5% more [[a]](#kt-a-endnote-a). So the writing is the cause, not the per-call timer.
`do_bench_proton` uses the same flush and reports 19% more. <!-- F1a, H8 -->

**Why.** Three steps: the flush writes zeros; the written data waits in the cache; then the timed
kernel's own data pushes it out, and the write-back to memory happens inside the timed kernel. The
kernel is charged for work the flush started.

**It can reverse a tuning decision.** Triton's `.cg` cache modifier marks loads that keep less of
what they read in the cache. For a 512×32768×8192 GEMM, `.cg` loads report 3.2% *more* time than
default loads when timed with rotating copies, and 6.4% *less* when timed with `do_bench` (4.9 to
8.8% less in three processes) [[a]](#kt-a-endnote-a). Loads that keep less in cache push out less of the flush's data,
so less of the flush's work is charged to them. An autotuner that tries cache modifiers under
`do_bench` would pick `.cg` for the wrong reason. <!-- F7 -->

**It depends on the GPU.** On the pre-release MI450 we tested, the same flush has no effect: data
written a whole cache line at a time does not stay in the cache as changed data, so the inputs are
still cached when the timed call starts, as with no flush [[b]](#kt-a-endnote-b). <!-- F5 -->

**Skipping the flush is not enough.** `do_bench_cudagraph` has no flush but reuses one set of inputs,
and reports 10% less time than our reference for the 64 MiB read [[a]](#kt-a-endnote-a). <!-- F1c -->

**Rule.** Rotate copies instead of flushing before each call. The same goes for the kernel's code:
to measure what it adds when the code is not already cached, time the kernel among its real
neighbors, not after a flush.

```{admonition} Key takeaways, Part 2
- Rotate through enough copies of every tensor to pass 512 MiB between two uses of a copy on MI355X, and at least 8.
- A flush is a kernel too. A writing flush before every call adds 21% to one kernel's reported time and can reverse a tuning decision.
```

(kt-a-part-3)=

## Part 3: What clock did it run at?

Suppose the timer counts only the kernel and the data is not cached, and the time still changes.
Then look at the clock.

A GPU does not run at one speed. Its compute logic runs at a clock that the GPU sets from moment to
moment, up to about 2,400 MHz on MI355X, so that the chip stays within its power limit and its
temperature limits [[a]](#kt-a-endnote-a). A kernel's time is the work it does, counted in clock cycles, divided by
that clock:

```text
time = cycles / clock          # for example, 300,000 cycles / 1,500 MHz = 200 µs
```

We don't count cycles directly. We compute them as the measured time multiplied by the measured
clock. The count is not quite fixed: at high clocks the same instructions need more cycles (9.5%
more at 2,182 MHz than at 1,589 MHz for one GEMM [[a]](#kt-a-endnote-a)), so a time can be converted from one clock to
another only when the two are a few percent apart. Three things change the clock:

- **The power limit.** A *power-bound* kernel would draw more than the limit at full clock, so the
  GPU lowers the clock until it fits. Anything that makes the kernel draw less raises its clock:
  input data in which fewer bits change, fewer instructions, a lighter neighbor, an idle gap. A
  kernel *below the power limit* is already near full clock: zero-filled inputs reduce its time by
  3.1%, against 20% for the power-bound GEMM [[a]](#kt-a-endnote-a). The limit is shared, too: on MI450, the GEMM
  below the power limit reports 2.8% more time straight after a power-bound GEMM, because together
  they reach it [[b]](#kt-a-endnote-b). <!-- N2, I1, I1b -->
- **Heat.** A hotter chip runs at a lower clock, even below the power limit. On MI450, a flush
  kernel before every launch heats the chip, and the GEMM below the power limit reports 3.6% more
  time [[b]](#kt-a-endnote-b). <!-- F2 -->
- **History.** What the GPU allows next depends on the power it drew a moment ago.
  [The boost after idle time](#kt-a-boost) covers this.


(kt-a-check-clock)=

**Check: report the clock.** While the kernel runs back to back for a few seconds, run
`amd-smi metric -g <gpu> --clock` a few times. It prints eight clocks, `gfx_0` to `gfx_7`, one for
each compute die. Use the lowest: a kernel with work on every die ends when its slowest die
finishes. Checked against counters read inside the kernel, the lowest reading is within 0.3% of the
kernel's own clock for a kernel below the power limit, and 1.5 to 2% too high for a kernel at it.
With idle gaps or another kernel in the sampling window, it is the clock of whatever ran, and read
35 to 44% too high [[c]](#kt-a-endnote-c). Report the clock with the time, and report both clocks when two versions
ran more than 1% apart.

```{note}
With amdgpu 6.19.14 and AMD SMI 26.5.0 [[c]](#kt-a-endnote-c), `amd-smi metric` did not disturb running work in 10 of
10 trials. With the older driver of [[a]](#kt-a-endnote-a) (amdgpu 6.16.6) it paused the work on every busy GPU of
the node, so there, read the clock in a separate run of the same kernel.
```

<!-- K4, C5, C6, O1 -->

### Unrealistic inputs change the clock, not the instructions

**What we saw.** With all-zero inputs, the power-bound GEMM reports 20% less time than with random
normal inputs on MI355X, and 33% less on MI450 [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b). The skinny GEMM, which is memory-bound,
changes by at most 0.41% with any fill, and the GEMM below the power limit reports 3.1% less time
with zeros [[a]](#kt-a-endnote-a). <!-- I1, I1b, I2 -->

**Why.** The instructions are identical. With zeros, fewer bits change from one operation to the
next, the kernel draws less power, and the GPU runs it at a higher clock: 2,182 MHz against
1,589 MHz. At that clock the same instructions need 9.5% more cycles, which is why the time falls
by 20% and not by more [[a]](#kt-a-endnote-a).

**Rule.** Use input data with the statistics of the real workload. Random normal is a reasonable
default for activations; the `trig_float` pattern of the Max-FLOPs post reports a time within 0.83%
of it for the power-bound GEMM [[a]](#kt-a-endnote-a).

### Before you hold the clock, ask whether the kernel will run for real

Holding or capping the clock is common advice for repeatable benchmarks. Whether it helps depends on
one question: will this kernel, with this data, ever run for real?

- **If it will, leave the clock alone.** The clock the GPU gives the kernel is part of its
  performance.
- **If it won't, match the real kernel's clock.** A kernel with instructions deleted, or one fed
  stand-in data, gets a clock the real kernel never will.

The next two sections show one example of each. Their runs used newer driver and firmware than the
rest of the post [[c]](#kt-a-endnote-c). On that software this GEMM reports about 221 µs, not 185 to 187 µs, so
compare the numbers of these two sections only with each other.

### A kernel you will run: time it at the default clock

Take the power-bound GEMM with three kinds of input: random normal data; the same data after a ReLU,
which sets the negative half to zero; and data that is 0 or 1 at random. A model could produce the
first two. The instructions are the same for all three.

| Input | Clock at the default setting | Time per kernel | Cycles (time × clock) |
|---|---|---|---|
| Random normal | 1,348 MHz | 221.5 µs | 298,500 |
| After a ReLU | 1,725 MHz | 174.5 µs | 301,000 |
| 0 or 1 at random | 2,070 MHz | 153.9 µs | 318,700 |

**Table 4. One kernel, three inputs, at the default clock. Cycles are computed from unrounded values [[c]](#kt-a-endnote-c).**
<!-- C9 -->

**At their default clocks, post-ReLU data reports 21% less time.** Its zeros draw less power, so the
GPU runs it at 1,725 MHz instead of 1,348 MHz. Both inputs are real, so the 21% is real: it is the
time you get in use.

**At the same clock, the two report the same time.** A clock cap is a setting that limits the clock;
the kernel then settles somewhere below it. Under a 1,680 MHz cap, the post-ReLU run reached
1,355 MHz and reported 218.5 µs, within 1.3% of random normal's 221.5 µs at 1,348 MHz (Figure
5) [[c]](#kt-a-endnote-c). Holding the clock shows that the two inputs need the same work. It hides the
time either one will run for.

```{figure} ./images/figure-4-clock-and-inputs.svg
:align: center
:alt: Time per kernel against the clock reached, for one power-bound GEMM with three inputs on MI355X. At their default clocks the inputs report 221.5, 174.5 and 153.9 microseconds at 1,348, 1,725 and 2,070 MHz. Under clock caps all three lie on one curve of equal work.

**Figure 4. The input data chooses the clock, and the clock sets the time. At the same clock the three inputs report the same time; at their default clocks the other two report 21% and 30% less than random normal [[c]](#kt-a-endnote-c).**
```

**The curve bends at high clocks.** At 2,070 MHz the 0-or-1 input needs 6.8% more cycles than random
normal for the same instructions [[c]](#kt-a-endnote-c). A likely reason is memory, which speeds up less than the
compute clock does (a 64 MiB read reports only 6% more time when the clock falls by 31% [[a]](#kt-a-endnote-a)); we
have not confirmed this with a trace. So a time measured at one clock cannot be converted to a
clock more than a few percent away by the ratio of the clocks.

**Rule.** Time a kernel you will run at the default clock, with the data it will get, and report the
clock with the time.

### A kernel you won't run: match the real kernel's clock

Deleting instructions from a kernel is a common way to ask how much time they account for, and a
kernel stripped to its arithmetic is a common stand-in for a ceiling. With every load deleted, our
GEMM reports 18.8% less time. At the real kernel's clock it reports 3.4% less: most of the
difference was the clock [[c]](#kt-a-endnote-c).

The stripped kernel computes wrong results, so it will never run for real. It also draws less power,
so the GPU runs it at a higher clock than the real kernel ever gets.

We deleted every load from memory from the power-bound GEMM, in two ways. In the first, a short fill
at the start of the kernel writes random values for it to multiply. The fill adds 0.7% to the real
kernel's time, so we compare with a real kernel that carries the same fill. In the second, the
kernel multiplies whatever the previous kernel left behind.

A cap limits the clock; it does not set it. Under the 1,680 MHz cap, the real kernel itself reached
1,274 MHz and reported 5.3% more time than at its default clock [[c]](#kt-a-endnote-c). So for each stripped kernel we
set a cap, read the clock the kernel reached, and scaled its time to the real kernel's default clock
(Figure 5).

| Kernel | Clock | Time per kernel | Against the real kernel |
|---|---|---|---|
| Real kernel, with the fill | 1,355 MHz | 223.0 µs | |
| Stripped, random values, default clock | 1,625 MHz | 181.1 µs | 18.8% less |
| Stripped, random values, at the real kernel's clock | 1,355 MHz | 215.5 µs | 3.4% less |
| Real kernel | 1,352 MHz | 221.6 µs | |
| Stripped, stale values, default clock | varies | 155.3 to 190.5 µs | 14 to 30% less |
| Stripped, stale values, at the real kernel's clock | 1,352 MHz | 214.0 µs | 3.4% less |

**Table 5. Two stripped kernels at their own clocks and at the real kernel's. The scaled rows are the time under a 1,680 MHz cap multiplied by the clock reached (1,332 and 1,318 MHz) and divided by the real kernel's clock, from unrounded values [[c]](#kt-a-endnote-c).**
<!-- C9 -->

```{figure} ./images/figure-5-stripped-kernel.svg
:align: center
:alt: Bars of time per kernel for a power-bound GEMM and two versions with every load deleted. At their own clocks the stripped kernels report 14 to 30% less time than the real kernel. Scaled to the real kernel's clock, both report 3.4% less.

**Figure 5. At its own clock a stripped kernel reports 19% less time than the real kernel, or 14 to 30% less when it is fed stale values. At the real kernel's clock both versions report about 3% less [[c]](#kt-a-endnote-c).**
```

**Stale values make the default-clock result depend on the kernel before.** In the four measured
rounds the stripped kernel ran for 190.5 µs after a GEMM on random normal data and 155.3 µs after
one on post-ReLU data. At the real kernel's clock that no longer matters [[c]](#kt-a-endnote-c).

**Scaling is safe over a small step only.** The capped clocks and the real kernel's clock are about
2% apart, and cycles do not change over so small a step; the 0-or-1 input above was 54% away. As a
like-for-like check, under the same cap the stripped kernels need 2.6% fewer cycles than the real
kernel [[c]](#kt-a-endnote-c). On MI450, check what else a cap changes: a second clock, which memory access depends
on, was higher for the capped stripped kernel than for the real kernel at its default clock (1,727
against 1,389 MHz) [[b]](#kt-a-endnote-b).

**A ceiling needs the same step.** At its own clock the stripped kernel reports 1,518 TFLOPS. At the
real kernel's clock it reports 1,275 TFLOPS, and the real kernel's 1,232 TFLOPS is 97% of that [[c]](#kt-a-endnote-c).
For the same reason, compare a kernel with the peak at the clock it ran at: on the older software
the power-bound GEMM reaches 58% of the peak computed at the GPU's maximum clock, and 88% at its
own [[a]](#kt-a-endnote-a). <!-- Q1 -->

**Rule.** Don't quote a stripped kernel's time or throughput at its own clock. Cap it, read the
clock it reached, scale its time to the real kernel's clock, and compare there.

### Give the GPU time to settle

A GPU that has just started working is not in the state it will be in a minute later, and Figure
7 shows two time scales.

```{figure} ./images/figure-6-warmup-from-cold.svg
:align: center
:alt: Time per kernel against each run's settled level for a power-bound GEMM started on a cold GPU. In the first 0.1 s, MI355X runs up to 40% above its settled level and MI450 about 21% below. Both then approach their settled levels over tens of seconds.

**Figure 6. In the first 0.1 s the clock is still finding its level. After that the kernel's time approaches its settled level over tens of seconds as the GPU heats. A short measurement reports one point on this curve [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b).**
```

**What we saw.**

- **The first 0.1 s.** On a cold MI355X the kernels run for up to 40% longer than they will once
  settled [[a]](#kt-a-endnote-a).
- **A slow drift.** The power-bound GEMM's time then rises by 0.8 to 0.9% over the first 60 s as the
  chip heats. A short measurement reports a point on that drift: after a 0.5 s warm-up, a 2 s
  measurement differs from the run's settled level (the mean of its last minute) by up to 1.4%, and
  on average it reports 1.15% less [[a]](#kt-a-endnote-a). The same measurement differs by up to 1.15% for the 64 MiB
  read and 0.23% for the GEMM below the power limit.
- **The starting state.** With 2 s discarded and 10 s measured, a run queued straight behind other
  heavy work is within 0.13% of its settled level. After 60 s of idle it reports 0.6 to 0.9% less,
  as much as from cold [[a]](#kt-a-endnote-a).
- **A slow cycle.** MI355X's clock also cycles about every 33 s, which changes the power-bound
  GEMM's time by 0.06 to 0.21%. We have not identified the cause [[a]](#kt-a-endnote-a).
<!-- S1, S2, S3, S6 -->

**On MI450** the same two time scales appear, with no slow cycle. In its first 0.3 s the kernel's
time swings between the settled level and 5% below it. In four cold starts, it was within 0.25% of
its settled level after 16 to 32 s, and a 20 s warm-up and a 5 s measurement reported 0.17 to 0.27%
less time than the settled level in every start [[b]](#kt-a-endnote-b). <!-- S4, S5 -->

**Rule.** Start every measurement from the same state. Discard a warm-up, then measure until two
consecutive windows agree. Our MI355X reference uses windows of 10 s, or 33 s for a power-bound
kernel so that each covers a whole slow cycle, and stops when two agree within 0.25%. From a cold
start that is within 0.34% of the settled level, for 74 s of GPU time instead of 2 s [[a]](#kt-a-endnote-a). <!-- W2 -->

(kt-a-check-settled)=

**Check: two windows.** Two consecutive measurement windows should agree within your accuracy
target, for example 0.25% for a reference number. <!-- K7 -->

The rule has the same form on both GPUs, and its numbers have to be measured on each.

```{admonition} Key takeaways, Part 3
- Time is cycles divided by clock, and the GPU sets the clock from the power the kernel draws.
- A kernel you will run: time it at the default clock, with real data, and report the clock.
- A kernel you won't run, such as a stripped one: bring it to the real kernel's clock before you compare.
- Warm up from a known state, and stop when two windows agree.
```

(kt-a-boost)=

## The boost after idle time

After a pause, a power-bound kernel starts at a higher clock than it can sustain. We call that
temporary rise the *boost*. How long it lasts, and what follows it, differ between the two GPUs:
after the same 5 ms pause, the kernels of the next 20 ms run for less time on MI450 and for more
time on MI355X (Figure 7).

**Rule.** Say which idle pattern you measured. Launch back to back for a repeatable number, or
reproduce the workload's own gaps for a representative one.

(kt-a-check-idle)=

**Check: the idle share.** In a kernel trace of your harness (`rocprofv3 --kernel-trace`), add up the
kernels' durations and compare the sum with the wall time of the region. The idle share should be
what you meant to measure: it is under 1% for graph replay, and 86% for a plain loop of the 1 MiB
read [[a]](#kt-a-endnote-a).

**Why.** What the GPU allows next depends on the power it drew over the last few milliseconds. A
pause lowers that, so the next kernels start with room to spare. On MI450 they keep the higher clock
for about 20 ms. On MI355X only the first few launches use the room: the GPU then cuts the clock
below its steady level and lets it climb back over about 20 ms. The lower the mean power over the
10 ms before the restart, the larger that slowdown [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b).

| Pause before the kernels | MI355X | MI450 |
|---|---|---|
| 1 ms | 0.8% less time | 0.5 to 2.6% less time |
| 5 ms | 6.5% more time | about 6% less time |
| 20 ms | 14% more time | 15 to 16% less time |

**Table 6. Time per kernel over the 20 ms after a pause, against the steady level before it, for the power-bound GEMM [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b).**

```{figure} ./images/figure-7-boost-after-pause.svg
:align: center
:alt: Time per kernel of a power-bound GEMM against its level before a pause. After a 5 ms pause, MI355X runs a few shorter launches and then longer kernels for about 20 ms, while MI450 runs about 6% shorter kernels for about 20 ms. Averaged over the first 20 ms, the longer the pause, the more time MI355X reports and the less MI450 reports.

**Figure 7. After the same pause, MI450's kernels run for less time and MI355X's for more. The longer the pause, the larger both effects [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b).**
```

**An isolated burst gains, and a sustained run pays.** On MI355X the boost lasts about 0.75 ms,
which is four launches of this GEMM. So a burst of four GEMMs is all boost: after a gap of 100 µs
to 1 ms in which the GPU does almost nothing, each GEMM of the burst runs for 5.6 to 8.2% less time
than back to back, and for 3.1 to 4.4% less after a gap of 5 to 20 ms, each timed by its own
timestamps [[a]](#kt-a-endnote-a). A benchmark that times short, isolated bursts reports the boost, and one that
times a sustained run after the same gap reports the dip. The other kernels change less: after gaps
of 5 to 20 ms the GEMM below the power limit runs for 1.2 to 1.7% more time, and a 64 MiB read
stays within 0.6% [[a]](#kt-a-endnote-a).

**A timer around each call, with host gaps between calls, reports neither.** For the power-bound
GEMM it reports from 5.6% less to 15.6% more time than back to back, depending on the gap, because
it counts the gap and the GPU's wake-up as well as the kernel [[a]](#kt-a-endnote-a).

**A cold start is the longest pause.** MI450 boosts from cold, and for longer than after a short
pause: about 21% less time per kernel for the first 40 ms in the run of Figure 6
[[b]](#kt-a-endnote-b). On MI355X it depends on how deeply the GPU has idled. After 60 s of idle it has dropped to its
lowest idle clock, and the first replay, which includes waking from it, runs for 349 µs per kernel
against about 188 µs at the steady level [[a]](#kt-a-endnote-a).

Whether a scheduler, or a model's order of kernels, could place power-bound work after a light
phase to use MI450's boost is an open question. On MI355X the same placement increases the time of
the kernels that follow the first replay [[a]](#kt-a-endnote-a).


(kt-a-choose)=

## Repeatable or representative: choose what to reproduce

The checks in this post make a measurement repeat. They don't decide which conditions it should
reproduce. That is your choice, and it depends on the question you are asking.

### The reference repeats

Timed again in a new process, the power-bound GEMM's result repeats within about 0.2% on MI355X.
Over nine runs from cold, hot, and hot-then-idle starts, its standard deviation is 0.083% [[a]](#kt-a-endnote-a). On
MI450, a measurement from a cold GPU (20 s of warm-up, 5 s measured) differs from the same
measurement on a hot GPU by a median 0.17% [[b]](#kt-a-endnote-b).

The reference also ranks a known change the right way: on MI450, GEMMs with 3.1% less work reported
2.8 to 3.3% less time in 21 of 21 pairs. Single pairs scattered by about ±0.4%, so an improvement
of 0.5% needs several repeats of each version [[b]](#kt-a-endnote-b).

### A new allocation or another GPU changes it more

| What differs between two measurements | MI355X | MI450 |
|---|---|---|
| Nothing: same GPU and memory, measured again in the same run | standard deviation 0.08 to 0.09% | standard deviation 0.03 to 0.05% |
| The allocation: same GPU and data, new buffers | one set of buffers: up to 1.65% (a GEMM) and 1.4% (a read); eight rotating copies: about 0.2% (the GEMM) | eight rotating copies: 0.15% below the power limit, no difference when power-bound |
| The GPU: another GPU of the node, at the same time | 2.2% for the power-bound GEMM; 4.2% with `do_bench` | 1.5% for the power-bound GEMM; 3.6% below the power limit |

**Table 7. How much the same kernel's measured time changes with the memory, the allocation, or the GPU. The GPU row is the range over eight GPUs on MI355X and over four on MI450 [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b).**

**Rule.** Compare two versions on the same GPU, each over many separately allocated copies, and name
the GPU. Don't start other GPU processes on the node while you time: on MI355X, a process that
opens the GPU driver and exits pauses the running work on every busy GPU of the node for about
0.75 ms, and on MI450 we saw pauses of up to 0.4 ms [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b).

(kt-a-check-same-gpu)=

**Check: the same GPU.** Record the GPU's PCI address with every result. Both versions should have
the same one.

### What runs next to the kernel changes it most

Put other work around the power-bound GEMM and its measured time changes by up to 9%
(Figure 8). Here the GEMM shares the GPU half and half with a neighbor.
With a light kernel, one that keeps the GPU busy but draws little power, it reports about 9% less
time than alone. With a 64 MiB read it reports 6.5% less. With another power-bound GEMM there is no
measurable change (+0.1%, with a 95% interval of ±1.1 points) [[a]](#kt-a-endnote-a). The reason is the power limit:
the GEMM and a lighter neighbor together draw less than the GEMM alone, so the GPU runs at a higher
clock. The 64 MiB read and the GEMM below the power limit change by at most 0.84% and 0.6% with any
neighbor [[a]](#kt-a-endnote-a). On MI450, the power-bound GEMM reports 3.7% less time straight after a read [[b]](#kt-a-endnote-b).

```{figure} ./images/figure-8-repeatable-vs-realistic.svg
:align: center
:alt: Bars of the size of the change in a power-bound GEMM's measured time on MI355X. Repeating the measurement changes it by 0.19% in a new process and 2.2% on another GPU. Running it next to a 64 MiB read or a light kernel changes it by 6.5% and 9.0%.

**Figure 8. A repeatable number is not a representative one: a new process changes this kernel's measured time by 0.19%, and a light neighbor changes it by 9% [[a]](#kt-a-endnote-a).**
```

A real model puts the GPU in a different state from the isolated benchmark. Running Qwen3-30B-A3B on
MI355X:

| What ran | Clock (mean over the dies) | Share of time at the power limit |
|---|---|---|
| The model, decode | 2,340 to 2,390 MHz | 0 to 1.6% |
| The model, prefill | 1,790 to 2,310 MHz | 14 to 76% |
| The power-bound GEMM alone, back to back | 1,620 to 1,750 MHz | 96 to 100% |

**Table 8. The isolated GEMM is at the power limit 96 to 100% of the time. The model's decode phase is there 0 to 1.6% of the time [[a]](#kt-a-endnote-a).**

We did not time the same GEMM inside the model. Whether timing a kernel among its neighbors changes
which tile size or which optimizations win is an open question for a future post.

### Pick the measurement for your goal

| Goal | What to hold fixed | Cost of one measurement | Difference from the settled level, MI355X power-bound GEMM |
|---|---|---|---|
| A quick A/B: is version 2 faster? | graph replay, rotating copies, back to back, both versions alternating on one GPU | seconds | up to 1.4% from a cold start (0.5 s warm-up, 2 s measured) |
| A tuning sweep over many configurations | the same, and start every candidate from the same state | seconds each | within 0.13% queued behind the previous candidate; 0.6 to 0.9% after 60 s of idle |
| A reference number to publish | warm up until two windows agree, then measure | tens of seconds to minutes | 0.34% from a cold start |
| What the kernel does in the model | its real neighbors and the workload's own gaps | depends on the model | not comparable |

**Table 9. A measurement for each goal. On MI450, a 10 s warm-up and a 2 s measurement from cold differ from the hot result by a median 0.35%, and 20 s and 5 s by 0.17% [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b).**


(kt-a-checklist)=

## Check your own harness

Each rule in this post has a check that a person, a script, or a coding agent can run with public
tools. Run them on the kernel you tune most.

| Check | How | Pass |
|---|---|---|
| [The empty kernel](#kt-a-check-empty) | Time a kernel that does nothing with your harness | within 10% of the back-to-back floor: 1.55 µs on MI355X, 1.24 µs on MI450 |
| [With and without the tool](#kt-a-check-tool) | Compare the wall time of the timed region with the profiler on and off | within 1% |
| [A cached run](#kt-a-check-cached) | For a kernel whose inputs fit in the cache, time it on one set of buffers on purpose | the cached run reports less time than yours |
| [Twice the copies](#kt-a-check-copies) | Double the number of rotating copies and time again | the result changes by less than 0.5% |
| [The clock](#kt-a-check-clock) | Read the lowest of the eight clocks while the kernel runs back to back | reported with the time; both clocks given when two versions differ by more than 1% |
| [Two windows](#kt-a-check-settled) | Compare two consecutive measurement windows | they agree within your accuracy target, for example 0.25% |
| [The idle share](#kt-a-check-idle) | In a kernel trace, compare the sum of kernel durations with the wall time | the idle share is what you meant to measure |
| [The same GPU](#kt-a-check-same-gpu) | Record the GPU's PCI address with every result | both versions have the same address |

**Table 10. The eight checks [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b).**

### Try it

`[TRY-IT: NEEDS THE UPGRADED gfx950 TUTORIAL BENCHMARKS]` The benchmarks in
[`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials) will implement the
reference: graph replay of at least 4 ms, rotating copies, one read pass after filling them, a
warm-up, and the two-window stopping test.

```bash
git clone https://github.com/ROCm/gfx950-gluon-tutorials.git
cd gfx950-gluon-tutorials
# Placeholder: one command per check, with the expected output beside each.
```


## Limitations

These bound what the measurements above support:

- **Scope.** One node of each GPU. FP16 GEMMs and reads only: the five kernels of
  [Table 1](#kt-a-kernels-and-words), each at one shape, plus the few others named in the text.
- **One process for most effects.** Most MI355X effects were measured in one process on one GPU, with
  the conditions alternating in 5 s blocks over four rounds. Effects under about 0.5% from such runs
  would need one process per condition to confirm.
- **Two software sets on MI355X.** The numbers that cite [[c]](#kt-a-endnote-c) come from one GPU after a driver and
  firmware update, with one run per clock setting. On that software the power-bound GEMM reports about
  221 µs, where the rest of the post reports 185 to 187 µs. Compare them only with each other.
- **The model run** used a different software stack, and we did not time the GEMM inside it.
- **MI450** results come from one session per kernel on one GPU, on pre-release hardware and software,
  and may change. On MI450, reads run for 0.4 to 0.7% more time (up to 3.4% for a 512 MiB read) when
  the same data is spread over more separate allocations. We have not found why [[b]](#kt-a-endnote-b).


## Summary

A benchmark reports the kernel under the conditions the benchmark creates. To read a kernel time,
ask three questions: what did the timer count, where did the data come from, and what clock did the
kernel run at. On MI355X, a timer around a plain loop reports 8.93 µs for a kernel that runs for
2.65 µs; one set of buffers reports up to 9.9% less time than rotating copies, and a writing flush
21% more; zero-filled inputs report 20% less time for a power-bound GEMM, and a light neighbor 9%
less [[a]](#kt-a-endnote-a). A 5 ms pause changes the next 20 ms by about 6%, in opposite directions on MI355X and
MI450 [[a]](#kt-a-endnote-a), [[b]](#kt-a-endnote-b).

**Back to the two Triton timers.** Against our reference, the opening's disagreement comes apart
into the three causes:

| Kernel | `do_bench` | `do_bench_cudagraph` | Why they differ |
|---|---|---|---|
| 1 MiB read | 196% more | 14% less | `do_bench` counts the host's launch gaps; `do_bench_cudagraph` reads cached inputs |
| 64 MiB read | 23% more | 10% less | per-call timing; cached inputs |
| Skinny GEMM | 21% more | 7% less | the writing flush; we have not explained the 7% |
| Power-bound GEMM | 1.3% less | 5.3% less | gaps between calls raise the clock ([the boost](#kt-a-boost)); cached inputs leave more power for compute |

**Table 11. The two Triton timing functions against our reference, from the runs of Figure 1 [[a]](#kt-a-endnote-a).**
<!-- H10 -->

The table below collects the effect of each condition. The same change has a different size, and
sometimes a different sign, for each kind of kernel, and the power-bound GEMM responds to eight of
the nine.

| Condition changed (against what) | Launch-bound | Memory-bound | Below the power limit | Power-bound |
|---|---|---|---|---|
| One timer around a plain loop (against our reference) | +300% (1 MiB read) | n/m | n/m | n/m |
| `do_bench` as shipped (against our reference) | +196% (1 MiB read) | +23% (64 MiB read); +21% (skinny GEMM) | n/m | −1.3 to −1.6% |
| One set of buffers (against rotating copies) | n/m | −9.9% (64 MiB read) | −9.4% | −5.3% |
| Zero-filled inputs (against random normal) | n/m | within 0.41% (skinny GEMM) | −3.1% | −20% |
| A 0.5 s warm-up and 2 s measurement from cold (largest difference from the settled level) | n/m | 1.15% (64 MiB read) | 0.23% | 1.4% |
| Counter collection (the tool's time, against no tool) | n/m | +3.7 to +4.0% (64 MiB read) | within 0.4% | −8.6 to −10.3% |
| A 1,670 MHz clock cap (against no cap) | n/m | +6% (64 MiB read) | +33 to +35% | +18.6 to +18.7% |
| Every load deleted, at the stripped kernel's own clock (against the real kernel) [[c]](#kt-a-endnote-c) | n/m | n/m | n/m | −18.8% |
| Other kernels alongside (against alone) | n/m | within 0.84% (64 MiB read) | within 0.6% | up to −9% |

**Table 12. Change in measured time on MI355X when one condition changes (+ more time, − less; n/m, not measured on its own). Each row is one experiment with one condition changed; the effects do not add up [[a]](#kt-a-endnote-a).**

Ready to check your own harness? Run [the eight checks](#kt-a-checklist) on the kernel you tune most,
report the clock with the time, and decide whether you need a repeatable number or a representative
one.

## Additional Resources

- [`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials)
- [From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html)
- [Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
- [Using statistical methods to reliably compare algorithm performance with JAX Profiler on AMD GPUs](https://rocm.blogs.amd.com/artificial-intelligence/jax-profiler/README.html)
- [AgentKernelArena: Benchmarking AI Coding Agents for GPU Kernel Optimization on AMD Instinct GPUs](https://rocm.blogs.amd.com/software-tools-optimization/agent-kernel-arena/README.html)
- [rocprofv3 documentation](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/)
- [AMD SMI documentation](https://rocm.docs.amd.com/projects/amdsmi/en/latest/)


## Endnotes

(kt-a-endnote-a)=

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

(kt-a-endnote-b)=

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

(kt-a-endnote-c)=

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
